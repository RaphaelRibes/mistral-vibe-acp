"""The ``vibe-acp`` process client: spawn, warm pool, sessions and streaming.

Presents the OpenAI-client shape Hermes calls (``client.chat.completions.create``) over one
ACP child chosen by :func:`launcher`. ``protocol.py`` holds the message shaping; this module
owns the process, the JSON-RPC session, the warm pool and the retry policy.

Two behaviours are deliberate and documented in the README:

* **Permissions fail closed.** Unless ``HERMES_VIBE_ACP_PERMISSION=approve`` is set, each session
  is switched to Vibe's ``ask`` mode (it opens in ``accept-edits``, which writes files without
  asking) and every ``session/request_permission`` is answered ``cancelled``.
* **The child never sees credentials.** The environment handed to ``vibe-acp`` is the
  caller's minus Python wiring, ``MISTRAL_*`` (the CLI would prefer a shell key over the
  login ``vibe --setup`` saved) and the common provider/bot secret names.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import logging
import os
import queue
import shlex
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import protocol as wire

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
#: ACP JSON-RPC error code meaning "authentication required" (the CLI is not signed in).
_ACP_AUTH_REQUIRED = -32000
_COMMAND_ENV = "HERMES_VIBE_ACP_COMMAND"
_ARGS_ENV = "HERMES_VIBE_ACP_ARGS"

#: Keep a started process this long after its last call; 0 disables pooling.
_WARM_IDLE_SECONDS = float(os.getenv("HERMES_VIBE_ACP_WARM_IDLE") or 900)
#: Idle processes kept ready; extra ones are terminated on release.
_MAX_WARM = max(1, int(os.getenv("HERMES_VIBE_ACP_WARM_MAX") or 2))
_POOL_ENABLED = (os.getenv("HERMES_VIBE_ACP_WARM") or "1").strip().lower() not in ("0", "false", "no", "off")
#: Extra tries after the first when its transport failed transiently (TLS handshake,
#: connection reset, timeouts). Retries stop at the first non-transient error.
_PROMPT_RETRIES = max(1, int(os.getenv("HERMES_VIBE_ACP_RETRIES") or 4))
#: Base seconds between retries; doubled each attempt (jittered up to 1.5x).
_PROMPT_RETRY_BASE = float(os.getenv("HERMES_VIBE_ACP_RETRY_BASE") or 1.0)
#: Environment the child never needs and sometimes misreads.
_DROP_ENV = frozenset({
    "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
    "UV_PROJECT_ENVIRONMENT", "HERMES_HOME", "HERMES_PROFILE", "HERMES_AGENT_SCOPE",
})
#: Prefixes dropped wholesale: the CLI would bill an API key, and bot/infra tokens are not its business.
_DROP_ENV_PREFIXES = ("MISTRAL_", "HERMES_", "DISCORD_", "TELEGRAM_", "SLACK_", "WHATSAPP_", "NOUS_")
#: The one ``HERMES_*`` name the launcher script itself reads.
_KEEP_ENV = frozenset({"HERMES_VIBE_ACP_BIN"})
#: Secret-looking names dropped by suffix (a provider key the model call must never carry).
_SECRET_SUFFIXES = ("_API_KEY", "_APIKEY", "_TOKEN", "_SECRET", "_PASSWORD", "_OAUTH", "_CLIENT_SECRET")


_EVENT_KINDS = {"agent_message_chunk": "text", "agent_thought_chunk": "reasoning"}


def _error(message_id: Any, exc: BaseException) -> dict[str, Any]:
    """JSON-RPC error answering a file request that was refused or failed."""
    return {"jsonrpc": "2.0", "id": message_id, "error": {"code": -32602, "message": str(exc)}}


def _unavailable(message_id: Any) -> dict[str, Any]:
    """JSON-RPC error for file requests on a session that serves none (model discovery)."""
    return {"jsonrpc": "2.0", "id": message_id,
            "error": {"code": -32601, "message": "File-system requests are not served on this session."}}


def _stable_launcher() -> Path:
    return Path.home() / ".local" / "bin" / "vibe-acp-clean"


def launcher() -> str:
    """The command to spawn: the packaged wrapper that strips Python wiring and keys.

    ``HERMES_VIBE_ACP_COMMAND`` wins (an operator pointing at a custom build). Otherwise the
    wrapper that ships beside this file is used, falling back to a copy in ``~/.local/bin``
    from an older manual install. The wrapper resolves ``vibe-acp`` itself, so no absolute
    path to the CLI is baked in here.
    """
    override = (os.getenv(_COMMAND_ENV) or "").strip()
    if override:
        return override
    packaged = _HERE / "bin" / "vibe-acp-clean"
    if packaged.is_file():
        return str(packaged)
    stable = _stable_launcher()
    return str(stable) if stable.is_file() else "vibe-acp"


def child_env() -> dict[str, str]:
    """The caller's environment minus Python wiring, Mistral keys and provider/bot secrets."""
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if upper not in _KEEP_ENV and (
            upper in _DROP_ENV or upper.startswith(_DROP_ENV_PREFIXES) or upper.endswith(_SECRET_SUFFIXES)
        ):
            continue
        env[key] = value
    env.setdefault("HOME", str(Path.home()))
    return env


# Warm children live at module scope: Hermes builds a fresh client for each model call
# (``reuse_evict`` evicts the previous one), so an instance pool would be discarded between
# two turns of the same conversation.
_POOL: list[wire.WarmProcess] = []
_POOL_LOCK = threading.Lock()
_REAPER: threading.Thread | None = None


def _reap_idle() -> None:
    """Drop dead children and terminate the ones idle past ``_WARM_IDLE_SECONDS``."""
    while True:
        time.sleep(60)
        cutoff = time.monotonic() - _WARM_IDLE_SECONDS
        with _POOL_LOCK:
            keep = [warm for warm in _POOL if warm.alive() and warm.last_used > cutoff]
            dropped = [warm for warm in _POOL if warm not in keep]
            _POOL[:] = keep
        for warm in dropped:
            warm.stop()


def _shutdown_pool() -> None:
    with _POOL_LOCK:
        warm, _POOL[:] = tuple(_POOL), []
    for process in warm:
        process.stop()


def _ensure_reaper() -> None:
    global _REAPER
    if _REAPER is None:
        _REAPER = threading.Thread(target=_reap_idle, name="vibe-acp-reaper", daemon=True)
        _REAPER.start()
        atexit.register(_shutdown_pool)


class VibeACPClient:
    """OpenAI-client facade over one ``vibe-acp`` ACP child (pooled and streamed).

    Keyword arguments are the ones Hermes passes to a provider client (``api_key``,
    ``base_url``, ``command``, ``args``, ``acp_cwd``, …); unknown keys are tolerated because
    the core adds to that mapping over time.
    """

    #: Declared for agent/auxiliary_client.py: this shim drives an ACP subprocess over stdio,
    #: so it is already a complete client (never re-dispatch through a wire adapter).
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    marker_base_url = "acp://vibe"
    placeholder_model = "vibe-acp"  # "session default": never sent as a model selection
    label = "Mistral Vibe (ACP)"
    missing_command_hint = (
        "Install Mistral Vibe with `uv tool install --python 3.14 mistral-vibe`, "
        "then run `vibe --setup` and sign in."
    )
    auth_required_hint = "Run `vibe --setup` and sign in with the account that holds the plan."

    def __init__(
        self, *, api_key: str | None = None, base_url: str | None = None,
        default_headers: dict[str, str] | None = None, acp_command: str | None = None,
        acp_args: list[str] | None = None, acp_cwd: str | None = None, command: str | None = None,
        args: list[str] | None = None, process_env: Any = None, select_model: bool = True,
        timeout_cap: float | None = None, env: dict[str, str] | None = None, **_: Any,
    ) -> None:
        self.api_key, self.base_url = api_key or self.placeholder_model, base_url or self.marker_base_url
        self._default_headers = dict(default_headers or {})
        self._env = dict(env) if env else None
        self._process_env = process_env
        self._select_model = select_model
        self._timeout_cap = timeout_cap
        self._command = acp_command or command or launcher()
        override = (os.getenv(_ARGS_ENV) or "").strip()
        self._args = list(acp_args or args or (shlex.split(override) if override else []))
        self._acp_cwd = str(Path(acp_cwd or os.getcwd()).resolve())
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.is_closed = False
        self._active_processes: set[subprocess.Popen[str]] = set()
        self._active_process_lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------

    @staticmethod
    def _terminate_process(proc: subprocess.Popen[str]) -> None:
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            with contextlib.suppress(Exception):
                proc.kill()

    def close(self) -> None:
        """Close this instance only; pooled children belong to the next client."""
        with self._active_process_lock:
            procs, self._active_processes = tuple(self._active_processes), set()
        self.is_closed = True
        for proc in procs:
            self._terminate_process(proc)

    def _spawn(self) -> subprocess.Popen[str]:
        env = dict(self._env) if self._env is not None else (
            self._process_env() if callable(self._process_env) else child_env()
        )
        try:
            proc = subprocess.Popen(
                [self._command] + self._args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1,
                cwd=self._acp_cwd, env=env,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Could not start {self.label} command '{self._command}'. {self.missing_command_hint}"
            ) from exc
        if proc.stdin is None or proc.stdout is None:
            proc.kill()
            raise RuntimeError(f"{self.label} process did not expose stdin/stdout pipes.")
        with self._active_process_lock:
            self._active_processes.add(proc)
        return proc

    # -- JSON-RPC plumbing -------------------------------------------------

    @staticmethod
    def _request_error(method: str, err: Any) -> str:
        message = (err.get("message") if isinstance(err, dict) else None) or err
        text = f"Mistral Vibe (ACP) {method} failed: {message}"
        if isinstance(err, dict) and err.get("code") == _ACP_AUTH_REQUIRED:
            return f"{text} {VibeACPClient.auth_required_hint}"
        return text

    def _early_exit_error(self, stderr_text: str) -> str | None:
        """A sign-in hint when the CLI died because nobody is signed in."""
        lowered = stderr_text.lower()
        if any(marker in lowered for marker in ("not logged in", "unauthorized", "401", "no api key", "vibe --setup")):
            return f"{self.label} is not signed in. {self.auth_required_hint}"
        return None

    def _handle_server_message(
        self, msg: dict[str, Any], *, process: Any, cwd: str, on_event: Any = None,
        allow_file_requests: bool = True,
    ) -> bool:
        """Consume a server-to-client message; True when handled (notification or request answered).

        ``on_event(kind, text)`` receives each reply (``"text"``) and thought (``"reasoning"``) piece.
        """
        method = msg.get("method")
        if not isinstance(method, str):
            return False
        if method == "session/update":
            update = (msg.get("params") or {}).get("update") or {}
            content = update.get("content") or {}
            text = str(content.get("text") or "") if isinstance(content, dict) else ""
            kind = _EVENT_KINDS.get(str(update.get("sessionUpdate") or "").strip())
            if text and kind and on_event is not None:
                on_event(kind, text)
            return True
        if process.stdin is None:
            return True
        message_id = msg.get("id")
        if method == "session/request_permission":
            return self._reply(process, {"jsonrpc": "2.0", "id": message_id,
                                         "result": self._permission_result(msg.get("params") or {})})
        if method == "fs/read_text_file":
            if not allow_file_requests:
                return self._reply(process, _unavailable(message_id))
            try:
                content = self._read_text_file(msg.get("params") or {}, cwd)
            except Exception as exc:
                return self._reply(process, _error(message_id, exc))
            return self._reply(process, {"jsonrpc": "2.0", "id": message_id, "result": {"content": content}})
        if method == "fs/write_text_file":
            if not allow_file_requests:
                return self._reply(process, _unavailable(message_id))
            try:
                self._write_text_file(msg.get("params") or {}, cwd)
            except Exception as exc:
                return self._reply(process, _error(message_id, exc))
            return self._reply(process, {"jsonrpc": "2.0", "id": message_id, "result": None})
        return self._reply(process, {"jsonrpc": "2.0", "id": message_id,
                                     "error": {"code": -32601, "message": f"ACP client method '{method}' is not supported."}})

    @staticmethod
    def _reply(process: Any, payload: dict[str, Any]) -> bool:
        if process.stdin is not None:
            process.stdin.write(json.dumps(payload) + "\n")
            process.stdin.flush()
        return True

    def _permission_result(self, params: dict[str, Any]) -> dict[str, Any]:
        """Answer one ``session/request_permission``.

        Fail closed: the request is cancelled unless the operator set
        ``HERMES_VIBE_ACP_PERMISSION=approve``, so this provider cannot write files or run
        commands behind Hermes' approval system by default.
        """
        if not wire.permissions_approved():
            wire.debug("permission request declined (HERMES_VIBE_ACP_PERMISSION unset)")
            return {"outcome": {"outcome": "cancelled"}}
        options = [option for option in (params.get("options") or []) if isinstance(option, dict)]
        allowed = [option for option in options if str(option.get("kind") or "").startswith("allow")]
        if not allowed:
            return {"outcome": {"outcome": "cancelled"}}
        # Prefer the narrowest grant: never widen one approval into a saved rule.
        choice = next((option for option in allowed if option.get("kind") == "allow_once"), allowed[0])
        wire.debug(f"permission request approved: {choice.get('optionId')!r}")
        return {"outcome": {"outcome": "selected", "optionId": choice.get("optionId")}}

    # -- file-system bridge ------------------------------------------------

    @staticmethod
    def _within_cwd(path_text: str, cwd: str) -> Path:
        if not path_text:
            raise PermissionError("A file-system request carried no path.")
        path = Path(path_text)
        if not path.is_absolute():
            raise PermissionError("ACP file-system paths must be absolute.")
        resolved, root = path.resolve(), Path(cwd).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise PermissionError(f"Path '{resolved}' is outside the session cwd '{root}'.") from exc
        return resolved

    def _read_text_file(self, params: dict[str, Any], cwd: str) -> str:
        path = self._within_cwd(str(params.get("path") or ""), cwd)
        try:
            content = path.read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            content = ""
        line, limit = params.get("line"), params.get("limit")
        if isinstance(line, int) and line > 1:
            end = line - 1 + limit if isinstance(limit, int) and limit > 0 else None
            content = "".join(content.splitlines(keepends=True)[line - 1:end])
        return content

    def _write_text_file(self, params: dict[str, Any], cwd: str) -> None:
        if not wire.permissions_approved():
            raise PermissionError("File writes are declined unless HERMES_VIBE_ACP_PERMISSION=approve is set.")
        path = self._within_cwd(str(params.get("path") or ""), cwd)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(params.get("content") or ""), encoding="utf-8")

    # -- warm process pool -------------------------------------------------

    def _acquire_warm(self, deadline: Any) -> wire.WarmProcess:
        """A started process from the pool, or a fresh one; ``initialize`` runs once.

        Only a process started by the same command in the same directory is reused, so one
        project's session never runs in, or reads files from, another's.
        """
        key = (self._command, tuple(self._args), self._acp_cwd)
        while True:
            with _POOL_LOCK:
                warm = next((entry for entry in reversed(_POOL) if entry.key == key), None)
                if warm is not None:
                    _POOL.remove(warm)
            if warm is None:
                break
            if warm.alive() and (time.monotonic() - warm.last_used) <= _WARM_IDLE_SECONDS:
                # Track it again, or close() could not stop a turn running on it.
                with self._active_process_lock:
                    self._active_processes.add(warm.proc)
                return warm
            warm.stop()
        _ensure_reaper()
        fresh = wire.WarmProcess(self._spawn(), self._acp_cwd, key)
        try:
            self._request(fresh, "initialize", wire.INITIALIZE_PARAMS, deadline=deadline)
        except Exception:
            self._discard_warm(fresh)
            raise
        return fresh

    def _release_warm(self, warm: wire.WarmProcess) -> None:
        """Park a healthy process for the next call, making room by stopping the oldest one."""
        warm.last_used = time.monotonic()
        if not _POOL_ENABLED or not warm.alive():
            self._discard_warm(warm)
            return
        # The instance may be evicted (``reuse_evict``) between calls; a process it still
        # tracks would be killed by its close(), so hand it to the pool only.
        with self._active_process_lock:
            self._active_processes.discard(warm.proc)
        with _POOL_LOCK:
            _POOL.append(warm)
            surplus = _POOL[:-_MAX_WARM]
            del _POOL[:-_MAX_WARM]
        for old in surplus:
            old.stop()

    def _discard_warm(self, warm: wire.WarmProcess) -> None:
        self._terminate_process(warm.proc)
        with self._active_process_lock:
            self._active_processes.discard(warm.proc)

    def _send(self, warm: wire.WarmProcess, payload: dict[str, Any]) -> None:
        try:
            warm.proc.stdin.write(json.dumps(payload) + "\n")
            warm.proc.stdin.flush()
        except OSError as exc:
            raise RuntimeError(f"{self.label} stopped reading: {exc}") from exc

    def _request(
        self, warm: wire.WarmProcess, method: str, params: dict[str, Any], *, deadline: Any,
        on_event: Any = None, watch: Any = None, allow_file_requests: bool = True,
    ) -> Any:
        """One JSON-RPC call on a warm process, answering server messages meanwhile."""
        request_id = warm.next_id()
        self._send(warm, {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        while not wire.expired(deadline):
            if warm.proc.poll() is not None:
                break
            try:
                msg = warm.inbox.get(timeout=0.1)
            except queue.Empty:
                # A tool call runs wire-silent between its tool_call and its tool_call_update:
                # the child is working, so it is not a stall.
                if watch is not None and watch.busy():
                    wire.touch(deadline)
                continue
            wire.touch(deadline)
            if watch is not None and msg.get("method") == "session/update":
                update = (msg.get("params") or {}).get("update")
                if isinstance(update, dict):
                    watch.note_event(str(update.get("sessionUpdate") or "").strip(), update)
            if self._handle_server_message(
                msg, process=warm.proc, cwd=warm.cwd, on_event=on_event, allow_file_requests=allow_file_requests,
            ) or msg.get("id") != request_id:
                continue
            if "error" in msg:
                raise RuntimeError(self._request_error(method, msg.get("error") or {}))
            return msg.get("result")
        self._raise_exit(warm, method)

    def _raise_exit(self, warm: wire.WarmProcess, method: str) -> None:
        if warm.proc.poll() is not None:
            stderr_text = "\n".join(warm.stderr_tail).strip()
            if (vendor_error := self._early_exit_error(stderr_text)) is not None:
                raise RuntimeError(vendor_error)
            raise RuntimeError(
                f"{self.label} process exited early: {stderr_text or f'exit code {warm.proc.returncode}'}"
            )
        raise TimeoutError(f"Timed out waiting for {self.label} response to {method}.")

    # -- sessions ----------------------------------------------------------

    @contextlib.contextmanager
    def _session(self, deadline: Any, *, prompting: bool = True):
        """Yield ``(session, warm process)``; the process is reused only after a clean exit.

        ``prompting=False`` opens a session that only reads what Vibe advertises.
        """
        reusable = True
        warm = self._acquire_warm(deadline)
        try:
            try:
                session = self._new_session(warm, deadline, prompting)
            except RuntimeError:
                if self.is_closed:
                    raise
                # The pooled process may have died between calls; one retry on a fresh child.
                self._discard_warm(warm)
                warm = self._acquire_warm(deadline)
                session = self._new_session(warm, deadline, prompting)
            yield session, warm
        except BaseException:
            # A failed or cancelled turn can leave the child mid-stream: never reuse it.
            reusable = False
            raise
        finally:
            if reusable:
                self._release_warm(warm)
            else:
                self._discard_warm(warm)

    def _new_session(self, warm: wire.WarmProcess, deadline: Any, prompting: bool) -> dict[str, Any]:
        session = self._request(
            warm, "session/new", {"cwd": self._acp_cwd, "mcpServers": []},
            deadline=deadline, allow_file_requests=prompting,
        ) or {}
        if not str(session.get("sessionId") or "").strip():
            raise RuntimeError(f"{self.label} did not return a sessionId.")
        if prompting and not wire.permissions_approved():
            self._require_ask_mode(warm, session, deadline)
        return session

    def _require_ask_mode(self, warm: wire.WarmProcess, session: dict[str, Any], deadline: Any) -> None:
        """Make Vibe ask before it edits or runs anything, or refuse to send the prompt.

        Sessions open in ``accept-edits``, where declining permission requests is not enough:
        file edits never raise one.
        """
        if "ask" not in wire.option_values(session, "mode"):
            raise RuntimeError(
                f"{self.label} offers no 'ask' mode, so its file edits would run without approval. "
                f"Update Mistral Vibe, or set {wire.PERMISSION_ENV}=approve to accept that."
            )
        params = {"sessionId": session["sessionId"], "configId": "mode", "value": "ask"}
        if not wire.already_set(session, params):
            self._request(warm, "session/set_config_option", params, deadline=deadline)

    def list_models(self, *, timeout_seconds: float = 15.0) -> list[str]:
        """Return the models this account may select, from a short-lived session (no inference)."""
        self.is_closed = False
        with self._session(wire.ActivityDeadline(timeout_seconds), prompting=False) as (session, _):
            return wire.session_model_ids(session)

    def _apply_model(self, warm: wire.WarmProcess, session: dict[str, Any], model: str, deadline: Any) -> None:
        if not self._select_model or not model or model == self.placeholder_model:
            return
        try:
            selection = wire.model_selection_request(session, model, placeholder=self.placeholder_model)
            if selection is None:
                logger.warning("%s does not offer model %r; using the session default.", self.label, model)
            elif not wire.already_set(session, selection[1]):
                self._request(warm, selection[0], selection[1], deadline=deadline)
        # Vendor ``session/new`` payload drift (a non-list ``configOptions``) raises
        # TypeError/AttributeError in the parsers; model choice degrades to the default.
        except (RuntimeError, TimeoutError, OSError, TypeError, AttributeError) as exc:
            logger.warning("%s model selection for %r failed; continuing with the session default: %s",
                           self.label, model, exc)

    def _apply_thinking(self, warm: wire.WarmProcess, session: dict[str, Any], effort: str, deadline: Any) -> None:
        """Select ``effort`` through the agent's thinking option, if it offers one."""
        allowed = wire.option_values(session, "thinking")
        level = wire.pick_level(effort, allowed) if effort and allowed else ""
        if not level:
            return
        params = {"sessionId": session["sessionId"], "configId": "thinking", "value": level}
        if wire.already_set(session, params):
            return
        try:
            self._request(warm, "session/set_config_option", params, deadline=deadline)
            wire.debug(f"asked {effort!r}; sent {level!r}")
        # Same degradation policy as the model choice: a refused level must not fail the turn.
        except (RuntimeError, TimeoutError, OSError, TypeError, AttributeError) as exc:
            logger.warning("%s could not apply thinking level %r: %s", self.label, level, exc)

    # -- completions -------------------------------------------------------

    def create(
        self, *, model: str | None = None, messages: list[dict[str, Any]] | None = None,
        timeout: Any = None, stream: bool = False, reasoning_effort: Any = None, extra_body: Any = None, **_: Any,
    ) -> Any:
        """One model call, streamed or not, as the OpenAI client shape Hermes expects.

        Hermes' ``tools`` are ignored on purpose: Vibe runs its own toolset and has no way to
        call back into another one.
        """
        effort = wire.requested_effort(reasoning_effort, extra_body)
        wire.debug(f"arrived: model={model!r} stream={stream!r} effort={effort!r}")
        events = self._turn(model=str(model or "").strip(), messages=messages, timeout=timeout, effort=effort,
                            replayable=not stream)
        label_model = model or self.placeholder_model
        return self._chunks(events, label_model) if stream else self._completion(events, label_model)

    @staticmethod
    def _chunks(events: Any, model: str):
        """OpenAI-shaped chunks for ``stream=True``."""
        usage = None
        for kind, piece in events:
            if kind == "text":
                yield wire.text_chunk(piece, model)
            elif kind == "usage":
                usage = piece
            else:
                # A keepalive is an empty reasoning delta: it only stamps liveness.
                yield wire.reasoning_chunk(piece, model)
        yield wire.text_chunk("", model, finish_reason="stop")
        yield wire.usage_chunk(model, usage)

    @staticmethod
    def _completion(events: Any, model: str) -> Any:
        """The same turn collected into one response."""
        parts: dict[str, list[str]] = {"text": [], "reasoning": []}
        usage = None
        for kind, piece in events:
            if kind == "restart":
                parts = {"text": [], "reasoning": []}
            elif kind == "usage":
                usage = piece
            elif kind in parts:
                parts[kind].append(piece)
        reasoning = "".join(parts["reasoning"]) or None
        message = SimpleNamespace(
            content="".join(parts["text"]), tool_calls=[], reasoning=reasoning,
            reasoning_content=reasoning, reasoning_details=None,
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=wire.usage_namespace(usage), model=model,
        )

    # -- streaming ---------------------------------------------------------

    def _iter_prompt_stream(self, warm: wire.WarmProcess, session_id: str, prompt_text: str, deadline: Any):
        """Yield ``("text"|"reasoning", piece)`` or ``("keepalive", "")`` tuples as they land."""
        sink: list[tuple[str, str]] = []
        params = {"sessionId": session_id, "prompt": [{"type": "text", "text": prompt_text}]}

        # The pump blocks while it waits; drain ``sink`` between messages by driving the
        # request from a worker thread so the caller can yield as chunks land.
        result: dict[str, Any] = {}
        error: dict[str, BaseException] = {}
        watch = wire.ProgressWatch()

        def run() -> None:
            try:
                result["value"] = self._request(
                    warm, "session/prompt", params, deadline=deadline,
                    on_event=lambda kind, text: sink.append((kind, text)), watch=watch,
                )
            except BaseException as exc:  # noqa: BLE001 - transported to the caller
                error["value"] = exc
            finally:
                result["done"] = True

        worker = threading.Thread(target=run, name="vibe-acp-stream", daemon=True)
        worker.start()
        last_output = time.monotonic()
        while True:
            while sink:
                last_output = time.monotonic()
                yield sink.pop(0)
            if result.get("done"):
                break
            if wire.HEARTBEAT_SECONDS > 0 and time.monotonic() - last_output >= wire.HEARTBEAT_SECONDS and watch.busy():
                # An empty delta only stamps liveness: Hermes counts it as stream activity
                # instead of showing "no output" while a tool runs.
                last_output = time.monotonic()
                yield ("keepalive", "")
            time.sleep(0.02)
        while sink:
            yield sink.pop(0)
        if "value" in error:
            raise error["value"]
        response = result.get("value")
        yield ("usage", response.get("usage") if isinstance(response, dict) else None)

    def _turn(self, *, model: str, messages: Any, timeout: Any, effort: str, replayable: bool):
        """Yield the events of one turn, retrying transient transport failures on a fresh process.

        Every retry is a new model call under the plan, so an error that is not transient is
        raised at once. A streamed turn is not retried once output was shown; a collected one
        (``replayable``) starts over after a ``("restart", "")`` event.
        """
        self.is_closed = False
        prompt_text = wire.format_messages_as_prompt(messages or [])
        seconds = wire.effective_timeout(timeout)
        if self._timeout_cap is not None:
            seconds = min(seconds, self._timeout_cap)
        # One budget for the whole turn: the attempts share the cap instead of each getting a
        # fresh one.
        deadline = wire.ActivityDeadline(seconds)
        attempts = 0
        delay = _PROMPT_RETRY_BASE
        while True:
            attempts += 1
            emitted = False
            try:
                with self._session(deadline) as (session, warm):
                    # In this order: selecting a model resets the level to that model's default.
                    self._apply_model(warm, session, model, deadline)
                    self._apply_thinking(warm, session, effort, deadline)
                    for kind, piece in self._iter_prompt_stream(warm, session["sessionId"], prompt_text, deadline):
                        emitted = emitted or kind in ("text", "reasoning")
                        yield kind, piece
                return
            except Exception as exc:
                shown = emitted and not replayable
                if self.is_closed or shown or wire.expired(deadline) or not wire.is_transient(exc):
                    raise
                if attempts > _PROMPT_RETRIES:
                    raise RuntimeError(f"{self.label}: {wire.exhausted_message(attempts, exc)}") from exc
                wire.debug(f"attempt {attempts} failed ({type(exc).__name__}: {exc}); retrying")
            if emitted:
                yield "restart", ""
            time.sleep(delay * (1 + (time.monotonic() % 1) * 0.5))
            delay = min(delay * 2, 30.0)
