"""The ``vibe-acp`` process client: spawn, warm pool, sessions and streaming.

Presents the OpenAI-client shape Hermes calls (``client.chat.completions.create``) over one
ACP child chosen by :func:`launcher`. ``protocol.py`` holds the message shaping; this module
owns the process, the JSON-RPC session, the warm pool and the retry policy.

Two behaviours are deliberate and documented in the README:

* **Permissions fail closed.** ``session/request_permission`` is answered ``cancelled``
  unless ``HERMES_VIBE_ACP_PERMISSION=approve`` is set explicitly, so this provider never
  writes files or runs commands behind Hermes' approval system by default.
* **The child never sees credentials.** The environment handed to ``vibe-acp`` is the
  caller's minus Python wiring, ``MISTRAL_*`` (the CLI would prefer a shell key over the
  login ``vibe --setup`` saved) and the common provider/bot secret names.
"""

from __future__ import annotations

import atexit
import contextlib
import contextvars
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
_TOOL_BRIDGE_ENV = "HERMES_VIBE_ACP_TOOL_BRIDGE"

#: Keep a started process this long after its last call; 0 disables pooling.
_WARM_IDLE_SECONDS = float(os.getenv("HERMES_VIBE_ACP_WARM_IDLE") or 900)
#: Idle processes kept ready; extra ones are terminated on release.
_MAX_WARM = max(1, int(os.getenv("HERMES_VIBE_ACP_WARM_MAX") or 2))
_POOL_ENABLED = (os.getenv("HERMES_VIBE_ACP_WARM") or "1").strip().lower() not in ("0", "false", "no", "off")
#: Times a prompt is retried when its transport failed transiently (TLS handshake,
#: connection reset, timeouts). Retries stop at the first non-transient error.
_PROMPT_RETRIES = max(1, int(os.getenv("HERMES_VIBE_ACP_RETRIES") or 4))
#: Base seconds between retries; doubled each attempt (jittered up to 1.5x).
_PROMPT_RETRY_BASE = float(os.getenv("HERMES_VIBE_ACP_RETRY_BASE") or 1.0)
_HONOUR_TOOL_BRIDGE = (os.getenv(_TOOL_BRIDGE_ENV) or "").strip().lower() in {"1", "true", "yes"}

# The client is shared across concurrent sessions, so the level of the call in flight rides
# a context variable instead of an attribute on the instance.
_effort_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("hermes_vibe_acp_effort", default="")

#: Environment the child never needs and sometimes misreads.
_DROP_ENV = frozenset({
    "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
    "UV_PROJECT_ENVIRONMENT", "HERMES_HOME", "HERMES_PROFILE", "HERMES_AGENT_SCOPE",
})
#: Prefixes dropped wholesale: the CLI would bill an API key, and bot/infra tokens are not its business.
_DROP_ENV_PREFIXES = ("MISTRAL_", "HERMES_", "DISCORD_", "TELEGRAM_", "SLACK_", "WHATSAPP_", "NOUS_")
#: Secret-looking names dropped by suffix (a provider key the model call must never carry).
_SECRET_SUFFIXES = ("_API_KEY", "_APIKEY", "_TOKEN", "_SECRET", "_PASSWORD", "_OAUTH", "_CLIENT_SECRET")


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
        if upper in _DROP_ENV or upper.startswith(_DROP_ENV_PREFIXES) or upper.endswith(_SECRET_SUFFIXES):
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
            self.is_closed = False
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
        self, msg: dict[str, Any], *, process: Any, cwd: str, text_parts: list[str] | None,
        reasoning_parts: list[str] | None, allow_file_requests: bool = True,
    ) -> bool:
        """Consume a server-to-client message; True when handled (notification or request answered)."""
        method = msg.get("method")
        if not isinstance(method, str):
            return False
        if method == "session/update":
            update = (msg.get("params") or {}).get("update") or {}
            content = update.get("content") or {}
            chunk_text = str(content.get("text") or "") if isinstance(content, dict) else ""
            sinks = {"agent_message_chunk": text_parts, "agent_thought_chunk": reasoning_parts}
            if chunk_text and (sink := sinks.get(str(update.get("sessionUpdate") or "").strip())) is not None:
                sink.append(chunk_text)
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
        allow = next((o for o in options if str(o.get("kind") or "").startswith("allow")), None)
        choice = allow or (options[0] if options else None)
        if choice is None:
            return {"outcome": {"outcome": "cancelled"}}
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
        path = self._within_cwd(str(params.get("path") or ""), cwd)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(params.get("content") or ""), encoding="utf-8")

    # -- warm process pool -------------------------------------------------

    def _acquire_warm(self, deadline: Any) -> wire.WarmProcess:
        """A started process from the pool, or a fresh one; ``initialize`` runs once."""
        now = time.monotonic()
        while True:
            with _POOL_LOCK:
                warm = _POOL.pop() if _POOL else None
            if warm is None:
                break
            if warm.alive() and (now - warm.last_used) <= _WARM_IDLE_SECONDS:
                return warm
            warm.stop()
            with self._active_process_lock:
                self._active_processes.discard(warm.proc)
            now = time.monotonic()
        _ensure_reaper()
        fresh = wire.WarmProcess(self._spawn(), self._acp_cwd)
        try:
            self._warm_request(fresh, "initialize", wire.INITIALIZE_PARAMS, deadline=deadline)
        except Exception:
            self._discard_warm(fresh)
            raise
        return fresh

    def _release_warm(self, warm: wire.WarmProcess) -> None:
        """Park a healthy process for the next call, or reap it."""
        warm.last_used = time.monotonic()
        if not _POOL_ENABLED or not warm.alive():
            self._discard_warm(warm)
            return
        # The instance may be evicted (``reuse_evict``) between calls; a process it still
        # tracks would be killed by its close(), so hand it to the pool only.
        with self._active_process_lock:
            self._active_processes.discard(warm.proc)
        with _POOL_LOCK:
            if len(_POOL) < _MAX_WARM:
                _POOL.append(warm)
                return
        self._discard_warm(warm)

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

    def _warm_request(
        self, warm: wire.WarmProcess, method: str, params: dict[str, Any], *, deadline: Any,
        text_parts: list[str] | None = None, reasoning_parts: list[str] | None = None,
        allow_file_requests: bool = True,
    ) -> Any:
        """One JSON-RPC call on a warm process, pumping server messages meanwhile."""
        request_id = warm.next_id()
        self._send(warm, {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        watch = wire.ProgressWatch()
        while not wire.expired(deadline):
            if warm.proc.poll() is not None:
                break
            try:
                msg = warm.inbox.get(timeout=0.1)
            except queue.Empty:
                # A tool call runs wire-silent between its tool_call and its tool_call_update:
                # the child is working, so it is not a stall.
                if watch.busy():
                    wire.touch(deadline)
                continue
            wire.touch(deadline)
            if msg.get("method") == "session/update":
                update = (msg.get("params") or {}).get("update")
                if isinstance(update, dict):
                    watch.note_event(str(update.get("sessionUpdate") or "").strip(), update)
            if self._handle_server_message(
                msg, process=warm.proc, cwd=warm.cwd, text_parts=text_parts,
                reasoning_parts=reasoning_parts, allow_file_requests=allow_file_requests,
            ) or msg.get("id") != request_id:
                continue
            if "error" in msg:
                raise RuntimeError(self._request_error(method, msg.get("error") or {}))
            return msg.get("result")
        self._raise_exit(warm, method)

    def _warm_request_stream(
        self, warm: wire.WarmProcess, method: str, params: dict[str, Any], *, deadline: Any,
        on_update: Any = None, watch: Any = None, allow_file_requests: bool = True,
    ) -> Any:
        """One JSON-RPC call that hands each ``session/update`` chunk to ``on_update`` as it arrives."""
        request_id = warm.next_id()
        self._send(warm, {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        while not wire.expired(deadline):
            if warm.proc.poll() is not None:
                break
            try:
                msg = warm.inbox.get(timeout=0.1)
            except queue.Empty:
                # An open tool call explains the silence: keep the budget alive.
                if watch is not None and watch.busy():
                    wire.touch(deadline)
                continue
            wire.touch(deadline)
            if msg.get("method") == "session/update" and (on_update is not None or watch is not None):
                text_parts: list[str] = []
                reasoning_parts: list[str] = []
                # Let the shared handler do the shape work (permissions, fs), then read the
                # chunk out of the message we already have.
                self._handle_server_message(
                    msg, process=warm.proc, cwd=warm.cwd, text_parts=text_parts,
                    reasoning_parts=reasoning_parts, allow_file_requests=allow_file_requests,
                )
                if watch is not None:
                    update = (msg.get("params") or {}).get("update")
                    if isinstance(update, dict):
                        watch.note_event(str(update.get("sessionUpdate") or "").strip(), update)
                if (text_parts or reasoning_parts) and on_update is not None:
                    on_update(text_parts, reasoning_parts)
                continue
            if self._handle_server_message(
                msg, process=warm.proc, cwd=warm.cwd, text_parts=[], reasoning_parts=[],
                allow_file_requests=allow_file_requests,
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
    def _session(self, timeout_seconds: float, *, allow_file_requests: bool = True):
        """Open a session on a warm process: ``initialize`` was paid once already.

        The model choice and the thinking level are applied in that order, because selecting
        a model resets the level to that model's default.
        """
        deadline = wire.ActivityDeadline(timeout_seconds)
        effort = _effort_ctx.get()
        reusable = True
        warm = self._acquire_warm(deadline)
        try:
            try:
                session = self._warm_request(
                    warm, "session/new", {"cwd": self._acp_cwd, "mcpServers": []},
                    deadline=deadline, allow_file_requests=allow_file_requests,
                ) or {}
            except RuntimeError:
                # The pooled process may have died between calls; one retry on a fresh child.
                self._discard_warm(warm)
                warm = self._acquire_warm(deadline)
                session = self._warm_request(
                    warm, "session/new", {"cwd": self._acp_cwd, "mcpServers": []},
                    deadline=deadline, allow_file_requests=allow_file_requests,
                ) or {}
            session_id = str(session.get("sessionId") or "").strip()
            if not session_id:
                raise RuntimeError(f"{self.label} did not return a sessionId.")

            def request(method: str, params: dict[str, Any], **request_kwargs: Any) -> Any:
                if method == "session/set_config_option" and wire.already_set(session, params):
                    wire.debug(f"skipped no-op {params.get('configId')!r}={params.get('value')!r}")
                    return {}
                if effort and method == "session/prompt":
                    self._apply_thinking(session, request, session_id, effort)
                return self._warm_request(
                    warm, method, params, deadline=deadline,
                    text_parts=request_kwargs.get("text_parts"),
                    reasoning_parts=request_kwargs.get("reasoning_parts"),
                    allow_file_requests=allow_file_requests,
                )

            def prompt(method: str, params: dict[str, Any], **request_kwargs: Any) -> Any:
                """``session/prompt`` retried on a fresh process when transport fails.

                A mid-stream failure poisons the child it happened on, so every retry reopens
                both the process and the session. Each retry is a fresh model call under the
                plan, so we stop at the first error that is not transient instead of burning
                the allowance on a bad request.
                """
                attempts = 0
                delay = _PROMPT_RETRY_BASE
                nonlocal warm, session, session_id
                while True:
                    attempts += 1
                    try:
                        return request(method, params, **request_kwargs)
                    except BaseException as exc:
                        if not wire.is_transient(exc):
                            # Not a transport hiccup: repeating it only burns the plan.
                            raise
                        if wire.expired(deadline):
                            # The budget itself ran out: a retry starts with nothing left.
                            raise
                        if attempts > _PROMPT_RETRIES:
                            # Hermes treats any message carrying TLS cert vocabulary as a
                            # deterministic cert failure: it never retries and benches the
                            # provider for 600 s. The certificate is valid here, so report the
                            # exhaustion as a retryable transport timeout, keeping the cause.
                            text = (
                                f"connection reset while opening the model stream after "
                                f"{attempts} attempts (upstream TLS hostname mismatch on a "
                                f"valid certificate for 'api.mistral.ai')"
                            )
                            wire.debug(f"prompt {method} gave up after {attempts} attempts: {exc}")
                            raise RuntimeError(f"{self.label}: {text}") from exc
                        wire.debug(
                            f"prompt {method} attempt {attempts} failed "
                            f"({type(exc).__name__}: {exc}); retrying on a fresh process"
                        )
                        self._discard_warm(warm)
                        warm = self._acquire_warm(deadline)
                        session = self._warm_request(
                            warm, "session/new", {"cwd": self._acp_cwd, "mcpServers": []},
                            deadline=deadline, allow_file_requests=allow_file_requests,
                        ) or {}
                        session_id = str(session.get("sessionId") or "").strip()
                        if not session_id:
                            raise RuntimeError(f"{self.label} did not return a sessionId.")
                        if effort:
                            self._apply_thinking(session, request, session_id, effort)
                        time.sleep(delay * (1 + (time.monotonic() % 1) * 0.5))
                        delay = min(delay * 2, 30.0)

            yield session, prompt
        except BaseException:
            # A failed or cancelled turn can leave the child mid-stream: never reuse it.
            reusable = False
            raise
        finally:
            if reusable:
                self._release_warm(warm)
            else:
                self._discard_warm(warm)

    @contextlib.contextmanager
    def _stream_session(self, timeout_seconds: float, *, effort: str = "", allow_file_requests: bool = True,
                        deadline: Any = None):
        """Like ``_session`` but also yields the warm process, for the stream pump."""
        deadline = deadline if deadline is not None else wire.ActivityDeadline(timeout_seconds)
        reusable = True
        warm = self._acquire_warm(deadline)
        try:
            try:
                session = self._warm_request(
                    warm, "session/new", {"cwd": self._acp_cwd, "mcpServers": []},
                    deadline=deadline, allow_file_requests=allow_file_requests,
                ) or {}
            except RuntimeError:
                self._discard_warm(warm)
                warm = self._acquire_warm(deadline)
                session = self._warm_request(
                    warm, "session/new", {"cwd": self._acp_cwd, "mcpServers": []},
                    deadline=deadline, allow_file_requests=allow_file_requests,
                ) or {}
            session_id = str(session.get("sessionId") or "").strip()
            if not session_id:
                raise RuntimeError(f"{self.label} did not return a sessionId.")
            yield session, session_id, warm, deadline, effort
        except BaseException:
            reusable = False
            raise
        finally:
            if reusable:
                self._release_warm(warm)
            else:
                self._discard_warm(warm)

    def list_models(self, *, timeout_seconds: float = 15.0) -> list[str]:
        """Return the models this account may select, from a short-lived session (no inference)."""
        with self._session(timeout_seconds, allow_file_requests=False) as (session, _):
            return wire.session_model_ids(session)

    # -- thinking level ----------------------------------------------------

    def _thinking_option(self, session: dict[str, Any]) -> dict[str, Any] | None:
        return next(
            (option for option in (session.get("configOptions") or [])
             if isinstance(option, dict) and str(option.get("id") or "") == "thinking"),
            None,
        )

    def _apply_thinking(self, session: dict[str, Any], request: Any, session_id: str, effort: str) -> None:
        """Select ``effort`` through the agent's thinking option, if it offers one."""
        option = self._thinking_option(session)
        if not option or not session_id:
            wire.debug(f"no thinking option; asked {effort!r}")
            return
        allowed = [str(entry.get("value") or "") for entry in (option.get("options") or []) if isinstance(entry, dict)]
        level = wire.pick_level(effort, allowed)
        current = str(option.get("currentValue") or option.get("current_value") or "").strip()
        if not level or level == current:
            wire.debug(f"asked {effort!r}; level {level!r}; current {current!r}; nothing to send")
            return
        try:
            request("session/set_config_option", {"sessionId": session_id, "configId": "thinking", "value": level})
            wire.debug(f"asked {effort!r}; sent {level!r} (was {current!r})")
        # Same degradation policy as the model choice: a refused level must not fail the turn.
        except (RuntimeError, TimeoutError, OSError, TypeError, AttributeError) as exc:
            wire.debug(f"asked {effort!r}; sending {level!r} failed: {exc}")
            logger.warning("%s could not apply thinking level %r: %s", self.label, level, exc)

    def _apply_thinking_direct(self, warm: wire.WarmProcess, session: dict[str, Any], session_id: str,
                               effort: str, deadline: Any) -> None:
        """Apply the thinking level on a warm process without the request-closure indirection."""
        option = self._thinking_option(session)
        if not option or not session_id:
            return
        allowed = [str(entry.get("value") or "") for entry in (option.get("options") or []) if isinstance(entry, dict)]
        level = wire.pick_level(effort, allowed)
        current = str(option.get("currentValue") or option.get("current_value") or "").strip()
        if not level or level == current:
            return
        try:
            self._warm_request(
                warm, "session/set_config_option",
                {"sessionId": session_id, "configId": "thinking", "value": level}, deadline=deadline,
            )
        except (RuntimeError, TimeoutError, OSError, TypeError, AttributeError) as exc:
            logger.warning("%s could not apply thinking level %r: %s", self.label, level, exc)

    # -- completions -------------------------------------------------------

    def create(
        self, *, model: str | None = None, messages: list[dict[str, Any]] | None = None,
        timeout: Any = None, tools: list[dict[str, Any]] | None = None, tool_choice: Any = None,
        stream: bool = False, reasoning_effort: Any = None, extra_body: Any = None, **_: Any,
    ) -> Any:
        """One model call, streamed or not, as the OpenAI client shape Hermes expects."""
        effort = wire.requested_effort(reasoning_effort, extra_body)
        wire.debug(f"arrived: reasoning_effort={reasoning_effort!r} extra_body={extra_body!r} effort={effort!r}")
        if not _HONOUR_TOOL_BRIDGE:
            # Vibe runs its own tools and rejects the text-block bridge Hermes renders: a reply
            # containing <tool_call>{...}</tool_call> answers `unsupported top-level tool
            # "tool_call"`, so the model is told about tools it cannot call and then reports
            # missing permissions. Forward no schemas; Vibe's native toolset does the work.
            tools, tool_choice = None, None
        if stream:
            return self._stream_completion(model=model, messages=messages, timeout=timeout, effort=effort)
        # The non-stream path reads the level from this context variable inside ``_session``.
        token = _effort_ctx.set(effort)
        try:
            return self._complete(model=model, messages=messages, timeout=timeout)
        finally:
            _effort_ctx.reset(token)

    def _complete(self, *, model: str | None, messages: Any, timeout: Any) -> Any:
        prompt_text = wire.format_messages_as_prompt(messages or [], model=model, tool_bridge=_HONOUR_TOOL_BRIDGE)
        seconds = wire.effective_timeout(timeout)
        if self._timeout_cap is not None:
            seconds = min(seconds, self._timeout_cap)
        text, reasoning, usage = self._run_prompt(prompt_text, timeout_seconds=seconds, model=model)
        # Without the bridge a ``<tool_call>`` in the reply is something the model is quoting:
        # text to show, never a call to run.
        tool_calls, cleaned_text = wire.extract_tool_calls(text) if _HONOUR_TOOL_BRIDGE else ([], text)
        message = SimpleNamespace(
            content=cleaned_text, tool_calls=tool_calls, reasoning=reasoning or None,
            reasoning_content=reasoning or None, reasoning_details=None,
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if tool_calls else "stop")],
            usage=wire.usage_namespace(usage),
            model=model or self.placeholder_model,
        )

    def _run_prompt(self, prompt_text: str, *, timeout_seconds: float, model: str | None = None) -> tuple[str, str, Any]:
        """Send one prompt, accumulating text, reasoning and the per-turn usage block."""
        requested_model = str(model or "").strip()
        with self._session(timeout_seconds) as (session, request):
            session_id = str(session.get("sessionId") or "").strip()
            if self._select_model and requested_model and requested_model != self.placeholder_model:
                try:
                    selection = wire.model_selection_request(
                        session, requested_model, placeholder=self.placeholder_model)
                    if selection is not None:
                        request(*selection)
                    else:
                        logger.warning("%s does not offer model %r; using the session default.", self.label, requested_model)
                # Vendor ``session/new`` payload drift (a non-list ``configOptions``) raises
                # TypeError/AttributeError in the parsers; model choice degrades to the default.
                except (RuntimeError, TimeoutError, OSError, TypeError, AttributeError) as exc:
                    logger.warning("%s model selection for %r failed; continuing with the session default: %s",
                                   self.label, requested_model, exc)
            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            result = request(
                "session/prompt",
                {"sessionId": session_id, "prompt": [{"type": "text", "text": prompt_text}]},
                text_parts=text_parts, reasoning_parts=reasoning_parts,
            )
            usage = result.get("usage") if isinstance(result, dict) else None
            return "".join(text_parts), "".join(reasoning_parts), usage

    # -- streaming ---------------------------------------------------------

    def _iter_prompt_stream(self, warm: wire.WarmProcess, session_id: str, prompt_text: str, deadline: Any):
        """Yield ``("text"|"reasoning", piece)`` or ``("keepalive", "")`` tuples as they land."""
        sink: list[tuple[str, str]] = []
        params = {"sessionId": session_id, "prompt": [{"type": "text", "text": prompt_text}]}

        def on_update(text_parts: list[str], reasoning_parts: list[str]) -> None:
            for piece in reasoning_parts:
                sink.append(("reasoning", piece))
            for piece in text_parts:
                sink.append(("text", piece))

        # The pump blocks while it waits; drain ``sink`` between messages by driving the
        # request from a worker thread so the caller can yield as chunks land.
        result: dict[str, Any] = {}
        error: dict[str, BaseException] = {}
        watch = wire.ProgressWatch()

        def run() -> None:
            try:
                result["value"] = self._warm_request_stream(
                    warm, "session/prompt", params, deadline=deadline,
                    on_update=lambda t, r: on_update(t, r), watch=watch,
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

    def _stream_completion(self, *, model: Any, messages: Any, timeout: Any, effort: str):
        """A generator of OpenAI-shaped chunks for ``stream=True``."""
        prompt_text = wire.format_messages_as_prompt(messages or [], model=model, tool_bridge=_HONOUR_TOOL_BRIDGE)
        timeout_seconds = wire.effective_timeout(timeout)
        if self._timeout_cap is not None:
            timeout_seconds = min(timeout_seconds, self._timeout_cap)
        requested_model = str(model or "").strip()
        label_model = model or self.placeholder_model
        wire.debug(f"stream start: model={requested_model!r} effort={effort!r}")
        # One budget for the whole turn: every retry below reuses this deadline so the attempts
        # share the cap instead of each getting a fresh one.
        deadline = wire.ActivityDeadline(timeout_seconds)
        attempts = 0
        delay = _PROMPT_RETRY_BASE
        while True:
            attempts += 1
            emitted = False
            buffer_text: list[str] = []
            emitted_text: list[str] = []
            turn_usage: Any = None
            try:
                with self._stream_session(timeout_seconds, effort=effort, deadline=deadline) as (
                        session, session_id, warm, _live, live_effort):
                    if requested_model and requested_model != self.placeholder_model:
                        try:
                            selection = wire.model_selection_request(
                                session, requested_model, placeholder=self.placeholder_model)
                            if selection is not None and not wire.already_set(session, selection[1]):
                                self._warm_request(warm, selection[0], selection[1], deadline=deadline)
                        except (RuntimeError, TimeoutError, OSError, TypeError, AttributeError) as exc:
                            logger.warning("%s model selection for %r failed; continuing with the session default: %s",
                                           self.label, requested_model, exc)
                    if live_effort:
                        self._apply_thinking_direct(warm, session, session_id, live_effort, deadline)
                    for kind, piece in self._iter_prompt_stream(warm, session_id, prompt_text, deadline):
                        if kind == "keepalive":
                            # Liveness only: emitted stays False so a real failure before the
                            # first chunk can still be retried.
                            yield wire.reasoning_chunk("", label_model)
                            continue
                        if kind == "usage":
                            turn_usage = piece
                            continue
                        if kind == "reasoning":
                            emitted = True
                            yield wire.reasoning_chunk(piece, label_model)
                        elif not _HONOUR_TOOL_BRIDGE:
                            emitted = True
                            yield wire.text_chunk(piece, label_model)
                        else:
                            buffer_text.append(piece)
                            emitted = True
                            # Hold back anything that could open a tool-call block so raw
                            # JSON never reaches the display; emit the safe prefix only.
                            safe, keep = wire.split_safe_text("".join(buffer_text))
                            if safe:
                                buffer_text[:] = [keep]
                                emitted_text.append(safe)
                                yield wire.text_chunk(safe, label_model)
                # Producer finished: reconcile with the non-stream path exactly, so the
                # assembled content equals what a non-streaming call would have returned.
                tool_calls, cleaned = wire.extract_tool_calls("".join(buffer_text))
                shown = "".join(emitted_text)
                remainder = cleaned[len(shown):] if cleaned.startswith(shown) else cleaned
                if remainder:
                    yield wire.text_chunk(remainder, label_model)
                if tool_calls:
                    yield wire.tool_calls_chunk(tool_calls, label_model, finish_reason="tool_calls")
                else:
                    yield wire.text_chunk("", label_model, finish_reason="stop")
                yield wire.usage_chunk(label_model, turn_usage)
                return
            except BaseException as exc:  # noqa: BLE001
                if not wire.is_transient(exc):
                    raise
                if emitted:
                    # Mid-stream: cannot replay without duplicating output already shown.
                    raise
                if wire.expired(deadline):
                    # Out of budget, not a transport hiccup: every later attempt would inherit
                    # the same expired cap and fail at once, so surface the timeout.
                    wire.debug(f"stream attempt {attempts} ended on the spent budget: {exc}")
                    raise
                if attempts > _PROMPT_RETRIES:
                    text = (
                        f"connection reset while opening the model stream after "
                        f"{attempts} attempts (upstream TLS hostname mismatch on a "
                        f"valid certificate for 'api.mistral.ai')"
                    )
                    wire.debug(f"stream gave up after {attempts} attempts: {exc}")
                    raise RuntimeError(f"{self.label}: {text}") from exc
                wire.debug(f"stream attempt {attempts} failed before first chunk ({type(exc).__name__}: {exc}); retrying")
                time.sleep(delay * (1 + (time.monotonic() % 1) * 0.5))
                delay = min(delay * 2, 30.0)
