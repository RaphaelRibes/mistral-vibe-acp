"""Wire-format pieces of the ``vibe-acp`` client: prompt shaping, parsing, deadlines.

Everything here is plain ACP/OpenAI-shape conversion with no Hermes imports, so the package
can be admitted by ``hermes plugins validate --require-sdk`` (public SDK only) and stays
independent of core internals. ``client.py`` owns the process and the JSON-RPC session.
"""

from __future__ import annotations

import collections
import contextlib
import json
import logging
import os
import queue
import threading
import time
from types import SimpleNamespace
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_SECONDS = 900.0
_ROLE_LABELS = {"system": "System", "user": "User", "assistant": "Assistant", "context": "Context"}
_PROMPT_PREAMBLE = "You are the model behind Hermes, an agent that runs tools for its user."
INITIALIZE_PARAMS = {
    "protocolVersion": 1,
    "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}},
    "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"},
}

#: Forced thinking level; wins over everything else when set.
THINKING_ENV = "HERMES_VIBE_ACP_THINKING"
#: Append protocol traces to this file when set.
DEBUG_ENV = "HERMES_VIBE_ACP_DEBUG"

#: Vibe's own level vocabulary, weakest first ("off" and "none" are both "no reasoning").
THINKING_LADDER = ("off", "none", "low", "medium", "high", "xhigh", "max")
THINKING_ALIASES = {"minimal": "low", "ultra": "max"}

# Silence tolerated while the ACP agent works before the stream pump stamps it alive again.
# vibe-acp sends no notification between a tool_call and its tool_call_update, so without this
# a 60s shell command reads as a dead stream.
HEARTBEAT_SECONDS = float(os.getenv("HERMES_VIBE_ACP_HEARTBEAT") or 12.0)
#: Wire silence tolerated while the child has no tool call open.
ACP_IDLE_SECONDS = float(os.getenv("HERMES_VIBE_ACP_IDLE") or 300.0)
#: Hard wall clock for one prompt however chatty the child is (below the gateway's 3600s).
ACP_MAX_SECONDS = float(os.getenv("HERMES_VIBE_ACP_MAX") or 2700.0)

#: Markers that say "try again" rather than "your request is bad".
TRANSIENT_MARKERS = (
    "certificate_verify_failed",
    "ssl:",
    "ssl handshake",
    "connecterror",
    "remote protocol error",
    "remoteprotocolerror",
    "connection reset",
    "connection aborted",
    "broken pipe",
    "timed out",
    "timeout",
    "peer closed connection",
    "connectionerror",
    "network is unreachable",
    "temporary failure in name resolution",
    "connection refused",
    "readerror",
)


def debug(message: str) -> None:
    """Append one line to ``HERMES_VIBE_ACP_DEBUG`` when that names a file."""
    path = (os.getenv(DEBUG_ENV) or "").strip()
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%H:%M:%S')} {message}\n")
    except OSError:
        pass


def effort_from(value: Any) -> str:
    """A lower-case effort word read from a string or the usual request mappings."""
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, dict):
        for key in ("effort", "reasoning_effort", "level", "thinking"):
            if found := effort_from(value.get(key)):
                return found
    return ""


def requested_effort(reasoning_effort: Any, extra_body: Any) -> str:
    """The thinking level this call asks for: the shell override, then the request itself."""
    for value in (os.getenv(THINKING_ENV), reasoning_effort, extra_body):
        if found := effort_from(value):
            return found
    return ""


def pick_level(effort: str, allowed: list[str]) -> str:
    """The advertised level closest to ``effort``: verbatim, else the nearest weaker one.

    The agent's own option list is authoritative (a model offers a narrowed set), so an
    unsupported level is clamped down rather than sent and rejected.
    """
    level = THINKING_ALIASES.get(effort, effort)
    if not allowed:
        return level
    if level in allowed:
        return level
    if level in THINKING_LADDER:
        rank = THINKING_LADDER.index(level)
        for weaker in reversed(THINKING_LADDER[: rank + 1]):
            if weaker in allowed:
                return weaker
        for stronger in THINKING_LADDER[rank + 1:]:
            if stronger in allowed:
                return stronger
    return ""


def is_transient(exc: BaseException) -> bool:
    """True when ``exc`` looks like a transport hiccup worth retrying.

    Deliberately excludes plain ``RuntimeError`` from the ACP agent itself (bad model,
    refused config, a malformed request): retrying those would only repeat the same failure
    and burn the plan's allowance.
    """
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in TRANSIENT_MARKERS)


def exhausted_message(attempts: int, exc: BaseException) -> str:
    """What to report once the retries are spent: the real cause, worded as a connection failure.

    Hermes reads certificate wording as a permanent local fault and benches the provider for ten
    minutes, which is wrong for a handshake that broke on the way, so that wording is paraphrased.
    """
    cause = str(exc)
    if "certificate" in cause.lower():
        cause = "the TLS handshake with Mistral failed"
    return f"connection error after {attempts} attempts: {cause}"


def effective_timeout(timeout: Any) -> float:
    """Normalise a float or httpx.Timeout-like object to wall-clock seconds (largest wins)."""
    if isinstance(timeout, (int, float)):
        return float(timeout)
    candidates = [getattr(timeout, attr, None) for attr in ("read", "write", "connect", "pool", "timeout")]
    return max((float(v) for v in candidates if isinstance(v, (int, float))), default=_DEFAULT_TIMEOUT_SECONDS)


def usage_namespace(usage: Any) -> SimpleNamespace:
    """Map an ACP ``PromptResponse.usage`` payload onto the OpenAI usage shape Hermes meters.

    ACP reports per-turn deltas (``inputTokens`` / ``outputTokens`` / ``cachedReadTokens``).
    An agent that sends no usage keeps the zero shape, so a missing block never invents tokens.
    """
    source = usage if isinstance(usage, dict) else {}

    def value(*keys: str) -> int:
        for key in keys:
            raw = source.get(key)
            if raw is not None:
                try:
                    return max(0, int(raw))
                except (TypeError, ValueError):
                    return 0
        return 0

    prompt = value("inputTokens", "input_tokens")
    completion = value("outputTokens", "output_tokens")
    total = value("totalTokens", "total_tokens") or prompt + completion
    cached = value("cachedReadTokens", "cached_read_tokens", "cachedInputTokens", "cached_input_tokens")
    return SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=total,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


# -- prompt shaping ------------------------------------------------------------------------


def _render_message_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, dict):
        if "text" in content:
            return str(content.get("text") or "").strip()
        return content["content"].strip() if isinstance(content.get("content"), str) else json.dumps(content, ensure_ascii=True)
    if isinstance(content, list):
        parts = [item if isinstance(item, str) else item["text"].strip() for item in content if isinstance(item, str)
                 or (isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip())]
        return "\n".join(parts).strip()
    return str(content).strip()


def _render_calls(message: dict[str, Any]) -> list[str]:
    """The tool calls of an assistant message. Without them a result has no visible cause, and
    the model runs the same command again."""
    rendered = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        rendered.append(f"Assistant called {function.get('name')} [{call.get('id')}]:\n{function.get('arguments') or '{}'}")
    return rendered


def format_messages_as_prompt(messages: list[dict[str, Any]], tool_instructions: str) -> str:
    """Render the OpenAI conversation as one ACP prompt.

    The tool list comes first and the transcript only grows at its end, so consecutive calls share
    a cached prefix. Deliberately no "requested model" line: the model is applied through the ACP
    session, and a prompt-text mention makes a substituted backend model falsely self-identify as
    the requested one.
    """
    transcript: list[str] = []
    for message in (m for m in messages if isinstance(m, dict)):
        role = str(message.get("role") or "unknown").strip().lower()
        rendered = _render_message_content(message.get("content"))
        if role == "tool":
            transcript.append(f"Result of [{message.get('tool_call_id')}]:\n{rendered or '(empty)'}")
            continue
        if rendered:
            transcript.append(f"{_ROLE_LABELS.get(role, 'Context')}:\n{rendered}")
        transcript += _render_calls(message)
    return "\n\n".join((
        _PROMPT_PREAMBLE, tool_instructions, "Conversation transcript:", *transcript,
        "End of transcript. Continue as the assistant. Calls that have a result above already ran: use the "
        "result and do not repeat them.",
    ))


# -- chunk builders -----------------------------------------------------------------------


def _delta(*, content: Any = None, reasoning: Any = None, tool_calls: Any = None, finish_reason: Any = None):
    return SimpleNamespace(
        choices=[SimpleNamespace(index=0, delta=SimpleNamespace(
            role="assistant", content=content, tool_calls=tool_calls,
            reasoning_content=reasoning, reasoning=reasoning,
            refusal=None, model_extra=None,
        ), finish_reason=finish_reason)],
        model="", usage=None,
    )


def text_chunk(text: str, model: Any, finish_reason: Any = None):
    chunk = _delta(content=text or None, finish_reason=finish_reason)
    chunk.model = model or ""
    return chunk


def tool_calls(calls: list[tuple[str, str, str]]) -> list[SimpleNamespace]:
    return [SimpleNamespace(index=index, id=call_id, type="function",
                            function=SimpleNamespace(name=name, arguments=arguments))
            for index, (call_id, name, arguments) in enumerate(calls)]


def tool_calls_chunk(calls: list[tuple[str, str, str]], model: Any):
    chunk = _delta(tool_calls=tool_calls(calls))
    chunk.model = model or ""
    return chunk


def reasoning_chunk(text: str, model: Any):
    chunk = _delta(reasoning=text)
    chunk.model = model or ""
    return chunk


def usage_chunk(model: Any, usage: Any = None):
    """Final chunk carrying this turn's tokens, as ACP reported them."""
    return SimpleNamespace(choices=[], model=model or "", usage=usage_namespace(usage))


# -- model selection ----------------------------------------------------------------------


def _enabled_ids(entries: Any, key: str) -> list[str]:
    """Ordered unique ids of the entries ``vibe-acp`` advertises."""
    seen: set[str] = set()
    result: list[str] = []
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        value = str(entry.get(key) or "").strip()
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def option_values(session: dict[str, Any], option_id: str) -> list[str]:
    """The values ``session/new`` offers for one config option; empty when it has no such option."""
    for option in session.get("configOptions") or []:
        if isinstance(option, dict) and option.get("id") == option_id:
            return _enabled_ids(option.get("options"), "value")
    return []


def _model_option(session: dict[str, Any]) -> dict[str, Any] | None:
    return next((option for option in (session.get("configOptions") or []) if isinstance(option, dict)
                 and "model" in (option.get("category"), option.get("id"))), None)


def session_model_ids(session: dict[str, Any]) -> list[str]:
    """Account-authorized model ids advertised by ``session/new`` in ACP v1 or its legacy extension."""
    if option := _model_option(session):
        return _enabled_ids(option.get("options"), "value")
    return _enabled_ids((session.get("models") or {}).get("availableModels"), "modelId")


def model_selection_request(
    session: dict[str, Any], requested_model: str, *, placeholder: str = "",
) -> tuple[str, dict[str, str]] | None:
    """ACP request selecting ``requested_model``, or None when the session cannot offer it.

    The stable v1 ``session/set_config_option`` is preferred; a session advertising no model
    option falls back to the pre-stabilisation ``session/set_model``. A reported model list is
    authoritative: unknown ids and the provider's placeholder are never sent.
    """
    session_id = str(session.get("sessionId") or "").strip()
    requested_model = str(requested_model or "").strip()
    if not session_id or not requested_model or requested_model == placeholder:
        return None
    if option := _model_option(session):
        if requested_model not in _enabled_ids(option.get("options"), "value"):
            return None
        return "session/set_config_option", {
            "sessionId": session_id, "configId": str(option.get("id") or "model"), "value": requested_model,
        }
    available = _enabled_ids((session.get("models") or {}).get("availableModels"), "modelId")
    if available and requested_model not in available:
        return None
    return "session/set_model", {"sessionId": session_id, "modelId": requested_model}


def already_set(session: dict[str, Any], params: dict[str, Any]) -> bool:
    """True when this ``set_config_option`` would not change the session's state."""
    config_id = str(params.get("configId") or "").strip()
    value = str(params.get("value") or "").strip()
    if not config_id or not value:
        return False
    for option in session.get("configOptions") or []:
        if isinstance(option, dict) and str(option.get("id") or "") == config_id:
            current = str(option.get("currentValue") or option.get("current_value") or "").strip()
            return bool(current) and current == value
    return False


# -- deadlines and progress ---------------------------------------------------------------


class ActivityDeadline:
    """A prompt budget that measures silence, not elapsed time.

    Hermes hands the client one wall-clock timeout per call, and a total-elapsed bound is
    wrong for an agent child that runs its own tools: turns lasting 1685s answered fine while
    others were killed at 900s mid-answer. So the deadline restarts on every wire event and
    for as long as a tool call is open, while ``_cap`` still bounds a child that keeps
    emitting without ever finishing (a reasoning loop).
    """

    __slots__ = ("when", "_idle", "_cap")

    def __init__(self, base_seconds: float, cap_at: float | None = None) -> None:
        base = base_seconds if base_seconds and base_seconds > 0 else ACP_IDLE_SECONDS
        self._idle = min(base, ACP_IDLE_SECONDS)
        # A caller asking for less than one idle window keeps the tighter bound (auxiliary
        # one-shots); anything longer may run until the hard cap.
        ceiling = base if base < ACP_IDLE_SECONDS else max(base, ACP_MAX_SECONDS)
        now = time.monotonic()
        # A retry hands the first attempt's cap back in, so a turn that keeps failing spends
        # one budget rather than one per attempt.
        self._cap = cap_at if cap_at is not None else now + ceiling
        self.when = min(now + self._idle, self._cap)

    def touch(self) -> None:
        """Stamp progress: the child is still working on this request."""
        self.when = min(time.monotonic() + self._idle, self._cap)

    def expired(self) -> bool:
        return time.monotonic() >= self.when


def expired(deadline: Any) -> bool:
    if isinstance(deadline, ActivityDeadline):
        return deadline.expired()
    return time.monotonic() >= float(deadline)


def touch(deadline: Any) -> None:
    if isinstance(deadline, ActivityDeadline):
        deadline.touch()


class ProgressWatch:
    """Wire-level "the child is working" signal for the stream heartbeat.

    vibe-acp announces a tool with one tool_call notification and stays silent until the
    matching tool_call_update closes it, so a long shell command is indistinguishable from a
    dead stream to a client that counts only text and thought chunks. Track the open calls
    (plus a short grace window after any notification) and keep the stream alive only while
    work is actually in flight, never for a wedged child with nothing running.
    """

    GRACE_SECONDS = 20.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open: set[str] = set()
        self._last_event = time.monotonic()

    def note_event(self, kind: str, update: dict[str, Any]) -> None:
        call_id = str(update.get("toolCallId") or update.get("tool_call_id") or "").strip()
        status = str(update.get("status") or "").strip().lower()
        with self._lock:
            self._last_event = time.monotonic()
            if not call_id:
                return
            if kind == "tool_call" or status in ("", "pending", "in_progress"):
                self._open.add(call_id)
            elif status in ("completed", "failed", "cancelled", "canceled"):
                self._open.discard(call_id)

    def busy(self) -> bool:
        with self._lock:
            return bool(self._open) or (time.monotonic() - self._last_event) < self.GRACE_SECONDS


class WarmProcess:
    """A ``vibe-acp`` child that already answered ``initialize``.

    One pump thread per stream drains the pipes for the life of the process, so a pooled
    process leaves nothing behind for the next session to read.
    """

    def __init__(self, proc: Any, cwd: str, key: tuple) -> None:
        self.proc = proc
        self.cwd = cwd
        #: Command, arguments and directory it was started with; only an equal request reuses it.
        self.key = key
        self.last_used = time.monotonic()
        self.inbox: queue.Queue[dict[str, Any]] = queue.Queue()
        self.stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
        self._ids = iter(range(1, 1 << 62))
        threading.Thread(target=self._pump_stdout, daemon=True).start()
        threading.Thread(target=self._pump_stderr, daemon=True).start()

    def next_id(self) -> int:
        return next(self._ids)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def _pump_stdout(self) -> None:
        for line in self.proc.stdout or ():
            line = line.strip()
            if not line:
                continue
            try:
                self.inbox.put(json.loads(line))
            except Exception:
                self.inbox.put({"raw": line})

    def _pump_stderr(self) -> None:
        for line in self.proc.stderr or ():
            self.stderr_tail.append(line.rstrip("\n"))

    def stop(self) -> None:
        try:
            self.proc.terminate()
            self.proc.wait(timeout=2)
        except Exception:
            with contextlib.suppress(Exception):
                self.proc.kill()
