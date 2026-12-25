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
import re
import threading
import time
from types import SimpleNamespace
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_SECONDS = 900.0
_ROLE_LABELS = {"system": "System", "user": "User", "assistant": "Assistant", "tool": "Tool", "context": "Context"}
_PROMPT_PREAMBLE = (
    "You are being used as the active ACP agent backend for Hermes.",
    "Use ACP capabilities to complete tasks.",
)
_TOOL_BRIDGE_PREAMBLE = (
    "IMPORTANT: If you take an action with a tool, you MUST output tool calls using "
    "<tool_call>{...}</tool_call> blocks with JSON exactly in OpenAI function-call shape.",
    "If no tool is needed, answer normally.",
)
INITIALIZE_PARAMS = {
    "protocolVersion": 1,
    "clientCapabilities": {"fs": {"readTextFile": True, "writeTextFile": True}},
    "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"},
}

#: Forced thinking level; wins over everything else when set.
THINKING_ENV = "HERMES_VIBE_ACP_THINKING"
#: ``approve`` answers permission requests with the first allow option; anything else declines.
PERMISSION_ENV = "HERMES_VIBE_ACP_PERMISSION"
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


def permissions_approved() -> bool:
    """True only when the operator opted in explicitly; declining is the default."""
    return (os.getenv(PERMISSION_ENV) or "").strip().lower() == "approve"


def is_transient(exc: BaseException) -> bool:
    """True when ``exc`` looks like a transport hiccup worth retrying.

    Deliberately excludes plain ``RuntimeError`` from the ACP agent itself (bad model,
    refused config, a malformed request): retrying those would only repeat the same failure
    and burn the plan's allowance.
    """
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in TRANSIENT_MARKERS)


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


# -- prompt shaping and tool-call parsing -------------------------------------------------

# The streaming path must never show raw tool-call JSON: hold back from the first
# ``<tool_call`` (and any prefix of it that could still become one).
_TOOL_BLOCK_OPEN = "<tool_call"
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TOOL_CALL_JSON_RE = re.compile(
    r"\{\s*\"id\"\s*:\s*\"[^\"]+\"\s*,\s*\"type\"\s*:\s*\"function\"\s*,\s*\"function\"\s*:\s*\{.*?\}\s*\}",
    re.DOTALL,
)
_TOOL_CALL_CONTRACT = (
    "Available tools (OpenAI function schema). "
    "When using a tool, emit ONLY <tool_call>{...}</tool_call> with one JSON object "
    "containing id/type/function{name,arguments}. arguments must be a JSON string."
)


def split_safe_text(text: str) -> tuple[str, str]:
    """``(safe, keep)``: text safe to display now, and the tail to hold back."""
    index = text.find(_TOOL_BLOCK_OPEN)
    if index != -1:
        return text[:index], text[index:]
    for size in range(min(len(_TOOL_BLOCK_OPEN) - 1, len(text)), 0, -1):
        if _TOOL_BLOCK_OPEN.startswith(text[-size:]):
            return text[:-size], text[-size:]
    return text, ""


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


def _tool_specs(tools: Any) -> list[dict[str, Any]]:
    """Flatten OpenAI ``tools`` into ``{name, description, parameters}``; malformed entries are skipped."""
    specs: list[dict[str, Any]] = []
    for tool in tools or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        name = fn.get("name") if isinstance(fn, dict) else None
        if isinstance(name, str) and name.strip():
            specs.append({"name": name.strip(), "description": fn.get("description", ""),
                          "parameters": fn.get("parameters", {})})
    return specs


def _tool_bridge_sections(tools: Any, tool_choice: Any) -> list[str]:
    """Prompt sections carrying forwarded tool schemas + choice hint (debugging only)."""
    sections: list[str] = []
    if specs := _tool_specs(tools):
        sections.append(_TOOL_CALL_CONTRACT + "\n" + json.dumps(specs, ensure_ascii=False))
    if tool_choice is not None:
        sections.append(f"Tool choice hint: {json.dumps(tool_choice, ensure_ascii=False)}")
    return sections


def format_messages_as_prompt(
    messages: list[dict[str, Any]], model: str | None = None, tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None, tool_bridge: bool = False,
) -> str:
    """Render the OpenAI conversation as one ACP prompt.

    Deliberately no "requested model" line: the model is applied through the ACP session, and
    a prompt-text mention makes a substituted backend model falsely self-identify as the
    requested one. The ``<tool_call>`` contract and the tool schemas travel only when
    ``HERMES_VIBE_ACP_TOOL_BRIDGE=1``: Vibe runs its own toolset and rejects the text bridge.
    """
    sections: list[str] = [*_PROMPT_PREAMBLE]
    if tool_bridge:
        sections += [*_TOOL_BRIDGE_PREAMBLE, *_tool_bridge_sections(tools, tool_choice)]
    transcript: list[str] = []
    for message in (m for m in messages if isinstance(m, dict)):
        role = str(message.get("role") or "unknown").strip().lower()
        if rendered := _render_message_content(message.get("content")):
            transcript.append(f"{_ROLE_LABELS.get(role, 'Context')}:\n{rendered}")
    if transcript:
        sections.append("Conversation transcript:\n\n" + "\n\n".join(transcript))
    sections.append("Continue the conversation from the latest user request.")
    return "\n\n".join(section.strip() for section in sections if section and section.strip())


def _tool_call(*, call_id: str, name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(name=name, arguments=arguments))


def _parse_tool_call(raw_json: str, ordinal: int) -> SimpleNamespace | None:
    """One ``<tool_call>`` JSON body to a tool call, or None when malformed."""
    try:
        obj = json.loads(raw_json)
    except Exception:
        return None
    fn = obj.get("function") if isinstance(obj, dict) else None
    name = fn.get("name") if isinstance(fn, dict) else None
    if not isinstance(name, str) or not name.strip():
        return None
    arguments = fn.get("arguments", "{}")
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    call_id = obj.get("id")
    if not isinstance(call_id, str) or not call_id.strip():
        call_id = f"acp_call_{ordinal}"
    return _tool_call(call_id=call_id, name=name.strip(), arguments=arguments)


def extract_tool_calls(text: str) -> tuple[list[SimpleNamespace], str]:
    """Pull ``<tool_call>`` blocks out of a reply to ``(tool_calls, cleaned_text)``.

    The bare-JSON fallback runs only when no XML block parsed, and consumed blocks are removed
    so the assistant message never shows raw JSON.
    """
    if not isinstance(text, str) or not text.strip():
        return [], ""
    extracted: list[SimpleNamespace] = []
    spans: list[tuple[int, int]] = []
    for pattern, group in ((_TOOL_CALL_BLOCK_RE, 1), (_TOOL_CALL_JSON_RE, 0)):
        for match in pattern.finditer(text):
            call = _parse_tool_call(match.group(group), len(extracted) + 1)
            if call is not None:
                extracted.append(call)
            spans.append((match.start(), match.end()))
        if extracted:
            break
    if not spans:
        return extracted, text.strip()
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    parts: list[str] = []
    cursor = 0
    for start, end in merged:
        if cursor < start:
            parts.append(text[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(text):
        parts.append(text[cursor:])
    cleaned = "\n".join(part.strip() for part in parts if part and part.strip()).strip()
    return extracted, cleaned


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


def reasoning_chunk(text: str, model: Any):
    chunk = _delta(reasoning=text)
    chunk.model = model or ""
    return chunk


def tool_calls_chunk(tool_calls: Any, model: Any, finish_reason: Any = "tool_calls"):
    deltas = [
        SimpleNamespace(
            index=index, id=getattr(call, "id", None), type=getattr(call, "type", "function"),
            function=SimpleNamespace(name=getattr(call.function, "name", None),
                                     arguments=getattr(call.function, "arguments", None)),
        )
        for index, call in enumerate(tool_calls)
    ]
    chunk = _delta(tool_calls=deltas, finish_reason=finish_reason)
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

    def __init__(self, proc: Any, cwd: str) -> None:
        self.proc = proc
        self.cwd = cwd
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
