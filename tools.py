"""Hermes' tools on a Vibe session: advertise them, take each call, hand it back to Hermes.

Nothing here runs a tool. Vibe announces a call before asking permission to run it; that
announcement carries the exact name and arguments, so the client stops the Vibe turn there and
returns an ordinary OpenAI tool call. Hermes then applies its own approvals and runs it.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

_SERVER = "hermes"
_PREFIX = f"mcp_{_SERVER}."
_LIST_SCRIPT = Path(__file__).resolve().parent / "tool_list.py"
#: Calls started together are announced within milliseconds; wait this long for the last one.
_SETTLE_SECONDS = 0.3

#: Vibe settings for the child: only this plugin's tools, so its own shell, file and web tools are
#: refused by Vibe itself, and the connectors of the user's Mistral account are not loaded.
CHILD_SETTINGS = {
    "VIBE_ENABLED_TOOLS": json.dumps([f"{_SERVER}_*"]),
    "VIBE_ENABLE_CONNECTORS": "false",
    "VIBE_ENABLE_SUBAGENTS": "false",
    "VIBE_ENABLE_BACKGROUND_PROCESSES": "false",
    "VIBE_ENABLE_AUTO_APPROVE": "false",
    "VIBE_BYPASS_TOOL_PERMISSIONS": "false",
    "VIBE_DEFAULT_APPROVAL_POLICY": "ask",
    "VIBE_INCLUDE_PROJECT_CONTEXT": "false",
}

_NO_TOOLS = "No tool is available for this request: every function you can see is disabled. Answer with text only."
_POLICY = (
    "Hermes runs the tools of this session. The functions listed below are the only ones that work; every "
    "other function you can see (bash, read_file, write_file, edit, skill, file_system, search_tool_functions) "
    "is disabled, so do not call or search for them. Call a listed function inside run_typescript as "
    f"`await tools.{_PREFIX}NAME({{...}})`. Start independent calls together with Promise.all. Each call ends "
    "your turn and its result arrives in the transcript of the next one, so do not write code that depends on "
    "a result, and never write a call as text."
)

_directory: Path | None = None
_directory_lock = threading.Lock()


def _private_directory() -> Path:
    """This process's temporary folder, readable by the user only and removed when Hermes exits."""
    global _directory
    with _directory_lock:
        if _directory is None or not _directory.is_dir():
            _directory = Path(tempfile.mkdtemp(prefix="hermes-vibe-"))
            atexit.register(shutil.rmtree, _directory, ignore_errors=True)
        return _directory


def empty_workspace() -> str:
    """Where Vibe runs. It needs no project: Hermes' tools do the work, in Hermes' own directory. In the
    real one, Vibe would read the Git state, AGENTS.md and any ``.vibe`` settings and hooks by itself."""
    path = _private_directory() / "empty"
    path.mkdir(exist_ok=True)
    return str(path)


def _write_list(tools: list[dict[str, Any]]) -> Path:
    """The list as a file, one per distinct tool set."""
    payload = json.dumps(tools)
    path = _private_directory() / f"{hashlib.sha256(payload.encode()).hexdigest()[:16]}.json"
    if not path.exists():
        path.write_text(payload, encoding="utf-8")
    return path


class Toolset:
    """The tools of one request, under names Vibe can call."""

    def __init__(self, tools: Any, tool_choice: Any = None) -> None:
        self._names: dict[str, str] = {}
        self._list: list[dict[str, Any]] = []
        forced = tool_choice.get("function", {}).get("name") if isinstance(tool_choice, dict) else None
        for tool in (tools or []) if tool_choice != "none" else []:
            function = tool.get("function") or {}
            name = str(function.get("name") or "")
            if not name or (forced and name != forced):
                continue
            # Vibe calls tools from TypeScript, so a name such as ``get-info`` needs an alias.
            alias = base = re.sub(r"\W", "_", name, flags=re.ASCII)
            count = 1
            while alias in self._names:
                count += 1
                alias = f"{base}_{count}"
            self._names[alias] = name
            self._list.append({"name": alias, "description": function.get("description") or "",
                               "inputSchema": function.get("parameters") or {"type": "object", "properties": {}}})
        self._required = bool(forced) or tool_choice == "required"

    def __bool__(self) -> bool:
        return bool(self._list)

    def servers(self) -> list[dict[str, Any]]:
        """The ``mcpServers`` entry for ``session/new``."""
        if not self._list:
            return []
        return [{"name": _SERVER, "command": sys.executable, "env": [],
                 "args": ["-I", str(_LIST_SCRIPT), str(_write_list(self._list))]}]

    def instructions(self) -> str:
        """What the prompt says about tools; the schemas spare Vibe a search before every call."""
        if not self._list:
            return _NO_TOOLS
        listed = "\n\n".join(
            f"{tool['name']}: {tool['description']}\nArguments: {json.dumps(tool['inputSchema'], ensure_ascii=False)}"
            for tool in self._list)
        required = " This request requires at least one call." if self._required else ""
        return f"{_POLICY}{required}\n\n{listed}"

    def hermes_name(self, vibe_name: str) -> str | None:
        """The Hermes tool behind ``mcp_hermes.<alias>``; None for Vibe's own functions."""
        return self._names.get(vibe_name[len(_PREFIX):]) if vibe_name.startswith(_PREFIX) else None


class Handoff:
    """The Hermes calls announced during one Vibe turn."""

    def __init__(self, toolset: Toolset) -> None:
        self._toolset = toolset
        self._calls: dict[str, dict[str, Any]] = {}
        self._last = 0.0
        #: Permission requests left unanswered until the turn is stopped.
        self.held: list[Any] = []
        self.stopped = False

    def note(self, update: dict[str, Any]) -> None:
        """Record a ``tool_call`` announcement, or the final arguments of one already recorded."""
        call_id, arguments = str(update.get("toolCallId") or ""), update.get("rawInput")
        kind = update.get("sessionUpdate")
        if self.stopped or not call_id:
            return
        if kind == "tool_call":
            name = self._toolset.hermes_name(str((update.get("_meta") or {}).get("tool_name") or ""))
            if name:
                self._calls[call_id] = {"name": name, "arguments": arguments or {}}
                self._last = time.monotonic()
        elif kind == "tool_call_update" and call_id in self._calls and arguments:
            self._calls[call_id]["arguments"] = arguments

    def owns(self, params: dict[str, Any]) -> bool:
        return not self.stopped and (params.get("toolCall") or {}).get("toolCallId") in self._calls

    def ready(self) -> bool:
        return bool(self._calls) and not self.stopped and time.monotonic() - self._last >= _SETTLE_SECONDS

    def calls(self) -> list[tuple[str, str, str]]:
        """``(id, name, JSON arguments)`` in the order Vibe announced them."""
        return [(call_id, call["name"], json.dumps(call["arguments"], ensure_ascii=False))
                for call_id, call in self._calls.items()]
