"""Sign in to Mistral through Vibe: ``python login.py <vibe-acp command>``.

Vibe's own ``--setup`` is a full-screen menu, which the Hermes app cannot run. Vibe also offers its
browser sign-in over ACP: it returns a link, waits for the user, and stores the credential itself.
This script prints and opens that link; it never receives the credential. Exit status 0 means signed in.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from environment import child_env  # noqa: E402

_METHOD = "browser-auth-delegated"
#: Vibe's message when it stopped asking Mistral, and how long until Mistral answers again.
_INTERRUPTED = "status could not be retrieved"
_RESUME_SECONDS = 20.0


class LoginError(Exception):
    pass


def _call(process: Any, request_id: int, method: str, params: dict[str, Any]) -> dict[str, Any]:
    process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}) + "\n")
    process.stdin.flush()
    for line in process.stdout:
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict) or message.get("id") != request_id or "method" in message:
            continue
        if "error" in message:
            raise LoginError((message["error"] or {}).get("message") or "Vibe refused the sign-in.")
        return message.get("result") or {}
    raise LoginError("Vibe stopped before the sign-in finished.")


def _open(url: str) -> None:
    """Open the link, unless only a text browser could: it would take over the terminal."""
    if sys.platform == "darwin" or any(os.environ.get(k) for k in ("BROWSER", "DISPLAY", "WAYLAND_DISPLAY")):
        try:
            webbrowser.open(url)
        except (webbrowser.Error, OSError):
            pass  # the link is on screen


def _finish(process: Any, attempt_id: Any) -> dict[str, Any]:
    """Wait for the user. Vibe asks Mistral every 3 s, more often than Mistral allows, and gives up after
    about 45 s; it keeps the attempt, so resume it until it is approved, denied or expired."""
    for request_id in itertools.count(100):
        try:
            return _call(process, request_id, "authenticate", {
                "methodId": _METHOD, "_meta": {"action": "complete", "attemptId": attempt_id}})
        except LoginError as exc:
            if _INTERRUPTED not in str(exc):
                raise
            time.sleep(_RESUME_SECONDS)
    raise AssertionError("unreachable")


def sign_in(command: list[str]) -> None:
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               text=True, encoding="utf-8", env=child_env())
    try:
        offered = _call(process, 1, "initialize", {
            "protocolVersion": 1, "clientCapabilities": {"_meta": {_METHOD: True}},
            "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "1"}})
        if _METHOD not in [method.get("id") for method in offered.get("authMethods") or []]:
            raise LoginError("This Vibe has no browser sign-in. Run `vibe --setup` in a terminal instead.")
        # ACP hands Vibe only the fields inside ``_meta``; beside it they are dropped without an error.
        started = _call(process, 2, "authenticate", {"methodId": _METHOD, "_meta": {"action": "start"}})
        attempt = (started.get("_meta") or {}).get(_METHOD) or {}
        url = str(attempt.get("signInUrl") or "")
        if not url.startswith("https://"):
            raise LoginError("Vibe returned no sign-in link.")
        print(f"Open this link to sign in to Mistral:\n{url}\n", flush=True)
        _open(url)
        print("Waiting for the sign-in in your browser...", flush=True)
        finished = _finish(process, attempt.get("attemptId"))
        if ((finished.get("_meta") or {}).get(_METHOD) or {}).get("status") != "completed":
            raise LoginError("Vibe did not finish the sign-in. Run `vibe --setup` in a terminal instead.")
        if not _call(process, 3, "_auth/status", {}).get("authenticated"):
            raise LoginError("Vibe did not keep the sign-in. Run `vibe --setup` in a terminal instead.")
    finally:
        process.terminate()
        process.communicate()


def main() -> int:
    try:
        sign_in(sys.argv[1:])
    except KeyboardInterrupt:
        return 130
    except (LoginError, OSError) as exc:
        print(exc, flush=True)
        return 1
    print("Signed in to Mistral.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
