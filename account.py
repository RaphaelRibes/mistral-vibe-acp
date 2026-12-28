"""Whether Vibe is signed in, as Vibe itself reports it. No credential is read here."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

#: How long an answer is trusted. Signed out expires fast, so a new sign-in shows up at once.
_FRESH_SECONDS = {True: 300.0, False: 5.0}

_lock = threading.Lock()
_signed_in: bool | None = None
_checked_at = 0.0
_checking = False


def note(signed_in: bool) -> None:
    """Record what Vibe just showed; every model call does, so checks are rare while it is in use."""
    global _signed_in, _checked_at
    with _lock:
        _signed_in, _checked_at = signed_in, time.monotonic()


def last_known(check: Callable[[], Any]) -> bool | None:
    """The last answer, without waiting. A stale one is refreshed by ``check`` in the background."""
    global _checking
    with _lock:
        stale = _signed_in is None or time.monotonic() - _checked_at > _FRESH_SECONDS[_signed_in]
        start = stale and not _checking
        _checking = _checking or start
        known = _signed_in

    def run() -> None:
        global _checking
        try:
            check()
        finally:
            with _lock:
                _checking = False

    if start:
        threading.Thread(target=run, name="vibe-acp-status", daemon=True).start()
    return known
