"""The environment of every process this plugin starts. Standard library only: ``login.py`` uses it too."""

from __future__ import annotations

import os

#: The only variables handed over. Anything else, provider keys and bot tokens included, stays in Hermes.
ALLOWED = frozenset({
    # Who and where the user is, and how the CLI is found.
    "HOME", "USER", "LOGNAME", "SHELL", "PATH", "TERM", "TMPDIR", "TEMP", "TMP", "TZ",
    "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "LC_MESSAGES", "LC_COLLATE", "LC_NUMERIC", "LC_TIME", "LC_MONETARY",
    # Vibe's own folder and the CLI chosen by the user.
    "VIBE_HOME", "HERMES_VIBE_ACP_BIN",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME",
    # Vibe keeps its login in the desktop keyring, reached over the session bus.
    "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR", "XDG_CURRENT_DESKTOP",
    # Reaching Mistral from behind a proxy or a private certificate authority.
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR",
})


def child_env() -> dict[str, str]:
    return {name: value for name, value in os.environ.items() if name in ALLOWED}
