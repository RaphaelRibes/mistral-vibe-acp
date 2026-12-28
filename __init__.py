"""Mistral models through Mistral's own Vibe agent, over ACP (``vibe-acp``).

Hermes spawns Mistral's ``vibe-acp`` CLI, opens a session, selects the requested model and
sends the conversation as one prompt. Because the model request is made by Mistral's own
client, usage draws the signed-in plan's Vibe allowance rather than API credits. Mistral
support confirmed that property on 2026-11-25 (see
https://github.com/huaxel/pi-vibe-acp/blob/main/docs/metering.md). **Coverage is not
guaranteed by Mistral and may bill as pay-as-you-go.** You supply no API key: the
credential is the one Vibe saved at sign-in, and this plugin never reads it.

Two gaps in Hermes' generic ACP transport had to be closed here:

* ``vibe-acp`` advertises a ``thinking`` session config option (category ``thought_level``).
  Hermes forwards a provider's reasoning level only through
  ``ProviderProfile.build_api_kwargs_extras``, so the default profile drops it and Vibe keeps
  its own default (``max``, the most expensive setting). This profile returns the level as a
  top-level ``reasoning_effort`` kwarg and the client applies it with
  ``session/set_config_option`` right before the prompt.
* The stock client spawns a process, runs ``initialize`` and ``session/new``, then kills it:
  ~3.5 s of setup per model call, paid again on every tool round trip. ``client.py`` keeps
  the process warm: one spawn plus ``initialize`` for the whole session, then only
  ``session/new`` per call (0.18 s warm against 0.82 s cold on the author's machine).

Packaging rules this module follows (catalog admission):

* only public ``hermes_sdk`` imports, no Hermes core modules;
* ``plugin = hermes_sdk.Plugin()`` with ``plugin.model_provider(...)``, not ``register(ctx)``;
* Vibe's own tools are off; Hermes runs every tool call under its own approvals (``tools.py``);
* no self-updater, no bundled binary, no credential file access.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import hermes_sdk
from hermes_sdk.providers import ProviderProfile

from . import account
from .client import VibeACPClient, launcher
from .protocol import effort_from

logger = logging.getLogger(__name__)

#: Fallback list mirroring `vibe-acp` session/new on 2026-12-25 (Vibe 3.2.x); the live
#: session advertisement wins whenever discovery succeeds.
_MODELS = (
    "mistral-large-4-0",
    "mistral-5-0-flash",
    "mistral-5-0-nano",
    "zai-glm-5-3",
    "zai-glm-5-3-flash",
    "deepseek-v4-1-flash-1017",
)

# Every model Vibe serves here exposes thinking levels (Vibe's catalog: large =
# low/medium/high, glm = low/high/max, deepseek = none/low/high/max), so Hermes may offer an
# effort for them instead of hiding it.
_MODEL_CAPS: dict[str, dict[str, Any]] = {
    # Windows from Vibe's own model catalog (max_context_length), read on 2026-12-25.
    "mistral-large-4-0": {"context_window": 1_048_576, "supports_tools": True, "supports_reasoning": True},
    "mistral-5-0-flash": {"context_window": 1_048_576, "supports_tools": True, "supports_reasoning": True},
    "mistral-5-0-nano": {"context_window": 1_048_576, "supports_tools": True, "supports_reasoning": True},
    "zai-glm-5-3": {"context_window": 1_048_576, "supports_tools": True, "supports_reasoning": True},
    "zai-glm-5-3-flash": {"context_window": 1_048_576, "supports_tools": True, "supports_reasoning": True},
    "deepseek-v4-1-flash-1017": {"context_window": 1_048_576, "supports_tools": True, "supports_reasoning": True},
}

_FETCH_TTL_SECONDS = 600.0
#: How long Vibe gets to download the account's models when its first list is shorter than ours.
_SHORT_LIST_SECONDS = 3.0
_fetch_cache: tuple[float, list[str] | None] = (0.0, None)


class VibeACPProfile(ProviderProfile):
    """The registered profile: identity, aliases, thinking forwarding and the client factory."""

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, **context: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Forward Hermes' reasoning level as a top level ``reasoning_effort`` kwarg.

        Without this hook the transport drops the effort entirely (its default is
        ``({}, {})``), so ``--reasoning`` and per-model overrides never reached the client and
        Vibe silently kept its own default, ``max``.
        """
        if not isinstance(reasoning_config, dict):
            return {}, {}
        if reasoning_config.get("enabled") is False:
            return {}, {"reasoning_effort": "off"}
        effort = effort_from(reasoning_config)
        return ({}, {"reasoning_effort": effort}) if effort else ({}, {})

    def create_client(self, **client_kwargs: Any) -> Any:
        """Build the ACP client; ``HERMES_VIBE_ACP_COMMAND`` still wins over the launcher."""
        if not os.getenv("HERMES_VIBE_ACP_COMMAND"):
            client_kwargs["command"] = launcher()
        return VibeACPClient(**client_kwargs)

    def setup_status(self, **kwargs: Any) -> dict[str, Any]:
        """Ask Vibe whether an account is signed in. ``hermes model`` signs in and asks again."""
        del kwargs
        status = {"available": True, "logged_in": False, "plan": None, "login_command": [launcher(), *_login_args()]}
        client = VibeACPClient(command=launcher(), base_url=self.base_url)
        try:
            status["logged_in"] = client.sign_in_status()
            status["detail"] = "Signed in to Mistral" if status["logged_in"] else "Not signed in to Mistral"
        except Exception as exc:
            status["detail"] = str(exc)
            status["available"] = "not found" not in str(exc) and "Could not start" not in str(exc)
        finally:
            client.close()
        return status

    def external_auth_evidence(self) -> tuple[bool, str | None]:
        """The last status Vibe gave, without waiting for a process; unverified until the first answer."""
        known = account.last_known(self.setup_status)
        return bool(known), "Vibe sign-in" if known else None

    def missing_credentials_hint(self) -> str:
        return VibeACPClient.auth_required_hint

    def missing_command_hint(self) -> str:
        return VibeACPClient.missing_command_hint

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 60.0
    ) -> list[str] | None:
        """Ask `vibe-acp` for the models this account can select (no inference)."""
        global _fetch_cache
        cached_at, cached = _fetch_cache
        if cached and (time.time() - cached_at) < _FETCH_TTL_SECONDS:
            return list(cached)
        try:
            client = VibeACPClient(command=launcher(), base_url=self.base_url)
            try:
                models = client.list_models(timeout_seconds=timeout)
                if len(models) < len(_MODELS):
                    # Right after a first sign-in Vibe lists its built-in models until it has the account's own.
                    time.sleep(_SHORT_LIST_SECONDS)
                    models = client.list_models(timeout_seconds=timeout)
            finally:
                client.close()
        except Exception:
            logger.debug("vibe-acp model discovery failed; using the fallback list", exc_info=True)
            return None
        if models:
            _fetch_cache = (time.time(), list(models))
        return models or None


def _login_args() -> tuple[str, ...]:
    """Our launcher's browser sign-in; a command the user chose only knows Vibe's own ``--setup``."""
    return ("--setup",) if os.getenv("HERMES_VIBE_ACP_COMMAND") else ("login",)


def _profile(services: hermes_sdk.ModelServices) -> ProviderProfile:
    """Build the profile for this model-provider package (the SDK entry point)."""
    del services  # this package stores nothing and reads no declared secret
    return VibeACPProfile(
        name="mistral-vibe-acp",
        aliases=("vibe-acp", "vibe-acp-agent"),
        display_name="Mistral Vibe (ACP, plan)",
        description=(
            "Mistral models through the signed-in Vibe client. Subscription coverage is not "
            "guaranteed and may bill as pay-as-you-go."
        ),
        signup_url="https://chat.mistral.ai/code/extensions",
        base_url="acp://vibe",
        auth_type="external_process",
        process_command=launcher(),
        process_args=(),
        process_command_env_vars=("HERMES_VIBE_ACP_COMMAND",),
        process_args_env_var="HERMES_VIBE_ACP_ARGS",
        login_args=_login_args(),
        fallback_models=_MODELS,
        # Opts this ACP transport into streaming: the client implements real chunk delivery in
        # ``create(stream=True)``, and ``_should_stream`` only lifts its ACP block for a
        # profile that declares it.
        supports_streaming=True,
        model_aliases={
            "large": "mistral-large-4-0",
            "flash": "mistral-5-0-flash",
            "nano": "mistral-5-0-nano",
            "glm": "zai-glm-5-3",
            "glm-flash": "zai-glm-5-3-flash",
            "deepseek": "deepseek-v4-1-flash-1017",
        },
        model_capabilities=_MODEL_CAPS,
    )


plugin = hermes_sdk.Plugin()
plugin.model_provider(_profile)
