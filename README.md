# mistral-vibe-acp

> Private preview of 0.3.0. Version 0.2.0, which used Vibe's own tools, is the public one. If you
> have 0.2.0 installed, move its folder out of `~/.hermes/plugins/model-providers` first.

Mistral models as a Hermes **model provider**, driven through Mistral's own `vibe-acp` over
ACP (stdin/stdout JSON-RPC). Use it when the model call should be made by Mistral's client
under the account signed in with `vibe --setup`, so usage draws the signed-in plan's Vibe
allowance rather than API credits. **Mistral does not guarantee that coverage and it may bill
as pay-as-you-go.**

No API key is involved, no credential file is read, and this plugin ships no binary.

```
gh repo clone RaphaelRibes/mistral-vibe-acp-private ~/.hermes/plugins/model-providers/mistral-vibe-acp
hermes plugins enable mistral-vibe-acp         # then restart Hermes
hermes chat --provider mistral-vibe-acp -m mistral-large-4-0
hermes config set model.provider mistral-vibe-acp
hermes config set model.default mistral-large-4-0
```

`hermes auth status mistral-vibe-acp` reports `logged in` when the launcher resolves; the
credential itself is only ever Vibe's own keyring entry created by `vibe --setup`.

## Requirements

* Hermes Agent 1.1.1 or newer (public `hermes_sdk` model-provider declarations).
* A separately installed and signed-in Mistral Vibe:

  ```
  uv tool install --python 3.14 mistral-vibe
  vibe --setup
  ```

* `plugins.isolation: in_process` (the default). A profile that builds its own process client
  cannot cross a plugin-host boundary, so under `isolation: host` this provider is refused with
  a stated reason and every other plugin keeps working.

`bin/vibe-acp-clean` resolves `vibe-acp` from `HERMES_VIBE_ACP_BIN`, then `PATH`, then the
usual per-user install locations, so nothing is hardcoded to one home directory. The
`external_dependencies` entry in `plugin.yaml` surfaces the same install hint in the Desktop
card and in `hermes doctor`.

## Models

Discovered live from `session/new` (snapshot of 2026-12-25):

`mistral-large-4-0`, `mistral-5-0-flash`, `mistral-5-0-nano`, `zai-glm-5-3`,
`zai-glm-5-3-flash`, `deepseek-v4-1-flash-1017`

Aliases: `large`, `flash`, `nano`, `glm`, `glm-flash`, `deepseek`. The live advertisement wins;
the fallback list above only feeds the picker when discovery fails.

## Thinking effort

`vibe-acp` advertises a second session config option besides the model: `id = "thinking"`,
`category = "thought_level"`, whose values are the active model's own levels. With no level
set, `session/new` reported `currentValue = "max"` on 2026-12-10, and max is the most
expensive setting: the same four-command task cost 13.6 s per model call at `max` against 5.1
to 5.7 s at `none`.

Two gaps had to be closed for the control to work at all:

1. **Transport.** Hermes forwards a provider's reasoning level only through
   `ProviderProfile.build_api_kwargs_extras`; the default returns `({}, {})`, so the effort
   never reached the client. `VibeACPProfile` returns it as a top level `reasoning_effort`
   kwarg.
2. **Client.** Hermes' generic ACP client sends only the model, so the client here forwards
   the effort with `session/set_config_option`, sent immediately before `session/prompt` and
   therefore after the model selection (switching models resets the level).

Precedence, highest first:

1. `HERMES_VIBE_ACP_THINKING` (an override for every call)
2. the request's own effort (`reasoning_effort`, or `extra_body.reasoning.*`, which is what
   `--reasoning` and the per-model override produce)
3. Vibe's own default

Use Hermes' level names: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `ultra`.
`off` is **not** one of them: Hermes logs `Unknown --reasoning 'off', keeping the configured
level` and silently keeps the configured value, which is the fastest way to conclude, wrongly,
that the control does nothing.

`none` is sent as Vibe's `off`, `minimal` maps to `low`, and `xhigh`/`ultra` to `max`; a level
the model does not offer is clamped down to the nearest weaker one it does offer.

## Tools and approvals

The model works with **Hermes' tools**, run by Hermes under your usual approval settings. Vibe runs
nothing itself:

1. The plugin lists the request's Hermes tools to Vibe through a small MCP server (`tool_list.py`)
   that can only list them.
2. When the model calls one, Vibe announces the name and arguments and asks permission. The plugin
   declines, stops the Vibe turn and gives the call to Hermes.
3. Hermes approves or refuses it as for any provider, runs it, and sends the result in the next call.

Vibe's own shell, file and web tools are switched off for these sessions, as are its subagents,
background processes and the connectors of your Mistral account (Gmail, GitHub, Google Drive).
Sessions also run in Vibe's `ask` mode with every request declined; a Vibe build without that mode is
refused before any prompt is sent. These settings go through the child's environment, so `vibe` on
its own behaves as before.

`HERMES_VIBE_ACP_PERMISSION` from 0.2.0 has no effect any more: nothing is approved automatically.

## What leaves the machine, and what is written

* Prompts, tool schemas and tool results go from the `vibe-acp` child to Mistral's API under your
  signed-in account. The plugin itself makes no network call: no telemetry, no update check.
* The child environment is your process environment minus Python wiring (`PYTHONPATH`,
  `PYTHONHOME`, `VIRTUAL_ENV`, `CONDA_PREFIX`), every `MISTRAL_*` variable (the CLI prefers a
  shell API key over the login you saved, which would bill the API allowance instead), every
  `HERMES_*` variable except `HERMES_VIBE_ACP_BIN`, every `DISCORD_*`, `TELEGRAM_*`, `SLACK_*`,
  `WHATSAPP_*` and `NOUS_*` variable, and any name ending in `_API_KEY`, `_TOKEN`, `_SECRET`, `_PASSWORD`, `_OAUTH` or
  `_CLIENT_SECRET`. `bin/vibe-acp-clean` repeats the Python and Mistral stripping as a second
  line of defence.
* The plugin writes the tool list to a private temporary folder, removed when Hermes exits, and the
  debug trace when `HERMES_VIBE_ACP_DEBUG` names a file. Vibe keeps its own session files under its
  own configuration directory, as when you run it by hand.
* It serves no file requests from the child.
* Up to `HERMES_VIBE_ACP_WARM_MAX` (default 2) `vibe-acp` processes stay warm for
  `HERMES_VIBE_ACP_WARM_IDLE` seconds (default 900) after their last call, and are reused only
  for the same directory. They are terminated on idle, on process exit, and when `HERMES_VIBE_ACP_WARM=0`.

## Configuration

All knobs are environment variables; unset ones keep the documented default.

| Variable | Default | Effect |
| --- | --- | --- |
| `HERMES_VIBE_ACP_COMMAND` | resolved launcher | Binary/argv[0] to spawn |
| `HERMES_VIBE_ACP_ARGS` | empty | Extra argv, shlex split |
| `HERMES_VIBE_ACP_BIN` | unset | Read by the launcher wrapper to pick the CLI |
| `HERMES_VIBE_ACP_THINKING` | request effort | Forced thinking level |
| `HERMES_VIBE_ACP_WARM` | `1` | `0` disables the warm process pool |
| `HERMES_VIBE_ACP_WARM_MAX` | `2` | Idle processes kept ready |
| `HERMES_VIBE_ACP_WARM_IDLE` | `900` | Seconds a warm process is kept |
| `HERMES_VIBE_ACP_RETRIES` | `4` | Extra tries after a transient transport failure |
| `HERMES_VIBE_ACP_RETRY_BASE` | `1.0` | Base delay between attempts (doubled, jittered) |
| `HERMES_VIBE_ACP_HEARTBEAT` | `12` | Stream keepalive while a tool call is open |
| `HERMES_VIBE_ACP_IDLE` | `300` | Wire silence tolerated with no tool call open |
| `HERMES_VIBE_ACP_MAX` | `2700` | Hard wall clock for one prompt |
| `HERMES_VIBE_ACP_DEBUG` | unset | Append protocol traces to this file |

## How it works

`__init__.py` declares the profile through `hermes_sdk.Plugin().model_provider(...)`:
identity, aliases, fallback models, and the two hooks Hermes needs (`build_api_kwargs_extras`
for the thinking level, `create_client` for the transport). `client.py` owns the process,
the JSON-RPC session, the warm pool, streaming and the permission policy; `tools.py` holds the hand-off of
tool calls to Hermes; `protocol.py` holds
prompt shaping, model selection, deadlines and chunk building. Only public
`hermes_sdk` modules are imported, so a Hermes release cannot move a helper out from under it.

Streaming is real: chunks are yielded from `session/update` notifications as the model
produces them, with a keepalive while a tool call is open, instead of the generic client's
two-chunk replay of a finished response.

Requests retried after a transient transport failure get a fresh process and a fresh session,
because a mid-stream failure poisons the child it happened on. A non-transient error is raised
immediately: a retry would only repeat it and spend the plan's allowance.

## Limits

* Only the text of a message reaches Vibe. An attached image works when Hermes has a vision model
  to describe it first; otherwise it is dropped.
* Each tool step is a new Vibe turn with the whole conversation as text. Most of it is read from
  Mistral's cache, but a step still takes a few seconds.
* The full Hermes tool list is part of every prompt, as with any provider that supports tools.

## Verification

`python -m unittest discover tests` runs the client against a fake `vibe-acp` (Python 3.11+, no
Hermes, no Vibe, no network).

The package passes, on Hermes 1.1.1:

```
hermes plugins validate --require-sdk <plugin dir>
hermes plugins validate --install-deps <plugin dir>
hermes plugins manifest --check <plugin dir>
```

`--require-sdk` is what the catalog gate enforces for new Python packages: it proves the
package declares through `hermes_sdk.Plugin`, imports only public SDK modules, and that its
`plugin.yaml` capability lists match what is actually registered.

## License

MIT. Not affiliated with Mistral AI; "Mistral" and "Vibe" are their trademarks.
