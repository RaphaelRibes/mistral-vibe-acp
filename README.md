# mistral-vibe-acp

Mistral models as a Hermes **model provider**, driven through Mistral's own `vibe-acp` over
ACP (stdin/stdout JSON-RPC). Use it when the model call should be made by Mistral's client
under the account signed in to Vibe, so usage draws the signed-in plan's Vibe
allowance rather than API credits. **Mistral does not guarantee that coverage and it may bill
as pay-as-you-go.**

You supply no API key, the plugin reads no credential file, and it ships no binary.

```
hermes plugins install mistral-vibe-acp        # from the catalog, then restart Hermes
hermes chat --provider mistral-vibe-acp -m mistral-large-4-0
hermes config set model.provider mistral-vibe-acp
hermes config set model.default mistral-large-4-0
```

## Signing in

Press **Sign in** on the provider's card in the Hermes app, or run `hermes model` and pick this
provider. Both start Vibe's own browser sign-in (`login.py`): Vibe returns a link, you approve it in
your browser, and Vibe stores the credential itself: in your desktop keyring, or, without one, as plain
text in `~/.vibe/.env`, readable by you only. The plugin never receives it. The link works for about 10
minutes, on any device, and signing in replaces the account Vibe used before.
`vibe --setup` in a terminal works too.

* `hermes model` asks Vibe whether you are signed in, and asks again after the sign-in.
* The app shows the last answer Vibe gave. It is refreshed by every model call and in the background,
  within seconds while you are signed out. Until the first answer the sign-in is shown as unverified.
* Models are read live from your account; the list below is used only when that fails.

## Requirements

* Hermes Agent 1.1.1 or newer (public `hermes_sdk` model-provider declarations).
* A separately installed Mistral Vibe:

  ```
  uv tool install --python 3.14 mistral-vibe
  ```

  Tested with Vibe 3.2.0 on Linux.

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
* Vibe and the sign-in get a short list of variables and nothing else (`environment.py`): home, user,
  shell, path, locale, time zone, terminal and temporary folder; Vibe's and the XDG folders; the session
  bus and desktop name, needed to reach the keyring; proxy and certificate settings;
  `HERMES_VIBE_ACP_BIN`. A proxy URL can contain a password. Provider keys and bot tokens are never
  passed on, so a Mistral API key in your shell cannot be billed instead of the plan. The plugin adds the
  Vibe settings that switch off Vibe's own tools.
* The plugin writes the tool list to a private temporary folder, removed when Hermes exits, and the
  debug trace when `HERMES_VIBE_ACP_DEBUG` names a file. Vibe keeps its own session files under its
  own configuration directory, as when you run it by hand.
* **Files:** the plugin serves no file requests from Vibe, and Vibe's own file tools are off. Vibe runs
  in an empty temporary folder, not in your project, so it does not pick up the project's `AGENTS.md`,
  Git state, `.vibe` settings or hooks by itself. Project files are read or changed only by Hermes'
  tools, under Hermes' rules, and what they return is sent to Mistral as part of the conversation.
  Images are not sent.
* **Your own Vibe setup still loads.** Hooks and MCP servers you configured in `~/.vibe` start as in any
  Vibe session, outside Hermes' approvals. The model cannot call those servers here.
* Up to `HERMES_VIBE_ACP_WARM_MAX` (default 2) `vibe-acp` processes stay warm for
  `HERMES_VIBE_ACP_WARM_IDLE` seconds (default 900) after their last call. They are terminated on idle,
  on process exit, and when `HERMES_VIBE_ACP_WARM=0`.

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
tool calls to Hermes; `login.py` and `account.py` the sign-in and its status; `protocol.py` holds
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
