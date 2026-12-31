# Changelog

Versions are `<pi version>.<pidrei build>`. The first three segments name the
Pi release this port tracks; the fourth counts PiDrei's own releases against it,
so `0.82.0.1` would be a PiDrei fix on top of the same Pi 0.82.0.

## [Unreleased]

## [1.12.0.1] - 2026-12-31

### Changed

- Bumped the tonio dependency to 0.11.0.

## [1.12.0.0] - 2026-12-26

Tracks [Pi 1.12.0](https://github.com/earendil-works/pi/releases/tag/v1.12.0).

### Added

- `pidrei_ai`: `authorization_code_from_redirect()` in
  `pidrei_ai.auth.oauth.callback_server` reads the authorization code from
  the address a browser was sent back to, checking its `state` and the
  provider's `error`.

### Changed

- The Google AI Ultra plan's errors for an expired or rejected sign-in say
  "Please sign in again." instead of "Run /login to sign in again."
- A redirect address pasted during the Google AI Ultra plan sign-in gets
  other error texts: `Expected the full address from the browser's address
  bar` for a text that is no address (was `Invalid URL`), `State mismatch`
  for the address of another sign-in (was `Sign-in state mismatch`), and
  `Google AI Ultra plan authorization failed: …` with Google's description
  when Google reports an error, a declined consent included (was `Sign-in
  was canceled`).
- Model catalog regenerated from models.dev.

### Fixed

- The `bash` tool counted a command's timeout, and the shell's run time in
  the timeout message of a shell that had already exited, from a moment
  after the shell was started. Both count from when it was started.

### Not ported

- Pi's rewording of the Radius MCP offer after a Radius login, and
  `verificationUriComplete` on the `device_code` login event, which only the
  Radius login sets: pidrei has no Radius provider.
- `pi-ai`'s `providers/preferred` module, which lists preferred partner
  providers first: pidrei's provider lists keep their order.

## [1.11.0.0] - 2026-12-22

Tracks [Pi 1.11.0](https://github.com/earendil-works/pi/releases/tag/v1.11.0).

### Added

- Decision and image models in `models.json`: an entry with
  `"type": "classifier"` or `"type": "image"` and its own `api` declares one
  on any provider, and every built-in decision and image API serves
  providers without an implementation of their own. An entry on a built-in
  API of another model type is rejected. Earlier pidrei versions ignore
  `type` and add such an entry as a chat model. See
  [Declare decision and image models](docs/models.md#declare-decision-and-image-models).
- `imageModelOverrides` and `classifierModelOverrides` on `models.json`
  providers: the `modelOverrides` of image and decision models.
- Claude Opus 5.6 (`claude-opus-5-6`) and Claude Sonnet 5.6
  (`claude-sonnet-5-6`) on the `anthropic` provider, with thinking levels
  `low` to `max`.
- Gemini Helium (`gemini-helium`) on the `google` and `google-ai-ultra`
  providers. See
  [Google AI Ultra plan](docs/subscriptions.md#google-ai-ultra-plan).
- Cloudflare's Clef 2 decision model (`@cf/cloudflare/clef-2`) on
  `cloudflare-workers-ai`, with up to 32 images per request. The image count
  limit of the Clef models now comes from the model's
  `inputLimits.images.maxPerRequest`.
- `compat.thinkingConfig` (`"level"` or `"budget"`) and
  `compat.requiresToolCallId` for `google-generative-ai` and `google-vertex`
  models. The built-in catalog sets them; set them in `models.json` for
  Gemini 3+ models whose ids carry no version. Without them the model id
  decides, as before.
- The `markdown.showLinkUrls` setting ("Show link URLs" in `/settings`)
  prints link targets next to clickable links.
- `direct_call_error(name, loadout)` on tool definitions: while the tool is
  active, it gives the error text of the model's direct call of a tool the
  turn does not have, instead of `Tool <name> not found`. See
  [Tool exposure](docs/extensions.md#tool-exposure).
- `trigger` on autocomplete items: leading characters of an item's `value`
  that only opened the completion and stay out of the text. See
  [Autocomplete providers](docs/extensions.md#autocomplete-providers).
- `ModelRuntime.dispose()` stops a model runtime's catalog refreshes and
  auth resolution; the awaitable it returns is done when the credential
  writes in progress have finished. `AgentSessionRuntime` retires the model
  runtime a session replacement leaves behind, so a factory must not return
  an earlier one again; returning the same one every time still works.
- `pidrei_agent`: `missing_tool_error` on `Agent`, `AgentLoopConfig` and
  `RunToolCallOptions`, the error text of a call naming a tool the loop does
  not have.
- `pidrei_ai`: `default` on the `select` login prompt, the option an app may
  pick without asking (the Anthropic and OpenAI Codex logins set it to their
  browser login); `chat_apis`, `classifier_apis` and `image_apis` on
  providers, the APIs they implement; `pidrei_ai.classifier_api_registry`,
  next to the image one; `oauth_page_html()` and `OAUTH_PAGE_STYLE` in
  `pidrei_ai.utils.oauth_page`; and the modules
  `pidrei_ai.providers.model_data_generated_at` and
  `pidrei_ai.providers.openrouter_user_models`, which can be used without
  loading every provider.
- `pidrei_mcp`: a `fetch` option on the MCP sign-in (`McpSignInOptions`) and
  on `create_mcp_auth_provider()`, for applications whose requests must
  leave from another machine.
- `pidrei_tui`: `resolveLink` and `showLinkUrls` in the Markdown theme.
  `resolveLink` maps a link's href to a URL the terminal can open.

### Changed

- **Breaking:** `with_file_mutation_queue(path, fn)` no longer takes
  `queue_key`, and `resolve_mutation_queue_key()` is removed: the helper
  resolves the path itself. Drop the
  `await resolve_mutation_queue_key(path)` line and the `queue_key=`
  argument.
- A tool's `execute` may be a plain function that returns an awaitable.
  pidrei calls the tools of one assistant message in the model's order, but
  an `async def` runs nothing at the call: only a plain function runs its
  start in that order. A tool that mutates files gets the model's order for
  its changes when its `execute` is a plain function that calls
  `with_file_mutation_queue()` before any wait. See
  [Extensions](docs/extensions.md).
- **Breaking:** `pidrei_tui`'s `Spacer.render()` returns the same list on
  every frame; copy it before changing it. `Box` no longer calls its
  background function on every frame to detect a new background: one whose
  output changes on its own needs `invalidate()`, which pidrei calls on
  theme changes.
- `@` file completion inserts files and folders as plain paths, without the
  `@`, which models copied into tool paths. After a folder, the search
  continues inside it. A path that would read as a command at the start of a
  prompt is written as a path (`./!date`, `"/export"`).
- Markdown links the terminal cannot open, such as file paths, are shown as
  plain text followed by their target instead of being styled as clickable.
- The Google AI Ultra plan's default model is Gemini Helium, was Gemini 4
  Hydrogen. Hydrogen, Neon and Carbon are named without the 4, as Google
  names them; their ids are unchanged.
- The `read` tool names the file in an image result
  (`Read image file shots/a.png [image/png]`), so after several reads the
  model can tell the images apart.
- While `codemode` is active, the model's direct call of a tool only scripts
  reach fails with a text that says to call it from a codemode script, as
  `await tools.X(...)`, instead of `Tool X not found`.
- The `codemode` tool's description says that scripts reach files, commands
  and the network through tools.
- Extension and resource paths (settings, `--extension`, package manifests)
  keep their Unicode spaces, so an extension file whose name holds one
  loads.
- The OAuth sign-in landing page follows the system's light or dark
  appearance (was dark only).
- Model catalog regenerated from models.dev. It no longer lists the models
  models.dev dropped, among them `gpt-5`, `gpt-5-mini`, `gpt-5-nano`,
  `gpt-5-pro`, `o3` and `o3-pro` on `openai` and `azure`, and `glm-4.7`,
  `glm-5-turbo`, `glm-5.2`, `glm-5.2-highspeed` and `glm-5.3-highspeed` on
  `zai`. On `amazon-bedrock` twelve ids without a region prefix are gone,
  such as `anthropic.claude-haiku-4-5-20251001-v1:0`; their regional ids
  (`us.anthropic.claude-haiku-4-5-20251001-v1:0`) stay.

### Fixed

- Two changes to one file in one assistant message (a `write` then an
  `edit`, or two edits where the second depends on the first) could run in
  the wrong order. They now run in the order the model wrote them.
- A `models.json` provider that is not built in failed every request with
  `No API provider registered for api: …` when its `api` was
  `google-generative-ai`, `google-vertex`, `google-interactions`,
  `mistral-conversations`, `openai-codex-responses`,
  `azure-openai-responses` or `bedrock-converse-stream`.
- File tools dropped a leading `@` from paths: `read` of
  `@types/global.d.ts` failed on `types/global.d.ts`, and `write` created a
  new `types/` directory. Tools use the path as given, and custom tools no
  longer need to strip a leading `@`.
- File tools turned Unicode spaces in a path into plain ones, so a file
  whose name holds one (`会議　メモ.md`) could not be read or written.
  `write` takes the path as written; `read`, `edit`, `ls`, `grep` and `find`
  try it as written first, then the spellings macOS uses and the path with
  plain spaces. With custom operations, `access` (`read`, `edit`) and
  `is_directory` (`grep`) report a path that names nothing by raising
  `FileNotFoundError`, and `exists` (`ls`, `find`) by returning `False`.
- An OAuth login could still be lost when pidrei exited during a token
  refresh after `/new`, `/resume` or `/fork`: exit waited only for the
  current session's credential writes. A replaced session's model runtime
  starts no new refresh, and exit waits for those it had already started.
- Checking a provider's auth, for the model list for example, could refresh
  an expired OAuth token.
- A login whose catalog refresh ended just as the session was replaced
  (`/new`, `/resume`) could select its model on the new session.
- Signing in to one provider or refreshing its catalog could make the model
  selector show models your account cannot use on another provider, and
  cancelling a provider's catalog refresh could leave removed models or
  outdated model settings in use.
- Claude Opus 5.6 and Sonnet 5.6 reject a whole request when a tool's schema
  has a keyword outside JSON Schema, such as OpenAPI's `nullable`, and can
  stop with `schema_enforcement_failed`. Such tools are sent non-strict and
  the request is retried.
- Gemini models whose ids have no version, such as `gemini-pro-latest`, got
  a token budget instead of a thinking level, no tool call ids and no strict
  tools on the `google` and `google-vertex` providers.
- `gemini-flash-latest` offered the `minimal` thinking level, which Google
  rejects, and `gemini-flash-latest` and `gemini-flash-lite-latest` showed
  wrong prices.
- `models.json` override `headers` lost to a header of the same name on an
  extension's model definition; they now apply last.
- An extension provider registered with `"models": []`, or whose
  `refreshModels` returned an empty list, kept the models of the provider it
  overrides; it now has none.
- A Markdown link to a `file:` URL showed as the raw Markdown text
  (`[notes](file:///tmp/notes.md)`); it is now a link.
- `ls` with custom operations checked every entry on the local disk and
  listed a remote directory as `(empty directory)`.
- A decision model with an API its provider does not implement was sent to
  the provider's classifier anyway; it now fails with
  `has no classifier implementation`. Requests on an API no longer switch
  clients when a catalog refresh removes the provider's last model on it.
- The chat gave no sign that earlier messages are gone after a compaction
  while the session is open. A box at its top now says that they were
  compacted into the summary below and that `/tree` shows the full history.
- The thinking level selectors showed token budgets that most models do not
  use; they describe the levels without token counts.
- `Ctrl+G` in fullscreen mode left only the first line of the conversation
  visible while the external editor was open. It now prints the full
  transcript.
- Fullscreen mode lost the scroll position when the terminal width changed.
- Colors went stale after a theme change in an editor or dialog that was
  hidden at the time, and when the theme file changed while a
  `session_start` dialog was open.
- The startup update check for git packages installed over ssh drew ssh's
  passphrase prompt over the UI when no ssh agent holds the key. It runs ssh
  with `BatchMode=yes` unless `GIT_SSH_COMMAND` is set.
- Accepting an autocomplete item while its list was stale (a key typed
  before the refreshed list arrived) replaced the wrong range of text.
- Fuzzy model search ranked the wrong model for a model word followed by its
  version: `opus55` found Claude Sonnet 5.5 before Claude Opus 5.5.
- Moving the cursor and typing were slow in the editor with a long prompt:
  every key wrapped the whole text again. Only lines that changed are
  wrapped.
- The undo history of the editor and of input fields grew without bound; it
  keeps the last 1,000 steps.
- Long transcripts cost work for unchanged messages on every frame: their
  lines were compared, copied and measured again, and the footer walked the
  whole session to find its name.
- The diff preview of an `edit` call could be drawn half-updated for one
  frame: the diff on the pending background, or the plain call line in its
  place.

### Not ported

- Pi's spacing of streaming frames by their cost: pidrei draws frames on
  their own loop, which has no throttle and always draws the latest state.
- Opening a linked file with a click: Pi checks that the file exists while
  it draws, which pidrei does not do. A Markdown link to a file path shows
  its path and is not clickable.
- Default models recommended by a provider (`getDefaultModelId`) and the
  startup model selection that waits for them: no pidrei provider recommends
  one.
- Pi's Radius changes (its default model, the billing label and warning, the
  sign-in changes, credentials bound to their gateway, and the
  `catchRedirect` option for apps that catch a sign-in's redirect
  themselves): pidrei has no Radius provider.
- Pi's `powershell` telemetry switch and its cache of the shell found on
  Windows: pidrei does not run on Windows.
- Pi's fix for the Mermaid transformer's cost while streaming: pidrei does
  not render Mermaid diagrams.
- Pi's llama.cpp routing fix: pidrei has no llama.cpp extension.

## [1.10.0.0] - 2026-12-12

Tracks [Pi 1.10.0](https://github.com/earendil-works/pi/releases/tag/v1.10.0).

### Added

- GPT-6.3 Astra (`gpt-6.3-astra`) on the `openai` and `openai-codex`
  providers. It rejects reasoning effort `none` and `minimal`, so thinking
  level `off` is unavailable.
- Extensions can declare a tool namespace whose tools are still coming:
  `pi.register_pending_namespace(namespace, ready, failure)` and
  `pi.get_pending_namespaces()`. `ready` is a `tonio.Event` and `failure` a
  `tonio.Result`, both the extension's: it stores `None`, or why the tools
  will not come, then sets the Event. The `codemode` section lists the
  namespace as connecting while none of its tools are there, and a codemode
  script may call its tools before they are registered. See
  [Extensions](docs/extensions.md).
- `pidrei_ai`: the `claude_code_tool_names` option
  (`anthropic_provider(AnthropicMessagesSettings(claude_code_tool_names=False))`,
  `anthropic_messages_api(settings)`, or per request on `AnthropicOptions`)
  sends tools under their own names with an Anthropic OAuth token instead
  of Claude Code's (`read` instead of `Read`). Default: renamed, as before.
- `pidrei_codemode`: `CodemodeSandbox.execute()` takes `pending_namespaces`
  and `execute_pending`: a call to a name under a pending namespace that the
  sandbox's tools lack goes to `execute_pending` by the namespace's name and
  the rest as written, instead of failing as a missing tool.
  `comparable_name()`, `find_tool_named()` and `pending_namespace_of()`
  match such names to tools; `DiscoveryNamespace.pending` lists a namespace
  without tools as connecting, and `named_namespaces()` says which
  namespaces a lookup names.

### Changed

- **Breaking:** the `codemode` tool's `reaches_tools` returns no tools, so
  an extension that registers tools late from its `tool_call` handler no
  longer learns which tools a script names. Declare the tools' namespace
  with `pi.register_pending_namespace()` instead.
- Codemode scripts are no longer held back for MCP servers they might
  reach. A server with `codemode` or `deferred` tools is a pending namespace
  while it connects without tools registered (its first connection, and a
  reconnect or sign-in after a failure): the `codemode` section lists it as
  connecting instead of the `mcp_servers` section, and only what names it
  waits for it, a minute at most. A type-checked script (the default) that
  names the server waits before it is checked, so
  `tools.mcp__<server>__<tool>(...)` is checked against the tool once it is
  there; `call_tool("…")` and the lookups (`api()` and the others) wait
  where they are called, and a search across namespaces answers right away
  and lists the namespaces still connecting. A call to a server that failed
  to connect says why. A script that only looks tools up or calls them by a
  computed name is no longer held for every server.
- Regular-mode rendering of long transcripts is faster: rows above the
  screen whose line did not change reuse the previous frame's result. A
  frame of a 50,000-line transcript takes about 11 ms instead of 50 ms.
- Wrapping, truncation and overlay compositing of non-ASCII text are
  faster: characters that always stand alone, now including Greek and
  Cyrillic, skip grapheme segmentation.
- `pidrei_codemode.identifier` is now `pidrei_codemode.names`.
- Model catalog regenerated from models.dev.

### Fixed

- The system prompt's `model` section named the previous model after a
  model switch for extensions: `before_agent_start` and
  `ctx.get_system_prompt_options()` showed the model of the last reload,
  and an extension returning a system prompt built from it sent that model
  to the new one.
- The cache miss notice blamed a model switch after cache warming on
  providers whose returned model id differs from the configured one (for
  example GitHub Copilot `claude-opus-5.5` served as `claude-opus-5-5`).
- The same `AGENTS.md` was added to the system prompt twice when the agent
  directory and an ancestor directory reached it through a symlink.
  Extension discovery also loads a symlinked extension file once.
- Qwen Token Plan models with a thinking toggle (qwen3.8, DeepSeek V4, Kimi
  K3.1) turned thinking level `off` into `low`; thinking on the toggle-only
  qwen3.6 and qwen3.7 models is now capped with `thinking_budget`.

### Not ported

- Pi's llama.cpp thinking levels from the chat template: pidrei has no
  llama.cpp extension.
- Pi's switch that turns its Pi to Radius intro off: pidrei has no such
  intro.
- Pi's Windows fixes for paths that differ only in casing (the agent
  directory, the queue of file edits): pidrei does not run on Windows.
- A pending namespace's tools written as members
  (`tools.MCP.Docs.Search(...)`): as for every namespace, scripts call
  `tools.mcp__docs__search(...)` or `call_tool("mcp__docs__search", ...)`.

## [1.9.1.0] - 2026-12-11

Tracks [Pi 1.9.1](https://github.com/earendil-works/pi/releases/tag/v1.9.1).

### Added

- `build_system_prompt()` takes a `model` option (`SystemPromptModel`: id,
  name, provider), rendered as the `model` section.
- `pidrei_tui`: `Markdown.set_streaming()`, which tells a Markdown component
  that its text is still growing, so that it parses the inline text only of
  the blocks that changed since the previous render.
- `pidrei_mcp`: `kill_live_process_groups()`, which sends SIGTERM to the
  process group of every stdio server not closed yet.

### Changed

- The system prompt names the model it is sent to in a `model` section,
  which follows model switches. Without it, Qwen4 35B A3B skipped reasoning
  on about half of its agent turns.
- `pidrei_mcp` no longer registers an interpreter exit hook for stdio
  servers left open. A program that exits without closing its transports
  calls `kill_live_process_groups()`, as pidrei does.
- The runtime's default worker thread count is the CPU count divided by
  2.5, rounded down and clamped to 2–8 (was the CPU count clamped to 2–8).
  The blocking pool's default cap, 8 threads per worker thread, follows it.
- Model catalog regenerated from models.dev.
- Bumped the punkreq dependency to 0.4.1.

### Fixed

- The exported session header (`/export`, `/share`, `--export`) counts the
  same token and cost usage as `/session`: tool results, cache warming,
  compactions and branch summaries, not only assistant replies.
- Resizes and redraws of long transcripts were slow: measuring the width of
  framed lines (box drawing, block elements) and of other non-ASCII text
  such as Latin, arrows and CJK ran grapheme segmentation on every line.
- A streaming answer was parsed in full on every frame. Blocks that did not
  change keep their parsed inline text, which about halves the cost of a
  frame of a long answer.
- pidrei hung on exit, on `/reload`, or when disabling an MCP server, when a
  stdio server's launcher had exited and left a process holding its output
  open. Closing gives up after about 2.5 seconds.
- Stdio MCP servers still running when pidrei exited without closing them
  (after a crash, a lost terminal, or a repeated SIGTERM during shutdown)
  were left running; their process groups now get SIGTERM.
- Markdown with bare carriage returns as line endings crashed the renderer,
  and Markdown with CRLF line endings lost the blank line between a
  paragraph and a list. Both render as the same text with LF line endings.
- Display math (`$$` or `\[`) inside a blockquote or a list item read past
  its container: a formula in a quote showed the quote markers, an unclosed
  one swallowed the rest of the message, and the text after a formula in a
  list item, or after one with indented lines, was dropped.

### Not ported

- Pi's one-time Pi to Radius intro, its `/radius` command and
  `radiusIntroShown` setting, and the new Radius default model: pidrei has
  no Radius provider.
- Keeping a Bun launcher's shebang across `pi update`: pidrei does not
  update itself.
- Killing stdio MCP server trees on Windows when the host exits: pidrei
  does not run on Windows.

## [1.9.0.0] - 2026-12-11

Tracks [Pi 1.9.0](https://github.com/earendil-works/pi/releases/tag/v1.9.0).

### Added

- Google AI Ultra plan sign-in: `/login google-ai-ultra` gives Gemini 4
  Hydrogen, Neon, Carbon and Gemini 3.5 Flash-Lite on the plan's monthly
  allowance. pidrei signs in with its own Google OAuth client. See
  [Google AI Ultra plan](docs/subscriptions.md#google-ai-ultra-plan).
- Codemode scripts can call `await api(...)` to look up APIs: a namespace's
  signatures (the names of its tools when it is large), tools by name in any
  spelling (`github`, `mcp__github__get_me`, `github.get_me`), or a search
  (`query=`, with `namespace=` and `limit=`). It answers in a compact Python
  notation. See [Find tools](docs/codemode.md#find-tools).
- `/model` and `/scoped-models` show a model's `label` and match it in
  search, and rank search matches by the model's `rank` among similar
  matches; `--list-models` sorts by rank within a provider, and a fuzzy
  `--model` pattern picks the lowest rank first. Extension providers can set
  both fields. See [Model refresh](docs/custom-provider.md#model-refresh).
- `pi.get_all_tools()` reports each tool's `output_schema`.
- `pidrei_ai`: optional `rank` and `label` on models, which the faux
  provider accepts too; `signed_in_label` on OAuth auth, the text shown
  after a successful sign-in (default `Logged in to <provider>`); and the
  Google AI Ultra plan provider, `google_ai_ultra_provider(client)` from
  `pidrei_ai.providers.google_ai_ultra`, on the new `google-interactions`
  API. It is not in `builtin_providers()`: Google approves each app's OAuth
  client separately, so apps must register their own.
- `pidrei_tui`: an optional `get_penalty` on `fuzzy_filter`, added to each
  match score to demote items among similar matches without hiding them.
- `pidrei_codemode`: `pidrei_codemode.discovery`, which answers `api()`,
  `search_tools()`, `describe_tool()` and `describe_namespace()` over one
  catalog of tools and namespaces (`discover()`), and gives hosts the
  `codemode` tool's description (`codemode_description()`), the prompt
  section that lists what scripts can call (`codemode_section()`) and a
  ranked search for their own tool search (`search_catalog()`); and
  `describe_tool_output()`, what a tool call returns in one line.
- `pidrei_mcp`: `is_mcp_input_schema_declarable(schema)`, whether every
  property name of a tool's input schema is one LLM tool APIs accept.

### Changed

- The `codemode` description is much shorter, no longer lists tools, and
  tells the model to look up APIs with `api()` before first use. The tools
  scripts can call move to a `codemode` system prompt section, which names
  them and lists their namespaces one line each, including the namespaces
  of deferred tools; connected MCP servers are listed there with their
  summary instead of in `mcp_servers`. `codemode.inlineBudget` defaults to 0
  (was 3000); tools that `"mode": "only"` hides from the model are still
  listed with their declarations and guidelines. See
  [Find tools](docs/codemode.md#find-tools).
- With `codemode.mode` `on`, only declared tools that return a value end
  their description with what a script call returns; tools that return
  their text (`edit`, `write`, `grep`, ...) no longer say so.
- `call_tool()` with a tool's name in another case or punctuation
  (`call_tool("Bash", ...)`, `call_tool("MCP__Docs__search", ...)`) calls
  the one tool it names, and waits for its MCP server like the exact name,
  instead of failing with "Did you mean". With `codemode.typeCheck` off the
  same holds for `tools.Bash(...)` and `models.Classify(...)`; with it on,
  the type check still rejects them before the script runs.
- A script that reads a tool that does not exist is pointed to
  `api("<name>")` instead of `search_tools()`.
- The `/login` dialog of a provider with its own sign-in label is titled
  with it ("Sign in with ChatGPT", "Sign in with SuperGrok or X Premium").
- `pidrei_mcp`: the result schema of an MCP tool titles its content block
  `McpContent`, so `api()` declares it once per answer, and
  `mcp_server_summary()` skips heading lines that end in a colon.
- Model catalog regenerated from models.dev. GitHub Copilot no longer lists
  Claude Fable 5, Gemini 3.8 Flash, Gemini 4 Argon, Grok 4.6 and Kimi K3,
  which models.dev marks deprecated there.

### Fixed

- `search_tools(query, namespace=...)` in codemode ranked by the namespace's
  own description and instructions, which every tool in it shares, so a word
  of the namespace matched all its tools. `namespace=` also takes the
  namespace in any spelling (`github`, `GitHub`, `mcp__github`).
- Every request failed when an MCP tool with `direct` exposure had a
  parameter name providers reject (`$vectorSearch`); such a tool is reached
  from codemode instead, and the `/mcp` problems say so.
- An invalid `keybindings.json` (for example a trailing comma) was ignored
  without a message; interactive mode now warns at startup and after
  `/reload`, and falls back to the default keybindings.
- `pidrei update` installed a separate project copy of a project package
  entry with `autoload: false` that only filters a global package, and the
  update check reported updates for that unused copy.
- The update check reported a package configured in both the global and the
  project settings twice.
- A stdio MCP server's wrapper or helper processes outlived a server that
  exited on its own.
- The sign-in callback servers (MCP OAuth and the provider sign-ins) closed
  the connection without an answer on a request target that is not a URL;
  they answer 400.
- The Bedrock adapter ignored a custom `fetch` stream option; it now ends
  the stream with an error before any request is sent, since it cannot send
  through `fetch`.
- Chat models saved in the model store lost their `samplingParams` and
  `samplingParamsByThinkingLevel` when read back, until the next catalog
  refresh.
- `/login` for Google Vertex AI (ADC and service account) and Amazon Bedrock
  failed in interactive mode with `'AuthInfoLink' object is not
  subscriptable` as soon as the provider showed its documentation link.

### Not ported

- Pi's llama.cpp changes (the `preset`, `models-dir` and `hf cache` labels
  and ordering in `/model` and `/llama`, and the model list with only
  `LLAMA_BASE_URL` set): pidrei has no llama.cpp extension.
- Namespaces written as members in codemode scripts
  (`tools.mcp__github.get_me()`, `tools.mcp.github.get_me()`): scripts call
  `tools.mcp__github__get_me()`, the name the type check knows.
- Pi's error for a script whose own `const` or `let` hides a global: Python
  scripts have no such declaration.

## [1.8.0.0] - 2026-12-05

Tracks [Pi 1.8.0](https://github.com/earendil-works/pi/releases/tag/v1.8.0).

### Added

- MCP `2026-07-28`, the stateless protocol revision. pidrei still starts
  every connection with `initialize`, so existing servers work as before.
  Servers that reject `initialize` are spoken to with `2026-07-28`, and their
  tool list changes are followed with `subscriptions/listen`; a stdio server
  that exits or refuses `server/discover` after rejecting `initialize` is
  started once more. `"protocol": "2026-07-28"` in `mcp.json` uses it with
  servers that speak both revisions. See
  [Protocol versions](docs/mcp.md#protocol-versions).
- A JSON schema for `mcp.json`: add
  `"$schema": "https://raw.githubusercontent.com/gi0baro/pidrei/master/packages/pidrei/pidrei/schemas/mcp.schema.json"`
  for editor validation and completion.
- `pi.append_usage()`, so extensions can record model usage that the
  session's messages do not carry, such as a subagent's; the footer's cost
  and session stats count it. See
  [pi.append_usage(record)](docs/extensions.md#piappend_usagerecord).
- OpenRouter image models that are served only on `POST /images` in codemode
  image generation, through the new `openrouter-images` API.
- The decision models `jev-1.14`, `gemini-decision-1` and
  `gpt-6-luna-decision` from OpenCode Go (billed to the Go subscription) and
  OpenCode Zen, for `models.classify()` in codemode and
  `ctx.model_registry.classify()` in extensions; Zen's `jev-1.13` and
  `jev-1.13-free` now also take images.
- Baseten's decision models (bison-1, groundhog-1, elephant-1, mammoth-1,
  joey-1), for `models.classify()` in codemode and
  `ctx.model_registry.classify()` in extensions.
- `SessionManager.get_custom_session_dir()`, the custom session directory
  (`--session-dir`, `PIDREI_CODING_AGENT_SESSION_DIR` or the `sessionDir`
  setting), or `None` for default storage.
- `pidrei_ai`: `session_id` on `ClassifierOptions` and `ImagesOptions`.
  Codemode's `models.classify()` and `models.generate_images()` pass the
  current session's.
- `pidrei_mcp`: `protocol`, `log_level` and `connect_timeout_ms` on
  `McpClient`; `McpClient.listen(filter)` for `subscriptions/listen` streams;
  `McpInitializeRejectedError` for connections whose `initialize` and
  `server/discover` both failed; `sends_headers` on transports whose messages
  are HTTP requests; `protocol` among the shared `mcpServers` config fields;
  the `on_extension_result` request option and `extensions` in the client and
  server capabilities, for MCP extensions on the stateless revision; and
  `pidrei_mcp.config_schema`, the `mcpServers` shape as a JSON Schema.
- `pidrei_tui`: `decode_printable_key()` is exported.

### Changed

- **Breaking:** `SessionManager(session_file=path)` without `session_dir`
  now creates new sessions (`/new`, `/fork`, `/clone`) in the default
  directory of the session's cwd instead of the opened file's folder. Pass
  the folder as `session_dir` to keep the old behaviour.
  `uses_default_session_dir()` now says whether a custom session directory
  was given, rather than comparing folders.
- **Breaking:** OpenRouter's chat-completions image API is renamed from
  `openrouter-images` to `openrouter-chat-images`; `openrouter-images` now
  means OpenRouter's `POST /images` endpoint. Custom `models.json` entries
  with `"api": "openrouter-images"` for chat-completions image models must
  switch to `openrouter-chat-images`. Image models saved in the model store
  by pidrei 1.7.0 are migrated on load.
- The `opencode` default model is `kimi-k3.1-pro`, replacing the removed
  `kimi-k2.7-code`.
- OpenRouter responses that stop without output are retried only when
  OpenRouter reports `native_finish_reason: "MALFORMED_RESPONSE"`, instead
  of by a list of its clean stop reasons.
- Model catalog regenerated from models.dev. It no longer lists Claude
  Sonnet 4.5 for Anthropic, the Gemini 2.5 models for Google Vertex, or
  `MiniMax-M2.5`, `glm-5` and `kimi-k2.5` for Qwen Token Plan.

### Fixed

- A request cancelled at the very moment its response arrived could leave
  that response open, keeping one pooled connection in use for the rest of
  the session. This affected aborted image and classifier requests, Mistral
  requests that hit the header timeout, and MCP requests over HTTP (the
  server connection and its sign-in). The response is now closed.
- A quit, `/new`, `/compact` or abort that waits for the session to become
  idle could wait forever when the run or compaction ended on its own at the
  same instant.
- A JSON response that starts with a byte order mark is read as Pi reads it,
  instead of failing to parse (classifier requests and OpenRouter image
  generation).
- A session resumed with another working directory, for example after
  choosing "continue in current cwd" at the missing-cwd prompt, was treated
  as stored in a custom `--session-dir`: `/new`, `/fork` and `/clone` saved
  into the old project's folder, `/resume` All listed only that folder, and
  the resume hint added `--session-dir`. `/clone` and `/fork` of such a
  session also went back to the missing cwd. Opening a session no longer
  creates its session directory; it is created when the first session file
  is written. The resume hint for a session opened from outside the session
  directory (`pidrei --session <path>`) gives that path.
- WSL detection in terminals that start the shell without the WSL
  environment variables (for example from a systemd user service): the
  Windows keybinding defaults (`alt+v` image paste, `ctrl+q` follow-up) and
  the footer's branch polling for repos under `/mnt/<drive>` now apply there
  too, because all WSL checks share one detection that falls back to
  `/proc/version`.
- When the terminal goes away and pidrei learns it from a failed read or
  write, it now runs the same session cleanup as for SIGHUP (the aborted
  turn is saved, extensions get `session_shutdown`), without writing to the
  terminal, and exits with 129 after at most 5 seconds. Before, it exited at
  once, also when such an error arrived during a shutdown already running.
- Prefilled fields (the `/model <term>` and `/login <provider>` search,
  session rename, `/tree` labels) opened with the cursor before the text, so
  `/model son` followed by typing `net` searched `netson`.
- Undo in dialogs that clear or prefill their input, such as the `/login`
  steps and `/scoped-models` search, skipped the cleared or prefilled value
  and restored older text, and the next kill or yank mixed with text from
  before the change.
- `/tree` branch summaries left out the selected user or custom message,
  which leaves the context and goes back to the editor, so the summary never
  said what the abandoned branch was asked to do. `session_before_tree`
  handlers now get that message in `preparation["entriesToSummarize"]`, and
  `preparation["commonAncestorId"]` is its parent.
- Selecting a user or custom message that is the current leaf in `/tree` did
  nothing; it now moves to the message's parent and puts its text in the
  editor, like any other user message.
- Shifted characters (uppercase letters, `"`, `:`) were not typed in dialogs
  and search boxes such as `/login`, `/resume`, `/model` and `/settings` in
  terminals using xterm `modifyOtherKeys` (xterm, tmux, VS Code, GNOME
  Terminal, Apple Terminal), and `/tree` search ignored keys in those
  terminals and with the Kitty keyboard protocol.
- Shift+Backspace and Shift+Delete did nothing in dialogs, search boxes and
  `/tree` search with the Kitty keyboard protocol or xterm
  `modifyOtherKeys`; they now delete as in the editor, through the
  `tui.editor.deleteCharBackward` and `tui.editor.deleteCharForward`
  defaults.
- The `overlay_test` and `overlay_qa_tests` example extensions dropped keys
  sent as Kitty CSI-u or xterm `modifyOtherKeys` sequences.
- `pidrei auth print-api-key` and `print-bearer-token` with `--model` and no
  `--provider` failed with `Model "..." not found` when the key came from an
  environment variable or a `models.json` `apiKey`.
- OpenAI Codex WebSocket sessions resent the full history every turn once
  the output token limit shrank as the context grew.
- Thinking signatures from Claude via OpenRouter or Bifrost
  (`openai-completions`) were dropped or merged across `reasoning_details`
  entries.
- Google `MALFORMED_RESPONSE` stops
  (`Provider stopped with: MALFORMED_RESPONSE`) were not retried
  automatically.
- OpenCode Go's request body limit
  (`decoded body exceeds 50331648 bytes`) was retried instead of triggering
  compaction.
- Amazon Bedrock `Too many tokens` throttling errors were not retried
  automatically.
- `upstream_error: upstream SSE stream failed` gateway errors were not
  retried automatically.
- A second `/login` for Anthropic, OpenAI Codex or OpenRouter in the same
  process, shortly after the first, could fail with `State mismatch.` and
  wait until it timed out: the browser's spare connection to the first
  login's callback server answered it. Closing the callback server now
  closes those connections too.
- DeepSeek prompt updates were sent in the wrong form: `deepseek-flash` now
  gets them in place and keeps its cached prefix, and `deepseek-v4-pro` gets
  one merged leading prompt.
- Groq rejected tool calls with HTTP 400 `missing properties` when a model
  left out an optional argument.
- Gemini 3+ answered follow-ups to tool calls with `400 INVALID_ARGUMENT` on
  Gemini-compatible hosts that return URL-safe base64 thought signatures.
- The TUI rendered without colors under GNU screen when an inherited
  `COLORTERM` advertised truecolor; pidrei now uses 256 colors there unless
  `PIDREI_TRUE_COLOR=1` or `terminal.trueColor` opts in.
- Quoted lists lost the quote color after the bullet, and HTML and LaTeX
  blocks inside quotes did not use the quote color.
- `@` file autocomplete passed queries that start with `-` to `fd` as
  options, so `@-test` showed nothing and `@-u` listed ignored files.

### Not ported

- Pi's Windows changes (bash commands passed through an environment variable
  for Git Bash, with `getShellConfig()`'s `commandTransport`; the
  `cross-spawn` quoting of MCP commands) and its `minimatch` update: pidrei
  is POSIX-only and does not use these JavaScript dependencies.
- Pi's llama.cpp changes (unloaded models in `/model` and their context
  window): pidrei has no llama.cpp extension.
- Pi's notice at the next start after the terminal went away: pidrei keeps
  no crash log. An `EPIPE` or `EIO` that does not come from the terminal and
  escapes as an uncaught error still exits with 129, where Pi now reports a
  crash.
- Pi's fix for codemode scripts that declare `const` or `let` named `tools`
  or `console`: pidrei's codemode scripts are Python, and a script that
  rebinds `tools` already ran.
- Pi's fixes for HTML export dropping `$`, for loaded skills keeping their
  whole `SKILL.md` in memory, and for two `prompt()` calls reaching an idle
  session together both starting a run: pidrei did not have these defects.
- The Radius parts of Pi's changes (its login, and the session ID sent by
  the `pi-decision` and `pi-image` APIs): Radius is not ported.

## [1.7.0.0] - 2026-11-29

Tracks [Pi 1.7.0](https://github.com/earendil-works/pi/releases/tag/v1.7.0).

### Added

- Program resume through the
  [Program Resume Protocol (OSC 7577)](https://www.superlogical.com/rex/docs/build/program-resume):
  in terminals that set `OSC7577_TOKEN`, interactive mode reports the command
  that reopens the current session, such as `pidrei --session <id>`, so the
  terminal can bring it back after it restarts. The command repeats the
  restriction and resource flags pidrei was started with (`--tools`,
  `--no-extensions`, `-e`, `--skill`, `--system-prompt` and similar), as
  typed, so a session cannot come back with other tools or instructions than
  it had. pidrei removes the token from the environment of every process it
  starts. See [Program resume](docs/environment-variables.md#program-resume).
- `--agent-dir <dir>`, the command-line form of `PIDREI_CODING_AGENT_DIR`. It
  works with subcommands too (`pidrei --agent-dir <dir> install <source>`).
  The resume command printed on exit and reported through OSC 7577 includes it
  when the config directory is not `~/.pidrei/agent`.
- Codemode `models.generate_images()` takes `aspect_ratio` and `size` keyword
  options, sent to the provider unchanged.
- `pidrei_ai`: `aspect_ratio` and `size` on `ImagesOptions`, which
  `openrouter-images` forwards as OpenRouter's `image_config`.
- `pidrei_ai`: `Usage.image_output`, the image output tokens as a subset of
  `output` (`imageOutput` in session files), set by `openrouter-images` when
  OpenRouter reports the split.
- `cost.imageOutput` for models that generate images, set on an image model
  in `models.json`. Image output tokens are priced at it and the rest of the
  output at `cost.output`; when the provider gives no split, all output uses
  the image rate. `modelOverrides` patch chat models only, so they cannot
  change an image model's price.
- `compat.supportsReasoningReplay` for `bedrock-converse-stream` models in
  `models.json`. When `false`, reasoning from earlier assistant messages is
  not sent back.
- `pidrei_tui`: `format_program_resume()`, `format_program_resume_clear()`
  and `take_program_resume_token()`, and `Editor.confirm_autocomplete()`, so
  an editor subclass can apply the selected autocomplete suggestion the way
  `tui.select.confirm` does.

### Changed

- GitHub Copilot keeps the prompt cache when the thinking level changes on
  supported Claude 5.x and GPT-6 models, and when tools change on supported
  Claude 5.x models. Copilot Claude models now support cache warming, and
  GPT-5.3 Codex and the MAI-Code models receive system messages sent during
  a conversation in place, where they take effect.
- Ant Ling loads its models from models.dev: Ling 3.0 Tiny, 3.0 Flash, 3.0
  Flash VL, 3.1 Flash and 3.2 Flash replace the retired Ling 2.6 and Ring 2.6
  models, and thinking is either off or high. The default model is
  `Ling-3.1-flash`. `thinkingFormat: "ant-ling"` in `models.json` is still
  accepted, as a deprecated alias for `"deepseek"`.
- An invalid `models.json` is shown as a warning instead of an error in
  interactive mode, and `--list-models` prints it as
  `Warning: models.json error: ...`.
- Model catalog regenerated from models.dev.
- Qwen Token Plan lists the `low` thinking level for
  `deepseek-v4-flash-0731` and `deepseek-v4-pro-0813`, which models.dev
  added.

### Removed

- **Breaking:** the provider attribution switch: the
  `enableProviderAttribution` setting, its row in `/settings`, the
  `PIDREI_PROVIDER_ATTRIBUTION` environment variable, and
  `SettingsManager.get_enable_provider_attribution()` /
  `set_enable_provider_attribution()`. Pi removed the setting it came from
  together with its install telemetry. The attribution headers for
  OpenRouter, NVIDIA and OpenCode can no longer be turned off; a leftover
  setting is ignored.

### Fixed

- Print, JSON and RPC modes report an invalid `models.json`. A typo such as
  `"contextWindow": "32000"` showed up only as `Model "..." not found` or
  `No API key found`. `create_agent_session_services()` returns the error as
  a warning in its diagnostics, so every mode and SDK runtimes report it.
- Key hints that named the wrong keybinding or a fixed key: the extension
  editor and the session rename name `tui.input.submit`, `/hotkeys` names
  `tui.select.cancel` for cancelling autocomplete, and the settings list and
  submenu, the `/config` selector, the session selector and the fullscreen
  copy setting follow remapped keys.
- The hint of a running `!` command names the configured `app.interrupt`
  key, the one that cancels it.
- `app.message.followUp` (Alt+Enter) with an autocomplete menu open applies
  the selected suggestion, as Enter does, instead of queuing the half-typed
  text: a completed command name is queued, other completions are inserted
  without queuing.
- `!!` commands no longer count toward the context estimate. The model never
  sees their output, so large outputs do not trigger an early compaction or
  crowd out recent history.
- Kitty images no longer disappear in Konsole: image IDs fit a signed 32-bit
  integer.
- Regular mode no longer clears the screen and the scrollback when an
  appended Kitty image reaches past the bottom of the screen.
- Amazon Bedrock Kimi K3.1 and GLM 5.3 follow the selected thinking level;
  they always reasoned at `max`. Bedrock models outside the Claude and GPT
  families send `reasoning_effort` whenever their thinking level map has the
  selected level. Kimi K3 and K3.1 no longer send earlier reasoning back to
  Bedrock, which could make later turns fail.
- Amazon Bedrock Claude models with adaptive thinking reason at `max` when
  the `max` thinking level is selected; they were sent `high`.
- A file name such as `foo.md`, `main.py` or `lib.rs` is no longer rendered
  as a link to `http://foo.md`. Bare text becomes a link only when it starts
  with `http://`, `https://`, `ftp://` or `www.`, or is an email address.
- GitHub Copilot models on the `openai-completions` API keep their reasoning
  state between turns: Copilot's `reasoning_opaque` is stored on the thinking
  block and sent back with the reasoning text.
- Codemode image generation no longer reports success when OpenRouter
  returned no choices, an error, or an unsuccessful finish reason. Image
  usage includes reasoning tokens, image tokens are priced at the model's
  image output rate instead of the text rate, and OpenRouter's reported cost
  is used when it gives one.

### Not ported

- Pi's `pi-image` API and Radius image generation and catalog models: Radius
  is not ported.
- Pi's removal of its install telemetry (`/api/report-install`,
  `PI_TELEMETRY`): pidrei never had it.
- Pi's Windows fix for Ctrl+Break, its `/bug` hint wording and its `/llama`
  fix: pidrei is POSIX-only and has neither `/bug` nor the llama.cpp
  extension.

## [1.6.1.1] - 2026-11-27

### Changed

- HTTP connections use TCP keepalive and, on Linux, a 30 second TCP user
  timeout. A connection whose peer stopped answering fails within about a
  minute with a timeout error, instead of waiting for the HTTP idle timeout
  (`httpIdleTimeoutMs`).
- Bumped the httpunk dependency to 0.6.0.
- Bumped the punkreq dependency to 0.4.0.

### Fixed

- Network failures are retried whatever the operating system or the HTTP
  stack calls them. A response cut off mid-stream on an HTTP/1 connection, a
  failed write, an unreachable network or a failed DNS lookup ended the turn
  instead of being retried, because the automatic retry recognised a network
  failure by its error text. These errors now read, for example, `Could not
  connect to api.anthropic.com` or `Connection to api.anthropic.com was lost`;
  the underlying error is kept in the session file as a `network_error`
  diagnostic on the message.
- `retry.provider.maxRetries` also retries a request that failed before any
  response arrived (connection refused, reset or timed out), as Pi does.
  Only responses with a retryable HTTP status were retried.

## [1.6.1.0] - 2026-11-25

Tracks [Pi 1.6.1](https://github.com/earendil-works/pi/releases/tag/v1.6.1).

### Added

- `compat.supportsStrictMode` for `google-generative-ai` and `google-vertex`
  models in `models.json`, so Gemini 3+ models served under IDs without the
  version can use strict tools (`VALIDATED` function calling). Unset keeps
  the detection by model ID.
- A `blockedKind` option for `ctx.ui.select()`, `ctx.ui.confirm()` and
  `ctx.ui.input()` that sets the kind of blocked program status (OSC 7501) the
  dialog reports, for example `{"blockedKind": "permission"}` for a select
  that approves an action. `confirm()` reports `permission` by default,
  `select()` and `input()` `question`.
- `full_output_error` in the bash tool's structured output, and
  `fullOutputError` in its details, in `BashResult` and in
  `BashExecutionMessage`: the reason when truncated output could not be saved
  to a temp file. `!` command output that was truncated without a saved file
  now says so in the model context and in the TUI.
- The `gpt-6-luna-decisions` decision model on GitHub Copilot, callable from
  codemode `models.classify()` with text and images.
- `responseId` on codemode `models.classify()` results, and `response_id` on
  `pidrei_ai` classifier results, when the service reports one. OpenRouter's
  System One fills it with its generation ID, and the cost OpenRouter billed
  now replaces the catalog estimate (`cost.total_from_provider`), as it does
  for chat.
- `pidrei_mcp`: `create_mcp_result_schema(output_schema)`, the output schema
  of an MCP tool for programs that call it: the whole `CallToolResult`, with
  the tool's own output schema as `structuredContent` and its local `$ref`s
  rewritten to resolve there.
- `pidrei_mcp`: `to_mcp_model_content(server, result, options)`, a result's
  model-facing content: embedded text blobs as text, binary resources saved
  through the caller's `McpOutputSaver` (left out without one), and resource
  links that name the caller's `read_resource_tool`.

### Changed

- **Breaking:** the `showCacheMissNotices` setting is replaced by one setting
  per transcript notice: `notices.cacheMisses`, `notices.cacheWarming`,
  `notices.compactionCosts` and `notices.reasoningDrops`, configured under
  Notices in `/settings`. An existing `showCacheMissNotices` value is migrated
  to all four. `SettingsManager.get_show_cache_miss_notices()` and
  `set_show_cache_miss_notices()` are removed; use `get_notices()` and
  `set_notice()` instead.
- `after_provider_response` also fires for HTTP error responses (4xx/5xx) and
  for each retried attempt on OpenAI, Azure OpenAI, Anthropic and Google
  models, as it already did for OpenAI Codex, Mistral and Amazon Bedrock, so
  extensions can read the status and `retry-after` of rate-limited requests.
- `pidrei_ai`: `on_response` is also called for HTTP error responses and for
  each retried attempt by the `openai-completions`, `openai-responses`,
  `azure-openai-responses`, `anthropic-messages`, `google-generative-ai` and
  `google-vertex` APIs, OpenRouter image generation and classifiers. Google
  reports error responses with empty headers.
- `pidrei_ai`: the Google client follows `@google/genai` 3.6.1.
  `GoogleApiThinkingLevel` now includes `"XHIGH"` and
  `ResolvedGoogleThinkingLevel` includes `"xhigh"`, and a
  `google-generative-ai` model with an empty base URL uses API version `v1`
  instead of `v1beta`.
- Model catalog regenerated from models.dev.
- The default model of Cloudflare Workers AI and Cloudflare AI Gateway is now
  `@cf/zai-org/glm-5.3`: models.dev no longer lists the previous default,
  `@cf/moonshotai/kimi-k2.7-code`, on Workers AI.
- Qwen Token Plan Individual lists `qwen4-max` in place of
  `qwen4-max-preview`, which models.dev renamed.
- Bumped the pydantic-monty dependency to 1.7.0.
- Codemode scripts can import `colorsys`, `keyword`, `stat` and `statistics`,
  use `from module import *` and `typing.cast`, and subclass a class they
  define (without `super()`). `await` inside a plain `def` is now a syntax
  error.

### Removed

- The experimental first-time setup dialog, which only ran with
  `PIDREI_EXPERIMENTAL=1` and only asked for a theme. A new installation
  starts in the system theme, which follows the terminal's colors; `/settings`
  changes it.

### Fixed

- Selecting the `xhigh` thinking level for Gemini 4 Hydrogen and Neon on the
  `google` and `google-vertex` providers failed with `Unsupported Google
  thinking level mapping ... xhigh -> xhigh` before any request. It is now
  sent as `thinkingLevel: "XHIGH"`; models that use token budgets use the
  `high` budget for it.
- `google-vertex` Gemini 2.5 Flash-Lite got the Gemini 2.5 Flash thinking
  budgets (`minimal` sent 128 tokens instead of 512); both Google APIs now
  share one budget table.
- Google responses ending with the finish reasons `MISSING_THOUGHT_SIGNATURE`,
  `MALFORMED_RESPONSE`, `ESCALATION`, `PUP_LIMITED_DISABLED` or `MODEL_ARMOR`
  failed with `Unhandled stop reason`; they now end as errors.
- Gemini 3+ models whose IDs carry a prefix, such as `vendor-gemini-4-argon`,
  were treated as older Gemini models: they now get strict tools, tool-call
  IDs and images inside function responses.
- Google prompt blocks were reported and retried as incomplete streams. The
  error now names the block reason and the safety ratings, and a stream that
  really ends early reports how many chunks arrived.
- `ctx.ui.paste_to_editor()` and `ctx.ui.set_editor_text()` did not repaint
  the editor when called outside terminal input handling, such as after an
  `await` in a command handler.
- The bash tool returned `(no output)` when the output ended with a line over
  50KB followed by an empty line; it now shows the end of that line.
- `/tree` navigation added the branch's prompts to Up-arrow history again on
  every navigation; prompts already in history now move to the most recent
  position instead of repeating. `pidrei_tui`: `Editor.add_to_history()`
  moves an existing entry instead of storing it again.
- Copies on Wayland silently failed when `wl-copy` guessed a non-text MIME
  type from the copied text, for example `application/x-ruby` for text
  starting with `def`, which clipboard managers such as Klipper discard;
  pidrei now copies as `text/plain`.
- With the temp directory full, over a per-user quota or not writable, the
  bash tool's result was only the operating system error, and the command's
  output and exit code were lost; a `!` command's result was not recorded in
  the session; and Ctrl+G ended pidrei. The bash tool and `!` commands now
  keep the truncated output and say why the full output could not be saved,
  and the external editor reports the failure and leaves the prompt
  unchanged.
- A `!` command that had already finished was reported as cancelled when Esc
  was pressed while its full output was still being written to the temp
  file.
- A failed crash-log write replaced the rendered-line-width error, so the
  error named the log file instead of the component that overflowed.
- `/login` showed a provider as configured when its stored `auth.json` key is
  a `!command` that fails, while requests failed with `No API key found`.
  `/login` now shows `stored key did not resolve`,
  `get_provider_auth_status()` returns
  `AuthStatus(configured=False, source="stored")`, and entering the same
  `!command` again in `/login` runs it again instead of reusing the cached
  failure.
- Dialogs shown before interactive mode starts, such as the project trust
  prompt and the missing session folder prompt, reported no `blocked`
  program status (OSC 7501). Blocked messages of multi-line dialog titles are
  now the first line only, for example `Trust project folder?` instead of the
  folder path and explanation. The project trust prompt reports
  `kind=permission`.
- Pressing the confirm key twice on a startup prompt, such as the project
  trust prompt or the missing session folder prompt, could tear the prompt
  down twice.
- GitHub Copilot listed decision models the account cannot use, such as
  `microsoft-decision-1` on plans that do not include it, where every call
  failed with HTTP 400. After `/login` or the next token refresh, only the
  decision models in the account's Copilot model catalog are listed.
- RPC mode, session loading, large pastes and MCP Streamable HTTP events
  rescanned an incomplete line on every chunk, which made large lines, such
  as messages with images or multi-MiB tool results, take time quadratic in
  their size.
- Streamed provider responses ended an event early when a CRLF line ending
  was split across two network chunks.
- A UTF-8 byte order mark at the start of a command's output, for example
  from `cat` on a file saved with one, reached the model and the `!` command
  display as an invisible character. At the start of a streamed provider or
  MCP response it hid the first event. It is now dropped.
- `!` command output came back collapsed after compaction, `/reload`,
  `/resume` or `/tree` while ctrl+o was set to expanded.
- More temporary provider failures are retried automatically: Cloudflare
  HTTP 525, gateway errors such as "The provider is temporarily unavailable"
  and partial responses, Anthropic `api_error` events during streaming,
  OpenRouter's "Provider returned an empty response" and "stopped before
  completing the response", streams ending with `finish_reason: "error"`,
  "Repeat the request later" and "admission ceiling" responses, and "request
  rate increased too quickly" throttling.
- Mistral's `finish_reason: "error"` message carried a " (server error)"
  suffix that only existed to match the retry classifier; it now reads
  "Provider stopped with: error" and is still retried.
- Request errors whose code contains `request_too_large` inside a longer
  identifier, such as `plugin_request_too_large`, triggered compact-and-retry
  as if the context had overflowed.
- Thinking `off` failed with HTTP 400 on Claude Sonnet 5.5 through GitHub
  Copilot, and on Claude Opus 5.5 and Sonnet 5.5 through Cloudflare AI
  Gateway and Vercel AI Gateway. The catalog now takes whether a Claude model
  can turn thinking off from Anthropic's own models.dev entry, for every host
  that serves it (Amazon Bedrock included), and selecting `off` on those
  models uses the lowest supported level.
- `openai-codex` started GPT-6 requests at `medium` regardless of the
  selected thinking level. Requests now start at the selected effort and send
  updates only when it changes.
- GPT-6.2 dropped earlier reasoning as `prefix_mismatch` after the OpenAI
  Codex WebSocket connection expired or pidrei was restarted, because
  replayed tool calls lacked the `status: "completed"` the API had returned
  on them, and their arguments were written with spaces the API's own copy
  did not have.
- A proxy set in the Amazon Bedrock credential's `env` in `auth.json` was
  ignored; it now applies to the Bedrock request and to the AWS credential
  requests (SSO, STS).
- HTTP 400 after tool calls without text on Cloudflare Workers AI's GPT-OSS
  120B and 20B, Granite 4.0 H Micro, and Llama 3.3 70B Instruct FP8 Fast.
- HTTP 400 for non-strict Anthropic tools with Draft 7 tuples: their declared
  `$schema` is now preserved.
- OpenAI Decisions (`gpt-6-luna`) usage dropped cache read and write tokens;
  they are now reported separately from input, at an unchanged cost.
- Extension providers with `fetch_models` re-merged the whole model catalog
  on every lookup, which made model lookups quadratic in catalog size. The
  merge now runs once per published refresh.
- The model list still offered models their providers shut down:
  `gpt-5-chat-latest` on `openai` and `azure`, Groq's `llama-3.1-8b-instant`,
  `llama-3.3-70b-versatile` and `qwen/qwen3.6-27b`, and the undocumented
  `mistral-medium-3.5` (use `mistral-medium-latest` or `mistral-medium-2604`).
- Markdown after an unclosed `$` before a number, such as `+$50`, rendered as
  raw text for the rest of the paragraph.
- A bare URL that runs into a multi-megabyte line made the rendered output
  grow with the square of its length in terminals with OSC 8 hyperlinks:
  `hyperlink()` no longer links URLs longer than 8192 characters.
- Requests to MCP servers that echo request IDs as strings (`"1"` for `1`)
  timed out instead of matching the response.
- `openai-completions` dropped OpenRouter's `native_finish_reason`, the
  upstream provider's own finish reason. `raw_stop_reason` now records it
  next to `finish_reason`, such as `stop.MALFORMED_RESPONSE`, and error
  messages include it, such as `Provider finish_reason: error
  (native_finish_reason: MALFORMED_FUNCTION_CALL)`.
- OpenRouter turns ended silently when the upstream provider failed after
  streaming only reasoning, such as Gemini's `MALFORMED_RESPONSE`, which
  OpenRouter reports as `finish_reason: "stop"`. A `stop` without text or
  tool calls whose `native_finish_reason` is not a clean stop is now an
  empty-response error and is retried.
- The `thinkingLevelMap` description in the `models.json` schema and
  reference suggested that `xhigh` and `max` are unsupported; it now says
  they are opt-in and only offered when mapped to a string, and the models
  guide explains how to map thinking levels.
- Mistral streams failed on an event without data; such events are now
  skipped.
- `pidrei_ai`: OpenRouter image generation never retried a failed request,
  whatever `max_retries` said.

### Not ported

- Pi's `pi-decision` API and the Radius decision models that use it: Radius
  is not ported.
- Pi's Windows fixes (shutdown cleanup when the console window closes, Git
  Bash discovery through `git` on `PATH`, the double right-click paste in
  Tabby, `pi update` run from WSL): pidrei is POSIX-only and has no
  self-update machinery.
- Pi's note for Mermaid diagrams wider than the terminal: pidrei does not
  render Mermaid diagrams.
- Pi's first-time setup analytics question: pidrei sends no telemetry.

## [1.6.0.0] - 2026-11-20

Tracks [Pi 1.6.0](https://github.com/earendil-works/pi/releases/tag/v1.6.0).

### Added

- GPT-6.2 Astra and GPT-6.2 Sol on the `openai`, `azure` and `openai-codex`
  providers. Both reject reasoning effort `none` and `minimal`, so thinking
  level `off` is unavailable. Azure serves them with a 1.05M context window;
  Codex serves GPT-6.2 Sol with 500K and GPT-6.2 Astra with 272K.
- `qwen4-max-preview`, `deepseek-v4.1-flash` and `deepseek-v4.1-flash-1017`
  on the Qwen Token Plan Individual providers, and the per-plan key variables
  `QWEN_TOKEN_PLAN_TEAM_API_KEY`, `QWEN_TOKEN_PLAN_TEAM_CN_API_KEY`,
  `QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY` and
  `QWEN_TOKEN_PLAN_INDIVIDUAL_CN_API_KEY`; the shared
  `QWEN_TOKEN_PLAN_API_KEY` and `QWEN_TOKEN_PLAN_CN_API_KEY` still work.
- A transcript notice when OpenAI drops reasoning items from a request, such
  as `OpenAI dropped 2 reasoning items: prefix_mismatch (details in session)`
  after compaction on GPT-6.2. Like the Anthropic thinking notice, it is
  shown when `showCacheMissNotices` is on and only when more items are
  dropped than in the previous response. Both notices now name the reasons.
- `pidrei_ai`: the `google-generative-ai` and `google-vertex` adapters honor
  the `fetch` request option (Vertex ADC token requests do not go through
  it), and the OpenAI Responses, Azure OpenAI Responses and OpenAI Codex
  providers record `openai_input_transformations` assistant message
  diagnostics, which list the replayed reasoning items the API withheld from
  the model and why, such as `prefix_mismatch` or `organization_mismatch`.
- `pidrei_tui`: `TUI.set_suspend_signal_handler()` sets a handler for a
  SIGTSTP received while the TUI owns the terminal, from `start()` until
  `stop()`; the host's own SIGTSTP handler forwards the signal with
  `TUI.suspend_signal()`, which returns False when no handler applies.
- `pidrei_mcp`: `mcp_server_summary(description, instructions)`, a server's
  one-line summary as pidrei's system prompt shows it: the first line of the
  configured `description`, else of the server's `initialize` instructions.

### Changed

- **Breaking:** the lines a component's `render()` returns are read-only
  (typed `Sequence[str]`), and `Container` now returns the same cached list
  while its children are unchanged, as `Text`, `Markdown` and `Box` already
  did. Extensions that modify render output in place, including
  `super().render()` in a `Container` subclass or an embedded component's
  output, must copy it first: `lines = [*super().render(width)]`.
- The default model for the `openai`, `azure` and `openai-codex` providers is
  GPT-6.2 Sol (`gpt-6.2-sol`) instead of GPT-6.1 Sol, at the same price.
- The find tool's path patterns are relative to the search directory, like
  grep's `glob`: `src/*.ts` finds `src/a.ts` but no longer `pkg/src/a.ts`;
  use `**/src/*.ts` to match at any depth. Patterns without `/` still match
  file names at any depth.
- Anthropic message threads are on by default for any provider whose
  `baseUrl` is on `api.anthropic.com`, not only the `anthropic` provider.
- `openai-completions` sends the system messages of reasoning models (the
  system prompt and mid-conversation system messages) with the `developer`
  role only to `api.openai.com`; all other hosts, including Azure and
  OpenRouter, get `system`. Set `compat.supportsDeveloperRole` in
  `models.json` to override.
- A Google `CONTINUATION` finish ends the turn with stop reason `length`
  instead of an error.
- Qwen Token Plan providers use the current gateways
  (`token-plan.maas.qwencloudapi.com` international,
  `token-plan.maas.qianwenaiapi.com` China), and `qwen-token-plan` and
  `qwen-token-plan-cn` are named "Qwen Token Plan Team" and "Qwen Token Plan
  Team CN". Provider IDs are unchanged, and the old `aliyuncs.com` hosts
  still work.
- The resume command printed on exit is on its own line after `To resume
  this session:`, so it can be selected with a triple-click.
- Model catalog updates from pi.dev are the ones published for the Pi
  version this release tracks, instead of always the newest, whose entries
  can rely on a newer Pi.
- Model catalog regenerated from models.dev.
- Bumped the pydantic-monty dependency to 1.6.0.

### Removed

- The retired `deepseek-v3.2` and `deepseek-v4-flash` from the Qwen Token
  Plan Team providers; use `deepseek-v4-flash-0731` or `deepseek-v4.1-flash`.
- `pidrei_ai`: the unused `map_stop_reason_string()` from
  `pidrei_ai.api.google_shared`.

### Fixed

- The read tool stored a note that the current model does not support
  images, which was replayed to the model as stale text after switching to a
  vision model. The image is still replaced with a placeholder per request
  for models without image input, and the read result shows the warning in
  the TUI only, also when collapsed.
- MCP tools loaded by `tool_search` were dropped on resume and `/reload` when
  an extension deactivated only its own tool at `session_start`.
- The find tool returned no results for patterns starting with `./`, such as
  `./src/*.ts`, and matched path patterns through folders above the search
  path: with the project in `~/src/app`, `src/**/*.ts` returned every `.ts`
  file in the project.
- `/export` HTML showed raw terminal hyperlink escape codes around links in
  custom tool output; links are now clickable.
- The bash tool returned no output, with a footer like `[Showing lines 3-2
  of 2]`, when the output ended in one line longer than about 100KB, such as
  a `grep` match in a minified file; it now shows the end of that line.
- Provider errors that report only a socket error code, such as
  `read ECONNRESET`, `write EPIPE` or `connect ETIMEDOUT`, or read
  "Connection closed.", were not retried.
- `/resume` sometimes selected an unrelated session while the list reloaded
  after deleting or renaming a session.
- Groq Qwen models failed with `400 Unexpected message role`: OpenAI-compatible
  providers other than OpenAI now receive system messages with the `system`
  role.
- `enabledModels`/`--models` warnings such as `No models match pattern
  "github-copilot/nope"` were written over the interactive TUI on every
  `/new`, `/resume` and `/fork`, which left stale lines in fullscreen mode.
  They are now shown once at startup, in the chat in interactive mode and on
  stderr in other modes; RPC mode no longer repeats them on stderr for each
  `new_session`, `switch_session` or `fork`.
- Pressing Esc during a batch of tool calls left the calls that had not
  started yet without a result in the session; they now get an "Operation
  aborted" result.
- An unreadable `CHANGELOG.md` printed `Warning: Could not parse changelog`
  over the interactive TUI; it now shows no changelog notes.
- Problems found when replacing the session with `/new`, `/resume`, `/fork`
  or RPC `new_session`, `switch_session` and `fork` were never shown, for
  example a project extension that fails to load after `/resume` into
  another project, or an `enabledModels` pattern that matches nothing after a
  settings change. Interactive mode now shows them in the chat, and print,
  JSON and RPC modes write them to stderr; a problem already reported is not
  repeated. SDK hosts can call the new
  `AgentSessionRuntime.take_unreported_diagnostics()` at startup and after
  each replacement to get each diagnostic once.
- RPC `new_session`, `switch_session`, `fork` and `clone` ran extension
  `session_start` and `resources_discover` handlers twice for the new
  session. RPC clients now also receive events emitted by `session_start`
  handlers, such as `entry_appended` for entries they append.
- An exception raised by an extension's `pi.events` handler was written over
  the interactive TUI. It is now reported like other extension errors: in the
  chat in interactive mode, as `extension_error` in RPC mode and as
  `Extension error (...)` in print mode. Errors from a handler that fails
  after its session was replaced are dropped.
- `AgentSession.reload()` did not emit `session_start` to extensions when the
  SDK host had bound them with empty bindings, after it had already emitted
  `session_shutdown`. Extensions that start work in `session_start`, such as
  the MCP extension connecting its servers, stayed stopped after a reload.
- `--mode json` dropped events emitted by extension `session_start`
  handlers, such as `entry_appended` for entries they append, at startup and
  after an extension replaces the session.
- `Could not restore model <provider>/<model>. Using <fallback>` was shown
  only at interactive startup: resuming or forking into a session whose model
  no longer exists or has no login switched to another model without notice,
  and print, JSON and RPC modes never showed it. It is now reported in every
  mode, at startup and after `/resume`, `/fork` and RPC `switch_session` or
  `fork`.
- Fullscreen scrolling in long sessions saturated a CPU core by rendering the
  whole transcript on every wheel event and scroll key; scroll frames now
  reuse the previous output. Containers no longer copy every rendered line on
  every frame, and column slicing is faster for text without combining
  characters.
- Search in `/login`, `/logout`, `/scoped-models` and `/resume` kept the
  highlight on the row scrolled to before typing, so Enter picked whichever
  entry landed there instead of the best match; a query now highlights the
  top match, as `/model` does.
- Moving the cursor in a search field with Left, Right, Home or End moved the
  highlight back to the first entry in `/login`, `/logout`, `/model`,
  `/scoped-models`, `/resume`, `/settings`, the per-model settings model
  picker and `pidrei config`.
- Output written to stdout or stderr just before pidrei exited, for example
  by an extension while the session shut down, could be cut off when quitting
  a session that prints no resume command, after a fatal error, and when
  leaving the `--resume` picker or `pidrei config`; it is now written before
  pidrei exits.
- `kill -TSTP` from outside pidrei stopped it without restoring the terminal,
  which left mouse tracking and the Kitty keyboard protocol on at the shell
  prompt. pidrei now suspends as with Ctrl+Z and redraws on `fg`.
- Changing the thinking level on the `openai-codex` provider invalidated the
  prompt cache on GPT-6 models; thinking level changes are now sent as
  `configuration_update` input items, as on the `openai` provider.
- The `openai-codex` provider got almost no prompt cache hits for the system
  prompt on GPT-6.2 models. The system prompt is now sent as the first
  `developer` input item, and no `instructions` field is sent.
- The `openai-codex` provider ignored a model's `maxTokens`; it is now sent
  as `max_output_tokens` (at least 16) unless the model sets
  `compat.supportsMaxOutputTokens: false`.
- The OpenAI Codex WebSocket 60-minute connection limit failed the turn when
  it hit mid-stream, for example during long thinking. The request is now
  retried on a fresh connection, and new requests stop reusing a cached
  connection after 45 minutes instead of 55.
- A turn that started at the moment an idle OpenAI Codex WebSocket connection
  expired could be handed that connection as it was being closed, and fell
  back to SSE for the rest of the session.
- Unscoped syntax-highlighted text inherited the terminal foreground and
  became unreadable on contrasting tool cards.
- `/copy` said "No agent messages to copy yet." after Esc during a tool call
  or after a provider error; it now copies the previous answer. RPC
  `get_last_assistant_text` skips the same messages.
- `pi.exec()` reported exit code 0 for commands ended by a signal, such as a
  timeout, a cancellation or a crash; it now reports 128 + the signal number,
  like a shell (143 for SIGTERM, 137 for SIGKILL).
- GitHub Copilot Gemini and Kimi models (`gemini-4-argon`, `gemini-4-carbon`,
  `gemini-3.8-flash`, `kimi-k3`) never received the thinking level, and
  Copilot usage always reported 0 reasoning tokens.
- Tools with `strict: "prefer"` constrained sampling whose schema has a node
  without a `type` (such as `items: {}` or a bare `const`) were sent in strict
  mode, which OpenAI rejects with a 400 error; they now fall back to
  non-strict mode, and `strict: "require"` fails locally. Nodes with only an
  `enum` stay strict.
- Mistral Large 4 tool calls stalled for minutes: Mistral models no longer
  receive strict tools unless `compat.supportsStrictMode` is set.
- Non-strict Anthropic tool schemas dropped the root `additionalProperties`,
  so the model was not told that extra arguments are forbidden.
- GitHub Copilot models on the Responses API (GPT, Grok, MAI-Code) filled
  omitted optional tool arguments with empty strings or invented values;
  their tools now send `strict: false`, or `strict: true` for tools with
  constrained sampling. Copilot's Claude models also send `strict: true` for
  those tools, as direct Anthropic does.
- Fullscreen Kitty images disappeared after a full redraw such as a window
  resize.
- Text after a multi-row inline image in Markdown was drawn over the image
  when the image's rows were joined with hard line breaks.
- Kitty and iTerm2 images covered overlays drawn over them. An image that an
  overlay overlaps is now removed while the overlay is open and drawn again
  when it closes; images beside an overlay, such as a sidebar, stay visible.
- Enter on a Tab path menu for an absolute path (`look at /tmp/fi`) or a
  slash command argument menu (`/open /tm`) submitted the prompt instead of
  accepting the completion.

### Not ported

- Pi's llama.cpp changes (the new default port, images for llama.cpp
  decision classifiers): the llama.cpp extension is not ported.
- Pi's captured git and npm output while packages install in interactive
  mode, with its `Installing <source>...` announcement and git environment
  that never prompts: pidrei has always captured git output during package
  installs, in every mode, so it is never drawn over the interface.
- Pi's self-update, packaging and Windows fixes (`pi update` on Windows
  managed installs, extension npm dependencies in the standalone binary):
  pidrei has no self-update machinery, is not a standalone binary and is
  POSIX-only.
- Pi's `undici` security update: pidrei does not use undici.

## [1.5.2.1] - 2026-11-12

### Changed

- Updating a git package removes untracked files from its checkout
  (`git clean -fdx`) after moving it to a new commit, as Pi does. When the
  clean fails, for example because another pidrei session has files open
  there, the update prints a warning and the next update retries the clean.

### Fixed

- Updating a git package installed without a pinned ref could move it to
  another branch: the first update left the checkout detached, and the next
  one checked out the alphabetically first remote branch, such as `develop`
  or `gh-pages` instead of `main`. Updates now follow the checkout's upstream
  branch, or the remote's default branch when it has none, and hard-reset to
  it, as Pi does. A checkout already left detached or on another branch is
  brought back to the remote's default branch by the next `pidrei update`.
  This affected `pidrei update`, `pidrei install` of a source that is already
  installed, and the refresh of `-e git:…` sources at startup.
- The startup check for package updates and the package manager's other git
  reads give up after 10 seconds instead of waiting on an unresponsive
  remote, and the check's remote reads no longer let git ask for credentials
  on the terminal underneath the interface, as it did for a private or
  deleted https remote without a credential helper.
- `pidrei update` prints the package manager's warnings. When nothing was
  updated and a warning was printed, it says `No packages were updated, see
  the warnings above` (or `<source> was not updated, see the warnings
  above`) instead of claiming the packages are up to date.
- RPC mode could drop a command it had already received when an extension
  called `ctx.shutdown()` while idle; the command is now answered before the
  process exits.
- In sessions using virtual models, a model change made while a prompt was
  starting could leave the previous model recorded as the session's
  selection, so resuming the session restored the older model.

## [1.5.2.0] - 2026-11-11

Tracks [Pi 1.5.2](https://github.com/earendil-works/pi/releases/tag/v1.5.2).
PiDrei skipped Pi 1.5.1, so this release also carries its changes.

### Added

- `pidrei auth login <provider>` signs in to a provider from the shell
  without starting a session, then exits; `--api-key` saves an API key
  instead, and `--no-browser` signs in with a device code or a pasted code.
  `pidrei auth logout <provider>` removes the stored credentials, like
  `/logout`. Ctrl+C ends the command as it ends every other pidrei shell
  command, without Pi's `Login cancelled.` line; nothing is saved before a
  login completes.
- Anthropic sessions use message threads: each request sends only the new
  messages and the server continues from the previous reply, falling back to
  the full request when the conversation changed (after compaction or a tool
  list change, for example). On by default for the `anthropic` provider on
  `api.anthropic.com`; set `compat.supportsMessageThreads` in `models.json`
  to enable it for gateways that forward the `thread` field, or to turn it
  off. Cache warming never touches the session's thread.
- When a session's working directory no longer exists, for example after the
  project folder was renamed, interactive mode offers `Continue`, `Fork` or
  `Cancel` instead of only continuing. `Fork` copies the session into the
  current directory as a new session with a new ID, like `--fork`, so the
  next resume no longer asks. This applies at startup (`--session`,
  `--resume`), to `/resume`, to `/import` and to `ctx.switch_session()`.
- `pi.register_markdown_transformer()` takes an optional
  `{"messageTypes": [...]}` that selects the Markdown surfaces a transformer
  runs on: besides user, assistant and thinking Markdown, `custom` (custom
  messages and skill blocks), `summary` (branch and compaction summaries) and
  `changelog` (What's New, `/changelog` and the Update Available note).
  Without options a transformer runs where it did before.
- `ctx.ui.custom()` overlays honor the `blocked` option: pidrei reports that
  it is waiting for input from when the overlay is shown until it calls
  `done()`, also while it is hidden. Closing one overlay keeps other open
  questions blocked.
- `pidrei update` lists each updated git package with its commit change
  (`<source> abc1234 -> def5678`), prints `Packages are already up to date`
  when nothing changed and `Skipped package updates (offline mode)` when
  offline. `PackageManager.update()` reports each changed package as a
  `result` progress event whose `message` holds that line.
- The Microsoft-Decision-1 classifier on GitHub Copilot, callable through
  codemode's `models.classify()`.
- Claude Fable 5.2 (`claude-fable-5-2`) on the `anthropic` provider ($8/$40
  per million input/output tokens, 1M context, 128K output). Like Fable 5.1
  it uses per-message effort and mid-conversation system messages; requests
  its safety classifiers refuse before any output are answered by Claude
  Opus 5 and billed at Opus 5's price. Fable 5.2 and Mythos 5.2 on other
  providers, such as OpenRouter's `anthropic/claude-fable-5.2`, get the same
  per-message effort support.
- The `qwen-token-plan-individual-cn` provider for Qwen Token Plan Individual
  on the China endpoint, using `QWEN_TOKEN_PLAN_CN_API_KEY`, and GLM 5.3 on
  Qwen Token Plan Individual.
- `compat.promptCacheKeyMode` (`"auto"`, `"enabled"` or `"disabled"`) in
  `models.json` enables prompt cache keys for compatible proxies or omits
  them for endpoints that reject them, and
  `compat.requiresNonNullAssistantContent` sends an empty string instead of
  `null` in tool-call-only assistant messages to OpenAI-compatible endpoints
  that require it.
- Syntax highlighting for Dart, Nix, Groovy and Gradle files in read and
  write views.
- Custom read tool operations can stream the file through the new optional
  `create_read_stream`.
- `pidrei_ai`: `cleanup_session_resources(session_id)` frees the per-session
  state of message threads and strict tool limits;
  `StreamOptions.disable_continuation` keeps a request from using or
  replacing server-side continuation state; `pidrei_ai.cache_warming` holds
  the cache warming policy (`evaluate_cache_warming()`,
  `get_prompt_cache_ttl_ms()` and the `CACHE_WARMING_*` constants);
  `Provider.refresh_models_auth = "configured"` marks a provider whose
  catalog needs no credential, so a stale login no longer fails its catalog
  refresh; the schema validator's `validate()` checks a value without
  coercing it.
- `pidrei_mcp`: MCP OAuth sign-in in two halves (`start_mcp_sign_in()` and
  `complete_mcp_sign_in()`, with `listen_for_loopback_sign_in()`,
  `wait_for_loopback_sign_in()` and `response_from_redirect_url()`) and
  `create_mcp_auth_provider()`, moved from pidrei, and the helpers that name
  and configure MCP tools as pidrei does (`create_mcp_tool_name()`,
  `normalize_mcp_input_schema()`, `limit_mcp_content()`,
  `validate_mcp_server_config()`, `is_mcp_server_override()`).
- `pidrei_codemode`: `resolve_schema_ref(ref, root)`, which returns the
  subschema a local `$ref` names.

### Changed

- **Breaking:** a custom grep `read_file` operation is no longer called for
  context lines: the grep tool takes them from ripgrep and no longer reads
  matched files. To search a remote system, override the tool's `execute()`.
- **Breaking:** OpenAI-compatible models no longer send `"tools": []` when
  all tools are disabled in a session that has used tools; the field is
  omitted, which fixes 400 errors (`tools must not be an empty array`) from
  vLLM 0.20+, also behind LiteLLM. Proxies that require `tools` once the
  history has tool calls, such as older LiteLLM versions in front of
  Anthropic, need `compat.requiresToolsWithToolHistory: true` in
  `models.json`.
- `cacheWarming` defaults to `"idle"` instead of `"streaming"`: pidrei also
  keeps eligible prompt caches warm for up to 30 minutes between agent runs,
  but only when a refresh is expected to pay for itself. Set
  `"cacheWarming": "streaming"` in global settings for the previous
  behaviour.
- Consecutive cache warms show as one `Cache warmed: $<total>` line with the
  cumulative cost.
- The default `anthropic` model is Claude Opus 5.5 (`claude-opus-5-5`).
  Other defaults moved to newer models at the same or a lower price:
  `amazon-bedrock` Claude Opus 5.5, `azure` GPT-6.1 Sol, `google` and
  `google-vertex` Gemini 4 Argon, `vercel-ai-gateway` and `baseten` GLM 5.3,
  `minimax` and `minimax-cn` MiniMax-M3, `qwen-token-plan` and
  `qwen-token-plan-cn` Qwen3.8 Max, `opencode-go` Kimi K3.1 Pro, and Kimi
  K2.7 Code for `moonshotai`, `moonshotai-cn`, `huggingface`, `opencode`,
  `openrouter`, `cloudflare-workers-ai` and `cloudflare-ai-gateway`.
- The OpenAI Codex provider is named "OpenAI Codex" again instead of "OpenAI
  Codex (legacy)".
- Standard input, output and error are non-blocking for the whole run
  instead of being switched around each prompt and write. The shell gets
  them back as it handed them over when pidrei exits or is suspended, and
  the terminal is blocking while a program pidrei starts on it is using it:
  the external editor, or what an extension runs between `tui.stop()` and
  `tui.start()`.
- Model catalog regenerated from models.dev.

### Fixed

- The read tool loaded whole files into memory, which ran out of memory on
  large files even with `offset`/`limit`; it now streams the file and keeps
  only the shown lines.
- The edit tool rewrote the line endings of untouched lines in files with
  mixed CRLF/LF or lone CR line endings, and could run out of memory on large
  files after the file was written. The diff now covers only the changed
  lines and their surroundings and is computed before writing.
- The grep tool read every matched file into memory when `context` was set;
  context lines now come from ripgrep, which also fixes UTF-16 files and
  lone CRs in matched lines. The match limit notice no longer appears when
  exactly `limit` matches exist.
- The grep tool's `glob` matched from the folder pidrei was started in
  instead of from `path`. Globs are now relative to `path`, the form grep
  prints its results in, also when `path` is a symlink, and a leading `./`
  is ignored.
- The find tool reported the result limit when exactly `limit` files
  matched, and `limit: 0` in find and ls returned every result or an empty
  listing; limits below 1 now mean 1. A find cancelled during its
  parent-directory lookup still started `fd`.
- A bash command whose shell had exited while a background process it
  started kept writing ignored its timeout and abort until the writer
  stopped. Both now apply until the output closes and stop the background
  processes too, and the timeout error reports the shell's exit code and
  when it exited. Stopping a command no longer falls back to signalling the
  shell's bare process ID, which after the shell exited could belong to
  another process; only its process group is signalled.
- `!` and `!!` commands omitted the truncation notice and full-output file
  link when earlier output chunks had been discarded.
- `ctrl+o` did not expand or collapse the output of `!` and `!!` commands
  run while the agent was working. New output starts in the current expand
  state, no longer disappears when a steering or follow-up message is
  queued, and moves into the chat when the agent finishes.
- Images in steering and follow-up messages, including `prompt()` while
  streaming, were sent and saved at full size; they are resized like images
  in idle prompts. Delivered image-only steering and follow-up messages
  stayed in the pending queue.
- Restoring queued messages to the editor at the moment one was delivered
  could fail the run.
- Prompts and `/tree` navigation could overlap during asynchronous input
  hooks, authentication or branch summaries, and install the wrong
  conversation context.
- Resuming a session restored an old thinking level after `/tree` navigated
  to before a `/thinking` change. Like the model, the live thinking level is
  now recorded on the new branch with the next prompt.
- Ctrl+P did not switch to the only model in scope (or the only available
  model) when the active model was a different one, and cycling forward from
  a model outside the scope skipped the first scoped model.
- Disposing a session runtime tore down extensions before active tools
  finished aborting and their results were recorded.
- OAuth logins such as `openai` and `anthropic` failed with `invalid_grant`
  after pidrei was stopped while it refreshed an expired token: the token
  endpoint had already replaced the refresh token. On exit, pidrei now waits
  for a token refresh in progress to be saved.
- `pidrei update --models` failed with `OAuth refresh failed ...
  invalid_grant` when a provider's login had gone stale. Providers whose
  catalog comes from pi.dev, such as `openai`, no longer refresh their OAuth
  token for a catalog refresh; for providers that list models with the
  login, such as OpenRouter, a failed refresh prints a warning naming
  `pidrei auth login <provider>`, and the other catalogs still refresh.
- With `--offline`, signing in through `/login` still fetched the provider's
  model catalog.
- SDK and RPC reloads replaced extensions while a response or compaction was
  still running; reload now asks the caller to wait.
- RPC mode ignored an extension's `ctx.shutdown()` while idle, for example
  from a timer, until the client sent another command. It now shuts down
  right away when idle; a shutdown requested by an extension command waits
  until the command's `prompt` response is written.
- RPC mode cut off shutdown cleanup, such as a pending MCP token refresh,
  when stdin closed and SIGTERM arrived together, as process managers like
  systemd do, and the refreshed token was lost. Once a shutdown has started,
  a stdin EOF or a single signal no longer interrupts it; a second signal
  still exits at once. Print mode likewise no longer dies from a signal that
  arrives during its final cleanup.
- `/import` of a session whose working directory no longer exists left a
  copy in the session directory, and continuing it left a second copy with
  the same ID; the failed copy is now removed.
- `/reload` and session switches left extension overlays on screen when an
  extension had more than one `ctx.ui.custom()` overlay open: only the
  topmost was removed, and the others kept focus and input. All extension
  overlays, hidden ones included, are now removed and disposed; pidrei's own
  overlays stay open.
- Large pasted text was replaced by literal paste markers when switching
  editors, opening custom UI or restoring queued messages.
- Extension selection dialogs grew beyond the terminal height; they show a
  scrolling window of up to ten options.
- The session-tree search cursor was not shown or positioned for input
  methods.
- The model selector moved the selection when a background catalog refresh
  arrived.
- Internal cursor markers leaked into terminal output with multiple markers
  or horizontally clipped content.
- Markdown showed HTML comments (`<!-- ... -->`) as visible text.
- Inline images in fullscreen mode showed only their first row in Orca.
  Fullscreen now draws Kitty images after the rows they cover on every
  terminal.
- Alacritty hyperlinks were not enabled when `TERM_PROGRAM` was unset;
  detection also uses `TERM` and `ALACRITTY_WINDOW_ID`.
- Under WSL, Ctrl+V did not paste clipboard images or text; Ctrl+V and
  Alt+V are both default paste shortcuts there.
- `pidrei config` ignored custom keybindings from `keybindings.json`.
- Prompt template arguments dropped apostrophes and merged words: an
  apostrophe inside a word, as in `doesn't`, no longer opens a quote, a
  quote with no closing match is kept as text, and `\"` inside `"..."` (or
  `\'` inside `'...'`) gives a literal quote.
- What's New repeated old notes on every fresh launch when the last seen
  version had a suffix, such as a prerelease. A saved version without
  `major.minor.patch` now shows no notes and is replaced by the installed
  version.
- An extension whose entry file is a symlink imported its sibling modules
  from the link's directory; the entry file's real path is used.
- Concurrent OAuth refreshes through symlinked paths to the same `auth.json`
  did not share their lock; the lock is taken on the resolved file.
- `tool_search` and codemode's `search_tools()` did not find a tool by the
  property names and descriptions behind a local `$ref`, as in MCP input
  schemas that keep their models in `$defs`, and codemode's summary of a
  tool's result left out the fields behind one.
- A failed token refresh of an MCP connection registered an OAuth client or
  replaced the PKCE verifier of a sign-in in progress, which made that
  sign-in fail. MCP sign-in now refreshes the stored tokens with the stored
  client even when the loopback callback port changed, instead of
  registering a new client and opening the browser. Ctrl+C in `/mcp` and
  the `--timeout` of `pidrei mcp login` also stop a sign-in while it waits
  up to 25 seconds for another pidrei process's token refresh, and a refresh
  lock that fails for another reason fails the sign-in instead of opening
  the browser.
- `pidrei mcp list` reported MCP servers with
  `"auth": {"provider": "<provider>"}` as needing sign-in although the
  provider was signed in. It now sends the provider's `/login` token and
  refreshes it when it expired; for these servers the sign-in hint names
  `/login <provider>`, and `pidrei mcp login` and `pidrei mcp logout` point
  to `pidrei auth login` and `pidrei auth logout` instead of failing with
  "does not use OAuth".
- MCP stdio server subprocesses survived disconnect or pidrei's exit when
  the server's main process had already exited, and large stdio messages
  were copied and scanned again as each chunk arrived.
- MCP Streamable HTTP SSE replies with CR-only line endings failed with
  "stream ended without a response", JSON replies bypassed the message-size
  limit, and HTTP errors read the whole response body. Oversized replies are
  cancelled, and only the first 8 KiB of an error body is read.
- Anthropic and Bedrock sent `strict: "prefer"` tools strict again on every
  request after Claude rejected them for exceeding its strict tool limits,
  which cost a rejected request per turn; later requests of the same session
  send those tools non-strict right away.
- Anthropic non-strict tool schemas dropped root `$defs` and `definitions`,
  which left property `$ref`s pointing at nothing: Claude produced wrong
  arguments for such tools (common in MCP servers), and some
  Anthropic-compatible gateways rejected the request.
- Anthropic OAuth requests reported an outdated Claude Code version.
- Claude Sonnet 5 requests sent an unsupported temperature parameter.
- OpenCode Go Claude Haiku 5.5 failed with a 400 (`Invalid signature in
  thinking block ...`) after the tool list, system prompt or earlier history
  changed, and kept failing on every retry. OpenCode Go and Zen Claude 5.5
  models, Opus 5 and Fable 5.1 now use per-message effort and send
  `thinking.block_binding: drop_block`, like the Anthropic provider.
- OpenRouter rejected requests with a 400 (`This endpoint's maximum context
  length is ...`) for models whose output limit is close to the context
  window, and pidrei then compacted the session as if the context had
  overflowed. The default output limit now leaves 15% of the estimated input
  unused, and near a full window at most 32,768 output tokens are requested.
- Azure GPT-6 Astra, Luna, Sol, GPT-6.1 Sol and GPT-6.1 Terra used a 272K
  context window instead of the 1,050,000 tokens Azure Foundry deploys them
  with, and Azure OpenAI models lost OpenAI's long-context price tier for
  requests above 272K input tokens.
- Azure OpenAI Responses requests without a session sent
  `"prompt_cache_key": null`; the field is now left out.
- OpenAI Responses requests sent a `session_id` header instead of the
  documented `session-id`.
- Provider streams dropped after the reply had begun were not retried
  automatically.
- Cancelling during lazy provider loading or authentication was reported as
  an error instead of an abort.
- Tool arguments for `{"type": "bigint"}` parameters (TypeBox's
  `Type.BigInt()`) were rejected; `"42"` and `42` now convert to the integer
  42, as TypeBox converts them. A `number` parameter no longer accepts `NaN`
  or infinities, which only values built in code can be.
- The subagent extension example showed running tasks as completed, lost
  failed and aborted tasks, and lost the results of parallel tasks when one
  of them raised. Agent discovery and trust checks use each task's working
  directory, and single and chain results are truncated without losing the
  full tool details.
- The plan-mode extension example missed completion markers in thinking
  blocks and common completion phrases, dropped formatted or long plan
  steps, and sent an extra model turn to acknowledge completion.
- Input piped to a shell command that asks more than one question, such as
  `pidrei auth login`, was dropped after the first line. Each prompt now
  takes the next line, and a prompt that is cancelled leaves what was typed
  so far to the next one.
- Suspending pidrei with Ctrl+Z while a prompt waited for input left the
  shell's terminal in non-blocking mode until pidrei was resumed.

### Not ported

- Pi's preferred partner providers: Radius and OpenRouter listed first and
  marked in `/login` and `/logout`. The provider lists keep their order.
- Radius sign-in through `pidrei auth login radius` and the Radius MCP
  server it configures: Radius is not ported.
- The npm half of Pi's `update` summary (npm version changes and the
  `No packages were updated, see the warnings above` line): pidrei installs
  packages from git and local paths.
- The Extension Updates notice among the `changelog` Markdown surfaces: Pi's
  extension update changelogs are not ported.
- Mermaid diagram rendering and its upgrade (pie charts, author-defined
  styles, clickable labels, diagrams in summaries).
- `{"type": "undefined"}` parameters (TypeBox's `Type.Undefined()`) still
  reject every argument: a Python value cannot be a key set to undefined.
- MCP's `PipeTransport`, the stdio transport over a program the caller
  started.
- Windows fixes (the installer, the powershell tool, `find` path patterns,
  Ctrl+V on native Windows, the subagent example's Bun entry path): pidrei is
  POSIX-only.
- llama.cpp fixes (connection errors, Hugging Face search selection): the
  llama.cpp extension is not ported.

## [1.5.0.0] - 2026-11-09

Tracks [Pi 1.5.0](https://github.com/earendil-works/pi/releases/tag/v1.5.0).

### Added

- GPT-6.1 Terra on the `openai`, `azure` and `openai-codex` providers, with
  tool search, mid-conversation thinking-level changes and thinking `off`;
  Codex offers a 500K context window.
- `pi.exec()` takes `max_buffer`, which limits stdout and stderr combined
  (default 256 MiB). Past the limit the command is terminated, and the result
  has the new `truncated` field set and a nonzero exit code.
- Device-code sign-in (for example GitHub Copilot) opens the verification
  page and copies the code when you press Enter. Providers can turn either
  off with `open_browser_on_confirm: False` or `copy_code_on_confirm: False`
  in the device-code info.
- Extension renderers can format the user's configured keybindings with
  `key_text()` and `key_hint()` from the tool render context and the message
  and entry renderer options.
- The Markdown transform context has `messageId` and `timestamp` for saved
  session entries; both are `None` for live rendering.
- Inline `ctx.ui.custom()` components accept a `blocked` option, so approval
  prompts and other custom dialogs can report that pidrei is waiting for
  input. Overlays ignore it.
- `Usage.cost.total_from_provider` tells billed totals from catalog
  estimates; combined usage counts as provider-reported only when every part
  is.
- `pidrei mcp add --oauth-client-registration <mode>`, and the `auto` and
  `dcr` values of an MCP server's `oauth.clientRegistration`. Both register a
  client dynamically; `auto` is the default. A client registered before stays
  in use while its redirect URI matches.
- `pidrei_ai`: `StreamingJsonParser`, an incremental parser for JSON that
  arrives in pieces, and `ToolCallArgumentsStream`, which every provider now
  uses for streamed tool-call arguments.
- `pidrei_tui`: `replace_control_characters()`, `get_select_page_index()`,
  and `Component.captures_viewport_input`, which sends PageUp/PageDown to a
  focused component instead of scrolling the fullscreen transcript.

### Changed

- **Breaking:** tool argument validation follows Pi's new rules. Failures
  the model sees list Pi's messages (`- path: missing`, `- limit: expected
  number, got string`, `- extra: unknown field`) instead of `jsonschema`'s,
  one per failing keyword; tagged unions are reported by their tag, other
  unions by the closest branch. Coercion follows TypeBox's conversion rules
  first (`"1"` becomes `true` for a boolean, `"42.1"` becomes `42` for an
  integer, `"7"` becomes `[7]`). A `$ref` that names nothing, including one
  to an external document, now rejects only the arguments at its place, and
  external documents are never fetched.
- **Breaking:** `pidrei_ai`'s `append_grammar_tool_input_json_delta()` takes
  the input delta instead of the whole input so far and no longer closes the
  input; close it with the new `close_grammar_tool_input_json()`.
- The default OpenAI model is `gpt-6.1-sol`, including after ChatGPT sign-in
  when no model is selected.
- The model catalog comes from models.dev's v2 catalog: realtime and
  image-only models are no longer offered as chat models, and newer OpenAI
  and Google chat models are included. Regenerated.
- `/model` and `/scoped-models` show a model's name next to its ID when the
  name adds words the ID lacks, such as a renamed `models.json` override.
- A tighter system prompt.
- Large tool calls stream faster: arguments are parsed incrementally, and
  tool rows and streamed answers reuse their highlighting and rendered
  Markdown instead of redoing it on every update.
- The faux provider streams partial tool-call arguments.
- Codemode scripts can import `annotationlib`, `decimal` and `fnmatch`.
- A package whose `[tool.pidrei]` table declares no resource lists loads the
  resources in its conventional directories, as a package without the table
  does.
- Clipboard tools and the browser launcher start from `/`, so a clipboard
  daemon no longer keeps the project directory in use.
- Added the `fqdn`, `idna`, `isoduration`, `jsonpointer`, `rfc3339-validator`,
  `rfc3986-validator` and `uri-template` dependencies (format checks for tool
  argument validation).
- Bumped the httpunk dependency to 0.5.0.
- Bumped the punkreq dependency to 0.3.0.
- Bumped the pydantic-monty dependency to 1.5.0.
- Bumped the tonio dependency to 0.10.7.

### Removed

- `pidrei_ai`'s `parse_streaming_json()`, replaced by `StreamingJsonParser`,
  and the `partial-json-parser` dependency.

### Fixed

- A saved "Do not trust" decision was ignored for projects without
  trust-requiring resources, such as a folder with only `AGENTS.md`. A saved
  decision now takes precedence; auto-trust applies only when none is saved.
- `Shift+Enter` queued a follow-up instead of inserting a newline in Apple
  Terminal setups that send `ESC` + Return.
- The working status disappeared in Rex and iTerm2 during runs in regular
  (non-fullscreen) mode: rendered messages wrote OSC 133 prompt markers,
  which these terminals take for a new shell prompt.
- Compaction, branch summaries and bug-report summaries in SDK sessions
  passed the stored OAuth token to the model as an explicit API key.
- Setting the same active tools in a different order rebuilt the system
  prompt. Tools that stay active keep their order, new ones are appended.
- `pi.exec()` never returned when a command ignored SIGTERM after a timeout
  or cancellation; it now sends SIGKILL 5 seconds later. It also corrupted
  UTF-8 characters split across output chunks, returned an empty `stderr`
  when a command could not be started, and stayed pending while a background
  process the command started kept its output open. A command ended by a
  signal reported a negative exit code; it is 0, as in Pi.
- MCP sign-in accepted authorization endpoints and other OAuth metadata URLs
  that are not `http:` or `https:`, and passed them to the platform URL
  handler. OAuth logins for GitHub Copilot, Kimi Coding and Meta check
  server-supplied URLs the same way.
- The login dialog opened sign-in URLs that are not web URLs, and printed
  control characters from sign-in, device-code and info URLs to the
  terminal.
- `/model` search ranked letters scattered over an earlier part of an entry
  above a real match, and `/resume` search matched scattered letters inside
  session messages and IDs. Session names and working directories still
  match fuzzily; IDs and message text match only as exact substrings.
- HTML export showed a blank page for sessions with thousands of entries,
  and left out the system prompt, the tools and later system updates.
  `pidrei --export` includes them too.
- Aborting a bash command on macOS sometimes ran the next command of a list
  such as `long_step; next_step`.
- Large streamed tool calls took CPU time and memory quadratic in their
  size, and so did streamed responses arriving in large chunks or with very
  long event lines.
- `tui.select.pageUp`/`pageDown` were ignored in slash command and file
  autocomplete, `/settings` and the model, scoped models, login, fork and
  `/mcp` selectors. In fullscreen mode PageUp/PageDown now move an open list
  instead of scrolling the transcript.
- Tool output and `!` command output showed the parameters of control
  sequences with a `<`, `=` or `>` prefix as text, such as `35;59;1M` from a
  mouse report.
- A temporary `-e git:<repo>@<branch>` package stayed on its first checkout;
  it is now fetched and reset to the branch on each start and `/reload`. A
  commit-hash ref already checked out is not fetched.
- Paths next to the home directory were shown with a broken `~` prefix, such
  as `/home/me2/project` shown as `~2/project` when home is `/home/me`.
- `pidrei mcp login -l` and `pidrei mcp logout -l` failed with an unknown
  option. With `-l` they now require a project server; unknown options are
  reported as typed, and a mistyped server name gets a suggestion.
- The external editor never opened. When it fails, a status message such as
  `External editor exited with code 1; prompt unchanged` now says so.
- `tool_search` and codemode's `search_tools()` ranked a tool below tools
  that only mention its name in their descriptions, and found nothing for
  Chinese, Japanese, Thai and other non-ASCII queries. Words in any script
  now match, Chinese, Japanese, Thai and other text written without spaces
  is split into characters, and canonically equivalent text matches.
- Resized photos were sent as multi-megabyte PNGs when JPEG was much
  smaller.
- Skill validation warnings were labeled `[Skill conflicts]` without a name
  collision; they are shown under `[Skill warnings]`.
- Codemode tool declarations included whole union output types in every
  request. Object unions now summarize their keys, and output types that
  name TypedDicts point to `describe_tool()`.
- The model-scope startup notice was left in the shell after exiting
  fullscreen mode; it now appears in the fullscreen header.
- Starting from a deleted working directory crashed; pidrei now asks to
  change to an existing directory.
- A failed session write left the entry in memory, so later entries pointed
  to a missing parent and resumed sessions lost earlier history.
- `/tree` branch summaries ignored the session's thinking level, and
  included failed replies and content that context edits had hidden or
  replaced.
- Hidden thinking with an empty label still added blank rows.
- Replacing an extension editor while a dialog was open hid the dialog and
  left it unanswerable.
- `grep` context lines were offset from the match line numbers in files with
  a lone carriage return.
- `--model <provider>/<id>` failed for provider IDs containing slashes.
- Forking a session was slow on filesystems where opening files is
  expensive.
- A configured package that failed to install crashed startup. pidrei now
  skips it, reports an extension warning and retries on the next start or
  `/reload`.
- The todo extension example crashed the TUI when a tool call failed
  argument validation.
- SIGTERM and SIGHUP killed interactive mode on the spot, without stopping
  the TUI or emitting `session_shutdown`; print and RPC mode exited without
  `session_shutdown`. Every mode now shuts down as on quit.
- Suspending with Ctrl+Z and resuming with `fg` ended pidrei, and resizing
  the terminal did not redraw the screen.
- In RPC mode, extension dialogs ignored their `timeout` and `signal`
  options, and `set_widget()` ignored `placement`. In interactive mode,
  `ctx.navigate_tree()` ignored `custom_instructions` and
  `replace_instructions`, and `with_session` was ignored when switching
  sessions.
- `ctx.ui.set_theme()` with a theme object did nothing.
- A `project_trust` handler returning nothing ended the dispatch; the next
  handler now decides.
- A `tool_result` handler returning `{"content": []}` kept the original
  content.
- Extension command argument completions were never offered.
- Resumed sessions showed `bash`, `find`, `ls` and `grep` results without
  their truncation notice and full-output path.
- Markdown link destinations with non-ASCII characters were shown
  percent-encoded or punycoded; they are kept as written.
- OpenRouter cost totals used catalog estimates instead of reported billing.
- OpenCode Zen and OpenCode Go requests used shared endpoints instead of
  their protocol-specific ones.
- Zhipu/Z.ai usage-limit errors (code `1308`) were retried.
- LiteLLM's `ContextWindowExceededError` was not recognized as context
  overflow.
- Gemini tool schemas sent unsupported `const` keywords; they are converted
  to single-value `enum`s.
- The faux provider counted simulated cache-write tokens as both input and
  cache writes.
- Orca terminals fell back to text for inline images.
- Bare Markdown URLs swallowed following CJK punctuation and text.
- Kitty-protocol F1–F12 shortcuts were not recognized, and F13+ and other
  functional keys inserted invisible characters into the editor.
- Interactive mode could exit with `ValueError: operation forbidden on
  released memoryview object` while writing a large frame to the terminal,
  most often on macOS. The cause is a CPython free-threading bug
  (gh-155606); pidrei now works around it.
- Kitty images in padded or colored boxes disappeared when their first row
  scrolled above the fullscreen viewport.
- Deeply nested Markdown blockquotes produced exponentially many lines.
- Claude sessions failed with `role 'system' must precede an 'assistant'
  message` after a system update followed by an empty or reasoning-only
  reply, and mid-conversation thinking-level changes failed with `Invalid
  effort level` on accounts that cap effort below `high`.
- Kimi K3.1 Pro models on Kimi Coding, Moonshot and OpenCode Go used Kimi K2
  request settings and pricing.
- OpenCode DeepSeek V4.1 Flash requests failed with long cache retention.
- GPT-5.4 and GPT-5.5 failed with `Missing namespace for function_call`
  after switching from a model that had called tools.
- Bedrock Claude requests failed when preferred strict tools exceeded the
  provider's limits; they now retry once with preferred tools non-strict.
- OpenRouter's `~anthropic/claude-*-latest` aliases lost earlier thinking
  after tool calls.
- Terminal titles containing control characters could inject escape
  sequences.
- Fullscreen double-click selection split paths and tokens at `~`, `.`, `\`
  and `+`.
- Display math wider than the content area was split apart by wrapping; it
  falls back to raw LaTeX.
- Styled words ending exactly at the wrap width added a leading space on the
  next line, and strikethrough leaked into wrapped-line padding.

### Not ported

- Pi's extension update changelogs (`changelogPath`, `collapseChangelog`).
- Pi's custom self-update command (`PI_SELF_UPDATE_COMMAND`,
  `selfUpdateCommand`) and its other self-update fixes: pidrei has no
  self-update machinery.
- Pi's npm-only fixes (`package-lock.json` through a symlinked agent
  directory, npm audit advice, stale registry metadata, `-e npm:` refresh)
  and `fd`/`rg` download architectures: pidrei installs packages from git
  and local paths and never downloads tools.
- Windows and WSL fixes, including case-insensitive path comparison: pidrei
  is POSIX-only.
- Pi's dictionary-based word segmentation in tool search for Chinese,
  Japanese, Thai and other scripts written without spaces: pidrei splits
  them into single characters.
- Pi's JavaScript dependency and TypeBox changes (`@earendil-works/pi-schema`,
  `undici`, the Gondolin example).

## [1.4.0.0] - 2026-10-22

Tracks [Pi 1.4.0](https://github.com/earendil-works/pi/releases/tag/v1.4.0).

### Added

- Image input for classifiers: codemode's `models.classify()` accepts
  `images` for TypeSafe's Jev and Cloudflare's Clef models on `typesafe`,
  `cloudflare-workers-ai` and OpenRouter. Each service gets its own request
  format, chosen by the model's new `compat.imageInput`; `models.json`
  provider-level `compat` now applies to classifier models too, with
  `imageInput` and `sendImageOptInHeader` for proxies that serve another
  service's classifiers, and extension classifier models accept `compat`.
  See the models page.
- Clef Omni and Jev 1.14 classifier models on Cloudflare Workers AI.
- A Models Configuration reference page listing every provider, model, model
  override and compatibility field of `models.json`, generated from its
  schema; `models.schema.json` now describes provider and model fields, so
  editors show hints for them.
- `MiniMax-M3.1-Flash` on the `minimax` and `minimax-cn` providers, with
  thinking levels low through max. New MiniMax models from models.dev appear
  without a manual allowlist entry.
- Rex terminal support: OSC 8 hyperlinks, truecolor and inline images.
- Client identity in `pidrei_ai`: an `identity` request option and a
  `create_models(identity=...)` default choose the `User-Agent` (detailed
  with a version, short, or custom) and the provider attribution headers for
  OpenRouter, NVIDIA NIM and OpenCode. `with_client_identity()` applies an
  identity to a `Models` a library receives from its host.
  `pidrei_agent.Agent` takes `identity` too.

### Changed

- The default `User-Agent` is `pidrei/<version> (<platform>;
  python/<version>; <arch>)`, the format pidrei already used for its own
  requests. Bedrock, OpenRouter image generation and classifier requests
  send it too.
- Provider attribution headers come from the client identity, below the
  provider, model and request headers. `before_provider_headers` handlers no
  longer see the OpenRouter, NVIDIA NIM and OpenCode attribution headers;
  returning `None` for one still removes it. Cloudflare requests send the
  detailed `User-Agent` instead of `pidrei-coding-agent`, and OpenCode
  requests send `x-opencode-client` whenever attribution is enabled, not only
  with a session. Requests with a session id to custom providers pointing at
  OpenCode send `x-opencode-session` too.
- Compaction and branch summaries use the model's output limit instead of a
  fixed cap; `compaction.reserveTokens` only decides when compaction starts.
  `generate_summary()` and `generate_summary_with_usage()` ignore their
  `reserve_tokens` argument.
- The default GitHub Copilot model is `gpt-6.1-sol` (Copilot retired
  `gpt-5.4`), and the default NVIDIA model is
  `nvidia/nemotron-3.5-super-vl-120b-a12b`.
- Grok 4.3 and Grok 4.5 on the `xai` provider offer the `xhigh` thinking
  level.
- Sign in with ChatGPT: ChatGPT Business workspace usage-limit errors are not
  retried and tell the user to ask their workspace admin to raise the limit.
- Codemode scripts can use `match` statements, dataclass `field()` with
  `default_factory` and `__post_init__`, slice assignment on lists, and
  `os.path`, and can import `bisect`, `csv`, `hashlib` and `tomllib`.
- Model catalog regenerated from models.dev.
- Bumped the tonio dependency to 0.10.5.
- Bumped the pydantic-monty dependency to 1.2.0.

### Fixed

- An unclosed `$$` display-math block swallowed or corrupted every Markdown
  table after it.
- Markdown bold and italic did not render next to CJK punctuation, in the TUI
  and in HTML exports.
- Concurrent extension `select`/`confirm`/`input`/`editor` dialogs and inline
  `custom()` components in interactive mode: a second dialog replaced the
  first, whose call never returned. Closing the visible dialog now shows the
  previous one again.
- Pasting in the shell hung after copying text in pidrei and suspending it
  with Ctrl+Z on Linux: the background `wl-copy`/`xclip`/`xsel` process that
  serves the clipboard was suspended with pidrei.
- `mcp.json` files starting with a UTF-8 BOM failed to parse, which skipped
  all their MCP servers and made `pidrei mcp add`/`pidrei mcp remove` fail.
- `/compact <instructions>` ignored the instructions when summarizing the
  start of a turn that compaction splits, and ignored them entirely when that
  turn was the only new content since the last compaction.
- Resumed sessions and `/tree` navigation left extension tools inactive when
  the branch recorded its tools before they were registered, such as tools
  from extensions installed after the session started. Extension tools the
  branch never added or removed are now active unless registered with
  `default_active=False`.
- Sessions broke after recovery from a response cut off at the output limit:
  the truncated tool call was omitted but its tool results were kept, so
  providers rejected every later request.
- The `grep` tool followed `RIPGREP_CONFIG_PATH`, where options such as
  `--fixed-strings` silently turned regex searches into literal ones. It now
  runs `rg --no-config`.
- `@` file autocomplete returned no results for queries containing regex
  metacharacters such as `[` or `(`.
- GitHub Copilot sessions with large request bodies, such as many images,
  failed with HTTP 413 instead of compacting and retrying: any HTTP 413 now
  counts as context overflow.
- The `openai-codex` provider offered `gpt-5.5` and `gpt-5.3-codex-spark`,
  which always fail for ChatGPT accounts.
- Whitespace-only tool output, such as a bare `\r\n` from bash, made OpenAI
  Completions, OpenAI Responses and Google requests fail with a 400.
- Automatic retry did not trigger for more gateway upstream failures,
  `stream disconnected before completion` errors relayed by Codex CLI
  proxies, and transient Google Vertex OAuth token refresh failures, and
  retried errors because of digits inside request ids or byte counts.
- OpenAI Responses models lost the prompt cache on every deferred tool load
  after a tool was removed.
- Cloudflare Workers AI classifier pricing: Clef Flash costs $0.038 and Jev
  $0.042 per million input tokens, instead of Jev being listed as free.
- Fullscreen mode crashed on startup with `fullscreenScrollbar` set to
  `always`.
- Scrolling the fullscreen transcript lagged and kept a CPU core busy while
  the scrollbar was shown.

### Not ported

- Pi's opt-in request tracing (`pi.ai.request` spans and metrics). pidrei
  ships no telemetry.
- Pi's codemode worker queue and `PI_CODEMODE_MAX_WORKERS`: they bound Pi's
  two live codemode workers, a limit pidrei never had; scripts beyond the
  worker pool's size already wait for a worker.
- Pi's terminal restore from a process exit handler when it exits without
  stopping the TUI: every pidrei exit with the TUI up stops it first.
- Windows shell detection fixes and the `managed-install.json` BOM fix:
  pidrei is POSIX-only and has no self-update machinery.
- Pi's `@earendil-works/pi-ai/models` extension import alias: pidrei
  extensions import `pidrei_ai` modules directly.

## [1.3.0.0] - 2026-10-16

Tracks [Pi 1.3.0](https://github.com/earendil-works/pi/releases/tag/v1.3.0).

### Added

- Changing the thinking level mid-session on OpenAI GPT-6 models with an API
  key keeps the prompt cache: the level is sent inside the conversation
  instead of changing the request's effort. `models.json` controls it with
  `compat.supportsMidConvoEffort`, which now applies to the
  `openai-responses` API as well as `anthropic-messages`.
- The OpenCode Go provider serves Google Generative AI models.

### Changed

- **Breaking:** the `kimi-coding` provider uses OpenAI Chat Completions at
  `https://api.kimi.com/coding/v1`, the protocol the official Kimi Code client
  uses, so K3, K3-256K and Kimi For Coding accept tools added mid-conversation
  without invalidating the prompt cache. `models.json` overrides of the
  `kimi-coding` base URL must now include `/v1`.
- **Breaking:** `pidrei_ai` no longer has `AssistantMessageFrame`,
  `AssistantMessageFrameEncoder` and `reduce_assistant_message_frames()`.
- Switching models drops thinking blocks from earlier replies of a different
  model instead of sending them as plain text, where the new model could take
  the old model's reasoning for its own and start writing reasoning into the
  visible answer.
- `--model` no longer picks a provider by catalog order when several
  providers offer the match: it prefers the one with credentials and
  otherwise reports the ambiguity. `--models` and `enabledModels` add the
  model for every provider that offers it, with a warning, and `--api-key`
  never decides the provider.
- Tool calls whose final arguments are malformed JSON fail validation and
  show the model the raw arguments it sent, instead of running with the
  fields parsed before the error. `ToolCall` gains `arguments_error`.
- OpenCode Zen and OpenCode Go use the `opencode.ai/inference` endpoints.
- Xiaomi MiMo models expose only the `off` and `high` thinking levels and
  send only the thinking on/off toggle. The Xiaomi providers' default model
  is `mimo-v2.6-pro`.
- Model catalog regenerated from models.dev.

### Fixed

- Resumed sessions dropped tools activated during the session. Resume now
  restores the session's active tools, with `--tools +name`/`-name` entries
  applied to them, unless `--tools` with tool names, `--no-tools` or
  `--no-builtin-tools` selects tools explicitly.
- Prompt templates dropped empty quoted arguments (`""` or `''`), which
  shifted later positional arguments and kept positional defaults from
  applying.
- `read` line-range labels for numeric-string or null arguments in the TUI,
  the session tree, HTML exports and the example extensions.
- `done()` of an extension's `ctx.ui.custom(..., {"overlay": True})` closed
  the topmost overlay instead of its own, leaving the finished overlay on
  screen and another extension's dialog unresolved.
- Tool-call argument parsing dropped fields when a string contained an
  invalid `\u` escape such as `\usepackage`.
- Anthropic and Bedrock Claude requests failed with a 400 when an error tool
  result contained images; the images are now sent after the turn's tool
  results, so the model still sees them.
- OpenCode Go Gemini models failed with a 404, and OpenCode Go MiniMax M2.7
  with "Model does not support this protocol" (it now uses the Anthropic
  Messages API).
- Gateway `Unable to forward upstream stream` errors and `The service is
  temporarily unavailable` errors are retried; the latter also made
  compaction fail on its first attempt.
- OpenAI-compatible responses showed thinking after the answer when a proxy
  such as LiteLLM sent reasoning and content in the same stream chunk.
- Gemini 4 requests on Google Vertex failed with "Thinking budget is not
  supported", and their thinking level was ignored on the Gemini API; Gemini 4
  and later models are sent `thinkingLevel`.
- Xiaomi MiMo models failed with a 400 at the `minimal` thinking level.
- `openai-codex/gpt-6.1-sol` used a 272K context window instead of the 500K
  window Codex now provides.
- Claude Haiku 5.5 and Claude Opus 5 did not support the `off` thinking
  level; `off` now disables thinking without effort settings.
- Finished tool calls whose arguments contained `NaN`, `Infinity` or
  `-Infinity` were accepted instead of being reported back to the model as
  malformed, as Pi does.
- `--model` resolution could see two authentication states when a provider
  refresh landed mid-resolution, reporting a model as ambiguous across
  providers that were never authenticated at the same time.

### Not ported

- Pi's `sessionShareDestination` setting: it chooses between GitHub gists and
  Radius for `/share`, and PiDrei's `/share` uploads only to gists.
- Pi's limit of two live codemode workers: PiDrei kills a stopped script's
  worker process at once, and scripts beyond the worker pool's size wait for
  a worker instead of failing.
- Pi's NVIDIA RTX llama.cpp guide: the llama.cpp extension is not ported.

## [1.2.0.0] - 2026-10-13

Tracks [Pi 1.2.0](https://github.com/earendil-works/pi/releases/tag/v1.2.0).

### Added

- Per-key OpenRouter model lists: with an OpenRouter key, pidrei lists only
  the chat models that key may use, with the key's context size, max output
  and prices, including guardrails and regional endpoints set as the base URL
  in `models.json`. The list is saved and used offline. See the providers
  page. `pidrei_ai.providers.openrouter.personalize_openrouter_catalog()`
  narrows a catalog the same way, and `RefreshModelsContext.base_url` gives
  dynamic catalogs the registered provider's base URL, overrides included.
- Configuration schemas: `settings.json`, `models.json`, `keybindings.json`
  and theme files accept a `$schema` key for editor validation and
  completion. The schemas are published in the pidrei repository and ship in
  the package under `pidrei/schemas/`. See the configuration page.
- `PIDREI_CLIPBOARD_OSC52=1` also sends copied text to the terminal with
  OSC 52 after the local clipboard write, so copies reach a remote client's
  clipboard when pidrei cannot detect the remote session, such as a
  multiplexer attached from another machine or a remote IDE daemon.
- Codemode rows show the elapsed time while a script runs and its total time
  once it finishes, like `!` command rows.
- Tool definitions gain `reaches_tools`: a tool that reaches other tools
  (such as `codemode` and `tool_search`) declares which tools a call may
  reach. The MCP extension uses it to wait for the servers a call needs, and
  to decide whether a replacement `codemode` or `tool_search` tool can reach
  MCP tools. See the extensions page.
- `ToolNamespace` gains `aliases`, which codemode's `describe_namespace()`
  and the `namespace` option of `search_tools()` match; MCP namespaces use
  the server name.
- `pidrei_tui.render_fake_cursor()`: components wrap their drawn cursor with
  it, and the TUI renders it in reverse video, or leaves it out when
  `showHardwareCursor` is on.
- `pidrei_mcp` transports' `send()` takes a `cancel` token, which the client
  fires once a request settles; a transport must not send the message after
  that.

### Changed

- **Breaking:** themes are validated strictly, at startup as well as on
  reload: only the documented keys and colour roles are accepted. Define
  reusable colours under `vars`; custom keys under `colors` or `export`, and
  extra top-level fields, make a theme invalid. The theme schema moved to
  `pidrei/schemas/theme.schema.json`; update theme `$schema` references.
- **Breaking:** `models.json` rejects a `contextWindow` or `maxTokens` that is
  not positive and a `$schema` that is not a string, and keybinding entries
  that are not valid key ids are ignored.
- **Breaking:** `before_agent_start` also fires for runs started by
  `pi.send_message(..., {"triggerTurn": True})` while idle. The event's
  `messageType` is `"user"` (with `prompt` and `images`) or `"custom"` (with
  the starting `message` and no `prompt`). Messages returned by handlers are
  added to both kinds of run, and pending `deliverAs: "nextTurn"` messages
  go with the custom-message run. Handlers meant only for user prompts must
  check `event["messageType"] == "user"`.
- **Breaking:** the session counts as busy while a run starts, including
  during `before_agent_start` handlers: `ctx.is_idle()` is false,
  `pi.send_message()` queues into the starting run instead of starting a
  second one that failed with "Agent is already processing",
  `pi.send_user_message()` needs `deliverAs`, and an abort requested
  meanwhile aborts the run once it starts.
- **Breaking:** `pidrei mcp list --json` reports `resources: true` for
  servers that offer resources instead of resource and resource-template
  counts; pidrei no longer lists resources when connecting.
- **Breaking:** `pidrei_tui` `Editor` and `Input` wrap their drawn cursor in
  zero-width APC markers instead of emitting reverse video directly. TUI
  renderers resolve them; code rendering these components outside a TUI must
  strip them, for example with `strip_terminal_sequences()`.
- **Breaking:** `pidrei_codemode` no longer exports `MCP_PYTHON_PREAMBLE` and
  `mcp_structured_content_schema()`, and `pidrei.extensions.codemode` no
  longer exports `is_codemode_tool`: declarations render each output schema
  as its own type, and MCP results are described by their output schema;
  use `reaches_tools` to recognise tools that reach other tools.
- **Breaking:** `pidrei_mcp`'s `CallToolResult.structured_content` accepts any
  JSON value, including lists and `None`, as MCP 2026-07-28 allows.
- `showHardwareCursor` shows only the terminal cursor: the focused editor no
  longer also draws pidrei's reverse-video cursor.
- Codemode declarations show input constraints the type cannot express
  (minimum/maximum, length, pattern, format, default and others) as `@` tags
  on property comments, so scripts see them without the tool repeating them
  in descriptions. Defaults are Python literals.
- Codemode declarations of MCP tools spell out the result's fields
  (`content`, `structuredContent`, `isError`) instead of referring to a
  shared result type; the codemode description no longer includes shared
  MCP types. `image()` errors describe the accepted image block as
  `{'type': 'image', 'data': ..., 'mimeType': ...}`.
- Compaction and branch summaries leave thinking blocks out of the
  serialized conversation (`serialize_conversation()`), so a summarization
  request can no longer be larger than the context it summarizes.
- Mistral: a request that times out waiting for the response reports
  `Mistral response headers timed out after <n>ms`. When the caller passes no
  timeout, that wait is bounded at 60 seconds, as in Pi; body reads stay
  bounded by the HTTP idle timeout, so a stream that keeps sending data is
  never cut off.
- The `codemode` system prompt guideline no longer recommends scripts for
  batching independent tool calls. It tells the model that the tool calls of
  one message already run in parallel, and keeps codemode for chaining
  dependent calls and filtering large output; `all_settled` stays the way to
  run calls in parallel inside a script.
- Model catalog regenerated from models.dev.

### Fixed

- Codemode ignored a `# @options:` line that was not the first line of the
  script, so its `timeout_ms` never applied; the call now fails before the
  script runs.
- A symlinked `AGENTS.md` in a git worktree nested inside its main
  repository caused no project context file to load.
- The codemode tool description no longer claims every failed tool call
  raises: a tool whose declaration returns a `dict` returns it on failure
  too (for example `bash` with a nonzero exit).
- Runs started by `pi.send_message(..., {"triggerTurn": True})` removed
  system prompt sections added in `before_agent_start` after their first
  tool call, changing the prompt mid-run and breaking the provider prompt
  cache.
- Codemode scripts with many `text()` calls no longer take quadratic time to
  join their output.
- Print mode (`-p`) exited 0 without a warning when the final response was
  cut off at the model's output token limit; it now prints the partial text,
  writes a warning to stderr, and exits 1.
- `pidrei mcp login --help` and the CLI docs described `--timeout` as only
  the wait for the browser; it limits the whole sign-in.
- `~` is expanded in `!pattern`, `+path` and `-path` entries of the
  `extensions`, `skills`, `prompts` and `themes` settings.
- MCP servers with resources registered no tools until every resource was
  listed; `/mcp` and `pidrei mcp list` now show that a server offers
  resources instead of counting them.
- MCP tool calls failed when the server returned structured content that is
  not an object; codemode declarations of MCP tools without an output schema
  type `structuredContent` as `Any`.
- OpenRouter router models such as `openrouter/auto` showed a cost of
  -$1,000,000 per 1M tokens; OpenRouter's negative placeholder prices are
  now 0.
- Anthropic requests failed when the provider rejected the strict tool set
  for grammar size, tool count or union limits; they now retry once with
  `strict: "prefer"` tools non-strict, keeping `strict: "require"` tools
  strict.
- "The upstream provider returned an error" is retried as a transient
  provider error.
- Focused fullscreen overlays no longer block mouse-wheel scrolling of the
  transcript: wheel events no component handles scroll the transcript.
- Fragmented terminal colour replies no longer leak hex values into the
  prompt or open the external editor.
- Inline images render in Herdr again, through the Kitty graphics protocol.
- Key bindings that name a shifted symbol, such as `+` or `ctrl++`, match
  under the Kitty keyboard protocol and modifyOtherKeys.
- The compaction indicator embedded in a custom editor uses the editor
  border or thinking-level colour, as the working indicator does.
- Overlay compositing no longer drops the hardware cursor position when an
  overlay ends directly left of the cursor.
- MCP tool calls cancelled or timed out while waiting for an OAuth refresh
  were still sent to the server once the refresh finished.
- Google Gemini and Vertex requests follow the HTTP idle timeout setting,
  like the other providers; they ignored it and always allowed 10 minutes
  without data.
- SDK: a `session.prompt()` whose caller is cancelled (for example under
  a timeout) no longer leaves the session busy; the run is aborted and
  settles, and the session takes new prompts.
- MCP OAuth sign-in accepted an authorization response whose `iss`
  parameter could not be checked because no authorization server metadata
  was discovered; it now fails with an issuer mismatch
  (`OAuthIssuerMismatchError.expected` is `None`).

### Not ported

- Pi's codemode sandbox placements (a remote Cloudflare isolate, an inline VM
  on the calling thread, the portable entry) and deterministic, replayable
  runs (`sandbox.start()`): PiDrei's scripts are Python on Monty.

## [1.1.0.2] - 2026-10-09

### Fixed

- The startup `[Extensions]` listing named a directory extension after its
  entry file (`__init__.py`) instead of its directory or package, the way Pi
  names its `index.ts` packages.

## [1.1.0.1] - 2026-10-09

### Added

- Per-request transport injection (Pi's `fetch` option): a `fetch` request
  option receives each prepared HTTP request and returns its response, so an
  extension that reuses a built-in implementation can log, rewrite or answer
  requests. Honored by every HTTP implementation (chat, images, classifiers)
  on every attempt; the Google adapters reject a custom transport as Pi does.
  See the custom provider page.

## [1.1.0.0] - 2026-10-08

Tracks [Pi 1.1.0](https://github.com/earendil-works/pi/releases/tag/v1.1.0).

### Added

- Program status reporting (OSC 7501): terminals and agent dashboards that
  support it see whether pidrei is working, blocked on a dialog or login,
  done, or failed. Reports carry only the session name, dialog titles and the
  first line of errors, never prompts or model output. pidrei sends them only
  after the terminal answers the protocol's support query;
  `PIDREI_PROGRAM_STATUS=1|0` overrides that. See the environment variables
  page.
- Claude Haiku 5.5 (`anthropic/claude-haiku-5-5`), with adaptive thinking up
  to `xhigh`/`max` effort, its prompt-length pricing tier, per-message effort,
  and mid-conversation system messages and tool changes. Bedrock requests for
  Haiku 5.5 use adaptive thinking, native `xhigh` and prompt caching.
- `--tools` entries like `pidrei -t +codemode,-write` change the default tool
  selection instead of replacing it. See the CLI page.
- OpenAI's GPT-6 Luna is a classifier model through the Decisions API, with
  `OPENAI_API_KEY`. It needs an API key, so it is not listed as available
  while `openai` is logged in with Sign in with ChatGPT. See the models page.
- Codemode's `models.classify()` accepts `images` in its context; classifiers
  that take images, such as GPT-6 Luna, judge them with the state, and other
  classifiers return an error result.
- `agent_settled` events (session, extension and JSON mode) carry `aborted`,
  so integrations can tell a cancelled run from a finished one.
- Assistant messages record `duration_ms` (`durationMs` in session files), the
  time from the start of the request to the final message. Tool results
  record how long the tool's execution took, without hooks; it is also on
  `tool_execution_end` events and in the tool render context (`durationMs`).
- The tool render context carries `outputPad`, the horizontal padding the
  outputPad setting configures.
- `Box.set_padding_x()`, `Text.set_padding_x()` and
  `TuiAltScreen.reset_text_selection()` in `pidrei_tui`.
- `pidrei_tui.format_program_status()` and `Terminal.set_program_status()`.
  Custom `Terminal` implementations must provide `set_program_status()`; one
  without OSC 7501 support can make it a no-op.
- `LoginOptions.agent_name` replaces pidrei's name in the Sign in with ChatGPT
  agent name hint and the Codex browser login originator.
- `pidrei_mcp.oauth.OAuthFlowOptions` gains `cancel`, a cancel token that
  aborts every request of the flow. A cancelled refresh no longer falls back
  to a new authorization.
- Codemode text items produced by `print()` carry `console: True`, so hosts
  can tell them apart from `text()` output.

### Changed

- The outputPad setting also applies to `!` command output, tool output and
  summary blocks.
- `pidrei mcp login --timeout` limits the whole sign-in, including requests to
  the authorization server, instead of only the wait for the browser.
- Model catalog regenerated from models.dev.

### Fixed

- `!` command results keep `Took` after reloading a session, and the live
  `Took` no longer includes wall-clock steps; both show the recorded
  execution time.
- Fewer context-limit request failures: output limits estimate input at 3.5
  characters per token instead of 4.
- `!!` command headers keep their dim colour once output arrives.
- Codemode output items no longer run together. With several text items, each
  starts with a `==> text N/M <==` line, and console output follows the other
  output in one `<console_output>` block with one line per call.
- `/mcp` opens without waiting for every server to connect; the manager
  updates live and stays usable while servers are enabled, reconnected or
  disabled.
- `!` and RPC `bash` output no longer keeps fragments of colour codes, such as
  a stray `m`, when a code was split across output chunks.
- MCP OAuth sign-ins can be cancelled while waiting on the authorization
  server: the sign-in screen cancels with Esc at every step, session shutdown
  aborts a running sign-in, and each request to the authorization server
  times out after 15 seconds.
- Shutdown no longer waits up to 15 seconds to refresh an MCP OAuth token
  that was about to expire, only to close the server's session; closing a
  Streamable HTTP transport reuses the token of its last request.
- The fullscreen text selection no longer survives session switches and other
  transcript rebuilds.
- OpenAI models on Bedrock follow the thinking level instead of always
  running at Bedrock's default reasoning effort.
- Model and caller `headers` override the `originator` and `User-Agent`
  headers of Codex requests.
- `server_busy` and `servers are currently busy` provider errors are retried
  instead of ending the turn.
- Mistral responses that end with `finish_reason: "error"` are retried.
- Anthropic browser login falls back to a free loopback port when port 53692
  is in use.
- Session costs no longer undercount long prompts on models with
  prompt-length pricing tiers, such as Claude Haiku 5.5, Gemini 3.1 Pro and
  GPT-5.4, through OpenCode, OpenCode Go, OpenRouter, Vercel AI Gateway,
  Google, MiniMax and other providers. OpenRouter time-of-day pricing is not
  modeled.
- Markdown links are clickable in Herdr.
- The error message of a failed lazy provider setup uses the request start as
  its `timestamp`, not the failure time.

### Removed

- The Termux clipboard paths: Android is not a PiDrei platform.

### Not ported

- Pi's native llama.cpp decision models (classifiers served through
  `/v1/systemone`): PiDrei has no llama.cpp extension.

## [1.0.4.0] - 2026-10-06

Tracks [Pi 1.0.4](https://github.com/earendil-works/pi/releases/tag/v1.0.4).

### Added

- Tool patterns: `--tools` and `--exclude-tools` accept `*` patterns, for
  example `--tools read,codemode,'mcp__radius__*'` keeps only one MCP
  server's tools. See the CLI page.
- `--no-mcp` turns off the built-in MCP support for one run: no servers
  connect, and there are no MCP tools or `/mcp`.
- `pi.register_tools(tools, update_active=None)` registers several tools in
  one step, so the session sees all of them or none; `update_active` is an
  `update_active_tools()` callback applied in the same step. See the
  extensions page.

### Changed

- `--tools` keeps MCP tools unless an entry starts with `mcp__`, so
  `pidrei --tools codemode` can still reach MCP servers. An MCP tool that no
  entry names or matches is never declared directly; only `tool_search`, if
  listed, can load it. `--no-tools` still removes every tool.
- Codemode: `tools.read()` returns an image block for image files
  (`{'type': 'image', 'data', 'mimeType', 'note'}`), which `image()` shows,
  and the file's text otherwise. Scripts narrow the result before reading its
  keys.
- Model catalog regenerated from models.dev.
- Bumped the pydantic-monty dependency to 1.1.0.

### Fixed

- Syntax highlighting in fenced code blocks keeps its colours after the first
  line of multiline strings and comments.
- MCP OAuth sign-in no longer fails with `invalid_redirect_uri` on servers
  with OpenID Connect client registration: pidrei registers as a native
  client. `pidrei_mcp.oauth.register_client()` sends `application_type`,
  derived from `redirect_uris` when the metadata does not set it: `native`
  for loopback hosts and custom schemes, otherwise `web`.
- The system prompt's rules and skills hint no longer name tools hidden by
  `prepare_loadout`. Hidden tools are left out of the rules, the skills hint
  names no tool when the file reader is hidden, and codemode shows each
  tool's prompt guidelines with its declaration (in its description,
  `describe_tool()` and `ALL_TOOLS`). `ToolLoadout` gains
  `get_prompt_guidelines()`.
- Bedrock requests that fail with `The pending stream has been canceled`
  after a stalled HTTP/2 connection are retried.
- An extension registering a tool while an MCP server connected could fail
  with `dictionary changed size during iteration`, and a server's tools could
  reach the model a few at a time. Each MCP server update now registers its
  tools in one step.

### Not ported

- Pi's frozen built-ins for codemode scripts: scripts are Python on Monty,
  where the helpers run in the host and a script cannot patch them.

## [1.0.3.0] - 2026-10-05

Tracks [Pi 1.0.3](https://github.com/earendil-works/pi/releases/tag/v1.0.3).

### Added

- Azure Foundry Chat Completions: the `azure` provider also serves Foundry
  deployments that speak Chat Completions, starting with
  `azure/deepseek-v4-pro` in the built-in catalog. Other Foundry models can
  be added under `azure` with `"api": "openai-completions"`, and
  `AZURE_OPENAI_DEPLOYMENT_NAME_MAP` applies to both APIs. See the providers
  page.

### Changed

- **Breaking:** the Azure provider is renamed from `azure-openai-responses`
  to `azure`. Rename the provider key in `auth.json` (or sign in again with
  `/login`), in `models.json`, and in `settings.json` (`defaultProvider`,
  `enabledModels` patterns, and `modelThinkingLevels` keys). Sessions that
  used the old provider fall back to another model when resumed, and their
  prompt cache is not reused. The `azure-openai-responses` API and the
  `AZURE_OPENAI_*` environment variables are unchanged. In `pidrei_ai`,
  `azure_provider()` from `pidrei_ai.providers.azure` replaces
  `azure_openai_responses_provider()`.
- Codemode's `image()` also saves each image to a temp file and names the
  path before the image in the result, so later turns can copy or move
  generated images.
- Output files (the full text of truncated tool output, binary MCP
  resources, codemode images) are readable only by the user.
- `Home`/`End` always move the editor cursor to the line start/end; the
  fullscreen transcript's top/bottom moved to `Ctrl+Home`/`Ctrl+End`, which
  no longer move the editor cursor.
- Model catalog regenerated from models.dev.

### Fixed

- Subscription logins such as Sign in with ChatGPT no longer fail with
  `refresh_token_invalidated` after a request or model refresh was cancelled
  during an OAuth token refresh: a token refresh that has started completes
  and stores the rotated token.
- When the terminal goes away (the window is closed, or a suspended pidrei
  is resumed in a closed terminal), interactive sessions exit quietly instead
  of reporting a crash or staying up without input.

### Not ported

- The restart hint Pi shows when its install is updated or removed while a
  session runs: pidrei does not update itself.

## [1.0.2.0] - 2026-10-05

Tracks [Pi 1.0.2](https://github.com/earendil-works/pi/releases/tag/v1.0.2).

### Added

- Sampling by thinking level: `samplingParamsByThinkingLevel` in `models.json`
  sets sampling parameters such as `temperature` and `top_p` per thinking
  level on OpenAI-compatible APIs (`openai-completions`, `openai-responses`,
  `azure-openai-responses`), merged between the model's `samplingParams` and
  the request's; `modelOverrides` merges it per level. See the models page.
- Project overrides for MCP servers: a `.pidrei/mcp.json` entry without
  `command`, `url`, or `type` sets only `enabled`, `exposure`, and
  `toolExposure` of the user-level server with the same name, keeping its
  `env`, `headers`, and `auth`. In a trusted project, `/mcp` can enable or
  disable a user-level server for that project alone, and `pidrei mcp list`
  shows the override.
- MCP Client ID Metadata Documents: `oauth.clientRegistration: "cimd"` signs
  in with a Client ID Metadata Document instead of dynamic client
  registration, for authorization servers that allow clients by their
  document URL. pidrei has no document of its own, so with `cimd` it
  identifies as Pi's document on pi.dev: the consent screen shows Pi's name
  and logo. Dynamic registration, the default, keeps registering as
  `pidrei`. See the MCP page.
- A copy key (`app.message.copy`, default `ctrl+x`) on the OAuth sign-in
  screens of `/login`, `/mcp`, and `/mcp login`, which copies the sign-in URL
  when the browser cannot be opened or the wrapped link cannot be selected.
- `pi.register_tool_renderer(resolver)` chooses how calls to a tool are drawn
  in the transcript and in HTML exports, including tools that are not
  registered yet. See the extensions page.
- Cloudflare's Clef and Clef Flash classifier models (`@cf/cloudflare/clef`,
  `@cf/cloudflare/clef-flash`) on `cloudflare-workers-ai`, usable from
  codemode scripts and extensions.
- Extension components can write to the terminal with
  `tui.terminal.write_sync(data)`, queued behind its other output.

### Changed

- **Breaking:** `pidrei_tui.Image` takes the TUI as its first argument:
  `Image(tui, base64_data, mime_type, theme, options=None, dimensions=None)`.
  Extensions pass the `tui` their component factory receives. On
  Kitty-protocol terminals the image converts JPEG, GIF, and WebP data to
  PNG through it.
- **Breaking:** `pidrei_mcp.oauth`: `OAuthClientProvider.client_metadata_url`
  is replaced by `client_metadata_document(metadata)`, which returns the
  document URL and its redirect URI, or `None` to register dynamically. The
  document is no longer stored as client information.
  `OAuthCallbackServer` takes `extra_paths`, and `wait_for_callback(state,
  path)` rejects a response on another path.
- Anthropic tools added or redefined mid-conversation are defined inline in
  the conversation (the `inline-tools-2026-09-15` beta), so redefining a tool
  under the same name keeps the prompt cache instead of resending the full
  tool list. `has_tool_redefinitions()` is deprecated.
- `/mcp login` in the TUI signs in on the MCP manager's sign-in screen.
- MCP sign-ins accept the authorization response only on the exact redirect
  URI, from the browser and in a pasted URL.
- Sign in with ChatGPT fails with a port-in-use error when its callback port
  is taken by another login, instead of continuing to a prompt the browser's
  callback never reaches ("OAuth state mismatch").
- The default NVIDIA model is `nvidia/nemotron-3-ultra-550b-a55b`; NVIDIA no
  longer serves `nvidia/nemotron-3-super-120b-a12b`.
- Model catalog regenerated from models.dev.

### Removed

- The daxnuts easter egg shown when selecting `opencode/kimi-k2.5`.

### Fixed

- A `codemode` script that outputs in a loop no longer grows pidrei's memory
  until it crashes: a script fails once its output passes 16777216
  characters or 100000 `text()` and `image()` calls.
- JPEG, GIF, and WebP images, including those extensions render through
  `Image`, appear on Kitty-protocol terminals (Kitty, Ghostty, WezTerm,
  Warp), and are turned upright per their EXIF orientation. Until the
  conversion finishes, or when it fails, the image shows its text fallback.
- MCP tool calls in resumed sessions and HTML exports no longer render fully
  expanded until their server connects, or for good if it never does.
- Fullscreen Kitty images no longer collapse to a one-row strip after
  scrolling in WezTerm.
- A trailing comma in `--models` no longer adds an extra model to the model
  cycle.
- Models registered by extensions keep their `samplingParams` (and
  `samplingParamsByThinkingLevel`), and both appear in RPC and JSON output
  and in the model information codemode scripts read.
- Provider fixes: "Selected model is at capacity" errors are retried instead
  of ending the turn; Cloudflare AI Gateway Claude models use dashed model
  IDs (`claude-opus-5-5`), which Anthropic requires, instead of failing with
  a 404; Amazon Bedrock models include the pricing tiers models.dev lists, so
  OpenAI models are no longer costed at the short-context rate above 272k
  input tokens; Amazon Bedrock Claude Opus 4.7+, Sonnet 5+, and Fable 5 drop
  stale thinking blocks, so requests no longer fail with "Invalid
  `signature` in `thinking` block" after the system prompt or tools change.

### Not ported

- The 3D easter eggs (a 3D Armin on `/arminsayshi` and the 3D pi logo).
- Pi's Nix flake, and the installer hint `pi update` shows npm
  installations.

## [1.0.0.0] - 2026-10-02

Tracks [Pi 1.0.0](https://github.com/earendil-works/pi/releases/tag/v1.0.0).

### Added

- Codemode: the `codemode` tool lets the model write a script that calls the
  other tools, for example several in parallel, and filters their output
  before it reaches the model. Scripts can also run classifier and image
  models through `models.classify()` and `models.generate_images()`, and keep
  small values across calls with `store()` and `load()`. Unlike pi's, scripts
  are Python, run in a sandboxed interpreter
  ([Monty](https://github.com/pydantic/monty)), and are type-checked against
  the tools' declarations before they run, so a script with a mistake fails
  before any tool has run. The tool is off by default: enable it with
  `"defaultTools": ["+codemode"]` or `--tools`. The `codemode.mode` and
  `codemode.inlineBudget` settings work as in pi; `codemode.typeCheck: false`
  turns the type check off. Scripts get at most 60 seconds of execution time,
  not counting time spent waiting on tools. See the codemode page.
- Tool search: the `tool_search` tool finds tools that are not declared to
  the model (`codemode` and `deferred` exposure) and declares the matches for
  the next call. Off by default: enable it with
  `"defaultTools": ["+tool_search"]` or `--tools`.
- MCP: pidrei connects Model Context Protocol servers over stdio and
  streamable HTTP. Servers are configured in `~/.pidrei/agent/mcp.json` and,
  in trusted projects, `.pidrei/mcp.json`, with the `mcpServers` shape other
  MCP clients use, or registered by extensions with
  `pi.register_mcp_server()`. Tools are named `mcp__<server>__<tool>`. By
  default they are called from codemode scripts (`codemode` exposure), and
  `exposure` and `toolExposure` make a server's or a single tool's
  `deferred` (loaded by `tool_search`), `direct`, or `hidden`. Codemode or
  `tool_search` is activated when a server needs it (`autoEnableCodemode`),
  and the system prompt lists the servers whose tools are not declared.
  Servers with resources are reached through `list_mcp_resources`,
  `list_mcp_resource_templates`, and `read_mcp_resource`. See the MCP page.
- MCP OAuth: remote servers sign in through the browser (discovery, dynamic
  client registration, PKCE), with tokens stored per server name and URL in
  `mcp-auth.json` and refreshed when they expire or are rejected. A server
  asking for more scope gets a new sign-in that keeps the granted scope, and
  authorization responses from another issuer are rejected (RFC 9207).
  `oauth.clientId`, `clientSecret`, `callbackPort`, `callbackUrl`, `scope`,
  `clientName`, and `authServerMetadataUrl` configure it; when the browser
  runs on another machine, the redirect URL can be pasted instead.
- `/mcp` opens a manager to sign in, reconnect, enable or disable servers,
  and change their exposure; `/mcp login`, `/mcp logout`, and
  `/mcp reconnect` do it directly.
- `pidrei mcp add`, `remove`, `list`, `login`, and `logout` configure and
  check MCP servers and sign in to them outside a session, so the agent can
  run them through bash. A running session picks up a sign-in on its next
  turn.
- MCP, codemode and tool search load as the built-in extensions
  `builtin:mcp`, `builtin:codemode` and `builtin:tool-search`. SDK sessions
  add them with `create_mcp_extension()`, `create_codemode_extension()` and
  `create_tool_search_extension()`.
- Extensions can change the active tools relative to the current ones with
  `pi.update_active_tools(update)`, without losing a change another tool,
  handler or tool registration makes at the same time.
- Anthropic workload identity federation from the
  `ANTHROPIC_FEDERATION_RULE_ID`, `ANTHROPIC_ORGANIZATION_ID` and
  `ANTHROPIC_IDENTITY_TOKEN_FILE` environment variables (plus the optional
  `ANTHROPIC_SERVICE_ACCOUNT_ID` and `ANTHROPIC_WORKSPACE_ID`). API keys and
  `ANTHROPIC_AUTH_TOKEN` take precedence. See the providers page.
- A copy code login method for Anthropic `/login`, for setups where the
  browser runs on another machine: Anthropic's page shows the authorization
  code to paste into pidrei.
- `quietStartup: "header"` keeps the startup header with the version and key
  hints, and hides the model scope line and the loaded-resource listing.
- `/reload` enables tools newly added to the `defaultTools` setting. Tools
  removed from it stay enabled, tools turned off during the session stay off
  unless newly added, and `--tools`, `--no-tools` and `--no-builtin-tools`
  still override the setting.
- Extensions can generate images with `ctx.model_registry.generate_images()`.
- `ToolNamespace` takes `instructions`, longer usage notes for the tools of a
  namespace.
- MCP servers registered with `pi.register_mcp_server()` accept
  `description`, `oauth.clientName`, `oauth.authServerMetadataUrl`, and
  `"auth": {"provider": "<provider>"}` for HTTP servers authenticated with a
  provider's `/login` token.

### Changed

- Fullscreen is the default TUI mode. Set `tuiMode` to `"regular"` or pass
  `--tui-mode regular` to keep the terminal's normal scrollback.
- Cancelling a `/login` sign-in returns to the menu it was started from.
- `/login` and `/logout` label providers without credentials "not
  configured" instead of "unconfigured".
- OAuth browser pages show the color Pi logo.
- MCP server registration: the `codemode-deferred` exposure is an alias for
  `codemode`, and server names that differ only in `-` and `_` are rejected.
- Model catalog regenerated from models.dev.
- Bumped the tonio dependency to 0.10.4.

### Removed

- **Breaking:** `pidrei_agent.harness` is gone; `pidrei-agent` now contains
  only the agent, the agent loop and their types, and no longer depends on
  `pyyaml` and `pathspec`. The coding-agent message roles live in
  `pidrei.core.messages`, as before.
- **Breaking:** the clock, cancel tokens and timers moved to a new package,
  `pidrei-utils`, shared by all the others. Extensions import them from
  `pidrei_utils.clock`, `pidrei_utils.cancel` (`CancelToken`, `AbortError`)
  and `pidrei_utils.timers` (`Timeout`, `Interval`). The old modules are
  gone: `pidrei_ai.utils.clock`, `pidrei_ai.utils.cancel`,
  `pidrei_ai.utils.timers`, `pidrei_tui.clock` and `pidrei_tui._timers`, as
  are the TUI's own `CancelToken` and `AbortError` in
  `pidrei_tui.components.cancellable_loader`.
- **Breaking:** the HTTP client helpers moved to a new package,
  `pidrei-http`. Extensions import them from `pidrei_http.http` (clients and
  timeouts), `pidrei_http.http_proxy`, `pidrei_http.pkce` (`generate_pkce`)
  and `pidrei_http.callback_server` (`start_callback_server`). The old
  modules are gone: `pidrei_ai.utils.http`, `pidrei_ai.utils.http_proxy` and
  `pidrei_ai.auth.oauth.pkce`; `pidrei_ai.auth.oauth.callback_server` keeps
  only `start_oauth_callback_server` and `wait_for_callback_or_manual_input`.
- Homebrew is no longer an installation method, and the `gi0baro/tap`
  formula is no longer updated. Reinstall with `uv tool install`, as the
  README shows.

### Fixed

- `--provider` without `--model` fails with an error instead of being
  ignored in favor of the default model of another provider.
- New sessions no longer intermittently ignore a saved default model that
  belongs to an extension-registered native provider with a stored
  credential.
- Prompt submission no longer slows down with session length, and model
  lookups no longer slow down for providers with a refreshed pi.dev catalog.
- Extension commands registered without a string name or handler make the
  extension fail to load with an error, instead of crashing pidrei when
  typing `/`.
- Hidden tools are no longer listed in the system prompt's tool list.
- Tools active in a resumed session, or before `/reload`, that an extension
  registers only afterwards (such as MCP tools whose server reconnects) are
  declared again once they register before the next prompt, instead of being
  dropped.
- Slash command autocompletion triggers when the input starts with
  whitespace.
- Colors no longer bleed past mouse selections and search highlights in
  fullscreen mode when a styled token ends at the highlight boundary.
- Less memory per rendered message: Markdown no longer keeps its parsed
  tokens (a long message keeps about a fifth of what it kept before; resizes
  and theme changes parse again), and user messages keep one copy of their
  rendered lines instead of two.
- The system theme no longer makes pastel palettes such as Catppuccin Frappé
  much more vivid; palette colors keep their chroma.
- `/login` and `/logout` label only subscription-backed OAuth sign-ins
  "subscription"; other OAuth sign-ins say "account".
- In Apple Terminal, the startup header shows a colored "PiDrei" with the
  version instead of a logo rendered with gaps.
- Exiting fullscreen mode no longer hangs after leaving the alternate screen
  when the transcript is printed on exit (the default
  `fullscreenExitOutput`).
- The `built_in_tool_renderer.py` and `minimal_mode.py` extension examples no
  longer remove the built-in tools' summaries and guidelines from the system
  prompt.
- Animated PNGs whose animation chunk sits past the first 256 bytes are no
  longer taken for supported PNG images, like other animated PNGs.
- Google Vertex with application default credentials: concurrent requests on
  a cold token cache share one token exchange instead of each running their
  own.
- Together DeepSeek V4 Pro keeps its reasoning controls under its new model
  id, `deepseek-ai/DeepSeek-V4-Pro-0813`.
- Provider fixes: Z.AI CN `Prompt exceeds max length` errors are detected as
  context overflow; Anthropic tools whose schema uses keywords Anthropic
  strict tool use rejects, such as `minimum`/`maximum`, are sent non-strict
  instead of failing the request; retries use exponential backoff when a
  `Retry-After` header holds an unparseable date; OpenAI Responses requests
  no longer fail with `Expected an ID that begins with 'ctc'` when replaying
  grammar tool calls from another provider or a gateway.

### Not ported

- Sign in with Radius and its MCP server setup in `/login`.
- The animated logo in the startup header.
- Upstream's lightweight `pi-ai/models` npm entry point.

## [0.99.1.1] - 2026-10-02

### Fixed

- Sign in with ChatGPT: the browser tab always gets the result page. The
  login could close the connection before the page was written, most easily
  when the authorization was denied.
- `pi.register_mcp_server()`: two extensions registering the same server name
  at the same time can no longer both succeed; the second one gets the
  "already registered" error.
- Edits and writes to the same file, and sequential tools called with
  `ctx.execute_tool()`, no longer hang behind a call whose caller was
  cancelled while it waited its turn. A queued edit or write now runs in its
  turn even when its caller is cancelled, so a cancellation cannot leave a
  file half written.
- The `debug_provider.py` example no longer fails when capture is turned off
  while a response is streaming.

## [0.99.1.0] - 2026-10-01

Tracks [Pi 0.99.1](https://github.com/earendil-works/pi/releases/tag/v0.99.1).

### Added

- Models: GPT-6.1 Sol (OpenAI, Azure OpenAI Responses and OpenAI Codex, where
  it is the new default) and Claude Sonnet 5.5 (Anthropic, adaptive thinking,
  1M context).
- System theme, now the default: pidrei's colors come from the terminal's
  reported foreground, background and ANSI palette, and are rebuilt when the
  terminal switches between light and dark. Theme files accept `#rgb`,
  `oklch()` and `okhsl()` colors and an optional `appearance` field;
  extensions get `theme.style()`, `theme.colors` and `theme.appearance`.
- Sign in with ChatGPT: `/login openai` uses a ChatGPT subscription with the
  OpenAI provider. The login stores a stable `deviceId` in the global
  settings.
- Experimental virtual models: extensions register them with
  `pi.register_virtual_model()` and pick a physical model and thinking level
  for each request. The footer shows the routed model, `/session` lists cost
  per physical model, and `examples/extensions/jev_router.py` routes with the
  Jev classifier. See the new virtual-models page.
- Classifier models: `ModelRuntime.classify()` with the built-in TypeSafe
  `jev-latest` model and Jev classifiers on OpenRouter, Cloudflare Workers
  AI, Vercel AI Gateway and OpenCode Zen.
- One model catalog for chat, image and classifier models:
  `ModelRuntime.generate_images()` with runtime-resolved authentication, plus
  `get_models_of_type()`, `get_model_of_type()`, `get_available_of_type()`,
  `get_all_models()` and `get_all_available()`. OpenRouter image models are
  listed under the `openrouter` provider and share its credential. Extension
  model lists can mix chat, image and classifier entries. Chat-facing reads
  and the model picker are unchanged.
- Extension tool APIs for orchestrating tools: `exposure` (`direct`,
  `model-only`, `codemode`, `deferred` or `hidden`), `namespace`,
  `annotations`, `output_schema` with `structured_content`, `is_error`
  results, `prepare_loadout()`, and `ctx.execute_tool()` for nested tool
  calls. Nested calls emit tool events with `parent_tool_call_id`, are
  recorded as bounded `nested_calls` on the calling tool's result, and their
  usage counts toward the session cost.
- `pi.register_mcp_server()` and the `mcp_servers_change` event, for
  extensions that implement MCP. Registered servers no extension handles are
  reported as an error.
- Built-in extensions are named `builtin:<name>`: `pidrei config` gains a
  Built-in section to disable them globally or per project (stored as
  `-builtin:<name>` in the `extensions` setting), `-e builtin:<name>` loads
  one explicitly, and SDK inline extensions opt in with `builtin=True`. An
  extension that replaces a built-in one now produces a warning.
- `+name` and `-name` entries in the `defaultTools` setting add or remove
  tools without repeating the defaults; project entries apply on top of the
  user setting.
- The `fullscreenWheelScrollLines` setting and `/settings` entry for
  fullscreen mouse-wheel scrolling; the default `"auto"` accelerates fast
  wheel spins outside local macOS terminals.
- RPC `prompt`, `steer` and `follow_up` responses report each input's
  disposition, as do `AgentSession.steer()`/`follow_up()` and the
  `RpcClient` methods; `RpcClient.prompt()` accepts `streaming_behavior`.
- The `provider_stream_event` extension event observes parsed provider events
  before normalization, with an opt-in `/debug-provider` example viewer.
- HTML exports have a show/hide toggle (`H`) for custom messages marked
  `display: false`.

### Changed

- The startup header shows the pidrei logo (pi's logo with a 3) and the
  version instead of the app name.
- The built-in `dark` and `light` themes use the revised colors, written in
  OKHSL.
- Light/dark detection uses the reported background color first, then the
  terminal's light/dark report, then `COLORFGBG`. The first-time setup no
  longer shows the detected appearance.
- `TERM=*-direct` is treated as truecolor.
- The OpenAI Codex provider is renamed "OpenAI Codex (legacy)"; Sign in with
  ChatGPT on the OpenAI provider supersedes it.
- Built-in extensions and tools are named `builtin:<name>` in errors,
  diagnostics and RPC source info, and their slash commands no longer carry
  an autocomplete tag. `--no-extensions` also disables built-in extensions.
- Tool calls without a custom call renderer show their arguments: as
  `key=value` pairs on the title line when collapsed and one `key: value` line
  per argument when expanded.
- A failing `bash` command returns an error result instead of raising. Its
  structured result holds up to 1 MiB of output (the first and last 512 KiB
  of longer output) and adds `truncated`, `full_output_path`, `exit_code` and
  `wall_time_seconds`.
- Model catalog regenerated from models.dev, now covering image and
  classifier models.
- Bumped the tonio dependency to 0.10.3.

### Removed

- `pidrei_ai.image_models`: image models live in the unified catalog.

### Fixed

- X11 clipboard text is no longer taken for an image when the clipboard owner
  accepts image targets it does not advertise.
- Pinned git extensions loaded with `-e` follow a changed ref instead of
  reusing the first downloaded commit.
- Full-file `read` calls no longer render as `:1` when the model sends `null`
  for `offset` and `limit`.
- New sessions are no longer lost when pidrei exits before the first
  assistant response: the session file is created at the first user message.
- Custom themes honor `terminal.trueColor` and the other terminal capability
  overrides.
- The startup header, loaded resources and chat notices follow theme changes.
- Keyboard input is no longer lost after a mouse click closes a `/settings`
  submenu.
- Fireworks, OpenCode Go and Together default to Kimi K3 instead of the
  removed Kimi K2.6.
- Less CPU while streaming in long sessions and when previewing themes.
- Skill autocomplete no longer appears empty for skill names without the
  letters of `skill`, and path and `@` autocomplete work after `(`, `[`,
  `{`, `<` and backticks.
- Kitty graphics images are no longer stretched.
- Provider fixes: Vercel AI Gateway one-hour Anthropic cache writes and
  OpenAI Fast mode are priced correctly; model `samplingParams` apply to
  direct `stream()`/`complete()` calls; Mistral GLM survives empty content
  deltas and Mistral reasoning models honor the thinking level; OpenCode
  `qwen3.8-flash` thinking replays as thinking; Responses streams without
  `output_index` end with an error instead of running mixed-up tool calls;
  GitHub Copilot Claude Opus 5.5 offers only supported thinking levels.
- Anthropic and OpenAI Codex browser sign-in stop waiting when the provider
  redirects with an authorization error.

### Not ported

- Codemode, tool search and MCP support (the `codemode` tool and settings,
  `tool_search`, the MCP client, `mcp.json`, `/mcp` and the `mcp` CLI
  commands). They land together in a later release; the core tool
  orchestration and MCP registry they build on are in this one.
- Classification with llama.cpp models: pidrei has no llama.cpp extension.
- Pasting files copied in Finder as paths: it relies on upstream's native
  macOS clipboard helper.

## [0.87.1.0] - 2026-09-28

Tracks [Pi 0.87.1](https://github.com/earendil-works/pi/releases/tag/v0.87.1).

### Added

- Models: Claude Opus 5.5 (Anthropic and GitHub Copilot, adaptive thinking,
  1M context), GPT-6 Sol and GPT-6 Luna (OpenAI, OpenAI Codex and GitHub
  Copilot) and Grok 4.7 (xAI, with long-context pricing). Grok 4.7 is the new
  xAI default.
- Meta provider: sign in with `/login meta` (Muse subscription, with automatic
  Model API key refresh) or set `META_API_KEY` to use the Muse Spark models.
- Prompt-cache warming: long tool runs, and optionally idle sessions, keep
  valuable prompt caches alive with cost-aware refreshes (the `cacheWarming`
  setting). Extensions can observe and override each decision through the
  `cache_warming_decision` event.
- Mid-conversation system prompt and tool changes are recorded in the
  transcript, so instruction and tool updates survive resume and branch
  navigation and keep cached prefixes on models that accept system messages
  mid-conversation.
- Append-only model-context edits: `session_manager.append_context_edit()`
  omits or replaces an earlier message in future provider context without
  touching raw history, usage or the UI. A retain-none compaction
  (`append_compaction(summary, None, tokens_before)`) makes a summary the new
  context root.
- Actionable extension boundaries: `turn_end` and the new `agent_before_settle`
  handlers can append session entries and request one continuation, without
  changing steering or follow-up scheduling.
- The `context_with_system` extension event runs after `context` handlers on
  the full transcript, system messages included, and sends its result as
  returned.
- Per-model image input limits (`inputLimits.images.resize` in `models.json`)
  control the resize profile for attachments, `read` and tool-result images.
- Per-model compaction budgets through `compaction.modelOverrides`, and
  `compat.allowedFallbackModels` to override or disable Anthropic server-side
  fallback models.
- `ctx.model_registry.stream()` / `stream_simple()` let extensions call models
  through the configured providers with resolved authentication.
- `pi.on()` returns an unsubscribe function.
- Fireworks Messages models support native deferred tool loading.
- Click toggling for branch summaries, compaction summaries and skill
  invocation entries.
- Documentation: new CLI reference, slash-command reference, CLI integration,
  configuration, "how pidrei works" and message-type pages; the existing
  guides were refreshed and corrected against the code.
- Image catalog refreshed from OpenRouter.

### Changed

- `context` extension handlers see the conversation without system messages;
  pidrei restores the prompt and tool declarations after they run, so
  filtering or slicing can no longer drop them.
- `SessionManager` is the canonical provider context for `AgentSession`:
  assigning `session.agent.state.messages` no longer replaces future request
  history (append through `session.session_manager` and call
  `session.refresh_context()`, or navigate the tree instead).
- Runs requested from `agent_settled` handlers start after every settled
  handler has finished.
- `user_bash` handlers fail closed: an error or an invalid result aborts the
  command.
- Built-in `read`, `bash`, `edit` and `write` tools prefer strict JSON-schema
  sampling by default.
- Unknown OpenAI-compatible Chat Completions endpoints no longer receive strict
  tool schemas unless they advertise support.
- Agent retry backoff is capped at `retry.maxAgentDelayMs` (60 s by default).
- Compaction, branch-summary and retry spinners sit in the editor border with
  the working indicator.
- `--resume` lists sessions progressively and `--continue` finds the newest
  session faster; exact session-ID lookup reads only session headers.
- Bash tool durations of a minute or more show minutes and seconds (and hours).
- Fuzzy search is faster on long texts.
- The experimental first-time setup only asks for a theme; the analytics
  opt-in question is gone (pidrei sends no telemetry).
- Model catalog regenerated from models.dev.
- Refactored the interactive UI and the extension UI API: `ctx.ui` setters,
  getters and component factories are synchronous, dialogs return an
  awaitable handle. See the extensions and TUI docs.
- SDK: `SettingsManager`, `AuthStorage`, `ModelRuntime`, `SessionManager` and
  `KeybindingsManager` are built with `await Cls(...)`; the `create()` /
  `open()` / `from_storage()` factories are gone (`in_memory()` stays).

### Removed

- GPT-5.4 and GPT-5.4 mini from the OpenAI Codex catalog.

### Fixed

- Split-turn compaction summaries are no longer refused by Claude Fable 5.1.
- Missing or invalid `--mode` values report an error instead of being ignored.
- Image-only prompts are no longer rejected by OpenAI-compatible providers
  over an empty text part.
- Abandoned error-retry and length/overflow-recovery attempts no longer stay in
  future provider context.
- Idle cache warming no longer rebuilds an expired cache when its timer or an
  extension decision runs late.
- Text files starting with `GIF` are no longer treated as images.
- Malformed prompt-template frontmatter is reported as a resource warning.
- Clipboard copy works in containers and under WSL without WSLg (OSC 52
  fallback when no display is available), unverified local clipboard writes
  are no longer reported as success, and backend failures show their error.
- z.ai `Prompt too long` errors are recognized as context overflow, and
  bodyless HTTP 400/413 errors count as overflow only on Cerebras.
- Cerebras models no longer advertise strict tool schemas they reject.
- GitHub Copilot GPT models use the Responses API.
- Provider fixes: OpenCode, OpenRouter and Baseten session-affinity headers;
  Codex sends the model's Off reasoning effort; Mistral Medium and
  Mistral-hosted GLM-5.2 reasoning use `reasoning_effort`; Google/Vertex avoid
  unsupported thinking levels; Fireworks, Vercel AI Gateway and renamed
  Anthropic relays keep thinking replay intact; Bedrock one-hour cache writes
  are priced correctly; Cloudflare 520 and Azure peak-load errors are retried;
  Responses errors name the actual provider; DeepSeek V4/V4.1 keep their effort
  metadata.
- Anthropic OAuth requests report a current Claude Code version.
- The assistant message's `providerThinkingLevel` is persisted, so resumed
  sessions replay Anthropic per-turn thinking effort correctly.
- Untrusted projects' `.pidrei/themes` are no longer loaded.
- `PIDREI_OFFLINE` only enables offline mode for `1`, `true` or `yes`.
- Tree navigation is rejected while compaction runs and no longer replaces
  active progress UI; compaction cancellation races are closed.
- Oversized trailing tool results no longer skip mid-run threshold compaction.
- Signal-terminated shell commands are reported as failures.
- Repeated Anthropic thinking-drop notices are suppressed and shortened.
- Extension tools without a parameter schema are rejected at registration.
- `before_agent_start` handlers that force a system prompt send it as the
  leading system prompt on models with mid-conversation system messages.
- Fullscreen: empty custom footers no longer reserve a blank row, Kitty images
  survive later row clears in WezTerm, stale tool-image conversions are
  ignored, and the jump-to-end label no longer shifts when the scrollbar hides.
- Autocomplete ranks skills by bare name and handles CJK punctuation around
  file paths; LaTeX rendering handles legacy font switches, `cases` and nested
  display scripts.
- Bash tool output is no longer lost or cut short when the command exits
  while its output is still being read.

## [0.85.1.5] - 2026-09-25

### Changed

- Bumped tonio, httpunk and punkreq dependencies.

## [0.85.1.4] - 2026-09-16

### Changed

- Bumped httpunk dependency.

### Fixed

- Fullscreen copy-on-select reads the selection on the mouse release that
  made it, so a quick double-click can no longer copy the selected word twice.

## [0.85.1.3] - 2026-09-14

### Changed

- Bumped tonio and httpunk dependencies.

## [0.85.1.2] - 2026-09-10

### Changed

- Bumped tonio, httpunk and punkreq dependencies.

## [0.85.1.1] - 2026-09-07

### Changed

- Bumped httpunk and punkreq dependencies.

### Fixed

- Closing a Codex WebSocket locally no longer reports the socket's own
  teardown as an error event.

## [0.85.1.0] - 2026-09-07

Tracks [Pi 0.85.1](https://github.com/earendil-works/pi/releases/tag/v0.85.1).

### Added

- GPT-6 Astra on the OpenAI and OpenAI Codex providers, with reasoning levels
  `low` through `max` (including `xhigh`) and tool search.
- Alt-modified mouse-wheel input scrolls the fullscreen transcript five times
  faster.
- `app.thinking.save` keybinding (default `ctrl+s`) saves the selected
  thinking level as the default from the thinking selector. The model and
  thinking selectors now honour and display the configured `app.models.save`
  / `app.thinking.save` bindings instead of a fixed Ctrl+S.
- Image catalog: Microsoft MAI-Image-2.6 and MAI-Image-2.6 Flash on
  OpenRouter.

### Changed

- OpenAI Responses models that accept `prompt_cache_options` (GPT-5.6 and
  later) request long cache retention with `prompt_cache_options.ttl: "30m"`
  instead of `prompt_cache_retention: "24h"`.
- Model catalog regenerated from models.dev.

### Fixed

- Hovering the mouse over a list or settings entry in fullscreen mode no
  longer moves the selection; only a press or click does.
- Pressing Enter before interactive startup had finished crashed input
  handling instead of restoring the text and reporting that startup was
  still in progress.

## [0.85.0.0] - 2026-09-05

Tracks [Pi 0.85.0](https://github.com/earendil-works/pi/releases/tag/v0.85.0).

### Added

- Persistent Anthropic thinking effort: on Anthropic transports that support
  it (`supportsMidConvoEffort`), the thinking level chosen for each turn is
  carried into later requests instead of being flattened to the current one,
  and signed-thinking mismatches are recovered from safely. Assistant messages
  record the `providerThinkingLevel` they were generated with.
- Mouse interaction in fullscreen mode: click a thinking block to toggle it,
  click a tool result to expand or collapse it, click in the editor to place
  the cursor, and click list and settings entries to select them. Extension
  components can handle clicks through `handle_mouse` and `MouseRegion`.
- Fullscreen transcript controls: a clickable "Jump to latest message" label
  (with the `tui.altScreen.bottom` shortcut) while the transcript is scrolled
  up, a clickable and draggable scrollbar with `scrollbarTrack` /
  `scrollbarThumb` theme colors, and a fullscreen search box with clickable
  previous/next buttons.
- The streaming working indicator is drawn inside the editor border and takes
  the thinking-level border color. Custom editors keep the standalone
  indicator unless they opt in with the `embedWorkingStatus` option.
- `SessionManager.in_memory(cwd, options, entries)` restores externally stored
  session entries into an in-memory session.
- Model settings for OpenAI-compatible providers: `vllmPriority` (vLLM
  scheduler priority) and `supportsMaxOutputTokens` (Responses output-token
  limits).
- LaTeX rendering of relational-algebra join symbols.
- `Models.stream_deferred()` / `ModelRuntime.stream_deferred()` return the
  stream and its final result separately, so callers can start a request and
  await its completion at different points.
- Model and theme selectors mark the current entry with `✓`.
- Catalog: OpenRouter `anthropic/` models are routed through the Anthropic
  Messages API, GitHub Copilot Claude Fable 5 goes through Anthropic Messages
  with its reasoning levels, Qwen Token Plan reasoning models expose their
  models.dev effort levels, and Qwen3.8 Flash joins the Individual plan.

### Changed

- Shell tool output is bounded while streaming: the model-visible view keeps
  the first and last lines within the byte and line limits, the complete raw
  output is preserved in a temporary spill file when the limits are crossed,
  and a process killed by a signal reports exit code 128 plus the signal
  number instead of failing the tool call.
- Fullscreen transcript search runs in linear time on large transcripts:
  unchanged searches are cached, ASCII runs are indexed and only visible
  matches are highlighted.
- Anthropic beta features are computed per request and sent in the
  `anthropic-beta` header; `on_payload` hooks see them as the `betas` request
  parameter, and an explicit `anthropic-beta` header in the model or request
  options replaces the list.
- The write tool reports `Successfully wrote to <path>` without a byte count.
- Tool renderers live apart from tool definitions
  (`create_all_tool_renderers`, `with_built_in_renderers`), so SDK callers
  that override tools can attach the built-in renderers explicitly.
- Bumped the tonio dependency to 0.9.15.

### Fixed

- `bash`, `edit`, `find`, `grep`, `ls`, `read` and `write` honor `ctx.cwd`
  when an extension passes one.
- Aborting a provider request releases its connection: the streaming body of
  every SSE and event-stream adapter, one-shot OAuth and OpenRouter image
  requests, and remote catalog fetches are closed even when the abort lands
  while the request is still being processed.
- A Codex WebSocket connect that completes after its deadline closes the
  socket it opened instead of leaking it.
- Skills are available when Bash is the only enabled tool; the skills prompt
  names the tool the model can read files with.
- Session forks keep their compaction boundary, in-memory forks wait for the
  active turn to settle, and imported sessions no longer overwrite an existing
  session with the same filename.
- Aborting a session (RPC `abort`, an extension's `ctx.abort()`) cancels an
  in-progress compaction or branch summary and waits for it to settle instead
  of reporting success while it continues.
- Tools that were prepared for a parallel batch no longer execute when the
  turn is aborted before they start.
- Branch summaries no longer fail when reasoning consumes the 2048-token
  output cap; the request allows up to 4096 tokens within the model limit.
- `NO_PROXY` matches root domains and their subdomains, IPv6 literals and
  ports as the environment convention expects.
- Provider streams emit a compatible event sequence for custom tool calls:
  the start event carries the initial `arguments`, and streamed deltas no
  longer replay a complete input.
- OpenAI Codex SSE parsing processes terminal events that are not followed by
  a blank line.
- Drag selection no longer continues over the fullscreen editor.
- Zed's terminal is detected for image capability.
- Catalog: Fireworks GLM models use the completions API, Baseten GLM-5.2 no
  longer advertises image input, and the unavailable Grok Build 0.1 model is
  removed.

### Removed

- The remote-session packages `pidrei_protocol`, `pidrei_client` and
  `pidrei_server`, together with the agent harness runtime scaffold and the
  experimental `server`/`client` CLI mirrors. They tracked pi's experimental
  server/worker architecture, which pi rewrote from scratch in 0.85 and which
  no pidrei feature uses; only the transport layer (CBOR, framing, unix
  sockets) stays in the workspace, unpublished.

## [0.84.4.1] - 2026-09-04

### Fixed

- Model catalog refreshes no longer fail when the pi.dev catalog carries a
  compat field this release does not declare (such as `supportsMidConvoEffort`
  from pi 0.85). Unknown compat keys are dropped, as pi does, instead of
  rejecting the whole provider catalog on every refresh.

## [0.84.4.0] - 2026-08-30

Tracks [Pi 0.84.4](https://github.com/earendil-works/pi/releases/tag/v0.84.4).

### Added

- Terminal capability overrides: force or disable inline images, truecolor,
  and OSC 8 hyperlinks via the `terminal.images` / `terminal.trueColor` /
  `terminal.hyperlinks` settings or the `PIDREI_IMAGE_PROTOCOL` /
  `PIDREI_TRUE_COLOR` / `PIDREI_HYPERLINKS` environment variables.
- A `fullscreenCopyOnSelect` setting: disable automatic copy-on-select in
  fullscreen mode and copy the active selection with `ctrl+x` instead.
- `ui_prompt_start` / `ui_prompt_end` extension events fire around blocking
  extension UI prompts so host integrations can report "waiting for user".
- An RPC `clear_queue` command (and `RpcClient.clear_queue()`) that clears
  queued steering and follow-up messages and returns their text.
- New models: DeepSeek V4 Flash Vision Exp, Cloudflare Workers AI
  passthroughs on the AI Gateway catalog, and a refreshed image model catalog.
- OpenRouter reasoning controls are derived from OpenRouter's model metadata,
  so reasoning-mandatory models no longer receive `effort: "none"`.

### Fixed

- Compaction now runs between a turn's tool results and the next provider
  request in the same run, instead of waiting for the run to finish; steering
  queued while compaction runs is included in the resumed request.
- Truncated compaction and branch summaries (a `length` stop) are rejected
  instead of being persisted as session checkpoints.
- Custom messages sent while the agent is running are appended after the
  turn's tool results instead of landing between a tool call and its result.
- Persisting a default model with `--models` in effect adds it to the scoped
  model list and `enabledModels` instead of silently escaping the scope.
- OpenRouter `reasoning_details` deltas are merged into logical entries and
  the thinking signature is serialized once when the block completes.
- Explicitly requested `toolChoice` is honored even when no tools are defined,
  and compaction requests no longer force `toolChoice: "none"`.
- Fragmented Mistral tool calls no longer split when continuation chunks omit
  the tool-call ID.
- Valid session files with an unterminated final line are repaired on load so
  later entries cannot fuse with the tail.
- Fullscreen double-click word selection keeps paths and kebab-case tokens
  whole, and large main-screen renders are written in bounded 1 MiB chunks.
- Toggling thinking-block visibility no longer rebuilds live tool components,
  preserving partial bash output.
- `@` autocomplete ranks direct children of the scoped directory before deeper
  same-score matches, even when recursive results are flooded.

## [0.84.3.3] - 2026-08-29

### Changed

- Bumped tonio to 0.9.14.

### Fixed

- Terminal teardown no longer self-sends SIGWINCH to unpark the resize
  watcher (the watcher now unwinds through scope cancellation), and the
  watcher is only started when a resize handler is actually provided.

## [0.84.3.2] - 2026-08-28

### Changed

- Refactored internals for multi-threading: the TUI runs as a single-task
  island that owns all component mutation and rendering, agent events are
  frozen into immutable snapshots at the session seam, settings/models/auth
  and the provider registry publish atomic epoch snapshots with lock-free
  readers, and the agent's run lifecycle and pending-message queues are folded
  into one internal mailbox task.
- Reworked the subagent example extension to run subagents as parallel
  in-process agent sessions instead of `pidrei` subprocesses.

## [0.84.3.1] - 2026-08-26

### Changed

- Updated punkreq and httpunk dependencies.

## [0.84.3.0] - 2026-08-24

Tracks [Pi 0.84.3](https://github.com/earendil-works/pi/releases/tag/v0.84.3).

### Added

- A `/thinking` selector, searchable default choices in the model and
  thinking selectors, and `Ctrl+S` to save the selected model as the global
  default.
- `session_compact_failed` extension events, exposing a compaction failure's
  reason, retry state, source and error message to handlers.
- Transcript usage notices for compaction and branch summaries when cache
  miss notices are enabled.
- Optional routing session IDs on the exported compaction summary helpers, so
  callers can preserve provider routing without enabling prompt cache writes.
- Provider-neutral `tool_choice` on simple stream requests, honored by every
  adapter.
- Automatic Anthropic server-side refusal fallback for supported first-party
  models, priced with the model that actually answered.
- Configurable OpenAI-compatible thinking-token budget fields for vLLM,
  Qwen/SGLang and llama.cpp servers.
- China-specific Z.AI Coding Plan models, including GLM-4.6V vision support
  and API-equivalent usage cost estimates.
- `deepseek-v4-pro-0813` in the Qwen Token Plan Individual catalog.
- Settings diagnostics: invalid settings files are reported with their path
  inside the TUI instead of scrolling past during startup.

### Changed

- **Breaking (SDK types):** the inherited `GoogleThinkingLevel` type is now
  `GoogleApiThinkingLevel`, and `ResolvedGoogleThinkingLevel` names the
  normalized adapter level.
- `/model` and `/thinking` selections are session-scoped: they no longer
  persist globally unless explicitly saved with `Ctrl+S`.
- Built-in xAI models use the Responses API with encrypted reasoning replay,
  and Grok 4.6 is the default xAI model.
- The Anthropic, Azure OpenAI, Google, Mistral and OpenAI adapters send
  pidrei's default `User-Agent` unless a caller overrides it.
- Keybinding defaults shift under WSL, where the Windows terminal reserves
  several chords: `alt+p` cycles to the previous model, `ctrl+q`/`alt+q`
  queue and restore follow-ups, `alt+v` pastes an image, `alt+z` undoes an
  edit, and fullscreen uses `ctrl+f` to search and `ctrl+up`/`ctrl+down` to
  jump between marked messages. `ctrl+up`/`ctrl+down` also work as marked-
  message navigation everywhere, alongside the existing `ctrl+shift` chords.
- Compaction and branch summarization requests no longer expose tools to
  providers.
- Model catalog refreshed from models.dev, OpenRouter and the Vercel AI
  Gateway.
- The default mistral model is `mistral-medium-latest`: upstream still names
  `devstral-medium-latest`, which models.dev retired before this refresh.

### Fixed

- Extension factories that fail partway through no longer leave their event
  subscriptions, provider registrations and default flag state behind, and
  the API object they captured is disabled.
- `models.json` accepts the documented OpenAI-compatible
  `compat.supportsFinishReason` provider and model override.
- JSON and RPC `toolcall_start` events carry the tool call id and name.
- Nested Markdown skills inside `.agents/skills/` grouping directories are
  discovered, and root Markdown files such as `README.md` and `AGENTS.md` in
  skill directories are no longer reported as broken skills.
- Single-object `edit` tool inputs validate as a one-edit array, in both the
  coding-agent and harness edit tools.
- `pi.register_flag()` rejects default values that do not match the declared
  flag type.
- The default Cerebras model no longer references an unavailable Z.AI model,
  and the Z.AI Coding Plan defaults no longer reference the removed GLM-5.1.
- OpenAI-compatible Chat Completions reasoning replay preserves and resends
  assistant-level `reasoning_details` verbatim and in order.
- GitHub Copilot login no longer trips model-policy rate limits: policy
  updates are sequential, model discovery retries once, and server retry
  delays are honored.
- Amazon Bedrock replays opaque redacted reasoning from non-Anthropic models,
  and its response hooks receive the raw response headers instead of a
  synthesized request id.
- Z.AI Coding Plan models derive complete reasoning-effort metadata,
  including GLM-5.3's low, high and max levels.
- DeepSeek V4 Flash on OpenCode and OpenCode Go exposes its low thinking
  level.
- Azure OpenAI Responses honors `tool_choice` in provider-specific stream
  requests.
- Kimi usage reporting counts top-level `cached_tokens` as cache reads
  instead of normal input tokens.
- Google custom models honor `thinkingLevelMap`, restoring extended thinking
  controls.
- Writes to `auth.json` and `models-store.json` preserve
  administrator-managed file permissions.
- UTF-8 BOM markers no longer prevent frontmatter and user configuration
  files from loading.
- Repeated ambiguous truncated-response recovery is no longer mislabeled as
  context overflow.
- Threshold auto-compaction still runs when providers omit streaming usage
  data.
- Branch summary entries record the pre-navigation source leaf in `fromId`
  instead of the navigation destination.
- Package update checks no longer treat older registry versions as available
  updates.
- Hung pi.dev model catalog requests retry instead of consuming the whole
  refresh deadline.
- Xiaomi model catalogs no longer list shut-down MiMo V2 models.
- llama.cpp login guidance points at `/llama` before `/model` when no local
  models are loaded.
- Dash-prefixed prompts are no longer parsed as options: `--` ends the option
  list.
- Padded text no longer exceeds narrow terminal widths, and wrapped Markdown
  table links no longer leak color into borders and neighboring cells,
  including tables inside blockquotes.
- Duplicate fullscreen right-click paste in VS Code-based terminals.
- RPC `get_available_models` serializes models whose compat carries
  `allowedFallbackModels` instead of failing the request.

### Not ported

- Upstream's optional `powershell` tool: it is Windows-only by construction
  and pidrei is POSIX-only. The refactor that lets one implementation back
  several shell tools did land.
- Upstream's Radius session-sharing changes (clickable links, canonical
  artifact URL, system prompt and tool definitions in shares): Radius is
  long-dropped surface. The JSONL session export they were built on is now
  reusable as `core.session_export`, and `/share` still creates a gist.
- Installer-managed updates (staged, verified, atomically activated
  releases): pidrei has no self-update machinery.
- The Node.js/Bun packaging work — bundled runtime and CLI entrypoints,
  single-executable extension loading, lazy jiti/Babel, deferred
  highlight.js grammars, Bun archive layout, and the npm dependency-tree
  reductions. None of it has a Python analogue; pidrei highlights with
  pygments.

## [0.84.2.8] - 2026-08-24

### Fixed

- The remaining permanent TUI freeze (hit mostly on macOS, where the ~1KB tty
  output queue makes the window frequent): the terminal pumps' `EAGAIN` paths
  called `consume_r`/`consume_w`, which drop readiness unconditionally — a
  readiness edge landing between the failed `os.read`/`os.write` and the
  consume was eaten, and the next `arm_r`/`arm_w` parked forever on an
  already-ready fd (edge-triggered, so no further event ever comes). A wedged
  output pump froze the whole UI — writes, rendering and input all funnel
  into it — with no exception for the 0.84.2.7 crash guards to catch. The
  pumps and `FdReader`/`FdWriter` (output guard, RPC stdin) now use the
  tick-guarded `clear_r`/`clear_w` from tonio 0.9.12, which keep readiness
  that arrived after the last arm.

### Changed

- tonio requirement bumped to `~=0.9.12` (exposes `ScheduledIO.clear_r`/
  `clear_w`).

## [0.84.2.7] - 2026-08-24

### Fixed

- The random-looking permanent TUI freeze introduced in 0.84.2.5: detached
  handlers (editor submit, follow-up, external editor, clipboard paste,
  extension and selector actions) mutated editor state while the input owner
  was mid-keystroke; the resulting `IndexError` killed the stdin pump and
  input was dead for good. Editor mutations from off the owner now go through
  the owner task (`_post_editor_mutation`), restoring the single-writer
  contract (concurrency audit §4.4) across the coding-agent layer too.
- Long-lived tasks no longer die silently on an exception: the stdin pump,
  the output pump, the frame writer, the render loop, posted owner work and
  the autocomplete request task route errors to the crash handler (and the
  pumps keep running), instead of leaving a frozen UI with a live agent.
  `BaseException` is caught where a pyo3 `PanicException` would otherwise
  slip past `except Exception`.

## [0.84.2.6] - 2026-08-24

### Fixed

- `/login` no longer fails with `'CancelToken' object has no attribute
  'raise_if_cancelled'`: the login dialog's abort signal is now a real
  ai-layer `CancelToken`, and Escape aborts with a "Login cancelled" reason
  instead of surfacing as a login failure.
- The tui-local `CancelToken` mirror now implements the full ai token
  contract (`reason`, `never`, `raise_if_cancelled`, reason-carrying
  `on_cancel` callbacks), fixing the same crash for loader signals passed
  into streaming APIs (e.g. the `qna` and `handoff` example extensions).
- Cancellation callbacks registered by the extension selector/input UI and
  the auth prompt race no longer raise `TypeError` when their token is
  cancelled (they ignored the abort reason argument).

## [0.84.2.5] - 2026-08-23

Runtime-layer rework: the JS promise/abort idioms kept from Pi are replaced by
tonio-native structure. No user-visible behaviour change is intended beyond
the performance and ordering items below.

### Changed

- Cancellation (Escape, `abort`) now unwinds the streaming request through
  tonio scopes instead of polling an abort flag: one streaming request is one
  scope, with teardown owned by the caller. The `CancelToken` API is unchanged.
- Work that Pi fans out concurrently (model availability, provider refresh,
  session listing, tool bodies) now runs in parallel via `tonio.map` instead
  of sequential awaits with locks.
- TUI input, timers and state mutations run on a single owner task, in order;
  the per-object locks and identity re-checks that emulated the JS event loop
  are gone. Agent events are dispatched by one ordered dispatcher.
- Long answers render much faster: finished Markdown blocks are cached across
  streaming updates (code highlighting happens once per block), terminal line
  resets are memoized, footer usage totals are recomputed only when the
  session changes, and the editor layout is cached per input state.
- The render loop computes the next frame while the previous one is still
  being written to the terminal; frame throttling is measured from the end of
  a frame rather than its start, so slow terminals no longer compound delays.

### Fixed

- Races in the agent loop, event stream, auth/models/settings stores, bash
  output accumulation and the assistant message component that the previous
  lock-based emulation did not cover.

## [0.84.2.4] - 2026-08-23

### Changed

- Updated tonio to 0.9.11 (fixes a memory leak).
- Provider-facing client identity is now pidrei's everywhere: the `User-Agent`
  sent to Anthropic-compatible (Kimi Coding) and OpenAI Codex endpoints, the
  Codex `originator` (requests and OAuth), and the xAI OAuth `referrer` all
  said `pi` before.

### Fixed

- A provider login could return before the model snapshot reflected the new
  credential when it overlapped a catalog refresh for the same provider:
  the login's own availability pass was superseded by the refresh's
  unawaited tail. Per-provider availability passes are now serialized.
- TUI: terminal output goes through a single pump task — writers enqueue
  whole sequences, the pump emits them in order using write readiness. This
  removes the busy wait on a full terminal buffer, makes write ordering
  total, paces rendering to a slow terminal, and (with cursor visibility now
  emitted as part of each frame) means overlay open/close can no longer tear
  a frame in flight.

## [0.84.2.3] - 2026-08-19

### Changed

- Updated tonio to 0.9.10.

## [0.84.2.2] - 2026-08-18

PiDrei examples and extension-API fixes on top of Pi 0.84.2.

### Added

- All portable example extensions from upstream Pi are now ported: 70 new
  examples under `examples/extensions/`, from the minimal `hello.py` up to
  custom providers, overlay games, the `subagent/` orchestrator, and remote
  tool operations over SSH. The examples README is now a themed index of all
  74 examples. The only upstream examples not ported are the four that
  depend on the Node ecosystem itself (doom-overlay, gondolin, sandbox,
  with-deps).
- The plan mode example gained the upstream README it was missing.

### Fixed

- Extension calls to `ctx.new_session()` and `ctx.fork()` raised a swallowed
  `TypeError` in interactive mode, surfacing as "Failed to create session" /
  "Failed to fork session"; both worked in print and RPC modes.
- The plan mode example injected its plan/execution prompts with stray
  leading whitespace on every line.
- The merge-and-resolve example crashed on conflicted files containing
  non-UTF-8 bytes instead of skipping them.
- `docs/extensions.md` disagreed with the code in several places: the
  custom-tool snippet used import paths that do not resolve, a two-argument
  `execute` signature (the real contract is `(tool_call_id, params, cancel,
  on_update, ctx)`), and omitted the required `label` field; the `tool_call`
  event example read `event["args"]` where the event carries `input`; the
  event catalogue listed `model_change`/`thinking_level_change` (session
  entry types) instead of the actual `model_select`/`thinking_level_select`
  events, and omitted `after_provider_response`.

## [0.84.2.1] - 2026-08-18

PiDrei dependency updates on top of Pi 0.84.2.

### Changed

- tonio updated to 0.9.7, httpunk to 0.1.4 and punkreq to 0.1.4.

### Fixed

- A race between a full availability refresh and a concurrent login/logout
  could republish stale provider availability, briefly reporting a provider
  as unconfigured right after login (or configured right after logout).

## [0.84.2.0] - 2026-08-16

Tracks [Pi 0.84.2](https://github.com/earendil-works/pi/releases/tag/v0.84.2).

### Added

- Fullscreen transcript search: `Ctrl+Shift+F` opens an incremental search
  over the transcript with match highlighting, next/previous navigation
  (`Enter`/`Ctrl+G` and `Shift+Enter`/`Ctrl+Shift+G`), and configurable
  search-match theme colors.
- Experimental strict JSON-schema constrained sampling for the default
  `read`, `bash`, `edit` and `write` tools under `PIDREI_EXPERIMENTAL=1`.
- A fullscreen exit output setting to choose between printing the final
  transcript and only a session resume hint.
- The `defaultTools` setting for configuring the initial built-in tool
  selection globally or per project.
- `--use-theme <name[/name]>` to choose an initial per-run interactive theme
  without changing saved settings.
- `expandPromptTemplates` in extension `pi.send_user_message()` options for
  explicitly dispatching commands and expanding skills and prompt templates.
- `AssistantMessage.end_turn`, preserving OpenAI Codex's terminal `end_turn`
  signal for diagnostics.
- Unbound single-line transcript scrolling actions, `tui.altScreen.lineUp`
  and `tui.altScreen.lineDown`, for fullscreen keybindings.

### Changed

- Kimi Coding requests send pi's runtime `User-Agent` header (deliberately
  still named `pi`: the backend may gate on the client identity).
- The Mistral adapter streams Chat Completions over HTTP directly instead of
  going through the SDK-shaped transport.
- OpenAI Responses deferred tool loading prefers message-anchored
  `additional_tools` where supported, keeping the tool-search and top-level
  fallbacks.
- Fullscreen rendering paints full-width layout rows directly instead of
  recompositing them on every frame.
- Model catalog refreshed from models.dev and OpenRouter.

### Fixed

- Managed-tool resolution no longer delays TUI startup: the TUI mounts
  first, download progress and warnings show inside it, and a prompt
  submitted during startup is restored instead of lost.
- Opening a model selector immediately after startup joins the in-progress
  model catalog refresh instead of cancelling and restarting it.
- GitHub Copilot login no longer triggers API rate limits while enabling
  model policies; concurrent policy updates are limited.
- Fullscreen transcript search no longer snaps back to the current match
  during manual scrolling, and fragmented SGR mouse input no longer leaks
  into the search query.
- Required LaTeX arguments starting on a new line are no longer parsed as
  empty, and LaTeX control spaces split across line endings no longer make
  complete expressions fall back to raw source.
- Fallback rendering for extension tool results collapses long output and
  honors tool expansion.
- JSON and RPC `message_update` events carry cumulative usage during
  streaming instead of dropping it.
- `pi.send_message(..., {"triggerTurn": False})` records the custom message
  instead of steering an active run.
- The `defaultTools` setting no longer drops extension and SDK custom tools
  when selecting built-in defaults.
- Custom system prompts no longer concatenate the current working directory
  with later appended prompt content.
- OpenAI Responses function and custom tool calls keep their namespaces
  during streaming, proxying and replay.
- Request buffer failures trigger automatic assistant retries.
- Built-in and custom DeepSeek API models no longer send output limits
  through an unsupported field, and DeepSeek compatibility detection works
  for base URLs whose hostname contains uppercase letters.
- Amazon Bedrock replay accepts tool arguments that contain empty object
  keys, preserving all valid nested values.
- Google Generative AI and Vertex AI responses with tool calls keep
  output-limit and provider-error stop reasons instead of reporting normal
  tool use.
- Fullscreen mouse drag selection and OSC 8 link activation work in
  terminals that report generic SGR mouse release button codes.
- Focused fullscreen overlays receive mouse wheel and viewport scroll keys
  such as PageUp and PageDown.
- Split `Alt+Enter` input over SSH is no longer misread as Escape;
  `PIDREI_TUI_ESC_TIMEOUT` tunes the lone-Escape timeout for high-latency
  terminals.
- Idle fullscreen sessions no longer repaint and clear text selection when
  the terminal loses focus.
- Fullscreen selection copy goes through the host clipboard and reports
  failure instead of claiming success when OSC 52 is unsupported.

### Not ported

- `createGatewayBindingFetch()`, upstream's Cloudflare AI Gateway
  Workers-binding adapter: a JavaScript/Workers `env.AI` shim with no Python
  consumer.
- The subagent example fixes and the `nanoid` dependency update: pidrei
  ships neither upstream's examples nor its JavaScript dependency tree.

## [0.84.1.0] - 2026-08-09

Tracks [Pi 0.84.1](https://github.com/earendil-works/pi/releases/tag/v0.84.1),
and folds in [Pi 0.84.0](https://github.com/earendil-works/pi/releases/tag/v0.84.0).

### Added

- Fullscreen TUI mode: `--tui-mode fullscreen`, the `tuiMode` setting, and a
  **TUI mode** row in `/settings` that switches renderers without restarting.
  Fullscreen keeps a sticky editor, status, widget and footer dock while the
  transcript scrolls independently, and adds a draggable scrollbar
  (`auto`/`always`/`hidden`), page and half-page scrolling, marked-message
  navigation, stacked transient notifications, double-click word and
  triple-click line selection, and an optional `scrollbarThumb` theme color
  that falls back to `selectedBg`.
- Remote sessions. Two new packages — `pidrei-protocol` (CBOR codec plus
  length-prefixed framing) and `pidrei-client` (transport-neutral `PiClient`
  and the `RemoteSession` controller with transcript reducers) — and a
  `pidrei-server` rebuilt on top of them, serving sessions over a Unix socket
  with durable snapshots and single-flight acquisition. This replaces the old
  supervisor/IPC server wholesale: the `pidrei-server` console script and its
  `serve`/`list`/`stop` commands are gone.
- `pidrei auth check`: verify a provider's or model's credentials before a
  run, with `--json` and an optional `--credentials` dump of the resolved
  credential.
- Qwen Token Plan Individual as a built-in provider, sharing the
  international `QWEN_TOKEN_PLAN_API_KEY`, and Baseten with
  `BASETEN_API_KEY` and `zai-org/GLM-5.2` as its default model. Model catalog
  refreshed from models.dev.
- `pi.register_markdown_transformer()`: chainable, display-only transforms
  over user and assistant Markdown, applied per render with the message type,
  streaming flag, and available width.
- Per-directory `AGENTS.override.md` context files, which replace `AGENTS.md`
  or `CLAUDE.md` in the same directory while leaving other directories'
  context intact.
- Arbitrary OpenAI-compatible sampling parameters through `samplingParams` in
  `models.json`, model overrides, extension providers and stream options,
  plus opt-in vLLM `thinking_token_budget` for models that share their output
  budget between reasoning and the answer.
- Extension `tool_call` handlers can set `terminate` on a blocked call, so a
  batch where every call is terminated skips the automatic follow-up model
  call.
- Opt-in `Ctrl+P`/`Ctrl+N` prompt-history navigation; explicit history
  bindings win over application shortcuts while the editor is focused.
- Terminal-friendly Unicode rendering for LaTeX expressions in Markdown.
- `AI_AGENT=pidrei` in CLI and RPC child-process environments, for tools that
  detect a coding agent generically. The variable keeps upstream's name on
  purpose — renaming it would defeat a cross-tool signal.
- Deferred provider requests (durable response handles, authenticated
  fetch/cancel dispatch, faux-provider support for pending, ready, failed and
  cancelled responses), support for OpenAI-compatible streams that omit
  `finish_reason` via `compat.supportsFinishReason`, structured Amazon
  Bedrock failure diagnostics (HTTP status, modeled error code, AWS request
  id), and `AgentOptions.should_stop_after_turn`.
- The agent harness moves to the v4 lane-based `Session`, `SessionStorage`
  and `SessionRepo` APIs — durable operation records, global facts, shared
  sequence numbers, tree-scoped lane views, an append-only
  `JsonlSessionRepo`, and bounded branch-entry and open-operation recovery
  queries.

### Changed

- **Breaking.** JSON and RPC `message_update` events carry only
  `assistantMessageEvent` deltas. The cumulative `message` and
  `assistantMessageEvent.partial` fields are gone — they made output grow
  quadratically. Clients that need a partial message assemble deltas between
  `message_start` and `message_end`; `message_end` remains authoritative.
- **Breaking.** `ModelRegistry.get_api_key_and_headers()` returns headers
  whose values may be `None`, preserving deletion markers instead of dropping
  them; this stops placeholder OpenAI credentials from reaching Cloudflare AI
  Gateway. `ModelRegistry.refresh()` takes refresh options and returns a
  result rather than discarding cancellation and provider errors, and
  `ModelRuntime.set_runtime_api_key()` now takes auth cancellation options —
  call `refresh(providers=[provider_id], cancel=...)` separately when remote
  freshness matters.
- **Breaking.** Dynamic providers read the `context.stored` snapshot and
  commit through the generation-checked `context.publish()` instead of
  touching the store directly. Providers built with `create_provider(...)`
  that only return fetched models need no change.
- **Breaking.** The legacy in-memory and JSONL harness repositories are
  removed in favour of the v4 `SessionRepo` implementations, and harness
  filesystems must implement `rename_file()` with same-filesystem replacement
  semantics for atomic JSONL publication.
- The bash tool's guideline about `PIDREI_*` environment variables is
  softened, to cut down on unnecessary inspection commands.
- Automatic terminal theme detection probes color-scheme and background
  support concurrently, halving its worst case from 200 ms to 100 ms.
- The fullscreen mouse wheel steps one line instead of three.
- `ModelsStore` reads, writes and deletions accept cancellation, and catalog
  orchestration binds those waits to the provider refresh token.
- Runtime dependencies updated: tonio 0.9.6 (cancelling a task that is
  waiting to acquire a lock or semaphore no longer strands the primitive, and
  two waker-cleanup fixes), httpunk 0.1.3 and punkreq 0.1.2.

### Fixed

- Responses truncated below their intended output limit compact and retry
  once instead of ending the run.
- Manual `/compact` no longer races threshold auto-compaction, and messages
  queued during a manual compaction are sent afterwards instead of failing.
- Extension TUI method wrappers no longer recurse indefinitely when
  delegating to the original method.
- Extension event-bus listeners are disposed with the session instead of
  surviving reloads.
- `set_tools_expanded(False)` is a no-op when tool output is already
  collapsed, so extensions stop emitting redundant `Tool output: collapsed`
  notices at startup.
- Oversized images returned by extension and built-in tools go through
  automatic resizing instead of bypassing it.
- Bare exact `--model` ids shared by several providers resolve to the sole
  authenticated provider, or fail with an explicit ambiguity error naming the
  candidates, instead of silently taking the first catalog entry.
- GitHub Copilot compaction and branch summaries use the credential-resolved
  Business or Enterprise endpoint rather than the Individual one, and
  extension model calls keep credential-resolved endpoints when forwarding
  request authentication.
- Project-level nested provider retry settings merge into global settings
  instead of replacing them.
- Session discovery finds sessions stored behind symlinked directories, and
  JSONL session ids are unique per working directory rather than globally.
- JSONL session forks and torn-tail repairs publish atomically, so an
  interrupted write cannot leave a partial session behind.
- `find` results at a filesystem root keep their first path segment and gain
  no duplicate separators.
- Tool-argument validation preserves values that already match an
  `anyOf`/`oneOf` arm before coercion, so a nullable union no longer turns
  `null` into another primitive.
- Fireworks GLM 5.2 requests drop the unsupported `prompt_cache_retention`
  field when long cache retention is on, and enable session affinity for
  automatic prompt caching. GitHub Copilot Grok 4.5 uses the Responses API.
- Malformed resource arrays in package manifests no longer crash session
  startup; invalid fields are ignored and the rest of the manifest is used.
- Long-running sessions pick up credentials written by another process
  instead of using stale ones, concurrent credential mutations no longer lose
  unrelated providers' updates, and concurrent model-store reads no longer
  form a lock convoy that delays startup.
- OAuth token refreshes release the credential-store lock when a request
  stalls, and waiting on a file-backed credential or catalog lock is
  cancellable — a cancelled mutation cannot commit later.
- Provider login no longer hangs after credentials are saved when a catalog
  refresh stalls; forced availability refreshes no longer queue behind a
  stalled earlier one; stale availability, pi.dev, llama.cpp and extension
  catalog results no longer publish after a newer pass; `/model` reports
  every catalog that failed; `/model <name>` and `/scoped-models` answer from
  the cache instead of waiting for a refresh.
- A provider stays authenticated right after logging into it: a background
  availability refresh running concurrently with the login no longer discards
  the login's result and republishes the state from before the credential
  existed.
- Concurrent writes to the same session no longer collide on the next entry
  sequence, which could abort a write with a non-consecutive-sequence error.
- A remote session runtime is disposed once when it reports a terminal error,
  rather than twice when the disconnect and the termination race.
- The model and scoped-model selectors no longer flicker their list empty when
  a background catalog refresh repopulates it mid-frame.
- Fullscreen shutdown no longer leaks terminal capability-query replies into
  the parent shell prompt, `Ctrl+X` copy confirmations show the transient
  `Copied!` marker instead of a transcript line, Kitty image previews stop
  overlapping the sticky dock while scrolling, image-heavy sessions no longer
  retransmit visible image payloads on every layout change, and fullscreen
  transcript navigation leaves `Ctrl`-modified `Home`/`End`/`PageUp`/
  `PageDown` available to the editor.
- Spaces typed in a `/settings` search no longer toggle the highlighted
  setting, so multi-word queries such as **TUI mode** work.
- Custom editors inherit the default editor's autocomplete dropdown item
  limit.
- The footer no longer shows `(sub)` for generic OAuth sign-ins without a
  known subscription; extension OAuth providers opt in with
  `is_subscription`.
- `/copy` reads clipboard text on Wayland when no X11 clipboard is available.

### Not ported

- Upstream's vendor-neutral telemetry contracts. pidrei ships no telemetry.
- Mermaid diagram rendering, which upstream implements with a JavaScript
  dependency.
- Windows fixes (drive-path resolution, right-click paste, `find` globs) and
  Bun/npm packaging fixes: pidrei is POSIX-only and is not distributed
  through npm.

## [0.83.0.1] - 2026-08-07

PiDrei fixes on top of Pi 0.83.0.

### Changed

- tonio updated to 0.9.4: fixes a per-task memory leak in the blocking thread
  pool and its thread-spawn accounting, so `spawn_blocking`-heavy sessions
  (file I/O, settings, auth storage) no longer leak references.
- The runtime is now sized for pidrei's I/O-bound workload instead of tonio's
  generic defaults: worker threads are the CPU count clamped to 2–8 (was
  uncapped, honoring affinity/cgroup limits), and the blocking pool caps at
  8 threads per worker (16–64, was a fixed 128). `PIDREI_THREADS` and
  `PIDREI_BLOCKING_THREADS` override either value, taken as-is without the
  clamp.

## [0.83.0.0] - 2026-07-30

Tracks [Pi 0.83.0](https://github.com/earendil-works/pi/releases/tag/v0.83.0).

### Added

- `pidrei auth print-api-key` / `pidrei auth print-bearer-token`: print a
  configured credential alone on stdout for external clients. Bearer tokens
  refresh through the normal request-auth path and honor `--min-expiry`
  (30 minutes by default).
- OpenRouter sign-in works over SSH: the PKCE flow races the loopback
  callback against a manual prompt, so pasting the final redirect URL (or the
  bare authorization code) completes login on remote/headless machines.
- Extensions can read `ctx.scoped_models` — the models scoped to the session
  (the `/scoped-models` set) — instead of enumerating the whole catalogue.
- Assistant messages carry `rawStopReason`, the provider's untranslated stop
  reason, alongside the mapped one; unmapped provider stops now surface as
  "Provider stopped with: ..." errors instead of silent stops or generic
  messages.
- Streaming partials expose a `pending` stop reason until the provider sends a
  real one, and a stream that ends without a stop reason is an error instead
  of a fake success.
- GitHub Copilot gains Claude Opus 5 (Anthropic Messages API, adaptive
  thinking, 1M context, `minimal` thinking-level override). Qwen Token Plan
  reasoning models expose `reasoning_effort` thinking levels. Model catalog
  refreshed from models.dev.

### Fixed

- OAuth credentials with less than five minutes of validity refresh before a
  request instead of at expiry, so tokens no longer die mid-request.
- Aborting via session switch, resume, or tree navigation settles the active
  response first: the aborted turn and its tool results persist instead of
  leaving a dangling tool call. Navigating the session tree during a response
  is rejected with a clear message.
- Concurrent `!` bash commands can each be cancelled; aborting cancels all of
  them and finishing one no longer marks the rest as done.
- RPC-mode `bash` commands now emit the `user_bash` extension event instead of
  bypassing extension interception.
- Switching sessions during startup no longer duplicates messages (the stale
  startup rebind is dropped when a replacement session takes over).
- The `/model` selector highlights the top (best) match when typing a query
  instead of leaving the highlight where it was.
- Failed git installs clean up their partial checkout instead of leaving a
  broken package behind.
- Z.AI providers receive `max_tokens` (they ignore `max_completion_tokens`),
  so the configured output cap applies again.
- Explicitly configured Bedrock profiles win over ambient
  `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`.
- Extension-provided skills and prompts no longer erase package metadata on
  reload (autocomplete source tags stay correct).
- AGENTS.md is no longer loaded twice when running from a linked git worktree
  nested under its main repository.
- File-backed SYSTEM.md and APPEND_SYSTEM.md show up in the startup
  `[Context]` section.
- Toggling tool-output expansion shows a status line.
- Long image-fallback paths are home-shortened, hyperlinked (OSC 8) when
  supported, and clamped to the terminal width instead of crashing the TUI.
- Malformed OpenAI-compatible tool-call deltas that carry an empty `custom`
  object no longer lose their parsed function arguments.

## [0.82.1.0] - 2026-07-28

Tracks [Pi 0.82.1](https://github.com/earendil-works/pi/releases/tag/v0.82.1)
— the first upstream sync, and mercifully shorter than the last entry.

### Added

- `ANTHROPIC_AUTH_TOKEN` support: a bearer token from the environment (or a
  gateway) now authenticates Anthropic requests via an `Authorization` header,
  without OAuth request shaping. `ANTHROPIC_OAUTH_TOKEN` and
  `ANTHROPIC_API_KEY` keep their precedence for API-key auth.
- Claude Opus 5: model settings (adaptive thinking, `xhigh`/`max` effort, no
  temperature) on Anthropic and Amazon Bedrock, exposed through an inference
  profile on Bedrock. Model catalog refreshed from models.dev.
- Custom message renderers receive `outputPad` in their options, so extension
  messages can line up with the configured transcript padding.
- Remote model catalogs revalidate with ETag/`If-None-Match`: unchanged
  catalogs cost a 304 instead of a download, and a transient failure keeps the
  cached overlay and its validator.

### Fixed

- The scoped-models selector keeps configured-but-unavailable models listed
  (marked `[unavailable]`) and editable instead of silently dropping them —
  removing a model's provider no longer erases your saved selection.
- `ModelsError` messages keep the underlying cause (an OAuth refresh failure
  now says why).
- A directory named `AGENTS.md` (or `CLAUDE.md`) no longer breaks context-file
  discovery; it is skipped and the next candidate loads.
- Interactive sessions no longer error with "Object of type EditToolDetails is
  not JSON serializable" after the edit tool runs: tool details now persist to
  the session file as plain camelCase objects, like Pi's.

## [0.82.0.0] - 2026-07-27

First release, tracking
[Pi 0.82.0](https://github.com/earendil-works/pi/releases/tag/v0.82.0).

Itemising what changed would mean itemising the whole project, so: all of it.
[The README](README.md) is the honest summary — what works, what doesn't yet,
and where PiDrei differs from Pi on purpose. Later entries will have the decency
to be shorter.
