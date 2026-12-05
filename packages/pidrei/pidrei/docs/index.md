# pidrei documentation

pidrei is a terminal coding agent: a small core extended through Python
extensions, skills, prompt templates, themes, and packages. It is a port of
[pi](https://github.com/earendil-works/pi) to free-threaded CPython on the
[tonio](https://github.com/gi0baro/tonio) runtime, and behaves like pi except
where this documentation says otherwise.

## Start here

- [How pidrei works](how-pi-works.md) — the agent loop, context, sessions, and where customization plugs in.
- [Providers](providers.md) — subscription and API-key setup for the built-in providers.
- [Subscriptions](subscriptions.md) — use a plan you already pay for, by signing in or with the plan's API key.
- [CLI reference](cli.md) — modes, options, and the package, auth, and MCP commands.
- [MCP servers](mcp.md) — connect Model Context Protocol servers and control how their tools reach the model.
- [Codemode](codemode.md) — Python scripts that call tools and run classifier and image models.
- [Slash commands](slash-commands.md) — the built-in interactive commands.
- [Configuration](configuration.md) — user and project directories, settings files, context files, and project trust.
- [Custom models](models.md) — add model entries in `models.json`.
- [Models configuration](models-configuration.md) — every `models.json` field, generated from its schema.
- [Environment variables](environment-variables.md) — process configuration, and what bash tools see.
- [Keybindings](keybindings.md) — default shortcuts and how to rebind them.

## Customization

- [Extensions](extensions.md) — Python modules adding tools, commands, events, and UI.
- [Skills](skills.md) — reusable on-demand capabilities.
- [Prompt templates](prompt-templates.md) — reusable prompts behind slash commands.
- [Themes](themes.md) — built-in and custom terminal themes.
- [Packages](packages.md) — bundle and share extensions, skills, prompts, and themes.
- [Custom providers](custom-provider.md) — register a provider from an extension.
- [Virtual models](virtual-models.md) — route each request to a model from an extension.

## Programmatic use

- [CLI integration](cli-integration.md) — drive pidrei from scripts with print mode and the JSON event stream.
- [Library use](sdk.md) — embed pidrei's packages in your own Python program.
- [Message types](message-types.md) — the message shapes in sessions, events, and the JSON stream.
- [TUI components](tui.md) — build terminal UI for extensions.

## Differences from pi

pidrei aims at behavioural parity with pi, including the strings the model
sees. The deliberate exceptions:

- **POSIX only.** tonio is Unix-only, so pi's Windows paths are not ported.
- **Free-threaded CPython 3.14+ is required**, not optional.
- **Extensions are Python modules**, not TypeScript. The hook bus mirrors pi's;
  the extension artifacts cannot. See [extensions.md](extensions.md).
- **Codemode scripts are Python**, not JavaScript, and are type-checked before
  they run; the `codemode` tool's description and the errors scripts see are
  pidrei's own. See [codemode.md](codemode.md).
- **Packages install from git or a local path.** pi also supports `npm:`
  sources; pidrei refuses them with a clear error. See [packages.md](packages.md).
- **pidrei never updates itself.** `pidrei update` covers packages and model
  catalogs; updating pidrei means re-running the install command.
- **`fd` and `ripgrep` must be on PATH** for the `find` and `grep` tools. pi
  downloads them from GitHub releases when missing; pidrei does not download
  anything at runtime.
- **Its own config**: `~/.pidrei/` and `PIDREI_*` variables. Session files keep
  pi's JSONL format, so transcripts stay interchangeable.
- **Syntax highlighting is Pygments**, not highlight.js.
- **No `radius`** provider or presence integration — a pi-specific service.
- **Nothing phones home.** No install ping; the update check reads pidrei's own
  GitHub releases. Model catalogs still refresh from the public catalog and
  models.dev.

Anything else that differs from pi is a bug.
