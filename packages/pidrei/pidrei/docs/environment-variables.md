# Environment variables

## Configuration

| Variable | Effect |
|----------|--------|
| `PIDREI_CODING_AGENT_DIR` | Config directory (default `~/.pidrei/agent`); overridden by `--agent-dir` |
| `PIDREI_CODING_AGENT_SESSION_DIR` | Session storage (overridden by `--session-dir`) |
| `PIDREI_CONFIG_DIR` | Base config directory |
| `PIDREI_PACKAGE_DIR` | Override where pidrei looks for its own shipped files (Nix/Guix store paths) |
| `PIDREI_OFFLINE` | Disable automatic network activity — model catalog refreshes, the version check, package update checks — when `1`/`true`/`yes` |
| `PIDREI_SKIP_VERSION_CHECK` | Skip the update check only |
| `PIDREI_SHARE_VIEWER_URL` | Base URL of a session viewer for `/share` (default: none) |
| `PIDREI_PROVIDER` / `PIDREI_MODEL` | Default provider and model |
| `PIDREI_REASONING_LEVEL` | Default thinking level |
| `PIDREI_OAUTH_CALLBACK_HOST` | Host the OAuth callback server binds |
| `PIDREI_HYPERLINKS` | Override OSC 8 hyperlink detection with `1`, `0`, or `auto` |
| `PIDREI_PROGRAM_STATUS` | Override OSC 7501 program status reporting: `1` always reports, `0` never reports; otherwise pidrei reports only after the terminal confirms support. |
| `OSC7577_TOKEN` | Set by terminals that support OSC 7577 program resume, not by you. pidrei reports how to resume the session and removes the variable from the environment of every process it starts. See [Program resume](#program-resume) |
| `PIDREI_IMAGE_PROTOCOL` | Override inline image detection with `kitty`, `iterm2`, `none`, or `auto` |
| `PIDREI_TRUE_COLOR` | Override truecolor detection with `1`, `0`, or `auto` |
| `PIDREI_TUI_ESC_TIMEOUT` | How long to wait after a lone ESC before treating it as Escape, in milliseconds; defaults to `100` over SSH and `10` otherwise. Increase if Alt-key input is misread as Escape |
| `PIDREI_THREADS` | Runtime worker threads (default: CPU count divided by 2.5, rounded down and clamped to 2–8) |
| `PIDREI_BLOCKING_THREADS` | Blocking thread pool cap (default: 8 per worker) |

GNU screen forwards truecolor only with `truecolor on` in `~/.screenrc`
(screen 4.7 or later), so pidrei uses 256 colors when `TERM` starts with
`screen`. If you enabled it, set `PIDREI_TRUE_COLOR=1`.

Provider credentials and provider-specific configuration are listed in
[providers.md](providers.md#api-keys); `pidrei --help` prints them all.

## Available to bash tools

pidrei exports these into the environment of every command the `bash` tool
runs, so scripts and hooks can find the session they belong to:

| Variable | Value |
|----------|-------|
| `AI_AGENT` | `pidrei` — generic marker identifying the launching agent |
| `PIDREI_CODING_AGENT` | Set when running under pidrei |
| `PIDREI_SESSION_ID` | Current session id |
| `PIDREI_SESSION_FILE` | Path to the session JSONL file |

## External tools

The `find` and `grep` tools shell out to `fd` and `ripgrep`, which must be
installed and on `PATH` — pidrei never downloads binaries. pidrei also looks in
its own `bin` directory under the agent dir first, if you put them there.

## Terminal and display

| Variable | Effect |
|----------|--------|
| `PIDREI_HARDWARE_CURSOR` | Use the terminal's own cursor |
| `PIDREI_CLIPBOARD_OSC52` | Set to `1` to also send copied text to the terminal with OSC 52 after the local clipboard write, as pidrei does over SSH. Use it when a remote client reaches pidrei without SSH variables, such as a multiplexer attached from another machine or a remote IDE daemon |
| `PIDREI_CLEAR_ON_SHRINK` | Set to `1` to clear empty rows when rendered content shrinks; the `terminal.clearOnShrink` setting takes precedence |
| `PIDREI_CACHE_RETENTION` | Provider cache retention behaviour |

## Program status

pidrei reports its state with the [Program Status Protocol (OSC 7501)](https://www.superlogical.com/rex/docs/build/program-status), so terminals and agent dashboards can show whether it is working, waiting for you, done, or failed:

| State | When |
|---|---|
| `working` | An agent run or compaction is in progress. The message is the session name. |
| `blocked` | An extension dialog or login waits for you. The message is the dialog title. |
| `done` | A run finished. The message is the session name. |
| `error` | A run ended with an error that is not retried. The message is the first line of the error. |
| `idle` | pidrei started, or you cancelled the run. |

Reports never contain prompts or model output. pidrei sends them only after the terminal answers the protocol's support query; tmux and screen do not forward them. Set `PIDREI_PROGRAM_STATUS=1` to send reports without asking, or `PIDREI_PROGRAM_STATUS=0` to turn them off.

## Program resume

pidrei tells the terminal how to bring the session back after the terminal restarts, with the [Program Resume Protocol (OSC 7577)](https://www.superlogical.com/rex/docs/build/program-resume). Terminals that support it set `OSC7577_TOKEN` in the environment; pidrei reports only when it is set.

The command contains everything needed to resume the session, because the terminal runs it without pidrei's environment: the session ID (or the file path for a session opened from outside the session directory), `--agent-dir` and `--session-dir` when those folders are not the default, and the restriction and resource flags pidrei was started with, as typed (tools, extensions, skills, prompt templates, themes, context files, system prompts, project trust, `--models`). For example, `pidrei --session <id> -t read,grep`. The terminal runs it in the session's directory. Other flags are left out, because the session keeps its model, thinking level, and name. The command pidrei prints when you quit is the same without the repeated flags.

pidrei updates the command when you start, resume, or fork a session, and once a new session has its first message. It removes the command while a new session has no messages, when you quit (`Ctrl+D`, `Ctrl+C` twice, `/quit`), and, if pidrei was started with flags, when you open a session from another directory, because relative paths in the flags would point elsewhere. When the terminal closes or restarts and ends pidrei, pidrei leaves the command in place, so the terminal can resume it.

The terminal resumes a command only if a rule trusts it. Add one rule per flag combination you use, with the flags in the order you type them. In Rex's `init.lua`:

```lua
-- One rule per command: the words after `pidrei`, as pidrei reports them.
local function trust_pidrei(name, ...)
	rex.set("resume.trust.pidrei_" .. name, { command = { "pidrei", ... } })
end

local id = rex.match.uuid
trust_pidrei("plain", "--session", id)
trust_pidrei("readonly", "--session", id, "-t", "read,grep,find,ls")
trust_pidrei("readonly_noext", "--session", id, "-t", "read,grep,find,ls", "--no-extensions")
-- A separate profile set with PIDREI_CODING_AGENT_DIR and PIDREI_CODING_AGENT_SESSION_DIR: absolute paths, before --session
trust_pidrei("work", "--agent-dir", "/home/you/.pidrei/work/agent", "--session-dir", "/home/you/.pidrei/work/agent/sessions", "--session", id)
```

A pidrei started with a combination no rule lists comes back as a plain shell, not without its flags.

pidrei removes `OSC7577_TOKEN` from its own environment at startup, so shells, editors, and extension processes it starts cannot replace its command or register commands of their own. Whether and when the terminal resumes a command is up to the terminal.

## Debugging

| Variable | Effect |
|----------|--------|
| `PIDREI_TUI_DEBUG` | TUI diagnostics |
| `PIDREI_TUI_WRITE_LOG` | Log every terminal write |
| `PIDREI_DEBUG_REDRAW` | Highlight redraws |
| `PIDREI_INPUT_EVENT_LOG` | Log decoded input events |
| `PIDREI_TIMING` | Print startup phase timings |
| `PIDREI_STARTUP_BENCHMARK` | Startup benchmark mode |
| `PIDREI_EXPERIMENTAL` | Enable experimental features |

Debug output goes to `~/.pidrei/agent/pidrei-debug.log`.
