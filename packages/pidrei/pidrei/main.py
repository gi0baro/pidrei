"""Mirror of pi coding-agent src/main.ts.

Main entry point for the coding agent CLI. This file handles CLI argument
parsing and translates it into createAgentSession() options; the SDK does
the heavy lifting.

Port notes (Phase 3):
- POSIX-only: pi's win32 branches (self-update quarantine cleanup) are not
  ported.
- The `install/remove/uninstall/update/list/config` subcommands live in
  `cli/package_commands.py` and are dispatched below, before the argument
  parse. pi's self-update half is deliberately absent (Phase 7 step 6).
- migrations.ts is not ported: all migrations are pi-version-legacy
  cleanups a fresh ~/.pidrei/ cannot contain (see PLAN); the interactive
  deprecation-warning display that reads its output is skipped with it.
"""

import os
import sys
import traceback
import warnings
from dataclasses import dataclass, field
from typing import Any

import tonio.colored as tonio

from pidrei_tui import set_capability_overrides, take_program_resume_token

from .cli.agent_dir_arg import AgentDirArgError, apply_agent_dir_arg
from .cli.args import Args, normalize_session_name, parse_args, print_help
from .cli.auth_check import (
    AuthCheckResult,
    check_provider_auth,
    create_auth_check_model_runtime,
    get_provider_credential,
)
from .cli.auth_command import (
    AuthCommandError,
    get_auth_command_name,
    get_auth_command_usage,
    is_auth_command_help,
    parse_auth_command,
    print_auth_command_help,
    validate_auth_command_args,
)
from .cli.auth_login import AuthLoginOptions, run_auth_login
from .cli.auth_logout import AuthLogoutOptions, run_auth_logout
from .cli.auth_terminal import ProcessAuthOutput, create_process_login_terminal
from .cli.credential_print import resolve_credential_for_print
from .cli.file_processor import process_file_arguments_blocking
from .cli.initial_message import InitialMessageResult, build_initial_message
from .cli.list_models import list_models
from .cli.package_commands import handle_config_command, handle_package_command
from .cli.project_trust import CreateProjectTrustContextOptions, create_project_trust_context
from .cli.session_picker import select_session
from .cli.startup_ui import show_startup_selector
from .config import APP_NAME, ENV_SESSION_DIR, VERSION, expand_tilde_path, get_agent_dir
from .core.agent_session_runtime import CreateAgentSessionRuntimeResult, create_agent_session_runtime
from .core.agent_session_services import (
    AgentSessionRuntimeDiagnostic,
    CreateAgentSessionFromServicesOptions,
    CreateAgentSessionServicesOptions,
    create_agent_session_from_services,
    create_agent_session_services,
)
from .core.auth_guidance import format_no_models_available_message
from .core.auth_storage import AuthStorage, ReadOnlyAuthStorage
from .core.http_config import apply_http_proxy_settings
from .core.model_resolver import ResolveModelScopeResult, resolve_cli_model, resolve_model_scope_with_diagnostics
from .core.model_runtime import ModelRuntime
from .core.output_guard import (
    drain_output,
    restore_stdout,
    stdout_isatty,
    take_over_stdout,
    write_stderr,
    write_stdout,
)
from .core.project_trust import ResolveProjectTrustedOptions, resolve_project_trusted
from .core.sdk import CreateAgentSessionOptions
from .core.session_cwd import (
    MissingSessionCwdError,
    format_missing_session_cwd_prompt,
    get_missing_session_cwd_issue,
    get_missing_session_cwd_options,
)
from .core.session_manager import SessionManager, assert_valid_session_id
from .core.settings_diagnostics import collect_settings_diagnostics, deduplicate_diagnostics
from .core.settings_manager import SettingsManager
from .core.timings import print_timings, reset_timings, time
from .core.trust_manager import ProjectTrustStore, has_trust_requiring_project_resources_blocking
from .extensions import builtin_extensions
from .extensions.mcp.cli import handle_mcp_command
from .modes import run_print_mode, run_rpc_mode
from .modes.diagnostics_stderr import write_diagnostics_to_stderr
from .modes.interactive.theme import init_theme, set_theme_json_validator, stop_theme_watcher, validate_theme_json
from .modes.print_mode import PrintModeOptions
from .utils.colors import dim, red, yellow
from .utils.fd_io import StdinReader
from .utils.paths import is_local_path, normalize_path, resolve_path
from .utils.shell import SignalDispatcher


EXTENSION_LOAD_FAILURE_HINT = f'Hint: Start without extensions using "{APP_NAME} -ne".'

from pidrei_ai.auth.types import AuthOperationOptions
from pidrei_ai.registry import ModelsRefreshOptions, models_are_equal
from pidrei_mcp import kill_live_process_groups
from pidrei_utils.cancel import CancelToken


def _timeout_cancel(ms: float) -> CancelToken:
    """Mirror of `AbortSignal.timeout(ms)` for one-shot CLI operations."""
    token = CancelToken()

    async def _expire() -> None:
        await tonio.time.sleep(ms / 1000)
        token.cancel(TimeoutError("The operation timed out."))

    tonio.spawn.without_tracking(_expire())
    return token


async def _read_piped_stdin(stdin: StdinReader) -> str | None:
    """Read all content from piped stdin.

    Returns None if stdin is a TTY (interactive terminal).

    `stdin` reads a pipe by readiness and a redirected file through
    `fs.wrap_file`; either way no pool thread is parked waiting for input.
    """
    if os.isatty(stdin.fd):
        return None

    while await stdin.fill():
        pass
    return stdin.take().decode("utf-8", "replace").strip() or None


def _is_truthy_env_flag(value: str | None) -> bool:
    if not value:
        return False
    return value == "1" or value.lower() in ("true", "yes")


def _resolve_app_mode(parsed: Args, stdin_is_tty: bool, stdout_is_tty: bool) -> str:
    if parsed.mode == "rpc":
        return "rpc"
    if parsed.mode == "json":
        return "json"
    if parsed.print or not stdin_is_tty or not stdout_is_tty:
        return "print"
    return "interactive"


def _to_print_output_mode(app_mode: str) -> str:
    return "json" if app_mode == "json" else "text"


def _is_plain_runtime_metadata_command(parsed: Args) -> bool:
    return not parsed.print and parsed.mode is None and (parsed.help is True or parsed.list_models is not None)


async def _run_auth_login_command(args: list[str], stdin: StdinReader) -> int:
    """pi's runAuthLoginCommand. `_main` already applied the proxy settings of
    the same global settings; pi's `configureHttpDispatcher` has no PiDrei
    counterpart (the idle timeout is read per request). pi also aborts the
    login on SIGINT: PiDrei handles no SIGINT, so only the terminal's interrupt
    callback cancels it."""
    settings_manager = await SettingsManager(os.getcwd(), get_agent_dir(), project_trusted=False)
    model_runtime = await ModelRuntime(allow_model_network=False, cancel=_timeout_cancel(15_000))
    cancel = CancelToken()
    exit_code = await run_auth_login(
        args,
        AuthLoginOptions(
            model_runtime=model_runtime,
            terminal=create_process_login_terminal(stdin, cancel.cancel),
            get_device_id=settings_manager.get_or_create_device_id,
            cancel=cancel,
        ),
    )
    # A device ID created by the login is a queued settings write; pi's process
    # lives until it lands.
    await settings_manager.flush()
    return exit_code


async def _run_auth_logout_command(args: list[str]) -> int:
    cancel = _timeout_cancel(15_000)
    model_runtime = await ModelRuntime(allow_model_network=False, cancel=cancel)
    return await run_auth_logout(
        args, AuthLogoutOptions(model_runtime=model_runtime, terminal=ProcessAuthOutput(), cancel=cancel)
    )


async def _run_auth_command(args: list[str], stdin: StdinReader) -> int | None:
    """pi's runAuthCommand: handle `auth <command>` before normal startup.
    Returns the process exit code, or None when the args are not an auth
    command."""
    import json as json_module

    if is_auth_command_help(args):
        print_auth_command_help()
        return 0
    if len(args) > 1 and args[0] == "auth" and args[1] == "login":
        # `_main` already applied --offline.
        return await _run_auth_login_command([arg for arg in args[2:] if arg != "--offline"], stdin)
    if len(args) > 1 and args[0] == "auth" and args[1] == "logout":
        return await _run_auth_logout_command([arg for arg in args[2:] if arg != "--offline"])

    try:
        command = parse_auth_command(args)
    except Exception as error:
        message = str(error) if isinstance(error, AuthCommandError) else "Failed to parse auth command"
        write_stderr(red(f"Error: {message}") + "\n")
        return 1
    if command is None:
        return None

    parsed = parse_args(command.args)
    if parsed.unknown_flags:
        option = next(iter(parsed.unknown_flags))
        write_stderr(red(f'Unknown option --{option} for "{get_auth_command_name(command.kind)}".') + "\n")
        write_stderr(dim(f'Use "{APP_NAME} --help" or "{get_auth_command_usage(command.kind)}".') + "\n")
        return 1
    try:
        if parsed.diagnostics:
            raise AuthCommandError("\n".join(diagnostic["message"] for diagnostic in parsed.diagnostics))
        if command.kind != "check":
            cancel = _timeout_cancel(15_000)
            model_runtime = await ModelRuntime(allow_model_network=False, cancel=cancel)
            credential = await resolve_credential_for_print(
                parsed, model_runtime, command.kind, command.min_expiry_ms, cancel
            )
            write_stdout(f"{credential}\n")
            return 0

        requested_provider, requested_model = validate_auth_command_args(parsed, command.kind)
        credential: str | None = None
        try:
            credentials = ReadOnlyAuthStorage() if command.no_refresh else await AuthStorage()
            model_runtime = await create_auth_check_model_runtime(credentials)
            result = await check_provider_auth(parsed, model_runtime, refresh=not command.no_refresh)
            if command.credentials and result.status == "ready":
                credential = await get_provider_credential(
                    result.provider, model_runtime, credentials, refresh=not command.no_refresh
                )
                if not credential:
                    result = AuthCheckResult(
                        status="not_ready", provider=result.provider, reason="credential_not_available"
                    )
        except Exception:
            result = AuthCheckResult(
                status="invalid",
                provider=requested_provider if requested_provider is not None else requested_model,
                reason="invalid_state",
            )
        if command.json:
            payload = {"status": result.status, "provider": result.provider}
            if result.reason is not None:
                payload["reason"] = result.reason
            if result.auth_type is not None:
                payload["authType"] = result.auth_type
            if credential:
                payload["credentials"] = credential
            output = json_module.dumps(payload, separators=(",", ":"))
        else:
            output = credential if credential else result.status
        write_stdout(f"{output}\n")
        return 0 if result.status == "ready" else 1 if result.status == "not_ready" else 2
    except Exception as error:
        message = str(error) if isinstance(error, AuthCommandError) else "Failed to resolve credential"
        write_stderr(red(f"Error: {message}") + "\n")
        return 2 if command.kind == "check" else 1


async def _prepare_initial_message(parsed: Args, stdin_content: str | None = None) -> InitialMessageResult:
    if not parsed.file_args:
        return build_initial_message(parsed=parsed, stdin_content=stdin_content)

    # AgentSession resizes these after extension hooks select the request model.
    processed = await tonio.spawn_blocking(
        lambda: process_file_arguments_blocking(parsed.file_args, auto_resize_images=False)
    )
    return build_initial_message(
        parsed=parsed,
        file_text=processed.text,
        file_images=processed.images,
        stdin_content=stdin_content,
    )


async def _find_local_session_by_exact_id(session_id: str, cwd: str, session_dir: str | None) -> dict[str, str] | None:
    path = await SessionManager.find_by_id(cwd, session_id, session_dir)
    return {"type": "local", "path": path} if path else None


async def _resolve_session_path(session_arg: str, cwd: str, session_dir: str | None) -> dict[str, str]:
    """Resolve a session argument to a file path.

    If it looks like a path, use as-is. Otherwise try to match as a session
    ID prefix, locally first, then globally across projects."""
    if "/" in session_arg or "\\" in session_arg or session_arg.endswith(".jsonl"):
        return {"type": "path", "path": resolve_path(session_arg, cwd)}

    # Exact IDs only require reading session headers. Fall back to the full
    # metadata listing for prefix matches.
    exact_local_match = await _find_local_session_by_exact_id(session_arg, cwd, session_dir)
    if exact_local_match:
        return exact_local_match

    local_sessions = await SessionManager.list(cwd, session_dir)
    local_match = next((s for s in local_sessions if s.id.startswith(session_arg)), None)

    if local_match:
        return {"type": "local", "path": local_match.path}

    all_sessions = await SessionManager.list_all(session_dir)
    global_match = next((s for s in all_sessions if s.id == session_arg), None) or next(
        (s for s in all_sessions if s.id.startswith(session_arg)), None
    )

    if global_match:
        return {"type": "global", "path": global_match.path, "cwd": global_match.cwd}

    return {"type": "not_found", "arg": session_arg}


async def _prompt_confirm(stdin: StdinReader, message: str) -> bool:
    """Prompt user for yes/no confirmation.

    The reply is the next line `stdin` holds or reads, waited for on
    readiness rather than with a pool thread parked for as long as the user
    takes to answer. End of input answers with what was typed so far.
    """
    write_stdout(f"{message} [y/N] ")
    await drain_output()
    while (line := stdin.take_line()) is None:
        if not await stdin.fill():
            line = stdin.take()
            break
    lines = line.decode("utf-8", "replace").splitlines()
    answer = lines[0].strip().lower() if lines else ""
    return answer in ("y", "yes")


def _validate_fork_flags(parsed: Args) -> None:
    if not parsed.fork:
        return

    conflicting_flags = [
        flag
        for flag, present in (
            ("--session", parsed.session),
            ("--continue", parsed.continue_),
            ("--resume", parsed.resume),
            ("--no-session", parsed.no_session),
        )
        if present
    ]

    if conflicting_flags:
        write_stderr(red(f"Error: --fork cannot be combined with {', '.join(conflicting_flags)}") + "\n")
        raise SystemExit(1)


def _validate_session_id_flags(parsed: Args) -> None:
    if parsed.session_id is None:
        return

    conflicting_flags = [
        flag
        for flag, present in (
            ("--session", parsed.session),
            ("--continue", parsed.continue_),
            ("--resume", parsed.resume),
        )
        if present
    ]

    if conflicting_flags:
        write_stderr(red(f"Error: --session-id cannot be combined with {', '.join(conflicting_flags)}") + "\n")
        raise SystemExit(1)

    try:
        assert_valid_session_id(parsed.session_id)
    except Exception as error:
        write_stderr(red(f"Error: {error}") + "\n")
        raise SystemExit(1) from None


async def _open_session_or_exit(path: str, session_dir: str | None) -> SessionManager:
    try:
        return await SessionManager(session_dir=session_dir, session_file=path)
    except Exception as error:
        write_stderr(red(f"Error: {error}") + "\n")
        raise SystemExit(1) from None


async def _fork_session_or_exit(
    source_path: str, cwd: str, session_dir: str | None, session_id: str | None = None
) -> SessionManager:
    try:
        return await SessionManager.fork_from(source_path, cwd, session_dir, {"id": session_id})
    except Exception as error:
        write_stderr(red(f"Error: {error}") + "\n")
        raise SystemExit(1) from None


async def _create_session_manager(
    parsed: Args, cwd: str, session_dir: str | None, settings_manager: SettingsManager, stdin: StdinReader
) -> SessionManager:
    if parsed.no_session or parsed.help or parsed.list_models is not None:
        return SessionManager.in_memory(cwd, {"id": parsed.session_id} if parsed.session_id is not None else None)

    if parsed.fork:
        if parsed.session_id:
            existing_target = await _find_local_session_by_exact_id(parsed.session_id, cwd, session_dir)
            if existing_target:
                write_stderr(red(f"Session already exists with id '{parsed.session_id}'") + "\n")
                raise SystemExit(1)

        resolved = await _resolve_session_path(parsed.fork, cwd, session_dir)

        if resolved["type"] in ("path", "local", "global"):
            return await _fork_session_or_exit(resolved["path"], cwd, session_dir, parsed.session_id)

        write_stderr(red(f"No session found matching '{resolved['arg']}'") + "\n")
        raise SystemExit(1)

    if parsed.session:
        resolved = await _resolve_session_path(parsed.session, cwd, session_dir)

        if resolved["type"] in ("path", "local"):
            return await _open_session_or_exit(resolved["path"], session_dir)

        if resolved["type"] == "global":
            write_stdout(yellow(f"Session found in different project: {resolved['cwd']}") + "\n")
            should_fork = await _prompt_confirm(stdin, "Fork this session into current directory?")
            if not should_fork:
                write_stdout(dim("Aborted.") + "\n")
                raise SystemExit(0)
            return await _fork_session_or_exit(resolved["path"], cwd, session_dir)

        write_stderr(red(f"No session found matching '{resolved['arg']}'") + "\n")
        raise SystemExit(1)

    if parsed.resume:
        selected_path = await select_session(
            lambda on_progress, cancel: SessionManager.list(cwd, session_dir, on_progress, cancel),
            lambda on_progress, cancel: SessionManager.list_all(session_dir, on_progress, cancel),
            settings_manager,
        )
        if not selected_path:
            write_stdout(dim("No session selected") + "\n")
            raise SystemExit(0)
        return await SessionManager(session_dir=session_dir, session_file=selected_path)

    if parsed.continue_:
        return await SessionManager.continue_recent(cwd, session_dir)

    if parsed.session_id:
        existing_session = await _find_local_session_by_exact_id(parsed.session_id, cwd, session_dir)
        if existing_session:
            return await SessionManager(session_dir=session_dir, session_file=existing_session["path"])
        write_stderr(
            yellow(
                f"Warning: No project session found with id '{parsed.session_id}'; creating a new session with that id."
            )
            + "\n"
        )

    return await SessionManager(cwd, session_dir, options={"id": parsed.session_id})


@dataclass(slots=True)
class _SessionOptionsResult:
    options: CreateAgentSessionOptions
    cli_thinking_from_model: bool
    diagnostics: list[AgentSessionRuntimeDiagnostic] = field(default_factory=list)


def _build_session_options(
    parsed: Args,
    scoped_models: list[Any],
    has_existing_session: bool,
    model_runtime: Any,
    settings_manager: SettingsManager,
) -> _SessionOptionsResult:
    options = CreateAgentSessionOptions()
    diagnostics: list[AgentSessionRuntimeDiagnostic] = []
    cli_thinking_from_model = False

    # Model from CLI
    # - supports --provider <name> --model <pattern>
    # - supports --model <provider>/<pattern>
    if parsed.provider and not parsed.model:
        diagnostics.append(
            AgentSessionRuntimeDiagnostic(
                type="error",
                message=f"--provider requires --model (for example: --provider {parsed.provider} --model <pattern>)",
            )
        )
    if parsed.model:
        resolved = resolve_cli_model(
            cli_provider=parsed.provider,
            cli_model=parsed.model,
            cli_thinking=parsed.thinking,
            inline_api_key=bool(parsed.api_key),
            model_runtime=model_runtime,
        )
        if resolved.warning:
            diagnostics.append(AgentSessionRuntimeDiagnostic(type="warning", message=resolved.warning))
        if resolved.error:
            diagnostics.append(AgentSessionRuntimeDiagnostic(type="error", message=resolved.error))
        if resolved.model is not None:
            options.model = resolved.model
            # Allow "--model <pattern>:<thinking>" as a shorthand.
            # Explicit --thinking still takes precedence (applied later).
            if not parsed.thinking and resolved.thinking_level:
                options.thinking_level = resolved.thinking_level
                cli_thinking_from_model = True

    if options.model is None and scoped_models and not has_existing_session:
        # Check if saved default is in scoped models - use it if so, otherwise first scoped model
        saved_provider = settings_manager.get_default_provider()
        saved_model_id = settings_manager.get_default_model()
        saved_model = (
            model_runtime.get_model(saved_provider, saved_model_id) if saved_provider and saved_model_id else None
        )
        saved_in_scope = (
            next((sm for sm in scoped_models if models_are_equal(sm.model, saved_model)), None)
            if saved_model is not None
            else None
        )

        if saved_in_scope is not None:
            options.model = saved_in_scope.model
            # Use thinking level from scoped model config if explicitly set
            if not parsed.thinking and saved_in_scope.thinking_level:
                options.thinking_level = saved_in_scope.thinking_level
        else:
            options.model = scoped_models[0].model
            # Use thinking level from first scoped model if explicitly set
            if not parsed.thinking and scoped_models[0].thinking_level:
                options.thinking_level = scoped_models[0].thinking_level

    # Thinking level from CLI (takes precedence over scoped model thinking levels set above)
    if parsed.thinking:
        options.thinking_level = parsed.thinking

    # Scoped models for Ctrl+P cycling
    # Keep thinking level unset when not explicitly set in the model pattern.
    # Unset means "inherit current session thinking level" during cycling.
    if scoped_models:
        options.scoped_models = list(scoped_models)

    # API key from CLI - set as a non-persistent runtime override
    # (handled by caller before createAgentSession)

    # Tools
    if parsed.no_tools:
        options.no_tools = "all"
    elif parsed.no_builtin_tools:
        options.no_tools = "builtin"
    if parsed.tools:
        options.tools = list(parsed.tools)
    if parsed.exclude_tools:
        options.exclude_tools = list(parsed.exclude_tools)

    return _SessionOptionsResult(
        options=options, cli_thinking_from_model=cli_thinking_from_model, diagnostics=diagnostics
    )


def _resolve_cli_paths(cwd: str, paths: list[str] | None) -> list[str] | None:
    if paths is None:
        return None
    return [resolve_path(value, cwd) if is_local_path(value) else value for value in paths]


async def main(
    args: list[str],
    *,
    stdin: StdinReader,
    extension_factories: list[Any] | None = None,
    signal_dispatcher: SignalDispatcher | None = None,
) -> int:
    """Run the CLI. Returns the process exit code.

    pi calls process.exit() throughout main; the port raises SystemExit in
    the same places and converts it to a return value here. Any other
    failure is reported here and exits 1: nothing crosses the tonio runtime
    boundary. `except*` covers a plain exception and one raised inside a
    group (from spawned children) alike.

    `stdin` is the run's one reader of stdin, which every prompt and the
    modes that read stdin take their input from. `signal_dispatcher` is the
    process's signal receiver, which the mode installs its signal handlers
    on; None when the caller handles no signals (the CLI entry point always
    passes one)."""
    exit_code: int | None = None
    try:
        await _main(args, stdin=stdin, extension_factories=extension_factories, signal_dispatcher=signal_dispatcher)
    except* SystemExit as group:
        code = group.exceptions[0].code
        exit_code = code if isinstance(code, int) else 0
    except* Exception as group:
        for error in group.exceptions:
            write_stderr("".join(traceback.format_exception(error)))
        # A failure that escaped a mode left without disposing: the stdio MCP servers it started get
        # the signal `hard_exit()` gives them on the other crash exit.
        kill_live_process_groups()
        if exit_code is None:
            exit_code = 1  # a deliberate exit's code wins
    return 0 if exit_code is None else exit_code


async def _main(
    args: list[str],
    *,
    stdin: StdinReader,
    extension_factories: list[Any] | None = None,
    signal_dispatcher: SignalDispatcher | None = None,
) -> None:
    reset_timings()
    # First, before anything reads the agent dir, and before subcommands are recognized so the flag works with them.
    # Modules have already loaded at this point: a value they cached from get_agent_dir() at load ignores the flag.
    agent_dir_arg = apply_agent_dir_arg(args)
    if isinstance(agent_dir_arg, AgentDirArgError):
        write_stderr(red(f"Error: {agent_dir_arg.message}") + "\n")
        raise SystemExit(1)
    args = agent_dir_arg.args
    # Taken in every mode, before anything starts a child process: pidrei reports its own resume command, and
    # shells, editors and extension processes it starts must not replace it or register commands that later
    # run with the user's rights (OSC 7577).
    program_resume_token = take_program_resume_token()
    # Commands and startup selectors can load user-authored themes before runtime creation.
    set_theme_json_validator(validate_theme_json)
    extension_factories = [*builtin_extensions(), *(extension_factories or [])]
    offline_mode = "--offline" in args or _is_truthy_env_flag(os.environ.get("PIDREI_OFFLINE"))
    if offline_mode:
        os.environ["PIDREI_OFFLINE"] = "1"

    try:
        cwd = os.getcwd()
    except FileNotFoundError:
        write_stderr(
            red("Error: The current working directory no longer exists. Change to an existing directory and try again.")
            + "\n"
        )
        raise SystemExit(1) from None
    agent_dir = get_agent_dir()
    bootstrap_settings_manager = await SettingsManager(cwd, agent_dir, project_trusted=False)
    apply_http_proxy_settings(bootstrap_settings_manager.get_global_settings().get("httpProxy"))

    auth_exit_code = await _run_auth_command(args, stdin)
    if auth_exit_code is not None:
        raise SystemExit(auth_exit_code)

    # The package, config and mcp subcommands run and exit here, before the
    # normal argument parse, exactly as pi dispatches them
    # (package-manager-cli.ts, main.ts).
    handled = await handle_package_command(args, extension_factories=extension_factories)
    if handled is False:
        handled = await handle_config_command(args, extension_factories=extension_factories)
    if handled is False:
        handled = await handle_mcp_command(args, cwd=cwd, agent_dir=agent_dir, stdin=stdin)
    if handled is not False:
        raise SystemExit(handled)

    parsed = parse_args(args)
    if parsed.diagnostics:
        for d in parsed.diagnostics:
            color = red if d["type"] == "error" else yellow
            label = "Error" if d["type"] == "error" else "Warning"
            write_stderr(color(f"{label}: {d['message']}") + "\n")
        if any(d["type"] == "error" for d in parsed.diagnostics):
            raise SystemExit(1)
    time("parseArgs")

    if parsed.version:
        write_stdout(f"{VERSION}\n")
        raise SystemExit(0)

    if parsed.export:
        # lazy: import cycle within core
        from .core.export_html import export_from_file

        try:
            output_path = parsed.messages[0] if parsed.messages else None
            result = await export_from_file(parsed.export, output_path)
        except Exception as error:
            write_stderr(red(f"Error: {error}") + "\n")
            raise SystemExit(1) from None
        write_stdout(f"Exported to: {result}\n")
        raise SystemExit(0)

    app_mode = _resolve_app_mode(parsed, sys.stdin.isatty(), stdout_isatty())
    should_take_over_stdout = app_mode != "interactive" and not _is_plain_runtime_metadata_command(parsed)
    if should_take_over_stdout:
        take_over_stdout()

    if parsed.mode == "rpc" and parsed.file_args:
        write_stderr(red("Error: @file arguments are not supported in RPC mode") + "\n")
        raise SystemExit(1)

    _validate_fork_flags(parsed)
    _validate_session_id_flags(parsed)

    # pi runs config migrations here; migrations.ts is not ported (a fresh
    # ~/.pidrei/ cannot contain the pi-version-legacy state they clean up).
    time("runMigrations")

    startup_settings_manager = await SettingsManager(cwd, agent_dir)
    startup_settings_diagnostics = collect_settings_diagnostics(startup_settings_manager)

    # pi's experimental first-time setup is not ported: since pi 1.6.1 it only asks the
    # analytics opt-in, and pidrei has no telemetry.

    if app_mode == "interactive" and parsed.use_theme is not None:
        startup_settings_manager.apply_overrides({"theme": parsed.use_theme})

    # Decide the final runtime cwd before creating cwd-bound runtime services.
    # --session and --resume may select a session from another project, so project-local
    # settings, resources, provider registrations, and models must be resolved only after
    # the target session cwd is known. The startup-cwd settings manager is used only for
    # sessionDir lookup during session selection.
    env_session_dir = os.environ.get(ENV_SESSION_DIR)
    session_dir = (
        (normalize_path(parsed.session_dir) if parsed.session_dir else None)
        or (expand_tilde_path(env_session_dir) if env_session_dir else None)
        or startup_settings_manager.get_session_dir()
    )
    session_manager = await _create_session_manager(parsed, cwd, session_dir, startup_settings_manager, stdin)
    missing_session_cwd_issue = await get_missing_session_cwd_issue(session_manager, cwd)
    if missing_session_cwd_issue:
        if app_mode == "interactive":
            session_file = missing_session_cwd_issue.session_file
            choice = await show_startup_selector(
                startup_settings_manager,
                format_missing_session_cwd_prompt(missing_session_cwd_issue),
                get_missing_session_cwd_options(missing_session_cwd_issue),
            )
            match choice:
                case "continue":
                    session_manager = await SessionManager(cwd, session_dir, session_file=session_file)
                # Fork like `--session <id>` from another project, so the choice sticks without rewriting
                # history (#11060).
                case "fork":
                    session_manager = await _fork_session_or_exit(session_file, cwd, session_dir)
                case None:
                    raise SystemExit(0)
        else:
            write_stderr(red(str(MissingSessionCwdError(missing_session_cwd_issue))) + "\n")
            raise SystemExit(1)
    if parsed.name is not None:
        name = normalize_session_name(parsed.name)
        if name is None:
            write_stderr(red("Error: --name requires a non-empty value") + "\n")
            raise SystemExit(1)
        await session_manager.append_session_info(name)
    time("createSessionManager")

    trust_store = ProjectTrustStore(agent_dir)
    session_cwd = session_manager.get_cwd()
    session_cwd_has_trust_resources = await tonio.spawn_blocking(
        has_trust_requiring_project_resources_blocking, session_cwd
    )
    auto_trust_on_reload_cwd = (
        session_cwd if parsed.project_trust_override is None and not session_cwd_has_trust_resources else None
    )
    trust_prompt_mode = "print" if parsed.help or parsed.list_models is not None else app_mode
    project_trust_by_cwd: dict[str, bool] = {}

    resolved_extension_paths = _resolve_cli_paths(cwd, parsed.extensions)
    resolved_skill_paths = _resolve_cli_paths(cwd, parsed.skills)
    resolved_prompt_template_paths = _resolve_cli_paths(cwd, parsed.prompt_templates)
    resolved_theme_paths = _resolve_cli_paths(cwd, parsed.themes)

    async def create_runtime(
        *,
        cwd: str,
        agent_dir: str,
        session_manager: SessionManager,
        session_start_event: dict[str, Any] | None = None,
        project_trust_context: Any = None,
    ):
        is_initial_runtime = session_start_event is None
        project_trust_diagnostics: list[AgentSessionRuntimeDiagnostic] = []
        cached_project_trust = project_trust_by_cwd.get(cwd)
        has_trust_requiring_resources = await tonio.spawn_blocking(has_trust_requiring_project_resources_blocking, cwd)
        should_resolve_project_trust = (
            parsed.project_trust_override is None and cached_project_trust is None and has_trust_requiring_resources
        )
        if should_resolve_project_trust:
            project_trusted = False
        elif cached_project_trust is not None:
            project_trusted = cached_project_trust
        elif parsed.project_trust_override is not None:
            project_trusted = parsed.project_trust_override
        else:
            # A saved decision wins over auto-trust for projects without trust-requiring resources (pi #10947).
            saved_trust = await trust_store.get(cwd)
            project_trusted = saved_trust if saved_trust is not None else not has_trust_requiring_resources
        runtime_settings_manager = await SettingsManager(cwd, agent_dir, project_trusted=project_trusted)

        async def resolve_trust(extensions_result=None) -> bool:
            trusted = await resolve_project_trusted(
                ResolveProjectTrustedOptions(
                    cwd=cwd,
                    trust_store=trust_store,
                    trust_override=parsed.project_trust_override,
                    default_project_trust=startup_settings_manager.get_default_project_trust(),
                    extensions_result=extensions_result,
                    project_trust_context=(
                        project_trust_context
                        or create_project_trust_context(
                            CreateProjectTrustContextOptions(
                                cwd=cwd,
                                mode=trust_prompt_mode if is_initial_runtime else app_mode,
                                settings_manager=startup_settings_manager,
                                has_ui=is_initial_runtime and trust_prompt_mode == "interactive",
                            )
                        )
                    ),
                    on_extension_error=lambda message: project_trust_diagnostics.append(
                        AgentSessionRuntimeDiagnostic(type="warning", message=message)
                    ),
                )
            )
            project_trust_by_cwd[cwd] = trusted
            return trusted

        services = await create_agent_session_services(
            CreateAgentSessionServicesOptions(
                cwd=cwd,
                agent_dir=agent_dir,
                settings_manager=runtime_settings_manager,
                model_runtime_cancel=_timeout_cancel(15_000),
                extension_flag_values=dict(parsed.unknown_flags),
                resource_loader_reload_options=(
                    {"resolve_project_trust": resolve_trust} if should_resolve_project_trust else None
                ),
                resource_loader_options={
                    "extension_factories": extension_factories,
                    "additional_extension_paths": resolved_extension_paths,
                    "additional_skill_paths": resolved_skill_paths,
                    "additional_prompt_template_paths": resolved_prompt_template_paths,
                    "additional_theme_paths": resolved_theme_paths,
                    "no_extensions": bool(parsed.no_extensions),
                    "disabled_builtin_extensions": ["mcp"] if parsed.no_mcp else None,
                    "no_skills": bool(parsed.no_skills),
                    "no_prompt_templates": bool(parsed.no_prompt_templates),
                    "no_themes": bool(parsed.no_themes),
                    "no_context_files": bool(parsed.no_context_files),
                    "system_prompt": parsed.system_prompt,
                    "append_system_prompt": parsed.append_system_prompt,
                },
            )
        )
        settings_manager = services.settings_manager
        model_runtime = services.model_runtime
        resource_loader = services.resource_loader
        diagnostics: list[AgentSessionRuntimeDiagnostic] = [
            *project_trust_diagnostics,
            *services.diagnostics,
            *collect_settings_diagnostics(settings_manager),
            *(
                AgentSessionRuntimeDiagnostic(
                    type="error", message=f'Failed to load extension "{err.path}": {err.error}'
                )
                for err in resource_loader.get_extensions().errors
            ),
            *(
                AgentSessionRuntimeDiagnostic(
                    type="warning", message=f'Extension package "{warning.path}": {warning.warning}'
                )
                for warning in resource_loader.get_extensions().warnings
            ),
        ]

        model_patterns = parsed.models if parsed.models is not None else settings_manager.get_enabled_models()
        model_scope_result = (
            await resolve_model_scope_with_diagnostics(
                model_patterns, model_runtime, AuthOperationOptions(cancel=_timeout_cancel(15_000))
            )
            if model_patterns
            else ResolveModelScopeResult(scoped_models=[], diagnostics=[])
        )
        # Returned as diagnostics instead of printed: this factory runs again on /new, /resume and /fork,
        # while the interactive TUI draws on the terminal (#11264).
        diagnostics.extend(model_scope_result.diagnostics)
        session_options_result = _build_session_options(
            parsed,
            model_scope_result.scoped_models,
            len(session_manager.build_session_context().messages) > 0,
            model_runtime,
            settings_manager,
        )
        session_options = session_options_result.options
        diagnostics.extend(session_options_result.diagnostics)

        if parsed.api_key:
            if session_options.model is None:
                diagnostics.append(
                    AgentSessionRuntimeDiagnostic(
                        type="error",
                        message="--api-key requires a model to be specified via --model, --provider/--model, or --models",
                    )
                )
            else:
                await model_runtime.set_runtime_api_key(session_options.model.provider, parsed.api_key)

        created = await create_agent_session_from_services(
            CreateAgentSessionFromServicesOptions(
                services=services,
                session_manager=session_manager,
                session_start_event=session_start_event,
                model=session_options.model,
                thinking_level=session_options.thinking_level,
                scoped_models=session_options.scoped_models,
                tools=session_options.tools,
                exclude_tools=session_options.exclude_tools,
                no_tools=session_options.no_tools,
                custom_tools=session_options.custom_tools,
            )
        )
        cli_thinking_override = parsed.thinking is not None or session_options_result.cli_thinking_from_model
        if created.session.model is not None and cli_thinking_override:
            await created.session.set_thinking_level(created.session.thinking_level)
        # "Could not restore model x/y. Using a/b." is set again on /resume and /fork. As a diagnostic, every
        # mode reports it at startup and after each replacement. Without any model, the message is login
        # guidance instead: interactive mode shows it at startup, the other modes exit with it below.
        if created.model_fallback_message and created.session.model is not None:
            diagnostics.append(AgentSessionRuntimeDiagnostic(type="warning", message=created.model_fallback_message))

        return CreateAgentSessionRuntimeResult(
            session=created.session,
            services=services,
            extensions_result=created.extensions_result,
            model_fallback_message=created.model_fallback_message,
            diagnostics=diagnostics,
        )

    time("createRuntime")
    runtime = await create_agent_session_runtime(
        create_runtime,
        cwd=session_manager.get_cwd(),
        agent_dir=agent_dir,
        session_manager=session_manager,
    )
    time("createAgentSessionRuntime")
    services = runtime.services
    session = runtime.session
    settings_manager = services.settings_manager
    model_runtime = services.model_runtime
    resource_loader = services.resource_loader
    set_capability_overrides(settings_manager.get_terminal_capability_overrides())
    apply_http_proxy_settings(settings_manager.get_global_settings().get("httpProxy"))

    # Taking them marks them reported, so the modes do not report them again after a session replacement.
    startup_diagnostics = deduplicate_diagnostics(
        [*startup_settings_diagnostics, *runtime.take_unreported_diagnostics()]
    )
    has_runtime_errors = any(diagnostic.type == "error" for diagnostic in runtime.diagnostics)

    if parsed.help:
        write_diagnostics_to_stderr(startup_diagnostics)
        extension_flags = [
            flag for extension in resource_loader.get_extensions().extensions for flag in extension.flags.values()
        ]
        print_help(extension_flags)
        raise SystemExit(0)

    if parsed.list_models is not None:
        write_diagnostics_to_stderr(startup_diagnostics)
        search_pattern = parsed.list_models if isinstance(parsed.list_models, str) else None
        await list_models(model_runtime, search_pattern, _timeout_cancel(15_000))
        raise SystemExit(0)

    # Read piped stdin content (if any) - skip for RPC mode which uses stdin for JSON-RPC
    stdin_content: str | None = None
    if app_mode != "rpc":
        stdin_content = await _read_piped_stdin(stdin)
        if stdin_content is not None and app_mode == "interactive":
            app_mode = "print"
    time("readPipedStdin")

    initial = await _prepare_initial_message(parsed, stdin_content)
    time("prepareInitialMessage")
    await init_theme(settings_manager.get_theme(), app_mode == "interactive")
    time("initTheme")

    # pi shows deprecation warnings from runMigrations here in interactive
    # mode; migrations.ts is not ported (see module docstring).

    time("resolveModelScope")
    if app_mode != "interactive" or has_runtime_errors:
        write_diagnostics_to_stderr(startup_diagnostics)
    if has_runtime_errors:
        if any("Failed to load extension" in diagnostic.message for diagnostic in runtime.diagnostics):
            write_stderr(yellow(EXTENSION_LOAD_FAILURE_HINT) + "\n")
        raise SystemExit(1)
    time("createAgentSession")

    if app_mode != "interactive" and session.model is None:
        write_stderr(red(format_no_models_available_message()) + "\n")
        raise SystemExit(1)

    startup_benchmark = _is_truthy_env_flag(os.environ.get("PIDREI_STARTUP_BENCHMARK"))
    if startup_benchmark and app_mode != "interactive":
        write_stderr(red("Error: PIDREI_STARTUP_BENCHMARK only supports interactive mode") + "\n")
        raise SystemExit(1)

    # RPC refreshes catalogs here in the background; interactive mode starts
    # its refresh after TUI initialization.
    if not offline_mode and app_mode == "rpc":

        async def _background_refresh() -> None:
            try:
                await model_runtime.refresh(ModelsRefreshOptions(cancel=_timeout_cancel(15_000)))
            except Exception:
                pass

        tonio.spawn.without_tracking(_background_refresh())

    if app_mode == "rpc":
        print_timings()
        await run_rpc_mode(runtime, stdin=stdin, signal_dispatcher=signal_dispatcher)
    elif app_mode == "interactive":
        # Permanent by tonio's design (its author ruled unstarted coroutines
        # unreachable for cleanup — do not wait for an upstream fix):
        # tonio abandons coroutines by design in several places — `select`
        # never starts the losing competitors' wrappers, `Scope` teardown and
        # `time.timeout` drop what they cancel — and CPython's finalizer then
        # prints `RuntimeWarning: coroutine '<any name>' was never awaited` to
        # stderr, which lands inside the TUI frame. The names are arbitrary
        # (they include the abandoned user coroutine and tonio internals like
        # `select.<locals>.wrapper`), so the filter covers the
        # whole message family, unconditionally: an escape hatch for the
        # boot-smoke tests was tried and reverted — the by-design noise fired
        # during Ctrl-C teardown on a slow runner and flaked the suite. Only
        # here: print/rpc keep warning, and the unit suite never enters this
        # branch.
        warnings.filterwarnings(
            "ignore",
            message=r"coroutine '.*' was never awaited",
            category=RuntimeWarning,
        )

        # lazy: core <-> modes import cycle (see modes/__init__.py)
        from .modes import InteractiveMode

        interactive_mode = InteractiveMode(
            runtime,
            {
                # migrations.ts is not ported, so there are never migrated
                # providers to announce.
                "startupDiagnostics": startup_diagnostics,
                # A fallback to another model is already in startupDiagnostics.
                "modelFallbackMessage": runtime.model_fallback_message if session.model is None else None,
                "autoTrustOnReloadCwd": auto_trust_on_reload_cwd,
                "initialMessage": initial.initial_message,
                "initialImages": initial.initial_images,
                "initialMessages": parsed.messages,
                "verbose": parsed.verbose,
                "tuiMode": parsed.tui_mode,
                "initialThemeSetting": parsed.use_theme,
                "programResumeToken": program_resume_token,
                "programResumeFlags": parsed.resume_flags,
            },
            signal_dispatcher=signal_dispatcher,
        )
        if startup_benchmark:
            await interactive_mode.init()
            time("interactiveMode.init")
            # Give the TUI's stdin handler a brief chance to consume terminal
            # query replies (Kitty keyboard protocol, device attributes, cell
            # size) before restoring the terminal.
            await tonio.time.sleep(0.15)
            await interactive_mode.stop()
            await runtime.dispose()
            stop_theme_watcher()
            print_timings()
            return

        print_timings()
        await interactive_mode.run()
    else:
        print_timings()
        exit_code = await run_print_mode(
            runtime,
            PrintModeOptions(
                mode=_to_print_output_mode(app_mode),
                messages=parsed.messages,
                initial_message=initial.initial_message,
                initial_images=initial.initial_images,
            ),
            signal_dispatcher=signal_dispatcher,
        )
        stop_theme_watcher()
        restore_stdout()
        if exit_code != 0:
            raise SystemExit(exit_code)
        return
