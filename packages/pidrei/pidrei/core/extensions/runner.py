"""Mirror of pi coding-agent src/core/extensions/runner.ts.

Executes extension handlers and owns the hook bus AgentSession emits into.
"""

import copy
import dataclasses
import threading
import traceback
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import tonio.colored as tonio

from pidrei.core.diagnostics import ResourceDiagnostic
from pidrei_agent.types import AgentToolCallOutcome, AgentToolResult
from pidrei_ai.types import TextContent, ToolCall
from pidrei_ai.utils.transcript import get_current_system_message
from pidrei_tui.tui import call_sync

from ..nested_tool_calls import ExecuteToolOptions, NestedCallScope
from ..output_guard import write_stderr
from ..system_prompt import BuildSystemPromptOptions, build_system_prompt, normalize_build_system_prompt_options
from .types import (
    BoundaryContextPreview,
    Extension,
    ExtensionError,
    ExtensionFlag,
    ExtensionRuntime,
    ExtensionShortcut,
    LoadExtensionsResult,
    MarkdownTransformerRegistration,
    RegisteredTool,
    ResolvedCommand,
    ToolRenderers,
)


# Extension shortcuts compete with canonical keybinding ids from keybindings.json.
# Only editor-global shortcuts are reserved here; picker-specific bindings are not.
RESERVED_KEYBINDINGS_FOR_EXTENSION_CONFLICTS = (
    "app.interrupt",
    "app.clear",
    "app.exit",
    "app.suspend",
    "app.thinking.cycle",
    "app.model.cycleForward",
    "app.model.cycleBackward",
    "app.model.select",
    "app.tools.expand",
    "app.thinking.toggle",
    "app.editor.external",
    "app.message.copy",
    "app.message.followUp",
    "tui.input.submit",
    "tui.select.confirm",
    "tui.select.cancel",
    "tui.input.copy",
    "tui.editor.deleteToLineEnd",
)


def _build_builtin_keybindings(resolved_keybindings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    builtin: dict[str, dict[str, Any]] = {}
    for keybinding, keys in resolved_keybindings.items():
        if keys is None:
            continue
        key_list = keys if isinstance(keys, list) else [keys]
        restrict_override = keybinding in RESERVED_KEYBINDINGS_FOR_EXTENSION_CONFLICTS
        for key in key_list:
            normalized_key = key.lower()
            # When several actions bind the same key the reserved one wins, so
            # extensions stay blocked regardless of iteration order.
            existing = builtin.get(normalized_key)
            if existing is not None and existing["restrict_override"] and not restrict_override:
                continue
            builtin[normalized_key] = {"keybinding": keybinding, "restrict_override": restrict_override}
    return builtin


_STALE_MESSAGE_DEFAULT = (
    "This extension ctx is stale after session replacement or reload. Do not use a captured pi or command "
    "ctx after ctx.newSession(), ctx.fork(), ctx.switchSession(), or ctx.reload(). For newSession, fork, and "
    "switchSession, move post-replacement work into withSession and use the ctx passed to withSession. For "
    "reload, do not use the old ctx after await ctx.reload()."
)

_SESSION_BEFORE_EVENT_TYPES = (
    "session_before_switch",
    "session_before_fork",
    "session_before_compact",
    "session_before_tree",
)


@dataclass(slots=True)
class BoundaryDispatchResult:
    entries: list[dict[str, Any]]
    # pi: `continue` (a Python keyword).
    continue_: bool
    context: BoundaryContextPreview
    valid: bool


def _snapshot_event_handlers(extensions: list[Extension], event: str) -> list[tuple[Extension, list[Any]]]:
    """Every extension's handlers for `event`, copied before dispatch starts, so a handler
    added or removed mid-dispatch does not affect the dispatch in progress."""
    return [(ext, list(ext.handlers.get(event, ()))) for ext in extensions]


def _markdown_transformer_for(registration: MarkdownTransformerRegistration) -> Callable[[str, dict], str]:
    """The registration's transformer, leaving Markdown of the surfaces it did not register unchanged."""
    transformer = registration.transformer
    message_types = registration.message_types

    def transform(markdown: str, context: dict) -> str:
        return transformer(markdown, context) if context["messageType"] in message_types else markdown

    return transform


def _same_messages(left: list[Any], right: list[Any]) -> bool:
    return len(left) == len(right) and all(message is right[index] for index, message in enumerate(left))


def _restore_system_messages(current: list[Any], visible: list[Any], returned: list[Any]) -> list[Any]:
    """Re-attach the prompt and tool state after a `context` handler. Handlers only see
    the conversation; the system messages belong to Pi. An unchanged conversation keeps
    every system message in place, so models with mid-conversation support keep their
    cached prefix. A changed one gets the replayed prompt sections and tool declarations
    as one leading system message, so pruning, windowing, or slicing from a compaction
    summary cannot drop them."""
    if _same_messages(returned, visible):
        return current
    head = get_current_system_message(current)
    return [head, *returned] if head is not None else returned


def _is_user_bash_event_result(value: Any) -> bool:
    """A user_bash result carries exactly one of `operations` (with a callable `exec`)
    or a complete `result` record."""
    if not isinstance(value, dict):
        return False
    operations = value.get("operations")
    result = value.get("result")
    if (operations is not None) == (result is not None):
        return False

    if operations is not None:
        return callable(getattr(operations, "exec", None))

    if not isinstance(result, dict):
        return False

    def is_number(item: Any) -> bool:
        return isinstance(item, (int, float)) and not isinstance(item, bool)

    return (
        isinstance(result.get("output"), str)
        and "exitCode" in result
        and (result["exitCode"] is None or is_number(result["exitCode"]))
        and isinstance(result.get("cancelled"), bool)
        and isinstance(result.get("truncated"), bool)
        and (result.get("fullOutputPath") is None or isinstance(result["fullOutputPath"], str))
        and (result.get("fullOutputError") is None or isinstance(result["fullOutputError"], str))
    )


async def _answer(value: Any) -> Any:
    return value


class _NoOpUIContext:
    """pi's noOpUIContext: UI surface used when no interactive UI is bound.

    `theme` is the global theme, as pi's is: `main` initialises it in every
    mode, so handlers can style strings without checking `has_ui`.
    """

    def select(self, *args: Any, **kwargs: Any) -> Any:
        return tonio.spawn(_answer(None))

    def confirm(self, *args: Any, **kwargs: Any) -> Any:
        return tonio.spawn(_answer(False))

    def input(self, *args: Any, **kwargs: Any) -> Any:
        return tonio.spawn(_answer(None))

    def apply(self, fn: Callable[[], Any]) -> Any:
        # No UI state to guard: run it (coroutines refused, as in the TUI).
        return call_sync(fn)

    def notify(self, *args: Any, **kwargs: Any) -> None:
        pass

    def on_terminal_input(self, *args: Any, **kwargs: Any) -> Callable[[], None]:
        return lambda: None

    def set_status(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_working_message(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_working_visible(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_working_indicator(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_hidden_thinking_label(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_widget(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_footer(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_header(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_title(self, *args: Any, **kwargs: Any) -> None:
        pass

    def write_terminal(self, *args: Any, **kwargs: Any) -> None:
        pass

    def custom(self, *args: Any, **kwargs: Any) -> Any:
        return tonio.spawn(_answer(None))

    def paste_to_editor(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_editor_text(self, *args: Any, **kwargs: Any) -> None:
        pass

    def get_editor_text(self) -> str:
        return ""

    def editor(self, *args: Any, **kwargs: Any) -> Any:
        return tonio.spawn(_answer(None))

    def add_autocomplete_provider(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_editor_component(self, *args: Any, **kwargs: Any) -> None:
        pass

    def get_editor_component(self) -> None:
        return None

    @property
    def theme(self) -> Any:
        # lazy: core <-> modes import cycle (see modes/__init__.py)
        from ...modes.interactive.theme import theme

        return theme

    async def get_all_themes(self) -> list[Any]:
        return []

    async def get_theme(self, name: Any = None) -> None:
        return None

    async def set_theme(self, _theme: Any) -> dict[str, Any]:
        return {"success": False, "error": "UI not available"}

    def get_tools_expanded(self) -> bool:
        return False

    def set_tools_expanded(self, *args: Any, **kwargs: Any) -> None:
        pass


_NO_OP_UI_CONTEXT = _NoOpUIContext()


class _UIPromptContext:
    """pi's wrapUIPromptContext: an interactive UI context whose blocking
    prompt calls emit ui_prompt_start/ui_prompt_end extension events. Every
    other attribute delegates to the wrapped context."""

    def __init__(self, runner: ExtensionRunner, ui: Any):
        self._runner = runner
        self._ui = ui

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ui, name)

    def select(self, title: Any = None, *args: Any, **kwargs: Any) -> Any:
        return self._runner._with_ui_prompt("select", title, lambda: self._ui.select(title, *args, **kwargs))

    def confirm(self, title: Any = None, *args: Any, **kwargs: Any) -> Any:
        return self._runner._with_ui_prompt("confirm", title, lambda: self._ui.confirm(title, *args, **kwargs))

    def input(self, title: Any = None, *args: Any, **kwargs: Any) -> Any:
        return self._runner._with_ui_prompt("input", title, lambda: self._ui.input(title, *args, **kwargs))

    def editor(self, title: Any = None, *args: Any, **kwargs: Any) -> Any:
        return self._runner._with_ui_prompt("editor", title, lambda: self._ui.editor(title, *args, **kwargs))

    def custom(self, *args: Any, **kwargs: Any) -> Any:
        return self._runner._with_ui_prompt("custom", None, lambda: self._ui.custom(*args, **kwargs))


@dataclass(slots=True)
class InputEventResult:
    action: str  # "continue" | "handled" | "transform"
    text: str | None = None
    images: list[Any] | None = None


@dataclass(slots=True)
class ResourcesDiscoverPaths:
    skill_paths: list[dict[str, str]]
    prompt_paths: list[dict[str, str]]
    theme_paths: list[dict[str, str]]


class _RunnerContext:
    """pi's createContext() result: values resolve at call time through the
    runner, and every access asserts the runner is not stale."""

    def __init__(self, runner: ExtensionRunner):
        self._runner = runner

    @property
    def ui(self) -> Any:
        self._runner._assert_active()
        return self._runner._ui_context

    @property
    def mode(self) -> str:
        self._runner._assert_active()
        return self._runner._mode

    @property
    def has_ui(self) -> bool:
        self._runner._assert_active()
        return self._runner.has_ui()

    @property
    def cwd(self) -> str:
        self._runner._assert_active()
        return self._runner._cwd

    @property
    def session_manager(self) -> Any:
        self._runner._assert_active()
        return self._runner._session_manager

    @property
    def model_registry(self) -> Any:
        self._runner._assert_active()
        return self._runner._model_registry

    @property
    def model(self) -> Any:
        self._runner._assert_active()
        return self._runner._get_model()

    @property
    def scoped_models(self) -> Any:
        self._runner._assert_active()
        return self._runner._get_scoped_models_fn()

    @property
    def thinking_level(self) -> Any:
        self._runner._assert_active()
        return self._runner._runtime.get_thinking_level()

    def is_idle(self) -> bool:
        self._runner._assert_active()
        return self._runner._is_idle_fn()

    def is_project_trusted(self) -> bool:
        self._runner._assert_active()
        return self._runner._is_project_trusted_fn()

    @property
    def signal(self) -> Any:
        self._runner._assert_active()
        return self._runner._get_signal_fn()

    def abort(self) -> None:
        self._runner._assert_active()
        self._runner._abort_fn()

    def has_pending_messages(self) -> bool:
        self._runner._assert_active()
        return self._runner._has_pending_messages_fn()

    def shutdown(self) -> None:
        self._runner._assert_active()
        self._runner._shutdown_handler()

    def get_context_usage(self) -> Any:
        self._runner._assert_active()
        return self._runner._get_context_usage_fn()

    def compact(self, options: Any = None) -> None:
        self._runner._assert_active()
        self._runner._compact_fn(options)

    def get_system_prompt(self) -> str:
        self._runner._assert_active()
        return self._runner._get_system_prompt_fn()


class _RunnerToolContext(_RunnerContext):
    """pi's `ExtensionToolContext`: the context passed to a tool's `execute()`
    in a session — the extension context plus `tools` and `execute_tool()` for
    running other tools through the same validation, hooks, and permission
    checks as model-issued calls.

    A tool wrapped with `wrap_tool_definition()` without a context factory,
    such as a built-in tool created with `create_bash_tool()` and run in a
    plain `Agent` or called directly, gets no context.
    """

    def __init__(self, runner: ExtensionRunner, tool_call_id: str, cancel: Any, scope: NestedCallScope):
        super().__init__(runner)
        self._tool_call_id = tool_call_id
        self._cancel = cancel
        self._scope = scope

    @property
    def tools(self) -> list[Any]:
        """Tools `execute_tool` can call."""
        self._runner._assert_active()
        return self._runner._get_callable_tools_fn()

    async def execute_tool(self, name: str, args: Any, options: ExecuteToolOptions | None = None) -> Any:
        """Run another tool. The call gets the id `<calling id>/<n>`, and the
        `tool_call`, `tool_result`, and `tool_execution_*` events carry
        `parentToolCallId`. It does not appear in the transcript; a bounded
        record of it is kept as `nested_calls` on the calling tool's result
        message.

        Never raises for tool failures: unknown tools, validation errors,
        blocked calls, and raised errors come back as `is_error=True`.
        """
        runner = self._runner
        runner._assert_active()
        execute_tool = runner._execute_tool_fn
        if execute_tool is None:
            return AgentToolCallOutcome(
                tool_call=ToolCall(id=f"{self._tool_call_id}/0", name=name, arguments={}),
                result=AgentToolResult(
                    content=[TextContent(text="Nested tool calls are not available in this context")], details={}
                ),
                is_error=True,
            )
        options = options if options is not None else ExecuteToolOptions()
        if options.cancel is None:
            options = dataclasses.replace(options, cancel=self._cancel)
        return await execute_tool(self._scope, name, args, options)


class _RunnerCommandContext(_RunnerContext):
    def __init__(self, runner: ExtensionRunner):
        super().__init__(runner)
        # (source, private copy) handed out by `get_system_prompt_options`.
        self._system_prompt_options_checkout: tuple[Any, BuildSystemPromptOptions] | None = None

    def get_system_prompt_options(self) -> Any:
        """The session's base prompt options, as a private copy for this command.

        pi hands out the live object, so a command's mutations take effect as it
        makes them. The published options are read from other tasks here, so the
        command gets a copy (the same one on every call) and its mutations are
        published when the handler returns (`publish_system_prompt_options`).
        Every call names the current model on it, as pi's getter does."""
        self._runner._assert_active()
        checkout = self._system_prompt_options_checkout
        if checkout is None:
            checkout = self._system_prompt_options_checkout = self._runner._check_out_system_prompt_options_fn()
        else:
            checkout[1].model = self._runner._check_out_system_prompt_options_fn()[1].model
        return checkout[1]

    def publish_system_prompt_options(self) -> None:
        """pidrei-only, called by whoever ran the handler once it returns: publish the
        copy the command received. Nothing happens if it never asked for one."""
        checkout = self._system_prompt_options_checkout
        if checkout is None:
            return
        self._system_prompt_options_checkout = None
        self._runner._publish_system_prompt_options_fn(*checkout)

    async def wait_for_idle(self) -> None:
        self._runner._assert_active()
        await self._runner._wait_for_idle_fn()

    async def new_session(self, options: Any = None) -> Any:
        self._runner._assert_active()
        return await self._runner._new_session_handler(options)

    async def fork(self, entry_id: str, options: Any = None) -> Any:
        self._runner._assert_active()
        return await self._runner._fork_handler(entry_id, options)

    async def navigate_tree(self, target_id: str, options: Any = None) -> Any:
        self._runner._assert_active()
        return await self._runner._navigate_tree_handler(target_id, options)

    async def switch_session(self, session_path: str, options: Any = None) -> Any:
        self._runner._assert_active()
        return await self._runner._switch_session_handler(session_path, options)

    async def reload(self) -> None:
        self._runner._assert_active()
        await self._runner._reload_handler()


async def _default_cancelled_result(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
    return {"cancelled": False}


async def _default_async_noop(*_args: Any, **_kwargs: Any) -> None:
    return None


async def emit_session_shutdown_event(extension_runner: ExtensionRunner, event: dict[str, Any]) -> bool:
    """Emit session_shutdown to extensions. Returns True if emitted."""
    if extension_runner.has_handlers("session_shutdown"):
        await extension_runner.emit(event)
        return True
    return False


async def emit_project_trust_event(
    extensions_result: LoadExtensionsResult, event: dict[str, Any], ctx: Any
) -> tuple[Any, list[ExtensionError]]:
    """First project_trust handler that returns yes/no wins; undecided falls through."""
    errors: list[ExtensionError] = []
    for ext, handlers in _snapshot_event_handlers(extensions_result.extensions, "project_trust"):
        for handler in handlers:
            try:
                handler_result = await handler(event, ctx)
                # Subscripting a result that is not a decision raises, so it is reported and
                # the next handler decides, as pi's `handlerResult.trusted` does on undefined.
                if handler_result["trusted"] == "undecided":
                    continue
                return handler_result, errors
            except Exception as error:
                errors.append(
                    ExtensionError(
                        extension_path=ext.path,
                        event=event.get("type", "project_trust"),
                        error=str(error),
                        stack=traceback.format_exc(),
                    )
                )
    return None, errors


class ExtensionRunner:
    """Executes extension handlers and manages their lifecycle."""

    def __init__(
        self,
        extensions: list[Extension],
        runtime: ExtensionRuntime,
        cwd: str,
        session_manager: Any,
        model_registry: Any,
    ):
        self._extensions = extensions
        self._runtime = runtime
        self._ui_context: Any = _NO_OP_UI_CONTEXT
        self._mode = "print"
        self._cwd = cwd
        self._session_manager = session_manager
        self._model_registry = model_registry
        self._error_listeners: list[Callable[[ExtensionError], None]] = []
        self._shortcut_diagnostics: list[ResourceDiagnostic] = []
        self._stale_message: str | None = None
        # pi's `if (!staleMessage) emitError(error)` is one step on its thread. Here a `pi.events`
        # handler reports on its own coroutine while `invalidate()` runs on the replacing one, so the
        # report checks and calls the listeners, and `invalidate()` sets `_stale_message`, under this
        # guard: once `invalidate()` returns, no report is running or can start. Held in sync code
        # only; listeners may take the UI state lock (lock order: this guard, then the state lock).
        # Reentrant: a host's error listener may dispose its session, which invalidates this runner.
        self._stale_guard = threading.RLock()
        # A handler still running when its session is replaced must not report into the replacement's UI.
        # Published after the listeners and the guard it uses: a handler on another coroutine may call it
        # at once.
        self._runtime.report_error = self._report_unless_stale
        # Prompts open and settle on any coroutine (a handler's, a key's): the
        # depth and the active prompt change under the guard.
        self._ui_prompt_guard = threading.Lock()
        self._ui_prompt_depth = 0
        self._active_ui_prompt: dict[str, Any] | None = None

        self._get_model: Callable[[], Any] = lambda: None
        self._get_scoped_models_fn: Callable[[], list] = list
        self._is_idle_fn: Callable[[], bool] = lambda: True
        self._is_project_trusted_fn: Callable[[], bool] = lambda: True
        self._get_signal_fn: Callable[[], Any] = lambda: None
        self._abort_fn: Callable[[], None] = lambda: None
        self._has_pending_messages_fn: Callable[[], bool] = lambda: False
        self._get_context_usage_fn: Callable[[], Any] = lambda: None
        self._compact_fn: Callable[..., None] = lambda options=None: None
        self._get_system_prompt_fn: Callable[[], str] = lambda: ""
        self._check_out_system_prompt_options_fn: Callable[[], tuple[Any, BuildSystemPromptOptions]] = lambda: (
            None,
            self._default_system_prompt_options(),
        )
        self._publish_system_prompt_options_fn: Callable[[Any, BuildSystemPromptOptions], None] = (
            lambda _source, _options: None
        )
        self._shutdown_handler: Callable[[], None] = lambda: None
        # Back `_RunnerToolContext.execute_tool()`/`.tools`. Without the first,
        # nested calls fail.
        self._execute_tool_fn: Callable[..., Awaitable[AgentToolCallOutcome]] | None = None
        self._get_callable_tools_fn: Callable[[], list[Any]] = list
        # Registered MCP servers already reported as unhandled.
        self._reported_mcp_servers: set[str] = set()
        self._reported_mcp_servers_guard = threading.Lock()

        self._wait_for_idle_fn = _default_async_noop
        self._new_session_handler = _default_cancelled_result
        self._fork_handler = _default_cancelled_result
        self._navigate_tree_handler = _default_cancelled_result
        self._switch_session_handler = _default_cancelled_result
        self._reload_handler = _default_async_noop

    # -- binding ---------------------------------------------------------------

    def bind_core(
        self, actions: dict[str, Any], context_actions: dict[str, Any], provider_actions: dict | None = None
    ) -> None:
        # Copy actions into the shared runtime (all extension APIs reference this)
        runtime = self._runtime
        runtime.send_message = actions["send_message"]
        runtime.send_user_message = actions["send_user_message"]
        runtime.append_entry = actions["append_entry"]
        runtime.append_usage = actions["append_usage"]
        runtime.set_session_name = actions["set_session_name"]
        runtime.get_session_name = actions["get_session_name"]
        runtime.set_label = actions["set_label"]
        runtime.get_active_tools = actions["get_active_tools"]
        runtime.get_all_tools = actions["get_all_tools"]
        runtime.get_settings = actions["get_settings"]
        runtime.set_active_tools = actions["set_active_tools"]
        runtime.update_active_tools = actions["update_active_tools"]
        runtime.register_tools = actions["register_tools"]
        runtime.get_commands = actions["get_commands"]
        runtime.set_model = actions["set_model"]
        runtime.get_thinking_level = actions["get_thinking_level"]
        runtime.set_thinking_level = actions["set_thinking_level"]
        runtime.create_context = self.create_context

        # Context actions (required)
        self._get_model = context_actions["get_model"]
        self._get_scoped_models_fn = context_actions["get_scoped_models"]
        self._is_idle_fn = context_actions["is_idle"]
        self._is_project_trusted_fn = context_actions["is_project_trusted"]
        self._get_signal_fn = context_actions["get_signal"]
        self._abort_fn = context_actions["abort"]
        self._has_pending_messages_fn = context_actions["has_pending_messages"]
        self._shutdown_handler = context_actions["shutdown"]
        self._get_context_usage_fn = context_actions["get_context_usage"]
        self._compact_fn = context_actions["compact"]
        self._get_system_prompt_fn = context_actions["get_system_prompt"]
        check_out_options = context_actions.get("check_out_system_prompt_options")
        if check_out_options is not None:
            self._check_out_system_prompt_options_fn = check_out_options
            self._publish_system_prompt_options_fn = context_actions["publish_system_prompt_options"]
        self._execute_tool_fn = context_actions.get("execute_tool")
        self._get_callable_tools_fn = context_actions.get("get_callable_tools") or list

        # Servers registered from now on reach the extension that connects them right away. Servers
        # registered during loading are read on session_start.
        def on_mcp_servers_change() -> None:
            # pi: `void this.emit(...)`; `emit` reports handler errors instead of raising.
            tonio.spawn.without_tracking(
                self.emit({"type": "mcp_servers_change", "servers": runtime.mcp_servers.list()})
            )
            self.report_unhandled_mcp_servers()

        runtime.mcp_servers.set_change_listener(on_mcp_servers_change)

        provider_actions = provider_actions or {}
        register_provider = provider_actions.get("register_provider")
        register_native_provider = provider_actions.get("register_native_provider")
        unregister_provider = provider_actions.get("unregister_provider")

        # Flush provider registrations queued during extension loading
        for registration in runtime.pending_provider_registrations:
            try:
                if register_provider is not None:
                    register_provider(registration["name"], registration["config"])
                else:
                    self._model_registry.register_provider(registration["name"], registration["config"])
            except Exception as error:
                self.emit_error(
                    ExtensionError(
                        extension_path=registration.get("extension_path", "<unknown>"),
                        event="register_provider",
                        error=str(error),
                        stack=traceback.format_exc(),
                    )
                )
        runtime.pending_provider_registrations = []
        for registration in runtime.pending_native_provider_registrations:
            try:
                if register_native_provider is not None:
                    register_native_provider(registration["provider"])
                else:
                    self._model_registry.register_provider(registration["provider"])
            except Exception as error:
                self.emit_error(
                    ExtensionError(
                        extension_path=registration.get("extension_path", "<unknown>"),
                        event="register_provider",
                        error=str(error),
                        stack=traceback.format_exc(),
                    )
                )
        runtime.pending_native_provider_registrations = []
        register_virtual_model = provider_actions.get("register_virtual_model")
        unregister_virtual_model = provider_actions.get("unregister_virtual_model")

        def runtime_register_virtual_model(definition: Any, _extension_path: str = "<unknown>") -> None:
            if register_virtual_model is not None:
                register_virtual_model(definition)
                return
            self._model_registry.register_virtual_model(definition)

        for registration in runtime.pending_virtual_model_registrations:
            try:
                runtime_register_virtual_model(registration["definition"])
            except Exception as error:
                self.emit_error(
                    ExtensionError(
                        extension_path=registration.get("extension_path", "<unknown>"),
                        event="register_virtual_model",
                        error=str(error),
                        stack=traceback.format_exc(),
                    )
                )
        runtime.pending_virtual_model_registrations = []

        # From this point on, provider registration/unregistration takes effect
        # immediately without requiring a /reload.
        def runtime_register_provider(name: str, config: Any, _extension_path: str = "<unknown>") -> None:
            if register_provider is not None:
                register_provider(name, config)
                return
            self._model_registry.register_provider(name, config)

        def runtime_register_native_provider(provider: Any, _extension_path: str = "<unknown>") -> None:
            if register_native_provider is not None:
                register_native_provider(provider)
                return
            self._model_registry.register_provider(provider)

        def runtime_unregister_provider(name: str, _extension_path: str = "<unknown>") -> None:
            if unregister_provider is not None:
                unregister_provider(name)
                return
            self._model_registry.unregister_provider(name)

        def runtime_unregister_virtual_model(provider: str, model_id: str) -> None:
            if unregister_virtual_model is not None:
                unregister_virtual_model(provider, model_id)
                return
            self._model_registry.unregister_virtual_model(provider, model_id)

        runtime.register_provider = runtime_register_provider
        runtime.register_native_provider = runtime_register_native_provider
        runtime.unregister_provider = runtime_unregister_provider
        runtime.register_virtual_model = runtime_register_virtual_model
        runtime.unregister_virtual_model = runtime_unregister_virtual_model

    def bind_command_context(self, actions: dict[str, Any] | None = None) -> None:
        if actions:
            self._wait_for_idle_fn = actions["wait_for_idle"]
            self._new_session_handler = actions["new_session"]
            self._fork_handler = actions["fork"]
            self._navigate_tree_handler = actions["navigate_tree"]
            self._switch_session_handler = actions["switch_session"]
            self._reload_handler = actions["reload"]
            return

        self._wait_for_idle_fn = _default_async_noop
        self._new_session_handler = _default_cancelled_result
        self._fork_handler = _default_cancelled_result
        self._navigate_tree_handler = _default_cancelled_result
        self._switch_session_handler = _default_cancelled_result
        self._reload_handler = _default_async_noop

    def set_ui_context(self, ui_context: Any = None, mode: str = "print") -> None:
        self._ui_context = _UIPromptContext(self, ui_context) if ui_context is not None else _NO_OP_UI_CONTEXT
        self._mode = mode

    def _with_ui_prompt(self, kind: str, title: str | None, run: Callable[[], Any]) -> Any:
        """pi's withUIPrompt: the prompt opens (and mounts, through `run`) at
        call time; returns the spawn handle of the wait for its answer, after
        which the prompt ends (spec/ui-island.md, `ctx.ui`)."""
        with self._ui_prompt_guard:
            outer_prompt = self._ui_prompt_depth == 0
            self._ui_prompt_depth += 1
            if outer_prompt:
                self._active_ui_prompt = {"kind": kind, "title": title}
                self._emit_ui_prompt_event(
                    {
                        "type": "ui_prompt_start",
                        "reason": "ui_prompt",
                        "kind": kind,
                        **({"title": title} if title else {}),
                    }
                )

        def finish() -> None:
            with self._ui_prompt_guard:
                self._ui_prompt_depth -= 1
                if self._ui_prompt_depth > 0:
                    return
                self._ui_prompt_depth = 0

                prompt = self._active_ui_prompt or {"kind": kind, "title": title}
                self._active_ui_prompt = None
                self._emit_ui_prompt_event(
                    {
                        "type": "ui_prompt_end",
                        "reason": "ui_prompt",
                        "kind": prompt["kind"],
                        **({"title": prompt["title"]} if prompt.get("title") else {}),
                    }
                )

        try:
            answer = run()
        except BaseException:
            finish()
            raise

        async def wait() -> Any:
            try:
                return await answer
            finally:
                finish()

        return tonio.spawn(wait())

    def _emit_ui_prompt_event(self, event: dict[str, Any]) -> None:
        # pi queueMicrotask's the emit so a prompt call never awaits its own
        # listeners; the spawned task is the same fire-and-forget.
        tonio.spawn.without_tracking(self.emit(event))

    def get_ui_context(self) -> Any:
        return self._ui_context

    def has_ui(self) -> bool:
        return self._ui_context is not _NO_OP_UI_CONTEXT

    # -- registry access ---------------------------------------------------------

    def get_extension_paths(self) -> list[str]:
        return [ext.path for ext in self._extensions]

    def get_all_registered_tools(self) -> list[RegisteredTool]:
        """All registered tools from all extensions (first registration per name wins)."""
        tools_by_name: dict[str, RegisteredTool] = {}
        for ext in self._extensions:
            for tool in ext.tools.values():
                if tool.definition.name not in tools_by_name:
                    tools_by_name[tool.definition.name] = tool
        return list(tools_by_name.values())

    def get_tool_definition(self, tool_name: str) -> Any:
        for ext in self._extensions:
            tool = ext.tools.get(tool_name)
            if tool is not None:
                return tool.definition
        return None

    def get_flags(self) -> dict[str, ExtensionFlag]:
        all_flags: dict[str, ExtensionFlag] = {}
        for ext in self._extensions:
            for name, flag in ext.flags.items():
                if name not in all_flags:
                    all_flags[name] = flag
        return all_flags

    def set_flag_value(self, name: str, value: Any) -> None:
        self._runtime.flag_values[name] = value

    def get_flag_values(self) -> dict[str, Any]:
        return dict(self._runtime.flag_values)

    def get_shortcuts(self, resolved_keybindings: dict[str, Any]) -> dict[str, ExtensionShortcut]:
        """Extension shortcuts, minus the ones a reserved built-in owns.

        Reserved keys are refused outright; every other collision is allowed
        with a warning and last-registered wins.
        """
        self._shortcut_diagnostics = []
        builtin_keybindings = _build_builtin_keybindings(resolved_keybindings)
        extension_shortcuts: dict[str, ExtensionShortcut] = {}

        def add_diagnostic(message: str, extension_path: str) -> None:
            self._shortcut_diagnostics.append(ResourceDiagnostic(type="warning", message=message, path=extension_path))
            if not self.has_ui():
                write_stderr(f"{message}\n")

        for ext in self._extensions:
            for key, shortcut in ext.shortcuts.items():
                normalized_key = key.lower()

                builtin = builtin_keybindings.get(normalized_key)
                if builtin is not None and builtin["restrict_override"]:
                    add_diagnostic(
                        f"Extension shortcut '{key}' from {shortcut.extension_path} conflicts with "
                        "built-in shortcut. Skipping.",
                        shortcut.extension_path,
                    )
                    continue

                if builtin is not None and not builtin["restrict_override"]:
                    add_diagnostic(
                        f"Extension shortcut conflict: '{key}' is built-in shortcut for "
                        f"{builtin['keybinding']} and {shortcut.extension_path}. Using {shortcut.extension_path}.",
                        shortcut.extension_path,
                    )

                existing = extension_shortcuts.get(normalized_key)
                if existing is not None:
                    add_diagnostic(
                        f"Extension shortcut conflict: '{key}' registered by both {existing.extension_path} "
                        f"and {shortcut.extension_path}. Using {shortcut.extension_path}.",
                        shortcut.extension_path,
                    )
                extension_shortcuts[normalized_key] = shortcut

        return extension_shortcuts

    def get_shortcut_diagnostics(self) -> list[ResourceDiagnostic]:
        return self._shortcut_diagnostics

    def get_model_registry(self) -> Any:
        return self._model_registry

    def _resolve_registered_commands(self) -> list[ResolvedCommand]:
        commands: list[Any] = []
        counts: dict[str, int] = {}

        for ext in self._extensions:
            for command in ext.commands.values():
                commands.append(command)
                counts[command.name] = counts.get(command.name, 0) + 1

        seen: dict[str, int] = {}
        taken_invocation_names: set[str] = set()
        resolved: list[ResolvedCommand] = []

        for command in commands:
            occurrence = seen.get(command.name, 0) + 1
            seen[command.name] = occurrence

            invocation_name = f"{command.name}:{occurrence}" if counts.get(command.name, 0) > 1 else command.name

            if invocation_name in taken_invocation_names:
                suffix = occurrence
                while True:
                    suffix += 1
                    invocation_name = f"{command.name}:{suffix}"
                    if invocation_name not in taken_invocation_names:
                        break

            taken_invocation_names.add(invocation_name)
            resolved.append(
                ResolvedCommand(
                    name=command.name,
                    handler=command.handler,
                    description=command.description,
                    source_info=command.source_info,
                    get_argument_completions=command.get_argument_completions,
                    invocation_name=invocation_name,
                )
            )
        return resolved

    def get_registered_commands(self) -> list[ResolvedCommand]:
        return self._resolve_registered_commands()

    def get_command(self, name: str) -> ResolvedCommand | None:
        return next(
            (command for command in self._resolve_registered_commands() if command.invocation_name == name), None
        )

    def shutdown(self) -> None:
        """Request a graceful shutdown. Called by extension tools and handlers."""
        self._shutdown_handler()

    def get_active_tools(self) -> list[str]:
        self._assert_active()
        return self._runtime.get_active_tools()

    # -- staleness / errors --------------------------------------------------------

    def invalidate(self, message: str = _STALE_MESSAGE_DEFAULT) -> None:
        with self._stale_guard:
            if self._stale_message:
                return
            self._stale_message = message
        self._runtime.invalidate(message)

    def _default_system_prompt_options(self) -> BuildSystemPromptOptions:
        return normalize_build_system_prompt_options(BuildSystemPromptOptions(cwd=self._cwd))

    def _assert_active(self) -> None:
        if self._stale_message:
            raise Exception(self._stale_message)

    def on_error(self, listener: Callable[[ExtensionError], None]) -> Callable[[], None]:
        self._error_listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self._error_listeners:
                self._error_listeners.remove(listener)

        return unsubscribe

    def emit_error(self, error: ExtensionError) -> None:
        for listener in list(self._error_listeners):
            listener(error)

    def _report_unless_stale(self, error: ExtensionError) -> None:
        """`runtime.report_error`: a `pi.events` handler's error, dropped once this runner is invalidated."""
        with self._stale_guard:
            if not self._stale_message:
                self.emit_error(error)

    def has_handlers(self, event_type: str) -> bool:
        return any(ext.handlers.get(event_type) for ext in self._extensions)

    def report_unhandled_mcp_servers(self) -> None:
        """Report registered MCP servers when no extension handles
        `mcp_servers_change`, which means nothing connects them (for example
        when another MCP extension replaced the built-in one)."""
        if self.has_handlers("mcp_servers_change"):
            return
        for server in self._runtime.mcp_servers.list():
            with self._reported_mcp_servers_guard:
                if server.name in self._reported_mcp_servers:
                    continue
                self._reported_mcp_servers.add(server.name)
            self.emit_error(
                ExtensionError(
                    extension_path=server.extension_path,
                    event="register_mcp_server",
                    error=(
                        f'MCP server "{server.name}" is registered, but no loaded extension connects MCP servers; '
                        "another extension may have replaced the built-in MCP support"
                    ),
                )
            )

    def get_message_renderer(self, custom_type: str) -> Any:
        for ext in self._extensions:
            renderer = ext.message_renderers.get(custom_type)
            if renderer is not None:
                return renderer
        return None

    def get_markdown_transformers(self) -> list[Callable[[str, dict], str]]:
        """Markdown transformers in extension load order; each one leaves Markdown of unregistered surfaces
        unchanged."""
        transformers: list[Callable[[str, dict], str]] = []
        for ext in self._extensions:
            registration = ext.markdown_transformer
            if registration is None:
                continue
            transformers.append(_markdown_transformer_for(registration))
        return transformers

    def resolve_tool_renderers(self, tool_name: str, base: Callable[[], Any]) -> ToolRenderers | Any | None:
        """Renderers of calls to `tool_name`: extension resolvers in load order, then `base`."""
        resolvers = [resolver for ext in self._extensions for resolver in ext.tool_renderers]

        def resolve(index: int) -> Any:
            if index < len(resolvers):
                return resolvers[index](tool_name, lambda: resolve(index + 1))
            return base()

        return resolve(0)

    def get_entry_renderer(self, custom_type: str) -> Any:
        for ext in self._extensions:
            renderer = ext.entry_renderers.get(custom_type)
            if renderer is not None:
                return renderer
        return None

    # -- contexts --------------------------------------------------------------

    def create_context(self) -> _RunnerContext:
        return _RunnerContext(self)

    def create_tool_context(self, tool_call_id: str, cancel: Any, scope: NestedCallScope) -> _RunnerToolContext:
        """Create the context for executing the tool call `tool_call_id`: the
        extension context plus `tools` and `execute_tool()`. `cancel` is the
        default cancel token of nested calls; `scope` carries where they are
        recorded (see `nested_tool_calls.py`)."""
        return _RunnerToolContext(self, tool_call_id, cancel, scope)

    def create_command_context(self) -> _RunnerCommandContext:
        return _RunnerCommandContext(self)

    # -- emits -----------------------------------------------------------------

    async def emit(self, event: dict[str, Any]) -> Any:
        # Built on the first handler only: `message_update` fires per token and
        # in the common case nobody listens.
        ctx: _RunnerContext | None = None
        result: Any = None
        is_session_before = event.get("type") in _SESSION_BEFORE_EVENT_TYPES

        for ext, handlers in _snapshot_event_handlers(self._extensions, event.get("type")):
            if not handlers:
                continue
            if ctx is None:
                ctx = self.create_context()

            for handler in handlers:
                try:
                    handler_result = await handler(event, ctx)

                    if is_session_before and handler_result:
                        result = handler_result
                        if isinstance(result, dict) and result.get("cancel"):
                            return result
                except Exception as error:
                    self.emit_error(
                        ExtensionError(
                            extension_path=ext.path,
                            event=event.get("type"),
                            error=str(error),
                            stack=traceback.format_exc(),
                        )
                    )

        return result

    async def emit_boundary(
        self,
        base_event: dict[str, Any],
        build_context: Callable[[list[dict[str, Any]]], Awaitable[BoundaryContextPreview]],
    ) -> BoundaryDispatchResult:
        """Dispatch a boundary event (`turn_end` / `agent_before_settle`).

        Each handler sees the drafts and continuation chosen so far plus the
        context those drafts would produce; the context is rebuilt after every
        handler. Drafts that fail to build discard the whole result."""
        ctx = self.create_context()
        entries: list[dict[str, Any]] = []
        should_continue = False
        context = await build_context(entries)
        valid = True

        for ext, handlers in _snapshot_event_handlers(self._extensions, base_event["type"]):
            for handler in handlers:
                event = {**base_event, "entries": entries, "continue": should_continue, "context": context}
                try:
                    handler_result = await handler(event, ctx)
                    if isinstance(handler_result, dict):
                        if handler_result.get("entries") is not None:
                            entries = handler_result["entries"]
                        if handler_result.get("continue") is not None:
                            should_continue = handler_result["continue"]
                except Exception as error:
                    self.emit_error(
                        ExtensionError(
                            extension_path=ext.path,
                            event=base_event["type"],
                            error=str(error),
                            stack=traceback.format_exc(),
                        )
                    )

                try:
                    context = await build_context(entries)
                    valid = True
                except Exception as error:
                    valid = False
                    self.emit_error(
                        ExtensionError(
                            extension_path=ext.path,
                            event=base_event["type"],
                            error=f"Invalid boundary entries: {error}",
                            stack=traceback.format_exc(),
                        )
                    )

        if valid:
            return BoundaryDispatchResult(entries=entries, continue_=should_continue, context=context, valid=True)
        return BoundaryDispatchResult(entries=[], continue_=False, context=context, valid=False)

    async def emit_cache_warming_decision(self, event: dict[str, Any]) -> str:
        """Returns the event's own action unless a handler overrides it; the last override wins."""
        ctx = self.create_context()
        action = event["action"]

        for ext, handlers in _snapshot_event_handlers(self._extensions, event["type"]):
            for handler in handlers:
                try:
                    result = await handler(event, ctx)
                    if isinstance(result, dict) and result.get("action") is not None:
                        action = result["action"]
                except Exception as error:
                    self.emit_error(
                        ExtensionError(
                            extension_path=ext.path,
                            event=event["type"],
                            error=str(error),
                            stack=traceback.format_exc(),
                        )
                    )

        return action

    async def emit_message_end(self, event: dict[str, Any]) -> Any:
        ctx = self.create_context()
        current_message = event.get("message")
        modified = False

        for ext, handlers in _snapshot_event_handlers(self._extensions, "message_end"):
            for handler in handlers:
                try:
                    current_event = {**event, "message": current_message}
                    handler_result = await handler(current_event, ctx)
                    replacement = handler_result.get("message") if isinstance(handler_result, dict) else None
                    if replacement is None:
                        continue

                    if getattr(replacement, "role", None) != getattr(current_message, "role", None):
                        self.emit_error(
                            ExtensionError(
                                extension_path=ext.path,
                                event="message_end",
                                error="message_end handlers must return a message with the same role",
                            )
                        )
                        continue

                    current_message = replacement
                    modified = True
                except Exception as error:
                    self.emit_error(
                        ExtensionError(
                            extension_path=ext.path,
                            event="message_end",
                            error=str(error),
                            stack=traceback.format_exc(),
                        )
                    )

        return current_message if modified else None

    async def emit_tool_result(self, event: dict[str, Any]) -> dict[str, Any] | None:
        ctx = self.create_context()
        current_event = dict(event)
        modified = False

        for ext, handlers in _snapshot_event_handlers(self._extensions, "tool_result"):
            for handler in handlers:
                try:
                    handler_result = await handler(current_event, ctx)
                    if not isinstance(handler_result, dict):
                        continue

                    if "content" in handler_result:
                        current_event["content"] = handler_result["content"]
                        # Structured content that is not replaced along with the content may no longer match it.
                        if "structuredContent" not in handler_result:
                            current_event.pop("structuredContent", None)
                        modified = True
                    for key in ("details", "structuredContent", "isError", "usage"):
                        if key in handler_result:
                            current_event[key] = handler_result[key]
                            modified = True
                except Exception as error:
                    self.emit_error(
                        ExtensionError(
                            extension_path=ext.path,
                            event="tool_result",
                            error=str(error),
                            stack=traceback.format_exc(),
                        )
                    )

        if not modified:
            return None

        return {
            "content": current_event.get("content"),
            "details": current_event.get("details"),
            "structuredContent": current_event.get("structuredContent"),
            "isError": current_event.get("isError"),
            "usage": current_event.get("usage"),
        }

    async def emit_tool_call(self, event: dict[str, Any]) -> dict[str, Any] | None:
        ctx = self.create_context()
        result: dict[str, Any] | None = None

        for _ext, handlers in _snapshot_event_handlers(self._extensions, "tool_call"):
            for handler in handlers:
                # Intentionally no try/except: tool_call handler errors block execution
                # (AgentSession wraps them; mirrors pi).
                handler_result = await handler(event, ctx)

                if handler_result:
                    result = handler_result
                    if result.get("block"):
                        return result

        return result

    async def emit_user_bash(self, event: dict[str, Any]) -> Any:
        ctx = self.create_context()

        for ext, handlers in _snapshot_event_handlers(self._extensions, "user_bash"):
            for handler in handlers:
                try:
                    handler_result = await handler(event, ctx)
                    if handler_result is None:
                        continue
                    if not _is_user_bash_event_result(handler_result):
                        raise Exception(
                            "Invalid user_bash handler result: return None for local execution or exactly one "
                            'valid {"operations"} or {"result"} dict'
                        )
                    return handler_result
                except Exception as error:
                    self.emit_error(
                        ExtensionError(
                            extension_path=ext.path,
                            event="user_bash",
                            error=str(error),
                            stack=traceback.format_exc(),
                        )
                    )
                    raise

        return None

    async def emit_context(self, messages: list[Any]) -> list[Any]:
        """Run the request-time transforms in two phases. `context` handlers see the
        conversation only and Pi restores the prompt and tool state after each;
        `context_with_system` handlers then see the full transcript and their output
        is used as returned."""
        ctx = self.create_context()
        # pi structuredClones here; only pay for the deep copy when a handler exists.
        if not self.has_handlers("context") and not self.has_handlers("context_with_system"):
            return messages
        current_messages = copy.deepcopy(messages)

        for ext, handlers in _snapshot_event_handlers(self._extensions, "context"):
            for handler in handlers:
                try:
                    visible_messages = [message for message in current_messages if message.role != "system"]
                    visible_snapshot = list(visible_messages)
                    event = {"type": "context", "messages": visible_messages}
                    handler_result = await handler(event, ctx)

                    # Handlers may return a new list or edit event["messages"] in place.
                    returned = handler_result.get("messages") if isinstance(handler_result, dict) else None
                    if returned is None and not _same_messages(visible_messages, visible_snapshot):
                        returned = visible_messages
                    if returned is None:
                        continue
                    current_messages = _restore_system_messages(current_messages, visible_snapshot, returned)
                except Exception as error:
                    self.emit_error(
                        ExtensionError(
                            extension_path=ext.path,
                            event="context",
                            error=str(error),
                            stack=traceback.format_exc(),
                        )
                    )

        for ext, handlers in _snapshot_event_handlers(self._extensions, "context_with_system"):
            for handler in handlers:
                try:
                    had_leading_system_message = bool(current_messages) and current_messages[0].role == "system"
                    event = {"type": "context_with_system", "messages": current_messages}
                    handler_result = await handler(event, ctx)
                    returned = handler_result.get("messages") if isinstance(handler_result, dict) else None
                    if returned is not None:
                        current_messages = returned
                    # Providers read the prompt and initial tools from the leading system message.
                    # Losing it is never intended; report it but honor the handler's output.
                    if had_leading_system_message and (not current_messages or current_messages[0].role != "system"):
                        self.emit_error(
                            ExtensionError(
                                extension_path=ext.path,
                                event="context_with_system",
                                error=(
                                    "Handler removed the leading system message; the request has no prompt "
                                    "or initial tool declarations. Keep it at index 0 or replace a dropped "
                                    "prefix with get_current_system_message()."
                                ),
                            )
                        )
                except Exception as error:
                    self.emit_error(
                        ExtensionError(
                            extension_path=ext.path,
                            event="context_with_system",
                            error=str(error),
                            stack=traceback.format_exc(),
                        )
                    )

        return current_messages

    async def emit_before_provider_request(self, payload: Any) -> Any:
        ctx = self.create_context()
        current_payload = payload

        for ext, handlers in _snapshot_event_handlers(self._extensions, "before_provider_request"):
            for handler in handlers:
                try:
                    event = {"type": "before_provider_request", "payload": current_payload}
                    handler_result = await handler(event, ctx)
                    if handler_result is not None:
                        current_payload = handler_result
                except Exception as error:
                    self.emit_error(
                        ExtensionError(
                            extension_path=ext.path,
                            event="before_provider_request",
                            error=str(error),
                            stack=traceback.format_exc(),
                        )
                    )

        return current_payload

    async def emit_before_provider_headers(self, headers: dict[str, Any]) -> dict[str, Any]:
        ctx = self.create_context()

        for ext, handlers in _snapshot_event_handlers(self._extensions, "before_provider_headers"):
            for handler in handlers:
                try:
                    # Handlers mutate `headers` in place; the return value is ignored.
                    event = {"type": "before_provider_headers", "headers": headers}
                    await handler(event, ctx)
                except Exception as error:
                    self.emit_error(
                        ExtensionError(
                            extension_path=ext.path,
                            event="before_provider_headers",
                            error=str(error),
                            stack=traceback.format_exc(),
                        )
                    )

        return headers

    async def emit_before_agent_start(
        self,
        trigger: dict[str, Any],
        system_prompt_options: BuildSystemPromptOptions,
    ) -> dict[str, Any]:
        """Combined result from all before_agent_start handlers: `messages` and the
        (mutated) normalized `systemPromptOptions`. `trigger` is the message that
        starts the run, the event without its prompt fields: `messageType` "user"
        with `prompt` and `images`, or "custom" with `message`."""
        current_options = normalize_build_system_prompt_options(system_prompt_options)
        ctx = self.create_context()
        ctx.get_system_prompt = lambda: self._assert_active() or build_system_prompt(current_options)
        messages: list[Any] = []

        for ext, handlers in _snapshot_event_handlers(self._extensions, "before_agent_start"):
            for handler in handlers:
                try:
                    # pi exposes `systemPrompt` as a getter over the live options; the dict
                    # event renders it when the handler is called, so it reflects every
                    # earlier handler's changes.
                    event = {
                        **trigger,
                        "type": "before_agent_start",
                        "systemPrompt": build_system_prompt(current_options),
                        "systemPromptOptions": current_options,
                    }
                    handler_result = await handler(event, ctx)

                    if isinstance(handler_result, dict):
                        if handler_result.get("message") is not None:
                            messages.append(handler_result["message"])
                        if handler_result.get("systemPrompt") is not None:
                            current_options.force_system_prompt = handler_result["systemPrompt"]
                except Exception as error:
                    self.emit_error(
                        ExtensionError(
                            extension_path=ext.path,
                            event="before_agent_start",
                            error=str(error),
                            stack=traceback.format_exc(),
                        )
                    )

        return {"messages": messages, "systemPromptOptions": current_options}

    async def emit_resources_discover(self, cwd: str, reason: str) -> ResourcesDiscoverPaths:
        ctx = self.create_context()
        skill_paths: list[dict[str, str]] = []
        prompt_paths: list[dict[str, str]] = []
        theme_paths: list[dict[str, str]] = []

        for ext, handlers in _snapshot_event_handlers(self._extensions, "resources_discover"):
            for handler in handlers:
                try:
                    event = {"type": "resources_discover", "cwd": cwd, "reason": reason}
                    handler_result = await handler(event, ctx)
                    if not isinstance(handler_result, dict):
                        continue
                    for key, bucket in (
                        ("skillPaths", skill_paths),
                        ("promptPaths", prompt_paths),
                        ("themePaths", theme_paths),
                    ):
                        paths = handler_result.get(key)
                        if paths:
                            bucket.extend({"path": path, "extension_path": ext.path} for path in paths)
                except Exception as error:
                    self.emit_error(
                        ExtensionError(
                            extension_path=ext.path,
                            event="resources_discover",
                            error=str(error),
                            stack=traceback.format_exc(),
                        )
                    )

        return ResourcesDiscoverPaths(skill_paths=skill_paths, prompt_paths=prompt_paths, theme_paths=theme_paths)

    async def emit_input(
        self,
        text: str,
        images: list[Any] | None,
        source: str,
        streaming_behavior: str | None = None,
    ) -> InputEventResult:
        """Emit input event. Transforms chain, "handled" short-circuits."""
        ctx = self.create_context()
        current_text = text
        current_images = images

        for ext, handlers in _snapshot_event_handlers(self._extensions, "input"):
            for handler in handlers:
                try:
                    event = {
                        "type": "input",
                        "text": current_text,
                        "images": current_images,
                        "source": source,
                        "streamingBehavior": streaming_behavior,
                    }
                    result = await handler(event, ctx)
                    if isinstance(result, dict):
                        if result.get("action") == "handled":
                            return InputEventResult(action="handled")
                        if result.get("action") == "transform":
                            current_text = result.get("text")
                            current_images = (
                                result.get("images") if result.get("images") is not None else current_images
                            )
                except Exception as error:
                    self.emit_error(
                        ExtensionError(
                            extension_path=ext.path,
                            event="input",
                            error=str(error),
                            stack=traceback.format_exc(),
                        )
                    )

        if current_text != text or current_images is not images:
            return InputEventResult(action="transform", text=current_text, images=current_images)
        return InputEventResult(action="continue")
