"""Mirror of pi coding-agent src/core/extensions/loader.ts.

**The extension ABI is the one deliberate redesign in the port**, because pi's
is TypeScript-shaped end to end:

- *An extension is a module, not a default export.* pi writes
  `export default function (pi) { ... }`; Python has no default export, so a
  pidrei extension is a `.py` module defining a module-level ``extension(pi)``
  callable (sync or async, exactly like pi's factory).
- *A package is a package.* pi's directory form is ``index.ts``/``index.js``
  plus a ``package.json`` carrying a ``pi.extensions`` manifest. Here it is
  ``__init__.py`` plus a ``pyproject.toml`` carrying ``[tool.pidrei]
  extensions = [...]`` — the same two rules against Python's own artifacts.
- *There is no module-alias table.* pi needs ~125 lines of `VIRTUAL_MODULES` /
  `getAliases()` so that an extension's `import "@earendil-works/pi-ai"`
  resolves both inside a Bun-compiled binary and in a dev checkout. A pidrei
  extension runs in the same interpreter with the same ``sys.path``, so it just
  writes ``import pidrei_ai`` and gets the very objects the agent is using.
  That whole block is deliberately not ported. Upstream fixes to it — such as
  pi's `c0613289`, which extends the virtual-module branch to Node SEA hosts —
  have no analogue here for the same reason.

Everything else is pi's: the cwd+generation-keyed factory cache, the
registration-writes-to-the-extension-object split, discovery order, and the
one-level-deep no-recursion rule.
"""

import copy
import importlib.machinery
import importlib.util
import itertools
import os
import re
import sys
import threading
import traceback
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

import tonio.colored as tonio

from pidrei.config import CONFIG_DIR_NAME, get_agent_dir
from pidrei.core.event_bus import EventBus
from pidrei.core.exec import DEFAULT_EXEC_MAX_BUFFER, exec_command
from pidrei.core.mcp_servers import McpServerConfig, RegisteredMcpServer, validate_mcp_server_config
from pidrei.core.pidrei_manifest import read_pidrei_manifest_blocking
from pidrei.core.source_info import (
    create_synthetic_source_info,
    get_resource_path_key_blocking,
    get_synthetic_path_source,
    is_synthetic_path,
)
from pidrei.core.timings import time as record_time
from pidrei.core.virtual_models import VirtualModelDefinition
from pidrei.utils.paths import canonicalize_path_blocking, paths_equal, resolve_path

from .types import (
    RUNTIME_NOT_INITIALIZED,
    Extension,
    ExtensionError,
    ExtensionFlag,
    ExtensionLoadError,
    ExtensionRuntime,
    ExtensionShortcut,
    ExtensionVirtualModel,
    LoadExtensionsResult,
    MarkdownMessageType,
    MarkdownTransformerRegistration,
    PendingNamespace,
    RegisteredCommand,
    RegisteredTool,
    ToolDefinition,
    ToolNamespace,
    ToolRendererResolver,
    UsageRecord,
)


#: Module attribute holding the extension factory (pi: the default export).
FACTORY_ATTRIBUTE = "extension"


# -- factory cache ---------------------------------------------------------------

_extension_cache: dict[str, Any] = {}
_extension_cache_cwd: str | None = None
_extension_cache_generation = 0

# Guards module execution in `_load_extension_module_blocking`. Held only on a blocking
# pool thread, never across an await.
_import_lock = threading.RLock()

_module_counter = itertools.count()


@dataclass(slots=True, frozen=True)
class ExtensionCacheToken:
    cwd: str
    generation: int


def clear_extension_cache() -> None:
    global _extension_cache_cwd, _extension_cache_generation
    _extension_cache.clear()
    _extension_cache_cwd = None
    _extension_cache_generation += 1


def _use_extension_cache_cwd(cwd: str) -> ExtensionCacheToken:
    global _extension_cache_cwd
    resolved_cwd = resolve_path(cwd)
    if _extension_cache_cwd is not None and not paths_equal(_extension_cache_cwd, resolved_cwd):
        clear_extension_cache()
    _extension_cache_cwd = resolved_cwd
    return ExtensionCacheToken(cwd=resolved_cwd, generation=_extension_cache_generation)


def _is_current_cache_token(token: ExtensionCacheToken | None) -> bool:
    return token is not None and _extension_cache_cwd == token.cwd and _extension_cache_generation == token.generation


# -- runtime ---------------------------------------------------------------------


def create_extension_runtime() -> ExtensionRuntime:
    """pi's createExtensionRuntime(): action methods stay unbound until the
    runner's bind_core() fills them in."""
    return ExtensionRuntime()


# -- the API handed to extension factories ---------------------------------------


class _ExtensionEventBus:
    """`pi.events` for one extension instance: staleness-checked and tracked."""

    __slots__ = ("_api", "_event_bus")

    def __init__(self, api: ExtensionAPI, event_bus: EventBus):
        self._api = api
        self._event_bus = event_bus

    def emit(self, channel: str, data: Any) -> None:
        self._api._assert_active()
        self._event_bus.emit(channel, data)

    def on(self, channel: str, handler: Any) -> Callable[[], None]:
        self._api._assert_active()
        runtime = self._api._runtime
        extension_path = self._api._extension.path

        # Report a raising handler like other extension errors. The event bus would write it to stderr,
        # which draws over the interactive TUI (#11264).
        async def reporting_handler(data: Any) -> None:
            try:
                await handler(data)
            except Exception as error:
                runtime.report_error(
                    ExtensionError(
                        extension_path=extension_path,
                        event=f"events:{channel}",
                        error=str(error),
                        stack=traceback.format_exc(),
                    )
                )

        unsubscribe = runtime.track_event_bus_subscription(self._event_bus.on(channel, reporting_handler))
        if self._api._state == "loading":
            self._api._loading_unsubscribers.append(unsubscribe)
        return unsubscribe


def _flag_value_type(value: Any) -> str:
    """JS `typeof` for a flag default, so a mismatch names the type the way pi does."""
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, str):
        return "string"
    if isinstance(value, int | float):
        return "number"
    return type(value).__name__


DEFAULT_MARKDOWN_MESSAGE_TYPES: tuple[MarkdownMessageType, ...] = ("user", "assistant", "assistant-thinking")


class ExtensionAPI:
    """pi's ExtensionAPI: the `pi` object an extension factory receives.

    Registration methods write to the Extension record; action methods
    delegate to the shared runtime, which is unbound during loading.

    Shared-runtime writes a factory makes are held until it returns, then
    applied by `_commit` or dropped by `_discard` (pi #8423: a factory that
    threw halfway left its flag defaults and provider registrations behind).
    pi returns those two as a separate handle so a factory cannot reach them;
    here they are underscore-private on the API object instead.
    """

    __slots__ = (
        "_cwd",
        "_extension",
        "_handlers_guard",
        "_loading_unsubscribers",
        "_pending_flag_values",
        "_pending_runtime_changes",
        "_runtime",
        "_state",
        "events",
    )

    def __init__(self, extension: Extension, runtime: ExtensionRuntime, cwd: str, event_bus: EventBus):
        self._extension = extension
        # `on()` and its unsubscribers can run on any task; each read-modify-write
        # of `extension.handlers` happens under this (the only writer of it).
        self._handlers_guard = threading.Lock()
        self._runtime = runtime
        self._cwd = cwd
        self._state = "loading"
        self._pending_flag_values: dict[str, Any] = {}
        self._pending_runtime_changes: list[Callable[[], None]] = []
        self._loading_unsubscribers: list[Callable[[], None]] = []
        #: Shared event bus for extension-to-extension communication. Wrapped so
        #: a stale ctx cannot use it and so subscriptions die with the runtime
        #: (pi #7193: a reload's old handlers kept receiving every event).
        self.events = _ExtensionEventBus(self, event_bus)

    def _assert_active(self) -> None:
        if self._state == "failed":
            raise RuntimeError(f'Extension "{self._extension.path}" failed to load and its API is no longer active.')
        self._runtime.assert_active()

    def _apply_runtime_change(self, change: Callable[[], None]) -> None:
        if self._state == "loading":
            self._pending_runtime_changes.append(change)
        else:
            change()

    def _clear_pending(self) -> None:
        self._pending_flag_values.clear()
        self._pending_runtime_changes.clear()
        self._loading_unsubscribers.clear()

    def _commit(self) -> None:
        """Apply everything the factory queued, now that it returned cleanly."""
        if self._state != "loading":
            return
        self._runtime.assert_active()
        for name, value in self._pending_flag_values.items():
            if name not in self._runtime.flag_values:
                self._runtime.flag_values[name] = value
        for apply in self._pending_runtime_changes:
            apply()
        self._state = "active"
        self._clear_pending()

    def _discard(self) -> None:
        """Drop everything the factory queued and disable the API it captured."""
        if self._state != "loading":
            return
        self._state = "failed"
        for unsubscribe in self._loading_unsubscribers:
            unsubscribe()
        self._clear_pending()

    def _action(self, name: str) -> Callable[..., Any]:
        action = getattr(self._runtime, name, None)
        if action is None:
            raise RuntimeError(RUNTIME_NOT_INITIALIZED)
        return action

    # -- registration ------------------------------------------------------------

    def on(self, event: str, handler: Any) -> Callable[[], None]:
        """Subscribe to `event`. Returns an unsubscribe function that removes only this
        registration (registering the same handler twice yields two independent ones)."""
        self._assert_active()

        def registered_handler(*args: Any) -> Any:
            return handler(*args)

        with self._handlers_guard:
            self._extension.handlers.setdefault(event, []).append(registered_handler)

        def unsubscribe() -> None:
            with self._handlers_guard:
                handlers = self._extension.handlers.get(event)
                if not handlers or registered_handler not in handlers:
                    return
                handlers.remove(registered_handler)
                if not handlers:
                    del self._extension.handlers[event]

        return unsubscribe

    def register_tool(self, tool: ToolDefinition) -> None:
        self.register_tools([tool])

    def register_tools(
        self,
        tools: Sequence[ToolDefinition],
        *,
        update_active: Callable[[list[str]], list[str] | None] | None = None,
    ) -> None:
        """Register several tools in one step (PiDrei-only): the session sees all of
        them or none, as pi's synchronous `registerTool()` loop guarantees. A tool with
        a registered name replaces it. `update_active` is an `update_active_tools()`
        callback applied in the same step, after the tools are registered."""
        self._assert_active()
        for tool in tools:
            if not isinstance(tool.parameters, dict):
                raise Exception(  # noqa: TRY004 - pi throws a plain Error
                    f'Tool "{tool.name}" registered by extension "{self._extension.path}" '
                    "must define an object parameter schema."
                )
        registered = [RegisteredTool(definition=tool, source_info=self._extension.source_info) for tool in tools]
        self._runtime.register_tools(self._extension, registered, update_active)

    def register_command(
        self,
        name: str,
        *,
        handler: Any,
        description: str | None = None,
        get_argument_completions: Any = None,
    ) -> None:
        self._assert_active()
        if not isinstance(name, str) or len(name) == 0:
            raise Exception(
                f'Command registered by extension "{self._extension.path}" must have a non-empty string name. '
                'Use pi.register_command("name", description=..., handler=...).'
            )
        if not callable(handler):
            raise Exception(  # noqa: TRY004 - pi throws a plain Error
                f'Command "/{name}" registered by extension "{self._extension.path}" must define handler().'
            )
        self._extension.commands[name] = RegisteredCommand(
            name=name,
            handler=handler,
            description=description,
            source_info=self._extension.source_info,
            get_argument_completions=get_argument_completions,
        )

    def register_shortcut(self, shortcut: str, *, handler: Any, description: str | None = None) -> None:
        self._assert_active()
        self._extension.shortcuts[shortcut] = ExtensionShortcut(
            shortcut=shortcut,
            handler=handler,
            description=description,
            extension_path=self._extension.path,
        )

    def register_flag(self, name: str, *, type: str, description: str | None = None, default: Any = None) -> None:
        self._assert_active()
        if default is not None and _flag_value_type(default) != type:
            raise ValueError(f'Invalid default for flag "{name}": expected {type}, got {_flag_value_type(default)}')
        self._extension.flags[name] = ExtensionFlag(
            type=type,
            description=description,
            name=name,
            extension_path=self._extension.path,
            default=default,
        )
        if default is not None and name not in self._runtime.flag_values:
            if self._state == "loading":
                self._pending_flag_values.setdefault(name, default)
            else:
                self._runtime.flag_values[name] = default

    def register_message_renderer(self, custom_type: str, renderer: Any) -> None:
        self._assert_active()
        self._extension.message_renderers[custom_type] = renderer

    def register_markdown_transformer(
        self, transformer: Callable[[str, dict], str], options: dict | None = None
    ) -> None:
        """Register a transformer for Markdown before PiDrei renders it in interactive mode. By default it runs on
        user, assistant and thinking Markdown; `options["messageTypes"]` selects the surfaces instead."""
        self._assert_active()
        message_types = None if options is None else options.get("messageTypes")
        self._extension.markdown_transformer = MarkdownTransformerRegistration(
            transformer=transformer,
            message_types=frozenset(message_types if message_types is not None else DEFAULT_MARKDOWN_MESSAGE_TYPES),
        )

    def register_entry_renderer(self, custom_type: str, renderer: Any) -> None:
        self._assert_active()
        self._extension.entry_renderers[custom_type] = renderer

    def register_tool_renderer(self, resolver: ToolRendererResolver) -> None:
        """Choose how tool calls are drawn. Resolvers run in extension load order."""
        self._assert_active()
        self._extension.tool_renderers = (*self._extension.tool_renderers, resolver)

    def get_flag(self, name: str) -> Any:
        self._assert_active()
        if name not in self._extension.flags:
            return None
        if name in self._runtime.flag_values:
            return self._runtime.flag_values[name]
        return self._pending_flag_values.get(name)

    # -- actions -----------------------------------------------------------------

    def send_message(self, message: Any, options: Any = None) -> None:
        self._assert_active()
        self._action("send_message")(message, options)

    def send_user_message(self, content: Any, options: Any = None) -> None:
        self._assert_active()
        self._action("send_user_message")(content, options)

    async def append_entry(self, custom_type: str, data: Any = None) -> None:
        self._assert_active()
        await self._action("append_entry")(custom_type, data)

    async def append_usage(self, record: UsageRecord) -> None:
        """Record model usage that the session's own messages do not carry, such as a subagent's run in its
        own session. Session totals and the footer count it; it is not sent to the LLM."""
        self._assert_active()
        await self._action("append_usage")(record)

    async def set_session_name(self, name: str) -> None:
        self._assert_active()
        await self._action("set_session_name")(name)

    def get_session_name(self) -> Any:
        self._assert_active()
        return self._action("get_session_name")()

    async def set_label(self, entry_id: str, label: str | None) -> None:
        self._assert_active()
        await self._action("set_label")(entry_id, label)

    def exec(
        self,
        command: str,
        args: list[str],
        *,
        cwd: str | None = None,
        cancel: Any = None,
        timeout: float | None = None,
        max_buffer: int = DEFAULT_EXEC_MAX_BUFFER,
    ) -> Any:
        """Returns the coroutine, as pi returns the promise: no await here, so
        the command starts only when the extension awaits it."""
        self._assert_active()
        return exec_command(command, args, cwd or self._cwd, cancel=cancel, timeout=timeout, max_buffer=max_buffer)

    def get_active_tools(self) -> list[str]:
        self._assert_active()
        return self._action("get_active_tools")()

    def get_all_tools(self) -> list[Any]:
        """All configured tools with parameter schema, prompt guidelines, exposure, and source metadata."""
        self._assert_active()
        return self._action("get_all_tools")()

    def register_pending_namespace(self, namespace: ToolNamespace, ready: tonio.Event, failure: tonio.Result) -> None:
        """Declare a namespace whose tools are still coming, until `ready` is
        set, for example the tools of an MCP server on its first connect. The
        extension owns both: once the tools are registered, or once they will
        not come, it stores the outcome in `failure` (None, or a `str` with why
        they will not come) and then sets `ready`. The tools must be named
        `<namespace.name>__<tool>`. The `codemode` section lists the namespace
        as connecting while none of its tools are there, and a codemode script
        may call its tools before they are registered: the call waits for
        them, a minute at most. Declaring a name again replaces the earlier
        declaration."""
        self._assert_active()
        entry = PendingNamespace(namespace=namespace, ready=ready, failure=failure)
        self._apply_runtime_change(lambda: self._runtime.register_pending_namespace(entry))

    def get_pending_namespaces(self) -> list[PendingNamespace]:
        """The namespaces declared with `register_pending_namespace()` that are
        still pending: those whose `ready` is not set."""
        self._assert_active()
        return self._runtime.get_pending_namespaces()

    def get_settings(self) -> dict[str, Any]:
        """A copy of the effective settings (global and project settings merged, with overrides)."""
        self._assert_active()
        return self._runtime.get_settings()

    def set_active_tools(self, tool_names: list[str]) -> None:
        """Set the active tools by name. Unknown and "hidden" tools are ignored.
        Tools with "codemode" or "deferred" exposure stay callable from other
        tools whether active or not."""
        self._assert_active()
        self._action("set_active_tools")(tool_names)

    def update_active_tools(self, update: Callable[[list[str]], list[str] | None]) -> None:
        """Set the active tools to what `update` returns for the current active
        tool names, as one step: no other change to the active tools lands
        between the read and the write, as it could between
        `get_active_tools()` and `set_active_tools()`. Returning None sets
        nothing. `update` runs synchronously while the session's tool loadout
        is locked: keep it quick and never block in it. Otherwise like
        `set_active_tools()`."""
        self._assert_active()
        self._action("update_active_tools")(update)

    def get_commands(self) -> list[Any]:
        self._assert_active()
        return self._action("get_commands")()

    def set_model(self, model: Any) -> Any:
        self._assert_active()
        return self._action("set_model")(model)

    def get_thinking_level(self) -> Any:
        self._assert_active()
        return self._action("get_thinking_level")()

    async def set_thinking_level(self, level: Any) -> None:
        self._assert_active()
        await self._action("set_thinking_level")(level)

    # -- providers ---------------------------------------------------------------

    def register_provider(self, provider_or_name: Any, config: Any = None) -> None:
        self._assert_active()
        if isinstance(provider_or_name, str):
            if config is None:
                raise ValueError("Provider config is required when registering by name")
            self._apply_runtime_change(
                lambda: self._runtime.register_provider(provider_or_name, config, self._extension.path)
            )
            return
        self._apply_runtime_change(
            lambda: self._runtime.register_native_provider(provider_or_name, self._extension.path)
        )

    def unregister_provider(self, name: str) -> None:
        self._assert_active()
        self._apply_runtime_change(lambda: self._runtime.unregister_provider(name, self._extension.path))

    # -- MCP servers -------------------------------------------------------------

    def register_mcp_server(self, name: str, config: McpServerConfig) -> None:
        """Register an MCP server for this session, with the same config as an
        `mcpServers` entry in `mcp.json`. The extension that connects MCP
        servers reads it on `session_start` when registered during extension
        load, and gets an `mcp_servers_change` event when registered later.
        Registering a name again replaces the extension's earlier registration.

        The registration is not saved; register again on every load. Raises for
        invalid configs, for names another extension registered, and for names
        that differ from a registered server's only in `-` and `_`. When no
        loaded extension handles MCP servers, the registration is reported as
        an extension error.
        """
        self._assert_active()
        validated = validate_mcp_server_config(name, config)
        if isinstance(validated, str):
            raise Exception(  # noqa: TRY004 - pi throws a plain Error
                f'Invalid MCP server registered by extension "{self._extension.path}": {validated}'
            )
        server = RegisteredMcpServer(name=name, config=copy.deepcopy(validated), extension_path=self._extension.path)
        # pi checks the owner and the namespace now and, while the factory runs,
        # registers when it returns. Once loaded, the checks and the
        # registration are one step.
        loading = self._state == "loading"
        conflict = self._runtime.mcp_servers.conflict_of(server) if loading else self._runtime.mcp_servers.claim(server)
        if conflict is not None and conflict.name == name:
            raise Exception(f'MCP server "{name}" is already registered by extension "{conflict.extension_path}"')
        # Names that differ only in `-` and `_` would share a namespace.
        if conflict is not None:
            raise Exception(f'MCP server "{name}" conflicts with registered server "{conflict.name}"')
        if loading:
            self._pending_runtime_changes.append(lambda: self._runtime.mcp_servers.register(server))

    def unregister_mcp_server(self, name: str) -> None:
        """Remove an MCP server this extension registered and close its connection."""
        self._assert_active()
        self._apply_runtime_change(lambda: self._runtime.mcp_servers.unregister(name, self._extension.path))

    def get_mcp_servers(self) -> list[RegisteredMcpServer]:
        """Every MCP server registered by extensions. For extensions that connect MCP servers."""
        self._assert_active()
        return self._runtime.mcp_servers.list()

    # -- virtual models ----------------------------------------------------------

    def register_virtual_model(self, model: ExtensionVirtualModel) -> None:
        """Register a virtual model: a selectable catalog entry that routes each
        request to a physical model. The selection (`ctx.model`, `model_change`
        entries) names the virtual model; assistant messages record the physical
        model and thinking level the router picked.

        `provider` may be any provider id, including one with physical models,
        and may list several virtual models. Registering the same provider and
        id again replaces the virtual model. See docs/virtual-models.md.
        """
        self._assert_active()
        runtime = self._runtime

        # Routing runs after the runner binds, so the context is created per
        # request. The state comes from the session branch that this router wrote.
        def route(request: Any) -> Any:
            return model.route(request, runtime.create_context())

        definition = VirtualModelDefinition(
            provider=model.provider,
            id=model.id,
            name=model.name,
            route=route,
            thinking_levels=model.thinking_levels,
            context_window=model.context_window,
            max_tokens=model.max_tokens,
            input=model.input,
        )
        self._apply_runtime_change(lambda: runtime.register_virtual_model(definition, self._extension.path))

    def unregister_virtual_model(self, provider: str, model_id: str) -> None:
        """Remove a virtual model registered with `register_virtual_model()`."""
        self._assert_active()
        self._apply_runtime_change(lambda: self._runtime.unregister_virtual_model(provider, model_id))


# -- module loading --------------------------------------------------------------


def _identifier(name: str) -> str:
    return re.sub(r"\W", "_", os.path.splitext(name)[0])


def _import_module(resolved_path: str) -> Any:
    """Execute an extension module under a fresh synthetic name.

    pi passes `moduleCache: false` to jiti so every load re-evaluates; the
    unique name is how we opt out of the equivalent cache, sys.modules.
    """
    directory = os.path.dirname(resolved_path)
    basename = os.path.basename(resolved_path)
    label = os.path.basename(directory) if basename == "__init__.py" else basename
    root_name = f"_pidrei_extension_{next(_module_counter)}_{_identifier(label)}"

    if basename == "__init__.py":
        module_name = root_name
        spec = importlib.util.spec_from_file_location(
            module_name, resolved_path, submodule_search_locations=[directory]
        )
    else:
        # A standalone extension file gets a synthetic parent package rooted at
        # its own directory, so `from . import helper` resolves the way pi's
        # `import "./helper.ts"` does.
        package = importlib.util.module_from_spec(importlib.machinery.ModuleSpec(root_name, None, is_package=True))
        package.__path__ = [directory]
        sys.modules[root_name] = package
        module_name = f"{root_name}.{_identifier(basename)}"
        spec = importlib.util.spec_from_file_location(module_name, resolved_path)

    if spec is None or spec.loader is None:
        sys.modules.pop(root_name, None)
        raise ImportError(f"Cannot import extension module: {resolved_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        sys.modules.pop(root_name, None)
        raise
    return module


def _load_extension_module_blocking(resolved_path: str, cache_token: ExtensionCacheToken | None = None) -> Any:
    """Import an extension module and return its factory.

    Blocking: reads the source and lets CPython write `__pycache__`, so callers
    hand this to the blocking pool (see `_load_extension`).

    Serialised deliberately. Extension modules are arbitrary user code executed
    at import, and two of them may pull in the same dependency at once. Rather
    than reason about how the free-threaded interpreter locks imports — which is
    an implementation detail that can change between Python releases — only one
    module is executed at a time. Extension loading is a startup/reload step, so
    the lost concurrency costs nothing. Re-entrant because an extension could,
    in principle, trigger another extension import on the same thread.
    """
    with _import_lock:
        if _is_current_cache_token(cache_token):
            cached = _extension_cache.get(resolved_path)
            if cached is not None:
                return cached

        # The real path, so an entry reached through a symlink resolves its
        # relative imports next to the real file (#8092). The cache key stays
        # the path as given, as in pi.
        module = _import_module(canonicalize_path_blocking(resolved_path))
        factory = getattr(module, FACTORY_ATTRIBUTE, None)
        if not callable(factory):
            return None
        if _is_current_cache_token(cache_token):
            _extension_cache[resolved_path] = factory
        return factory


def _create_extension(extension_path: str, resolved_path: str) -> Extension:
    synthetic_source = get_synthetic_path_source(extension_path)
    source = synthetic_source if synthetic_source is not None else "local"
    base_dir = None if is_synthetic_path(extension_path) else os.path.dirname(resolved_path)

    return Extension(
        path=extension_path,
        resolved_path=resolved_path,
        source_info=create_synthetic_source_info(extension_path, source=source, base_dir=base_dir),
    )


async def _initialize_extension(
    factory: Any,
    extension_path: str,
    resolved_path: str,
    cwd: str,
    event_bus: EventBus,
    runtime: ExtensionRuntime,
) -> Extension:
    extension = _create_extension(extension_path, resolved_path)
    api = ExtensionAPI(extension, runtime, cwd, event_bus)
    try:
        # Async-only (pi's `void | Promise<void>` union is not ported).
        await factory(api)
        api._commit()
    except BaseException:
        api._discard()
        raise
    record_time(f"{extension_path} factory", "extensions")
    return extension


async def _load_extension(
    extension_path: str,
    cwd: str,
    event_bus: EventBus,
    runtime: ExtensionRuntime,
    cache_token: ExtensionCacheToken | None = None,
) -> tuple[Extension | None, str | None]:
    resolved_path = resolve_path(extension_path, cwd, normalize_unicode_spaces=True)

    try:
        factory = await tonio.spawn_blocking(_load_extension_module_blocking, resolved_path, cache_token)
        record_time(f"{extension_path} module import", "extensions")
        if factory is None:
            return None, (f"Extension does not define a valid {FACTORY_ATTRIBUTE}() factory function: {extension_path}")

        extension = await _initialize_extension(factory, extension_path, resolved_path, cwd, event_bus, runtime)

        return extension, None
    except Exception as error:
        return None, f"Failed to load extension: {error}"


def load_extension_from_factory(
    factory: Any,
    cwd: str,
    event_bus: EventBus,
    runtime: ExtensionRuntime,
    extension_path: str = "<inline>",
) -> Awaitable[Extension]:
    """Build an Extension from an in-process factory (pi's inline extensions)."""
    return _initialize_extension(factory, extension_path, extension_path, resolve_path(cwd), event_bus, runtime)


async def _load_extensions_internal(
    paths: list[str],
    cwd: str,
    event_bus: EventBus | None = None,
    runtime: ExtensionRuntime | None = None,
    use_cache: bool = False,
) -> LoadExtensionsResult:
    extensions: list[Extension] = []
    errors: list[ExtensionLoadError] = []
    cache_token = _use_extension_cache_cwd(cwd) if use_cache else None
    resolved_cwd = cache_token.cwd if cache_token is not None else resolve_path(cwd)
    resolved_event_bus = event_bus if event_bus is not None else EventBus()
    resolved_runtime = runtime if runtime is not None else create_extension_runtime()

    for extension_path in paths:
        extension, error = await _load_extension(
            extension_path, resolved_cwd, resolved_event_bus, resolved_runtime, cache_token
        )
        if error is not None:
            errors.append(ExtensionLoadError(path=extension_path, error=error))
            continue
        if extension is not None:
            extensions.append(extension)

    return LoadExtensionsResult(extensions=extensions, errors=errors, runtime=resolved_runtime)


def load_extensions(
    paths: list[str],
    cwd: str,
    event_bus: EventBus | None = None,
    runtime: ExtensionRuntime | None = None,
) -> Awaitable[LoadExtensionsResult]:
    return _load_extensions_internal(paths, cwd, event_bus, runtime)


def load_extensions_cached(
    paths: list[str],
    cwd: str,
    event_bus: EventBus | None = None,
    runtime: ExtensionRuntime | None = None,
) -> Awaitable[LoadExtensionsResult]:
    return _load_extensions_internal(paths, cwd, event_bus, runtime, use_cache=True)


# -- discovery -------------------------------------------------------------------


def is_extension_file(name: str) -> bool:
    # Leading underscores mark a module as private in Python, which pi's
    # `.ts`/`.js` rule has no way to express; skipping them keeps helper
    # modules sitting next to an extension from being loaded as extensions.
    return name.endswith(".py") and not name.startswith("_")


def resolve_extension_entries_blocking(directory: str) -> list[str] | None:
    """Entry points declared by a directory, or None when it declares none.

    1. pyproject.toml with a `[tool.pidrei] extensions` list -> those paths
    2. __init__.py -> the package itself
    """
    pyproject_path = os.path.join(directory, "pyproject.toml")
    if os.path.exists(pyproject_path):
        manifest = read_pidrei_manifest_blocking(pyproject_path)
        declared = (manifest or {}).get("extensions")
        if declared:
            entries: list[str] = []
            for entry in declared:
                # os.path.abspath, not resolve_path: a declared "~entry.py"
                # stays package-relative rather than expanding to $HOME.
                resolved_entry = os.path.abspath(os.path.join(directory, entry))
                if os.path.exists(resolved_entry):
                    entries.append(resolved_entry)
            if entries:
                return entries

    package_init = os.path.join(directory, "__init__.py")
    if os.path.exists(package_init):
        return [package_init]

    return None


def discover_extensions_in_dir_blocking(directory: str) -> list[str]:
    """Discover extensions one level deep (pi's discoverExtensionsInDir).

    1. Direct files: `extensions/*.py`
    2. Subdirectory package: `extensions/*/__init__.py`
    3. Subdirectory manifest: `extensions/*/pyproject.toml` with a
       `[tool.pidrei] extensions` list

    No recursion beyond one level; deeper layouts must use the manifest.
    """
    if not os.path.exists(directory):
        return []

    discovered: list[str] = []
    try:
        for entry in sorted(os.scandir(directory), key=lambda item: item.name):
            entry_path = os.path.join(directory, entry.name)

            if entry.is_file() and is_extension_file(entry.name):
                discovered.append(entry_path)
                continue

            if entry.is_dir():
                entries = resolve_extension_entries_blocking(entry_path)
                if entries:
                    discovered.extend(entries)
    except OSError:
        return []

    return discovered


async def discover_and_load_extensions(
    configured_paths: list[str],
    cwd: str,
    agent_dir: str | None = None,
    event_bus: EventBus | None = None,
) -> LoadExtensionsResult:
    """Discover extensions in the standard locations, then load them."""
    resolved_cwd = resolve_path(cwd)
    resolved_agent_dir = resolve_path(agent_dir if agent_dir is not None else get_agent_dir())
    all_paths: list[str] = []
    seen: set[str] = set()

    # `paths` pairs each path with its `get_resource_path_key_blocking` key, computed in
    # the discovery job (it reads the real path), so this only compares keys.
    def add_paths(paths: list[tuple[str, str]]) -> None:
        for path, path_key in paths:
            if path_key not in seen:
                seen.add(path_key)
                all_paths.append(path)

    # Discovery is a directory scan plus a manifest read per candidate — one
    # blocking unit, so it goes to the pool whole rather than a hop per probe.
    def _discover_blocking() -> list[list[tuple[str, str]]]:
        found: list[list[str]] = [
            # 1. Project-local extensions: cwd/<CONFIG_DIR_NAME>/extensions/
            discover_extensions_in_dir_blocking(os.path.join(resolved_cwd, CONFIG_DIR_NAME, "extensions")),
            # 2. Global extensions: agent_dir/extensions/
            discover_extensions_in_dir_blocking(os.path.join(resolved_agent_dir, "extensions")),
        ]
        # 3. Explicitly configured paths
        for path in configured_paths:
            resolved = resolve_path(path, resolved_cwd, normalize_unicode_spaces=True)
            if os.path.isdir(resolved):
                entries = resolve_extension_entries_blocking(resolved)
                found.append(entries if entries else discover_extensions_in_dir_blocking(resolved))
                continue
            found.append([resolved])
        return [[(path, get_resource_path_key_blocking(path)) for path in group] for group in found]

    for group in await tonio.spawn_blocking(_discover_blocking):
        add_paths(group)

    return await load_extensions(all_paths, resolved_cwd, event_bus)
