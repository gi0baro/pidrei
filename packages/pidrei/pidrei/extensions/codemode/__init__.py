"""Mirror of pi coding-agent src/extensions/codemode/index.ts: the `codemode`
tool as an extension. The CLI loads it as a built-in extension; SDK users add
`create_codemode_extension()` to their extension factories and must call
`session.bind_extensions()`, which emits the `session_start` that opens the
extension's pool.

`codemode` is registered inactive. Activate it with `--tools`, the
`defaultTools` setting, or `set_active_tools()`; the MCP extension activates it
when MCP tools are only reachable from scripts. While it is active, every
prompt lists the tools and namespaces scripts can call in the `codemode`
section, as they are when the prompt starts, pending namespaces
(`pi.register_pending_namespace()`) as connecting; pidrei appends the section
when it changed.

Scripts run in a Monty pool, one per extension instance: opened by the
`session_start` handler, closed by the `session_shutdown` handler. Every
reload, new session, resume or fork builds new extension instances, so the
reference is written once and never replaced. A script run before the start or
after the shutdown fails as a sandbox error.

pi loads the executor lazily (`execute.lazy.ts`); here it is imported with the
extension, since importing `pidrei_codemode` primes Monty's runtime and has to
happen at program start.
"""

import math
from typing import Any

from pidrei_codemode import CodemodePool

from ...core.settings_defaults import SETTINGS_DEFAULTS
from ...core.settings_manager import CodemodeMode
from . import execute as _execute  # noqa: F401 - imported at program start, see the module docstring
from .tool import (
    CODEMODE_DOCS_PATH,
    CODEMODE_SCHEMA,
    CODEMODE_STORE_ENTRY_TYPE,
    CODEMODE_TOOL_NAME,
    CodemodeNestedCall,
    CodemodeToolDetails,
    CodemodeToolOptions,
    create_codemode_section,
    create_codemode_tool,
    create_codemode_tool_definition,
)


__all__ = [
    "CODEMODE_DOCS_PATH",
    "CODEMODE_SCHEMA",
    "CODEMODE_STORE_ENTRY_TYPE",
    "CODEMODE_TOOL_NAME",
    "CodemodeNestedCall",
    "CodemodeToolDetails",
    "CodemodeToolOptions",
    "create_codemode_extension",
    "create_codemode_section",
    "create_codemode_tool",
    "create_codemode_tool_definition",
    "extension",
]


def _codemode_settings(pi: Any) -> dict[str, Any]:
    settings = pi.get_settings().get("codemode")
    return settings if isinstance(settings, dict) else {}


def _read_mode(pi: Any) -> CodemodeMode:
    return "only" if _codemode_settings(pi).get("mode") == "only" else SETTINGS_DEFAULTS["codemode"]["mode"]


def _read_inline_budget(pi: Any) -> float:
    budget = _codemode_settings(pi).get("inlineBudget")
    is_number = isinstance(budget, (int, float)) and not isinstance(budget, bool)
    return (
        budget if is_number and math.isfinite(budget) and budget >= 0 else SETTINGS_DEFAULTS["codemode"]["inlineBudget"]
    )


def _read_type_check(pi: Any) -> bool:
    return _codemode_settings(pi).get("typeCheck") is not False


def create_codemode_extension(
    *,
    mode: CodemodeMode | None = None,
    inline_budget: float | None = None,
    models: bool = True,
    type_check: bool | None = None,
) -> Any:
    """The codemode extension factory. `mode`, `inline_budget` and `type_check`
    override the `codemode.mode`, `codemode.inlineBudget` and
    `codemode.typeCheck` settings; `models` exposes the model catalog and
    classifiers to scripts as `models` (default: True)."""

    async def extension(pi: Any) -> None:
        pool: CodemodePool | None = None
        # The direct tools active when the last `codemode` section was written; None before the first.
        # Rebound whole by the `before_agent_start` handler, read by `prepare_loadout`.
        listed: frozenset[str] | None = None

        def get_mode() -> CodemodeMode:
            return mode if mode is not None else _read_mode(pi)

        async def on_before_agent_start(event: Any, _ctx: Any) -> None:
            nonlocal listed
            sections = event["systemPromptOptions"].sections
            active = frozenset(pi.get_active_tools())
            # Read before the tools: a namespace can stop being pending between the two reads, and read the other
            # way round it would be neither pending nor have tools.
            pending = pi.get_pending_namespaces()
            tools = pi.get_all_tools()
            listed = frozenset(tool.name for tool in tools if tool.exposure == "direct" and tool.name in active)
            section = (
                create_codemode_section(
                    tools,
                    pending,
                    active,
                    get_mode(),
                    inline_budget if inline_budget is not None else _read_inline_budget(pi),
                    models=models,
                )
                if CODEMODE_TOOL_NAME in active
                else None
            )
            if section:
                sections[CODEMODE_TOOL_NAME] = section
            else:
                sections.pop(CODEMODE_TOOL_NAME, None)

        async def on_session_start(_event: dict[str, Any], _ctx: Any) -> None:
            nonlocal pool
            pool = await CodemodePool()

        async def on_session_shutdown(_event: dict[str, Any], _ctx: Any) -> None:
            if pool is not None:
                await pool.close()

        def get_tool_namespaces() -> dict[str, Any]:
            return {tool.name: tool.namespace for tool in pi.get_all_tools() if tool.namespace is not None}

        def get_tool_guidelines() -> dict[str, list[str]]:
            return {tool.name: tool.prompt_guidelines or [] for tool in pi.get_all_tools()}

        pi.on("session_start", on_session_start)
        pi.on("session_shutdown", on_session_shutdown)
        options = CodemodeToolOptions(
            get_pool=lambda: pool,
            get_tool_namespaces=get_tool_namespaces,
            get_pending_namespaces=pi.get_pending_namespaces,
            get_tool_guidelines=get_tool_guidelines,
            models=models,
            append_entry=pi.append_entry,
            get_mode=get_mode,
            get_listed_tools=lambda: listed,
            get_type_check=lambda: type_check if type_check is not None else _read_type_check(pi),
        )
        definition = create_codemode_tool_definition(options)
        definition.default_active = False
        pi.register_tool(definition)
        pi.on("before_agent_start", on_before_agent_start)

    return extension


extension = create_codemode_extension()
