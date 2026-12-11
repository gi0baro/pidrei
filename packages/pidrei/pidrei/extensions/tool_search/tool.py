"""Mirror of pi coding-agent src/extensions/tool-search/tool.ts.

Tool discovery: the optional `tool_search` tool, ranking with pidrei-codemode's
BM25 ranker (`search_catalog`), as `api()` and `search_tools()` in codemode
scripts do.

`tool_search` searches tools that are not declared to the model (`codemode`
and `deferred` exposure) and loads the matches, so they are declared for the
next model call. Loading goes through the active tool set, so it is recorded in
the transcript like any other tool change and survives `/tree`, resume, and
fork on that branch.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from pidrei_agent.types import AgentToolResult
from pidrei_ai.types import TextContent
from pidrei_codemode.discovery import DiscoveryCatalog, DiscoveryTool, search_catalog
from pidrei_mcp import is_mcp_input_schema_declarable

from ...core.extensions.types import ToolDefinition, ToolExposure, ToolReach
from ..codemode.tool import to_discovery_namespace


TOOL_SEARCH_TOOL_NAME = "tool_search"
DEFAULT_TOOL_SEARCH_LIMIT = 8


def is_positive_integer(value: Any) -> bool:
    """Whether a `limit` is a whole number above zero, like JavaScript's
    `Number.isInteger(value) && value > 0` (so `3.0` is one)."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value > 0
    return isinstance(value, float) and value.is_integer() and value > 0


TOOL_SEARCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Search query for deferred tools."},
        "limit": {
            "type": "number",
            "description": f"Maximum number of tools to return. Defaults to {DEFAULT_TOOL_SEARCH_LIMIT}.",
        },
    },
    "required": ["query"],
}


@dataclass(frozen=True, slots=True)
class ToolSearchResultTool:
    name: str
    description: str


@dataclass(frozen=True, slots=True)
class ToolSearchToolDetails:
    # Tools loaded by this call.
    loaded: list[str] = field(default_factory=list)


class ToolSearchTools(Protocol):
    """The session's tools, as `tool_search` needs them. The extension API
    fits."""

    def get_all_tools(self) -> list[Any]: ...

    def update_active_tools(self, update: Callable[[list[str]], list[str] | None]) -> None: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolSearchToolOptions:
    # The session's tools. `tool_search` searches the tools that are not
    # declared to the model and activates the matches. Without it, the tool
    # finds nothing.
    tools: ToolSearchTools | None = None


def _is_searchable(exposure: ToolExposure) -> bool:
    """Whether `tool_search` can load a tool with this exposure."""
    return exposure in ("codemode", "deferred")


def _search_and_load(tools: ToolSearchTools, query: str, limit: int) -> list[ToolSearchResultTool]:
    """Rank the searchable tools that are not active yet and activate the
    matches, so the next model call declares them. Activation is recorded in
    the transcript like any tool change.

    pi reads the active tools and sets them in two calls, which nothing can
    interleave on its single thread; here tool calls and other writers run in
    parallel, so the search and the activation run in one
    `update_active_tools()` step and a concurrent change is never lost."""
    loaded: list[ToolSearchResultTool] = []

    def update(active: list[str]) -> list[str] | None:
        # A tool whose parameter names providers reject (an MCP tool moved off `direct`) would fail every request.
        candidates = [
            tool
            for tool in tools.get_all_tools()
            if _is_searchable(tool.exposure)
            and tool.name not in active
            and is_mcp_input_schema_declarable(tool.parameters)
        ]
        catalog = DiscoveryCatalog(
            tools=tuple(
                DiscoveryTool(
                    name=tool.name,
                    description=tool.description,
                    input_schema=tool.parameters,
                    namespace=tool.namespace.name if tool.namespace is not None else None,
                )
                for tool in candidates
            ),
            namespaces=tuple(
                to_discovery_namespace(tool.namespace) for tool in candidates if tool.namespace is not None
            ),
        )
        matches = [tool.name for tool in search_catalog(catalog, query, limit)]
        if not matches:
            return None
        descriptions: dict[str, str] = {}
        for tool in candidates:
            descriptions.setdefault(tool.name, tool.description)
        loaded.extend(ToolSearchResultTool(name=name, description=descriptions[name]) for name in matches)
        return [*active, *matches]

    tools.update_active_tools(update)
    return loaded


# The `tool_search` description. It does not list the searchable tools or their
# namespaces, so it stays the same while tools are registered, for example when
# MCP servers connect.
TOOL_SEARCH_DESCRIPTION = (
    "# Tool discovery\n\nSearches over deferred tool metadata with BM25 and exposes matching tools for the next "
    "model call.\n\nSome of the tools, such as tools of MCP servers, may not have been provided to you upfront, "
    f"and you should use this tool (`{TOOL_SEARCH_TOOL_NAME}`) to search for the required tools. For MCP tool "
    f"discovery, always use `{TOOL_SEARCH_TOOL_NAME}`."
)

_LINE_BREAK = re.compile(r"\r?\n")


def _format_loaded(tools: list[ToolSearchResultTool]) -> str:
    if not tools:
        return "No matching tools found."
    lines = "\n".join(f"- {tool.name}: {_LINE_BREAK.split(tool.description.strip())[0]}" for tool in tools)
    return f"Loaded {len(tools)} tool{'' if len(tools) == 1 else 's'}. They are available from your next call:\n{lines}"


async def _reaches_all_tools(_tool_input: dict[str, Any]) -> ToolReach:
    # A query can match any tool that is not declared yet.
    return "all"


def create_tool_search_tool_definition(options: ToolSearchToolOptions | None = None) -> ToolDefinition:
    options = options if options is not None else ToolSearchToolOptions()

    async def execute(_tool_call_id, params, *_rest):
        query = params["query"]
        if query.strip() == "":
            raise Exception("query must not be empty")
        limit = params.get("limit")
        limit = DEFAULT_TOOL_SEARCH_LIMIT if limit is None else limit
        if not is_positive_integer(limit):
            raise Exception("limit must be a positive integer")
        tools = _search_and_load(options.tools, query, int(limit)) if options.tools is not None else []
        return AgentToolResult(
            content=[TextContent(text=_format_loaded(tools))],
            details=ToolSearchToolDetails(loaded=[tool.name for tool in tools]),
        )

    return ToolDefinition(
        name=TOOL_SEARCH_TOOL_NAME,
        label=TOOL_SEARCH_TOOL_NAME,
        description=TOOL_SEARCH_DESCRIPTION,
        prompt_snippet="Search for tools that are not loaded yet and load the matches",
        parameters=TOOL_SEARCH_SCHEMA,
        # Searching is not something scripts need; it changes what the model sees.
        exposure="model-only",
        reaches_tools=_reaches_all_tools,
        execute=execute,
    )
