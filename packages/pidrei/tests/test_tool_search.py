"""pidrei-only cases for the `tool_search` tool's search-and-load step.

pi's tool-search.test.ts is gone: its ranker and tokenizer cases live on in
pidrei-codemode's test_ranking.py, and its codemode description catalog cases
in test_discovery.py (`codemode_section`). pi covers the tool itself through
the MCP suite, which ports with MCP; these check the search-and-load step on
its own.
"""

import pytest

from pidrei.extensions.tool_search.tool import (
    ToolSearchToolDetails,
    ToolSearchToolOptions,
    create_tool_search_tool_definition,
)
from pidrei_agent.types import AgentTool, AgentToolResult


class StubTool(AgentTool):
    def __init__(self, name: str, description: str, properties: dict | None = None, **info) -> None:
        self.name = name
        self.label = name
        self.description = description
        self.parameters = {"type": "object", "properties": properties or {}}
        # `ToolInfo` fields, for the search-and-load cases.
        self.exposure = info.get("exposure", "direct")
        self.namespace = info.get("namespace")

    async def execute(self, *_args):
        return AgentToolResult(content=[], details=None)


class FakeTools:
    """The session's tools as `tool_search` needs them: `update_active_tools`
    hands the update the active names it is given and records what it
    returns."""

    def __init__(self, tools: list[StubTool], active: list[str]) -> None:
        self.tools = tools
        self.active = active
        self.updates: list[list[str] | None] = []

    def get_all_tools(self) -> list[StubTool]:
        return self.tools

    def update_active_tools(self, update) -> None:
        names = update(list(self.active))
        self.updates.append(names)
        if names is not None:
            self.active = names


DOCS_TOOLS = [
    StubTool("read", "Read files.", exposure="direct"),
    StubTool("docs_search", "Search the docs.\nSecond line.", exposure="deferred"),
    StubTool("docs_fetch", "Fetch a docs page.", exposure="codemode"),
    StubTool("docs_hidden", "Hidden docs tool.", exposure="hidden"),
    StubTool("docs_direct", "Direct docs tool.", exposure="direct"),
]


async def run_tool_search(tools, params):
    definition = create_tool_search_tool_definition(ToolSearchToolOptions(tools=tools))
    return await definition.execute("call-1", params, None, None, None)


class TestToolSearchTool:
    @pytest.mark.tonio
    async def test_loads_matching_codemode_and_deferred_tools_that_are_not_active(self):
        tools = FakeTools(DOCS_TOOLS, ["read", "tool_search", "docs_fetch"])
        result = await run_tool_search(tools, {"query": "docs"})
        # docs_fetch is already active; hidden and direct tools are never loaded.
        assert tools.active == ["read", "tool_search", "docs_fetch", "docs_search"]
        assert result.content[0].text == (
            "Loaded 1 tool. They are available from your next call:\n- docs_search: Search the docs."
        )
        assert result.details == ToolSearchToolDetails(loaded=["docs_search"])

    @pytest.mark.tonio
    async def test_never_loads_a_tool_whose_parameter_names_providers_reject(self):
        # Declared, it would make every request fail (pi 3775f0fa).
        vector = StubTool("docs_vector", "Search the docs by vector.", {"$vectorSearch": {}}, exposure="codemode")
        tools = FakeTools([*DOCS_TOOLS, vector], [])
        result = await run_tool_search(tools, {"query": "docs vector"})
        assert "docs_vector" not in result.details.loaded
        assert "docs_vector" not in tools.active

    @pytest.mark.tonio
    @pytest.mark.parametrize(("limit", "loaded"), [(1.0, ["docs_fetch"]), (10**400, ["docs_fetch", "docs_search"])])
    async def test_takes_any_whole_limit(self, limit, loaded):
        tools = FakeTools(DOCS_TOOLS, [])
        result = await run_tool_search(tools, {"query": "docs", "limit": limit})
        assert result.details == ToolSearchToolDetails(loaded=loaded)
        assert tools.active == loaded

    @pytest.mark.tonio
    async def test_sets_nothing_when_nothing_matches(self):
        tools = FakeTools(DOCS_TOOLS, ["read"])
        result = await run_tool_search(tools, {"query": "kubernetes"})
        assert result.content[0].text == "No matching tools found."
        assert result.details == ToolSearchToolDetails(loaded=[])
        assert tools.updates == [None]

    @pytest.mark.tonio
    async def test_finds_nothing_without_tools(self):
        definition = create_tool_search_tool_definition()
        result = await definition.execute("call-1", {"query": "docs"}, None, None, None)
        assert result.content[0].text == "No matching tools found."

    @pytest.mark.tonio
    @pytest.mark.parametrize(
        ("params", "message"),
        [
            ({"query": "  "}, "query must not be empty"),
            ({"query": "docs", "limit": 0}, "limit must be a positive integer"),
            ({"query": "docs", "limit": 1.5}, "limit must be a positive integer"),
        ],
    )
    async def test_validates_the_query_and_the_limit(self, params, message):
        tools = FakeTools(DOCS_TOOLS, [])
        with pytest.raises(Exception, match=message):
            await run_tool_search(tools, params)
        assert tools.updates == []
