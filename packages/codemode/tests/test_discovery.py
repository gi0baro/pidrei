"""Mirror of pi codemode test/discovery.test.ts.

Re-specified:
- Every `api()` expectation is in pidrei's notation (types as Python's typing
  writes them, `#` comment lines, `await tools.<id>(<parameters>) -> <result>`)
  and every call uses keywords: pi's `{ query, namespace?, limit? }` object is
  `api(query=..., namespace=..., limit=...)`.
- "shows a large namespace as an index of its tool names": pi's object that is
  neither a search nor a namespace (`{ tool: "tool_7" }`) is a call with
  keywords but no query or namespace, and a dict among the names.
- "never shows a titled type with less detail than a use asks for": pi's
  search object comes before the tool's name in one call; here the names come
  first, so the search that declares the titled type with short notes is a
  name that names nothing (which searches).
- "searches, showing the first hits as signatures ...": later hits are
  `name(a, b=None)  # summary` lines.
- "fills the budget round-robin, cheapest first": pidrei's declarations (the
  description and the Python stub) cost 35 to 39 tokens each, pi's about 42;
  the budget of 170 places the same tools.

Not mirrored: the two `offeredToolsLine` cases (pidrei does not port it: only
pi's experimental durable host uses it).
"""

import re
from collections.abc import Iterable, Mapping
from typing import Any

import pytest

from pidrei_codemode import CodemodeTool, render_tools
from pidrei_codemode.discovery import (
    DiscoveryCatalog,
    DiscoveryGlobal,
    DiscoveryNamespace,
    DiscoveryTool,
    codemode_section,
    discover,
    named_namespaces,
)


async def _declared_only(_args):
    raise AssertionError("discovery never calls a tool")


def make_catalog(tools: Iterable[Mapping[str, Any]], namespaces: Iterable[DiscoveryNamespace] = ()) -> DiscoveryCatalog:
    """A catalog of `tools` (`name`, `description`, `input_schema`,
    `output_schema`, `namespace`), rendered in one pass as hosts render them."""
    tools = list(tools)
    namespace_of = {tool["name"]: tool.get("namespace") for tool in tools}
    rendered = render_tools(
        CodemodeTool(
            name=tool["name"],
            execute=_declared_only,
            description=tool.get("description"),
            input_schema=tool.get("input_schema"),
            output_schema=tool.get("output_schema"),
        )
        for tool in tools
    )
    return DiscoveryCatalog(
        tools=tuple(DiscoveryTool.of(item, namespace_of[item.tool.name]) for item in rendered),
        namespaces=tuple(namespaces),
    )


CONTENT = {
    "title": "McpContent",
    "type": "object",
    "properties": {"type": {"enum": ["text", "image"]}, "text": {"type": "string"}},
    "required": ["type"],
}


def result(structured: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"content": {"type": "array", "items": CONTENT}, "structuredContent": structured},
        "required": ["content"],
    }


CATALOG = make_catalog(
    [
        {
            "name": "mcp__github__get_release",
            "namespace": "mcp__github",
            "description": "Get the latest release of a repository. Drafts are left out.",
            "input_schema": {
                "type": "object",
                "properties": {"repo": {"type": "string", "description": "Repository, e.g. octo/cat."}},
                "required": ["repo"],
            },
            "output_schema": result(
                {
                    "type": "object",
                    "properties": {
                        "tag": {"type": "string"},
                        "author": {"type": "object", "properties": {"login": {"type": "string"}}},
                    },
                }
            ),
        },
        {
            "name": "mcp__github__list_issues",
            "namespace": "mcp__github",
            "description": "List issues of a repository.",
            "input_schema": {
                "type": "object",
                "properties": {"repo": {"type": "string"}, "state": {"enum": ["open", "closed"]}},
            },
            "output_schema": result({}),
        },
        {
            "name": "list_invoices",
            "namespace": "billing",
            "description": "List invoices of an account.\nPages hold 10; pass next_cursor for the next page.",
            "input_schema": {
                "type": "object",
                "properties": {"account": {"type": "string", "description": "Account slug"}},
                "required": ["account"],
            },
            "output_schema": {"type": "object", "properties": {"amount": {"type": "integer", "description": "Cents"}}},
        },
        {
            "name": "read",
            "description": "Read a file.",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    ],
    [
        DiscoveryNamespace("mcp__github", description="GitHub", instructions="Repositories are owner/name."),
        DiscoveryNamespace("billing", description="Invoices", aliases=("money",)),
    ],
)


def api(*names: Any, **kwargs: Any) -> str:
    return discover(CATALOG, "api", names, kwargs)


class TestDiscover:
    def test_shows_a_small_namespace_whole_under_its_header_in_any_spelling(self):
        text = api("GitHub")
        assert text == api("mcp__github")
        assert "# mcp__github\n# Repositories are owner/name." in text
        assert "# Get the latest release of a repository. Drafts are left out." in text
        assert (
            "await tools.mcp__github__get_release(\n"
            "    repo: str,  # Repository, e.g. octo/cat\n"
            ") -> {'content': list[McpContent], 'structuredContent': NotRequired[{'tag': NotRequired[str], "
            "'author': NotRequired[{'login': NotRequired[str]}]}]}"
        ) in text
        # A titled type is declared once per answer.
        assert len(re.findall(r"type McpContent = ", text)) == 1
        assert "tools.list_invoices(" in api("money")

    def test_shows_a_large_namespace_as_an_index_of_its_tool_names(self):
        many = make_catalog(
            (
                {
                    "name": f"big__tool_{index}",
                    "namespace": "big",
                    "description": f"Tool number {index} does a thing with a long description of what exactly it does.",
                    "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}},
                }
                for index in range(300)
            ),
            [DiscoveryNamespace("big")],
        )
        text = discover(many, "api", ("big",), {})
        assert re.match(
            r"# big\n# 300 tools, called as tools\.big__<name>\(arg=value, \.\.\.\)\. Signatures, several names at "
            r'once: api\("tool_0", "tool_1"\); search: api\(query="what you want to do", namespace="big"\)\.\n'
            r"tool_0, tool_1, ",
            text,
        )
        # Keywords that are neither a search nor a namespace, and a dict (pi's query object), say what api() takes.
        usage = (
            "# api() takes tool and namespace names, query= with optional namespace= and limit=, and namespace= alone"
        )
        assert discover(many, "api", (), {"limit": 3}) == usage
        assert discover(many, "api", ({"query": "tool_7"},), {}) == usage
        with pytest.raises(TypeError, match="api\\(\\) got an unexpected keyword argument 'tool'"):
            discover(many, "api", (), {"tool": "tool_7"})
        assert "tools.big__tool_7(" in discover(many, "api", ("tool_7",), {})

    def test_shows_tools_by_name_with_their_whole_description_and_field_notes(self):
        text = api("billing.list_invoices")
        assert text == api("list_invoices")
        assert "# List invoices of an account.\n# Pages hold 10; pass next_cursor for the next page." in text
        assert "-> {\n    'amount': NotRequired[int],  # Cents\n}" in text

    def test_never_shows_a_titled_type_with_less_detail_than_a_use_asks_for(self):
        note = f"The item's name, {'long ' * 40}end."
        item = {"title": "Item", "type": "object", "properties": {"name": {"type": "string", "description": note}}}
        shop = make_catalog(
            [
                {
                    "name": "shop_create",
                    "description": "Create an item.",
                    "input_schema": {"type": "object", "properties": {"item": item}},
                }
            ]
        )
        # The search hit shows short notes; the tool asked for by name in the same answer shows them whole.
        text = discover(shop, "api", ("create item", "shop_create"), {})
        assert f"  # {note[:-1]}\n" in text

    def test_finds_a_tool_by_its_name_within_its_namespace_and_every_tool_a_spelling_fits(self):
        def tool(name: str) -> dict[str, Any]:
            return {"name": name, "namespace": "notes", "description": f"{name}."}

        def find(catalog: DiscoveryCatalog, name: str) -> str:
            return discover(catalog, "api", (name,), {})

        namespaces = [DiscoveryNamespace("notes")]
        notes = make_catalog([tool("notes__list"), tool("notes__read")], namespaces)
        for name in ("notes.list", "Notes/list", "notes__list", "list"):
            assert find(notes, name) == "# notes\n# notes__list.\nawait tools.notes__list(**args: Any) -> Any"
        # The tool a spelling names by its full name wins: it is `notes__list`, not `list`.
        with_list = find(
            make_catalog([tool("notes__list"), tool("notes__read"), tool("list")], namespaces), "notes.list"
        )
        assert "tools.notes__list(" in with_list
        assert "tools.list(" not in with_list
        # A bare name that fits tools of several namespaces shows them all.
        books = {"name": "books__list", "namespace": "books", "description": "books__list."}
        shelves = make_catalog(
            [tool("notes__list"), tool("notes__read"), books], [*namespaces, DiscoveryNamespace("books")]
        )
        both = find(shelves, "list")
        assert "tools.notes__list(" in both
        assert "tools.books__list(" in both
        # `_` is no separator: `notes.list` does not name `notes_list`.
        single = make_catalog([tool("notes_list")], namespaces)
        assert '# no namespace or tool named "notes.list"' in find(single, "notes.list")

    def test_shows_parameters_that_cannot_be_keywords_as_the_dict_passed_with_two_stars(self):
        # pidrei-only: the stubs take `**args: Any` for these, but their names are what a call must get right.
        # Plain catalog tools, without stub declarations: `api()` does not need them.
        vector = DiscoveryTool(
            name="mcp__docs__vector",
            description="Search the docs by vector.",
            input_schema={
                "type": "object",
                "properties": {
                    "$vectorSearch": {"type": "array", "items": {"type": "number"}, "description": "Query vector."},
                    "limit": {"type": "integer"},
                },
                "required": ["$vectorSearch"],
            },
            namespace="mcp__docs",
        )
        others = (
            DiscoveryTool(name="mcp__docs__search", description="Search the docs.", namespace="mcp__docs"),
            DiscoveryTool(name="mcp__docs__search_all", description="Search all docs.", namespace="mcp__docs"),
        )
        docs = DiscoveryCatalog(tools=(*others, vector), namespaces=(DiscoveryNamespace("mcp__docs"),))
        assert discover(docs, "api", ("mcp__docs__vector",), {}) == (
            "# mcp__docs\n"
            "# Search the docs by vector.\n"
            "await tools.mcp__docs__vector(**{\n"
            "    '$vectorSearch': list[float],  # Query vector\n"
            "    'limit': NotRequired[int],\n"
            "}) -> Any"
        )
        # Past the first hits, the names alone.
        found = discover(docs, "api", (), {"query": "search"})
        assert "\nmcp__docs__vector(**{'$vectorSearch': ..., 'limit': None})  # Search the docs by vector.\n" in found
        # An input without properties to show stays open.
        assert "await tools.mcp__docs__search(**args: Any) -> Any" in found

    def test_searches_showing_the_first_hits_as_signatures_and_the_rest_one_line_each(self):
        text = api(query="repository issues release invoices file")
        assert '# best matches for "repository issues release invoices file"' in text
        assert '# full signatures: api("<name>")' in text
        assert re.search(r"\n\w+\([\w=, ]*\)  # ", text)
        assert '# no namespace or tool named "latest release"; searching instead' in api("latest release")
        assert api(namespace="billing") == api("billing")
        # A search within a namespace small enough to show whole shows it whole.
        assert api(query="invoices", namespace="billing") == api("billing")
        assert api(query="x", namespace="nope") == '# no namespace named "nope"'

    def test_shows_a_search_hits_short_description_whole(self):
        assert "# List invoices of an account.\n# Pages hold 10; pass next_cursor for the next page." in api(
            query="invoices account", limit=1
        )

    def test_outlines_outputs_in_search_hits(self):
        text = api(query="latest release", limit=1)
        assert "'structuredContent': NotRequired[{'tag': NotRequired[str], 'author': NotRequired[{…}]}]" in text

    def test_leaves_the_namespaces_own_text_out_when_searching_within_it(self):
        # Every github tool shares the word "repositories" of the instructions; within the namespace it decides nothing.
        found = discover(CATALOG, "search_tools", ("drafts",), {"namespace": "github"})
        assert [tool["name"] for tool in found] == ["mcp__github__get_release"]
        assert discover(CATALOG, "search_tools", ("owner name",), {"namespace": "github"}) == []

    def test_keeps_answering_search_tools_describe_tool_and_describe_namespace(self):
        assert "codemode tool declaration:" in discover(CATALOG, "describe_tool", ("read",), {})
        assert discover(CATALOG, "describe_tool", ("nope",), {}) is None
        assert discover(CATALOG, "describe_namespace", ("money",), {}) == {
            "name": "billing",
            "description": "Invoices",
            "tools": ["list_invoices"],
        }
        with pytest.raises(TypeError, match=re.escape("search_tools() expects a query string")):
            discover(CATALOG, "search_tools", (1,), {})


def section_tool(name: str, description: str, namespace: str | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "input_schema": {"type": "object", "properties": {}},
        "output_schema": {"type": "string"},
        "namespace": namespace,
    }


SECTION_CATALOG = make_catalog(
    [
        section_tool("read_notes", "Read notes."),
        *(section_tool(f"mcp__github__{suffix}", f"GitHub {suffix}.", "mcp__github") for suffix in ("a", "b", "c")),
        section_tool("mcp__docs__search", "Search docs.", "mcp__docs"),
        section_tool("mcp__docs__long", "Long " * 200, "mcp__docs"),
    ],
    [
        DiscoveryNamespace("mcp__github", description="GitHub server", instructions="Long usage guide."),
        DiscoveryNamespace("mcp__docs"),
    ],
)


class TestCodemodeSection:
    def test_lists_tool_names_and_namespaces_without_instructions_with_a_zero_budget(self):
        assert codemode_section(SECTION_CATALOG, 0) == (
            "Tools scripts can call: read_notes\n"
            'Namespaces of tools scripts can call; a namespace is not a tool, api("<namespace>") shows its tools:\n'
            "- mcp__docs\n"
            "- mcp__github: GitHub server"
        )

    def test_fills_the_budget_round_robin_cheapest_first(self):
        # Each small declaration costs 35 to 39 tokens: one tool per group, then one more.
        section = codemode_section(SECTION_CATALOG, 170) or ""
        assert "### `read_notes`" in section
        assert "Tools scripts can call:" not in section
        assert "- mcp__docs\n\n### `mcp__docs__search`" in section
        assert "### `mcp__docs__long`" not in section
        assert "- mcp__github: GitHub server\n\n### `mcp__github" in section
        assert codemode_section(SECTION_CATALOG, 170) == section

    def test_shortens_namespace_descriptions_to_fit_keeping_every_name(self):
        many = DiscoveryCatalog(
            namespaces=tuple(DiscoveryNamespace(f"ns{index}", description="x" * 400) for index in range(100))
        )
        lines = (codemode_section(many, 0) or "").split("\n")[1:]
        assert len(lines) == 100
        assert len("\n".join(lines)) <= 4096
        assert re.fullmatch(r"- ns99: x+…", lines[99])

    def test_marks_a_pending_namespace_without_tools_as_connecting_in_the_section_api_and_searches(self):
        note = "connecting: its tools are not listed yet; a call to one by name waits for it"
        pending = make_catalog(
            [section_tool("mcp__docs__search", "Search.", "mcp__docs")],
            [
                DiscoveryNamespace("mcp__blender", description="Blender", pending=True),
                # Pending with a tool already there: not marked.
                DiscoveryNamespace("mcp__docs", pending=True),
            ],
        )
        section = codemode_section(pending, 0) or ""
        assert f"- mcp__blender ({note}): Blender" in section
        assert re.search(r"^- mcp__docs$", section, re.MULTILINE)
        assert discover(pending, "api", ("mcp__blender",), {}) == f"# mcp__blender ({note})"
        assert (
            "# not searched, still connecting: mcp__blender; look again in a later script, or call a tool by name"
            in discover(pending, "api", (), {"query": "search"})
        )

    def test_names_the_namespaces_a_lookup_reads_not_those_a_search_across_namespaces_would(self):
        def named(name: DiscoveryGlobal, *args: Any, **kwargs: Any) -> list[str]:
            return [namespace.name for namespace in named_namespaces(SECTION_CATALOG, name, args, kwargs)]

        assert named("api", "docs", "mcp__docs__search", query="q") == ["mcp__docs"]
        assert named("api", query="q", namespace="github") == ["mcp__github"]
        assert named("api", "Docs.Search") == ["mcp__docs"]
        assert named("api", "search the docs") == []
        assert named("search_tools", "q") == []
        assert named("search_tools", "q", namespace="docs") == ["mcp__docs"]
        assert named("describe_tool", "mcp__docs__search") == ["mcp__docs"]
        assert named("describe_namespace", "GitHub") == ["mcp__github"]

    def test_shows_inline_tools_whatever_the_budget_and_nothing_for_an_empty_catalog(self):
        section = codemode_section(SECTION_CATALOG, 0, {"mcp__docs__long"}) or ""
        assert "- mcp__docs\n\n### `mcp__docs__long`" in section
        assert "### `mcp__docs__search`" not in section
        assert codemode_section(DiscoveryCatalog(), 1000) is None
