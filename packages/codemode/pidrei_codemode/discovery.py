"""Mirror of pi codemode src/discovery.ts.

Tool discovery for code mode hosts: what the model is told up front (the
tool's description and the `codemode` prompt section listing namespaces), and
the answers of the discovery globals and of a host's tool search over one
catalog of tools and namespaces. `api(...)` is the one scripts are told about;
`search_tools()`, `describe_tool()` and `describe_namespace()` keep answering
for scripts written against them.

`api()` answers in a compact Python notation of its own (pi's answers in
compact TypeScript): every type as Python's typing writes it, an object as the
dict a functional `TypedDict` takes (quoted keys, `NotRequired[...]`), on one
line unless a member has a note, which is then a trailing `# note` on the
member's own line. A tool is its description as `#` lines, then
`await tools.<id>(<parameters>) -> <result>`, its parameters as the stubs
render them, or as the dict passed with `**` when their names cannot be
keywords. Lists show the first sentence of a description and short notes,
and the whole description when a tool is asked for by name. A namespace too
large to show whole is shown as an index of its tool names.

Hosts that show stub declarations (`describe_tool()`, `search_tools()`, the
section) fill each catalog tool's `sample` from their one `render_tools` pass,
so those declarations name the stubs' types. Searching does not need it.
"""

import json
import keyword
import math
import re
from collections.abc import Iterable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any, Literal

from .declarations import INDENT, RenderedTool, _literal, _union, input_parameters, resolve_schema_ref
from .names import is_identifier, to_codemode_identifier
from .ranking import SearchDocument, rank_documents, tool_search_text
from .types import CodemodeJsonSchema


@dataclass(frozen=True, slots=True)
class DiscoveryTool:
    """A tool in a `DiscoveryCatalog`: its declaration and the name of its
    namespace. `sample` is its stub declaration (`RenderedTool.sample`), filled
    in by hosts that rendered the tools with the stubs; `search_tools()`,
    `describe_tool()` and `codemode_section()` show it. Searching and `api()`
    do not need it."""

    name: str
    description: str | None = None
    input_schema: CodemodeJsonSchema | None = None
    output_schema: CodemodeJsonSchema | None = None
    namespace: str | None = None
    sample: str | None = None

    @property
    def identifier(self) -> str:
        """`tools.<identifier>` in scripts, as `render_tools` names the tool."""
        return to_codemode_identifier(self.name)

    @staticmethod
    def of(rendered: RenderedTool, namespace: str | None = None) -> DiscoveryTool:
        """A rendered tool with its stub declaration."""
        tool = rendered.tool
        return DiscoveryTool(
            name=tool.name,
            description=tool.description,
            input_schema=tool.input_schema,
            output_schema=tool.output_schema,
            namespace=namespace,
            sample=rendered.sample,
        )


@dataclass(frozen=True, slots=True)
class DiscoveryNamespace:
    """A namespace in a `DiscoveryCatalog`. `aliases` are other names scripts
    may look it up by. `pending`: its tools may still arrive (an MCP server
    connecting), so a script may call them before they are listed
    (`CodemodeSandbox.execute`'s `pending_namespaces`); while the catalog has
    none of them, it is listed as connecting."""

    name: str
    description: str | None = None
    instructions: str | None = None
    aliases: tuple[str, ...] = ()
    pending: bool = False


@dataclass(frozen=True, slots=True)
class DiscoveryCatalog:
    """What the discovery globals answer from: the tools a script can call and the namespaces they belong to."""

    tools: tuple[DiscoveryTool, ...] = ()
    namespaces: tuple[DiscoveryNamespace, ...] = ()


# The discovery globals `discover` answers.
DISCOVERY_GLOBALS = ("api", "search_tools", "describe_tool", "describe_namespace")

type DiscoveryGlobal = Literal["api", "search_tools", "describe_tool", "describe_namespace"]

# The types the discovery globals' signatures name that are not built in, for the sandbox's stubs.
DISCOVERY_STUBS = """class NamespaceInfo(TypedDict):
    name: str
    description: NotRequired[str]
    instructions: NotRequired[str]
    tools: list[str]"""

# The discovery globals' parameter lists and return types in the stubs.
DISCOVERY_SIGNATURES: Mapping[str, str] = {
    "api": "(*names: str, query: str | None = None, namespace: str | None = None, limit: int | None = None) -> str",
    "search_tools": "(query: str, limit: int = 8, namespace: str | None = None) -> list[ToolInfo]",
    "describe_tool": "(name: str) -> str | None",
    "describe_namespace": "(name: str) -> NamespaceInfo | None",
}

# Results of `search_tools()` unless it says `limit`.
_DEFAULT_SEARCH_LIMIT = 8

# The keywords each global takes after its positional names; `api()` takes any number of names.
_PARAMETERS: Mapping[str, tuple[str, ...]] = {
    "api": ("query", "namespace", "limit"),
    "search_tools": ("query", "limit", "namespace"),
    "describe_tool": ("name",),
    "describe_namespace": ("name",),
}


def discover(catalog: DiscoveryCatalog, name: DiscoveryGlobal, args: Sequence[Any], kwargs: Mapping[str, Any]) -> Any:
    """Answer a call of discovery global `name` with the script's positional
    and keyword arguments. Raises for invalid arguments, with Python's errors
    for arguments the global does not take."""
    match name:
        case "api":
            for key in kwargs:
                if key not in _PARAMETERS["api"]:
                    raise TypeError(f"api() got an unexpected keyword argument {key!r}")
            return _answer_api(catalog, args, kwargs.get("query"), kwargs.get("namespace"), kwargs.get("limit"))
        case "search_tools":
            bound = _bind(name, args, kwargs)
            return _search_tools(catalog, bound.get("query"), bound.get("limit"), bound.get("namespace"))
        case "describe_tool":
            return _describe_tool(catalog, _bind(name, args, kwargs).get("name"))
        case "describe_namespace":
            return _describe_namespace(catalog, _bind(name, args, kwargs).get("name"))


def _bind(name: str, args: Sequence[Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments a global was called with, by parameter name (only those
    given), with Python's errors for arguments it does not take."""
    parameters = _PARAMETERS[name]
    if len(args) > len(parameters):
        raise TypeError(f"{name}() takes at most {len(parameters)} arguments ({len(args)} given)")
    bound = dict(zip(parameters, args, strict=False))
    for key, value in kwargs.items():
        if key not in parameters:
            raise TypeError(f"{name}() got an unexpected keyword argument {key!r}")
        if key in bound:
            raise TypeError(f"{name}() got multiple values for argument {key!r}")
        bound[key] = value
    return bound


def codemode_description(*, type_check: bool) -> str:
    """The code mode tool's description, the same for every conversation: the
    script environment and `api()`. Its type-check paragraph is shown only
    when scripts are type-checked. Hosts append their extras (the `models`
    API, a docs path) and list the tools in the `codemode` prompt section
    (`codemode_section`)."""
    paragraphs = [
        (
            "Run Python in a sandbox: the input is raw Python (not JSON, no code fence), and top-level `await` works. "
            "Tools are `await tools.<name>(arg=value, ...)`, keyword arguments only: the tools you are offered, and "
            "the tools and namespaces in the `codemode` section. Calls return JSON values, or a `str` for tools "
            "without an output type, and raise on failure, unless a tool with an output type returns a value "
            "reporting it (check its fields). Only the value of a final expression line and what you `text()` comes "
            "back, so filter, join and count inside the script."
        ),
        (
            "Before first use, a final line `await api(...)` shows APIs: a namespace (signatures, or its tool names "
            "when it is large), tools by name (with their whole documentation), or "
            '`query="what you want to do", namespace=...` to search. Ask for everything you need in one call; "…" '
            "marks text cut short."
        ),
        (
            "The interpreter supports a subset of Python: no third-party packages, file system, network, "
            "environment, subprocesses, or sleep (reach files, commands and the network through tools); no `yield`, "
            "`del`, class inheritance (so no custom exception classes), or `asyncio.create_task`."
        ),
    ]
    if type_check:
        paragraphs.append(
            "The script is type-checked against the declarations before it runs; a script that fails the check "
            "does not run."
        )
    paragraphs.append(
        "Also: `print()`, `image(data_url_or_image_block)`, `exit()`, `store(key, value)`/`load(key)` across calls, "
        "`await all_settled(*calls)` (every call's outcome; `asyncio.gather()` raises on the first failure), "
        "`has_tool(name)`, `await call_tool(name, **args)`, an optional first line "
        '`# @options: {"max_output_tokens": 10000, "timeout_ms": 60000}`.'
    )
    return "\n".join(paragraphs)


# How a pending namespace without listed tools is marked where it is listed: what a script can do about it.
PENDING_NOTE = "connecting: its tools are not listed yet; a call to one by name waits for it"

# Characters per token when estimating the cost of a declaration in the `codemode` section.
_CHARS_PER_TOKEN = 4

# Characters of the namespace lines together. Descriptions shrink evenly to
# fit, as the coding agent's MCP server list does, so hundreds of namespaces do
# not flood the prompt; names are always listed.
_NAMESPACE_LINES_CHARS = 4096


@dataclass(frozen=True, slots=True)
class _SectionEntry:
    """A tool's declaration in the `codemode` section, and its estimated tokens."""

    name: str
    identifier: str
    text: str
    cost: int


def codemode_section(catalog: DiscoveryCatalog, budget: float, inline: AbstractSet[str] = frozenset()) -> str | None:
    """The `codemode` prompt section: the names of the catalog's tools without
    a namespace, then the catalog's namespaces by name, one line each with its
    description. Declarations follow (tools without a namespace first, then
    each namespace's under its line) as far as `budget` (estimated tokens)
    allows, and always for the tools in `inline`; a tool shown with its
    declaration is not named. Hosts pick the tools and namespaces; None when
    there are none."""
    if not catalog.tools and not catalog.namespaces:
        return None
    # pi sorts with `localeCompare`: case-insensitive first, as the `mcp_servers` section orders its servers.
    namespaces = sorted(catalog.namespaces, key=lambda namespace: (namespace.name.lower(), namespace.name))
    ungrouped: list[_SectionEntry] = []
    groups: dict[str, list[_SectionEntry]] = {namespace.name: [] for namespace in namespaces}
    for tool in catalog.tools:
        identifier = tool.identifier
        heading = f"### `{identifier}`" if identifier == tool.name else f"### `{identifier}` (`{tool.name}`)"
        text = f"{heading}\n{(tool.sample or '').strip()}"
        group = groups.get(tool.namespace) if tool.namespace is not None else None
        (group if group is not None else ungrouped).append(
            _SectionEntry(tool.name, identifier, text, math.ceil(len(text) / _CHARS_PER_TOKEN))
        )
    budgeted = [[entry for entry in entries if entry.name not in inline] for entries in [ungrouped, *groups.values()]]
    shown = _select_declarations(budgeted, budget) | set(inline)

    def declarations(entries: Sequence[_SectionEntry]) -> list[str]:
        return [f"\n{entry.text}\n" for entry in entries if entry.name in shown]

    lines = declarations(ungrouped)
    unlisted = [entry for entry in ungrouped if entry.name not in shown]
    if unlisted:
        lines.append(f"Tools scripts can call: {', '.join(entry.identifier for entry in unlisted)}")
    if namespaces:
        lines.append(
            'Namespaces of tools scripts can call; a namespace is not a tool, api("<namespace>") shows its tools:'
        )
    heads = [
        f"{namespace.name} ({PENDING_NOTE})" if _is_connecting(namespace, groups[namespace.name]) else namespace.name
        for namespace in namespaces
    ]
    # Each description also takes a ": " separator.
    names = sum(len(head) + 3 for head in heads)
    per_line = (_NAMESPACE_LINES_CHARS - names) // max(len(namespaces), 1) - 2
    for namespace, head in zip(namespaces, heads, strict=True):
        whole = re.sub(r"\s+", " ", (namespace.description or "").strip())
        if len(whole) <= per_line:
            summary = whole
        else:
            summary = f"{whole[: per_line - 1].rstrip()}…" if per_line > 1 else ""
        lines.append(f"- {head}{f': {summary}' if summary else ''}")
        lines.extend(declarations(groups[namespace.name]))
    return "\n".join(lines)


def _is_connecting(namespace: DiscoveryNamespace, tools: Sequence[Any]) -> bool:
    """Whether a namespace shows as connecting: it is pending and none of its tools are there yet."""
    return namespace.pending and not tools


def named_namespaces(
    catalog: DiscoveryCatalog, name: DiscoveryGlobal, args: Sequence[Any], kwargs: Mapping[str, Any]
) -> list[DiscoveryNamespace]:
    """The namespaces a call of discovery global `name` names, for a host to
    wait for those still pending before it answers: a namespace or a
    namespace's tool by name (`api("blender")`, `api("blender.render")`,
    `describe_tool("mcp__blender__render")`), or the namespace of a search
    within one (`namespace=`). A search across namespaces names none: it
    answers from what is there, listing the connecting namespaces it could not
    search. Arguments the global does not take name nothing: `discover` raises
    for them."""
    named: list[DiscoveryNamespace] = []

    def by_name(value: Any) -> None:
        if not isinstance(value, str):
            return
        wanted = _loose_name(value)
        for namespace in catalog.namespaces:
            aliases = [_loose_name(alias) for alias in (namespace.name, *namespace.aliases)]
            if any(wanted == alias or wanted.startswith(f"{alias}__") for alias in aliases) and namespace not in named:
                named.append(namespace)

    match name:
        case "api":
            # A dict among the names is no query here (it gets the line that says what `api()` takes).
            for arg in _flatten(args):
                by_name(arg)
            by_name(kwargs.get("namespace"))
        case "search_tools" | "describe_tool" | "describe_namespace":
            try:
                bound = _bind(name, args, kwargs)
            except TypeError:
                return []
            by_name(bound.get("namespace" if name == "search_tools" else "name"))
    return named


def _select_declarations(groups: Sequence[Sequence[_SectionEntry]], budget: float) -> set[str]:
    """The declarations that fit the budget: in each round every group (tools
    without a namespace first, then namespaces by name) places its cheapest
    remaining tool; a group whose next tool does not fit drops out while the
    others continue. Every namespace is represented before any namespace is
    complete."""
    queues = [sorted(entries, key=lambda entry: entry.cost) for entries in groups]
    shown: set[str] = set()
    remaining = budget
    active = [queue for queue in queues if queue]
    while active:
        still_active = []
        for queue in active:
            entry = queue[0]
            if entry.cost > remaining:
                continue
            remaining -= entry.cost
            shown.add(entry.name)
            queue.pop(0)
            if queue:
                still_active.append(queue)
        active = still_active
    return shown


def _is_positive_integer(value: Any) -> bool:
    """Whether a `limit` is a whole number above zero, like JavaScript's
    `Number.isInteger(value) && value > 0` (so `3.0` is one)."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value > 0
    return isinstance(value, float) and value.is_integer() and value > 0


def _search_tools(catalog: DiscoveryCatalog, query: Any, limit: Any, namespace: Any) -> list[dict[str, str]]:
    """`search_tools(query, limit=8, namespace=None)`: the best matches, each with its declaration."""
    if not isinstance(query, str):
        raise TypeError("search_tools() expects a query string")
    limit = _DEFAULT_SEARCH_LIMIT if limit is None else limit
    if not _is_positive_integer(limit):
        raise ValueError("search_tools() limit must be a positive integer")
    if namespace is not None and not isinstance(namespace, str):
        raise TypeError("search_tools() namespace must be a string")
    within = _find_namespaces(catalog, namespace) if namespace else None
    return [
        {"name": tool.identifier, "description": tool.sample or ""}
        for tool in search_catalog(catalog, query, int(limit), within)
    ]


def _describe_tool(catalog: DiscoveryCatalog, name: Any) -> str | None:
    """`describe_tool(name)`: the tool's declaration, or None. Scripts name the
    tool by its identifier, the only form they call it by (pi's also accepts
    the tool name)."""
    if not isinstance(name, str):
        raise TypeError("describe_tool() expects a tool name")
    tool = next((candidate for candidate in catalog.tools if candidate.identifier == name), None)
    return (tool.sample or "") if tool is not None else None


def _describe_namespace(catalog: DiscoveryCatalog, name: Any) -> dict[str, Any] | None:
    """`describe_namespace(name)`: the namespace with its instructions and the identifiers of its tools, or None."""
    if not isinstance(name, str):
        raise TypeError("describe_namespace() expects a namespace name")
    identifier = to_codemode_identifier(name)
    namespace = next(
        (
            candidate
            for candidate in catalog.namespaces
            if any(
                alias == name or to_codemode_identifier(alias) == identifier
                for alias in (candidate.name, *candidate.aliases)
            )
        ),
        None,
    )
    if namespace is None:
        return None
    info: dict[str, Any] = {"name": namespace.name}
    if namespace.description:
        info["description"] = namespace.description
    if namespace.instructions:
        info["instructions"] = namespace.instructions
    info["tools"] = [tool.identifier for tool in _tools_of(catalog, namespace)]
    return info


def search_catalog(
    catalog: DiscoveryCatalog, query: str, limit: int, within: Sequence[DiscoveryNamespace] | None = None
) -> list[DiscoveryTool]:
    """The `limit` best matches for `query` among the catalog's tools, best
    first (BM25 over names, descriptions, parameters and namespace text),
    among the tools of `within` when given. Within one namespace its text is
    left out: every candidate shares it, so its words would match every tool
    instead of telling them apart. A host's own tool search (`tool_search`)
    ranks with it, as `search_tools()` and `api()` do."""
    namespaces = {namespace.name: namespace for namespace in catalog.namespaces}
    pool = (
        list(catalog.tools)
        if within is None
        else [tool for tool in catalog.tools if any(namespace.name == tool.namespace for namespace in within)]
    )
    documents = []
    for tool in pool:
        namespace = namespaces.get(tool.namespace) if within is None and tool.namespace is not None else None
        namespace_text = (
            " ".join([namespace.name, namespace.description or "", namespace.instructions or ""])
            if namespace is not None
            else ""
        )
        documents.append(SearchDocument(name=tool.name, text=tool_search_text(tool), namespace_text=namespace_text))
    return [next(tool for tool in pool if tool.name == name) for name in rank_documents(query, documents, limit)]


def _tools_of(catalog: DiscoveryCatalog, namespace: DiscoveryNamespace) -> list[DiscoveryTool]:
    return [tool for tool in catalog.tools if tool.namespace == namespace.name]


def _loose_name(name: str) -> str:
    """A name as models write it: lowercase, `.` and `/` as `__`, other
    characters invalid in identifiers as `_`, without a leading `mcp__`.
    `GitHub`, `mcp__github` and `github` are one name; `github.get_me` is
    `github__get_me`. Lowercased before it is made an identifier, so a keyword
    gets its `_` whatever its case."""
    return to_codemode_identifier(re.sub(r"[./]", "__", name.strip()).lower()).removeprefix("mcp__")


def _find_namespaces(catalog: DiscoveryCatalog, name: str) -> list[DiscoveryNamespace]:
    """The namespaces `name` names, in any spelling (see `_loose_name`), by their name or an alias."""
    wanted = _loose_name(name)
    return [
        namespace
        for namespace in catalog.namespaces
        if any(_loose_name(alias) == wanted for alias in (namespace.name, *namespace.aliases))
    ]


# Tools a bare name may mean (`get_me` for `mcp__github__get_me`) are listed up to this many.
_MAX_NAME_MATCHES = 5


def _find_tools(catalog: DiscoveryCatalog, name: str) -> list[DiscoveryTool]:
    """The tools `name` names: the tool it names by its full name in any
    spelling (`notes.list` for `notes__list`); else every tool it names with
    its namespace in front (`billing.list_invoices` for `list_invoices` in
    namespace `billing`); else tools whose name ends in `__<name>` (`get_me`
    for `mcp__github__get_me`), so a spelling that fits several tools shows
    them all."""
    wanted = _loose_name(name)
    named = [tool for tool in catalog.tools if _loose_name(tool.name) == wanted]
    if named:
        return named
    prefixed = [
        tool
        for tool in catalog.tools
        if tool.namespace is not None and wanted == f"{_loose_name(tool.namespace)}__{_loose_name(tool.name)}"
    ]
    if prefixed:
        return prefixed
    # A keyword has its `_` only as a whole name: `import` is `import_`, while `mcp__records__import` ends in
    # `__import`.
    escaped = wanted.endswith("_") and keyword.iskeyword(wanted[:-1])
    suffixes = (f"__{wanted}", f"__{wanted[:-1]}") if escaped else (f"__{wanted}",)
    return [tool for tool in catalog.tools if _loose_name(tool.name).endswith(suffixes)][:_MAX_NAME_MATCHES]


# Results of an `api()` search unless it says `limit`.
_API_SEARCH_LIMIT = 6
# Search results after this many are one line each.
_FULL_SEARCH_HITS = 2
# A namespace whose signatures are longer than this many characters is shown as an index of its tool names.
_NAMESPACE_BUDGET = 6000
# Namespace instructions longer than this are not shown in answers.
_INSTRUCTIONS_CHARS = 400


def _answer_api(catalog: DiscoveryCatalog, names: Sequence[Any], query: Any, namespace: Any, limit: Any) -> str:
    """`api(*names, query=None, namespace=None, limit=None)`: each name is a
    namespace (its signatures, or an index of its tools when large), a tool
    (its whole documentation), or a string that names nothing (a search for
    it); names may be written in any spelling (see `_loose_name`). Then
    `query` is a search, within `namespace` when given, and `namespace`
    without a query shows the namespace. pi takes several
    `{ query, namespace?, limit? }` objects; here a call makes one scoped
    search, and a script calls `api()` again for another one.

    The keywords are read leniently, as pi reads its objects: a `query` that
    is not a string is none, a `namespace` that is not a string is none, and
    a `limit` that is not a number above zero is the default. A list among the
    names is flattened (pi's `args.flat()`); a dict among them, pi's query
    object, gets the line that says what `api()` takes."""
    answer = _Answer(catalog)
    for arg in _flatten(names):
        if isinstance(arg, dict):
            answer.line(_API_USAGE)
            continue
        name = arg if isinstance(arg, str) else str(arg)
        namespaces = _find_namespaces(catalog, name)
        if namespaces:
            for found in namespaces:
                answer.namespace_view(found)
            continue
        tools = _find_tools(catalog, name)
        if tools:
            answer.tools(tools)
        else:
            answer.line(f'# no namespace or tool named "{name}"; searching instead')
            answer.search(name, None, _API_SEARCH_LIMIT)
    if query is not None or namespace is not None or limit is not None:
        query = query.strip() if isinstance(query, str) else ""
        namespace = namespace if isinstance(namespace, str) else None
        is_number = isinstance(limit, int | float) and not isinstance(limit, bool)
        limit = math.ceil(limit) if is_number and limit > 0 else _API_SEARCH_LIMIT
        if query != "":
            answer.search(query, namespace, limit)
        elif namespace is not None:
            answer.namespace(namespace)
        else:
            answer.line(_API_USAGE)
    return answer.text()


_API_USAGE = "# api() takes tool and namespace names, query= with optional namespace= and limit=, and namespace= alone"

# How much of a tool a signature shows. `summary`: the first sentence and
# short notes, outputs outlined. `hit`: a summary with the whole description
# when it is short, since models act on a search hit without asking for more.
type _Detail = Literal["summary", "hit", "full"]

# A search hit's description up to this many characters is shown whole.
_HIT_DESCRIPTION_CHARS = 600


class _Answer:
    """One `api()` answer: its blocks, the namespace headers already shown, and the named types it declares."""

    def __init__(self, catalog: DiscoveryCatalog) -> None:
        self._catalog = catalog
        self._blocks: list[str] = []
        self._headers: set[str] = set()
        self._types = _TypeWriter()

    def line(self, text: str) -> None:
        self._blocks.append(text)

    def namespace(self, name: str) -> None:
        namespaces = _find_namespaces(self._catalog, name)
        if not namespaces:
            self.line(f'# no namespace named "{name}"')
        for namespace in namespaces:
            self.namespace_view(namespace)

    def namespace_view(self, namespace: DiscoveryNamespace) -> None:
        """A namespace: whole documentation when it fits the budget, else its signatures, else an index of its tools."""
        if self._fitting(namespace, "full") or self._fitting(namespace, "summary"):
            return
        tools = _tools_of(self._catalog, namespace)
        header = self._header(namespace.name)
        prefix = f"{namespace.name}__"
        names = [tool.name.removeprefix(prefix) for tool in tools]
        # Spelled out, since models read `api("x", ...)` as a namespace followed by a tool, or by arguments.
        called = (
            f", called as tools.{to_codemode_identifier(prefix)}<name>(arg=value, ...)"
            if all(tool.name.startswith(prefix) for tool in tools)
            else ""
        )
        examples = ", ".join(json.dumps(name, ensure_ascii=False) for name in names[:2])
        lines = [
            header,
            (
                f"# {len(tools)} tools{called}. Signatures, several names at once: api({examples}); "
                f'search: api(query="what you want to do", namespace="{namespace.name}").'
            ),
            ", ".join(names),
        ]
        self._blocks.append("\n".join(line for line in lines if line))

    def _fitting(self, namespace: DiscoveryNamespace, detail: _Detail) -> bool:
        """Adds the namespace's tools at `detail` when they fit the budget; whether they did."""
        types = self._types.fork()
        shown = namespace.name in self._headers
        tools = [_signature(tool, detail, types) for tool in _tools_of(self._catalog, namespace)]
        text = "\n".join(part for part in (self._header(namespace.name), *tools) if part)
        if len(text) > _NAMESPACE_BUDGET:
            if not shown:
                self._headers.discard(namespace.name)
            return False
        self._types.adopt(types)
        self._blocks.append(text)
        return True

    def tools(self, tools: Sequence[DiscoveryTool]) -> None:
        """Tools asked for by name, with their whole documentation, under their namespaces' headers."""
        self._blocks.append(
            "\n".join(
                "\n".join(
                    part for part in (self._header(tool.namespace), _signature(tool, "full", self._types)) if part
                )
                for tool in tools
            )
        )

    def search(self, query: str, namespace: str | None, limit: int) -> None:
        """The best matches: the first few as signatures, the rest one line
        each. Within namespaces small enough to show whole, the namespaces with
        their whole documentation instead: as cheap, and a first sentence can
        leave out what a call must get right."""
        within = None if namespace is None else _find_namespaces(self._catalog, namespace)
        if within:
            answer = _Answer(self._catalog)
            if all(answer._fitting(candidate, "full") for candidate in within):
                for candidate in within:
                    self._fitting(candidate, "full")
                return
        where = "" if namespace is None else f" in {namespace}"
        found = [] if within == [] or query == "" else search_catalog(self._catalog, query, limit, within)
        if not found:
            self.line(f'# no namespace named "{namespace}"' if within == [] else f'# nothing matches "{query}"{where}')
            if within != []:
                self._unsearched(within)
            return
        lines = [f'# best matches for "{query}"{where}']
        for index, tool in enumerate(found):
            header = self._header(tool.namespace) if index < _FULL_SEARCH_HITS else ""
            if header:
                lines.append(header)
            lines.append(_signature(tool, "hit", self._types) if index < _FULL_SEARCH_HITS else _brief(tool))
        if len(found) > _FULL_SEARCH_HITS:
            lines.append('# full signatures: api("<name>")')
        self._blocks.append("\n".join(lines))
        self._unsearched(within)

    def _unsearched(self, within: Sequence[DiscoveryNamespace] | None) -> None:
        """The connecting namespaces a search could not search, among `within` or all."""
        connecting = [
            namespace
            for namespace in (within if within is not None else self._catalog.namespaces)
            if _is_connecting(namespace, _tools_of(self._catalog, namespace))
        ]
        if not connecting:
            return
        names = ", ".join(namespace.name for namespace in connecting)
        self.line(f"# not searched, still connecting: {names}; look again in a later script, or call a tool by name")

    def _header(self, name: str | None) -> str:
        """`# <namespace>` and its instructions, the first time the answer
        mentions the namespace; else empty. Long instructions are left to
        `describe_namespace()`."""
        if name is None or name in self._headers:
            return ""
        self._headers.add(name)
        namespace = next((candidate for candidate in self._catalog.namespaces if candidate.name == name), None)
        connecting = namespace is not None and _is_connecting(namespace, _tools_of(self._catalog, namespace))
        title = f"# {name} ({PENDING_NOTE})" if connecting else f"# {name}"
        instructions = namespace.instructions if namespace is not None else None
        text = re.sub(r"\s+", " ", instructions).strip() if instructions else ""
        if not text:
            return title
        if len(text) > _INSTRUCTIONS_CHARS:
            return f'{title} (instructions: describe_namespace("{name}"))'
        return f"{title}\n# {text}"

    def text(self) -> str:
        return "\n\n".join([*self._types.declarations(), *self._blocks])


def _signature(tool: DiscoveryTool, detail: _Detail, types: _TypeWriter) -> str:
    """A tool as `api()` shows it: its description as `#` lines, then
    `await tools.<id>(<parameters>) -> <result>`. A summary shows the
    description's first sentence, marked `…` when there is more, and outputs
    two levels deep; a hit shows a short description whole."""
    description = (tool.description or "").strip()
    first = _first_sentence(description)
    whole = detail == "full" or (detail == "hit" and len(description) <= _HIT_DESCRIPTION_CHARS)
    lines = re.split(r"\r?\n", description) if whole else [f"{first} …" if len(first) < len(description) else first]
    type_detail = "full" if detail == "full" else "summary"
    arguments = types.arguments(tool.input_schema, type_detail)
    output = "Any" if tool.output_schema is None else types.render(tool.output_schema, type_detail, "output")
    call = f"await tools.{tool.identifier}({arguments}) -> {output}"
    return "\n".join([*(f"# {line}" for line in lines if line.strip()), call])


def _properties(schema: Any) -> Mapping[str, Any] | None:
    """The properties of an input schema that has some."""
    properties = schema.get("properties") if isinstance(schema, Mapping) else None
    return properties if isinstance(properties, Mapping) and properties else None


def _brief(tool: DiscoveryTool) -> str:
    """A search hit past the first few: `name(a, b=None)  # summary`, or
    `name(**{'$a': ..., 'b': None})` when the parameters cannot be keywords."""
    parameters = input_parameters(tool.input_schema)
    properties = _properties(tool.input_schema)
    if parameters is not None:
        names = ", ".join(
            parameter.name if parameter.required else f"{parameter.name}=None" for parameter in parameters
        )
    elif properties is not None:
        schema = tool.input_schema
        required = set(schema["required"]) if isinstance(schema.get("required"), list) else set()  # type: ignore[union-attr]
        names = "**{" + ", ".join(f"{key!r}: {'...' if key in required else 'None'}" for key in properties) + "}"
    else:
        names = "**args"
    summary = _first_sentence((tool.description or "").strip())
    return f"{tool.identifier}({names}){f'  # {summary}' if summary else ''}"


_FIRST_SENTENCE = re.compile(r"(?:[^.\n]|\.(?=\S))*\.?")


def _first_sentence(text: str) -> str:
    """The first sentence: up to the first period followed by whitespace, or the first line. "e.g." does not end it."""
    match = _FIRST_SENTENCE.match(text)
    return (match.group(0) if match is not None else text).strip()


# Characters of a parameter note in a summary.
_NOTE_CHARS = 120
# Levels of an output type a summary shows before `{…}`.
_OUTLINE_DEPTH = 2
# Local `$ref` expansions per rendered schema, so shared definitions cannot blow up the output.
_MAX_REF_EXPANSIONS = 32

type _Notes = Literal["whole", "short", "none"]


@dataclass(slots=True)
class _RenderContext:
    root: Any
    notes: _Notes
    # Object levels shown before `{…}`.
    depth_limit: float
    # References being expanded on the current path, to stop at recursive types.
    resolving: set[str] = field(default_factory=set)
    expansions: int = 0


@dataclass(frozen=True, slots=True)
class _Declared:
    """A titled type declared in an answer, with the notes it was drawn with."""

    schema: Any
    notes: _Notes
    text: str


class _TypeWriter:
    """Renders schemas as Python types for one answer, written as the stub
    renderer writes them but inline: an object is the dict a functional
    `TypedDict` takes. A nested object schema with a `title` is declared once
    per answer as `type <Title> = {...}` and named where it is used; a
    different schema under a title already declared is written out."""

    def __init__(self) -> None:
        # Titled types declared so far.
        self._named: dict[str, _Declared] = {}

    def fork(self) -> _TypeWriter:
        """A copy whose declarations can be kept with `adopt` or dropped."""
        copy = _TypeWriter()
        copy._named = dict(self._named)
        return copy

    def adopt(self, other: _TypeWriter) -> None:
        self._named = other._named

    def declarations(self) -> list[str]:
        return [f"type {name} = {declared.text}" for name, declared in self._named.items()]

    def render(self, schema: Any, detail: Literal["summary", "full"], role: Literal["input", "output"]) -> str:
        """Inputs show parameter notes; outputs show field notes only in full, and summaries outline them."""
        context = _RenderContext(
            root=schema,
            notes=("whole" if detail == "full" else "short")
            if role == "input"
            else "whole"
            if detail == "full"
            else "none",
            depth_limit=_OUTLINE_DEPTH if role == "output" and detail == "summary" else math.inf,
        )
        return self._type(schema, 0, context, "")

    def arguments(self, schema: CodemodeJsonSchema | None, detail: Literal["summary", "full"]) -> str:
        """What goes between a call's parentheses: the tool's parameters as the
        stubs declare them (`repo: str, tag: str | None = None`), one per line
        with a trailing `# note` when one has a note. Parameters whose names
        cannot be keywords (`$vectorSearch`) are the dict passed with `**`
        (`**{'$vectorSearch': list[float]}`), the form the host's errors show;
        `**args: Any` is left for an input without properties to show."""
        context = _RenderContext(root=schema, notes="whole" if detail == "full" else "short", depth_limit=math.inf)
        parameters = input_parameters(schema)
        if parameters is None:
            # The input object itself, at the top: no titled declaration.
            return f"**{self._object(schema, 0, context, '')}" if _properties(schema) is not None else "**args: Any"  # type: ignore[arg-type]
        properties = schema["properties"]  # type: ignore[index]
        declarations = []
        for parameter in parameters:
            prop = properties[parameter.name]
            # Parameters are the members of the input object, one level below it.
            kind = self._type(prop, 1, context, INDENT)
            if parameter.required:
                declaration = f"{parameter.name}: {kind}"
            elif kind == "Any" or "None" in _top_level_union(kind):
                declaration = f"{parameter.name}: {kind} = None"
            else:
                declaration = f"{parameter.name}: {kind} | None = None"
            declarations.append((declaration, _note(prop, context)))
        if any(note or "\n" in declaration for declaration, note in declarations):
            body = "\n".join(
                f"{INDENT}{declaration},{f'  # {note}' if note else ''}" for declaration, note in declarations
            )
            return f"\n{body}\n"
        return ", ".join(declaration for declaration, _note in declarations)

    def _type(self, schema: Any, depth: int, context: _RenderContext, indent: str) -> str:
        """The type of `schema`; a dict written one member per line indents its members from `indent`."""
        if schema is True or schema is None or not isinstance(schema, Mapping):
            return "Never" if schema is False else "Any"
        ref = schema.get("$ref")
        if isinstance(ref, str):
            return self._reference(ref, depth, context, indent)
        if "const" in schema:
            literal = _literal(schema["const"])
            return f"Literal[{literal}]" if literal is not None else "Any"
        if isinstance(schema.get("enum"), list):
            literals = [_literal(value) for value in schema["enum"]]
            if not literals or any(literal is None for literal in literals):
                return "Any"
            return f"Literal[{', '.join(dict.fromkeys(literals))}]"  # type: ignore[arg-type]
        variants = schema.get("anyOf") if isinstance(schema.get("anyOf"), list) else schema.get("oneOf")
        if isinstance(variants, list):
            return _union(self._type(variant, depth, context, indent) for variant in variants)
        if isinstance(schema.get("allOf"), list):
            parts = [
                part for part in (self._type(part, depth, context, indent) for part in schema["allOf"]) if part != "Any"
            ]
            return parts[0] if len(parts) == 1 else "Any"
        kind = schema.get("type")
        if isinstance(kind, list):
            return _union(self._type({**schema, "type": entry}, depth, context, indent) for entry in kind)
        match kind:
            case "string":
                return "str"
            case "integer":
                return "int"
            case "number":
                return "float"
            case "boolean":
                return "bool"
            case "null":
                return "None"
            case "array":
                return self._array(schema, depth, context, indent)
            case "object":
                return self._object(schema, depth, context, indent)
            case None:
                if "properties" in schema or "additionalProperties" in schema or "required" in schema:
                    return self._object(schema, depth, context, indent)
                if "items" in schema or "prefixItems" in schema:
                    return self._array(schema, depth, context, indent)
                return "Any"
            case _:
                return "Any"

    def _reference(self, ref: str, depth: int, context: _RenderContext, indent: str) -> str:
        if ref in context.resolving or context.expansions >= _MAX_REF_EXPANSIONS:
            return "Any"
        target = resolve_schema_ref(ref, context.root)
        if target is None:
            return "Any"
        context.expansions += 1
        context.resolving.add(ref)
        try:
            return self._type(target, depth, context, indent)
        finally:
            context.resolving.discard(ref)

    def _array(self, schema: Mapping[str, Any], depth: int, context: _RenderContext, indent: str) -> str:
        items = schema.get("items")
        if items is not None and not isinstance(items, list):
            return f"list[{self._type(items, depth, context, indent)}]"
        tuple_items = schema.get("prefixItems") if isinstance(schema.get("prefixItems"), list) else items
        if isinstance(tuple_items, list) and tuple_items:
            return f"list[{_union(self._type(item, depth, context, indent) for item in tuple_items)}]"
        return "list[Any]"

    def _object(self, schema: Mapping[str, Any], depth: int, context: _RenderContext, indent: str) -> str:
        properties = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
        if not properties:
            additional = schema.get("additionalProperties")
            if isinstance(additional, Mapping):
                return f"dict[str, {self._type(additional, depth + 1, context, indent)}]"
            return "dict[str, Any]"
        if depth >= context.depth_limit:
            return "{…}"
        # A titled type is declared once, drawn whole; an outline cuts it at a depth that depends on where it is
        # used, and a use with other notes than its declaration's is written out, so no use shows another's detail.
        title = schema.get("title")
        if not (depth > 0 and context.depth_limit == math.inf and isinstance(title, str) and is_identifier(title)):
            title = None
        declared = self._named.get(title) if title is not None else None
        if declared is not None and declared.schema is schema and declared.notes == context.notes:
            return title  # type: ignore[return-value]
        # A declaration starts at the beginning of its own line.
        declaring = title is not None and declared is None
        outer = "" if declaring else indent
        required = set(schema["required"]) if isinstance(schema.get("required"), list) else set()
        members = []
        for key, prop in properties.items():
            kind = self._type(prop, depth + 1, context, outer + INDENT)
            members.append((f"{key!r}: {kind if key in required else f'NotRequired[{kind}]'}", _note(prop, context)))
        if any(note or "\n" in member for member, note in members):
            lines = [f"{outer}{INDENT}{member},{f'  # {note}' if note else ''}" for member, note in members]
            text = "{\n" + "\n".join(lines) + f"\n{outer}}}"
        else:
            text = "{" + ", ".join(member for member, _note in members) + "}"
        if not declaring:
            return text
        self._named[title] = _Declared(schema, context.notes, text)  # type: ignore[index]
        return title  # type: ignore[return-value]


def _note(prop: Any, context: _RenderContext) -> str:
    """A property's description as a one-line note, cut to `_NOTE_CHARS` in summaries; empty when there is none."""
    if context.notes == "none" or not isinstance(prop, Mapping) or not isinstance(prop.get("description"), str):
        return ""
    text = re.sub(r"\s+", " ", prop["description"]).strip().removesuffix(".")
    if context.notes == "short" and len(text) > _NOTE_CHARS:
        text = f"{text[: _NOTE_CHARS - 1].rstrip()}…"
    return text


def _top_level_union(kind: str) -> list[str]:
    """The members of a rendered union at its top level, outside brackets, quoted keys and literals, and notes."""
    members: list[str] = []
    depth = 0
    start = 0
    index = 0
    while index < len(kind):
        char = kind[index]
        if char in "'\"":
            index += 1
            while index < len(kind) and kind[index] != char:
                index += 2 if kind[index] == "\\" else 1
        elif char == "#":
            while index < len(kind) and kind[index] != "\n":
                index += 1
        elif char in "{[(":
            depth += 1
        elif char in "}])":
            depth -= 1
        elif depth == 0 and kind.startswith(" | ", index):
            members.append(kind[start:index])
            start = index + 3
            index += 2
        index += 1
    members.append(kind[start:])
    return members


def _flatten(values: Iterable[Any]) -> list[Any]:
    """The values with the items of a list among them in its place, one level deep (pi's `args.flat()`)."""
    return [item for value in values for item in (value if isinstance(value, list) else [value])]
