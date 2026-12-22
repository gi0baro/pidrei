"""Mirror of pi coding-agent src/extensions/codemode/tool.ts.

The `codemode` tool: the model writes Python that calls other tools. Scripts use
`tools`, `ALL_TOOLS`, `text()`, `image()`, `exit()`, `store()`/`load()`,
`print()`, and a final expression line, may start with a `# @options:` line, and
reach the model catalog, classifiers, and image models through `models.*`.
Results start with a "Script completed" or "Script failed" header.

Scripts can call the agent loop's nested tools: active `direct` tools and every
`codemode` or `deferred` tool, also one registered while the script runs under
a pending namespace (`pi.register_pending_namespace()`): such a call waits for
the namespace's tools. A type-checked script is checked against the tools there
when it starts, so it first waits for the pending namespaces it names; a tool
that arrived is then checked like any other. Nested calls run through the agent
loop's tool pipeline (`ctx.execute_tool`), so validation,
`tool_call`/`tool_result` hooks, and permission checks apply exactly as for
direct calls. Only the script's output reaches the model; nested results do
not.

Nested results are handed to the script as follows:
- A tool that declares `output_schema` resolves to its `structured_content`,
  also for error results that carry one.
- Any other tool resolves to its text content as one string.
- A failed, blocked, or invalid call raises with the tool's error text.

A script that fails returns a normal error result that keeps its partial
output, followed by "Script error:" and the error. `store(key, value)` and
`load(key)` keep JSON values across calls; successful scripts append their
writes to the session as `codemode-store` custom entries, so each branch sees
the values written on its own path.

pi's text describes JavaScript; this one is pidrei's own (Python), keeping pi's
wording wherever it does not name JavaScript. Scripts run in a Monty pool owned
by whoever creates the tool: the codemode extension opens one at
`session_start` and closes it at `session_shutdown`; `create_codemode_tool()`
takes the caller's.
"""

import os
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from pidrei_agent.types import AgentTool
from pidrei_ai.types import GrammarConstrainedSampling
from pidrei_codemode import (
    CODEMODE_SOURCE_GRAMMAR,
    CodemodePool,
    CodemodeTool,
    RenderedTool,
    comparable_name,
    describe_tool_output,
    render_tools,
    reserved_type_names,
    to_codemode_identifier,
)
from pidrei_codemode.discovery import (
    DISCOVERY_SIGNATURES,
    DISCOVERY_STUBS,
    DiscoveryCatalog,
    DiscoveryNamespace,
    DiscoveryTool,
    codemode_description,
    codemode_section,
)

from ...config import get_docs_path
from ...core.extensions.types import (
    PendingNamespace,
    ToolDefinition,
    ToolLoadout,
    ToolLoadoutChanges,
    ToolNamespace,
    ToolReach,
)
from ...core.settings_defaults import SETTINGS_DEFAULTS
from ...core.settings_manager import CodemodeMode
from ...core.tools.tool_definition_wrapper import WrappedDefinitionTool, wrap_tool_definition
from .renderer import CODEMODE_RENDERERS


CODEMODE_TOOL_NAME = "codemode"

# Custom entry type holding one script's `store()` writes: `{"set": {...}, "delete": [...]}`.
CODEMODE_STORE_ENTRY_TYPE = "codemode-store"

TEXT_OUTPUT_SCHEMA: dict[str, Any] = {"type": "string"}

CODEMODE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"code": {"type": "string", "description": "Raw Python source."}},
    "required": ["code"],
}


type CodemodeNestedCallStatus = Literal["running", "ok", "error", "cancelled"]


@dataclass(frozen=True, slots=True)
class CodemodeNestedCall:
    # Tool call id of the nested call, `<codemode call id>/<n>`.
    id: str
    name: str
    # Compact JSON of the arguments, truncated for display.
    args: str
    status: CodemodeNestedCallStatus
    duration_ms: float | None = None
    # Error text, truncated for display.
    error: str | None = None
    # Cost in USD of a `models.*` call that reported usage.
    cost: float | None = None


@dataclass(frozen=True, slots=True)
class CodemodeToolDetails:
    calls: list[CodemodeNestedCall] = field(default_factory=list)
    # Temp file with the full text output, when the output was truncated.
    full_output_path: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CodemodeToolOptions:
    # The pool scripts run in; None (or a closed pool) fails scripts as a
    # sandbox error.
    get_pool: Callable[[], CodemodePool | None]
    # Namespace of every tool that has one, by tool name, for `api()` and `search_tools()`. pi asks per tool;
    # here the catalog is built for every script, so it is one read.
    get_tool_namespaces: Callable[[], Mapping[str, ToolNamespace]] | None = None
    # Namespaces whose tools are still coming (`pi.get_pending_namespaces()`). A script may call their tools
    # before they are registered, and its lookups that name one wait for it. Without it, no namespace is pending.
    get_pending_namespaces: Callable[[], Sequence[PendingNamespace]] | None = None
    # Prompt guidelines of every tool, by tool name, shown with declarations by `api()`, `describe_tool()` and
    # `ALL_TOOLS`.
    get_tool_guidelines: Callable[[], Mapping[str, Sequence[str]]] | None = None
    # Expose the `models` namespace to scripts, backed by the session's model
    # registry (`ctx.model_registry`). Without it, `models` is not declared.
    models: bool = False
    # Persists `store()` writes as a session custom entry. Without it, writes
    # last only for the current script; `load()` still reads entries already
    # on the branch.
    append_entry: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None
    # How the tool presents the loadout while active (the `codemode.mode` setting). Default: "on".
    get_mode: Callable[[], CodemodeMode] | None = None
    # The direct tools active when the last `codemode` section was written. Mode "only" hides only these, since
    # the section lists no other (a direct MCP server connecting meanwhile, a tool activated during a run). Unset
    # or None: every active direct tool.
    get_listed_tools: Callable[[], AbstractSet[str] | None] | None = None
    # Whether scripts are type-checked before they run (the `codemode.typeCheck` setting). Default: True.
    get_type_check: Callable[[], bool] | None = None


def type_check_enabled(options: CodemodeToolOptions) -> bool:
    return (
        options.get_type_check() if options.get_type_check is not None else SETTINGS_DEFAULTS["codemode"]["typeCheck"]
    )


CODEMODE_PROMPT_SNIPPET = "Run Python that calls other tools"
# pidrei's own wording (pi: "Use codemode to batch independent tool calls (Promise.allSettled), chain
# them, or filter large output, instead of many separate calls."): the agent loop already runs the
# tool calls of one message in parallel, so a script is not the way to fan out independent calls.
CODEMODE_PROMPT_GUIDELINES = (
    (
        "Tool calls in the same message run in parallel. Use codemode to chain dependent calls or filter large "
        "output. Inside a script, run independent calls in parallel with all_settled."
    ),
)

# The reference for scripts: globals, tool results, `store()`, the `models` API, and limits.
CODEMODE_DOCS_PATH = os.path.join(get_docs_path(), "codemode.md")


def describe_scripts(*, models: bool, type_check: bool) -> str:
    """The description: the fixed part (`codemode_description`), with its
    type-check line only when scripts are type-checked; the details live in
    `CODEMODE_DOCS_PATH`. The tools scripts can call are in the `codemode`
    prompt section."""
    description = codemode_description(type_check=type_check)
    reference = f"When a script does not work as described: {CODEMODE_DOCS_PATH}."
    if models:
        return f"{description}\n`models`: classifiers and image generation, described in the same file. {reference}"
    return f"{description}\n{reference}"


# --- stubs for the extension's globals -----------------------------------------

MODELS_STUBS = """type ModelType = Literal['chat', 'image', 'classifier']

class ModelRef(TypedDict):
    provider: str
    id: str

class ModelInfo(TypedDict):
    type: NotRequired[ModelType]
    provider: str
    id: str
    name: str
    api: str
    input: list[Literal['text', 'image']]
    contextWindow: NotRequired[int]

class ModelUsageCost(TypedDict):
    total: float

class ModelUsage(TypedDict):
    input: int
    output: int
    totalTokens: int
    cost: ModelUsageCost

class ChoiceQuestion(TypedDict):
    type: Literal['choice']
    instructions: str
    criteria: dict[str, str]

class ScoreQuestion(TypedDict):
    type: Literal['score']
    instructions: str
    criteria: list[str]

BoolCriteria = TypedDict('BoolCriteria', {'true': str, 'false': str})

class BoolQuestion(TypedDict):
    type: Literal['bool']
    instructions: str
    criteria: BoolCriteria

class ClassifierContext(TypedDict):
    state: dict[str, Any]
    images: NotRequired[list[ImageBlock]]
    questions: dict[str, ChoiceQuestion | ScoreQuestion | BoolQuestion]

class ChoiceAnswer(TypedDict):
    type: Literal['choice']
    choice: str
    probabilities: dict[str, float]
    confidence: float

class ScoreAnswer(TypedDict):
    type: Literal['score']
    score: float
    confidence: float

class BoolAnswer(TypedDict):
    type: Literal['bool']
    probability: float

class ClassifierResult(TypedDict):
    provider: str
    model: str
    answers: dict[str, ChoiceAnswer | ScoreAnswer | BoolAnswer]
    usage: NotRequired[ModelUsage]
    responseId: NotRequired[str]
    stopReason: Literal['stop', 'error', 'aborted']
    errorMessage: NotRequired[str]

class TextBlock(TypedDict):
    type: Literal['text']
    text: str

class ImagesContext(TypedDict):
    input: list[TextBlock | ImageBlock]

class ImagesResult(TypedDict):
    provider: str
    model: str
    output: list[TextBlock | ImageBlock]
    usage: NotRequired[ModelUsage]
    stopReason: Literal['stop', 'error', 'aborted']
    errorMessage: NotRequired[str]"""

MODELS_SIGNATURES: Mapping[str, str] = {
    "models.get_models_of_type": "(type: ModelType, provider: str | None = None) -> list[ModelInfo]",
    "models.get_available_of_type": "(type: ModelType, provider: str | None = None) -> list[ModelInfo]",
    "models.get_model_of_type": "(type: ModelType, provider: str, id: str) -> ModelInfo | None",
    "models.classify": "(model: ModelRef, context: ClassifierContext) -> ClassifierResult",
    "models.generate_images": (
        "(model: ModelRef, context: ImagesContext, aspect_ratio: str | None = None, size: str | None = None) "
        "-> ImagesResult"
    ),
}


def stubs_preamble(models: bool) -> str:
    """The types the extension's globals name, for the sandbox's stubs."""
    return f"{DISCOVERY_STUBS}\n\n{MODELS_STUBS}" if models else DISCOVERY_STUBS


def global_signatures(models: bool) -> dict[str, str]:
    return {**DISCOVERY_SIGNATURES, **(MODELS_SIGNATURES if models else {})}


# --- declarations ----------------------------------------------------------------


async def _declared_only(_args: dict[str, Any]) -> Any:
    raise RuntimeError("A codemode declaration is not callable")


def to_codemode_declaration(tool: Any, guidelines: Sequence[str] = ()) -> CodemodeTool:
    """What a script sees of a tool (an `AgentTool`, or a `ToolInfo` from
    `get_all_tools()`): its description followed by its prompt guidelines,
    which the system prompt only has for declared tools. Tools without an
    output schema resolve to their text output. Its `execute` is not callable:
    the executor builds the callable tools."""
    bullets = [f"- {guideline.strip()}" for guideline in guidelines if guideline.strip()]
    return CodemodeTool(
        name=tool.name,
        execute=_declared_only,
        description=(f"{tool.description.strip()}\n\n" + "\n".join(bullets)) if bullets else tool.description,
        input_schema=tool.parameters,
        output_schema=tool.output_schema if tool.output_schema is not None else TEXT_OUTPUT_SCHEMA,
    )


def to_discovery_namespace(namespace: ToolNamespace) -> DiscoveryNamespace:
    """A tool namespace as pidrei-codemode's discovery catalog takes it."""
    return DiscoveryNamespace(
        name=namespace.name,
        description=namespace.description,
        instructions=namespace.instructions,
        aliases=tuple(namespace.aliases or ()),
    )


def get_codemode_callable_tools(tools: Iterable[AgentTool]) -> list[AgentTool]:
    """Tools a script may call: every given tool except the codemode tool itself."""
    return [tool for tool in tools if tool.name != CODEMODE_TOOL_NAME]


def render_codemode_tools(tools: Iterable[CodemodeTool], *, models: bool) -> list[RenderedTool]:
    """Declarations of the callable tools, named as the sandbox's stubs name them
    (same tools, same order, same reserved names), so the `codemode` section, the
    `ALL_TOOLS` entries and the type checker's diagnostics agree."""
    reserved = reserved_type_names(global_signatures(models), stubs_preamble(models))
    return render_tools(tools, reserved_names=reserved)


def create_codemode_section(
    tools: Sequence[Any],
    pending: Sequence[PendingNamespace],
    active: AbstractSet[str],
    mode: CodemodeMode,
    budget: float,
    *,
    models: bool,
) -> str | None:
    """The `codemode` prompt section: the namespaces of the tools scripts can
    call, one line each, and the names of the other tools, with declarations
    within `budget` (estimated tokens). `tools` are the session's `ToolInfo`s
    (`get_all_tools()`). It lists the tools without `direct` exposure; with
    mode "only" also the active `direct` tools, with their declarations
    whatever the budget, since requests leave those out. Deferred tools are
    not named, but their namespaces are listed. Listed tools carry their
    prompt guidelines, which the system prompt only has for declared tools.
    Listing by exposure, not by the active set, keeps the section unchanged
    when `tool_search` loads a tool. Pending namespaces (`pending`, read
    before `tools`) are listed too, as connecting while none of their tools
    are listed."""

    def hidden(tool: Any) -> bool:
        return mode == "only" and tool.exposure == "direct" and tool.name in active

    listed = [tool for tool in tools if tool.exposure in ("codemode", "deferred") or hidden(tool)]
    namespaces = {
        tool.namespace.name: to_discovery_namespace(tool.namespace) for tool in listed if tool.namespace is not None
    }
    for entry in pending:
        namespace = entry.namespace
        namespaces[namespace.name] = replace(
            namespaces.get(namespace.name) or to_discovery_namespace(namespace), pending=True
        )
    # Every tool callable now is rendered in one pass, in the order the stubs are rendered in when a script runs
    # (`AgentSession._get_callable_tools()`: registration order, the codemode and deferred tools and the active
    # direct ones), so the type names in the section are the stubs' names. When the callable tools change during
    # a run and two tools generate the same type name, a type-check message can name that type with another
    # number suffix than the section shows, until the next prompt writes the section again.
    callable_tools = [
        tool
        for tool in tools
        if tool.name != CODEMODE_TOOL_NAME
        and (tool.exposure in ("codemode", "deferred") or (tool.exposure == "direct" and tool.name in active))
    ]
    rendered = {
        item.tool.name: item
        for item in render_codemode_tools(
            (to_codemode_declaration(tool, tool.prompt_guidelines or ()) for tool in callable_tools), models=models
        )
    }
    catalog = DiscoveryCatalog(
        tools=tuple(
            DiscoveryTool.of(rendered[tool.name], tool.namespace.name if tool.namespace is not None else None)
            for tool in listed
            # Tools whose names give another tool's identifier are not reachable from scripts.
            if tool.exposure != "deferred" and tool.name in rendered
        ),
        namespaces=tuple(namespaces.values()),
    )
    return codemode_section(catalog, budget, {tool.name for tool in listed if hidden(tool)})


def _describe_script_call(tool: AgentTool) -> str | None:
    """A declared tool's description followed by how scripts call it and what
    the call returns, or None for a tool that resolves to its text, which the
    codemode description says is the default. The arguments are the tool's
    declared parameters, so they are not repeated."""
    output = describe_tool_output(tool.name, to_codemode_declaration(tool).output_schema)
    if output is None:
        return None
    return (
        f"{tool.description.strip()}\n\nCodemode: `await tools.{to_codemode_identifier(tool.name)}(...)` takes the "
        f"parameters as keyword arguments and returns {output}."
    )


def _prepare_codemode_loadout(loadout: ToolLoadout, options: CodemodeToolOptions) -> ToolLoadoutChanges:
    """How the codemode tool presents tools that are both declared and callable
    from scripts:
    - "on": the descriptions of those that do not resolve to their text say
      how scripts call them and what the call returns; the `codemode` section
      lists only tools without "direct" exposure.
    - "only": requests leave out the declarations of active "direct" tools;
      the `codemode` section lists them.

    The codemode description itself is written here too: its type-check line
    follows the `codemode.typeCheck` setting, which cannot be read yet when the
    tool is registered."""
    mode = options.get_mode() if options.get_mode is not None else SETTINGS_DEFAULTS["codemode"]["mode"]
    callable_names = {tool.name for tool in get_codemode_callable_tools(loadout.callable)}
    declared = [tool for tool in loadout.declared if tool.name in callable_names]
    descriptions = {CODEMODE_TOOL_NAME: describe_scripts(models=options.models, type_check=type_check_enabled(options))}
    if mode == "only":
        listed = options.get_listed_tools() if options.get_listed_tools is not None else None
        return ToolLoadoutChanges(
            descriptions=descriptions,
            hidden_declarations=tuple(
                tool.name
                for tool in declared
                if loadout.get_exposure(tool.name) == "direct" and (listed is None or tool.name in listed)
            ),
        )
    for tool in declared:
        description = _describe_script_call(tool)
        if description is not None:
            descriptions[tool.name] = description
    return ToolLoadoutChanges(descriptions=descriptions)


def _direct_call_error(name: str, loadout: ToolLoadout) -> str | None:
    """What the model's direct call of a tool only scripts reach gets: models
    make it, since the `codemode` section names those tools, and "Tool X not
    found" leaves them retrying blind. An active tool is left out: in a
    sequential batch, a call after the one that activated it (`tool_search`)
    misses it, and the next turn has it."""
    if any(tool.name == name for tool in loadout.declared):
        return None
    if not any(tool.name == name for tool in loadout.callable):
        return None
    return (
        f"Tool {name} is not available as a direct tool call: call it from a {CODEMODE_TOOL_NAME} script, as "
        f"`await tools.{to_codemode_identifier(name)}(...)`"
    )


# A word of the script, as JavaScript's ASCII `\w+`.
_SCRIPT_WORD = re.compile(r"\w+", re.ASCII)


def named_pending_namespaces(code: str, pending: Sequence[PendingNamespace]) -> list[PendingNamespace]:
    """The pending namespaces a script names, which a type-checked script waits
    for before it is checked: those whose name a word of the script contains,
    compared without case and punctuation, so `tools.mcp__docs__search` and
    `call_tool("MCP__Docs__search")` both name `mcp__docs`. Words may
    over-match. A script that looks tools up or calls them by a computed name
    names no more than its words: its calls and lookups wait on their own."""
    words = [comparable_name(word) for word in _SCRIPT_WORD.findall(code)]
    return [entry for entry in pending if any(comparable_name(entry.namespace.name) in word for word in words)]


async def _reaches_no_tools(_tool_input: dict[str, Any]) -> ToolReach:
    """`ToolDefinition.reaches_tools` of the codemode tool (see where it is set)."""
    return []


def create_codemode_tool_definition(options: CodemodeToolOptions) -> ToolDefinition:
    async def execute(tool_call_id, params, cancel, on_update, ctx):
        # Imported here: execute.py imports this module.
        from .execute import execute_codemode

        return await execute_codemode(tool_call_id, params, cancel, on_update, ctx, options)

    return ToolDefinition(
        name=CODEMODE_TOOL_NAME,
        label=CODEMODE_TOOL_NAME,
        # Written again when the tool is activated (`prepare_loadout`), with the type-check line as the
        # `codemode.typeCheck` setting says. Settings cannot be read yet while extensions load.
        description=describe_scripts(models=options.models, type_check=True),
        prompt_snippet=CODEMODE_PROMPT_SNIPPET,
        prompt_guidelines=list(CODEMODE_PROMPT_GUIDELINES),
        parameters=CODEMODE_SCHEMA,
        # Scripts must not start other scripts.
        exposure="model-only",
        prepare_loadout=lambda loadout: _prepare_codemode_loadout(loadout, options),
        direct_call_error=_direct_call_error,
        # A script waits for the tools it calls through pending namespaces itself, so nothing has to be registered
        # before it starts.
        reaches_tools=_reaches_no_tools,
        # Capable models write the script as raw text instead of a JSON-escaped string.
        constrained_sampling=GrammarConstrainedSampling(variants={"openai_lark": CODEMODE_SOURCE_GRAMMAR}),
        execute=execute,
        render_call=CODEMODE_RENDERERS.render_call,
        render_result=CODEMODE_RENDERERS.render_result,
    )


def create_codemode_tool(pool: CodemodePool, *, models: bool = False, type_check: bool = True) -> WrappedDefinitionTool:
    """The codemode tool as an AgentTool, running scripts in `pool`, which the
    caller owns and closes. The script can call whatever tools the agent loop
    provides at execution time."""
    options = CodemodeToolOptions(get_pool=lambda: pool, models=models, get_type_check=lambda: type_check)
    tool = wrap_tool_definition(create_codemode_tool_definition(options))
    tool.description = describe_scripts(models=models, type_check=type_check)
    return tool
