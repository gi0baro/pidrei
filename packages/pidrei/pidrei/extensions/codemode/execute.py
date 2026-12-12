"""Mirror of pi coding-agent src/extensions/codemode/execute.ts: runs one
codemode script in the sandbox.

pi loads this module lazily so the QuickJS runtime only loads when a script
runs. Here the sandbox runtime (Monty) is primed at import, at program start,
so nothing is deferred.

Nested calls run in parallel on the runtime's threads, so the call rows, the
model usage and the generated image count are guarded by one lock, and each
update publishes a copy taken under it.
"""

import base64
import json
import math
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import tonio.colored as tonio
from tonio.colored.sync import Semaphore

from pidrei_agent.types import AgentTool, AgentToolCallOutcome, AgentToolResult
from pidrei_ai.auth.types import AuthOperationOptions
from pidrei_ai.types import (
    AnyModel,
    ClassifierBoolQuestion,
    ClassifierChoiceQuestion,
    ClassifierContext,
    ClassifierOptions,
    ClassifierScoreQuestion,
    ImageContent,
    ImagesContext,
    ImagesOptions,
    ModelType,
    TextContent,
    Usage,
)
from pidrei_codemode import (
    CodemodeError,
    CodemodeGlobal,
    CodemodeOutputItem,
    CodemodeResult,
    CodemodeSandbox,
    CodemodeTextItem,
    CodemodeTool,
    RenderedTool,
    drop_none_optionals,
    find_tool_named,
    parse_codemode_source,
    pending_namespace_of,
)
from pidrei_codemode.discovery import (
    DISCOVERY_GLOBALS,
    DISCOVERY_SIGNATURES,
    DiscoveryCatalog,
    DiscoveryGlobal,
    DiscoveryNamespace,
    DiscoveryTool,
    discover,
    named_namespaces,
)
from pidrei_utils import clock

from ...core.extensions.types import PendingNamespace, ToolNamespace
from ...core.message_wire import to_wire_value
from ...core.model_wire import model_to_dict
from ...core.tools.truncate import format_size
from ...core.usage_totals import combine_usage
from ...utils.output_files import write_output_file
from .tool import (
    CODEMODE_DOCS_PATH,
    CODEMODE_STORE_ENTRY_TYPE,
    CodemodeNestedCall,
    CodemodeNestedCallStatus,
    CodemodeToolDetails,
    CodemodeToolOptions,
    get_codemode_callable_tools,
    global_signatures,
    named_pending_namespaces,
    render_codemode_tools,
    stubs_preamble,
    to_codemode_declaration,
    to_discovery_namespace,
    type_check_enabled,
)


_ARGS_PREVIEW_CHARS = 200
_ERROR_PREVIEW_CHARS = 500
# `models.classify()` and `models.generate_images()` calls one script may have
# in flight; `asyncio.gather` over many items queues the rest.
_MAX_CONCURRENT_MODEL_CALLS = 4
# Memory limit of a script's worker. Overruns end the script with a
# `MemoryError` it cannot catch (pi's QuickJS limit is catchable).
CODEMODE_MEMORY_LIMIT_BYTES = 256 * 1024 * 1024
_MODEL_TYPES: tuple[ModelType, ...] = ("chat", "image", "classifier")

_NO_POOL_MESSAGE = "The codemode sandbox is not running (the session has not started or has shut down)"


def _truncate_text(text: str, max_chars: int) -> str:
    return f"{text[: max_chars - 3]}..." if len(text) > max_chars else text


def _compact_json(value: Any) -> str:
    """`JSON.stringify` output: compact, non-ASCII kept."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _preview_args(args: Any) -> str:
    try:
        return _truncate_text(_compact_json(args), _ARGS_PREVIEW_CHARS)
    except TypeError, ValueError:
        return ""


def _text_of(result: AgentToolResult) -> str:
    return "\n".join(block.text for block in result.content or [] if block.type == "text")


def _to_model_type(value: Any) -> ModelType:
    if isinstance(value, str) and value in _MODEL_TYPES:
        return value  # type: ignore[return-value]
    raise ValueError(f'Unknown model type {_compact_json(value)}. Use "chat", "image", or "classifier".')


def _to_provider(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("provider must be a string")
    return value


def _to_model_info(model: AnyModel) -> dict[str, Any]:
    """Catalog entry for scripts. `headers` is dropped because models.json
    headers can carry credentials."""
    info = model_to_dict(model)
    info.pop("headers", None)
    return info


def _with_article(word: str) -> str:
    """`an image`, `a classifier`."""
    return f"{'an' if word[:1] in 'aeiou' else 'a'} {word}"


def _describe_value(value: Any) -> str:
    """A script value in an error message: `None`, `a str`, `a list`, or a
    dict's keys (`a dict with keys 'prompt'`)."""
    if value is None:
        return "None"
    if isinstance(value, list):
        return "an empty list" if not value else "a list"
    if isinstance(value, dict):
        if not value:
            return "an empty dict"
        keys = [repr(key) for key in list(value)[:6]]
        return f"a dict with keys {', '.join(keys)}{', ...' if len(value) > 6 else ''}"
    if isinstance(value, bool):
        return "a bool"
    if isinstance(value, int):
        return "an int"
    if isinstance(value, float):
        return "a float"
    return "a str" if isinstance(value, str) else f"a {type(value).__name__}"


_CLASSIFIER_CONTEXT_SHAPE = (
    "{'state': {...}, optional 'images': [{'type': 'image', 'data': <base64>, 'mimeType': ...}], "
    "'questions': {<id>: {'type': 'choice', 'instructions': ..., 'criteria': {<label>: <meaning>}} "
    "| {'type': 'score', 'instructions': ..., 'criteria': [<lowest level>, ..., <highest level>]} "
    "| {'type': 'bool', 'instructions': ..., 'criteria': {'true': <meaning>, 'false': <meaning>}}}}"
)
_IMAGES_CONTEXT_SHAPE = (
    "{'input': [{'type': 'text', 'text': <prompt>}, ...optional {'type': 'image', 'data': <base64>, "
    "'mimeType': ...} references]}"
)


def _is_strings(values: list[Any]) -> bool:
    return bool(values) and all(isinstance(value, str) for value in values)


def _check_classifier_context(context: Any) -> ClassifierContext:
    """Check a script's classifier context, so mistakes fail with the expected
    shape instead of a provider error."""

    def fail(problem: str) -> ValueError:
        return ValueError(
            f"models.classify() {problem}. Expected context: {_CLASSIFIER_CONTEXT_SHAPE}. "
            f'See "Classify" in {CODEMODE_DOCS_PATH}.'
        )

    if not isinstance(context, dict):
        raise fail(f"expects a context dict as its second argument, got {_describe_value(context)}")
    state = context.get("state")
    if not isinstance(state, dict):
        raise fail(f"context['state'] must be a dict, got {_describe_value(state)}")
    images = context.get("images")
    checked_images: list[ImageContent] | None = None
    if images is not None:
        if not isinstance(images, list):
            raise fail(f"context['images'] must be a list, got {_describe_value(images)}")
        checked_images = []
        for index, image in enumerate(images):
            if (
                not isinstance(image, dict)
                or image.get("type") != "image"
                or not isinstance(image.get("data"), str)
                or not isinstance(image.get("mimeType"), str)
            ):
                raise fail(f"context['images'][{index}] must be an image block, got {_describe_value(image)}")
            checked_images.append(ImageContent(data=image["data"], mime_type=image["mimeType"]))
    questions = context.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise fail(f"context['questions'] must map question IDs to questions, got {_describe_value(questions)}")
    checked: dict[str, Any] = {}
    for question_id, question in questions.items():
        at = f"context['questions'][{question_id!r}]"
        if not isinstance(question, dict):
            raise fail(f"{at} must be a question dict, got {_describe_value(question)}")
        instructions = question.get("instructions")
        if not isinstance(instructions, str):
            raise fail(f"{at}['instructions'] must be a string")
        criteria = question.get("criteria")
        match question.get("type"):
            case "choice":
                if not isinstance(criteria, dict) or not _is_strings(list(criteria.values())):
                    raise fail(f'{at} is a "choice" question, so criteria must map each label to its meaning')
                checked[question_id] = ClassifierChoiceQuestion(instructions=instructions, criteria=dict(criteria))
            case "score":
                if not isinstance(criteria, list) or not _is_strings(criteria):
                    raise fail(f'{at} is a "score" question, so criteria must list the levels as strings, lowest first')
                checked[question_id] = ClassifierScoreQuestion(instructions=instructions, criteria=list(criteria))
            case "bool":
                if (
                    not isinstance(criteria, dict)
                    or not isinstance(criteria.get("true"), str)
                    or not isinstance(criteria.get("false"), str)
                ):
                    raise fail(f"{at} is a \"bool\" question, so criteria must be {{'true': str, 'false': str}}")
                checked[question_id] = ClassifierBoolQuestion(
                    instructions=instructions, criteria={"true": criteria["true"], "false": criteria["false"]}
                )
            case other:
                raise fail(f'{at}[\'type\'] must be "choice", "score", or "bool", got {other!r}')
    return ClassifierContext(state=state, questions=checked, images=checked_images)


def _check_images_context(context: Any) -> ImagesContext:
    """Check a script's image context, so mistakes such as `{'prompt': ...}`
    fail with the expected shape."""

    def fail(problem: str) -> ValueError:
        return ValueError(
            f"models.generate_images() {problem}. Expected context: {_IMAGES_CONTEXT_SHAPE}. "
            f'See "Generate images" in {CODEMODE_DOCS_PATH}.'
        )

    if not isinstance(context, dict):
        raise fail(f"expects a context dict as its second argument, got {_describe_value(context)}")
    blocks = context.get("input")
    if not isinstance(blocks, list) or not blocks:
        raise fail(f"context['input'] must be a non-empty list of blocks, got {_describe_value(blocks)}")
    checked: list[TextContent | ImageContent] = []
    for index, block in enumerate(blocks):
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
            checked.append(TextContent(text=block["text"]))
        elif (
            isinstance(block, dict)
            and block.get("type") == "image"
            and isinstance(block.get("data"), str)
            and isinstance(block.get("mimeType"), str)
        ):
            checked.append(ImageContent(data=block["data"], mime_type=block["mimeType"]))
        else:
            raise fail(f"context['input'][{index}] must be a text or image block, got {_describe_value(block)}")
    return ImagesContext(input=checked)


_IMAGES_OPTIONS_SHAPE = "aspect_ratio=<str>, size=<str>"


def _check_images_options(aspect_ratio: Any, size: Any) -> dict[str, str]:
    """Check a script's image generation keyword options; None means not given.
    Unknown keywords already fail in `_bind`, so typos and request fields such as
    `api_key` never pass silently."""

    def fail(problem: str) -> ValueError:
        return ValueError(
            f"models.generate_images() {problem}. Expected options: {_IMAGES_OPTIONS_SHAPE}. "
            f'See "Generate images" in {CODEMODE_DOCS_PATH}.'
        )

    checked: dict[str, str] = {}
    for name, value in (("aspect_ratio", aspect_ratio), ("size", size)):
        if value is None:
            continue
        if not isinstance(value, str) or len(value.strip()) == 0:
            raise fail(f"{name} must be a non-empty string, got {_describe_value(value)}")
        checked[name] = value.strip()
    return checked


def _bind(name: str, args: Sequence[Any], kwargs: Mapping[str, Any], parameters: Sequence[str]) -> dict[str, Any]:
    """The arguments a global was called with, by parameter name (only those
    given), with Python's errors for arguments it does not take."""
    if len(args) > len(parameters):
        raise TypeError(f"{name}() takes at most {len(parameters)} arguments ({len(args)} given)")
    bound = dict(zip(parameters, args, strict=False))
    for key, value in kwargs.items():
        if key not in parameters:
            raise TypeError(f"{name}() got an unexpected keyword argument {key!r}")
        if key in bound:
            raise TypeError(f"{name}() got multiple values for argument {key!r}")
        bound[key] = value
    return {parameter: bound[parameter] for parameter in parameters if parameter in bound}


def _is_store_entry_data(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    deleted = data.get("delete")
    return (
        isinstance(data.get("set"), dict) and isinstance(deleted, list) and all(isinstance(key, str) for key in deleted)
    )


def read_codemode_store(branch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Values of `load()`: the `codemode-store` entries on the branch, applied from the root."""
    store: dict[str, Any] = {}
    for entry in branch:
        data = entry.get("data")
        if (
            entry.get("type") != "custom"
            or entry.get("customType") != CODEMODE_STORE_ENTRY_TYPE
            or not _is_store_entry_data(data)
        ):
            continue
        for key in data["delete"]:
            store.pop(key, None)
        store.update(data["set"])
    return store


# Default token budget for script output.
_DEFAULT_MAX_OUTPUT_TOKENS = 10_000
# Characters per token when estimating.
_CHARS_PER_TOKEN = 4


def _value_text(value: Any) -> str:
    """Like the script's `text()`: strings as is, other values as compact JSON."""
    return value if isinstance(value, str) else _compact_json(value)


def _format_output(output: Sequence[CodemodeOutputItem]) -> list[TextContent | ImageContent]:
    """Lay out the script's output so the model can tell items apart: providers join adjacent text
    blocks with a newline or with nothing. With more than one text item (`text()` or the returned
    value), each starts with a `==> text N/M <==` line. `print()` lines follow all other output in
    one `<console_output>` block."""
    total = sum(1 for item in output if item.type == "text" and not item.console)
    items: list[TextContent | ImageContent] = []
    console_lines: list[str] = []
    index = 0
    for item in output:
        if item.type == "image":
            items.append(ImageContent(data=item.data, mime_type=item.mime_type))
        elif item.console:
            # One item holds a run of prints (Monty hands them over in chunks), one line each.
            console_lines.append(item.text)
        else:
            index += 1
            items.append(TextContent(text=f"==> text {index}/{total} <==\n{item.text}" if total > 1 else item.text))
    if console_lines:
        items.append(TextContent(text="<console_output>\n" + "\n".join(console_lines) + "\n</console_output>"))
    return items


def _join_adjacent_text(items: list[TextContent | ImageContent]) -> list[TextContent | ImageContent]:
    """Join adjacent text items into one, each part starting on its own line.
    The separator check looks at the last non-empty part, not the joined text:
    rebuilding a growing concatenation on every item is quadratic (pi #10678)."""
    joined: list[TextContent | ImageContent] = []
    parts: list[str] = []
    last_part = ""

    def flush() -> None:
        nonlocal parts, last_part
        if parts:
            joined.append(TextContent(text="".join(parts)))
        parts = []
        last_part = ""

    for item in items:
        if item.type != "text":
            flush()
            joined.append(item)
            continue
        if last_part != "" and not last_part.endswith("\n"):
            parts.append("\n")
            last_part = "\n"
        parts.append(item.text)
        if item.text != "":
            last_part = item.text
    flush()
    return joined


def _format_call_summary(calls: Sequence[CodemodeNestedCall]) -> str:
    if not calls:
        return "No tool calls were made."
    made = ", ".join(f"{call.name} ({call.status})" for call in calls)
    return f"Tool calls made before the failure (they are not undone): {made}"


def _format_error(error: CodemodeError, calls: Sequence[CodemodeNestedCall]) -> str:
    match error.kind:
        case "script":
            head = error.stack if error.stack is not None else f"{error.name or 'Error'}: {error.message}"
        case "timeout":
            head = f"Script timed out: {error.message}"
        case "aborted":
            head = f"Script aborted: {error.message}"
        case _:
            head = f"Script sandbox failed: {error.message}"
    return f"{head}\n\n{_format_call_summary(calls)}"


async def _spill_output(text: str) -> tuple[str | None, str | None]:
    """Write the full text output to a temp file, like bash does for truncated
    output. Returns the path, or the error."""
    try:
        return await write_output_file("pidrei-codemode", ".txt", text), None
    except Exception as error:
        return None, str(error)


# File extensions of the image types `image()` accepts. Must list every type the
# sandbox's `image()` detects.
_IMAGE_EXTENSIONS: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
}


async def _image_label(image: ImageContent) -> str:
    # The sandbox's `image()` only lets valid, padded base64 through, so the
    # decode cannot fail.
    data = await tonio.spawn_blocking(base64.b64decode, image.data)
    kind = f"{image.mime_type}, {format_size(len(data))}"
    extension = _IMAGE_EXTENSIONS.get(image.mime_type)
    if extension is None:
        raise ValueError(f"No file extension for image type {image.mime_type}")
    # A failed write (disk full, unwritable temp dir) must not discard the result
    # of a script whose tool calls already ran, so it becomes part of the label.
    try:
        path = await write_output_file("pidrei-codemode", extension, data)
    except Exception as error:
        return f"[Image ({kind}) could not be saved: {error}]"
    return f"[Image saved to {path} ({kind})]"


async def _save_images(items: list[TextContent | ImageContent]) -> list[TextContent | ImageContent]:
    """Save each image to a temp file and put a text item with its path before
    it. The model sees the image but has no other way to reach its bytes:
    scripts cannot write files, and `write` only takes text. Images shown more
    than once are saved once."""
    # One write per distinct image, keyed by its data (the type is detected from
    # the data), in parallel.
    images = {item.data: item for item in items if item.type == "image"}
    if not images:
        return items
    labels = dict(zip(images, await tonio.map(_image_label, images.values()), strict=True))
    output: list[TextContent | ImageContent] = []
    for item in items:
        if item.type == "image":
            output.append(TextContent(text=labels[item.data]))
        output.append(item)
    return output


async def _truncate_output(
    items: list[TextContent | ImageContent], max_tokens: int
) -> tuple[list[TextContent | ImageContent], str | None]:
    """Apply the token budget: when the combined text exceeds it, the text items
    become one item that keeps the start and end of the text, and images follow
    it. The full text is written to a temp file, whose path is returned."""
    texts = [item.text for item in items if item.type == "text"]
    combined = "\n".join(texts)
    budget = max_tokens * _CHARS_PER_TOKEN
    if not texts or len(combined) <= budget:
        return items, None
    head_chars = budget // 2
    tail_chars = budget - head_chars
    removed = len(combined) - head_chars - tail_chars
    head = combined[:head_chars]
    tail = combined[-tail_chars:] if tail_chars > 0 else ""
    text = (
        f"Warning: truncated output (original token count: {math.ceil(len(combined) / _CHARS_PER_TOKEN)})\n"
        f"Total output lines: {len(combined.split(chr(10)))}\n\n"
        f"{head}…{math.ceil(removed / _CHARS_PER_TOKEN)} tokens truncated…{tail}"
    )
    path, error = await _spill_output(combined)
    text += (
        f"\n\n[Full output: {path} (read with offset/limit)]"
        if path is not None
        else f"\n\n[Could not save the full output: {error}]"
    )
    return [TextContent(text=text), *(item for item in items if item.type == "image")], path


def _to_script_value(tool: AgentTool, outcome: AgentToolCallOutcome) -> Any:
    """The value a script receives for a nested call: a tool that declares
    `output_schema` returns its `structured_content`, also for error results
    that carry one (such as MCP results with `isError`); any other tool returns
    its text content. Other failures raise with the tool's error text."""
    result = outcome.result
    if tool.output_schema is not None and result.structured_content is not None:
        return result.structured_content
    text = _text_of(result)
    if outcome.is_error:
        raise RuntimeError(text or f'Tool "{tool.name}" failed')
    return text


@dataclass(slots=True)
class _CallRow:
    """A nested call row while the script runs; frozen into a
    `CodemodeNestedCall` for each update."""

    id: str
    name: str
    args: str
    status: CodemodeNestedCallStatus = "running"
    duration_ms: float | None = None
    error: str | None = None
    cost: float | None = None

    def freeze(self) -> CodemodeNestedCall:
        return CodemodeNestedCall(
            id=self.id,
            name=self.name,
            args=self.args,
            status=self.status,
            duration_ms=self.duration_ms,
            error=self.error,
            cost=self.cost,
        )


class _ScriptState:
    """What one script's host side accumulates: the call rows, the usage of its
    `models.*` calls (nested tool calls report theirs through the session), and
    the images `models.generate_images()` returned, to notice a script that
    never shows them."""

    def __init__(self, on_update: Callable[[AgentToolResult], None] | None) -> None:
        self._on_update = on_update
        # Guards the fields below. Never held across an await.
        self._guard = threading.Lock()
        self._calls: list[_CallRow] = []
        self._model_usage: Usage | None = None
        self._generated_images = 0
        # Held from taking a snapshot to delivering it, so updates reach the UI
        # in the order they were taken: an older one never lands after a newer
        # one. Taken before `_guard`, never the other way round.
        self._publish_guard = threading.Lock()

    def publish(self) -> None:
        if self._on_update is None:
            return
        with self._publish_guard:
            with self._guard:
                details = CodemodeToolDetails(calls=[row.freeze() for row in self._calls])
            self._on_update(AgentToolResult(content=[], details=details))

    def add_call(self, row: _CallRow) -> None:
        with self._guard:
            self._calls.append(row)
        self.publish()

    def update_call(self, row: _CallRow, **changes: Any) -> None:
        with self._guard:
            for key, value in changes.items():
                setattr(row, key, value)
        self.publish()

    def add_model_usage(self, usage: Usage) -> None:
        with self._guard:
            self._model_usage = usage if self._model_usage is None else combine_usage(self._model_usage, usage)

    def add_generated_images(self, count: int) -> None:
        with self._guard:
            self._generated_images += count

    def finish(self) -> tuple[CodemodeToolDetails, Usage | None, int]:
        """The final rows, model usage and generated image count. Calls still
        marked running were cut off by the script ending, a timeout, or an
        abort."""
        with self._guard:
            for row in self._calls:
                if row.status == "running":
                    row.status = "cancelled"
            details = CodemodeToolDetails(calls=[row.freeze() for row in self._calls])
            return details, self._model_usage, self._generated_images


@dataclass(frozen=True, slots=True)
class _NestedRow:
    """A row of the script's calls and when it started showing as running."""

    row: _CallRow
    started_at: float


class _NestedRows:
    """The rows of the script's nested calls: one starts running, then runs its
    tool or fails before the tool ran."""

    def __init__(self, tool_call_id: str, ctx: Any, state: _ScriptState) -> None:
        self._tool_call_id = tool_call_id
        self._ctx = ctx
        self._state = state

    def start(self, name: str, args: Any) -> _NestedRow:
        row = _CallRow(id=f"{self._tool_call_id}/?", name=name, args=_preview_args(args))
        self._state.add_call(row)
        return _NestedRow(row, clock.monotonic())

    async def run(self, started: _NestedRow, tool: AgentTool, args: dict[str, Any]) -> Any:
        row = started.row
        # A call by the name the script wrote shows the tool's own name once it is known.
        if row.name != tool.name:
            self._state.update_call(row, name=tool.name)
        # Only tools from ctx.tools are callable, so ctx is set here.
        outcome = await self._ctx.execute_tool(tool.name, args)
        changes: dict[str, Any] = {
            "id": outcome.tool_call.id,
            "duration_ms": (clock.monotonic() - started.started_at) * 1000,
            "status": "ok",
        }
        if outcome.is_error:
            changes["status"] = "error"
            changes["error"] = _truncate_text(
                _text_of(outcome.result) or f'Tool "{tool.name}" failed', _ERROR_PREVIEW_CHARS
            )
        self._state.update_call(row, **changes)
        return _to_script_value(tool, outcome)

    def fail(self, started: _NestedRow, error: Exception) -> None:
        """A call that failed before its tool ran. A cancelled one is left
        running: `_ScriptState.finish()` marks it cancelled."""
        self._state.update_call(
            started.row,
            duration_ms=(clock.monotonic() - started.started_at) * 1000,
            status="error",
            error=_truncate_text(str(error), _ERROR_PREVIEW_CHARS),
        )


def _create_sandbox_tool(rendered: RenderedTool, tool: AgentTool, rows: _NestedRows) -> CodemodeTool:
    def execute(args: dict[str, Any]) -> Any:
        return rows.run(rows.start(tool.name, args), tool, args)

    # ALL_TOOLS entries carry the declaration.
    return CodemodeTool(
        name=tool.name,
        execute=execute,
        description=rendered.sample,
        input_schema=rendered.tool.input_schema,
        output_schema=rendered.tool.output_schema,
    )


# How long a call, or a lookup, waits for a pending namespace's tools, in seconds (pi's `PENDING_WAIT_MS`).
_PENDING_WAIT_S = 60.0

# Tools a missing tool's error lists of its namespace.
_MISSING_TOOL_LIST = 10


async def _wait_for_pending(entries: Sequence[PendingNamespace], limit_s: float, cancel: Any = None) -> None:
    """Waits until each of `entries` stopped being pending (its `ready` is
    set), `limit_s` at most for all of them together, or until `cancel`
    fires."""
    deadline = clock.monotonic() + limit_s
    for entry in entries:
        remaining = deadline - clock.monotonic()
        if remaining <= 0 or (cancel is not None and cancel.cancelled):
            return
        if cancel is None:
            await entry.ready.wait(remaining)
        else:
            # `Waiter.any` takes its timeout in microseconds.
            await tonio.Waiter.any(entry.ready, cancel.event, timeout=max(1, round(remaining * 1_000_000)))


class _ScriptPending:
    """The namespaces pending when the script starts, and what it knows of them
    while it runs (pi's `createPendingCalls`). A call to one of their tools
    that the script started without shows as a running row while it waits for
    the namespace, a minute at most, then runs the tool the name names among
    the namespace's (`find_tool_named`: `call_tool('Docs__Search')` calls
    `docs__Search`, which runs `docs__search`), or fails saying whether the
    namespace failed, is still connecting, or has no such tool.

    Each namespace's outcome is its own: `ready` not set means still
    connecting; once set, `failure` holds None or why the tools will not
    come."""

    def __init__(self, ctx: Any, entries: Sequence[PendingNamespace], rows: _NestedRows, *, models: bool) -> None:
        self._ctx = ctx
        self._entries = tuple(entries)
        self._rows = rows
        self._models = models
        # Their names: the script calls their tools by name (`CodemodeSandbox.execute`'s `pending_namespaces`).
        self.names = [entry.namespace.name for entry in self._entries]

    def named(self, wanted: Sequence[str]) -> list[PendingNamespace]:
        return [entry for entry in self._entries if entry.namespace.name in wanted]

    def wait_for(self, names: Sequence[str]) -> Awaitable[None]:
        """Waits until each of the namespaces `names` names stopped being pending, a minute at most."""
        return _wait_for_pending(self.named(names), _PENDING_WAIT_S)

    def still_pending(self) -> list[ToolNamespace]:
        return [entry.namespace for entry in self._entries if not entry.ready.is_set()]

    def arrived(self) -> list[AgentTool]:
        """Tools registered since the script started under one of them."""
        return [tool for name in self.names for tool in self._tools_under(name)]

    def settled(self) -> int:
        """How many of them stopped being pending so far: a catalog built before a change is stale."""
        return sum(1 for entry in self._entries if entry.ready.is_set())

    def _tools_under(self, namespace: str) -> list[AgentTool]:
        if self._ctx is None:
            return []
        return [tool for tool in get_codemode_callable_tools(self._ctx.tools) if tool.name.startswith(f"{namespace}__")]

    def _unavailable(self, name: str, entry: PendingNamespace) -> str:
        namespace = entry.namespace.name
        if not entry.ready.is_set():
            why: str | None = f"{namespace} is still connecting after a minute"
        else:
            failure = entry.failure.fetch()
            why = f"{namespace} failed to connect: {failure}" if failure is not None else None
        if why is not None:
            return f'Tool "{name}" is not available: {why}'
        tools = [tool.name for tool in self._tools_under(namespace)]
        if not tools:
            return f'Tool "{name}" is not available: {namespace} has no tools'
        listed = ", ".join(tools[:_MISSING_TOOL_LIST]) + (", ..." if len(tools) > _MISSING_TOOL_LIST else "")
        return f'Tool "{name}" is not available: {namespace} has no such tool. Its tools: {listed}'

    async def execute(self, name: str, args: dict[str, Any]) -> Any:
        """`CodemodeSandbox.execute`'s `execute_pending`. The sandbox calls only
        under one of `names`, by the namespace's name and the rest as the
        script wrote it."""
        entry = self.named([pending_namespace_of(name, self.names)])[0]
        started = self._rows.start(name, args)
        try:
            await entry.ready.wait(_PENDING_WAIT_S)
            tool = find_tool_named(self._tools_under(entry.namespace.name), name)
            if tool is None:
                raise RuntimeError(self._unavailable(name, entry))
        except Exception as error:
            self._rows.fail(started, error)
            raise
        # Its arguments are treated as a listed tool's: rendered as the stubs render it.
        rendered = render_codemode_tools([to_codemode_declaration(tool)], models=self._models)[0]
        return await self._rows.run(started, tool, drop_none_optionals(rendered.parameters, args))


async def execute_codemode(
    tool_call_id: str,
    params: Mapping[str, Any],
    cancel: Any,
    on_update: Callable[[AgentToolResult], None] | None,
    ctx: Any,
    options: CodemodeToolOptions,
) -> AgentToolResult[CodemodeToolDetails]:
    """Run one script. Without a session context (a plain Agent or a direct
    call) scripts cannot call tools, `store()` starts empty, and writes are
    dropped."""
    started_at = clock.monotonic()
    source = parse_codemode_source(params["code"])
    state = _ScriptState(on_update)
    # Show the script as running before its first nested call, so the row's timer starts.
    state.publish()
    models = options.models and ctx is not None
    type_check = type_check_enabled(options)
    timeout_ms = source.options.timeout_ms if source.options.timeout_ms is not None else math.inf

    # Read before the callable tools: a namespace can stop being pending between the two reads, and read the
    # other way round it would be neither pending nor have tools.
    pending = (
        list(options.get_pending_namespaces()) if ctx is not None and options.get_pending_namespaces is not None else []
    )
    # A type-checked script is checked against the tools there when it starts, so it waits first for the pending
    # namespaces it names: a tool that arrived is then checked like any other. The wait counts toward the
    # script's deadline, and a wait that used the deadline up ends the script before it starts, as pi's wait
    # for a worker does. Unchecked scripts wait in each call instead.
    timed_out: CodemodeError | None = None
    if type_check:
        named = named_pending_namespaces(source.code, pending)
        if named:
            waited_from = clock.monotonic()
            await _wait_for_pending(named, min(_PENDING_WAIT_S, timeout_ms / 1000), cancel)
            if math.isfinite(timeout_ms):
                left = timeout_ms - (clock.monotonic() - waited_from) * 1000
                if left <= 0:
                    timed_out = CodemodeError(kind="timeout", message=f"Execution timed out after {timeout_ms} ms")
                else:
                    # pi's `Math.max(1, Math.round(deadline - waitedMs))` for the wait for a worker.
                    timeout_ms = max(1, round(left))

    rows = _NestedRows(tool_call_id, ctx, state)
    script_pending = _ScriptPending(ctx, pending, rows, models=models)
    # Counted before the tools are read: a namespace that settles after this is caught up by the discovery
    # catalog on its next call.
    settled = script_pending.settled()
    callable_tools = get_codemode_callable_tools(ctx.tools) if ctx is not None else []
    by_name = {tool.name: tool for tool in callable_tools}
    # ALL_TOOLS entries, `api()` and `describe_tool()` carry the declaration with the tool's guidelines.
    guidelines = options.get_tool_guidelines() if options.get_tool_guidelines is not None else {}
    declarations = [to_codemode_declaration(tool, guidelines.get(tool.name, ())) for tool in callable_tools]
    rendered = render_codemode_tools(declarations, models=models)

    pool = options.get_pool()
    if timed_out is not None:
        result = CodemodeResult(ok=False, output=(), calls=(), error=timed_out)
    elif pool is None:
        result = CodemodeResult(
            ok=False, output=(), calls=(), error=CodemodeError(kind="sandbox", message=_NO_POOL_MESSAGE)
        )
    else:
        globals = _create_discovery_globals(declarations, rendered, settled, script_pending, options, models=models)
        if models:
            globals.extend(
                _create_model_globals(
                    ctx.model_registry, tool_call_id, ctx.session_manager.get_session_id(), cancel, state
                )
            )
        sandbox = CodemodeSandbox(
            pool,
            tools=[_create_sandbox_tool(item, by_name[item.tool.name], rows) for item in rendered],
            globals=globals,
            stubs_preamble=stubs_preamble(models),
            timeout_ms=timeout_ms,
            memory_limit_bytes=CODEMODE_MEMORY_LIMIT_BYTES,
            type_check=type_check,
        )
        store = read_codemode_store(ctx.session_manager.get_branch()) if ctx is not None else {}
        # Each script has its own sandbox, done with once `execute` returns
        # (pi closes its worker here); the pool stays with its owner.
        result = await sandbox.execute(
            source.code,
            cancel=cancel,
            store=store,
            pending_namespaces=script_pending.names,
            execute_pending=script_pending.execute,
        )
    details, model_usage, generated_images = state.finish()

    script_output: list[CodemodeOutputItem] = [*result.output]
    if result.ok:
        writes = result.store_writes
        if writes is not None and (writes.set or writes.delete) and options.append_entry is not None:
            await options.append_entry(
                CODEMODE_STORE_ENTRY_TYPE, {"set": dict(writes.set), "delete": list(writes.delete)}
            )
        # pi's extension: a returned value is appended like text().
        if result.value is not None:
            script_output.append(CodemodeTextItem(_value_text(result.value)))
    items = _format_output(script_output)
    if not result.ok:
        items.append(TextContent(text=f"Script error:\n{_format_error(result.error, details.calls)}"))
    if generated_images > 0 and not any(item.type == "image" for item in items):
        items.append(
            TextContent(
                text=f"Note: models.generate_images() returned {generated_images} "
                f"image{'' if generated_images == 1 else 's'} that the "
                "script did not show. Show each image block of result['output'] with image(block)."
            )
        )

    max_tokens = source.options.max_output_tokens
    items, full_output_path = await _truncate_output(
        _join_adjacent_text(items), max_tokens if max_tokens is not None else _DEFAULT_MAX_OUTPUT_TOKENS
    )
    # After truncation, which joins the text items and moves images after them,
    # so each path stays next to its image and is never cut.
    output = _join_adjacent_text(await _save_images(items))
    wall_time = f"{clock.monotonic() - started_at:.1f}"
    header = f"{'Script completed' if result.ok else 'Script failed'}\nWall time {wall_time} seconds\nOutput:\n"
    return AgentToolResult(
        content=[TextContent(text=header), *output],
        details=replace(details, full_output_path=full_output_path),
        usage=model_usage,
        is_error=None if result.ok else True,
    )


@dataclass(frozen=True, slots=True)
class _BuiltCatalog:
    """A discovery catalog and how many pending namespaces had settled when its build started."""

    catalog: DiscoveryCatalog
    settled: int


def _create_discovery_globals(
    declarations: Sequence[CodemodeTool],
    rendered: Sequence[RenderedTool],
    settled: int,
    pending: _ScriptPending,
    options: CodemodeToolOptions,
    *,
    models: bool,
) -> list[CodemodeGlobal]:
    """`api()`, `search_tools()`, `describe_tool()`, and `describe_namespace()`:
    lookup and ranked search over the script's nested tools and their
    namespaces, also the tools that arrived under a pending namespace,
    answered by pidrei-codemode's `discover`. A lookup that names a pending
    namespace (`named_namespaces`) waits for it first, a minute at most; a
    search across namespaces answers from what is there and lists the
    namespaces still connecting. The catalog holds the declarations rendered
    with the stubs.

    pi builds the catalog on the first discovery call and again after a
    pending namespace settled. Here the discovery calls of one script run in
    parallel, so it is built before the script starts, which is cheap (it
    collects what the rendering already produced, and the tools' namespaces in
    one read), and built again, whole, once a pending namespace settled. The
    catalog and the settled count read before its build are one value: a
    build that raced a later one is built again on the next call. A rebuild
    renders the script's start tools first, in their order, then the arrived
    ones, in one pass, so the start tools keep the type names of the stubs.
    `declarations` and `rendered` are the script's start tools, read after
    `settled` was counted."""

    def build(start: Sequence[RenderedTool] | None, settled: int) -> _BuiltCatalog:
        # The pending namespaces first: their tools are registered before they stop being pending.
        still_pending = pending.still_pending()
        items = start
        if items is None:
            known = {declaration.name for declaration in declarations}
            guidelines = options.get_tool_guidelines() if options.get_tool_guidelines is not None else {}
            arrived = [
                to_codemode_declaration(tool, guidelines.get(tool.name, ()))
                for tool in pending.arrived()
                if tool.name not in known
            ]
            items = render_codemode_tools([*declarations, *arrived], models=models)
        by_tool = options.get_tool_namespaces() if options.get_tool_namespaces is not None else {}
        namespaces: dict[str, DiscoveryNamespace] = {}
        tools = []
        for item in items:
            namespace = by_tool.get(item.tool.name)
            if namespace is not None and namespace.name not in namespaces:
                namespaces[namespace.name] = to_discovery_namespace(namespace)
            tools.append(DiscoveryTool.of(item, namespace.name if namespace is not None else None))
        for namespace in still_pending:
            namespaces[namespace.name] = replace(
                namespaces.get(namespace.name) or to_discovery_namespace(namespace), pending=True
            )
        return _BuiltCatalog(DiscoveryCatalog(tools=tuple(tools), namespaces=tuple(namespaces.values())), settled)

    built = build(rendered, settled)

    def current() -> DiscoveryCatalog:
        nonlocal built
        latest = built
        count = pending.settled()
        if latest.settled != count:
            latest = built = build(None, count)
        return latest.catalog

    def answer(name: DiscoveryGlobal) -> Callable[[tuple[Any, ...], dict[str, Any]], Any]:
        async def execute(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            waiting = [
                namespace.name for namespace in named_namespaces(current(), name, args, kwargs) if namespace.pending
            ]
            await pending.wait_for(waiting)
            return discover(current(), name, args, kwargs)

        return execute

    return [
        CodemodeGlobal(name=name, execute=answer(name), signature=DISCOVERY_SIGNATURES[name])
        for name in DISCOVERY_GLOBALS
    ]


def _create_model_globals(
    registry: Any, tool_call_id: str, session_id: str | None, cancel: Any, state: _ScriptState
) -> list[CodemodeGlobal]:
    """`models.*` for scripts: the model registry methods documented in
    docs/codemode.md. Classifier and image calls appear as nested call rows so
    the renderer shows them, and their usage is added to the result. Rows show
    only the model, never prompts or image data."""
    limiter = Semaphore(_MAX_CONCURRENT_MODEL_CALLS)
    counter_guard = threading.Lock()
    call_count = 0
    # pi's `...(sessionId ? { sessionId } : {})`: an empty id is not sent.
    request_session_id = session_id or None

    def next_call_number() -> int:
        nonlocal call_count
        with counter_guard:
            call_count += 1
            return call_count

    async def run_model_call(
        name: str,
        model_type: Literal["classifier", "image"],
        bound: dict[str, Any],
        check_context: Callable[[Any], Any],
        run: Callable[[AnyModel, Any], Any],
    ) -> Any:
        """Resolve the script's model by provider and id only, check the
        context, then run the call as a nested call row. A script-supplied
        baseUrl or headers must never receive the credentials."""
        model = bound.get("model")
        list_hint = (
            f"List the {model_type} models you can use with models.get_available_of_type({_compact_json(model_type)})."
        )
        if (
            not isinstance(model, dict)
            or not isinstance(model.get("provider"), str)
            or not isinstance(model.get("id"), str)
        ):
            none_hint = (
                " models.get_model_of_type() returns None for an unknown provider or id." if model is None else ""
            )
            raise TypeError(
                f"{name}() expects {_with_article(model_type)} model as its first argument, got "
                f"{_describe_value(model)}.{none_hint} {list_hint}"
            )
        provider, model_id = model["provider"], model["id"]
        ref = f"{provider}/{model_id}"
        resolved = registry.get_model_of_type(model_type, provider, model_id)
        if resolved is None:
            actual = next(
                (
                    other
                    for other in _MODEL_TYPES
                    if other != model_type and registry.get_model_of_type(other, provider, model_id) is not None
                ),
                None,
            )
            raise ValueError(
                f'"{ref}" is {_with_article(actual)} model, not {_with_article(model_type)} model. {list_hint}'
                if actual is not None
                else f'Unknown {model_type} model "{ref}". {list_hint}'
            )
        checked = check_context(bound.get("context"))

        row = _CallRow(
            id=f"{tool_call_id}/{name}/{next_call_number()}", name=name, args=f"{resolved.provider}/{resolved.id}"
        )
        state.add_call(row)
        started_at = clock.monotonic()
        async with limiter:
            result = await run(resolved, checked)
        changes: dict[str, Any] = {
            "duration_ms": (clock.monotonic() - started_at) * 1000,
            "status": "ok"
            if result.stop_reason == "stop"
            else "cancelled"
            if result.stop_reason == "aborted"
            else "error",
        }
        if result.error_message:
            changes["error"] = _truncate_text(result.error_message, _ERROR_PREVIEW_CHARS)
        if result.usage is not None:
            changes["cost"] = result.usage.cost.total
            state.add_model_usage(result.usage)
        state.update_call(row, **changes)
        return to_wire_value(result)

    async def get_models_of_type(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        bound = _bind("models.get_models_of_type", args, kwargs, ("type", "provider"))
        models = registry.get_models_of_type(_to_model_type(bound.get("type")), _to_provider(bound.get("provider")))
        return [_to_model_info(model) for model in models]

    async def get_available_of_type(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        bound = _bind("models.get_available_of_type", args, kwargs, ("type", "provider"))
        available = await registry.get_available_of_type(
            _to_model_type(bound.get("type")), _to_provider(bound.get("provider")), AuthOperationOptions(cancel=cancel)
        )
        return [_to_model_info(model) for model in available]

    async def get_model_of_type(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        bound = _bind("models.get_model_of_type", args, kwargs, ("type", "provider", "id"))
        provider, model_id = bound.get("provider"), bound.get("id")
        if not isinstance(provider, str) or not isinstance(model_id, str):
            given = ", ".join(_describe_value(value) for value in bound.values())
            raise TypeError(
                f"models.get_model_of_type(type, provider, id) expects three strings, got ({given}). The provider "
                'and the id are separate arguments, for example models.get_model_of_type("classifier", "typesafe", '
                '"jev-latest").'
            )
        model = registry.get_model_of_type(_to_model_type(bound.get("type")), provider, model_id)
        return None if model is None else _to_model_info(model)

    async def classify(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        bound = _bind("models.classify", args, kwargs, ("model", "context"))
        return await run_model_call(
            "models.classify",
            "classifier",
            bound,
            _check_classifier_context,
            lambda resolved, context: registry.classify(
                resolved, context, ClassifierOptions(cancel=cancel, session_id=request_session_id)
            ),
        )

    async def generate_images(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        bound = _bind("models.generate_images", args, kwargs, ("model", "context", "aspect_ratio", "size"))

        def check(context: Any) -> tuple[ImagesContext, dict[str, str]]:
            # The context first, then the options, as pi checks them.
            return _check_images_context(context), _check_images_options(bound.get("aspect_ratio"), bound.get("size"))

        async def run(resolved: AnyModel, checked: tuple[ImagesContext, dict[str, str]]) -> Any:
            context, options = checked
            result = await registry.generate_images(
                resolved, context, ImagesOptions(**options, cancel=cancel, session_id=request_session_id)
            )
            state.add_generated_images(sum(1 for block in result.output if block.type == "image"))
            return result

        return await run_model_call("models.generate_images", "image", bound, check, run)

    implementations = {
        "models.get_models_of_type": get_models_of_type,
        "models.get_available_of_type": get_available_of_type,
        "models.get_model_of_type": get_model_of_type,
        "models.classify": classify,
        "models.generate_images": generate_images,
    }
    signatures = global_signatures(True)
    return [
        CodemodeGlobal(name=name, execute=execute, signature=signatures[name])
        for name, execute in implementations.items()
    ]
