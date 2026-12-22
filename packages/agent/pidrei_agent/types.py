"""Agent-level types (port of pi `agent/src/types.ts`)."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pidrei_ai.types import (
    AssistantMessage,
    AssistantMessageEvent,
    ImageContent,
    Message,
    Model,
    NestedToolCalls,
    SimpleStreamOptions,
    TextContent,
    ToolCall,
    ToolResultMessage,
    TranscriptContext,
    Usage,
)
from pidrei_ai.utils.event_stream import AssistantMessageEventStream
from pidrei_utils.cancel import CancelToken


# Stream function used by the agent loop. Async-only (async-only callback
# policy): `Models.stream_simple` returns the stream handle synchronously, so
# wiring it here takes a thin `async def` adapter. The loop passes a
# normalized transcript: the system prompt and tool declarations are carried
# by the transcript's system messages, never by `context.system_prompt` or
# `context.tools`. Contract: must not raise for request/model/runtime
# failures — failures must be encoded in the returned stream via protocol
# events and a final AssistantMessage with stop_reason "error"/"aborted" and
# error_message.
type StreamFn = Callable[
    [Model, TranscriptContext, SimpleStreamOptions | None],
    Awaitable[AssistantMessageEventStream],
]

# How tool calls from a single assistant message are executed:
# - "sequential": each tool call is prepared, executed, and finalized before the next one starts.
# - "parallel": tool calls are prepared sequentially, then allowed tools execute concurrently.
#   `tool_execution_end` is emitted in tool completion order after each tool is finalized,
#   while tool-result message artifacts are emitted later in assistant source order.
type ToolExecutionMode = Literal["sequential", "parallel"]

# How many queued user messages are injected when the agent loop reaches a queue drain point.
type QueueMode = Literal["all", "one-at-a-time"]

# Thinking/reasoning level for models that support it. Unlike pi-ai's
# `ThinkingLevel`, the agent-level union includes "off" (pi redeclares it the
# same way in agent/src/types.ts).
type ThinkingLevel = Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"]

# Union of LLM messages + app-defined custom messages. pi models the custom arm
# with declaration merging; in Python any object with a `role` attribute (and
# `timestamp`) can participate — `convert_to_llm` owns turning custom messages
# into LLM messages or filtering them out.
type AgentMessage = Message | Any

# A single tool call content block emitted by an assistant message.
AgentToolCall = ToolCall


@dataclass(slots=True)
class AgentToolResult[TDetails]:
    """Final or partial result produced by a tool."""

    # Text or image content returned to the model.
    content: list[TextContent | ImageContent] = field(default_factory=list)
    # Arbitrary structured details for logs or UI rendering.
    details: TDetails | None = None
    # Machine-readable result matching the tool's `output_schema`, for
    # programmatic callers. Not sent to the model; `content` remains the
    # model-facing result.
    structured_content: Any = None
    # Usage from the final tool execution itself, if available. Not used for
    # main LLM context accounting.
    usage: Usage | None = None
    # Report a failure without raising. The model sees `content` as an error
    # result, like a raised error, but `details` and `structured_content` are
    # kept for the UI and programmatic callers.
    is_error: bool | None = None
    # Hint that the agent should stop after the current tool batch. Early
    # termination only happens when every finalized tool result in the batch
    # sets this to True.
    terminate: bool | None = None
    # pidrei-only: the calls this tool made to other tools and their summed
    # usage, folded by the tool wrapper when `execute` returned. The loop puts
    # them on the tool result message (pi's session attaches them at
    # `message_start`, after the hooks), so `usage` stays the tool's own for the
    # `after_tool_call` hooks.
    nested_calls: NestedToolCalls | None = None
    nested_usage: Usage | None = None


@dataclass(slots=True)
class AgentToolCallOutcome:
    """Final outcome of a tool call after hooks ran."""

    tool_call: AgentToolCall
    result: AgentToolResult[Any]
    is_error: bool
    # Milliseconds `execute()` took, measured with a monotonic clock; None when the tool did not run.
    duration_ms: int | None = None


# Callback used by tools to stream partial execution updates. The callback is
# scoped to the current `execute()` invocation; calls made after the tool
# settles are ignored.
type AgentToolUpdateCallback[TDetails] = Callable[[AgentToolResult[TDetails]], None]

# Compatibility shim for raw tool-call arguments before schema validation.
type PrepareArguments = Callable[[Any], Any]


class AgentTool[TDetails]:
    """Tool definition used by the agent runtime.

    pi builds tools as object literals typed `AgentTool`; the Python port uses
    a base class — concrete tools subclass it (or applications construct
    lightweight instances) and implement `execute`, which raises on failure
    or returns a result with `is_error=True`; it does not only describe the
    failure in `content`.

    `execute` is an `async def`, or a plain function returning an awaitable.
    The loop calls the tools of one assistant message in the model's order,
    but an `async def` runs nothing at the call: only a plain function runs
    its start in that order.
    """

    name: str
    label: str
    description: str
    parameters: dict[str, Any]  # JSON Schema of the arguments (pi: any JSON Schema object)
    # pi-ai `Tool` field carried through (adapters read it when converting tools).
    constrained_sampling: Any = None
    # Recovery policy for an effect whose durable intent exists but whose outcome is unknown.
    replay: Literal["never", "safe"] | None = None
    # Per-tool execution mode override; None applies the loop default.
    execution_mode: ToolExecutionMode | None = None
    prepare_arguments: PrepareArguments | None = None
    # JSON Schema of `structured_content` in successful results. Tools that
    # declare it should always set `structured_content`.
    output_schema: dict[str, Any] | None = None

    async def execute(
        self,
        tool_call_id: str,
        params: Any,
        cancel: CancelToken | None,
        on_update: AgentToolUpdateCallback[TDetails] | None,
    ) -> AgentToolResult[TDetails]:
        raise NotImplementedError


@dataclass(slots=True)
class AgentContext:
    """Context snapshot passed into the low-level agent loop."""

    # Transcript visible to the model.
    messages: list[AgentMessage]
    # Tools available for execution in this run.
    tools: list[AgentTool] | None = None


@dataclass(slots=True)
class BeforeToolCallResult:
    """Result returned from `before_tool_call`.

    Returning `block=True` prevents the tool from executing; the loop emits an
    error tool result instead, with `reason` as its text (or a default blocked
    message).
    """

    block: bool | None = None
    reason: str | None = None
    # Hint that the agent should stop after the current tool batch when this
    # call is blocked. Early termination only happens when every finalized tool
    # result in the batch sets this to true.
    terminate: bool | None = None


@dataclass(slots=True)
class AfterToolCallResult:
    """Partial override returned from `after_tool_call`.

    Merge semantics are field-by-field: a provided (non-None) field replaces
    the corresponding tool result value in full; None keeps the original,
    except that `content` provided without `structured_content` drops the
    structured content, because it may no longer match the content. Return it
    along with `content` to keep it. There is no deep merge.
    """

    content: list[TextContent | ImageContent] | None = None
    details: Any = None
    structured_content: Any = None
    is_error: bool | None = None
    # Usage from the final tool execution itself, if available. Not used for
    # main LLM context accounting.
    usage: Usage | None = None
    # Hint that the agent should stop after the current tool batch. Early
    # termination only happens when every finalized tool result in the batch
    # sets this to True.
    terminate: bool | None = None


@dataclass(slots=True)
class BeforeToolCallContext:
    """Context passed to `before_tool_call`."""

    # The assistant message that requested the tool call.
    assistant_message: AssistantMessage
    # The raw tool call block from `assistant_message.content`.
    tool_call: AgentToolCall
    # Validated tool arguments for the target tool schema.
    args: Any
    # Current agent context at the time the tool call is prepared.
    context: AgentContext


@dataclass(slots=True)
class AfterToolCallContext:
    """Context passed to `after_tool_call`."""

    # The assistant message that requested the tool call.
    assistant_message: AssistantMessage
    # The raw tool call block from `assistant_message.content`.
    tool_call: AgentToolCall
    # Validated tool arguments for the target tool schema.
    args: Any
    # The executed tool result before any `after_tool_call` overrides are applied.
    result: AgentToolResult[Any]
    # Whether the executed tool result is currently treated as an error.
    is_error: bool
    # Current agent context at the time the tool call is finalized.
    context: AgentContext


@dataclass(slots=True)
class AgentTurnContext:
    """Context passed to completed-turn callbacks (`finish_turn`, `prepare_next_turn`)."""

    # The assistant message that completed the turn.
    message: AssistantMessage
    # Tool result messages emitted for the completed turn.
    tool_results: list[ToolResultMessage]
    # Current agent context after the turn's assistant message and tool results
    # have been appended.
    context: AgentContext
    # Messages that this loop invocation will return if it exits at this point.
    new_messages: list[AgentMessage]


@dataclass(slots=True, frozen=True)
class AgentTurnDecision:
    """Decision returned by `finish_turn`. Returning None preserves normal scheduling."""

    action: Literal["continue", "end"]


# Called after a completed assistant turn and all of its tool-result messages, but
# before `turn_end`. On a normal turn, `AgentTurnDecision("continue")` ensures one next
# provider request. Tool-result, steering, or follow-up scheduling can satisfy that
# request and adds no extra request; otherwise the loop continues once with the current
# context. Error and aborted responses remain hard exits.
type FinishTurn = Callable[[AgentTurnContext, CancelToken | None], Awaitable[AgentTurnDecision | None]]


PrepareNextTurnContext = AgentTurnContext


@dataclass(slots=True)
class AgentLoopTurnUpdate:
    """Replacement runtime state used by the agent loop before the next provider request."""

    # Context for the next provider request.
    context: AgentContext | None = None
    # Messages to append before the next provider request, with normal lifecycle events.
    messages: list[AgentMessage] | None = None
    # Model for the next provider request.
    model: Model | None = None
    # Thinking level for the next provider request (None keeps the current one).
    thinking_level: ThinkingLevel | None = None


@dataclass(slots=True)
class PrepareRequestContext:
    """Runtime state available immediately before a conversational provider request."""

    context: AgentContext
    model: Model
    thinking_level: ThinkingLevel


@dataclass(slots=True)
class AgentRequestUpdate:
    """Replacement runtime state for the provider request being prepared
    (pi: `Omit<AgentLoopTurnUpdate, "messages">`)."""

    context: AgentContext | None = None
    model: Model | None = None
    # None keeps the current thinking level.
    thinking_level: ThinkingLevel | None = None


# Called immediately before every conversational provider request, including the first.
# Pending messages have already been appended and emitted when this callback runs.
type PrepareRequest = Callable[[PrepareRequestContext, CancelToken | None], Awaitable[AgentRequestUpdate | None]]


@dataclass(slots=True, kw_only=True)
class AgentLoopConfig(SimpleStreamOptions):
    """Agent loop configuration (extends the provider stream options like pi).

    All hook contracts mirror pi's behavior: hooks must not raise — raising
    interrupts the low-level loop without producing a normal event sequence.
    Every hook must return an awaitable (async-only callback policy; pi types
    several as `T | Promise<T>` unions, a JS-ism this port deliberately does
    not carry). A sync `def` returning an awaitable satisfies the contract.
    """

    model: Model

    # Converts AgentMessage[] to LLM-compatible Message[] (SystemMessage,
    # UserMessage, AssistantMessage, or ToolResultMessage) before each LLM
    # call; messages that cannot be converted must be filtered out.
    convert_to_llm: Callable[[list[AgentMessage]], Awaitable[list[Message]]]

    # Optional transform applied to the context before `convert_to_llm`
    # (context-window management, external injection, ...).
    transform_context: Callable[[list[AgentMessage], CancelToken | None], Awaitable[list[AgentMessage]]] | None = None

    # Resolves an API key dynamically for each LLM call (short-lived tokens).
    get_api_key: Callable[[str], Awaitable[str | None]] | None = None

    # Called after the assistant message and all tool-result messages have been
    # emitted, immediately before `turn_end`. `AgentTurnDecision("end")` ends the run
    # without polling queues or preparing another request. On a normal turn,
    # `AgentTurnDecision("continue")` ensures one next provider request; tool-result,
    # steering, or follow-up scheduling can satisfy it and adds no extra request,
    # otherwise the loop continues once with the current context. None preserves
    # normal scheduling. Error and aborted responses remain hard exits.
    finish_turn: FinishTurn | None = None

    # Called immediately before every conversational provider request, including the
    # first. Pending messages have already been appended. The returned context, model,
    # and thinking level replace the runtime values for this and later requests in the
    # run. This hook does not poll queues.
    prepare_request: PrepareRequest | None = None

    # Called after `turn_end` when the loop will continue, immediately before
    # the next turn starts. Return replacement context/model/thinking state or
    # messages to append to affect that turn, or None to keep current.
    prepare_next_turn: Callable[[PrepareNextTurnContext], Awaitable[AgentLoopTurnUpdate | None]] | None = None

    # Returns steering messages to inject into the conversation mid-run.
    # Async-only, like pi's `() => Promise<AgentMessage[]>`.
    get_steering_messages: Callable[[], Awaitable[list[AgentMessage]]] | None = None

    # Returns follow-up messages to process after the agent would otherwise stop.
    # Async-only, like pi's `() => Promise<AgentMessage[]>`.
    get_follow_up_messages: Callable[[], Awaitable[list[AgentMessage]]] | None = None

    # Tool execution mode. Default: "parallel".
    tool_execution: ToolExecutionMode | None = None

    # Called before a tool executes, after argument validation. Return
    # `BeforeToolCallResult(block=True)` to prevent execution. Async-only,
    # like pi's `=> Promise<BeforeToolCallResult | undefined>`.
    before_tool_call: (
        Callable[
            [BeforeToolCallContext, CancelToken | None],
            Awaitable[BeforeToolCallResult | None],
        ]
        | None
    ) = None

    # Called after a tool finishes executing, before `tool_execution_end` and
    # tool-result message events are emitted. Async-only, like pi's
    # `=> Promise<AfterToolCallResult | undefined>`.
    after_tool_call: (
        Callable[
            [AfterToolCallContext, CancelToken | None],
            Awaitable[AfterToolCallResult | None],
        ]
        | None
    ) = None

    # The error text of a call naming a tool that is not in `context.tools`
    # (`run_tool_call()`: its `tools`); unset or None: `Tool <name> not found`.
    # Lets the app say where such a tool is, as for a tool only other tools may
    # call. The hooks do not run for the call. Synchronous, as in pi.
    missing_tool_error: Callable[[AgentToolCall], str | None] | None = None


# --- events -------------------------------------------------------------------
# Events emitted by the agent for UI updates. `agent_end` is the last event
# emitted for a run.


@dataclass(slots=True)
class AgentStartEvent:
    type: Literal["agent_start"] = "agent_start"


@dataclass(slots=True)
class AgentEndEvent:
    messages: list[AgentMessage]
    type: Literal["agent_end"] = "agent_end"


@dataclass(slots=True)
class TurnStartEvent:
    type: Literal["turn_start"] = "turn_start"


@dataclass(slots=True)
class TurnEndEvent:
    # A turn is one assistant response + any tool calls/results.
    message: AgentMessage
    tool_results: list[ToolResultMessage]
    type: Literal["turn_end"] = "turn_end"


@dataclass(slots=True)
class MessageStartEvent:
    # Emitted for system, user, assistant, and toolResult messages.
    message: AgentMessage
    type: Literal["message_start"] = "message_start"


@dataclass(slots=True)
class MessageUpdateEvent:
    # Only emitted for assistant messages during streaming.
    message: AgentMessage
    assistant_message_event: AssistantMessageEvent
    type: Literal["message_update"] = "message_update"


@dataclass(slots=True)
class MessageEndEvent:
    message: AgentMessage
    type: Literal["message_end"] = "message_end"


# `parent_tool_call_id` is set on the `tool_execution_*` events of calls another
# tool made (pi types it on the session's events; pidrei delivers those events
# through `Agent.observe`, so the agent's event types carry it).


@dataclass(slots=True)
class ToolExecutionStartEvent:
    tool_call_id: str
    tool_name: str
    args: Any
    parent_tool_call_id: str | None = None
    type: Literal["tool_execution_start"] = "tool_execution_start"


@dataclass(slots=True)
class ToolExecutionUpdateEvent:
    tool_call_id: str
    tool_name: str
    args: Any
    partial_result: Any
    parent_tool_call_id: str | None = None
    type: Literal["tool_execution_update"] = "tool_execution_update"


@dataclass(slots=True)
class ToolExecutionEndEvent:
    tool_call_id: str
    tool_name: str
    result: Any
    is_error: bool
    # Milliseconds `execute()` took, measured with a monotonic clock; None when the tool did not run.
    duration_ms: int | None = None
    parent_tool_call_id: str | None = None
    type: Literal["tool_execution_end"] = "tool_execution_end"


type AgentEvent = (
    AgentStartEvent
    | AgentEndEvent
    | TurnStartEvent
    | TurnEndEvent
    | MessageStartEvent
    | MessageUpdateEvent
    | MessageEndEvent
    | ToolExecutionStartEvent
    | ToolExecutionUpdateEvent
    | ToolExecutionEndEvent
)
