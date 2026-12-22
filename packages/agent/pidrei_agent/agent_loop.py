"""Agent loop (port of pi `agent/src/agent-loop.ts`).

Works with `AgentMessage` throughout; transforms to `Message[]` only at the
LLM call boundary.

Concurrency notes (vs pi's single JS thread):
- The event sink is awaitable-returning (async-only callback policy);
  `agent_loop`/`agent_loop_continue` adapt `EventStream.push` through a thin
  async wrapper. Tool `on_update` callbacks are sync (tool contract), so each
  tool call owns an unbounded channel drained by one forwarder task: updates
  reach the sink live and in order, and the forwarder is joined before the
  call finalizes — pi's `Promise.resolve(emit(...))` + `Promise.all`.
- Parallel tool execution is true parallelism: each prepared call's `execute`
  is called in source order on the loop's coroutine, then what the calls
  returned runs in concurrent coroutines. `tool_execution_end` is emitted in
  completion order; tool-result messages are persisted and emitted in
  assistant source order (pi's ordering contract, enforced by construction).
"""

from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, replace
from typing import Any, Protocol

import tonio.colored as tonio
from tonio.colored.sync import channel

from pidrei_ai.types import (
    AssistantMessage,
    ClientIdentity,
    Context,
    NestedToolCalls,
    SystemMessage,
    TextContent,
    ToolResultMessage,
    Usage,
)
from pidrei_ai.utils.callbacks import maybe_call
from pidrei_ai.utils.event_stream import EventStream
from pidrei_ai.utils.identity import PIDREI_ATTRIBUTION, merge_client_identity
from pidrei_ai.utils.transcript import (
    ToolStateChanges,
    get_current_tools,
    get_tool_state_changes,
    normalize_context,
    to_tool_declaration,
)
from pidrei_ai.utils.usage import combine_usage
from pidrei_ai.utils.validation import validate_tool_arguments
from pidrei_utils import clock
from pidrei_utils.cancel import CancelToken

from .stream_fn import get_default_stream_fn
from .types import (
    AfterToolCallContext,
    AfterToolCallResult,
    AgentContext,
    AgentEndEvent,
    AgentEvent,
    AgentLoopConfig,
    AgentMessage,
    AgentStartEvent,
    AgentTool,
    AgentToolCall,
    AgentToolCallOutcome,
    AgentToolResult,
    BeforeToolCallContext,
    BeforeToolCallResult,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    PrepareNextTurnContext,
    PrepareRequestContext,
    StreamFn,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    TurnEndEvent,
    TurnStartEvent,
)


# Event sink; must return an awaitable (async-only callback policy — pi types
# this `Promise<void> | void`, but two shapes per slot is what let dropped
# coroutines hide).
type AgentEventSink = Callable[[AgentEvent], Awaitable[None]]

# Request identity of agent loops: pidrei-ai's defaults with provider
# attribution to pidrei. `AgentLoopConfig.identity` overrides it field by field.
DEFAULT_AGENT_IDENTITY: ClientIdentity = {"attribution": PIDREI_ATTRIBUTION}


def agent_loop(
    prompts: list[AgentMessage],
    context: AgentContext,
    config: AgentLoopConfig,
    cancel: CancelToken | None = None,
    stream_fn: StreamFn | None = None,
) -> EventStream[AgentEvent, list[AgentMessage]]:
    """Start an agent loop with new prompt messages.

    The prompts are added to the context and events are emitted for them.
    """
    stream = _create_agent_stream()

    async def push_event(event: AgentEvent) -> None:
        stream.push(event)

    async def run() -> None:
        messages = await run_agent_loop(prompts, context, config, push_event, cancel, stream_fn)
        stream.end(messages)

    stream.spawn_producer(run())
    return stream


def agent_loop_continue(
    context: AgentContext,
    config: AgentLoopConfig,
    cancel: CancelToken | None = None,
    stream_fn: StreamFn | None = None,
) -> EventStream[AgentEvent, list[AgentMessage]]:
    """Continue an agent loop from the current context without adding a new message.

    Used for retries — the context already has a user message or tool results.
    The last message in context must convert to a `user` or `toolResult`
    message via `convert_to_llm`; this cannot be validated here.
    """
    if len(context.messages) == 0:
        raise Exception("Cannot continue: no messages in context")

    if getattr(context.messages[-1], "role", None) == "assistant":
        raise Exception("Cannot continue from message role: assistant")

    stream = _create_agent_stream()

    async def push_event(event: AgentEvent) -> None:
        stream.push(event)

    async def run() -> None:
        messages = await run_agent_loop_continue(context, config, push_event, cancel, stream_fn)
        stream.end(messages)

    stream.spawn_producer(run())
    return stream


async def run_agent_loop(
    prompts: list[AgentMessage],
    context: AgentContext,
    config: AgentLoopConfig,
    emit: AgentEventSink,
    cancel: CancelToken | None = None,
    stream_fn: StreamFn | None = None,
) -> list[AgentMessage]:
    initial_messages = _declare_tool_changes(context, prompts)
    new_messages: list[AgentMessage] = [*initial_messages]
    current_context = replace(context, messages=[*context.messages, *initial_messages])

    await emit(AgentStartEvent())
    await emit(TurnStartEvent())
    for message in initial_messages:
        await emit(MessageStartEvent(message=message))
        await emit(MessageEndEvent(message=message))

    await _run_loop(
        current_context,
        new_messages,
        config,
        cancel,
        emit,
        stream_fn if stream_fn is not None else get_default_stream_fn(),
    )
    return new_messages


async def run_agent_loop_continue(
    context: AgentContext,
    config: AgentLoopConfig,
    emit: AgentEventSink,
    cancel: CancelToken | None = None,
    stream_fn: StreamFn | None = None,
) -> list[AgentMessage]:
    if len(context.messages) == 0:
        raise Exception("Cannot continue: no messages in context")

    if getattr(context.messages[-1], "role", None) == "assistant":
        raise Exception("Cannot continue from message role: assistant")

    new_messages: list[AgentMessage] = []
    current_context = replace(context)

    await emit(AgentStartEvent())
    await emit(TurnStartEvent())

    await _run_loop(
        current_context,
        new_messages,
        config,
        cancel,
        emit,
        stream_fn if stream_fn is not None else get_default_stream_fn(),
    )
    return new_messages


def _create_agent_stream() -> EventStream[AgentEvent, list[AgentMessage]]:
    return EventStream(
        lambda event: event.type == "agent_end",
        lambda event: event.messages if event.type == "agent_end" else [],
    )


async def _run_loop(
    initial_context: AgentContext,
    new_messages: list[AgentMessage],
    initial_config: AgentLoopConfig,
    cancel: CancelToken | None,
    emit: AgentEventSink,
    stream_function: StreamFn,
) -> None:
    """Main loop logic shared by `agent_loop` and `agent_loop_continue`."""
    current_context = initial_context
    config = initial_config
    last_completed_turn: PrepareNextTurnContext | None = None
    explicit_continuation = False
    # Check for steering messages at start (user may have typed while waiting).
    pending_messages: list[AgentMessage] = []
    if config.get_steering_messages is not None:
        pending_messages = (await config.get_steering_messages()) or []

    # Outer loop: continues when queued follow-up messages arrive after the agent would stop.
    while True:
        has_more_tool_calls = True

        # Inner loop: process tool calls and steering messages.
        while has_more_tool_calls or pending_messages:
            prepared_messages: list[AgentMessage] = []
            if last_completed_turn is not None:
                next_turn_snapshot = await maybe_call(config.prepare_next_turn, last_completed_turn)
                if next_turn_snapshot:
                    current_context = (
                        next_turn_snapshot.context if next_turn_snapshot.context is not None else current_context
                    )
                    prepared_messages = next_turn_snapshot.messages or []
                    config = replace(
                        config,
                        model=next_turn_snapshot.model if next_turn_snapshot.model is not None else config.model,
                        reasoning=(
                            config.reasoning
                            if next_turn_snapshot.thinking_level is None
                            else (
                                None
                                if next_turn_snapshot.thinking_level == "off"
                                else next_turn_snapshot.thinking_level
                            )
                        ),
                    )
                # Preparation can be long-running (for example, compaction). Pick up steering
                # queued while it ran. Only poll again if the earlier poll returned nothing;
                # otherwise one-at-a-time mode would deliver two messages in this turn.
                if not pending_messages and config.get_steering_messages is not None:
                    pending_messages = (await config.get_steering_messages()) or []
                await emit(TurnStartEvent())

            # Process prepared and queued messages before the next assistant response.
            for message in _declare_tool_changes(current_context, [*prepared_messages, *pending_messages]):
                await emit(MessageStartEvent(message=message))
                await emit(MessageEndEvent(message=message))
                current_context.messages.append(message)
                new_messages.append(message)
            pending_messages = []

            if config.prepare_request is not None:
                request_update = await config.prepare_request(
                    PrepareRequestContext(
                        context=current_context,
                        model=config.model,
                        thinking_level=config.reasoning if config.reasoning is not None else "off",
                    ),
                    cancel,
                )
                if request_update:
                    current_context = request_update.context if request_update.context is not None else current_context
                    config = replace(
                        config,
                        model=request_update.model if request_update.model is not None else config.model,
                        reasoning=(
                            config.reasoning
                            if request_update.thinking_level is None
                            else None
                            if request_update.thinking_level == "off"
                            else request_update.thinking_level
                        ),
                    )

            # Stream assistant response.
            message = await _stream_assistant_response(current_context, config, cancel, emit, stream_function)
            new_messages.append(message)

            if message.stop_reason in ("error", "aborted"):
                last_completed_turn = PrepareNextTurnContext(
                    message=message,
                    tool_results=[],
                    context=current_context,
                    new_messages=new_messages,
                )
                if config.finish_turn is not None:
                    await config.finish_turn(last_completed_turn, cancel)
                await emit(TurnEndEvent(message=message, tool_results=[]))
                await emit(AgentEndEvent(messages=new_messages))
                return

            # Check for tool calls.
            tool_calls = [block for block in message.content if block.type == "toolCall"]

            tool_results: list[ToolResultMessage] = []
            has_more_tool_calls = False
            if tool_calls:
                # A "length" stop means the output was cut off by the token limit, so
                # every tool call in the message may carry truncated arguments. Fail
                # them all instead of executing potentially borked calls.
                executed_tool_batch = (
                    await _fail_tool_calls_from_truncated_message(tool_calls, emit)
                    if message.stop_reason == "length"
                    else await _execute_tool_calls(current_context, message, config, cancel, emit)
                )
                tool_results.extend(executed_tool_batch.messages)
                has_more_tool_calls = not executed_tool_batch.terminate

                for result in tool_results:
                    current_context.messages.append(result)
                    new_messages.append(result)

            last_completed_turn = PrepareNextTurnContext(
                message=message,
                tool_results=tool_results,
                context=current_context,
                new_messages=new_messages,
            )
            decision = await config.finish_turn(last_completed_turn, cancel) if config.finish_turn is not None else None
            await emit(TurnEndEvent(message=message, tool_results=tool_results))

            if decision is not None and decision.action == "end":
                await emit(AgentEndEvent(messages=new_messages))
                return

            explicit_continuation = decision is not None and decision.action == "continue"
            pending_messages = []
            if config.get_steering_messages is not None:
                pending_messages = (await config.get_steering_messages()) or []
            if has_more_tool_calls or pending_messages:
                explicit_continuation = False

        # Agent would stop here. Check for follow-up messages.
        follow_up_messages = []
        if config.get_follow_up_messages is not None:
            follow_up_messages = (await config.get_follow_up_messages()) or []
        if follow_up_messages:
            # Set as pending so the inner loop processes them.
            explicit_continuation = False
            pending_messages = follow_up_messages
            continue

        # No natural request was selected, so fulfill the continuation decision with one context-only turn.
        if explicit_continuation:
            explicit_continuation = False
            continue

        # No more messages, exit.
        break

    await emit(AgentEndEvent(messages=new_messages))


def _declare_tool_changes(context: AgentContext, pending_messages: list[AgentMessage]) -> list[AgentMessage]:
    """Declare tool loadout changes to the model.

    `context.tools` is what the runtime can execute; the transcript's system messages declare
    what the model may call. Before each request the difference becomes `tools_added` and
    `tools_removed` on a system message. When a pending system message exists, its tool fields
    are treated as intent and replaced with the delta between the committed transcript and
    the executable set, so replay always yields exactly `context.tools`. Otherwise a new
    system message is inserted before the first non-system pending message.
    """
    system_index = -1
    for i in range(len(pending_messages) - 1, -1, -1):
        if getattr(pending_messages[i], "role", None) == "system":
            system_index = i
            break
    pending: SystemMessage | None = pending_messages[system_index] if system_index != -1 else None
    baseline = (
        [
            _with_tool_changes(pending, _NO_CHANGES) if index == system_index else message
            for index, message in enumerate(pending_messages)
        ]
        if pending is not None
        else pending_messages
    )
    changes = get_tool_state_changes(
        get_current_tools([*context.messages, *baseline]),
        [to_tool_declaration(tool) for tool in context.tools or []],
    )
    unchanged = len(changes.tools_added) == 0 and len(changes.tools_removed) == 0

    if pending is not None:
        # Keep the caller's message object when it already declares no tool changes.
        if unchanged and not pending.tools_added and not pending.tools_removed:
            return pending_messages
        return [
            _with_tool_changes(pending, changes) if index == system_index else message
            for index, message in enumerate(baseline)
        ]
    if unchanged:
        return pending_messages
    update = _with_tool_changes(SystemMessage(content="", timestamp=clock.now_ms()), changes)
    index = next(
        (i for i, message in enumerate(pending_messages) if getattr(message, "role", None) != "system"),
        len(pending_messages),
    )
    return [*pending_messages[:index], update, *pending_messages[index:]]


_NO_CHANGES = ToolStateChanges(tools_added=[], tools_removed=[])


def _with_tool_changes(message: SystemMessage, changes: ToolStateChanges) -> SystemMessage:
    """Copy a system message with its tool fields replaced by `changes`; empty lists omit the field."""
    return replace(
        message,
        tools_added=changes.tools_added if changes.tools_added else None,
        tools_removed=changes.tools_removed if changes.tools_removed else None,
    )


async def _stream_assistant_response(
    context: AgentContext,
    config: AgentLoopConfig,
    cancel: CancelToken | None,
    emit: AgentEventSink,
    stream_function: StreamFn,
) -> AssistantMessage:
    """Stream an assistant response from the LLM.

    This is where AgentMessage[] gets transformed to Message[] for the LLM.
    """
    # Apply context transform if configured (AgentMessage[] → AgentMessage[]).
    messages = context.messages
    if config.transform_context is not None:
        messages = await config.transform_context(messages, cancel)

    # Convert to LLM-compatible messages (AgentMessage[] → Message[]).
    llm_messages = await config.convert_to_llm(messages)

    llm_context = normalize_context(Context(messages=llm_messages))

    # Resolve API key (important for expiring tokens).
    resolved_api_key = (await maybe_call(config.get_api_key, config.model.provider)) or config.api_key

    # pi spreads the whole config into the stream options; the dataclass copy
    # carries the same fields (config extends SimpleStreamOptions).
    response = await stream_function(
        config.model,
        llm_context,
        replace(
            config,
            api_key=resolved_api_key,
            identity=merge_client_identity(DEFAULT_AGENT_IDENTITY, config.identity),
            cancel=cancel,
        ),
    )

    async def result() -> AssistantMessage:
        # Record the requested level, whichever stream function answered.
        return replace(await response.result(), thinking_level=config.reasoning or "off")

    partial_message: AssistantMessage | None = None
    added_partial = False

    async for event in response:
        if event.type == "start":
            partial_message = event.partial
            context.messages.append(partial_message)
            added_partial = True
            await emit(MessageStartEvent(message=replace(partial_message)))
        elif event.type in (
            "text_start",
            "text_delta",
            "text_end",
            "thinking_start",
            "thinking_delta",
            "thinking_end",
            "toolcall_start",
            "toolcall_delta",
            "toolcall_end",
        ):
            if partial_message is not None:
                partial_message = event.partial
                context.messages[-1] = partial_message
                await emit(MessageUpdateEvent(message=replace(partial_message), assistant_message_event=event))
        elif event.type in ("done", "error"):
            final_message = await result()
            if added_partial:
                context.messages[-1] = final_message
            else:
                context.messages.append(final_message)
            if not added_partial:
                await emit(MessageStartEvent(message=replace(final_message)))
            await emit(MessageEndEvent(message=final_message))
            return final_message

    final_message = await result()
    if added_partial:
        context.messages[-1] = final_message
    else:
        context.messages.append(final_message)
        await emit(MessageStartEvent(message=replace(final_message)))
    await emit(MessageEndEvent(message=final_message))
    return final_message


@dataclass(slots=True)
class _ExecutedToolCallBatch:
    messages: list[ToolResultMessage]
    terminate: bool


@dataclass(slots=True)
class _PreparedToolCall:
    tool_call: AgentToolCall
    tool: AgentTool
    args: Any


@dataclass(slots=True)
class _ImmediateToolCallOutcome:
    result: AgentToolResult[Any]
    is_error: bool


@dataclass(slots=True, frozen=True)
class _NestedCallsRecord:
    """The nested calls and usage the tool wrapper folded onto a result. Kept
    beside the result, not on it: pi attaches them at `message_start`, so
    neither the hooks nor `tool_execution_end` see them."""

    calls: NestedToolCalls | None = None
    usage: Usage | None = None


_NO_NESTED_CALLS = _NestedCallsRecord()


@dataclass(slots=True)
class _ExecutedToolCallOutcome:
    result: AgentToolResult[Any]
    is_error: bool
    duration_ms: int
    nested: _NestedCallsRecord = _NO_NESTED_CALLS


@dataclass(slots=True)
class _FinalizedToolCallOutcome:
    tool_call: AgentToolCall
    result: AgentToolResult[Any]
    is_error: bool
    nested: _NestedCallsRecord = _NO_NESTED_CALLS
    # Milliseconds `execute()` took; None when the tool did not run.
    duration_ms: int | None = None


# The `before_tool_call` and `after_tool_call` hooks of `AgentLoopConfig`, and its `missing_tool_error`
# (pi: `Pick<AgentLoopConfig, "beforeToolCall" | "afterToolCall" | "missingToolError">`).
class ToolCallHooks(Protocol):
    before_tool_call: (
        Callable[[BeforeToolCallContext, CancelToken | None], Awaitable[BeforeToolCallResult | None]] | None
    )
    after_tool_call: Callable[[AfterToolCallContext, CancelToken | None], Awaitable[AfterToolCallResult | None]] | None
    missing_tool_error: Callable[[AgentToolCall], str | None] | None


# Receives a tool's partial results. Async-only.
type ToolUpdateSink = Callable[[AgentToolResult[Any]], Awaitable[None]]


@dataclass(slots=True, kw_only=True)
class RunToolCallOptions:
    """Options for `run_tool_call`."""

    # Tools the call resolves against.
    tools: list[AgentTool]
    # Passed to the hooks as the message that issued the call.
    assistant_message: AssistantMessage
    # Passed to the hooks as the current agent context.
    context: AgentContext
    before_tool_call: (
        Callable[[BeforeToolCallContext, CancelToken | None], Awaitable[BeforeToolCallResult | None]] | None
    ) = None
    after_tool_call: (
        Callable[[AfterToolCallContext, CancelToken | None], Awaitable[AfterToolCallResult | None]] | None
    ) = None
    missing_tool_error: Callable[[AgentToolCall], str | None] | None = None
    cancel: CancelToken | None = None
    on_update: ToolUpdateSink | None = None


async def run_tool_call(tool_call: AgentToolCall, options: RunToolCallOptions) -> AgentToolCallOutcome:
    """Run one tool call through the same steps as a model-issued call:
    argument preparation, schema validation, `before_tool_call`, execution,
    and `after_tool_call`. Emits no events and adds no messages. Tools that
    call other tools use this so the hooks (for example permission checks)
    apply to those calls too.

    Never raises for tool failures: a cancelled `cancel`, unknown tools,
    validation errors, blocked calls, and raised errors come back as
    `is_error=True`. A cancelled `cancel` is checked first, before the hooks
    run.
    """
    cancel = options.cancel
    preparation = await _prepare_tool_call(
        options.context, options.assistant_message, tool_call, options, cancel, options.tools
    )
    if isinstance(preparation, _ImmediateToolCallOutcome):
        return AgentToolCallOutcome(tool_call=tool_call, result=preparation.result, is_error=preparation.is_error)
    executed = await _execute_prepared_tool_call(preparation, cancel, options.on_update or _ignore_update)
    finalized = await _finalize_executed_tool_call(
        options.context, options.assistant_message, preparation, executed, options, cancel
    )
    return AgentToolCallOutcome(
        tool_call=finalized.tool_call,
        result=finalized.result,
        is_error=finalized.is_error,
        duration_ms=finalized.duration_ms,
    )


async def _ignore_update(_partial_result: AgentToolResult[Any]) -> None:
    pass


def _emit_tool_execution_update(tool_call: AgentToolCall, emit: AgentEventSink) -> ToolUpdateSink:
    def sink(partial_result: AgentToolResult[Any]) -> Awaitable[None]:
        return emit(
            ToolExecutionUpdateEvent(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                args=tool_call.arguments,
                partial_result=partial_result,
            )
        )

    return sink


async def _fail_tool_calls_from_truncated_message(
    tool_calls: list[AgentToolCall],
    emit: AgentEventSink,
) -> _ExecutedToolCallBatch:
    """Fail all tool calls from an assistant message truncated by the token limit.

    Streamed tool-call arguments are finalized with a best-effort JSON salvage
    parser, so a truncated message can yield tool calls whose arguments parse
    and validate but are silently incomplete. None of them are safe to execute;
    report each as an error so the model can re-issue them.
    """
    messages: list[ToolResultMessage] = []
    for tool_call in tool_calls:
        await emit(
            ToolExecutionStartEvent(tool_call_id=tool_call.id, tool_name=tool_call.name, args=tool_call.arguments)
        )
        finalized = _FinalizedToolCallOutcome(
            tool_call=tool_call,
            result=_create_error_tool_result(
                f'Tool call "{tool_call.name}" was not executed: the response hit the output token limit, '
                "so its arguments may be truncated. Re-issue the tool call with complete arguments."
            ),
            is_error=True,
        )
        await _emit_tool_execution_end(finalized, emit)
        tool_result_message = _create_tool_result_message(finalized)
        await _emit_tool_result_message(tool_result_message, emit)
        messages.append(tool_result_message)
    return _ExecutedToolCallBatch(messages=messages, terminate=False)


async def _execute_tool_calls(
    current_context: AgentContext,
    assistant_message: AssistantMessage,
    config: AgentLoopConfig,
    cancel: CancelToken | None,
    emit: AgentEventSink,
) -> _ExecutedToolCallBatch:
    tool_calls = [block for block in assistant_message.content if block.type == "toolCall"]
    tools = current_context.tools or []
    has_sequential_tool_call = any(
        next((tool.execution_mode for tool in tools if tool.name == tool_call.name), None) == "sequential"
        for tool_call in tool_calls
    )
    if config.tool_execution == "sequential" or has_sequential_tool_call:
        return await _execute_tool_calls_sequential(
            current_context, assistant_message, tool_calls, config, cancel, emit
        )
    return await _execute_tool_calls_parallel(current_context, assistant_message, tool_calls, config, cancel, emit)


async def _execute_tool_calls_sequential(
    current_context: AgentContext,
    assistant_message: AssistantMessage,
    tool_calls: list[AgentToolCall],
    config: AgentLoopConfig,
    cancel: CancelToken | None,
    emit: AgentEventSink,
) -> _ExecutedToolCallBatch:
    finalized_calls: list[_FinalizedToolCallOutcome] = []
    messages: list[ToolResultMessage] = []

    for tool_call in tool_calls:
        await emit(
            ToolExecutionStartEvent(tool_call_id=tool_call.id, tool_name=tool_call.name, args=tool_call.arguments)
        )

        preparation = await _prepare_tool_call(current_context, assistant_message, tool_call, config, cancel)
        if isinstance(preparation, _ImmediateToolCallOutcome):
            finalized = _FinalizedToolCallOutcome(
                tool_call=tool_call, result=preparation.result, is_error=preparation.is_error
            )
        else:
            executed = await _execute_prepared_tool_call(
                preparation, cancel, _emit_tool_execution_update(tool_call, emit)
            )
            finalized = await _finalize_executed_tool_call(
                current_context, assistant_message, preparation, executed, config, cancel
            )

        await _emit_tool_execution_end(finalized, emit)
        tool_result_message = _create_tool_result_message(finalized)
        await _emit_tool_result_message(tool_result_message, emit)
        finalized_calls.append(finalized)
        messages.append(tool_result_message)

    return _ExecutedToolCallBatch(messages=messages, terminate=_should_terminate_tool_batch(finalized_calls))


async def _execute_tool_calls_parallel(
    current_context: AgentContext,
    assistant_message: AssistantMessage,
    tool_calls: list[AgentToolCall],
    config: AgentLoopConfig,
    cancel: CancelToken | None,
    emit: AgentEventSink,
) -> _ExecutedToolCallBatch:
    entries: list[_FinalizedToolCallOutcome | _PreparedToolCall] = []

    for tool_call in tool_calls:
        await emit(
            ToolExecutionStartEvent(tool_call_id=tool_call.id, tool_name=tool_call.name, args=tool_call.arguments)
        )

        preparation = await _prepare_tool_call(current_context, assistant_message, tool_call, config, cancel)
        if isinstance(preparation, _ImmediateToolCallOutcome):
            finalized = _FinalizedToolCallOutcome(
                tool_call=tool_call, result=preparation.result, is_error=preparation.is_error
            )
            await _emit_tool_execution_end(finalized, emit)
            entries.append(finalized)
            continue

        entries.append(preparation)

    async def already_finalized(finalized: _FinalizedToolCallOutcome) -> _FinalizedToolCallOutcome:
        return finalized

    async def abort_call(prepared: _PreparedToolCall) -> _FinalizedToolCallOutcome:
        finalized = _FinalizedToolCallOutcome(
            tool_call=prepared.tool_call,
            result=_create_error_tool_result("Operation aborted"),
            is_error=True,
        )
        await _emit_tool_execution_end(finalized, emit)
        return finalized

    async def finish_call(
        prepared: _PreparedToolCall, execution: Awaitable[_ExecutedToolCallOutcome]
    ) -> _FinalizedToolCallOutcome:
        executed = await execution
        finalized = await _finalize_executed_tool_call(
            current_context, assistant_message, prepared, executed, config, cancel
        )
        await _emit_tool_execution_end(finalized, emit)
        return finalized

    def start_entry(
        entry: _FinalizedToolCallOutcome | _PreparedToolCall,
    ) -> Coroutine[Any, Any, _FinalizedToolCallOutcome]:
        if isinstance(entry, _FinalizedToolCallOutcome):
            return already_finalized(entry)
        if cancel is not None and cancel.cancelled:
            return abort_call(entry)
        return finish_call(
            entry,
            _execute_prepared_tool_call(entry, cancel, _emit_tool_execution_update(entry.tool_call, emit)),
        )

    # Every tool's `execute` is called here, in source order, before any body
    # goes on (pi: the synchronous prefix of each entry inside `Promise.all`),
    # so a plain-function tool can take a place in line at call time.
    # The rest is true parallelism: the calls run as concurrent coroutines;
    # `tonio.spawn` returns results in submission (source) order.
    coros = [start_entry(entry) for entry in entries]
    if not coros:
        ordered_finalized_calls: list[_FinalizedToolCallOutcome] = []
    elif len(coros) == 1:
        ordered_finalized_calls = [await tonio.spawn(coros[0])]
    else:
        ordered_finalized_calls = list(await tonio.spawn(*coros))

    messages: list[ToolResultMessage] = []
    for finalized in ordered_finalized_calls:
        tool_result_message = _create_tool_result_message(finalized)
        await _emit_tool_result_message(tool_result_message, emit)
        messages.append(tool_result_message)

    return _ExecutedToolCallBatch(messages=messages, terminate=_should_terminate_tool_batch(ordered_finalized_calls))


def _should_terminate_tool_batch(finalized_calls: list[_FinalizedToolCallOutcome]) -> bool:
    return len(finalized_calls) > 0 and all(finalized.result.terminate is True for finalized in finalized_calls)


def _prepare_tool_call_arguments(tool: AgentTool, tool_call: AgentToolCall) -> AgentToolCall:
    if tool.prepare_arguments is None:
        return tool_call
    prepared_arguments = tool.prepare_arguments(tool_call.arguments)
    if prepared_arguments is tool_call.arguments:
        return tool_call
    return replace(tool_call, arguments=prepared_arguments)


async def _prepare_tool_call(
    current_context: AgentContext,
    assistant_message: AssistantMessage,
    tool_call: AgentToolCall,
    config: ToolCallHooks,
    cancel: CancelToken | None,
    tools: list[AgentTool] | None = None,
) -> _PreparedToolCall | _ImmediateToolCallOutcome:
    # Once aborted, skip preparation and the hooks; callers still record this result, so no call
    # is left without one (#9986).
    if cancel is not None and cancel.cancelled:
        return _ImmediateToolCallOutcome(result=_create_error_tool_result("Operation aborted"), is_error=True)
    candidates = tools if tools is not None else current_context.tools or []
    tool = next((entry for entry in candidates if entry.name == tool_call.name), None)
    if tool is None:
        error = config.missing_tool_error(tool_call) if config.missing_tool_error is not None else None
        return _ImmediateToolCallOutcome(
            result=_create_error_tool_result(error if error is not None else f"Tool {tool_call.name} not found"),
            is_error=True,
        )

    try:
        prepared_tool_call = _prepare_tool_call_arguments(tool, tool_call)
        validated_args = validate_tool_arguments(tool, prepared_tool_call)
        if config.before_tool_call is not None:
            before_result = await config.before_tool_call(
                BeforeToolCallContext(
                    assistant_message=assistant_message,
                    tool_call=tool_call,
                    args=validated_args,
                    context=current_context,
                ),
                cancel,
            )
            if cancel is not None and cancel.cancelled:
                return _ImmediateToolCallOutcome(result=_create_error_tool_result("Operation aborted"), is_error=True)
            if before_result is not None and before_result.block:
                result = _create_error_tool_result(before_result.reason or "Tool execution was blocked")
                if before_result.terminate is True:
                    result.terminate = True
                return _ImmediateToolCallOutcome(result=result, is_error=True)
        return _PreparedToolCall(tool_call=tool_call, tool=tool, args=validated_args)
    except Exception as error:
        return _ImmediateToolCallOutcome(result=_create_error_tool_result(str(error)), is_error=True)


def _execute_prepared_tool_call(
    prepared: _PreparedToolCall,
    cancel: CancelToken | None,
    on_update: ToolUpdateSink,
) -> Awaitable[_ExecutedToolCallOutcome]:
    """Call the tool's `execute` now, and return an awaitable for its outcome.

    A plain function, so the parallel path can make the calls in source order
    before any of them goes on. `execute` may be an `async def` or a plain
    function returning an awaitable; a raise from the call itself becomes the
    same error outcome as one from the awaitable.
    """
    # The tool's `on_update` is sync (tool contract). pi's `updateEvents.push(
    # Promise.resolve(onUpdate(...)))` starts the sink synchronously, so updates
    # are delivered live; a Python coroutine only runs once awaited or spawned.
    # A per-call channel + one forwarder task gives the same thing: updates are
    # delivered as they arrive, in order, and the forwarder is joined at
    # settle (pi's `Promise.all(updateEvents)`).
    accepting_updates = True
    update_sender, update_receiver = channel.unbounded()

    async def forward_updates() -> None:
        while True:
            partial_result = await update_receiver.receive()
            if partial_result is None:
                return
            await on_update(partial_result)

    forwarder = tonio.spawn(forward_updates())

    def tool_on_update(partial_result: AgentToolResult[Any]) -> None:
        if not accepting_updates:
            return
        update_sender.send(partial_result)

    def settle_updates() -> Awaitable[Any]:
        """Stop accepting updates; the awaitable is done once those sent are delivered."""
        nonlocal accepting_updates
        accepting_updates = False
        update_sender.send(None)
        return forwarder

    started_at = clock.monotonic()

    def elapsed() -> int:
        # pi: Math.round(performance.now() - startedAt); half-up rounding.
        return int((clock.monotonic() - started_at) * 1000 + 0.5)

    def fail(error: Exception) -> Awaitable[_ExecutedToolCallOutcome]:
        executed = _ExecutedToolCallOutcome(
            result=_create_error_tool_result(str(error)), is_error=True, duration_ms=elapsed()
        )
        settled = settle_updates() if accepting_updates else None

        async def outcome() -> _ExecutedToolCallOutcome:
            if settled is not None:
                await settled
            return executed

        return outcome()

    try:
        running = prepared.tool.execute(prepared.tool_call.id, prepared.args, cancel, tool_on_update)
    except Exception as error:
        return fail(error)

    async def finish() -> _ExecutedToolCallOutcome:
        try:
            result = await running
            duration_ms = elapsed()
            await settle_updates()
            nested = _NO_NESTED_CALLS
            if result.nested_calls is not None or result.nested_usage is not None:
                nested = _NestedCallsRecord(calls=result.nested_calls, usage=result.nested_usage)
                result = replace(result, nested_calls=None, nested_usage=None)
            return _ExecutedToolCallOutcome(
                result=result, is_error=result.is_error is True, duration_ms=duration_ms, nested=nested
            )
        except Exception as error:
            return await fail(error)

    return finish()


async def _finalize_executed_tool_call(
    current_context: AgentContext,
    assistant_message: AssistantMessage,
    prepared: _PreparedToolCall,
    executed: _ExecutedToolCallOutcome,
    config: ToolCallHooks,
    cancel: CancelToken | None,
) -> _FinalizedToolCallOutcome:
    result = executed.result
    is_error = executed.is_error

    if config.after_tool_call is not None:
        try:
            after_result = await config.after_tool_call(
                AfterToolCallContext(
                    assistant_message=assistant_message,
                    tool_call=prepared.tool_call,
                    args=prepared.args,
                    result=result,
                    is_error=is_error,
                    context=current_context,
                ),
                cancel,
            )
            if after_result is not None:
                # Structured content not replaced along with the content may no longer match it.
                structured_content = after_result.structured_content
                if structured_content is None and after_result.content is None:
                    structured_content = result.structured_content
                result = replace(
                    result,
                    content=after_result.content if after_result.content is not None else result.content,
                    details=after_result.details if after_result.details is not None else result.details,
                    usage=after_result.usage if after_result.usage is not None else result.usage,
                    terminate=after_result.terminate if after_result.terminate is not None else result.terminate,
                    structured_content=structured_content,
                )
                is_error = after_result.is_error if after_result.is_error is not None else is_error
        except Exception as error:
            result = _create_error_tool_result(str(error))
            is_error = True

    return _FinalizedToolCallOutcome(
        tool_call=prepared.tool_call,
        result=result,
        is_error=is_error,
        nested=executed.nested,
        duration_ms=executed.duration_ms,
    )


def _create_error_tool_result(message: str) -> AgentToolResult[Any]:
    return AgentToolResult(content=[TextContent(text=message)], details={})


def _emit_tool_execution_end(finalized: _FinalizedToolCallOutcome, emit: AgentEventSink) -> Awaitable[None]:
    return emit(
        ToolExecutionEndEvent(
            tool_call_id=finalized.tool_call.id,
            tool_name=finalized.tool_call.name,
            result=finalized.result,
            is_error=finalized.is_error,
            duration_ms=finalized.duration_ms,
        )
    )


def _create_tool_result_message(finalized: _FinalizedToolCallOutcome) -> ToolResultMessage:
    usage = finalized.result.usage
    nested = finalized.nested
    if nested.usage is not None:
        # Nested results are not persisted, so their usage counts through the parent's.
        usage = combine_usage(usage, nested.usage) if usage is not None else nested.usage
    return ToolResultMessage(
        tool_call_id=finalized.tool_call.id,
        tool_name=finalized.tool_call.name,
        # Untyped tools can return results without content; normalize so the
        # null never enters session history or provider payloads.
        content=finalized.result.content if finalized.result.content is not None else [],
        details=finalized.result.details,
        usage=usage,
        nested_calls=nested.calls,
        is_error=finalized.is_error,
        duration_ms=finalized.duration_ms,
        timestamp=clock.now_ms(),
    )


async def _emit_tool_result_message(tool_result_message: ToolResultMessage, emit: AgentEventSink) -> None:
    await emit(MessageStartEvent(message=tool_result_message))
    await emit(MessageEndEvent(message=tool_result_message))
