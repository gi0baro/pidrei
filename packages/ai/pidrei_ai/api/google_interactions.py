"""Port of pi's Google Interactions adapter (packages/ai/src/api/google-interactions.ts).

Google Interactions API on the Google AI Ultra plan: `POST <baseUrl>/interactions:createPerUserQuota`, with
the OAuth access token in the `Authorization` header (set by the provider's auth).

Stateless use only: every request sends `store: false` and the full conversation as typed steps
(`user_input`, `thought`, `function_call`, `function_result`, `model_output`). The response is an SSE
stream of step events (`step.start`, `step.delta`, `step.stop`) closed by `interaction.completed`.

pi types the steps and events with `@google/genai`'s `Interactions` namespace (type-only); here they are the
plain dicts that go into the request body and come out of the stream. The request goes through `options.fetch`
or the pooled transport (`http.default_fetch`), as pi's `options.fetch ?? globalThis.fetch`. pi's header
timeout aborts the fetch; here a timer token ends the wait for the head (`run_cancellable`), and the request's
own read timeout also bounds each body read, as in the other adapters (`http.request_timeout`).
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

from pidrei_ai.api.constrained_sampling import get_json_schema_tool_parameters
from pidrei_ai.api.google_interactions_errors import classify_google_interactions_error
from pidrei_ai.api.google_shared import ResolvedGoogleThinkingLevel, resolve_google_thinking_level
from pidrei_ai.api.simple_options import build_base_options
from pidrei_ai.api.transform_messages import transform_messages
from pidrei_ai.builders import (
    AssistantMessageBuilder,
    TextContentBuilder,
    ThinkingContentBuilder,
    ToolCallBuilder,
    UsageBuilder,
)
from pidrei_ai.registry import calculate_cost, clamp_thinking_level
from pidrei_ai.types import (
    AssistantMessageEvent,
    DoneEvent,
    ErrorEvent,
    ImageContent,
    Model,
    ProviderResponse,
    SimpleStreamOptions,
    StartEvent,
    StopReason,
    StreamOptions,
    TextContent,
    TextDeltaEvent,
    TextEndEvent,
    TextStartEvent,
    ThinkingDeltaEvent,
    ThinkingEndEvent,
    ThinkingStartEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    TranscriptContext,
)
from pidrei_ai.utils.callbacks import maybe_call
from pidrei_ai.utils.diagnostics import append_network_error_diagnostic
from pidrei_ai.utils.error_body import format_provider_error, normalize_provider_error
from pidrei_ai.utils.event_stream import AssistantMessageEventStream
from pidrei_ai.utils.headers import provider_headers_to_record
from pidrei_ai.utils.identity import get_identity_headers
from pidrei_ai.utils.json_parse import parse_tool_call_arguments
from pidrei_ai.utils.provider_retry import retry_provider_request
from pidrei_ai.utils.sanitize_unicode import sanitize_surrogates
from pidrei_ai.utils.sse import iterate_sse_messages
from pidrei_ai.utils.streaming_json import ToolCallArgumentsStream
from pidrei_ai.utils.text import get_system_message_text
from pidrei_ai.utils.transcript import (
    collapse_system_messages,
    get_current_tools,
    get_initial_system_message,
    without_initial_system_message,
)
from pidrei_http import http
from pidrei_utils import clock, timers
from pidrei_utils.cancel import CancelToken, combine_cancel_tokens, run_cancellable


@dataclass(slots=True)
class GoogleInteractionsOptions(StreamOptions):
    tool_choice: str | None = None  # "auto" | "none" | "any"
    # Sent as `generation_config.thinking_level`; omitted means the model default.
    thinking_level: ResolvedGoogleThinkingLevel | None = None


class GoogleInteractionsResponseError(Exception):
    """HTTP failure that `retry_provider_request` may retry, deciding by `status` and `headers`. Final failures
    are raised as plain errors. No `body` field, so `normalize_provider_error` keeps the readable message."""

    def __init__(self, status: int, headers: dict[str, str], message: str):
        super().__init__(message)
        self.status = status
        # Lowercased names: the retry helper reads `retry-after` and `x-should-retry` from them.
        self.headers = headers


def _interactions_options(options: StreamOptions | None) -> GoogleInteractionsOptions:
    if isinstance(options, GoogleInteractionsOptions):
        return options
    if options is None:
        return GoogleInteractionsOptions()
    values = {f.name: getattr(options, f.name) for f in fields(StreamOptions)}
    return GoogleInteractionsOptions(**values)


def _format_ms(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def stream(
    model: Model,
    context: TranscriptContext,
    options: StreamOptions | None = None,
    *,
    into: AssistantMessageEventStream | None = None,
) -> AssistantMessageEventStream:
    opts = _interactions_options(options)
    out_stream = into if into is not None else AssistantMessageEventStream()

    output = AssistantMessageBuilder(
        content=[],
        api=model.api,
        provider=model.provider,
        model=model.id,
        usage=UsageBuilder(),
        stop_reason="pending",
        timestamp=clock.now_ms(),
    )
    out_stream.partial = output

    async def _attempt(url: str, payload: Any) -> Any:
        # `timeout_ms` covers the wait for the response headers, as in the other APIs: turns can stream for many
        # minutes. pi leaves stalls in the body to the HTTP client's idle timeout, which pidrei's callers pass as
        # `timeout_ms`, so the request applies it to each body read too. The caller's token stays attached so an
        # abort still stops the stream.
        timeout_ms = opts.timeout_ms
        header_timeout = CancelToken()
        timer = timers.Timeout(timeout_ms, header_timeout.cancel) if timeout_ms is not None and timeout_ms > 0 else None
        combined = combine_cancel_tokens(opts.cancel, header_timeout)
        fetch = opts.fetch if opts.fetch is not None else http.default_fetch
        headers = provider_headers_to_record(
            get_identity_headers(model, opts.identity),
            {"accept": "text/event-stream", "content-type": "application/json"},
            opts.headers,
        )
        handover = http.ResponseHandover()
        try:
            await run_cancellable(
                handover.take(
                    lambda: fetch(
                        http.build_request(
                            "POST", url, json=payload, headers=headers, timeout=http.request_timeout(timeout_ms)
                        ),
                        env=opts.env,
                    )
                ),
                combined.token,
            )
            response = handover.claim()
        except Exception as error:
            # The request's own read timeout bounds the head at the same deadline as the timer. A connect or pool
            # timeout has its own, shorter bound and stays the transport error it is.
            timed_out = header_timeout.cancelled or isinstance(error, http.ReadTimeout)
            if timer is not None and timed_out and (opts.cancel is None or not opts.cancel.cancelled):
                raise RuntimeError(f"Google response headers timed out after {_format_ms(timeout_ms)}ms") from error
            raise
        finally:
            if timer is not None:
                timer.cancel()
            combined.cleanup()
            # Does nothing once the response is claimed.
            handover.abandon()

        # pi's `headersToRecord`: lowercased names.
        response_headers = {name.lower(): value for name, value in response.headers.items()}
        try:
            await maybe_call(
                opts.on_response, ProviderResponse(status=response.status_code, headers=response_headers), model
            )
            if not 200 <= response.status_code < 300:
                status = response.status_code
                # `utf-8-sig`: pi's `Response.text()` drops a leading BOM.
                body = (await response.read()).decode("utf-8-sig", "replace")
                error = classify_google_interactions_error(
                    status=status, headers=response_headers, body=body, model_id=model.id
                )
                if error.final:
                    raise RuntimeError(error.message)
                raise GoogleInteractionsResponseError(status, response_headers, error.message)
        except BaseException:
            http.abandon_response(response)
            raise
        return response

    async def _run() -> None:
        try:
            has_authorization = any(name.lower() == "authorization" for name in opts.headers or {})
            if not has_authorization:
                raise RuntimeError(f"No credentials for provider: {model.provider}")
            url = f"{model.base_url.rstrip('/')}/interactions:createPerUserQuota"
            payload: Any = build_request(model, context, opts)
            next_payload = await maybe_call(opts.on_payload, payload, model)
            if next_payload is not None:
                payload = next_payload

            response = await retry_provider_request(
                lambda: _attempt(url, payload),
                max_retries=opts.max_retries if opts.max_retries is not None else 0,
                max_retry_delay_ms=opts.max_retry_delay_ms,
                cancel=opts.cancel,
            )

            out_stream.push(StartEvent(partial=output))
            converter = _StepConverter(model, output, out_stream.push)
            body = response.iter_bytes()
            ended = False
            try:
                async for message in iterate_sse_messages(body):
                    data = message.data
                    # Google sends `[DONE]` after `interaction.completed`.
                    if not data or data == "[DONE]":
                        continue
                    event = json.loads(data)
                    await maybe_call(opts.on_provider_stream_event, event, model)
                    converter.handle(event)
                    if converter.status is not None:
                        break
                ended = True
            finally:
                # The stream is complete once `interaction.completed` arrived: the rest of the body is drained.
                await http.finish_body(body, response, drain=ended, cancel=opts.cancel)

            if opts.cancel is not None and opts.cancel.cancelled:
                raise RuntimeError("Request was aborted")
            # A stream that closes before interaction.completed is an interrupted turn, not a short answer.
            if converter.status is None:
                raise RuntimeError("Google stream ended before interaction.completed")
            output.raw_stop_reason = converter.status
            reason = _map_status(converter.status)
            if reason == "error":
                raise RuntimeError(f"Interaction ended with status {converter.status}")
            output.stop_reason = reason

            out_stream.push(DoneEvent(reason=reason, message=output))
            out_stream.end()
        except Exception as error:
            output.stop_reason = "aborted" if opts.cancel is not None and opts.cancel.cancelled else "error"
            output.error_message = format_provider_error(normalize_provider_error(error))
            append_network_error_diagnostic(output, error)
            out_stream.push(ErrorEvent(reason=output.stop_reason, error=output))
            out_stream.end()

    out_stream.spawn_producer(_run(), opts.cancel)
    return out_stream


def stream_simple(
    model: Model,
    context: TranscriptContext,
    options: SimpleStreamOptions | None = None,
    *,
    into: AssistantMessageEventStream | None = None,
) -> AssistantMessageEventStream:
    opts = _interactions_options(build_base_options(model, context, options))
    opts.tool_choice = options.tool_choice if options is not None else None
    # Gemini 4 models cannot turn thinking off; clamping picks the nearest supported level.
    level = clamp_thinking_level(
        model, options.reasoning if options is not None and options.reasoning is not None else "off"
    )
    if level != "off":
        opts.thinking_level = resolve_google_thinking_level(model, level)
    return stream(model, context, opts, into=into)


def build_request(
    model: Model, context: TranscriptContext, options: GoogleInteractionsOptions | None
) -> dict[str, Any]:
    normalized = collapse_system_messages(context)
    system_message = get_initial_system_message(normalized.messages)
    system_instruction = get_system_message_text(system_message) if system_message is not None else ""
    tools = get_current_tools(normalized.messages)

    generation_config: dict[str, Any] = {}
    if options is not None and options.thinking_level:
        generation_config["thinking_level"] = options.thinking_level
        generation_config["thinking_summaries"] = "auto"
    if options is not None and options.max_tokens is not None:
        generation_config["max_output_tokens"] = options.max_tokens
    if tools and options is not None and options.tool_choice:
        generation_config["tool_choice"] = options.tool_choice

    request: dict[str, Any] = {"model": model.id, "store": False, "stream": True}
    if system_instruction:
        request["system_instruction"] = sanitize_surrogates(system_instruction)
    if tools:
        request["tools"] = [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": get_json_schema_tool_parameters(tool, False),
            }
            for tool in tools
        ]
    if generation_config:
        request["generation_config"] = generation_config
    request["input"] = convert_messages(model, normalized)
    return request


# Signature value Google documents for replaying function calls the model did not sign.
SKIP_THOUGHT_SIGNATURE = "skip_thought_signature_validator"


def convert_messages(model: Model, context: TranscriptContext) -> list[dict[str, Any]]:
    """Convert the transcript to Interactions steps. Signed thought steps are kept only for the same model."""
    messages = transform_messages(without_initial_system_message(context.messages), model)
    steps: list[dict[str, Any]] = []

    for message in messages:
        if message.role == "user":
            content = (
                [{"type": "text", "text": sanitize_surrogates(message.content)}]
                if isinstance(message.content, str)
                else [_convert_content(item) for item in message.content]
            )
            if content:
                steps.append({"type": "user_input", "content": content})
        elif message.role == "assistant":
            # transform_messages already dropped thinking and tool-call signatures from other models.
            signed = False
            for block in message.content:
                if block.type == "thinking":
                    signed = signed or bool(block.thinking_signature)
                    step: dict[str, Any] = {"type": "thought"}
                    if block.thinking_signature:
                        step["signature"] = block.thinking_signature
                    if block.thinking.strip():
                        step["summary"] = [{"type": "text", "text": sanitize_surrogates(block.thinking)}]
                    steps.append(step)
                elif block.type == "text":
                    if not block.text:
                        continue
                    previous = steps[-1] if steps else None
                    text = {"type": "text", "text": sanitize_surrogates(block.text)}
                    if previous is not None and previous["type"] == "model_output":
                        previous["content"] = [*(previous.get("content") or []), text]
                    else:
                        steps.append({"type": "model_output", "content": [text]})
                elif block.type == "toolCall":
                    # Gemini rejects function calls of the current turn without a signed thought step before them,
                    # e.g. after switching from another model mid tool loop. Google's sentinel skips the check.
                    if not signed:
                        steps.append({"type": "thought", "signature": SKIP_THOUGHT_SIGNATURE})
                        signed = True
                    steps.append(
                        {"type": "function_call", "id": block.id, "name": block.name, "arguments": block.arguments}
                    )
        elif message.role == "toolResult":
            # transform_messages already replaced images when the model does not support them.
            images = [item for item in message.content if item.type == "image"]
            text = "\n".join(item.text for item in message.content if item.type == "text")
            step = {
                "type": "function_result",
                "call_id": message.tool_call_id,
                "name": message.tool_name,
                "result": (
                    [
                        *([{"type": "text", "text": sanitize_surrogates(text)}] if text else []),
                        *(_convert_content(image) for image in images),
                    ]
                    if images
                    else sanitize_surrogates(text)
                ),
            }
            if message.is_error:
                step["is_error"] = True
            steps.append(step)
    return steps


def _convert_content(content: TextContent | ImageContent) -> dict[str, Any]:
    if content.type == "text":
        return {"type": "text", "text": sanitize_surrogates(content.text)}
    return {"type": "image", "mime_type": content.mime_type, "data": content.data}


class _StepConverter:
    """Builds the assistant message from step events and emits pidrei stream events."""

    __slots__ = ("_blocks", "_emit", "_model", "_output", "_tool_arguments", "status")

    def __init__(
        self,
        model: Model,
        output: AssistantMessageBuilder,
        emit: Callable[[AssistantMessageEvent], None],
    ) -> None:
        # Final interaction status, set by `interaction.completed`.
        self.status: str | None = None
        self._model = model
        self._output = output
        self._emit = emit
        # Content index of each open step, keyed by the step index on the wire.
        self._blocks: dict[Any, int] = {}
        self._tool_arguments: dict[Any, ToolCallArgumentsStream] = {}

    def handle(self, event: Any) -> None:
        # pi's `switch (event.event_type)` passes over anything it does not know, a value that is no event included.
        if not isinstance(event, dict):
            return
        match event.get("event_type"):
            case "step.start":
                self._start(event.get("index"), event.get("step"))
            case "step.delta":
                self._delta(event.get("index"), event.get("delta"))
            case "step.stop":
                self._stop(event.get("index"))
            case "interaction.completed":
                interaction = event.get("interaction")
                interaction = interaction if isinstance(interaction, dict) else {}
                if not self._output.response_id:
                    self._output.response_id = interaction.get("id")
                usage = interaction.get("usage")
                # pi: `if (usage)`; an empty object is truthy there.
                if isinstance(usage, dict):
                    self._set_usage(usage)
                self.status = interaction.get("status")
            case "error":
                error = event.get("error")
                message = error.get("message") if isinstance(error, dict) else None
                raise RuntimeError(message if message is not None else "Google stream error")

    def _start(self, index: Any, step: Any) -> None:
        if not isinstance(step, dict):
            return
        content = self._output.content
        step_type = step.get("type")
        if step_type == "thought":
            content.append(ThinkingContentBuilder(thinking="", thinking_signature=step.get("signature") or None))
            self._blocks[index] = len(content) - 1
            self._emit(ThinkingStartEvent(content_index=len(content) - 1, partial=self._output))
        elif step_type == "model_output":
            content.append(TextContentBuilder(text=""))
            self._blocks[index] = len(content) - 1
            self._emit(TextStartEvent(content_index=len(content) - 1, partial=self._output))
        elif step_type == "function_call":
            content.append(ToolCallBuilder(id=step.get("id"), name=step.get("name"), arguments={}))
            self._blocks[index] = len(content) - 1
            self._tool_arguments[index] = ToolCallArgumentsStream()
            self._emit(ToolCallStartEvent(content_index=len(content) - 1, partial=self._output))
        # Server-side tool steps (code execution, URL context, search) are not sent and not shown yet.

    def _delta(self, index: Any, delta: Any) -> None:
        content_index = self._blocks.get(index)
        if content_index is None or not isinstance(delta, dict):
            return
        block = self._output.content[content_index]
        delta_type = delta.get("type")
        if delta_type == "text" and block.type == "text":
            text = delta.get("text") or ""
            block.text += text
            self._emit(TextDeltaEvent(content_index=content_index, delta=text, partial=self._output))
        elif delta_type == "thought_summary" and block.type == "thinking":
            summary = delta.get("content")
            text = summary.get("text") if isinstance(summary, dict) and summary.get("type") == "text" else ""
            if not text:
                return
            block.thinking += text
            self._emit(ThinkingDeltaEvent(content_index=content_index, delta=text, partial=self._output))
        elif delta_type == "thought_signature" and block.type == "thinking":
            signature = delta.get("signature")
            block.thinking_signature = (block.thinking_signature if block.thinking_signature is not None else "") + (
                signature if signature is not None else ""
            )
        elif delta_type == "arguments_delta" and block.type == "toolCall":
            arguments = self._tool_arguments.get(index)
            arguments_delta = delta.get("arguments")
            if arguments is None or not arguments_delta:
                return
            block.arguments = arguments.append(arguments_delta)
            self._emit(ToolCallDeltaEvent(content_index=content_index, delta=arguments_delta, partial=self._output))

    def _stop(self, index: Any) -> None:
        content_index = self._blocks.pop(index, None)
        if content_index is None:
            return
        block = self._output.content[content_index]
        if block.type == "text":
            self._emit(TextEndEvent(content_index=content_index, content=block.text, partial=self._output))
        elif block.type == "thinking":
            self._emit(ThinkingEndEvent(content_index=content_index, content=block.thinking, partial=self._output))
        elif block.type == "toolCall":
            arguments = self._tool_arguments.pop(index, None)
            block.arguments, block.arguments_error = (
                arguments.finish() if arguments is not None else parse_tool_call_arguments(None)
            )
            self._emit(ToolCallEndEvent(content_index=content_index, tool_call=block, partial=self._output))

    def _set_usage(self, usage: dict[str, Any]) -> None:
        # pi's `?? 0` on each field.
        cached = _count(usage.get("total_cached_tokens"))
        thought = _count(usage.get("total_thought_tokens"))
        self._output.usage = UsageBuilder(
            input=_count(usage.get("total_input_tokens")) - cached,
            output=_count(usage.get("total_output_tokens")) + thought,
            cache_read=cached,
            cache_write=0,
            reasoning=thought,
            total_tokens=_count(usage.get("total_tokens")),
        )
        calculate_cost(self._model, self._output.usage)


def _count(value: Any) -> Any:
    return value if value is not None else 0


def _map_status(status: str) -> StopReason:
    match status:
        case "completed":
            return "stop"
        case "requires_action":
            return "toolUse"
        case "incomplete":
            return "length"
        case _:
            return "error"
