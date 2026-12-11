"""Mirror of pi ai/test/google-interactions.test.ts.

pi's `fetch` stub is the `fetch` option here, answering with `http.Response`s. pi's active-stream case delivers
its body in timed chunks; here the body arrives at once: pidrei's `timeout_ms` is also the HTTP idle timeout the
request applies to each body read (pi leaves that one to its HTTP client), so a stall longer than it fails the
read, as in the Mistral mirror (`test_mistral_http_transport.py`).
"""

import json

import pytest
import tonio.colored as tonio

from pidrei_ai.api.google_interactions import GoogleInteractionsOptions, stream, stream_simple
from pidrei_ai.providers.all import get_builtin_model
from pidrei_ai.types import (
    Context,
    SimpleStreamOptions,
    TextContent,
    ThinkingContent,
    Tool,
    ToolCall,
    UserMessage,
)
from pidrei_ai.utils.transcript import normalize_context
from pidrei_http import http


MODEL = get_builtin_model("google-ai-ultra", "gemini-4-hydrogen")
CONTEXT = normalize_context(Context(messages=[UserMessage(content="Hi", timestamp=0)]))
HEADERS = {"Authorization": "Bearer token"}


def frame(data: dict) -> str:
    """One SSE frame in the shape Google sends (`event:` line plus `data:` JSON)."""
    return f"event: {data['event_type']}\ndata: {json.dumps(data)}\n\n"


def sse_fetch(frames: list[str]):
    async def fetch(request, *, env=None):
        return http.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="".join(frames).encode("utf-8"),
            request=request,
        )

    return fetch


# Event shapes from a recorded gemini-4-hydrogen tool turn, plus a summary and a text step.
@pytest.mark.tonio
async def test_turns_thought_text_and_function_call_steps_into_one_message():
    frames = [
        frame({"event_type": "step.start", "index": 0, "step": {"type": "thought"}}),
        frame(
            {
                "event_type": "step.delta",
                "index": 0,
                "delta": {"type": "thought_summary", "content": {"type": "text", "text": "Need the file."}},
            }
        ),
        frame({"event_type": "step.delta", "index": 0, "delta": {"type": "thought_signature", "signature": "c2ln"}}),
        frame({"event_type": "step.stop", "index": 0}),
        frame({"event_type": "step.start", "index": 1, "step": {"type": "model_output"}}),
        frame({"event_type": "step.delta", "index": 1, "delta": {"type": "text", "text": "Reading it."}}),
        frame({"event_type": "step.stop", "index": 1}),
        frame(
            {
                "event_type": "step.start",
                "index": 2,
                "step": {"type": "function_call", "id": "call_1", "name": "read_file", "arguments": {}},
            }
        ),
        frame({"event_type": "step.delta", "index": 2, "delta": {"type": "arguments_delta", "arguments": '{"path":'}}),
        frame({"event_type": "step.delta", "index": 2, "delta": {"type": "arguments_delta", "arguments": '"a.py"}'}}),
        frame({"event_type": "step.stop", "index": 2}),
        frame(
            {
                "event_type": "interaction.completed",
                "interaction": {
                    "status": "requires_action",
                    "usage": {
                        "total_tokens": 184,
                        "total_input_tokens": 114,
                        "total_cached_tokens": 10,
                        "total_output_tokens": 26,
                        "total_thought_tokens": 44,
                    },
                },
            }
        ),
        "event: done\ndata: [DONE]\n\n",
    ]

    message = await stream(MODEL, CONTEXT, GoogleInteractionsOptions(headers=HEADERS, fetch=sse_fetch(frames))).result()

    assert message.content == [
        ThinkingContent(thinking="Need the file.", thinking_signature="c2ln"),
        TextContent(text="Reading it."),
        ToolCall(id="call_1", name="read_file", arguments={"path": "a.py"}),
    ]
    assert message.stop_reason == "toolUse"
    usage = message.usage
    assert (usage.input, usage.cache_read, usage.output, usage.reasoning, usage.total_tokens) == (104, 10, 70, 44, 184)


@pytest.mark.tonio
async def test_fails_a_stream_that_closes_before_interaction_completed():
    fetch = sse_fetch(
        [
            frame({"event_type": "step.start", "index": 0, "step": {"type": "model_output"}}),
            frame({"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "Partial"}}),
        ]
    )

    message = await stream(
        MODEL, CONTEXT, GoogleInteractionsOptions(headers=HEADERS, fetch=fetch, max_retries=0)
    ).result()

    assert message.stop_reason == "error"
    assert "Google stream ended before interaction.completed" in message.error_message


@pytest.mark.tonio
async def test_sends_a_stateless_request_with_a_supported_thinking_level_and_no_sampling_settings():
    bodies: list[dict] = []

    async def fetch(request, *, env=None):
        bodies.append(json.loads(request.content))
        return http.Response(500, content=b"", request=request)

    tool = Tool(
        name="read_file",
        description="Read a file",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    )

    await stream_simple(
        MODEL,
        normalize_context(
            Context(system_prompt="Be brief.", tools=[tool], messages=[UserMessage(content="Hi", timestamp=0)])
        ),
        # Gemini 4 rejects "minimal" with a 400; the nearest supported level is sent instead.
        SimpleStreamOptions(headers=HEADERS, fetch=fetch, reasoning="minimal", temperature=0.5, max_retries=0),
    ).result()

    body = bodies[0]
    # pi's `toMatchObject`: a subset check.
    assert body["model"] == "gemini-4-hydrogen"
    assert body["store"] is False
    assert body["stream"] is True
    assert body["system_instruction"] == "Be brief."
    assert len(body["tools"]) == 1
    assert {key: body["tools"][0][key] for key in ("type", "name", "description")} == {
        "type": "function",
        "name": "read_file",
        "description": "Read a file",
    }
    assert body["generation_config"]["thinking_level"] == "low"
    assert body["generation_config"]["thinking_summaries"] == "auto"
    assert "temperature" not in body["generation_config"]


@pytest.mark.tonio
async def test_covers_only_the_wait_for_the_response_headers_not_a_long_stream():
    fetch = sse_fetch(
        [
            frame({"event_type": "step.start", "index": 0, "step": {"type": "model_output"}}),
            frame({"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "Hello"}}),
            frame({"event_type": "step.stop", "index": 0}),
            frame({"event_type": "interaction.completed", "interaction": {"status": "completed"}}),
        ]
    )

    message = await stream(
        MODEL, CONTEXT, GoogleInteractionsOptions(headers=HEADERS, fetch=fetch, timeout_ms=20)
    ).result()

    assert message.stop_reason == "stop"
    assert message.content == [TextContent(text="Hello")]


@pytest.mark.tonio
async def test_fails_when_the_response_headers_do_not_arrive_in_time():
    async def fetch(_request, *, env=None):
        # Never answers: only the header deadline ends the wait.
        await tonio.Event().wait()

    message = await stream(
        MODEL, CONTEXT, GoogleInteractionsOptions(headers=HEADERS, fetch=fetch, timeout_ms=20, max_retries=0)
    ).result()

    assert message.stop_reason == "error"
    assert "Google response headers timed out after 20ms" in message.error_message
