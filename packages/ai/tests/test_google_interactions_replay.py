"""Mirror of pi ai/test/google-interactions-replay.test.ts."""

import json

import pytest

from pidrei_ai.api.google_interactions import GoogleInteractionsOptions, stream
from pidrei_ai.providers.all import get_builtin_model
from pidrei_ai.types import (
    AssistantMessage,
    Context,
    Message,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from pidrei_ai.utils.transcript import normalize_context
from pidrei_http import http


MODEL = get_builtin_model("google-ai-ultra", "gemini-4-hydrogen")


def assistant(*, api: str, provider: str, model: str) -> AssistantMessage:
    return AssistantMessage(
        content=[
            ThinkingContent(thinking="Read the file first.", thinking_signature="c2lnbmF0dXJl"),
            ToolCall(id="call_1", name="read_file", arguments={"path": "a.py"}),
        ],
        api=api,
        provider=provider,
        model=model,
        usage=Usage(),
        stop_reason="toolUse",
        timestamp=0,
    )


def messages(previous: AssistantMessage) -> list[Message]:
    return [
        UserMessage(content="Read a.py", timestamp=0),
        previous,
        ToolResultMessage(
            tool_call_id="call_1",
            tool_name="read_file",
            content=[TextContent(text="x = 1")],
            is_error=False,
            timestamp=0,
        ),
    ]


async def sent_steps(history: list[Message]) -> list:
    bodies: list[bytes] = []

    async def fetch(request, *, env=None):
        bodies.append(request.content)
        return http.Response(500, content=b"", request=request)

    await stream(
        MODEL,
        normalize_context(Context(messages=history)),
        GoogleInteractionsOptions(headers={"Authorization": "Bearer token"}, fetch=fetch),
    ).result()
    return json.loads(bodies[0])["input"]


@pytest.mark.tonio
async def test_replays_the_models_own_signed_thought_before_its_function_call():
    steps = await sent_steps(messages(assistant(api="google-interactions", provider=MODEL.provider, model=MODEL.id)))

    assert steps[1:3] == [
        {"type": "thought", "signature": "c2lnbmF0dXJl", "summary": [{"type": "text", "text": "Read the file first."}]},
        {"type": "function_call", "id": "call_1", "name": "read_file", "arguments": {"path": "a.py"}},
    ]


@pytest.mark.tonio
async def test_marks_function_calls_from_another_model_with_googles_skip_sentinel():
    steps = await sent_steps(
        messages(assistant(api="anthropic-messages", provider="anthropic", model="claude-opus-5-5"))
    )

    assert steps[1:3] == [
        {"type": "thought", "signature": "skip_thought_signature_validator"},
        {"type": "function_call", "id": "call_1", "name": "read_file", "arguments": {"path": "a.py"}},
    ]
