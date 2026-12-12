"""Mirror of pi ai test/anthropic-claude-code-tool-names.test.ts.

pi passes a custom `fetch` that records each request body; here the `fetch`
option does the same and answers with an `http.Response`, as in
`test_anthropic_strict_tool_fallback.py`.
"""

import json

import pytest

from pidrei_ai.api.anthropic_messages import AnthropicMessagesSettings, AnthropicOptions, stream
from pidrei_ai.providers.anthropic import anthropic_provider
from pidrei_ai.types import (
    AssistantMessage,
    Context,
    Model,
    ModelCost,
    SimpleStreamOptions,
    TextContent,
    Tool,
    ToolCall,
    ToolResultMessage,
    TranscriptContext,
    Usage,
    UserMessage,
)
from pidrei_ai.utils.transcript import normalize_context
from pidrei_http import http


MODEL = Model(
    id="claude-haiku-4-5",
    name="Test Claude",
    api="anthropic-messages",
    provider="anthropic",
    base_url="https://anthropic.example",
    reasoning=False,
    input=["text"],
    cost=ModelCost(),
    context_window=200000,
    max_tokens=100,
)


def transcript() -> TranscriptContext:
    """A transcript where the model already called `read` once, so the request carries the tool and a past call."""
    return normalize_context(
        Context(
            tools=[
                Tool(
                    name="read",
                    description="Read a file",
                    parameters={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                )
            ],
            messages=[
                UserMessage(content="Read a.txt", timestamp=1),
                AssistantMessage(
                    content=[ToolCall(id="toolu_1", name="read", arguments={"path": "a.txt"})],
                    api="anthropic-messages",
                    provider="anthropic",
                    model=MODEL.id,
                    usage=Usage(),
                    stop_reason="toolUse",
                    timestamp=2,
                ),
                ToolResultMessage(
                    tool_call_id="toolu_1",
                    tool_name="read",
                    content=[TextContent(text="hello")],
                    is_error=False,
                    timestamp=3,
                ),
            ],
        )
    )


def success_response(request) -> http.Response:
    events = [
        {
            "type": "message_start",
            "message": {"id": "msg_test", "model": MODEL.id, "usage": {"input_tokens": 10, "output_tokens": 0}},
        },
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    ]
    body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    return http.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode(), request=request)


class OAuthRequest:
    """pi's `oauthRequest()`: a subscription (OAuth) token and a fetch that records each request body."""

    def __init__(self) -> None:
        self.payloads: list[dict] = []

    async def __call__(self, request, *, env=None):
        self.payloads.append(json.loads(request.content))
        return success_response(request)

    def options(self, cls=AnthropicOptions, **overrides):
        return cls(**{"api_key": "sk-ant-oat-test", "fetch": self, "max_retries": 0, **overrides})


def sent_tool_names(payload: dict) -> dict[str, list[str]]:
    """The tool names a request sent: its tool list and the tool calls in its history."""
    return {
        "tools": [tool["name"] for tool in payload.get("tools") or []],
        "calls": [
            block["name"]
            for message in payload["messages"]
            if isinstance(message["content"], list)
            for block in message["content"]
            if block["type"] == "tool_use"
        ],
    }


# Claude Code tool names under a Claude subscription


@pytest.mark.tonio
async def test_sends_tools_under_claude_codes_names_by_default():
    request = OAuthRequest()
    await anthropic_provider().stream_simple(MODEL, transcript(), request.options(SimpleStreamOptions)).result()
    assert sent_tool_names(request.payloads[0]) == {"tools": ["Read"], "calls": ["Read"]}


@pytest.mark.tonio
async def test_sends_tools_under_their_own_names_from_a_provider_set_not_to_rename_them():
    request = OAuthRequest()
    provider = anthropic_provider(AnthropicMessagesSettings(claude_code_tool_names=False))
    await provider.stream_simple(MODEL, transcript(), request.options(SimpleStreamOptions)).result()
    assert sent_tool_names(request.payloads[0]) == {"tools": ["read"], "calls": ["read"]}


@pytest.mark.tonio
async def test_sends_tools_under_their_own_names_when_one_request_asks_for_it():
    request = OAuthRequest()
    await stream(MODEL, transcript(), request.options(claude_code_tool_names=False)).result()
    assert sent_tool_names(request.payloads[0]) == {"tools": ["read"], "calls": ["read"]}


@pytest.mark.tonio
async def test_keeps_the_claude_code_identity_in_the_system_prompt_when_tools_keep_their_names():
    request = OAuthRequest()
    await stream(MODEL, transcript(), request.options(claude_code_tool_names=False)).result()
    system = request.payloads[0]["system"]
    # pi's `toEqual([expect.objectContaining({ text })])`: one block, checked by its text.
    assert len(system) == 1
    assert system[0]["text"] == "You are Claude Code, Anthropic's official CLI for Claude."
