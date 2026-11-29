"""Mirror of pi's openai-completions-reasoning-opaque.test.ts.

pi replaces the OpenAI SDK with `vi.mock` and queues one chunk set per request;
here the injected client does the same and records every request payload
(`QueuedClient` from the reasoning-details mirror).
"""

from dataclasses import replace

import pytest

from pidrei_ai.api.openai_completions import OpenAICompletionsOptions, stream as stream_completions
from pidrei_ai.types import AssistantMessage, Context, Model, ModelCost, ThinkingContent, Tool
from pidrei_ai.utils.schema.checks import json_stringify
from tests.test_openai_completions_reasoning_details import QueuedClient


READ_TOOL = Tool(
    name="read",
    description="Read a file",
    parameters={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
)


def model() -> Model:
    return Model(
        id="gemini-test",
        name="Gemini Test",
        api="openai-completions",
        provider="github-copilot",
        base_url="https://api.individual.githubcopilot.com",
        reasoning=True,
        input=["text"],
        cost=ModelCost(),
        context_window=100_000,
        max_tokens=4096,
    )


def chunk(delta: dict, finish_reason: str | None = None) -> dict:
    return {
        "id": "chatcmpl-test",
        "model": "gemini-test",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def tool_call_chunk(index: int, call_id: str) -> dict:
    return chunk(
        {
            "tool_calls": [
                {
                    "index": index,
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path":"README.md"}'},
                }
            ]
        }
    )


async def run(client: QueuedClient, messages: list[AssistantMessage] | None = None) -> AssistantMessage:
    context = Context(messages=list(messages or []), tools=[READ_TOOL])
    return await stream_completions(model(), context, OpenAICompletionsOptions(api_key="test", client=client)).result()


def assistant_payload(client: QueuedClient, index: int) -> dict | None:
    messages = client.payloads[index]["messages"]
    return next((message for message in messages if message.get("role") == "assistant"), None)


def assert_matches(actual: dict, expected: dict) -> None:
    """pi's `toMatchObject`: a subset check."""
    for key, value in expected.items():
        assert key in actual, key
        assert actual[key] == value, key


# https://github.com/earendil-works/pi/issues/12418


@pytest.mark.tonio
async def test_replays_reasoning_opaque_with_the_reasoning_text_it_streamed_after():
    client = QueuedClient(
        [
            [
                chunk({"role": "assistant", "reasoning_text": "Read the readme"}),
                chunk({"reasoning_text": " first."}),
                chunk({"role": "assistant", "reasoning_opaque": "opaque-1"}),
                tool_call_chunk(0, "call_1"),
                chunk({}, "tool_calls"),
            ],
            [chunk({"content": "ok"}, "stop")],
        ]
    )

    assistant_message = await run(client)
    assert assistant_message.content[0] == ThinkingContent(
        thinking="Read the readme first.",
        thinking_signature=json_stringify({"field": "reasoning_text", "reasoning_opaque": "opaque-1"}),
    )

    await run(client, [assistant_message])
    assert_matches(
        assistant_payload(client, 1),
        {"content": None, "reasoning_text": "Read the readme first.", "reasoning_opaque": "opaque-1"},
    )


@pytest.mark.tonio
async def test_replays_the_latest_reasoning_opaque_with_the_concatenated_reasoning_text():
    client = QueuedClient(
        [
            [
                chunk({"reasoning_text": "Read the readme."}),
                chunk({"reasoning_opaque": "opaque-first"}),
                tool_call_chunk(0, "call_1"),
                chunk({"reasoning_text": " Then the manifest."}),
                chunk({"reasoning_opaque": "opaque-second"}),
                tool_call_chunk(1, "call_2"),
                chunk({}, "tool_calls"),
            ],
            [chunk({"content": "ok"}, "stop")],
        ]
    )

    assistant_message = await run(client)
    await run(client, [assistant_message])
    assert_matches(
        assistant_payload(client, 1),
        {"reasoning_text": "Read the readme. Then the manifest.", "reasoning_opaque": "opaque-second"},
    )


@pytest.mark.tonio
async def test_replays_a_reasoning_opaque_that_arrived_without_reasoning_text():
    client = QueuedClient(
        [
            [
                chunk({"content": "Checking.", "reasoning_opaque": "opaque-only"}),
                tool_call_chunk(0, "call_1"),
                chunk({}, "tool_calls"),
            ],
            [chunk({"content": "ok"}, "stop")],
        ]
    )

    assistant_message = await run(client)
    assert [block.type for block in assistant_message.content] == ["thinking", "text", "toolCall"]

    await run(client, [assistant_message])
    payload = assistant_payload(client, 1)
    assert_matches(payload, {"content": "Checking.", "reasoning_opaque": "opaque-only"})
    assert "reasoning_text" not in payload


@pytest.mark.tonio
async def test_reads_reasoning_text_and_reasoning_opaque_from_the_same_chunk():
    client = QueuedClient(
        [
            [
                chunk({"reasoning_text": "Plan.", "reasoning_opaque": "opaque-1"}),
                tool_call_chunk(0, "call_1"),
                chunk({}, "tool_calls"),
            ],
            [chunk({"content": "ok"}, "stop")],
        ]
    )

    assistant_message = await run(client)
    await run(client, [assistant_message])
    assert_matches(assistant_payload(client, 1), {"reasoning_text": "Plan.", "reasoning_opaque": "opaque-1"})


@pytest.mark.tonio
async def test_replays_reasoning_details_instead_of_reasoning_opaque_when_a_stream_has_both():
    detail = {"type": "reasoning.encrypted", "id": "call_1", "data": "encrypted"}
    client = QueuedClient(
        [
            [
                chunk({"reasoning_text": "Plan.", "reasoning_details": [detail]}),
                chunk({"reasoning_opaque": "opaque-1"}),
                tool_call_chunk(0, "call_1"),
                chunk({}, "tool_calls"),
            ],
            [chunk({"content": "ok"}, "stop")],
        ]
    )

    assistant_message = await run(client)
    await run(client, [assistant_message])
    payload = assistant_payload(client, 1)
    assert_matches(payload, {"reasoning_details": [detail]})
    assert "reasoning_opaque" not in payload
    assert "reasoning_text" not in payload


@pytest.mark.tonio
async def test_keeps_reasoning_opaque_on_the_thinking_block_when_the_stream_fails():
    client = QueuedClient([[chunk({"reasoning_text": "Plan."}), chunk({"reasoning_opaque": "opaque-1"})]])

    assistant_message = await run(client)
    assert assistant_message.stop_reason == "error"
    assert "Stream ended without finish_reason" in assistant_message.error_message
    assert assistant_message.content[0] == ThinkingContent(
        thinking="Plan.",
        thinking_signature=json_stringify({"field": "reasoning_text", "reasoning_opaque": "opaque-1"}),
    )


@pytest.mark.tonio
async def test_does_not_replay_reasoning_opaque_to_another_model():
    client = QueuedClient(
        [
            [
                chunk({"reasoning_text": "Plan."}),
                chunk({"reasoning_opaque": "opaque-1"}),
                chunk({"content": "Done."}, "stop"),
            ],
            [chunk({"content": "ok"}, "stop")],
        ]
    )

    assistant_message = await run(client)
    # freeze-at-seam relaxation (spec/upstream-sync.md): pi spreads the message with another
    # model id; messages are frozen values here, so the copy is built with `replace`.
    await run(client, [replace(assistant_message, model="other-model")])
    payload = assistant_payload(client, 1)
    assert_matches(payload, {"content": "Done."})
    assert "reasoning_opaque" not in payload
    assert "reasoning_text" not in payload
