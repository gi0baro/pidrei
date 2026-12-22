"""Tests for the openai-completions adapter.

Includes the mirror of pi's openai-completions-retry.test.ts (SDK mock →
client injection; pi's "disables SDK retries" case is structural in pidrei —
the transport has no built-in retries) plus adapter-level streaming, compat
detection, and params-builder coverage that pi exercises via e2e suites.
"""

import json
import time
from dataclasses import replace

import pytest

from pidrei_ai.api.openai_completions import (
    OpenAICompletionsOptions,
    build_params,
    detect_compat,
    get_compat,
    stream as stream_completions,
    stream_simple as stream_simple_completions,
)
from pidrei_ai.providers.all import get_builtin_model
from pidrei_ai.registry import get_supported_thinking_levels
from pidrei_ai.types import (
    AssistantMessage,
    Context,
    JsonSchemaConstrainedSampling,
    Model,
    ModelCost,
    OpenAICompletionsCompat,
    SimpleStreamOptions,
    TextContent,
    ThinkingContent,
    Tool,
    ToolResultMessage,
    TranscriptContext,
    Usage,
    UserMessage,
)
from pidrei_ai.utils.transcript import normalize_context


def make_model(provider="openai", base_url="https://api.openai.com/v1", **overrides) -> Model:
    defaults: dict = {
        "id": "test-model",
        "name": "Test Model",
        "api": "openai-completions",
        "provider": provider,
        "base_url": base_url,
        "reasoning": False,
        "input": ["text"],
        "cost": ModelCost(),
        "context_window": 100_000,
        "max_tokens": 8_000,
    }
    defaults.update(overrides)
    return Model(**defaults)


def user_context(text: str = "hi") -> TranscriptContext:
    return normalize_context(Context(messages=[UserMessage(content=text, timestamp=int(time.time() * 1000))]))


def chunk_body(chunks: list[dict], include_done: bool = True) -> bytes:
    parts = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    if include_done:
        parts.append("data: [DONE]\n\n")
    return "".join(parts).encode()


def text_chunks() -> list[dict]:
    return [
        {"id": "chatcmpl-test", "choices": [{"index": 0, "delta": {"content": "ok"}}]},
        {"id": "chatcmpl-test", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]


class FakeResponse:
    def __init__(self, body: bytes, status: int = 200):
        self.status = status
        self.headers = {"content-type": "text/event-stream"}
        self._body = body

    async def aiter_bytes(self):
        yield self._body


class FakeClient:
    def __init__(self, body: bytes | None = None, errors: list[Exception] | None = None):
        self._body = body if body is not None else chunk_body(text_chunks())
        self._errors = list(errors or [])
        self.requests: list[dict] = []

    async def create(self, params, *, timeout_ms, cancel):
        self.requests.append(params)
        if self._errors:
            raise self._errors.pop(0)
        return FakeResponse(self._body)


class ProviderError(Exception):
    def __init__(self, message: str, status: int, headers: dict[str, str]):
        super().__init__(message)
        self.status = status
        self.headers = headers


async def consume(client: FakeClient, model: Model | None = None, **option_overrides) -> AssistantMessage:
    model = model if model is not None else make_model()
    options = OpenAICompletionsOptions(api_key="test", client=client, **option_overrides)
    stream = stream_completions(model, user_context(), options)
    async for _event in stream:
        pass
    return await stream.result()


# --- retry mirror (openai-completions-retry.test.ts) --------------------------


@pytest.mark.tonio
async def test_sends_a_single_request_by_default():
    client = FakeClient()
    result = await consume(client)
    assert result.stop_reason == "stop"
    assert len(client.requests) == 1


@pytest.mark.tonio
async def test_honors_provider_retries():
    client = FakeClient(
        errors=[
            ProviderError("rate limited", 429, {"retry-after-ms": "20"}),
            ProviderError("server error", 500, {"retry-after-ms": "20"}),
        ]
    )
    result = await consume(client, max_retries=2, max_retry_delay_ms=100)

    assert result.stop_reason == "stop"
    assert result.content == [TextContent(text="ok")]
    assert len(client.requests) == 3


@pytest.mark.tonio
async def test_fails_immediately_when_provider_requested_delay_exceeds_the_limit():
    client = FakeClient(errors=[ProviderError("rate limited", 429, {"retry-after": "277403"})])
    result = await consume(client, max_retries=2, max_retry_delay_ms=1000)

    assert result.stop_reason == "error"
    assert "Server requested 277403s retry delay (max: 1s)" in result.error_message
    assert "rate limited" in result.error_message
    assert len(client.requests) == 1


# --- streaming ----------------------------------------------------------------


@pytest.mark.tonio
async def test_assembles_text_and_captures_response_metadata():
    chunks = [
        {"id": "chatcmpl-1", "model": "actual-model", "choices": [{"index": 0, "delta": {"content": "Hel"}}]},
        {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"content": "lo"}}]},
        {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    result = await consume(FakeClient(chunk_body(chunks)))

    assert result.content == [TextContent(text="Hello")]
    assert result.response_id == "chatcmpl-1"
    assert result.response_model == "actual-model"
    assert result.stop_reason == "stop"


@pytest.mark.tonio
async def test_streams_tool_calls_by_index_and_parses_arguments():
    chunks = [
        {
            "id": "c",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "echo", "arguments": '{"te'}}]
                    },
                }
            ],
        },
        {
            "id": "c",
            "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'xt": "hi"}'}}]}}],
        },
        {"id": "c", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
    ]

    events: list[str] = []
    model = make_model()
    stream = stream_completions(
        model, user_context(), OpenAICompletionsOptions(api_key="k", client=FakeClient(chunk_body(chunks)))
    )
    async for event in stream:
        events.append(event.type)
    result = await stream.result()

    assert result.stop_reason == "toolUse"
    tool_call = result.content[0]
    assert tool_call.type == "toolCall"
    assert tool_call.id == "call_1"
    assert tool_call.name == "echo"
    assert tool_call.arguments == {"text": "hi"}
    assert "toolcall_start" in events
    assert "toolcall_delta" in events
    assert "toolcall_end" in events


@pytest.mark.tonio
async def test_parses_usage_with_cache_and_reasoning_details():
    chunks = [
        {"id": "c", "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
        {
            "id": "c",
            "choices": [],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 100},
                "completion_tokens_details": {"reasoning_tokens": 20},
            },
        },
    ]
    result = await consume(FakeClient(chunk_body(chunks)))

    assert result.usage.input == 300  # 1000 - 600 read - 100 write
    assert result.usage.cache_read == 600
    assert result.usage.cache_write == 100
    assert result.usage.output == 50
    assert result.usage.reasoning == 20
    assert result.usage.total_tokens == 1050


# #12019 (pi: openai-completions-tool-choice.test.ts)
@pytest.mark.tonio
async def test_reads_top_level_reasoning_tokens_when_completion_tokens_details_has_none():
    chunks = [
        {"id": "chatcmpl-copilot-reasoning", "choices": [{"delta": {"content": "OK"}, "finish_reason": None}]},
        {
            "id": "chatcmpl-copilot-reasoning",
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 40,
                "prompt_tokens_details": {"cached_tokens": 0},
                "reasoning_tokens": 30,
            },
        },
    ]
    model = get_builtin_model("github-copilot", "gemini-4-carbon")
    assert model is not None
    result = await consume(FakeClient(chunk_body(chunks)), model)

    assert result.usage.reasoning == 30
    assert result.usage.output == 40


@pytest.mark.tonio
async def test_usage_in_choice_fallback():
    chunks = [
        {
            "id": "c",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "ok"},
                    "finish_reason": "stop",
                    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
                }
            ],
        },
    ]
    result = await consume(FakeClient(chunk_body(chunks)))
    assert result.usage.input == 7
    assert result.usage.output == 3


@pytest.mark.tonio
async def test_reasoning_content_becomes_thinking_block_with_signature():
    chunks = [
        {"id": "c", "choices": [{"index": 0, "delta": {"reasoning_content": "let me think"}}]},
        {"id": "c", "choices": [{"index": 0, "delta": {"content": "answer"}, "finish_reason": "stop"}]},
    ]
    result = await consume(FakeClient(chunk_body(chunks)))

    assert result.content[0] == ThinkingContent(thinking="let me think", thinking_signature="reasoning_content")
    assert result.content[1] == TextContent(text="answer")


@pytest.mark.tonio
async def test_ignores_empty_custom_objects_on_function_tool_call_deltas():
    chunks = [
        {
            "id": "chatcmpl-empty-custom",
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "read", "arguments": '{"path":"README.md"}'},
                                "custom": {},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }
    ]
    result = await consume(FakeClient(chunk_body(chunks)))

    assert len(result.content) == 1
    block = result.content[0]
    assert block.type == "toolCall"
    assert block.id == "call_1"
    assert block.name == "read"
    assert block.arguments == {"path": "README.md"}
    assert result.stop_reason == "toolUse"


@pytest.mark.tonio
async def test_missing_finish_reason_is_an_error():
    chunks = [{"id": "c", "choices": [{"index": 0, "delta": {"content": "ok"}}]}]
    result = await consume(FakeClient(chunk_body(chunks)))

    assert result.stop_reason == "error"
    assert result.error_message == "Stream ended without finish_reason"


@pytest.mark.tonio
async def test_accepts_streams_without_finish_reason_when_compat_disables_it():
    chunks = [
        {
            "id": "chatcmpl-no-finish-reason",
            "choices": [{"index": 0, "delta": {"content": "complete answer"}, "finish_reason": None}],
        }
    ]
    model = make_model(compat=OpenAICompletionsCompat(supports_finish_reason=False))
    result = await consume(FakeClient(chunk_body(chunks)), model)

    assert result.stop_reason == "stop"
    assert result.error_message is None
    assert len(result.content) == 1
    assert result.content[0].type == "text"
    assert result.content[0].text == "complete answer"


@pytest.mark.tonio
async def test_error_chunks_become_stream_errors():
    body = b'data: {"error": {"message": "upstream exploded"}}\n\n'
    result = await consume(FakeClient(body))

    assert result.stop_reason == "error"
    assert "upstream exploded" in result.error_message


@pytest.mark.tonio
async def test_content_filter_finish_reason_maps_to_error():
    chunks = [{"id": "c", "choices": [{"index": 0, "delta": {}, "finish_reason": "content_filter"}]}]
    result = await consume(FakeClient(chunk_body(chunks)))

    assert result.stop_reason == "error"
    assert result.error_message == "Provider finish_reason: content_filter"


# --- compat detection ---------------------------------------------------------


def test_detect_compat_openai_defaults():
    compat = detect_compat(make_model())
    assert compat.supports_store is True
    assert compat.supports_developer_role is True
    assert compat.supports_reasoning_effort is True
    assert compat.max_tokens_field == "max_completion_tokens"
    assert compat.thinking_format == "openai"
    # 0.87.0 (890f9208): OpenAI compatibility alone does not imply strict tool support.
    assert compat.supports_strict_mode is False
    assert compat.session_affinity_format == "openai"


def test_detect_compat_deepseek():
    compat = detect_compat(make_model(provider="deepseek", base_url="https://api.deepseek.com"))
    assert compat.supports_store is False
    assert compat.thinking_format == "deepseek"
    assert compat.requires_reasoning_content_on_assistant_messages is True
    # 0.84.2 (c185d412): DeepSeek rejects max_completion_tokens.
    assert compat.max_tokens_field == "max_tokens"
    custom = detect_compat(
        make_model(provider="custom-deepseek", base_url="https://api.deepseek.com", id="custom-deepseek-model")
    )
    assert custom.max_tokens_field == "max_tokens"
    # 0.84.2 (b647d187): the base-URL match is case-insensitive.
    uppercase = detect_compat(
        make_model(provider="custom-deepseek", base_url="https://API.DeepSeek.COM", id="custom-uppercase")
    )
    assert uppercase.max_tokens_field == "max_tokens"
    assert uppercase.thinking_format == "deepseek"


def test_detect_compat_openrouter_anthropic_models():
    model = make_model(provider="openrouter", base_url="https://openrouter.ai/api/v1", id="anthropic/claude-x")
    compat = detect_compat(model)
    assert compat.thinking_format == "openrouter"
    assert compat.cache_control_format == "anthropic"
    # 1.6.0 (b82477b7): only OpenAI's own API gets the developer role by default.
    assert compat.supports_developer_role is False
    assert compat.session_affinity_format == "openrouter"

    other = detect_compat(make_model(provider="openrouter", base_url="https://openrouter.ai/api/v1", id="meta/llama"))
    assert other.supports_developer_role is False
    assert other.cache_control_format is None


def _ping_tool_context() -> TranscriptContext:
    tool = Tool(
        name="ping",
        description="Ping tool",
        parameters={
            "type": "object",
            "properties": {"required": {"type": "string"}, "optional": {"type": "string"}},
            "required": ["required"],
        },
        constrained_sampling=JsonSchemaConstrainedSampling(strict="prefer"),
    )
    return normalize_context(
        Context(messages=[UserMessage(content="Call ping", timestamp=int(time.time() * 1000))], tools=[tool])
    )


def test_defaults_unknown_openai_compatible_endpoints_to_non_strict_tools():
    # Mirror of openai-completions-tool-choice.test.ts; regression test for #9816.
    model = make_model(provider="local", base_url="http://127.0.0.1:8080/v1", id="local-model", name="Local Model")

    params = build_params(model, _ping_tool_context(), OpenAICompletionsOptions(api_key="test"))

    function_tool = params["tools"][0]["function"]
    assert "strict" not in function_tool
    assert function_tool["parameters"]["required"] == ["required"]


def test_preserves_strict_tools_for_capable_built_in_chat_completions_models():
    # Mirror of openai-completions-tool-choice.test.ts.
    model = get_builtin_model("deepseek", "deepseek-v4-pro")
    assert model.compat.supports_strict_mode is True

    params = build_params(model, _ping_tool_context(), OpenAICompletionsOptions(api_key="test"))

    function_tool = params["tools"][0]["function"]
    assert function_tool["strict"] is True
    assert function_tool["parameters"]["required"] == ["required", "optional"]


def test_sends_non_strict_tools_to_groq_which_does_not_constrain_tool_call_arguments():
    # Mirror of openai-completions-tool-choice.test.ts.
    model = get_builtin_model("groq", "openai/gpt-oss-20b")
    assert model.compat.supports_strict_mode is False

    params = build_params(model, _ping_tool_context(), OpenAICompletionsOptions(api_key="test"))

    function_tool = params["tools"][0]["function"]
    assert "strict" not in function_tool
    assert function_tool["parameters"]["required"] == ["required"]


def test_detect_compat_moonshot_and_together():
    moonshot = detect_compat(make_model(provider="moonshotai", base_url="https://api.moonshot.ai/v1"))
    assert moonshot.max_tokens_field == "max_tokens"
    assert moonshot.supports_strict_mode is False
    assert moonshot.supports_reasoning_effort is False

    together = detect_compat(make_model(provider="together", base_url="https://api.together.ai/v1"))
    assert together.thinking_format == "together"
    assert together.supports_long_cache_retention is False


def test_model_compat_overrides_detection():
    model = make_model(compat=OpenAICompletionsCompat(supports_store=False, thinking_format="qwen"))
    compat = get_compat(model)
    assert compat.supports_store is False
    assert compat.thinking_format == "qwen"
    assert compat.supports_developer_role is True  # still detected


# --- params builder -----------------------------------------------------------


def opts(**kwargs) -> OpenAICompletionsOptions:
    return OpenAICompletionsOptions(**kwargs)


def test_build_params_openai_defaults():
    model = make_model()
    params = build_params(model, user_context(), opts(max_tokens=100, session_id="s" * 80))

    assert params["model"] == "test-model"
    assert params["stream"] is True
    assert params["store"] is False
    assert params["stream_options"] == {"include_usage": True}
    assert params["max_completion_tokens"] == 100
    # openai base URL + short retention: prompt_cache_key clamped to 64 chars.
    assert params["prompt_cache_key"] == "s" * 64
    assert "prompt_cache_retention" not in params


def test_build_params_long_retention():
    model = make_model()
    params = build_params(model, user_context(), opts(session_id="sess", cache_retention="long"))
    assert params["prompt_cache_key"] == "sess"
    assert params["prompt_cache_retention"] == "24h"


def test_build_params_max_tokens_field_for_moonshot():
    model = make_model(provider="moonshotai", base_url="https://api.moonshot.ai/v1")
    params = build_params(model, user_context(), opts(max_tokens=42))
    assert params["max_tokens"] == 42
    assert "max_completion_tokens" not in params


def test_sends_max_tokens_for_zai_completions_models():
    from pidrei_ai.providers.all import get_builtin_model

    # Regenerated Z.AI catalog entries carry the compat directly.
    for model_id in ("glm-5.3-flash", "glm-5.4"):
        catalog_model = get_builtin_model("zai", model_id)
        assert catalog_model is not None
        assert catalog_model.compat is not None and catalog_model.compat.max_tokens_field == "max_tokens"

    # detect_compat stays as the fallback for custom/self-hosted Z.AI base URLs.
    model = make_model(provider="zai", base_url="https://api.z.ai/api/paas/v4")
    assert detect_compat(model).max_tokens_field == "max_tokens"
    params = build_params(model, user_context(), opts(max_tokens=123))
    assert params["max_tokens"] == 123
    assert "max_completion_tokens" not in params


def test_build_params_reasoning_effort_mapping():
    model = make_model(reasoning=True, thinking_level_map={"high": "very-high"})
    params = build_params(model, user_context(), opts(reasoning_effort="high"))
    assert params["reasoning_effort"] == "very-high"

    unmapped = build_params(model, user_context(), opts(reasoning_effort="low"))
    assert unmapped["reasoning_effort"] == "low"

    off_string = make_model(reasoning=True, thinking_level_map={"off": "none"})
    params = build_params(off_string, user_context(), opts())
    assert params["reasoning_effort"] == "none"


async def capture_simple_params(model: Model, reasoning: str | None) -> dict:
    """pi's `captureSimpleParams`: the params `stream_simple` would send, captured
    by `on_payload`, which then aborts the request before any transport."""
    captured: dict = {}

    async def on_payload(payload, _model):
        captured["payload"] = payload
        raise RuntimeError("payload captured")

    await stream_simple_completions(
        model, user_context(), SimpleStreamOptions(api_key="test", reasoning=reasoning, on_payload=on_payload)
    ).result()
    return captured["payload"]


# #12019 (pi: openai-completions-tool-choice.test.ts)
@pytest.mark.tonio
async def test_sends_reasoning_effort_for_github_copilot_completions_models_with_effort_levels():
    model = get_builtin_model("github-copilot", "gemini-4-carbon")
    assert model is not None

    assert (await capture_simple_params(model, "low"))["reasoning_effort"] == "low"
    assert (await capture_simple_params(model, "high"))["reasoning_effort"] == "high"


def test_build_params_deepseek_thinking():
    model = make_model(provider="deepseek", base_url="https://api.deepseek.com", reasoning=True)
    enabled = build_params(model, user_context(), opts(reasoning_effort="high"))
    assert enabled["thinking"] == {"type": "enabled"}

    disabled = build_params(model, user_context(), opts())
    assert disabled["thinking"] == {"type": "disabled"}

    off_null = make_model(
        provider="deepseek", base_url="https://api.deepseek.com", reasoning=True, thinking_level_map={"off": None}
    )
    no_thinking = build_params(off_null, user_context(), opts())
    assert "thinking" not in no_thinking


def test_build_params_openrouter_reasoning_and_cache_control():
    model = make_model(
        provider="openrouter", base_url="https://openrouter.ai/api/v1", id="anthropic/claude-x", reasoning=True
    )
    context = Context(
        system_prompt="sys",
        messages=[UserMessage(content="hello", timestamp=1)],
        tools=[],
    )
    params = build_params(model, normalize_context(context), opts(reasoning_effort="medium"))
    assert params["reasoning"] == {"effort": "medium"}

    # Anthropic-style cache_control: system prompt + last conversation message.
    system_message = params["messages"][0]
    assert system_message["content"][0]["cache_control"] == {"type": "ephemeral"}
    last_message = params["messages"][-1]
    assert last_message["content"][0]["cache_control"] == {"type": "ephemeral"}


def _tool_history_context() -> Context:
    return Context(
        messages=[
            UserMessage(content="go", timestamp=1),
            ToolResultMessage(
                tool_call_id="t1", tool_name="tool", content=[TextContent(text="out")], is_error=False, timestamp=2
            ),
        ]
    )


# Regression for https://github.com/earendil-works/pi/issues/11843
def test_build_params_omits_tools_for_tool_history_by_default():
    params = build_params(make_model(), normalize_context(_tool_history_context()), opts())
    assert "tools" not in params


def test_build_params_sends_empty_tools_for_tool_history_when_compat_requires_it():
    model = make_model(compat=OpenAICompletionsCompat(requires_tools_with_tool_history=True))
    params = build_params(model, normalize_context(_tool_history_context()), opts())
    assert params["tools"] == []


# --- message conversion (through build_params) --------------------------------


def assistant_message(content, model: Model) -> AssistantMessage:
    return AssistantMessage(
        content=content,
        api=model.api,
        provider=model.provider,
        model=model.id,
        usage=Usage(),
        stop_reason="stop",
        timestamp=1,
    )


def test_developer_role_for_reasoning_models():
    model = make_model(reasoning=True)
    context = normalize_context(Context(system_prompt="sys", messages=[UserMessage(content="q", timestamp=1)]))
    params = build_params(model, context, opts())
    assert params["messages"][0] == {"role": "developer", "content": "sys"}

    non_reasoning = build_params(make_model(), context, opts())
    assert non_reasoning["messages"][0] == {"role": "system", "content": "sys"}


async def first_instruction_role(model: Model) -> str | None:
    """pi's `firstInstructionRole`: the role of the first message `stream_simple` would send."""
    captured: dict = {}

    async def on_payload(payload, _model):
        captured["payload"] = payload
        raise RuntimeError("payload captured")

    context = normalize_context(
        Context(system_prompt="Follow instructions.", messages=[UserMessage(content="Hi", timestamp=1)])
    )
    await stream_simple_completions(model, context, SimpleStreamOptions(api_key="test", on_payload=on_payload)).result()
    messages = captured["payload"].get("messages") or []
    return messages[0].get("role") if messages else None


# pi: openai-completions-tool-choice.test.ts (1.6.0, b82477b7)
LOCAL_OPENAI_COMPLETIONS_MODEL: dict = {
    "api": "openai-completions",
    "provider": "local-vllm",
    "base_url": "http://localhost:8000/v1",
    "reasoning": True,
    "input": ["text"],
    "cost": ModelCost(),
    "context_window": 128000,
    "max_tokens": 8192,
}


@pytest.mark.tonio
async def test_keeps_developer_messages_for_openai_reasoning_model_instructions():
    model = replace(get_builtin_model("openai", "gpt-5.5"), compat=None, api="openai-completions")

    assert await first_instruction_role(model) == "developer"


@pytest.mark.tonio
async def test_uses_system_messages_for_reasoning_model_instructions_on_other_openai_compatible_hosts():
    # #10741: Groq's Qwen chat template rejects the developer role.
    groq_qwen = get_builtin_model("groq", "qwen/qwen3.8-27b")
    custom_host = Model(id="qwen3.8-27b", name="Qwen3.8 27B", **LOCAL_OPENAI_COMPLETIONS_MODEL)
    open_router_models = [
        get_builtin_model("openrouter", "deepseek/deepseek-v4-pro"),
        get_builtin_model("openrouter", "openai/gpt-5.2-codex"),
        get_builtin_model("openrouter", "anthropic/claude-fable-5.1:batch"),
    ]
    azure_base_url = "https://my-resource.openai.azure.com/openai/v1"
    # The built-in model has no baseUrl; it is resolved from AZURE_* variables at runtime.
    azure_deep_seek = replace(get_builtin_model("azure", "deepseek-v4-pro"), base_url=azure_base_url)
    azure_host = Model(
        id="gpt-5.5",
        name="GPT-5.5",
        **{**LOCAL_OPENAI_COMPLETIONS_MODEL, "provider": "my-azure", "base_url": azure_base_url},
    )

    for model in [groq_qwen, custom_host, *open_router_models, azure_deep_seek, azure_host]:
        assert model is not None
        assert model.api == "openai-completions", model.id
        assert model.reasoning is True, model.id
        assert await first_instruction_role(model) == "system", model.id


# pi: openai-completions-tool-choice.test.ts (1.7.0, 9627ebab + 1e7bc721)
@pytest.mark.tonio
async def test_uses_ant_ling_compatibility_metadata():
    model = get_builtin_model("ant-ling", "Ling-3.1-flash")
    assert model is not None

    # pi's `toMatchObject`: a subset check.
    assert model.compat is not None
    assert model.compat.supports_store is False
    assert model.compat.supports_reasoning_effort is False
    assert model.compat.max_tokens_field == "max_tokens"
    assert model.compat.thinking_format == "deepseek"
    assert model.compat.supports_strict_mode is True
    assert model.compat.supports_long_cache_retention is False

    captured: dict = {}

    async def on_payload(payload, _model):
        captured["payload"] = payload
        raise RuntimeError("payload captured")

    context = normalize_context(
        Context(system_prompt="Follow instructions.", messages=[UserMessage(content="Hi", timestamp=1)])
    )
    await stream_simple_completions(
        model,
        context,
        SimpleStreamOptions(
            api_key="test",
            max_tokens=123,
            reasoning="high",
            cache_retention="long",
            session_id="ant-ling-session",
            on_payload=on_payload,
        ),
    ).result()

    params = captured["payload"]
    assert params["max_tokens"] == 123
    assert "max_completion_tokens" not in params
    assert params["messages"][0]["role"] == "system"
    assert params["thinking"] == {"type": "enabled"}
    assert "reasoning_effort" not in params
    assert "store" not in params
    assert "prompt_cache_key" not in params
    assert "prompt_cache_retention" not in params


@pytest.mark.tonio
async def test_sends_identical_requests_for_the_deprecated_ant_ling_format_and_deepseek():
    model = get_builtin_model("ant-ling", "Ling-3.1-flash")
    assert model is not None
    legacy = replace(model, compat=replace(model.compat, thinking_format="ant-ling"))
    for reasoning in (None, "high"):
        assert await capture_simple_params(legacy, reasoning) == await capture_simple_params(model, reasoning)


# Ant Ling thinks by default; only thinking.type "disabled" turns it off.
@pytest.mark.tonio
async def test_toggles_ant_ling_thinking_on_or_off_for_every_thinking_level():
    model = get_builtin_model("ant-ling", "Ling-3.1-flash")
    assert model is not None
    assert get_supported_thinking_levels(model) == ["off", "high"]

    for reasoning in ("minimal", "low", "medium", "high", "xhigh"):
        params = await capture_simple_params(model, reasoning)
        assert params["thinking"] == {"type": "enabled"}
        assert "reasoning_effort" not in params

    off = await capture_simple_params(model, None)
    assert off["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in off


def test_requires_assistant_after_tool_result_bridges_user_messages():
    model = make_model(compat=OpenAICompletionsCompat(requires_assistant_after_tool_result=True))
    context = Context(
        messages=[
            UserMessage(content="go", timestamp=1),
            ToolResultMessage(
                tool_call_id="t1", tool_name="tool", content=[TextContent(text="out")], is_error=False, timestamp=2
            ),
            UserMessage(content="next", timestamp=3),
        ]
    )
    params = build_params(model, normalize_context(context), opts())
    roles = [message["role"] for message in params["messages"]]
    assert roles == ["user", "tool", "assistant", "user"]
    assert params["messages"][2]["content"] == "I have processed the tool results."


def test_tool_result_name_field_when_required():
    model = make_model(compat=OpenAICompletionsCompat(requires_tool_result_name=True))
    context = Context(
        messages=[
            UserMessage(content="go", timestamp=1),
            ToolResultMessage(
                tool_call_id="t1", tool_name="mytool", content=[TextContent(text="out")], is_error=False, timestamp=2
            ),
        ]
    )
    params = build_params(model, normalize_context(context), opts())
    tool_message = next(message for message in params["messages"] if message["role"] == "tool")
    assert tool_message["name"] == "mytool"


def test_pipe_separated_tool_ids_are_normalized():
    model = make_model()
    call_id = "call_abc|fc_" + "x" * 10
    from pidrei_ai.types import ToolCall

    # freeze-at-seam relaxation (spec/upstream-sync.md): messages are frozen values now,
    # so the content is supplied at construction instead of assigned after.
    other_model_message = AssistantMessage(
        # Cross-model so normalize_tool_call_id applies.
        content=[ToolCall(id=call_id, name="tool", arguments={})],
        api="openai-responses",
        provider="other",
        model="other-model",
        usage=Usage(),
        stop_reason="toolUse",
        timestamp=1,
    )
    context = Context(
        messages=[
            UserMessage(content="go", timestamp=1),
            other_model_message,
            ToolResultMessage(
                tool_call_id=call_id, tool_name="tool", content=[TextContent(text="out")], is_error=False, timestamp=2
            ),
        ]
    )
    params = build_params(model, normalize_context(context), opts())
    assistant = next(message for message in params["messages"] if message["role"] == "assistant")
    tool_result = next(message for message in params["messages"] if message["role"] == "tool")

    normalized = assistant["tool_calls"][0]["id"]
    assert "|" not in normalized
    assert normalized == "call_abc_fc_" + "x" * 10
    assert tool_result["tool_call_id"] == normalized


def test_thinking_replay_as_field_and_as_text():
    model = make_model()
    thinking = ThinkingContent(thinking="deep", thinking_signature="reasoning_content")
    context = Context(
        messages=[
            UserMessage(content="q", timestamp=1),
            assistant_message([thinking, TextContent(text="ans")], model),
            UserMessage(content="next", timestamp=2),
        ]
    )
    params = build_params(model, normalize_context(context), opts())
    assistant = next(message for message in params["messages"] if message["role"] == "assistant")
    assert assistant["content"] == "ans"
    assert assistant["reasoning_content"] == "deep"

    as_text_model = make_model(compat=OpenAICompletionsCompat(requires_thinking_as_text=True))
    context_same = Context(
        messages=[
            UserMessage(content="q", timestamp=1),
            assistant_message([thinking, TextContent(text="ans")], as_text_model),
            UserMessage(content="next", timestamp=2),
        ]
    )
    params = build_params(as_text_model, normalize_context(context_same), opts())
    assistant = next(message for message in params["messages"] if message["role"] == "assistant")
    assert assistant["content"][0] == {"type": "text", "text": "deep"}
    assert assistant["content"][1] == {"type": "text", "text": "ans"}


def test_empty_assistant_messages_are_skipped():
    model = make_model()
    context = Context(
        messages=[
            UserMessage(content="q", timestamp=1),
            assistant_message([], model),
            UserMessage(content="next", timestamp=2),
        ]
    )
    params = build_params(model, normalize_context(context), opts())
    assert [message["role"] for message in params["messages"]] == ["user", "user"]
