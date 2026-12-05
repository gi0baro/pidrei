"""Mirror of pi's overflow.test.ts."""

import dataclasses
import time

import pytest

from pidrei_ai.types import AssistantMessage, Usage
from pidrei_ai.utils.overflow import is_context_overflow, is_recoverable_length


def create_error_message(error_message: str, provider: str = "ollama") -> AssistantMessage:
    return AssistantMessage(
        content=[],
        api="openai-completions",
        provider=provider,
        model="qwen3.5:35b",
        usage=Usage(),
        stop_reason="error",
        error_message=error_message,
        timestamp=int(time.time() * 1000),
    )


def create_length_stop_message(
    *,
    input_tokens: int,
    cache_read: int,
    output: int,
    cache_write: int = 0,
    api: str = "openai-completions",
    provider: str = "test-provider",
    model: str = "test-model",
) -> AssistantMessage:
    return AssistantMessage(
        content=[],
        api=api,
        provider=provider,
        model=model,
        usage=Usage(
            input=input_tokens,
            output=output,
            cache_read=cache_read,
            cache_write=cache_write,
            total_tokens=input_tokens + cache_read + cache_write + output,
        ),
        stop_reason="length",
        timestamp=int(time.time() * 1000),
    )


# The 413 pattern is provider-agnostic, so a single Copilot-prefixed string and a single
# non-Copilot string cover both branches of the regex; the bare forms cover the raw SDK output.
@pytest.mark.parametrize(
    "error_message",
    [
        'github-copilot API error (413): {"message":"failed to parse request","code":""}',  # format_provider_error prefix
        "custom-provider API error (413): Payload Too Large",  # any provider, not just Copilot
        '413 {"error":{"message":"failed to parse request","code":""}}',  # raw SDK error
        '413: {"code":"plugin_request_too_large","message":"request too large"}',  # status alone indicates overflow
        "413",  # bare status at end of string
    ],
)
def test_detects_provider_independent_request_size_overflow(error_message):
    # The request can exceed the byte limit even with zero usage and a large token window.
    assert is_context_overflow(create_error_message(error_message), 1_000_000) is True
    assert is_context_overflow(create_error_message(error_message)) is True


# OpenCode Go reports its request body cap as HTTP 400. The "Upstream request failed" prefix also
# matches a transient retry pattern, so overflow must win to compact instead of resending (#12625).
def test_detects_opencode_go_request_body_size_overflow_sent_as_http_400():
    error_message = (
        '400: {"param":null,"type":"invalid_request_error","code":"invalid_request_error","message":"Upstream '
        "request failed: [invalid_request_error] decoded body exceeds 50331648 bytes (request_id: "
        'gw-ede9672ddf8c-33635dd)"}'
    )
    assert is_context_overflow(create_error_message(error_message, "opencode-go"), 1_000_000) is True


# Regression for #12343: request_too_large must be a complete error code, not part of another identifier.
@pytest.mark.parametrize(
    "error_message",
    [
        "request_too_large",
        '400 {"error":{"type":"request_too_large","message":"Request exceeds the maximum size"}}',
        "Anthropic error: REQUEST_TOO_LARGE",
    ],
)
def test_detects_a_complete_request_size_error_code(error_message):
    assert is_context_overflow(create_error_message(error_message)) is True


@pytest.mark.parametrize(
    "error_message",
    [
        '400 {"code":"plugin_request_too_large","message":"plugin input rejected"}',
        "400 invalid_request_error: my_plugin_request_too_large_flag was set",
        "Unknown error code xrequest_too_large",
        "Unknown error code request_too_large2",
        "Unknown error code request_too_large_flag",
    ],
)
def test_does_not_match_request_size_error_codes_inside_longer_identifiers(error_message):
    # Regression for #12343.
    assert is_context_overflow(create_error_message(error_message), 200000) is False


@pytest.mark.parametrize(
    "error_message",
    [
        'github-copilot API error (400): {"message":"failed to parse request","code":""}',  # other status, same body
        "custom-provider API error (429): Too many requests",
        'github-copilot API error (400): {"message":"failed to parse request: invalid value 413"}',  # 413 in the body only
        "custom-provider API error (400): upstream mentioned OpenAI API error (413): invalid input",  # 413 not at start
        "custom-provider API error (4130): invalid input",  # 413 is a prefix, not the status
        "4130 failed to parse request",  # bare 4130 is not 413
    ],
)
def test_does_not_mistake_unrelated_errors_for_request_size_overflow(error_message):
    assert is_context_overflow(create_error_message(error_message)) is False


def test_limits_http_status_matching_to_failed_responses():
    message = create_error_message('OpenAI API error (413): {"message":"failed to parse request"}')
    assert is_context_overflow(dataclasses.replace(message, stop_reason="aborted")) is False
    assert is_context_overflow(dataclasses.replace(message, stop_reason="stop")) is False


def test_detects_explicit_ollama_prompt_too_long_errors():
    message = create_error_message("400 `prompt too long; exceeded max context length by 100918 tokens`")
    assert is_context_overflow(message, 32768) is True


def test_detects_zai_prompt_too_long_errors():
    # Regression for #9805.
    message = create_error_message('400 {"code":"1261","message":"Prompt too long"}', "zai")
    assert is_context_overflow(message, 1048576) is True


def test_detects_zai_cn_endpoint_prompt_exceeds_max_length_errors():
    # Regression for #10208.
    message = create_error_message('400 {"code":"1261","message":"Prompt exceeds max length"}', "zai")
    assert is_context_overflow(message, 1048576) is True


def test_detects_together_ai_context_length_errors():
    message = create_error_message(
        "400 The input (516368 tokens) is longer than the model's context length (262144 tokens)."
    )
    assert is_context_overflow(message, 262144) is True


def test_detects_litellm_wrapped_openai_maximum_context_length_errors():
    message = create_error_message(
        "Error: 503 litellm.ServiceUnavailableError: litellm.MidStreamFallbackError: "
        "litellm.APIConnectionError: APIConnectionError: OpenAIException - Requested token "
        "count exceeds the model's maximum context length of 131072 tokens."
    )
    assert is_context_overflow(message, 131072) is True


def test_detects_litellm_pre_call_context_window_exceeded_error():
    # Regression for #11492.
    message = create_error_message(
        '400: {"message":"litellm.ContextWindowExceededError: litellm.BadRequestError: litellm._pre_call_checks: '
        "Context Window exceeded for given call. No models have context window large enough for this call.\n"
        "Model=Qwen3.8-Flash-Next, Max Input Tokens=262144, Got=265262\nmodel=Qwen3.8-Flash-Next. "
        'context_window_fallbacks=None. fallbacks=[]."}'
    )
    assert is_context_overflow(message, 262144) is True


def test_detects_openai_compatible_parenthesized_maximum_context_length_errors():
    message = create_error_message("Error: 400 Input length (265330) exceeds model's maximum context length (262144).")
    assert is_context_overflow(message, 262144) is True


def test_detects_openrouter_poolside_maximum_allowed_input_length_errors():
    message = create_error_message(
        "Provider returned error: Input length 131393 exceeds the maximum allowed input length of 131040 tokens."
    )
    assert is_context_overflow(message, 131072) is True


def test_detects_ds4_configured_context_size_errors():
    message = create_error_message("400 Prompt has 256468 tokens, but the configured context size is 256000 tokens")
    assert is_context_overflow(message, 256000) is True

    comma_message = create_error_message(
        "Prompt has 5,958,968 tokens, but the configured context size is 256,000 tokens"
    )
    assert is_context_overflow(comma_message, 256000) is True


def test_does_not_treat_generic_non_overflow_ollama_errors_as_overflow():
    message = create_error_message("500 `model runner crashed unexpectedly`")
    assert is_context_overflow(message, 32768) is False


def test_only_treats_bodyless_400_errors_as_overflow_for_cerebras():
    # Regression for #9482. HTTP 413 is a request-size error for every provider,
    # but a bodyless HTTP 400 is only known to indicate overflow for Cerebras.
    error_message = "400 status code (no body)"
    assert is_context_overflow(create_error_message(error_message, "cerebras"), 131072) is True
    assert is_context_overflow(create_error_message(error_message, "opencode-go"), 1000000) is False


def test_does_not_treat_bedrock_throttling_too_many_tokens_as_overflow():
    # Bedrock returns this for HTTP 429 rate limiting, NOT context overflow.
    message = create_error_message("Throttling error: Too many tokens, please wait before trying again.")
    assert is_context_overflow(message, 200000) is False


def test_does_not_treat_bedrock_service_unavailable_as_overflow():
    message = create_error_message("Service unavailable: The service is temporarily unavailable.")
    assert is_context_overflow(message, 200000) is False


def test_does_not_treat_generic_rate_limit_errors_as_overflow():
    message = create_error_message("Rate limit exceeded, please retry after 30 seconds.")
    assert is_context_overflow(message, 200000) is False


def test_does_not_treat_http_429_style_errors_as_overflow():
    message = create_error_message("Too many requests. Please slow down.")
    assert is_context_overflow(message, 200000) is False


def test_detects_xiaomi_style_overflow_length_stop_with_zero_output_and_filled_context():
    message = create_length_stop_message(
        input_tokens=58, cache_read=1048512, output=0, provider="xiaomi", model="mimo-v2.6-pro"
    )
    assert is_context_overflow(message, 1048576) is True


def test_treats_a_length_stop_below_the_desired_output_limit_as_recoverable():
    message = create_length_stop_message(
        input_tokens=3,
        cache_read=253584,
        cache_write=25554,
        output=16,
        api="openai-responses",
        provider="openai",
        model="gpt-5.6-sol",
    )
    assert is_recoverable_length(message, 128000) is True


def test_does_not_recover_a_length_stop_that_reached_the_desired_output_limit():
    message = create_length_stop_message(input_tokens=4062, cache_read=0, output=1024)
    assert is_recoverable_length(message, 1024) is False


def test_treats_zero_output_length_stops_as_recoverable_without_context_metadata():
    message = create_length_stop_message(input_tokens=100, cache_read=0, output=0)
    assert is_recoverable_length(message, 128000) is True


def test_does_not_treat_normal_length_stops_with_output_as_context_overflow():
    message = create_length_stop_message(input_tokens=1000, cache_read=0, output=4096)
    assert is_context_overflow(message, 200000) is False


def test_does_not_treat_zero_output_length_stops_far_below_context_as_context_overflow():
    message = create_length_stop_message(input_tokens=100, cache_read=0, output=0)
    assert is_context_overflow(message, 200000) is False
