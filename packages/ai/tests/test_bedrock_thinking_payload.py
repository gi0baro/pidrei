"""Mirror of pi's bedrock-thinking-payload.test.ts.

pi captures the command input from `onPayload` and aborts the request by throwing
out of the callback; the same trick works here. The credential-gated max-tokens
E2E block is not mirrored, as with pi's other live suites.
"""

import contextlib
from dataclasses import replace
from typing import Any

import pytest

from pidrei_ai.api import bedrock_converse_stream as bedrock
from pidrei_ai.api.bedrock_converse_stream import BedrockOptions, stream as stream_bedrock
from pidrei_ai.providers.all import get_builtin_model
from pidrei_ai.registry import get_supported_thinking_levels
from pidrei_ai.types import Context, TranscriptContext, UserMessage
from pidrei_ai.utils.transcript import normalize_context


THINKING_BINDING_CONTROLS_BETA = "thinking-binding-controls-2026-08-01"
ADAPTIVE_WITH_BINDING = {
    "type": "adaptive",
    "display": "summarized",
    "block_binding": {"prefix_mismatch_behavior": "drop_block"},
}


class PayloadCaptured(Exception):
    """Aborts the request once the payload has been seen."""


def make_context() -> TranscriptContext:
    return normalize_context(
        Context(
            system_prompt="You are helpful.",
            messages=[UserMessage(content="Hello", timestamp=1)],
        )
    )


class _UnusedClient:
    """Never reached: `on_payload` raises before the client is sent to."""

    def __init__(self, _config):
        self.middleware_stack = _NullStack()

    async def send(self, _command, *, cancel=None):
        raise AssertionError("the payload capture should abort before send")


class _NullStack:
    def add(self, *_args, **_kwargs) -> None:
        pass


@contextlib.contextmanager
def _stubbed_client():
    original = bedrock.BedrockRuntimeClient
    bedrock.BedrockRuntimeClient = _UnusedClient
    try:
        yield
    finally:
        bedrock.BedrockRuntimeClient = original


async def capture_payload(model, options: BedrockOptions | None = None) -> dict[str, Any]:
    captured: list[dict] = []
    opts = options or BedrockOptions()
    if opts.reasoning is None:
        opts.reasoning = "high"

    async def on_payload(payload, _model):
        captured.append(payload)
        raise PayloadCaptured

    opts.on_payload = on_payload

    with _stubbed_client():
        stream = stream_bedrock(model, make_context(), opts)
        async for event in stream:
            if event.type == "error":
                break

    assert captured, "Expected Bedrock payload to be captured before request abort"
    return captured[0]


def _opus_48():
    base = get_builtin_model("amazon-bedrock", "global.anthropic.claude-opus-4-6-v1")
    return replace(base, id="global.anthropic.claude-opus-4-8-v1", name="Claude Opus 4.8 (Global)")


@pytest.mark.tonio
async def test_uses_adaptive_thinking_for_claude_opus_4_8_when_reasoning_is_enabled():
    payload = await capture_payload(_opus_48())

    fields = payload["additionalModelRequestFields"]
    assert fields["thinking"] == ADAPTIVE_WITH_BINDING
    assert fields["output_config"] == {"effort": "high"}
    assert fields["anthropic_beta"] == [THINKING_BINDING_CONTROLS_BETA]


@pytest.mark.tonio
async def test_maps_xhigh_reasoning_to_effort_xhigh_for_claude_opus_4_8():
    payload = await capture_payload(_opus_48(), BedrockOptions(reasoning="xhigh"))

    fields = payload["additionalModelRequestFields"]
    assert fields["thinking"] == ADAPTIVE_WITH_BINDING
    assert fields["output_config"] == {"effort": "xhigh"}
    assert fields["anthropic_beta"] == [THINKING_BINDING_CONTROLS_BETA]


@pytest.mark.tonio
async def test_uses_adaptive_thinking_for_claude_fable_5_when_reasoning_is_enabled():
    payload = await capture_payload(get_builtin_model("amazon-bedrock", "global.anthropic.claude-fable-5"))

    fields = payload["additionalModelRequestFields"]
    assert fields["thinking"] == ADAPTIVE_WITH_BINDING
    assert fields["output_config"] == {"effort": "high"}
    assert fields["anthropic_beta"] == [THINKING_BINDING_CONTROLS_BETA]


@pytest.mark.tonio
async def test_uses_adaptive_thinking_for_claude_sonnet_5_when_reasoning_is_enabled():
    payload = await capture_payload(get_builtin_model("amazon-bedrock", "global.anthropic.claude-sonnet-5"))

    fields = payload["additionalModelRequestFields"]
    assert fields["thinking"] == ADAPTIVE_WITH_BINDING
    assert fields["output_config"] == {"effort": "high"}
    assert fields["anthropic_beta"] == [THINKING_BINDING_CONTROLS_BETA]


@pytest.mark.tonio
async def test_uses_adaptive_thinking_for_claude_opus_5_when_reasoning_is_enabled():
    payload = await capture_payload(get_builtin_model("amazon-bedrock", "global.anthropic.claude-opus-5"))

    fields = payload["additionalModelRequestFields"]
    assert fields["thinking"] == ADAPTIVE_WITH_BINDING
    assert fields["output_config"] == {"effort": "high"}
    assert fields["anthropic_beta"] == [THINKING_BINDING_CONTROLS_BETA]


@pytest.mark.tonio
async def test_maps_xhigh_reasoning_to_effort_xhigh_for_claude_opus_5():
    payload = await capture_payload(
        get_builtin_model("amazon-bedrock", "global.anthropic.claude-opus-5"),
        BedrockOptions(reasoning="xhigh"),
    )

    fields = payload["additionalModelRequestFields"]
    assert fields["thinking"] == ADAPTIVE_WITH_BINDING
    assert fields["output_config"] == {"effort": "xhigh"}
    assert fields["anthropic_beta"] == [THINKING_BINDING_CONTROLS_BETA]


@pytest.mark.tonio
async def test_maps_xhigh_reasoning_to_effort_xhigh_for_claude_fable_5():
    payload = await capture_payload(
        get_builtin_model("amazon-bedrock", "global.anthropic.claude-fable-5"),
        BedrockOptions(reasoning="xhigh"),
    )

    fields = payload["additionalModelRequestFields"]
    assert fields["thinking"] == ADAPTIVE_WITH_BINDING
    assert fields["output_config"] == {"effort": "xhigh"}


# pidrei-only: the effort of a level comes from the model's thinking level map. The lookup read the
# map as an object, found nothing, and `max` went out as `high`.
@pytest.mark.tonio
async def test_maps_max_reasoning_to_the_effort_the_thinking_level_map_names():
    model = replace(
        get_builtin_model("amazon-bedrock", "global.anthropic.claude-opus-5"),
        thinking_level_map={"xhigh": "xhigh", "max": "max", "off": None},
    )

    payload = await capture_payload(model, BedrockOptions(reasoning="max"))

    assert payload["additionalModelRequestFields"]["output_config"] == {"effort": "max"}


# https://github.com/earendil-works/pi/issues/10324
@pytest.mark.tonio
async def test_sends_block_binding_and_the_binding_beta_for_claude_opus_5_5():
    payload = await capture_payload(get_builtin_model("amazon-bedrock", "global.anthropic.claude-opus-5-5"))

    fields = payload["additionalModelRequestFields"]
    assert fields["thinking"] == ADAPTIVE_WITH_BINDING
    assert fields["anthropic_beta"] == [THINKING_BINDING_CONTROLS_BETA]


# Bedrock rejects block_binding on 4.6 models: "Extra inputs are not permitted" (#10324)
@pytest.mark.tonio
@pytest.mark.parametrize("model_id", ["global.anthropic.claude-opus-4-6-v1", "global.anthropic.claude-sonnet-4-6"])
async def test_omits_block_binding_for(model_id):
    payload = await capture_payload(get_builtin_model("amazon-bedrock", model_id))

    fields = payload["additionalModelRequestFields"]
    assert fields["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert fields.get("anthropic_beta") is None


@pytest.mark.tonio
async def test_omits_display_for_govcloud_model_ids_on_non_adaptive_claude_thinking():
    base = get_builtin_model("amazon-bedrock", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
    model = replace(
        base,
        id="us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0",
        name="Claude Sonnet 4.5 (GovCloud)",
    )

    payload = await capture_payload(model)

    fields = payload["additionalModelRequestFields"]
    assert fields["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    assert fields["anthropic_beta"] == ["interleaved-thinking-2025-05-14"]


@pytest.mark.tonio
async def test_omits_display_for_govcloud_regions_on_adaptive_claude_thinking():
    payload = await capture_payload(_opus_48(), BedrockOptions(region="us-gov-west-1"))

    fields = payload["additionalModelRequestFields"]
    assert fields["thinking"] == {"type": "adaptive"}
    assert fields["output_config"] == {"effort": "high"}
    assert fields.get("anthropic_beta") is None


# --- application inference profiles -------------------------------------------


@pytest.mark.tonio
async def test_uses_adaptive_thinking_when_model_name_carries_it_but_the_arn_does_not():
    base = get_builtin_model("amazon-bedrock", "global.anthropic.claude-opus-4-6-v1")
    model = replace(
        base,
        id="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/my-profile",
        name="Claude Opus 4.6",
    )

    payload = await capture_payload(model)

    fields = payload["additionalModelRequestFields"]
    assert fields["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert fields["output_config"] == {"effort": "high"}


@pytest.mark.tonio
async def test_injects_cache_points_when_model_name_identifies_a_supported_claude_model():
    base = get_builtin_model("amazon-bedrock", "global.anthropic.claude-opus-4-6-v1")
    model = replace(
        base,
        id="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/my-profile",
        name="Claude Sonnet 4.6",
    )

    payload = await capture_payload(model, BedrockOptions())

    # System prompt should have a cache point
    assert len(payload["system"]) == 2
    assert "cachePoint" in payload["system"][1]

    # Last user message should have a cache point
    last_message = payload["messages"][-1]
    assert "cachePoint" in last_message["content"][-1]


@pytest.mark.tonio
async def test_falls_back_to_fixed_budget_thinking_for_non_adaptive_claude_via_model_name():
    base = get_builtin_model("amazon-bedrock", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
    model = replace(
        base,
        id="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/my-profile",
        name="Claude Sonnet 4.5",
    )

    payload = await capture_payload(model)

    thinking = payload["additionalModelRequestFields"]["thinking"]
    assert thinking["type"] == "enabled"
    assert isinstance(thinking["budget_tokens"], int)
    assert payload["additionalModelRequestFields"]["anthropic_beta"] == ["interleaved-thinking-2025-05-14"]


# Regression for pi #9331: the configured thinking level never reached OpenAI models on Bedrock.
@pytest.mark.tonio
@pytest.mark.parametrize(
    ("reasoning", "effort"),
    [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "max"),
    ],
)
async def test_sends_reasoning_as_reasoning_effort_for_gpt_6_and_gpt_5_6(reasoning, effort):
    for model_id in ("global.openai.gpt-6-sol", "us.openai.gpt-6-luna", "global.openai.gpt-5.6-sol"):
        payload = await capture_payload(
            get_builtin_model("amazon-bedrock", model_id), BedrockOptions(reasoning=reasoning)
        )

        assert payload["additionalModelRequestFields"] == {"reasoning": {"effort": effort}}, model_id


@pytest.mark.tonio
async def test_sends_reasoning_effort_when_only_model_name_identifies_a_gpt_model():
    model = replace(
        get_builtin_model("amazon-bedrock", "global.openai.gpt-6-sol"),
        id="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/my-profile",
        name="GPT-6 Sol",
    )

    payload = await capture_payload(model, BedrockOptions(reasoning="medium"))

    assert payload["additionalModelRequestFields"] == {"reasoning": {"effort": "medium"}}


@pytest.mark.tonio
async def test_sends_flat_reasoning_effort_for_gpt_oss_clamped_to_high():
    model = get_builtin_model("amazon-bedrock", "openai.gpt-oss-120b-1:0")

    minimal = await capture_payload(model, BedrockOptions(reasoning="minimal"))
    assert minimal["additionalModelRequestFields"] == {"reasoning_effort": "low"}
    medium = await capture_payload(model, BedrockOptions(reasoning="medium"))
    assert medium["additionalModelRequestFields"] == {"reasoning_effort": "medium"}
    xhigh = await capture_payload(model, BedrockOptions(reasoning="xhigh"))
    assert xhigh["additionalModelRequestFields"] == {"reasoning_effort": "high"}


@pytest.mark.tonio
async def test_sends_no_reasoning_fields_when_reasoning_is_off():
    # Not through `capture_payload`, which turns reasoning on when none is given.
    captured: list[dict] = []

    async def on_payload(payload, _model):
        captured.append(payload)
        raise PayloadCaptured

    with _stubbed_client():
        stream = stream_bedrock(
            get_builtin_model("amazon-bedrock", "global.openai.gpt-6-sol"),
            make_context(),
            BedrockOptions(on_payload=on_payload),
        )
        async for event in stream:
            if event.type == "error":
                break

    assert captured
    assert captured[0]["additionalModelRequestFields"] is None


# --- flat reasoning_effort ------------------------------------------------------


async def capture_off_payload(model) -> dict[str, Any]:
    captured: list[dict] = []

    async def on_payload(payload, _model):
        captured.append(payload)
        raise PayloadCaptured

    with _stubbed_client():
        stream = stream_bedrock(model, make_context(), BedrockOptions(on_payload=on_payload))
        async for event in stream:
            if event.type == "error":
                break

    assert captured, "Expected Bedrock payload to be captured before request abort"
    return captured[0]


# Regression for pi #12462: levels came from the generic default and no effort was sent.
@pytest.mark.parametrize(
    ("model_id", "levels"),
    [
        ("global.moonshotai.kimi-k3.1", ["off", "low", "medium", "high", "xhigh", "max"]),
        ("us.moonshotai.kimi-k3.1", ["off", "low", "medium", "high", "xhigh", "max"]),
        # GLM 5.3 always reasons and rejects none.
        ("global.zai.glm-5.3", ["low", "medium", "high", "xhigh", "max"]),
    ],
)
def test_offers_the_models_dev_effort_levels_for(model_id, levels):
    assert get_supported_thinking_levels(get_builtin_model("amazon-bedrock", model_id)) == levels


@pytest.mark.tonio
@pytest.mark.parametrize("reasoning", ["low", "medium", "high", "xhigh", "max"])
async def test_sends_reasoning_as_flat_reasoning_effort(reasoning):
    for model_id in ("global.moonshotai.kimi-k3.1", "global.zai.glm-5.3"):
        payload = await capture_payload(
            get_builtin_model("amazon-bedrock", model_id), BedrockOptions(reasoning=reasoning)
        )

        assert payload["additionalModelRequestFields"] == {"reasoning_effort": reasoning}, model_id


@pytest.mark.tonio
async def test_sends_reasoning_effort_none_when_reasoning_is_off_and_the_model_maps_off():
    payload = await capture_off_payload(get_builtin_model("amazon-bedrock", "us.moonshotai.kimi-k3.1"))

    assert payload["additionalModelRequestFields"] == {"reasoning_effort": "none"}


@pytest.mark.tonio
async def test_sends_no_reasoning_effort_when_reasoning_is_off_and_the_model_hides_off():
    payload = await capture_off_payload(get_builtin_model("amazon-bedrock", "us.zai.glm-5.3"))

    assert payload["additionalModelRequestFields"] is None


@pytest.mark.tonio
async def test_sends_no_reasoning_effort_when_the_model_lists_no_effort_values():
    model = replace(get_builtin_model("amazon-bedrock", "global.moonshotai.kimi-k3.1"), thinking_level_map=None)

    payload = await capture_payload(model, BedrockOptions(reasoning="medium"))

    assert payload["additionalModelRequestFields"] is None
