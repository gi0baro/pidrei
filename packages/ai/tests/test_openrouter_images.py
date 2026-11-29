"""Mirror of pi's openrouter-images.test.ts.

pi mocks the `openai` package's `chat.completions.create`. Here the client is
`api/openrouter_images._OpenRouterImagesClient`, which the adapter constructs in
`create_client`, so the stub replaces that instead — the same interception point.
"""

import contextlib

import pytest

from pidrei_ai.api import openrouter_images
from pidrei_ai.images import generate_images
from pidrei_ai.types import (
    ImageModel,
    ImagesContext,
    ImagesOptions,
    ModelCost,
    ProviderResponse,
    TextContent,
)
from pidrei_utils.cancel import CancelToken


last_params: list[dict] = []
# pi's `mockState.nextResponse`: the response the next request gets instead of RESPONSE.
next_response: list[dict] = []

RESPONSE = {
    "id": "img-1",
    "usage": {"prompt_tokens": 12, "completion_tokens": 34, "prompt_tokens_details": {"cached_tokens": 0}},
    "choices": [
        {
            "finish_reason": "stop",
            "message": {
                "content": "Here is your image.",
                "images": [{"image_url": "data:image/png;base64,ZmFrZS1wbmc="}],
            },
        }
    ],
}


class _FakeClient:
    def __init__(self, *_args, **_kwargs):
        pass

    async def create(self, params, *, timeout_ms=None, cancel=None):
        if cancel is not None and cancel.cancelled:
            raise RuntimeError("Request aborted")
        last_params.append(params)
        response = next_response[-1] if next_response else RESPONSE
        return response, ProviderResponse(status=200, headers={})


@contextlib.contextmanager
def _stubbed_client():
    original = openrouter_images._OpenRouterImagesClient
    openrouter_images._OpenRouterImagesClient = _FakeClient
    try:
        yield
    finally:
        openrouter_images._OpenRouterImagesClient = original


@pytest.fixture(autouse=True)
def _reset():
    last_params.clear()
    next_response.clear()


def _respond_with(response: dict) -> None:
    next_response.clear()
    next_response.append(response)


def make_model(id: str, output: list[str], headers: dict | None = None, cost: ModelCost | None = None) -> ImageModel:
    return ImageModel(
        id=id,
        name=id,
        api="openrouter-images",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        input=["text", "image"],
        output=output,
        cost=cost if cost is not None else ModelCost(input=0.015, output=0.03),
        headers=headers,
    )


def make_context() -> ImagesContext:
    return ImagesContext(input=[TextContent(text="Generate a dog")])


@pytest.mark.tonio
async def test_returns_text_plus_images_in_final_output():
    model = make_model(
        "google/gemini-3.1-flash-image-preview",
        ["text", "image"],
        headers={"HTTP-Referer": "https://example.com"},
    )

    with _stubbed_client():
        output = await generate_images(model, make_context(), ImagesOptions(api_key="test"))

    assert output.stop_reason == "stop"
    assert output.response_id == "img-1"
    assert output.output[0].type == "text"
    assert output.output[0].text == "Here is your image."
    assert output.output[1].type == "image"
    assert output.output[1].mime_type == "image/png"
    assert output.output[1].data == "ZmFrZS1wbmc="

    params = last_params[0]
    assert params["stream"] is False
    assert params["modalities"] == ["image", "text"]
    assert params["messages"][0]["content"][0] == {"type": "text", "text": "Generate a dog"}


@pytest.mark.tonio
async def test_passes_through_the_cancel_token_and_returns_an_aborted_result():
    model = make_model("black-forest-labs/flux.2-pro", ["image"])
    cancel = CancelToken()
    cancel.cancel()

    with _stubbed_client():
        output = await generate_images(model, make_context(), ImagesOptions(api_key="test", cancel=cancel))

    # pi asserts the SDK received the aborted AbortSignal; the pidrei client
    # takes the token and refuses before sending, so the stub sees it too.
    assert output.stop_reason == "aborted"
    assert output.error_message == "Request aborted"


@pytest.mark.tonio
async def test_generate_images_resolves_the_final_assistant_images_result():
    model = make_model("black-forest-labs/flux.2-pro", ["image"])

    with _stubbed_client():
        output = await generate_images(model, make_context(), ImagesOptions(api_key="test"))

    assert any(item.type == "image" for item in output.output)


@pytest.mark.tonio
async def test_image_only_models_ask_for_the_image_modality_alone():
    model = make_model("black-forest-labs/flux.2-pro", ["image"])

    with _stubbed_client():
        await generate_images(model, make_context(), ImagesOptions(api_key="test"))

    assert last_params[0]["modalities"] == ["image"]
    assert "image_config" not in last_params[0]


@pytest.mark.tonio
async def test_maps_aspect_ratio_and_size_options_to_openrouter_image_config():
    model = make_model(
        "google/gemini-2.5-flash-image",
        ["image", "text"],
        cost=ModelCost(input=0.3, output=2.5, cache_read=0.03, cache_write=0.083333),
    )
    context = ImagesContext(input=[TextContent(text="A landscape")])

    with _stubbed_client():
        output = await generate_images(model, context, ImagesOptions(api_key="test", aspect_ratio="16:9", size="2K"))

    assert output.stop_reason == "stop"
    assert last_params[0]["image_config"] == {"aspect_ratio": "16:9", "image_size": "2K"}


GPT_5_IMAGE_COST = ModelCost(input=10, output=10, cache_read=1.25, cache_write=0)


def _compass_rose() -> ImagesContext:
    return ImagesContext(input=[TextContent(text="A compass rose")])


@pytest.mark.tonio
async def test_returns_stop_reason_error_and_preserves_reported_zero_cost_on_openrouter_finish_reason_error():
    _respond_with(
        {
            "id": "gen-err-1",
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 556,
                "cost": 0,
                "is_byok": False,
                "cost_details": {
                    "upstream_inference_cost": 0.00568,
                    "upstream_inference_prompt_cost": 0.00012,
                    "upstream_inference_completions_cost": 0.00556,
                },
            },
            "choices": [
                {
                    "finish_reason": "error",
                    "native_finish_reason": None,
                    "message": {"role": "assistant", "content": None},
                }
            ],
        }
    )
    model = make_model("openai/gpt-5-image", ["image", "text"], cost=GPT_5_IMAGE_COST)

    with _stubbed_client():
        output = await generate_images(model, _compass_rose(), ImagesOptions(api_key="test"))

    assert output.stop_reason == "error"
    assert output.error_message == "Provider finish_reason: error"
    assert output.output == []
    assert output.response_id == "gen-err-1"
    assert output.usage is not None
    assert output.usage.cost.total == 0
    assert output.usage.cost.total_from_provider is True


@pytest.mark.tonio
async def test_returns_stop_reason_error_when_openrouter_returns_no_choices_or_a_choice_error():
    model = make_model("openai/gpt-5-image", ["image", "text"], cost=GPT_5_IMAGE_COST)

    _respond_with({"id": "gen-empty", "error": {"message": None, "code": None}, "choices": []})
    with _stubbed_client():
        empty = await generate_images(model, _compass_rose(), ImagesOptions(api_key="test"))
    assert empty.stop_reason == "error"
    assert empty.error_message == "Provider returned no choices"

    _respond_with(
        {
            "id": "gen-choice-err",
            "error": {"code": 503, "message": "Top-level error"},
            "choices": [
                {
                    "finish_reason": "error",
                    "error": {"message": "   ", "code": ""},
                    "message": {"role": "assistant", "content": None},
                }
            ],
        }
    )
    with _stubbed_client():
        fallback_err = await generate_images(model, _compass_rose(), ImagesOptions(api_key="test"))
    assert fallback_err.stop_reason == "error"
    assert fallback_err.error_message == "Top-level error"

    _respond_with(
        {
            "id": "gen-native-reason",
            "choices": [
                {
                    "finish_reason": "error",
                    "native_finish_reason": "IMAGE_SAFETY",
                    "message": {"role": "assistant", "content": None},
                }
            ],
        }
    )
    with _stubbed_client():
        native_reason = await generate_images(model, _compass_rose(), ImagesOptions(api_key="test"))
    assert native_reason.stop_reason == "error"
    assert native_reason.error_message == "Provider finish_reason: error (native_finish_reason: IMAGE_SAFETY)"


@pytest.mark.tonio
async def test_applies_openrouter_reported_usage_cost_on_successful_image_generation():
    _respond_with(
        {
            "id": "gen-ok-1",
            "usage": {
                "prompt_tokens": 15,
                "completion_tokens": 1290,
                "cost": 0.042,
                "is_byok": False,
                "cost_details": None,
            },
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": None, "images": [{"image_url": "data:image/png;base64,ZmFrZS1wbmc="}]},
                }
            ],
        }
    )
    model = make_model(
        "google/gemini-2.5-flash-image",
        ["image", "text"],
        cost=ModelCost(input=0.3, output=2.5, cache_read=0.03, cache_write=0.083333),
    )

    with _stubbed_client():
        output = await generate_images(model, _compass_rose(), ImagesOptions(api_key="test"))

    assert output.stop_reason == "stop"
    assert output.usage is not None
    assert output.usage.cost.total == 0.042
    assert output.usage.cost.total_from_provider is True
    assert output.usage.reasoning == 0
    assert output.usage.image_output is None


@pytest.mark.tonio
async def test_reports_reasoning_and_image_tokens_as_subsets_of_output_tokens():
    _respond_with(
        {
            "id": "gen-reasoning-1",
            "usage": {
                "prompt_tokens": 15,
                "completion_tokens": 2290,
                "completion_tokens_details": {"reasoning_tokens": 1000, "image_tokens": 1120},
            },
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": None, "images": [{"image_url": "data:image/png;base64,ZmFrZS1wbmc="}]},
                }
            ],
        }
    )
    model = make_model(
        "google/gemini-3-pro-image",
        ["image", "text"],
        cost=ModelCost(input=2, output=12, image_output=120, cache_read=0.2, cache_write=0.375),
    )

    with _stubbed_client():
        output = await generate_images(model, _compass_rose(), ImagesOptions(api_key="test"))

    assert output.usage is not None
    assert output.usage.output == 2290
    assert output.usage.reasoning == 1000
    assert output.usage.image_output == 1120
    # Without a reported cost, 1120 image tokens cost $120/M and the other 1170 output tokens $12/M.
    assert output.usage.cost.output == pytest.approx((1120 * 120 + 1170 * 12) / 1_000_000, abs=5e-10)
    assert output.usage.cost.total_from_provider is False


@pytest.mark.tonio
async def test_a_missing_api_key_is_an_error_result_not_a_raise():
    model = make_model("black-forest-labs/flux.2-pro", ["image"])

    with _stubbed_client():
        output = await generate_images(model, make_context(), ImagesOptions())

    assert output.stop_reason == "error"
    assert "No API key for provider: openrouter" in output.error_message


@pytest.mark.tonio
async def test_a_mismatched_api_is_rejected_by_the_registry():
    model = make_model("black-forest-labs/flux.2-pro", ["image"])
    model.api = "some-other-images-api"

    with pytest.raises(ValueError, match="No API provider registered"):
        await generate_images(model, make_context(), ImagesOptions(api_key="test"))
