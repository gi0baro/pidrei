"""Mirror of pi's openrouter-images.test.ts (`POST /api/v1/images`).

pi passes a mocked `fetch` in the options; here it is a `FetchFunction`
returning synthetic `http.Response`s, passed as `ImagesOptions.fetch`.
"""

import json

import pytest

from pidrei_ai.images import generate_images
from pidrei_ai.types import ImageContent, ImageModel, ImagesContext, ImagesOptions, ModelCost, TextContent
from pidrei_http import http
from pidrei_utils.cancel import CancelToken


FLUX_MODEL = ImageModel(
    id="black-forest-labs/flux-3-image",
    name="Black Forest Labs: FLUX 3 Image",
    api="openrouter-images",
    provider="openrouter",
    base_url="https://openrouter.ai/api/v1",
    input=["text", "image"],
    output=["image"],
    cost=ModelCost(input=0, output=0, image_output=9.82, cache_read=0, cache_write=0),
)


class MockFetch:
    """Records every request and answers each with `payload` and `status`."""

    def __init__(self, payload: dict, status: int = 200):
        self.requests: list[http.Request] = []
        self._payload = payload
        self._status = status

    async def __call__(self, request: http.Request, *, env=None) -> http.Response:
        self.requests.append(request)
        return http.Response(
            self._status, headers={"content-type": "application/json"}, json=self._payload, request=request
        )


@pytest.mark.tonio
async def test_posts_prompt_options_and_input_references_to_post_api_v1_images_and_parses_inline_images_and_usage():
    mock = MockFetch(
        {
            "created": 1790885807,
            "data": [{"b64_json": "ZmFrZS1wbmc=", "media_type": "image/png"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4175, "total_tokens": 4187, "cost": 0.041},
        }
    )
    context = ImagesContext(
        input=[TextContent(text="Generate a dog"), ImageContent(mime_type="image/jpeg", data="/9j/4AAQ")]
    )

    async def on_payload(payload, _model):
        return {**payload, "provider": {"data_collection": "deny"}}

    output = await generate_images(
        FLUX_MODEL,
        context,
        ImagesOptions(api_key="test", aspect_ratio="16:9", size="2K", fetch=mock, on_payload=on_payload),
    )

    assert output.stop_reason == "stop"
    assert output.output == [ImageContent(mime_type="image/png", data="ZmFrZS1wbmc=")]
    # pi's `toMatchObject`: a subset check.
    assert output.usage is not None
    assert output.usage.input == 12
    assert output.usage.output == 4175
    assert output.usage.total_tokens == 4187
    assert output.usage.cost.total == 0.041
    assert output.usage.cost.total_from_provider is True
    assert output.usage.image_output is None
    assert [(str(request.url), json.loads(request.content)) for request in mock.requests] == [
        (
            "https://openrouter.ai/api/v1/images",
            {
                "model": "black-forest-labs/flux-3-image",
                "prompt": "Generate a dog",
                "response_format": "b64_json",
                "aspect_ratio": "16:9",
                "resolution": "2K",
                "input_references": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ"}},
                ],
                "provider": {"data_collection": "deny"},
            },
        )
    ]


@pytest.mark.tonio
async def test_passes_through_abort_signal_and_returns_aborted_result():
    mock = MockFetch({"data": []})
    cancel = CancelToken()
    cancel.cancel()

    output = await generate_images(
        FLUX_MODEL,
        ImagesContext(input=[TextContent(text="Generate a dog")]),
        ImagesOptions(api_key="test", cancel=cancel, fetch=mock),
    )

    assert output.stop_reason == "aborted"
    assert output.error_message == "Request aborted"
    # pi asserts its fetch received the aborted signal. A pidrei fetch takes no
    # token: the request honours it before sending, so nothing is sent.
    assert mock.requests == []


@pytest.mark.tonio
async def test_returns_stop_reason_error_on_http_failure_without_retrying_by_default_on_empty_data_and_on_a_missing_media_type():
    failing_fetch = MockFetch({"error": {"message": "Resolution not supported"}}, status=500)

    http_fail = await generate_images(
        FLUX_MODEL,
        ImagesContext(input=[TextContent(text="A compass")]),
        ImagesOptions(api_key="test", fetch=failing_fetch),
    )
    assert http_fail.stop_reason == "error"
    assert "500" in http_fail.error_message
    assert "Resolution not supported" in http_fail.error_message
    assert len(failing_fetch.requests) == 1

    empty_data = await generate_images(
        FLUX_MODEL,
        ImagesContext(input=[TextContent(text="A compass")]),
        ImagesOptions(api_key="test", fetch=MockFetch({"data": []})),
    )
    assert empty_data.stop_reason == "error"
    assert empty_data.error_message == "Provider returned no images"

    missing_media_type = await generate_images(
        FLUX_MODEL,
        ImagesContext(input=[TextContent(text="A compass")]),
        ImagesOptions(
            api_key="test",
            fetch=MockFetch(
                {
                    "created": 1,
                    "data": [{"b64_json": "ZmFrZS1wbmc=", "media_type": "image/png"}, {"b64_json": "ZmFrZS1wbmc="}],
                }
            ),
        ),
    )
    assert missing_media_type.stop_reason == "error"
    assert missing_media_type.output == []
    assert missing_media_type.error_message == "Provider returned an image without a media type"
