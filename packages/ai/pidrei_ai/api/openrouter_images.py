"""Port of pi's OpenRouter images adapter (packages/ai/src/api/openrouter-images.ts).

Image generation over OpenRouter's `POST /api/v1/images` endpoint. The one
POST goes through `json_request.post_json_request`, as pi's goes through
`postJsonRequest`.
"""

from dataclasses import replace
from typing import Any

from pidrei_ai.api.json_request import is_record, post_json_request
from pidrei_ai.api.openrouter_images_shared import (
    fail_image_result,
    parse_data_url,
    parse_openrouter_error,
    parse_openrouter_image_usage,
)
from pidrei_ai.types import AssistantImages, ImageContent, ImageModel, ImagesContext, ImagesOptions
from pidrei_ai.utils.error_body import format_provider_error, normalize_provider_error
from pidrei_ai.utils.sanitize_unicode import sanitize_surrogates
from pidrei_utils import clock


async def generate_images(
    model: ImageModel, context: ImagesContext, options: ImagesOptions | None = None
) -> AssistantImages:
    """Image generation over OpenRouter's `POST /api/v1/images` endpoint."""
    output = AssistantImages(
        api=model.api,
        provider=model.provider,
        model=model.id,
        output=[],
        stop_reason="stop",
        timestamp=clock.now_ms(),
    )

    try:
        url = f"{model.base_url.rstrip('/')}/images"
        params = build_params(model, context, options)
        # Image generation is billed per completed image, so default to no automatic retries.
        max_retries = options.max_retries if options is not None and options.max_retries is not None else 0
        body = await post_json_request(
            "OpenRouter Images",
            url,
            model,
            params,
            replace(options, max_retries=max_retries) if options is not None else ImagesOptions(max_retries=0),
        )
        return parse_response(body, model, output)
    except Exception as error:
        cancelled = options is not None and options.cancel is not None and options.cancel.cancelled
        output.stop_reason = "aborted" if cancelled else "error"
        output.error_message = format_provider_error(normalize_provider_error(error))
        return output


def build_params(model: ImageModel, context: ImagesContext, options: ImagesOptions | None = None) -> dict[str, Any]:
    prompt_parts: list[str] = []
    input_references: list[dict[str, Any]] = []
    for item in context.input:
        if item.type == "text":
            prompt_parts.append(sanitize_surrogates(item.text))
        else:
            input_references.append(
                {"type": "image_url", "image_url": {"url": f"data:{item.mime_type};base64,{item.data}"}}
            )
    prompt = "\n\n".join(prompt_parts).strip()
    if not prompt:
        raise RuntimeError("Image generation request requires a text prompt")

    params: dict[str, Any] = {"model": model.id, "prompt": prompt, "response_format": "b64_json"}
    # pi's truthiness: an empty string is not sent.
    if options is not None and options.aspect_ratio:
        params["aspect_ratio"] = options.aspect_ratio
    if options is not None and options.size:
        params["resolution"] = options.size
    if len(input_references) > 0:
        params["input_references"] = input_references
    return params


def parse_response(body: Any, model: ImageModel, output: AssistantImages) -> AssistantImages:
    if not is_record(body):
        return fail_image_result(output, "Provider returned an unexpected response")

    usage = parse_openrouter_image_usage(body.get("usage"), model, allow_direct_cost_without_byok=True)
    if usage is not None:
        output.usage = usage

    response_error = parse_openrouter_error(body.get("error"))
    if response_error:
        return fail_image_result(output, response_error)

    data = body.get("data")
    if not isinstance(data, list) or len(data) == 0:
        return fail_image_result(output, "Provider returned no images")

    images: list[ImageContent] = []
    for item in data:
        b64_json = item.get("b64_json") if is_record(item) else None
        if not isinstance(b64_json, str) or len(b64_json) == 0:
            continue
        data_url = parse_data_url(b64_json)
        if data_url is not None:
            images.append(data_url)
            continue
        # OpenRouter omits `media_type` when it cannot determine the format; guessing one would mislabel the image.
        media_type = item.get("media_type")
        mime_type = media_type.strip() if isinstance(media_type, str) else ""
        if not mime_type:
            return fail_image_result(output, "Provider returned an image without a media type")
        images.append(ImageContent(mime_type=mime_type, data=b64_json))

    if len(images) == 0:
        return fail_image_result(output, "Provider returned no inline image data")
    output.output = images

    return output
