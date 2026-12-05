"""Port of pi's OpenRouter chat images adapter (packages/ai/src/api/openrouter-chat-images.ts).

Image generation over OpenRouter's chat completions endpoint, with
`modalities: ["image", "text"]`. The one POST goes through
`json_request.post_json_request`, as pi's goes through `postJsonRequest`.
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
from pidrei_ai.types import AssistantImages, ImageModel, ImagesContext, ImagesOptions, TextContent
from pidrei_ai.utils.error_body import format_provider_error, normalize_provider_error
from pidrei_ai.utils.openrouter_finish_reason import read_openrouter_native_finish_reason
from pidrei_ai.utils.sanitize_unicode import sanitize_surrogates
from pidrei_utils import clock


async def generate_images(
    model: ImageModel, context: ImagesContext, options: ImagesOptions | None = None
) -> AssistantImages:
    """Image generation over OpenRouter's chat completions endpoint."""
    output = AssistantImages(
        api=model.api,
        provider=model.provider,
        model=model.id,
        output=[],
        stop_reason="stop",
        timestamp=clock.now_ms(),
    )

    try:
        url = f"{model.base_url.rstrip('/')}/chat/completions"
        params = build_chat_params(model, context, options)
        # Image generation is billed per completed image, so default to no automatic retries.
        max_retries = options.max_retries if options is not None and options.max_retries is not None else 0
        body = await post_json_request(
            "OpenRouter Images",
            url,
            model,
            params,
            replace(options, max_retries=max_retries) if options is not None else ImagesOptions(max_retries=0),
        )
        return parse_chat_response(body, model, output)
    except Exception as error:
        cancelled = options is not None and options.cancel is not None and options.cancel.cancelled
        output.stop_reason = "aborted" if cancelled else "error"
        output.error_message = format_provider_error(normalize_provider_error(error))
        return output


def build_chat_params(
    model: ImageModel, context: ImagesContext, options: ImagesOptions | None = None
) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    for item in context.input:
        if item.type == "text":
            content.append({"type": "text", "text": sanitize_surrogates(item.text)})
        else:
            content.append({"type": "image_url", "image_url": {"url": f"data:{item.mime_type};base64,{item.data}"}})

    # pi's truthiness: an empty string is not sent.
    image_config: dict[str, str] = {}
    if options is not None and options.aspect_ratio:
        image_config["aspect_ratio"] = options.aspect_ratio
    if options is not None and options.size:
        image_config["image_size"] = options.size

    params: dict[str, Any] = {
        "model": model.id,
        "messages": [{"role": "user", "content": content}],
        "stream": False,
        "modalities": ["image", "text"] if "text" in model.output else ["image"],
    }
    if image_config:
        params["image_config"] = image_config
    return params


def parse_chat_response(body: Any, model: ImageModel, output: AssistantImages) -> AssistantImages:
    if not is_record(body):
        return fail_image_result(output, "Provider returned an unexpected response")

    response_id = body.get("id")
    if isinstance(response_id, str) and len(response_id) > 0:
        output.response_id = response_id
    usage = parse_openrouter_image_usage(body.get("usage"), model)
    if usage is not None:
        output.usage = usage

    choices = body.get("choices")
    choice = choices[0] if isinstance(choices, list) and len(choices) > 0 and is_record(choices[0]) else None
    if choice is None:
        error_message = parse_openrouter_error(body.get("error"))
        return fail_image_result(output, error_message if error_message is not None else "Provider returned no choices")

    choice_error = parse_openrouter_error(choice.get("error"))
    if choice_error is None:
        choice_error = parse_openrouter_error(body.get("error"))
    if choice_error:
        return fail_image_result(output, choice_error)

    finish_reason = choice.get("finish_reason") if isinstance(choice.get("finish_reason"), str) else None
    # pi's truthiness: a missing, null or empty finish_reason is not an error.
    if finish_reason and finish_reason != "stop" and finish_reason != "end":
        native_reason = read_openrouter_native_finish_reason(choice)
        return fail_image_result(
            output,
            f"Provider finish_reason: {finish_reason} (native_finish_reason: {native_reason})"
            if native_reason and native_reason != finish_reason
            else f"Provider finish_reason: {finish_reason}",
        )

    message = choice.get("message") if is_record(choice.get("message")) else None
    content = message.get("content") if message is not None else None
    if isinstance(content, str) and len(content) > 0:
        output.output.append(TextContent(text=content))

    images = message.get("images") if message is not None else None
    if isinstance(images, list):
        for image in images:
            if not is_record(image):
                continue
            raw_url = image.get("image_url")
            image_url = (
                raw_url
                if isinstance(raw_url, str)
                else raw_url.get("url")
                if is_record(raw_url) and isinstance(raw_url.get("url"), str)
                else None
            )
            # pi's `!imageUrl`: an empty URL is skipped too.
            if not image_url:
                continue
            parsed = parse_data_url(image_url)
            if parsed is not None:
                output.output.append(parsed)

    return output
