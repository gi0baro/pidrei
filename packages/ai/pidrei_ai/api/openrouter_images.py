"""Port of pi's OpenRouter images adapter (packages/ai/src/api/openrouter-images.ts).

pi uses the `openai` SDK's chat-completions client against OpenRouter's base URL
with `modalities: ["image", "text"]`. Here the one POST goes over the punkreq
seam directly — there is no streaming and no SDK surface worth mirroring beyond
the request itself.
"""

import json
import re
from typing import Any

from pidrei_ai.builders import UsageBuilder
from pidrei_ai.registry import calculate_cost
from pidrei_ai.types import (
    AssistantImages,
    ClientIdentity,
    ImageContent,
    ImageModel,
    ImagesContext,
    ImagesOptions,
    ProviderHeaders,
    ProviderResponse,
    TextContent,
    Usage,
)
from pidrei_ai.utils.callbacks import maybe_call
from pidrei_ai.utils.error_body import format_provider_error, normalize_provider_error
from pidrei_ai.utils.headers import provider_headers_to_record
from pidrei_ai.utils.identity import get_identity_headers
from pidrei_ai.utils.openrouter_cost import apply_openrouter_reported_cost
from pidrei_ai.utils.openrouter_finish_reason import read_openrouter_native_finish_reason
from pidrei_ai.utils.provider_retry import retry_provider_request
from pidrei_ai.utils.sanitize_unicode import sanitize_surrogates
from pidrei_ai.utils.schema.checks import js_string
from pidrei_http import http
from pidrei_utils import clock
from pidrei_utils.cancel import CancelToken, run_cancellable


_DATA_URL = re.compile(r"^data:([^;]+);base64,(.+)$", re.DOTALL)


class OpenRouterImagesError(Exception):
    """Non-2xx response; carries status/headers for the SDK-mirror retry policy, as the SDK's `APIError` does."""

    def __init__(self, status: int, headers: dict[str, str], message: str, body: str | None = None):
        super().__init__(message)
        self.status = status
        self.headers = headers
        self.body = body


class _OpenRouterImagesClient:
    """The `openai` SDK's `chat.completions.create`, for this one non-streaming call."""

    def __init__(self, base_url: str, headers: dict[str, str], env=None, fetch: http.FetchFunction | None = None):
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._headers = headers
        self._env = env
        # pi hands `options.fetch` to the SDK client; every attempt goes through it.
        self._fetch = fetch if fetch is not None else http.default_fetch

    async def create(
        self, params: dict[str, Any], *, timeout_ms: float | None = None, cancel: CancelToken | None = None
    ):
        # pi's SDK client rejects on an already-aborted signal before sending, and
        # aborts an in-flight request: `run_cancellable` does both (the caller's
        # `retry_provider_request` turns the reason into "Request aborted").
        async def _send() -> tuple[Any, str]:
            request = http.build_request(
                "POST", self._url, json=params, headers=self._headers, timeout=http.request_timeout(timeout_ms)
            )
            response = await self._fetch(request, env=self._env)
            try:
                body = await response.read()
            except BaseException:
                http.abandon_response(response)
                raise
            return response, body.decode("utf-8", "replace")

        response, body = await run_cancellable(_send(), cancel)
        if not 200 <= response.status_code < 300:
            raise OpenRouterImagesError(
                response.status_code, dict(response.headers), f"{response.status_code} {body}", body=body
            )
        return json.loads(body), ProviderResponse(status=response.status_code, headers=dict(response.headers))


def _format_openrouter_error(error: Any) -> str | None:
    """OpenRouter's `{message?, code?}` error object of a response or one of its choices."""
    # pi reads `.message`/`.code` off any truthy value; only a dict can carry them.
    if not isinstance(error, dict):
        return None
    message = error.get("message")
    if isinstance(message, str) and len(message.strip()) > 0:
        return message.strip()
    code = error.get("code")
    if code is not None and len(js_string(code).strip()) > 0:
        return f"Provider error ({js_string(code).strip()})"
    return None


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
        api_key = options.api_key if options else None
        if not api_key:
            raise RuntimeError(f"No API key for provider: {model.provider}")
        client = create_client(
            model,
            api_key,
            options.headers if options else None,
            options.env if options else None,
            options.fetch if options else None,
            options.identity if options else None,
        )
        params = build_params(model, context, options)
        next_params = await maybe_call(options.on_payload if options else None, params, model)
        if next_params is not None:
            params = next_params

        async def _request():
            return await client.create(
                params,
                timeout_ms=options.timeout_ms if options else None,
                cancel=options.cancel if options else None,
            )

        response, raw_response = await retry_provider_request(
            _request,
            max_retries=(options.max_retries if options and options.max_retries is not None else 0),
            max_retry_delay_ms=options.max_retry_delay_ms if options else None,
            cancel=options.cancel if options else None,
            on_error_response=lambda error_response: maybe_call(
                options.on_response if options else None, error_response, model
            ),
        )
        await maybe_call(options.on_response if options else None, raw_response, model)

        output.response_id = response.get("id")
        if response.get("usage"):
            output.usage = parse_usage(response["usage"], model)

        choices = response.get("choices") or []
        choice = choices[0] if choices else None
        if choice is None:
            output.stop_reason = "error"
            error_message = _format_openrouter_error(response.get("error"))
            output.error_message = error_message if error_message is not None else "Provider returned no choices"
            return output

        choice_error = _format_openrouter_error(choice.get("error"))
        if choice_error is None:
            choice_error = _format_openrouter_error(response.get("error"))
        if choice_error:
            output.stop_reason = "error"
            output.error_message = choice_error
            return output

        finish_reason = choice.get("finish_reason")
        # pi's truthiness: a missing, null or empty finish_reason is not an error.
        if finish_reason and finish_reason != "stop" and finish_reason != "end":
            output.stop_reason = "error"
            native_reason = read_openrouter_native_finish_reason(choice)
            output.error_message = (
                f"Provider finish_reason: {finish_reason} (native_finish_reason: {native_reason})"
                if native_reason and native_reason != finish_reason
                else f"Provider finish_reason: {finish_reason}"
            )
            return output

        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, str) and content:
            output.output.append(TextContent(text=content))

        for image in message.get("images") or []:
            raw_url = image.get("image_url")
            image_url = raw_url if isinstance(raw_url, str) else (raw_url or {}).get("url")
            if not image_url or not image_url.startswith("data:"):
                continue
            match = _DATA_URL.match(image_url)
            if not match:
                continue
            output.output.append(ImageContent(mime_type=match.group(1), data=match.group(2)))

        return output
    except Exception as error:
        cancelled = options is not None and options.cancel is not None and options.cancel.cancelled
        output.stop_reason = "aborted" if cancelled else "error"
        output.error_message = format_provider_error(normalize_provider_error(error))
        return output


def create_client(
    model: ImageModel,
    api_key: str,
    options_headers: ProviderHeaders | None = None,
    env=None,
    fetch: http.FetchFunction | None = None,
    identity: ClientIdentity | None = None,
) -> _OpenRouterImagesClient:
    headers = provider_headers_to_record(get_identity_headers(model, identity), model.headers, options_headers) or {}
    headers["authorization"] = f"Bearer {api_key}"
    return _OpenRouterImagesClient(model.base_url, headers, env, fetch=fetch)


def build_params(model: ImageModel, context: ImagesContext, options: ImagesOptions | None = None) -> dict[str, Any]:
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


def parse_usage(raw_usage: dict[str, Any], model: ImageModel) -> Usage:
    prompt_tokens = raw_usage.get("prompt_tokens") or 0
    details = raw_usage.get("prompt_tokens_details") or {}
    reported_cached_tokens = details.get("cached_tokens") or 0
    cache_write_tokens = details.get("cache_write_tokens") or 0
    cache_read_tokens = (
        max(0, reported_cached_tokens - cache_write_tokens) if cache_write_tokens > 0 else reported_cached_tokens
    )
    input_tokens = max(0, prompt_tokens - cache_read_tokens - cache_write_tokens)
    output_tokens = raw_usage.get("completion_tokens") or 0
    completion_details = raw_usage.get("completion_tokens_details") or {}
    image_tokens = completion_details.get("image_tokens")
    # pi's `typeof === "number"`: a bool is not a number there.
    has_image_tokens = isinstance(image_tokens, int | float) and not isinstance(image_tokens, bool)
    usage = UsageBuilder(
        input=input_tokens,
        output=output_tokens,
        cache_read=cache_read_tokens,
        cache_write=cache_write_tokens,
        # completion_tokens already includes reasoning_tokens.
        reasoning=completion_details.get("reasoning_tokens") or 0,
        # None, not 0, when OpenRouter omits the split: 0 would claim no image tokens.
        image_output=image_tokens if has_image_tokens else None,
        total_tokens=input_tokens + output_tokens + cache_read_tokens + cache_write_tokens,
    )
    # Producer-side pricing on the builder, then frozen (recipe `freeze-at-seam`).
    calculate_cost(model, usage)
    apply_openrouter_reported_cost(usage, raw_usage)
    return usage.freeze()
