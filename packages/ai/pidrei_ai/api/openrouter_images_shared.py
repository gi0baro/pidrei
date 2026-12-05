"""Port of pi's shared OpenRouter image helpers (packages/ai/src/api/openrouter-images-shared.ts).

Used by both image adapters: `openrouter_chat_images` (chat completions) and
`openrouter_images` (`POST /images`).
"""

import math
import re
from typing import Any

from pidrei_ai.api.json_request import is_record
from pidrei_ai.builders import UsageBuilder
from pidrei_ai.registry import calculate_cost
from pidrei_ai.types import AssistantImages, ImageContent, ImageModel, Usage
from pidrei_ai.utils.openrouter_cost import apply_openrouter_reported_cost
from pidrei_ai.utils.schema.checks import js_string


# pi's `/^data:([^;]+);base64,(.+)$/`, matched whole: without the `s` flag a JS
# `.` matches no line terminator, and its `$` does not match before a final one.
_DATA_URL = re.compile(r"data:([^;]+);base64,([^\n\r\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}]+)")


def _is_number(value: Any) -> bool:
    # pi's `typeof value === "number"`: a bool is not a number there.
    return isinstance(value, int | float) and not isinstance(value, bool)


def fail_image_result(output: AssistantImages, message: str) -> AssistantImages:
    output.stop_reason = "error"
    output.error_message = message
    return output


def finite_non_negative(value: Any) -> float:
    return value if _is_number(value) and math.isfinite(value) and value >= 0 else 0


def parse_openrouter_error(value: Any) -> str | None:
    """OpenRouter's `{message?, code?}` error object of a response or one of its choices."""
    if not is_record(value):
        return None
    message = value.get("message")
    if isinstance(message, str) and len(message.strip()) > 0:
        return message.strip()
    code = value.get("code")
    if (isinstance(code, str) or _is_number(code)) and len(js_string(code).strip()) > 0:
        return f"Provider error ({js_string(code).strip()})"
    return None


def parse_data_url(value: str) -> ImageContent | None:
    matches = _DATA_URL.fullmatch(value)
    if not matches:
        return None
    return ImageContent(mime_type=matches.group(1), data=matches.group(2))


def parse_openrouter_image_usage(
    value: Any, model: ImageModel, *, allow_direct_cost_without_byok: bool = False
) -> Usage | None:
    if not is_record(value):
        return None
    prompt_tokens = finite_non_negative(value.get("prompt_tokens"))
    prompt_details = value.get("prompt_tokens_details") if is_record(value.get("prompt_tokens_details")) else {}
    reported_cached_tokens = finite_non_negative(prompt_details.get("cached_tokens"))
    cache_write_tokens = finite_non_negative(prompt_details.get("cache_write_tokens"))
    cache_read_tokens = (
        max(0, reported_cached_tokens - cache_write_tokens) if cache_write_tokens > 0 else reported_cached_tokens
    )
    input_tokens = max(0, prompt_tokens - cache_read_tokens - cache_write_tokens)
    output_tokens = finite_non_negative(value.get("completion_tokens"))
    completion_details = (
        value.get("completion_tokens_details") if is_record(value.get("completion_tokens_details")) else {}
    )
    reported_image_tokens = completion_details.get("image_tokens")
    usage = UsageBuilder(
        input=input_tokens,
        output=output_tokens,
        cache_read=cache_read_tokens,
        cache_write=cache_write_tokens,
        # completion_tokens already includes reasoning_tokens.
        reasoning=finite_non_negative(completion_details.get("reasoning_tokens")),
        # None, not 0, when OpenRouter omits the split: 0 would claim no image tokens.
        image_output=(
            reported_image_tokens
            if _is_number(reported_image_tokens) and math.isfinite(reported_image_tokens) and reported_image_tokens >= 0
            else None
        ),
        total_tokens=max(
            input_tokens + output_tokens + cache_read_tokens + cache_write_tokens,
            finite_non_negative(value.get("total_tokens")),
        ),
    )
    # Producer-side pricing on the builder, then frozen (recipe `freeze-at-seam`).
    calculate_cost(model, usage)
    cost = value.get("cost")
    if isinstance(value.get("is_byok"), bool):
        apply_openrouter_reported_cost(usage, value)
    elif allow_direct_cost_without_byok and _is_number(cost) and math.isfinite(cost) and cost >= 0:
        # POST /api/v1/images may report `usage.cost` directly without `is_byok`.
        usage.cost.total = cost
        usage.cost.total_from_provider = True
    return usage.freeze()
