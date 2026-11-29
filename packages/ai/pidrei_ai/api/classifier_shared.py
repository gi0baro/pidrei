"""Port of pi's shared classifier HTTP code (packages/ai/src/api/classifier-shared.ts).

The request itself is `json_request.post_json_request`, which pi moved out of
here so other JSON APIs share it.
"""

import math
from collections.abc import Awaitable, Sequence
from typing import Any

from pidrei_ai.api.json_request import JsonHttpError, is_record, post_json_request
from pidrei_ai.builders import UsageBuilder
from pidrei_ai.registry import calculate_cost
from pidrei_ai.types import ClassifierModel, ClassifierOptions


# An HTTP failure in the shape `retry_provider_request` and `normalize_provider_error` understand.
ClassifierHttpError = JsonHttpError


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def required_number(label: str, value: Any, field: str) -> float:
    if not _is_number(value):
        raise RuntimeError(f"{label} returned an invalid {field}")
    return value


def post_classifier_request(
    label: str,
    url: str,
    model: ClassifierModel,
    body: Any,
    options: ClassifierOptions | None,
    no_retry_statuses: Sequence[int] | None = None,
) -> Awaitable[Any]:
    """Posts one JSON classifier request with bearer auth, `on_payload`/`on_response`
    hooks, a fresh timeout per attempt, and provider retries. Returns the parsed
    response body; raises on failure. `no_retry_statuses` lists HTTP statuses
    that fail at once although they are normally retried."""
    return post_json_request(label, url, model, body, options, no_retry_statuses)


def _token_count(value: Any) -> float:
    return value if _is_number(value) and value > 0 else 0


def parse_classifier_usage(value: Any, model: ClassifierModel) -> UsageBuilder | None:
    """Usage from a `{input_tokens, output_tokens}` object, priced from the model
    catalog like chat usage. A missing or malformed usage object leaves the
    result without usage instead of failing it.
    `input_tokens_details.cached_tokens` and `cache_write_tokens` are included
    in `input_tokens`, as in the Responses API, so they are split out of
    `input`.

    Returns the builder, which the caller freezes once it has applied any
    provider-reported cost (recipe `freeze-at-seam`)."""
    if not is_record(value) or ("input_tokens" not in value and "output_tokens" not in value):
        return None
    total_input = _token_count(value.get("input_tokens"))
    output = _token_count(value.get("output_tokens"))
    raw_details = value.get("input_tokens_details")
    details = raw_details if is_record(raw_details) else {}
    cache_read = min(_token_count(details.get("cached_tokens")), total_input)
    cache_write = min(_token_count(details.get("cache_write_tokens")), total_input - cache_read)
    usage = UsageBuilder(
        input=total_input - cache_read - cache_write,
        output=output,
        cache_read=cache_read,
        cache_write=cache_write,
        total_tokens=total_input + output,
    )
    calculate_cost(model, usage)
    return usage
