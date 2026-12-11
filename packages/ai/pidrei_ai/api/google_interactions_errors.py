"""Error responses of the Google AI Ultra plan endpoint (`:createPerUserQuota`), turned into messages for the user.

Port of pi's packages/ai/src/api/google-interactions-errors.ts.

The message is always Google's own text, plus a hint where that text does not say what to do (sign in again,
upgrade, switch model). Only 429s need a retry decision: a per-minute limit is retried, while the monthly allowance
(one pool shared by all plan models) or a model the plan does not include must fail at once. Other statuses are not
retried by the shared retry rules anyway.

Bodies come in three shapes: a JSON object, a JSON array of `google.rpc.Status` objects (401 and gateway 403s),
and an SSE `event: error` frame (some errors of streaming requests).
"""

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(slots=True, frozen=True)
class GoogleInteractionsError:
    """What the user sees, and whether the request fails at once instead of going through the shared retry rules."""

    message: str
    final: bool


@dataclass(slots=True, frozen=True)
class _Quota:
    allowance: bool
    limit: float | None = None


@dataclass(slots=True, frozen=True)
class _ErrorBody:
    message: str
    # `ErrorInfo.reason`, e.g. `ACCESS_TOKEN_SCOPE_INSUFFICIENT`.
    reason: str | None = None
    # The `QuotaFailure` violation: the allowance one when present, else the first.
    quota: _Quota | None = None


@dataclass(slots=True, frozen=True)
class _RateLimit:
    """Which kind of 429 a response is, following the classifier in Google's partner docs (errors-and-limits)."""

    kind: Literal["per-minute", "not-on-plan", "allowance"]
    # `explained`: Google's own text says the allowance is used up and what to do.
    explained: bool = False
    reset_seconds: float | None = None


UPGRADE_URL = "https://ai.dev/ultra"
GUIDE_URL = "https://ai.dev/connect"
SIGN_IN_AGAIN = "Run /login to sign in again."
# Google sends a short default Retry-After (such as 30 s) when it has no reset time; only longer values are a reset.
MIN_RESET_SECONDS = 300


def classify_google_interactions_error(
    *, status: int, headers: Mapping[str, str], body: str, model_id: str
) -> GoogleInteractionsError:
    """Classify a non-2xx response: Google's message plus a hint, and whether a 429 must not be retried.

    `headers` carries lowercased names (pi's `Headers` is case-insensitive).
    """
    error = _parse_error_body(body)

    def message(hint: str | None) -> str:
        # pi's `.filter(Boolean)`: an empty Google message and an absent hint are left out.
        return " ".join(part for part in (str(status), error.message, hint) if part)

    if status == 429:
        limit = _classify_rate_limit(error, headers)
        if limit.kind == "per-minute":
            return GoogleInteractionsError(message=message(None), final=False)
        if limit.kind == "not-on-plan":
            return GoogleInteractionsError(message=message(_not_on_plan(model_id)), final=True)
        resets_in = None if limit.reset_seconds is None else _format_duration(limit.reset_seconds)
        learn_more = f"Learn more: {GUIDE_URL}"
        # Google's text is kept as the explanation; we add only the reset time and the guide link it lacks.
        # No model switch or upgrade link: all plan models share the allowance (Google's branding rules).
        # Both Google's wording and "Monthly Google AI Ultra allowance reached" mark the message as not
        # retryable for pidrei's agent-level retry (utils/retry.py).
        if limit.explained:
            hint = " ".join(part for part in (resets_in and f"Resets in {resets_in}.", learn_more) if part)
        else:
            hint = (
                f"Monthly Google AI Ultra allowance reached{f' (resets in {resets_in})' if resets_in else ''}. "
                f"Use a Gemini API key until then. {learn_more}"
            )
        return GoogleInteractionsError(message=message(hint), final=True)
    return GoogleInteractionsError(message=message(_hint_for(status, error, model_id)), final=False)


# Google's allowance text, e.g. "You've reached your monthly Google AI Ultra allowance in third-party apps. ...".
_ALLOWANCE_MESSAGE = re.compile(r"reached (?:your monthly|today's) .*?(?:allowance|limit)", re.IGNORECASE)
# `[0-9]` where pi has `\d`: JavaScript's `\d` matches ASCII digits only, Python's any Unicode digit.
_SANITIZED_RATE_LIMIT = re.compile(
    r"rate limit exceeded(?: for model \S+)? \((?:limit: ([0-9]+) )?(?:tokens|requests|usage|allowance) per "
    r"(?:month|day)\)",
    re.IGNORECASE,
)


def _classify_rate_limit(error: _ErrorBody, headers: Mapping[str, str]) -> _RateLimit:
    # pi: `Number(headers.get("retry-after") ?? NaN)`; an empty header is 0 there, which counts as a wait.
    retry_after_header = headers.get("retry-after")
    retry_after = math.nan if retry_after_header is None else _js_number(retry_after_header)
    wait = retry_after if math.isfinite(retry_after) and retry_after >= 0 else None
    allowance_message = _ALLOWANCE_MESSAGE.search(error.message) is not None
    sanitized = _SANITIZED_RATE_LIMIT.search(error.message)
    # A tier-upgrade text with no retry time is Google's zero-limit answer for a model or feature outside the plan.
    upgrade_only = (
        "Please upgrade your tier" in error.message and "Please retry in" not in error.message and wait is None
    )
    quota_limit = error.quota.limit if error.quota is not None else None
    if (sanitized is not None and sanitized.group(1) == "0") or (
        not allowance_message and (quota_limit == 0 or upgrade_only)
    ):
        return _RateLimit(kind="not-on-plan")
    quota_allowance = error.quota is not None and error.quota.allowance
    if (
        allowance_message
        or sanitized is not None
        or quota_allowance
        or (wait is not None and wait >= MIN_RESET_SECONDS)
    ):
        return _RateLimit(
            kind="allowance",
            explained=allowance_message,
            reset_seconds=wait if wait is not None and wait >= MIN_RESET_SECONDS else None,
        )
    return _RateLimit(kind="per-minute")


_NOT_SUPPORTED_FOR_PLAN = re.compile(
    r"not supported for per-user quota|(?:isn't|aren't) supported for this request", re.IGNORECASE
)
_INSUFFICIENT_SCOPES = re.compile(r"insufficient authentication scopes", re.IGNORECASE)
_CLIENT_NOT_AUTHORIZED = re.compile(r"oauth client is not authorized", re.IGNORECASE)


def _hint_for(status: int, error: _ErrorBody, model_id: str) -> str | None:
    if status == 400 and _NOT_SUPPORTED_FOR_PLAN.search(error.message):
        return _not_on_plan(model_id)
    if status == 401:
        return SIGN_IN_AGAIN
    # Flat error bodies carry no `ErrorInfo`, so Google's classifier also matches the message.
    if status == 403 and (
        error.reason == "ACCESS_TOKEN_SCOPE_INSUFFICIENT" or _INSUFFICIENT_SCOPES.search(error.message)
    ):
        return SIGN_IN_AGAIN
    # Our project's API is disabled or the client is blocked (the kill switch); the user cannot fix that.
    if status == 403 and (error.reason == "SERVICE_DISABLED" or _CLIENT_NOT_AUTHORIZED.search(error.message)):
        return "The Google AI Ultra plan is currently unavailable in PiDrei."
    if status in (402, 403):
        return (
            "Your Google account does not have an eligible Google AI Ultra plan. "
            f"Upgrade at {UPGRADE_URL}, or use a Gemini API key."
        )
    return None


# "is not available on the Google AI Ultra plan" marks the message as not retryable for pidrei's agent-level retry.
def _not_on_plan(model_id: str) -> str:
    return f"{model_id} is not available on the Google AI Ultra plan. Choose another model."


def _format_duration(seconds: float) -> str:
    """The duration as "12d 4h", "5h 18m" or "7m" for a number of seconds, rounded up to whole minutes."""
    total_minutes = math.ceil(seconds / 60)
    days = total_minutes // 1440
    hours = (total_minutes % 1440) // 60
    minutes = total_minutes % 60
    if days > 0:
        return f"{days}d {hours}h"
    return f"{hours}h {minutes}m" if hours > 0 else f"{minutes}m"


_ALLOWANCE_QUOTA_ID = re.compile(r"Month|Per30Days|Week|PerDay")


def _is_allowance(violation: Any) -> bool:
    quota_id = violation.get("quotaId") if isinstance(violation, dict) else None
    return isinstance(quota_id, str) and _ALLOWANCE_QUOTA_ID.search(quota_id) is not None


def _detail_of_type(details: list[Any], type_suffix: str) -> dict[str, Any] | None:
    # pi: `details.find((d) => String(d["@type"]).endsWith(...))`; an entry that is not an object, or whose
    # `@type` is not a string, is no match.
    for detail in details:
        if isinstance(detail, dict):
            detail_type = detail.get("@type")
            if isinstance(detail_type, str) and detail_type.endswith(type_suffix):
                return detail
    return None


def _parse_error_body(body: str) -> _ErrorBody:
    """Read message, `ErrorInfo.reason` and the quota violation from any of the three body shapes; falls back to
    the raw text."""
    trimmed = body.strip()
    if re.match(r"^[\[{]", trimmed):
        payload: str | None = trimmed
    else:
        data_line = next((line for line in trimmed.split("\n") if line.startswith("data:")), None)
        payload = data_line[5:].strip() if data_line is not None else None
    try:
        parsed = json.loads(payload if payload is not None else "")
    except ValueError:
        return _ErrorBody(message=trimmed)
    # Wire input: the body shape is not guaranteed.
    first = (parsed[0] if parsed else None) if isinstance(parsed, list) else parsed
    error = first.get("error") if isinstance(first, dict) else None
    if not isinstance(error, dict) or not isinstance(error.get("message"), str):
        return _ErrorBody(message=trimmed)
    details = error.get("details") if isinstance(error.get("details"), list) else []
    error_info = _detail_of_type(details, "google.rpc.ErrorInfo")
    reason = error_info.get("reason") if error_info is not None else None
    quota_failure = _detail_of_type(details, "google.rpc.QuotaFailure")
    violations = quota_failure.get("violations") if quota_failure is not None else None
    violation_list = violations if isinstance(violations, list) else []
    violation = next((entry for entry in violation_list if _is_allowance(entry)), None)
    if violation is None and violation_list:
        violation = violation_list[0]
    # A violation that is not an object carries neither an allowance quota id nor a limit, which classifies as no
    # violation at all.
    quota = (
        _Quota(allowance=_is_allowance(violation), limit=_quota_limit(violation.get("quotaValue")))
        if isinstance(violation, dict)
        else None
    )
    return _ErrorBody(message=error["message"], reason=reason if isinstance(reason, str) else None, quota=quota)


def _quota_limit(value: Any) -> float | None:
    """The violation's limit when it is a finite number (pi: `Number(value)` then `Number.isFinite`)."""
    # `quotaValue` is an int64, which JSON carries as a string.
    if isinstance(value, str) and value.strip():
        number = _js_number(value)
    elif isinstance(value, int | float) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            # A JSON integer too large for a double, which JavaScript reads as Infinity.
            return None
    else:
        return None
    return number if math.isfinite(number) else None


_JS_DECIMAL = re.compile(r"[+-]?(?:Infinity|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)")
_JS_RADIX = re.compile(r"0[xX][0-9a-fA-F]+|0[oO][0-7]+|0[bB][01]+")


def _js_number(text: str) -> float:
    """JavaScript's `Number(text)` for a string: blank is 0, hex/octal/binary literals count, and Python-only forms
    (`1_000`, `inf`, `nan`) are NaN."""
    trimmed = text.strip()
    if not trimmed:
        return 0.0
    if _JS_RADIX.fullmatch(trimmed):
        try:
            return float(int(trimmed, 0))
        except OverflowError:
            return math.inf
    if _JS_DECIMAL.fullmatch(trimmed):
        return float(trimmed.replace("Infinity", "inf"))
    return math.nan
