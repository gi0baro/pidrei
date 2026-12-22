"""Port of pi's assistant-turn retry policy (packages/ai/src/utils/retry.ts).

Classifies failed assistant messages as transient (retryable) vs deterministic
(quota/billing — fail fast) via pi's accumulated error-string patterns, and
runs whole-turn retries with exponential backoff. The backoff sleep is
interruptible; aborts during backoff are normalized to an aborted
`AssistantMessage` so callers never care when cancellation happened.
"""

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any

from tonio.colored import time as tonio_time

from pidrei_ai.types import AssistantMessage
from pidrei_ai.utils.callbacks import maybe_call
from pidrei_ai.utils.diagnostics import NETWORK_ERROR_DIAGNOSTIC
from pidrei_utils.cancel import CancelToken


def _build_provider_error_pattern(patterns: list[str]) -> re.Pattern[str]:
    return re.compile("|".join(patterns), re.IGNORECASE)


_NON_RETRYABLE_PROVIDER_LIMIT_ERROR_PATTERN = _build_provider_error_pattern(
    [
        # OpenCode Go/free-tier limits returned as 429 JSON error types: these are
        # subscription/account limits, not transient throttles.
        "GoUsageLimitError",
        "FreeUsageLimitError",
        # OpenCode Go subscription-limit text.
        "Monthly usage limit reached",
        "available balance",
        # Generic quota/budget/billing exhaustion.
        "insufficient_quota",
        "out of budget",
        "quota exceeded",
        "billing",
        # Sign in with ChatGPT: the subscription's shared usage limit, which resets
        # after hours rather than seconds.
        "subscription_sharing_usage_limit_exceeded",
        # Sign in with ChatGPT on a ChatGPT Business plan: a usage limit set by the
        # workspace admin. Only the admin can raise it.
        "subscription_sharing_workplace_individual_usage_limit_exceeded",
        # Zhipu/Z.ai (open.bigmodel.cn) error code 1308: the plan's usage limit is
        # reached, sent as HTTP 429. It resets after hours, not seconds (#11537).
        r'"code"\s*:\s*"?1308(?![0-9])',
        # Google AI Ultra plan: the monthly allowance shared by all plan models, and a model the plan does not
        # include (a 429 with a limit of zero). The first is Google's own allowance text; the others are hints
        # api/google_interactions_errors.py adds to Google's text, which may read "429 ... rate limit exceeded".
        "reached (?:your monthly|today's) .*?(?:allowance|limit)",
        "Monthly Google AI Ultra allowance reached",
        "is not available on the Google AI Ultra plan",
    ]
)

_RETRYABLE_PROVIDER_ERROR_PATTERN = _build_provider_error_pattern(
    [
        # Generic provider load, HTTP status, and server-side transient failures.
        "overloaded",
        "server_busy",
        "servers are currently busy",
        "currently experiencing high demand",
        "model is at capacity",
        # A request that waited too long in the provider's queue, e.g. sference's "waited 73.4s in
        # queue, reaching this model's admission ceiling of 60s; retry after the hinted delay".
        "admission ceiling",
        "rate.?limit",
        "too many requests",
        # formatBedrockError uses this prefix for ThrottlingException.
        "^throttling error:",
        # OpenAI 429 `slow_down` (Codex) and Alibaba Qwen throttle wording (#12240, #2952).
        "rate increased too quickly",
        # Status codes must not be part of a longer word or number, e.g. a request id or byte count (#11057).
        # 520, 524 and 525 are Cloudflare's: an unknown error, a timeout, and a failed TLS
        # handshake between Cloudflare and the provider's origin, usually while it restarts.
        "(?<![a-z0-9])(?:429|500|502|503|504|520|524|525)(?![a-z0-9])",
        # Also matches "The service is temporarily unavailable" (#10965).
        "service.?(?:is.?)?(?:temporarily.?)?unavailable",
        # Gateway wording such as "The provider is temporarily unavailable. Retry shortly." (#12227).
        # "temporarily" is required: a plain "provider unavailable" is often a lasting routing error.
        "provider.?(?:is.?)?temporarily.?unavailable",
        "server.?error",
        "internal.?error",
        # Wrapper/provider text for transient upstream failures, including OpenRouter
        # "Provider returned error" responses (#2264) and gateway wording such as
        # "The upstream provider returned an error" (#10842).
        "provider.?returned.?(?:an.?)?error",
        # Anthropic's internal error, which it sends as HTTP 500 before streaming and as an event
        # without a status once the stream has started, e.g. {"type":"error","error":{"type":
        # "api_error","message":"Unable to complete this request right now. Please try again."}}.
        # Gateways that copy Anthropic's format use it for their own upstream failures as well.
        r'"type"\s*:\s*"api_error"',
        "exceeded request buffer limit while retrying upstream",
        # Gateway failure relaying the upstream response stream, sent as an OpenAI
        # Responses `response.failed` event without an error code (#10920).
        "unable to forward upstream",
        # Other gateway upstream failures relayed as `response.failed` error codes (#10920).
        "upstream.?request.?failed",
        "upstream_stream_read_error",
        "stream was interrupted",
        "http/?2 stream failed",
        # e.g. "upstream_error: upstream SSE stream failed" (#12605).
        "upstream.?sse.?stream.?failed",
        # Network, proxy, and transport failures.
        "network.?error",
        "connection.?error",
        "connection.?refused",
        "connection.?lost",
        # A gateway's mid-stream drop, e.g. "Connection closed." (#12064).
        "connection.?closed",
        "other side closed",
        "fetch failed",
        # node-fetch system errors, e.g. the Google ADC OAuth token refresh used by
        # google-vertex. The reason is often empty (#10996).
        r"request to \S+ failed, reason:",
        "getaddrinfo",
        # Bare Node socket error codes, e.g. "read ECONNRESET", "write EPIPE", or
        # "connect ETIMEDOUT 1.2.3.4:443" when a transport reports only the code (#12128).
        # The codes must not be part of a longer identifier.
        "(?<![a-z0-9_])(?:ECONNRESET|ECONNABORTED|ECONNREFUSED|ETIMEDOUT|EPIPE)(?![a-z0-9_])",
        "connection reset by peer",
        "ENOTFOUND",
        "EAI_AGAIN",
        "upstream.?connect",
        "reset before headers",
        "socket hang up",
        "socket connection was closed",
        "timed? out",
        "timeout",
        "terminated",
        # Claude 5.6 and later output that never matched a strict schema. The request is valid and a new
        # attempt can succeed; Anthropic's adapter also sends the session's preferred strict tools non-strict.
        "schema_enforcement_failed",
        # WebSocket transports can report close/error text instead of HTTP text.
        "websocket.?closed",
        "websocket.?error",
        # Codex 60-minute WebSocket lifetime limit, as code `websocket_connection_limit_reached` or as
        # text "Responses websocket connection limit reached". A retry opens a fresh connection (#12124).
        "websocket.?connection.?limit.?reached",
        # Premature stream endings from SDKs and transports.
        "ended without",
        "stream ended before message_stop",
        "stream ended before a terminal response event",
        "http2 request did not get a response",
        # An OpenAI-compatible stream that ended with `finish_reason: "error"`, which OpenRouter
        # sends when its provider fails mid-stream; see `mapStopReason` in openai-completions.ts.
        "provider finish_reason: error",
        # Mistral's `finish_reason: "error"` for a transient server failure; see `mapChatStopReason`
        # in mistral-conversations.ts (#10487).
        "provider stopped with: error",
        # Gemini's transient `MALFORMED_RESPONSE` stop on native google-generative-ai and google-vertex
        # adapters (#12622).
        "provider stopped with: malformed_response",
        # OpenRouter: "Provider returned an empty response", and its wrapper for a provider that
        # gave up, e.g. "Upstream error from Relace: The model stopped before completing the response."
        "returned an empty response",
        "stopped before completing the response",
        # Codex CLI mid-stream disconnect, relayed by proxies that wrap the Codex CLI,
        # e.g. "stream disconnected before completion: stream closed before response.completed" (#11057).
        "stream disconnected before completion",
        # Magpie gateway relaying a dropped upstream Anthropic stream, e.g.
        # "Claude Code's stream from Anthropic was cut short after the reply had begun" (#11879).
        "cut short after the reply had begun",
        # Gateway mid-stream failures relayed as SSE `event: error` frames without a
        # status code, e.g. "The provider ended the response before it was complete." (#12227).
        "ended the response before it was complete",
        "connection to the provider was reset",
        "reported a failure while generating the response",
        # Node ERR_HTTP2_STREAM_CANCEL: the HTTP/2 session died before the request was
        # sent, e.g. after the Bedrock SDK's 5-minute session timeout (#10379).
        "pending stream has been canceled",
        # Provider-requested retry delay cap failures flow through the outer
        # policy so callers can surface/abort the backoff.
        "retry delay",
        # Explicit retry guidance emitted mid-stream.
        "you can retry your request",
        "try your request again",
        "please retry your request",
        # recursive: "Unable to process request. Repeat the request later."
        "repeat the request later",
        # gRPC based providers (e.g. NVIDIA NIM)
        "ResourceExhausted",
        # Sign in with ChatGPT: usage or user data temporarily unavailable. Usage
        # failures can arrive mid-stream without an HTTP 503 in the message.
        "subscription_sharing_usage_unavailable",
        "subscription_sharing_user_unavailable",
    ]
)


@dataclass(slots=True)
class RetryPolicy:
    """Bounded attempts with exponential backoff (`base_delay_ms * 2^(attempt-1)`).

    `max_agent_delay_ms` caps each computed delay and defaults to 60 seconds.
    """

    enabled: bool
    # Max retry attempts (0 = no retries). The initial call never counts as a retry.
    max_retries: int
    # Base delay in ms; per-attempt delay is `base_delay_ms * 2^(attempt-1)` before jitter.
    base_delay_ms: float
    # Optional cap for agent-level retry delays in ms. Defaults to 60 seconds.
    max_agent_delay_ms: float | None = None


DEFAULT_MAX_AGENT_RETRY_DELAY_MS = 60_000


def retry_delay_ms(policy: RetryPolicy, attempt: int) -> float:
    cap = policy.max_agent_delay_ms if policy.max_agent_delay_ms is not None else DEFAULT_MAX_AGENT_RETRY_DELAY_MS
    try:
        delay = policy.base_delay_ms * 2 ** max(0, attempt - 1)
    except OverflowError:  # pi's Number.isSafeInteger guard: an unrepresentable delay is capped
        return cap
    return min(delay, cap)


@dataclass(slots=True)
class RetryCallbacks:
    """Optional callbacks emitted by `retry_assistant_call` around each retry.

    Awaitable-returning by contract (async-only callback policy).
    """

    # Before the backoff sleep of each retry attempt (1-indexed):
    # (attempt, max_attempts, delay_ms, error_message)
    on_retry_scheduled: Callable[[int, int, float, str], Awaitable[Any]] | None = None
    # After the backoff sleep, immediately before the retried call starts.
    on_retry_attempt_start: Callable[[], Awaitable[Any]] | None = None
    # Once when the loop ends: (success, attempt, final_error?)
    on_retry_finished: Callable[..., Awaitable[Any]] | None = None


class _RetrySleepAbort(Exception):
    pass


async def _sleep(ms: float, cancel: CancelToken | None) -> None:
    seconds = ms / 1000
    if cancel is None:
        await tonio_time.sleep(seconds)
        return
    if not cancel.cancelled:
        await cancel.wait(seconds)
    if cancel.cancelled:
        raise _RetrySleepAbort()


async def retry_assistant_call(
    produce: Callable[[], Awaitable[AssistantMessage]],
    policy: RetryPolicy | None,
    cancel: CancelToken | None,
    callbacks: RetryCallbacks | None = None,
) -> AssistantMessage:
    """Run a single assistant-producing call with bounded retry on transient errors.

    Aborts are terminal and never retried; aborts during backoff are normalized
    to an aborted `AssistantMessage`. Non-retryable errors (per
    `is_retryable_assistant_error`) fail fast. With no/disabled policy this is
    equivalent to calling `produce()` directly.
    """
    callbacks = callbacks or RetryCallbacks()
    max_attempts = policy.max_retries if policy is not None and policy.enabled else 0

    attempt = 0
    last_retry: tuple[int, str] | None = None
    while True:
        response = await produce()

        # Abort: terminal but not successful. Never retry an aborted message.
        if response.stop_reason == "aborted":
            if last_retry is not None:
                await maybe_call(callbacks.on_retry_finished, False, last_retry[0])
            return response

        # Success: non-error, non-abort responses return as-is.
        if response.stop_reason != "error":
            if last_retry is not None:
                await maybe_call(callbacks.on_retry_finished, True, last_retry[0])
            return response

        # Non-retryable, or budget exhausted: return the final error message.
        if attempt >= max_attempts or not is_retryable_assistant_error(response):
            if last_retry is not None:
                await maybe_call(callbacks.on_retry_finished, False, last_retry[0], response.error_message)
            return response

        attempt += 1
        last_retry = (attempt, response.error_message or "Unknown error")
        delay_ms = retry_delay_ms(policy, attempt)  # type: ignore[arg-type]
        await maybe_call(callbacks.on_retry_scheduled, attempt, max_attempts, delay_ms, last_retry[1])

        try:
            await _sleep(delay_ms, cancel)
        except _RetrySleepAbort:
            await maybe_call(callbacks.on_retry_finished, False, attempt, last_retry[1])
            return replace(response, stop_reason="aborted", error_message=None)
        await maybe_call(callbacks.on_retry_attempt_start)


def is_retryable_assistant_error(message: AssistantMessage) -> bool:
    """Classify whether a failed assistant message looks like a transient error."""
    if message.stop_reason != "error" or not message.error_message:
        return False
    error_message = message.error_message
    if _NON_RETRYABLE_PROVIDER_LIMIT_ERROR_PATTERN.search(error_message):
        return False
    # A network failure is known by its class where the adapter caught it, and
    # recorded as a diagnostic: no pattern has to match its text.
    if any(diagnostic.type == NETWORK_ERROR_DIAGNOSTIC for diagnostic in message.diagnostics or []):
        return True
    return bool(_RETRYABLE_PROVIDER_ERROR_PATTERN.search(error_message))
