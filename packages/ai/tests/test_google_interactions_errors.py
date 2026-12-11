"""Mirror of pi ai/test/google-interactions-errors.test.ts.

pi's `new Headers(...)` is a case-insensitive map; the classifier takes the lowercased names the adapter passes.
The disabled-service hint names PiDrei where pi's names pi (the rename rule).
"""

import json

import pytest

from pidrei_ai.api.google_interactions import GoogleInteractionsOptions, stream
from pidrei_ai.api.google_interactions_errors import GoogleInteractionsError, classify_google_interactions_error
from pidrei_ai.providers.all import get_builtin_model
from pidrei_ai.types import Context, TextContent, UserMessage
from pidrei_ai.utils.retry import is_retryable_assistant_error
from pidrei_ai.utils.transcript import normalize_context
from pidrei_http import http


ALLOWANCE_MESSAGE = (
    "You've reached your monthly Google AI Ultra allowance in third-party apps. "
    "Switch to a Gemini API key (https://aistudio.google.com/apikey) or wait for it to reset."
)
ALLOWANCE_BODY = json.dumps({"error": {"code": "too_many_requests", "message": ALLOWANCE_MESSAGE}})
LEARN_MORE = "Learn more: https://ai.dev/connect"
ALLOWANCE_HINT = f"Use a Gemini API key until then. {LEARN_MORE}"


def classify(status: int, body: str, headers: dict[str, str] | None = None) -> GoogleInteractionsError:
    return classify_google_interactions_error(
        status=status, headers=headers or {}, body=body, model_id="gemini-4-hydrogen"
    )


def quota_body(quota_id: str, quota_value: str) -> str:
    return json.dumps(
        {
            "error": {
                "message": "Resource exhausted.",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": quota_id, "quotaValue": quota_value}],
                    }
                ],
            }
        }
    )


ZERO_LIMIT_BODY = json.dumps(
    {"error": {"message": "Rate limit exceeded for model gemini-4-argon (limit: 0 tokens per day)"}}
)


def test_keeps_googles_allowance_text_adding_only_the_reset_and_the_guide():
    assert classify(429, ALLOWANCE_BODY, {"retry-after": "1050000"}) == GoogleInteractionsError(
        message=f"429 {ALLOWANCE_MESSAGE} Resets in 12d 3h. {LEARN_MORE}", final=True
    )
    # Google sends a short default Retry-After when it has no reset time.
    assert classify(429, ALLOWANCE_BODY, {"retry-after": "30"}) == GoogleInteractionsError(
        message=f"429 {ALLOWANCE_MESSAGE} {LEARN_MORE}", final=True
    )


def test_explains_the_allowance_itself_when_googles_text_does_not():
    reached = "Monthly Google AI Ultra allowance reached"
    assert (
        classify(429, quota_body("GenerateTokensPer30DaysPerUser", "1000000")).message
        == f"429 Resource exhausted. {reached}. {ALLOWANCE_HINT}"
    )
    sanitized = json.dumps({"error": {"message": "Rate limit exceeded (usage per month)"}})
    assert reached in classify(429, sanitized).message
    plain = json.dumps({"error": {"message": "Too many requests."}})
    assert classify(429, plain, {"retry-after": "19104"}) == GoogleInteractionsError(
        message=f"429 Too many requests. {reached} (resets in 5h 19m). {ALLOWANCE_HINT}", final=True
    )


def test_reports_a_limit_of_zero_as_a_model_the_plan_does_not_include():
    hint = "gemini-4-hydrogen is not available on the Google AI Ultra plan. Choose another model."
    assert classify(429, quota_body("GenerateRequestsPerMinutePerUserPerModel", "0")) == GoogleInteractionsError(
        message=f"429 Resource exhausted. {hint}", final=True
    )
    assert classify(429, ZERO_LIMIT_BODY) == GoogleInteractionsError(
        message=f"429 Rate limit exceeded for model gemini-4-argon (limit: 0 tokens per day) {hint}", final=True
    )
    upgrade = json.dumps({"error": {"message": "Quota exceeded. Please upgrade your tier."}})
    assert classify(429, upgrade) == GoogleInteractionsError(
        message=f"429 Quota exceeded. Please upgrade your tier. {hint}", final=True
    )


def test_leaves_a_per_minute_429_to_the_shared_retry_rules():
    body = json.dumps({"error": {"message": "Too many requests."}})
    assert classify(429, body) == GoogleInteractionsError(message="429 Too many requests.", final=False)
    assert classify(429, body, {"retry-after": "30"}).final is False


def test_reports_models_outside_the_plan():
    def classify_400(message: str) -> str:
        return classify_google_interactions_error(
            status=400,
            headers={},
            body=json.dumps({"error": {"message": message, "code": "invalid_request"}}),
            model_id="gemini-4-argon",
        ).message

    hint = "gemini-4-argon is not available on the Google AI Ultra plan. Choose another model."
    assert (
        classify_400("Model gemini-4-argon is not supported for per-user quota requests.")
        == f"400 Model gemini-4-argon is not supported for per-user quota requests. {hint}"
    )
    assert (
        classify_400("Model gemini-4-argon isn't supported for this request.")
        == f"400 Model gemini-4-argon isn't supported for this request. {hint}"
    )


def test_asks_to_sign_in_again_on_401_bodies_sent_as_json_arrays():
    body = json.dumps(
        [
            {
                "error": {
                    "code": 401,
                    "message": "Request had invalid authentication credentials.",
                    "status": "UNAUTHENTICATED",
                }
            }
        ]
    )
    assert (
        classify(401, body).message
        == "401 Request had invalid authentication credentials. Run /login to sign in again."
    )


def test_tells_scope_disabled_service_and_plan_errors_apart():
    def error_info(reason: str) -> str:
        return json.dumps(
            [
                {
                    "error": {
                        "code": 403,
                        "message": "Permission denied.",
                        "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason}],
                    }
                }
            ]
        )

    assert (
        classify(403, error_info("ACCESS_TOKEN_SCOPE_INSUFFICIENT")).message
        == "403 Permission denied. Run /login to sign in again."
    )
    assert (
        classify(403, json.dumps({"error": {"message": "Request had insufficient authentication scopes."}})).message
        == "403 Request had insufficient authentication scopes. Run /login to sign in again."
    )
    assert (
        classify(403, error_info("SERVICE_DISABLED")).message
        == "403 Permission denied. The Google AI Ultra plan is currently unavailable in PiDrei."
    )
    assert (
        classify(403, json.dumps({"error": {"message": "Permission denied."}})).message
        == "403 Permission denied. Your Google account does not have an eligible Google AI Ultra plan. "
        "Upgrade at https://ai.dev/ultra, or use a Gemini API key."
    )


def test_reads_the_message_from_an_sse_error_frame():
    body = (
        'event: error\ndata: {"error":{"message":"Function call is missing a thought_signature.",'
        '"code":"invalid_request"},"event_type":"error"}\n\n'
    )
    assert classify(400, body) == GoogleInteractionsError(
        message="400 Function call is missing a thought_signature.", final=False
    )


# google-interactions stream errors


MODEL = get_builtin_model("google-ai-ultra", "gemini-4-hydrogen")
CONTEXT = normalize_context(Context(messages=[UserMessage(content="hi", timestamp=0)]))


async def run(responses: list[tuple[int, dict[str, str], str]]):
    calls = 0

    async def fetch(request, *, env=None):
        nonlocal calls
        status, headers, body = responses[calls]
        calls += 1
        return http.Response(status, headers=headers, content=body.encode("utf-8"), request=request)

    result = await stream(
        MODEL, CONTEXT, GoogleInteractionsOptions(headers={"Authorization": "Bearer token"}, fetch=fetch, max_retries=2)
    ).result()
    return result, calls


@pytest.mark.tonio
async def test_does_not_retry_the_monthly_allowance_at_request_or_agent_level():
    result, calls = await run([(429, {}, ALLOWANCE_BODY), (429, {}, ALLOWANCE_BODY)])

    assert calls == 1
    assert result.stop_reason == "error"
    assert ALLOWANCE_MESSAGE in result.error_message
    assert is_retryable_assistant_error(result) is False


@pytest.mark.tonio
async def test_does_not_retry_a_model_the_plan_does_not_include_at_request_or_agent_level():
    result, calls = await run([(429, {}, ZERO_LIMIT_BODY), (429, {}, ZERO_LIMIT_BODY)])

    assert calls == 1
    assert "is not available on the Google AI Ultra plan" in result.error_message
    assert is_retryable_assistant_error(result) is False


@pytest.mark.tonio
async def test_retries_a_per_minute_429_and_then_streams_the_answer():
    events = [
        {"event_type": "step.start", "index": 0, "step": {"type": "model_output"}},
        {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "hello"}},
        {"event_type": "step.stop", "index": 0},
        {"event_type": "interaction.completed", "interaction": {"id": "i1", "status": "completed"}},
    ]
    sse = "".join(f"event: {event['event_type']}\ndata: {json.dumps(event)}\n\n" for event in events)

    result, calls = await run(
        [
            (429, {"retry-after": "0"}, json.dumps({"error": {"message": "Too many requests."}})),
            (200, {}, sse),
        ]
    )

    assert calls == 2
    assert result.stop_reason == "stop"
    assert result.content == [TextContent(text="hello")]
