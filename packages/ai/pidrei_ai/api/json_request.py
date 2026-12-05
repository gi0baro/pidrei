"""Port of pi's shared JSON request code (packages/ai/src/api/json-request.ts).

pi posts with `fetch` (or the caller's `options.fetch`) and a per-attempt
`AbortSignal.timeout(timeoutMs)`. Here the one POST goes over the punkreq seam
through `_JsonRequestClient`, which tests can replace as they would `fetch`
(or they pass `options.fetch`), and the per-attempt timeout is a timer
`CancelToken` combined with the caller's, so an expired attempt surfaces as
pi's "Request timed out after Nms" while a caller cancel stays an abort.

pi's `parsePiUsage` is not ported: its only callers are the `pi-decision` and
`pi-image` adapters, which pidrei does not have.
"""

import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import tonio.colored as tonio

from pidrei_ai.types import AnyModel, ProviderEnv, ProviderRequestOptions, ProviderResponse
from pidrei_ai.utils.callbacks import maybe_call
from pidrei_ai.utils.headers import provider_headers_to_record
from pidrei_ai.utils.identity import get_identity_headers
from pidrei_ai.utils.provider_retry import retry_provider_request
from pidrei_http import http
from pidrei_utils import clock
from pidrei_utils.cancel import AbortError, CancelToken, combine_cancel_tokens, run_cancellable


class JsonHttpError(Exception):
    """An HTTP failure in the shape `retry_provider_request` and `normalize_provider_error` understand."""

    def __init__(self, message: str, status: int | None, headers: dict[str, str] | None, body: str):
        super().__init__(message)
        self.status = status
        self.headers = headers
        self.body = body


def is_record(value: Any) -> bool:
    return isinstance(value, dict)


def _http_error(label: str, status: int, headers: dict[str, str], body: str) -> JsonHttpError:
    return JsonHttpError(f"{label} returned {status}", status, headers, body)


def _format_ms(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def _timeout_error(timeout_ms: float) -> JsonHttpError:
    return JsonHttpError(f"Request timed out after {_format_ms(timeout_ms)}ms", None, None, "")


class _JsonRequestClient:
    """One JSON POST over the punkreq seam (pi: `fetch(url, { method: "POST", ... })`)."""

    def __init__(self, env: ProviderEnv | None = None, fetch: http.FetchFunction | None = None):
        self._env = env
        # pi: `options.fetch ?? globalThis.fetch`.
        self._fetch = fetch if fetch is not None else http.default_fetch

    async def post(
        self,
        url: str,
        payload: Any,
        headers: dict[str, str],
        cancel: CancelToken | None,
        on_response: Callable[[ProviderResponse], Awaitable[Any]],
    ) -> tuple[int, dict[str, str], str]:
        async def _head() -> Any:
            # The whole-request bound is the caller's per-attempt timer token.
            request = http.build_request("POST", url, json=payload, headers=headers, timeout=http.oneshot_timeout(None))
            return await self._fetch(request, env=self._env)

        handover = http.ResponseHandover()
        try:
            await run_cancellable(handover.take(_head), cancel)
        except BaseException:
            handover.abandon()
            raise
        response = handover.claim()
        response_headers = {name.lower(): value for name, value in response.headers.items()}
        try:
            # Reported before the body is read, so a body that fails to arrive still reports its status.
            # Outside the cancellable waits, as pi's callback is not interrupted by the attempt's signal.
            await on_response(ProviderResponse(status=response.status_code, headers=response_headers))
            body = await run_cancellable(response.read(), cancel)
        except BaseException:
            http.abandon_response(response)
            raise
        # `utf-8-sig`: pi's `Response.json()` and `text()` drop a leading BOM.
        return response.status_code, response_headers, body.decode("utf-8-sig", "replace")


async def post_json_request(
    label: str,
    url: str,
    model: AnyModel,
    body: Any,
    options: ProviderRequestOptions | None,
    no_retry_statuses: Sequence[int] | None = None,
) -> Any:
    """Posts one JSON provider request with bearer auth, `on_payload`/`on_response`
    hooks, a fresh timeout per attempt, and provider retries. Returns the parsed
    response body; raises on failure. `no_retry_statuses` lists HTTP statuses
    that fail at once although they are normally retried."""
    if options is None or not options.api_key:
        raise RuntimeError(f"No API key for provider: {model.provider}")
    caller_cancel = options.cancel
    timeout_ms = options.timeout_ms
    payload = body
    transformed = await maybe_call(options.on_payload, payload, model)
    if transformed is not None:
        payload = transformed
    client = _JsonRequestClient(options.env, options.fetch)
    headers = (
        provider_headers_to_record(
            get_identity_headers(model, options.identity),
            {"authorization": f"Bearer {options.api_key}", "content-type": "application/json"},
            model.headers,
            options.headers,
        )
        or {}
    )

    def report(response: ProviderResponse) -> Awaitable[Any]:
        return maybe_call(options.on_response, response, model)

    async def attempt() -> Any:
        # A fresh timeout for every attempt (pi: `AbortSignal.timeout` per request).
        timeout = CancelToken() if timeout_ms is not None else None
        timer = CancelToken()
        if timeout is not None:

            async def _expire() -> None:
                try:
                    await clock.sleep_ms(timeout_ms, timer)
                except AbortError:
                    return
                timeout.cancel(TimeoutError("The operation timed out."))

            tonio.spawn.without_tracking(_expire())
        combined = combine_cancel_tokens(caller_cancel, timeout)
        try:
            status, response_headers, text = await client.post(url, payload, headers, combined.token, report)
            if not 200 <= status < 300:
                raise _http_error(label, status, response_headers, text)
            return json.loads(text)
        except Exception:
            if timeout is not None and timeout.cancelled and not (caller_cancel and caller_cancel.cancelled):
                raise _timeout_error(timeout_ms) from None
            raise
        finally:
            combined.cleanup()
            timer.cancel()

    return await retry_provider_request(
        attempt,
        max_retries=options.max_retries if options.max_retries is not None else 2,
        max_retry_delay_ms=options.max_retry_delay_ms,
        cancel=caller_cancel,
        no_retry_statuses=no_retry_statuses,
    )
