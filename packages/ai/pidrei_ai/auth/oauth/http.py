"""The one request function every OAuth flow goes through.

pi's flows call the global `fetch` and its tests replace it with
`vi.stubGlobal("fetch", ...)`. There is no global to replace here, so the flows
call `oauth_http.request(...)` module-qualified and the mirrors substitute this
one attribute — the same single point of interception, and the punkreq seam
stays in `pidrei_http.http`.

Cancellation raises `AbortError` rather than a flow's wording: each flow turns
it into its own message ("Login cancelled", "…refresh aborted"), exactly as
pi's `if (signal?.aborted)` branches do.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlencode

from pidrei_http import http
from pidrei_utils.cancel import CancelToken, run_cancellable


@dataclass(slots=True)
class OAuthHttpResponse:
    status: int
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """`Response.ok`: 2xx."""
        return 200 <= self.status < 300

    @property
    def text(self) -> str:
        # `utf-8-sig`: pi's `Response.text()` and `json()` drop a leading BOM.
        return self.body.decode("utf-8-sig", "replace")

    def json(self) -> Any:
        """`await response.json()`; raises on a body that is not JSON."""
        return json.loads(self.text)

    def json_object(self) -> dict[str, Any] | None:
        """The body as a JSON object, or None when it is not one.

        Mirrors pi's repeated `parsed && typeof parsed === "object" &&
        !Array.isArray(parsed)` guard, including its tolerance of a body that
        does not parse at all.
        """
        try:
            parsed = self.json()
        except ValueError:
            return None
        return parsed if isinstance(parsed, dict) else None


async def request(
    url: str,
    *,
    method: str = "POST",
    headers: dict[str, str] | None = None,
    json_body: Any = None,
    form: dict[str, str] | None = None,
    timeout_ms: float | None = None,
    cancel: CancelToken | None = None,
    env: Mapping[str, str] | None = None,
    fetch: http.FetchFunction | None = None,
) -> OAuthHttpResponse:
    """Perform one OAuth request and read the whole body.

    `form` is sent as `application/x-www-form-urlencoded`; the caller still sets
    its own `Content-Type` header so the mirrors can assert pi's exact casing.
    `env` is the provider-scoped env of the request this exchange serves, so a
    scoped proxy override applies to the exchange as it does to the request.
    `fetch` is that request's transport (`options.fetch`), for exchanges the
    SDK runs through the request's own fetch (Anthropic federation).
    """
    content = urlencode(form).encode("utf-8") if form is not None else None
    send = fetch if fetch is not None else http.default_fetch

    async def _send() -> OAuthHttpResponse:
        request = http.build_request(
            method,
            url,
            headers=headers,
            json=json_body,
            content=content,
            timeout=http.oneshot_timeout(timeout_ms),
        )
        response = await send(request, env=env)
        try:
            body = await response.read()
        except BaseException:
            http.abandon_response(response)
            raise
        return OAuthHttpResponse(
            status=response.status_code,
            body=body if isinstance(body, bytes) else str(body).encode("utf-8"),
            headers={name.lower(): value for name, value in response.headers.items()},
        )

    # The request is unwound at its current await when the token fires.
    return await run_cancellable(_send(), cancel)
