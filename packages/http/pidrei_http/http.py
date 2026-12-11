"""The HTTP-stack seam: the only pidrei module that imports punkreq or httpunk.

Adapters obtain clients and HTTP types exclusively from here, so alpha-stage
punkreq API churn stays contained in one file (initial port). The defaults
encode the LLM-streaming idiom: bound connect and per-chunk reads, never the
whole request — a legitimately long SSE stream must not hit a total deadline.

`h1_server` reaches one layer below punkreq for the serving side, which punkreq
(a client) does not expose.
"""

import sys
import threading
from collections.abc import AsyncIterable, Awaitable, Callable, Mapping
from typing import Any

import tonio.colored as tonio
from httpunk import Backend, H1Connection, H1Server
from punkreq import (
    ConnectError,
    ConnectTimeout,
    Limits,
    PoolTimeout,
    ProxyError,
    ReadError,
    ReadTimeout,
    RemoteProtocolError,
    Request as _Request,
    Response as _Response,
    Timeout,
    TimeoutException,
    TransportError as _TransportError,
    WriteError,
)
from punkreq.tonio import Client
from tonio.colored.exceptions import CancelledError

from pidrei_http.http_proxy import resolve_http_proxy_url_for_target


STREAMING_TIMEOUT = Timeout(connect=30.0, read=600.0, pool=30.0, total=None)
DEFAULT_LIMITS = Limits(max_connections=64)

# Re-exported so callers can recognize a timeout without importing punkreq
# themselves (this module is the only one that may). `ReadTimeout`, imported
# above, is the read timeout alone: a response (its head, or the next piece of
# its body) that did not come in time.
RequestTimeout = TimeoutException
# Every failure of the exchange itself (connect, read, write, protocol, proxy,
# timeouts): what fetch reports as a network error.
TransportError = _TransportError


def describe_transport_error(error: _TransportError) -> str:
    """What a failed exchange is reported as to the user.

    Built from the class of the failure and the host of its request, never
    from the transport's own text: that names library internals and changes
    between punkreq and httpunk releases. An error raised without a request
    (a custom fetch that had none to attach) names no host.
    """
    try:
        target = error.request.url.host
    except RuntimeError:
        target = "the server"
    match error:
        case ConnectTimeout():
            return f"Timed out connecting to {target}"
        case PoolTimeout():
            return f"Timed out waiting for a free connection to {target}"
        case ReadTimeout():
            return f"Timed out waiting for a response from {target}"
        case TimeoutException():
            # The total deadline, or the kernel giving up on a peer that stopped answering.
            return f"Connection to {target} timed out"
        case ConnectError():
            return f"Could not connect to {target}"
        case ProxyError():
            return f"Could not reach {target} through the proxy"
        case ReadError() | WriteError() | RemoteProtocolError():
            return f"Connection to {target} was lost"
    return f"Network error while talking to {target}"


# A prepared request and its response, the two values a request-local
# transport (`FetchFunction`, pi's `options.fetch`) exchanges. `Request` is
# what `Client.build_request` produces: final URL, headers (including
# `content-length` and `host`) and serialised body. A `Response` may be
# synthetic (`Response(401, json=...)`); it exposes the same `read`,
# `iter_bytes` and `close` as one off the wire.
Request = _Request
Response = _Response

# pi's `FetchFunction` (`options.fetch`): `(request, *, env=None) -> awaitable
# Response`. `env` is the provider-scoped env of the request being sent; a
# wrapper that delegates forwards it so a scoped proxy override still applies.
type FetchFunction = Callable[..., Awaitable[Response]]


def build_request(method: str, url: str, **kwargs: Any) -> Request:
    """A prepared request with the pooled clients' configuration merged in.

    Every pooled client (shared or per scoped proxy) builds the same request:
    they differ only in transport, which `default_fetch` picks when sending.
    Takes `Client.build_request`'s keyword arguments (`json`, `content`,
    `headers`, `timeout`, ...)."""
    return shared_client().build_request(method, url, **kwargs)


def default_fetch(request: Request, *, env: Mapping[str, str] | None = None) -> Awaitable[Response]:
    """The ambient transport: send a prepared request through the pooled,
    proxy-aware client. Adapters use it when no `fetch` was supplied, and a
    custom fetch delegates to it."""
    return client_for(str(request.url), env).send(request)


_shared_client: Client | None = None
_shared_client_guard = threading.Lock()
_proxied_clients: dict[str, Client] = {}


def shared_client() -> Client:
    """Process-wide pooled client used by the API adapters."""
    global _shared_client
    with _shared_client_guard:
        if _shared_client is None:
            _shared_client = create_client()
        return _shared_client


def client_for(target_url: str, env: Mapping[str, str] | None = None) -> Client:
    """The pooled client for `target_url`, honouring provider-scoped proxy env.

    The shared client already picks up `HTTP_PROXY`/`HTTPS_PROXY`/`NO_PROXY` from
    `os.environ` (punkreq `trust_env`). Only a *scoped* override — a proxy var in
    `options.env`, which punkreq cannot see — needs its own client, so one is
    pooled per distinct proxy URL rather than created per request.
    """
    if not env:
        return shared_client()
    proxy = resolve_http_proxy_url_for_target(target_url, env)
    if proxy is None:
        # An `env` that resolves to no proxy may still be a NO_PROXY override of
        # an ambient proxy, so the shared client is only correct when the process
        # env agrees.
        if resolve_http_proxy_url_for_target(target_url) is None:
            return shared_client()
        return _no_proxy_client()
    with _shared_client_guard:
        client = _proxied_clients.get(proxy)
        if client is None:
            client = create_client(proxy=proxy)
            _proxied_clients[proxy] = client
        return client


_NO_PROXY = "<none>"


def _no_proxy_client() -> Client:
    with _shared_client_guard:
        client = _proxied_clients.get(_NO_PROXY)
        if client is None:
            client = create_client(trust_env=False)
            _proxied_clients[_NO_PROXY] = client
        return client


_DRAIN_TIMEOUT_S = 1.0


def abandon_response(response: object) -> None:
    """Release a response from inside a cancelled chain.

    A scope cancel is delivered at the child's next suspension and no
    suspension after it is served, so a close awaited from the unwinding
    `finally` never completes. The close runs on its own task instead, which
    is not part of the cancelled chain. Injected test clients without a
    `close` are a no-op.
    """
    close = getattr(response, "close", None)
    if close is None:
        return

    async def _close() -> None:
        try:
            await close()
        except Exception:
            pass

    tonio.spawn.without_tracking(_close())


class ResponseHandover:
    """Gives a response fetched under a cancellable wait an owner, always.

    A wait that a token can end (`pidrei_utils.cancel.run_cancellable`) and
    the fetch it waits for can both finish: the fetch is past its last
    suspension when the cancel lands, so it returns a response the waiter no
    longer takes. Nobody would close that response, and its connection would
    stay checked out of the pool.

    The fetch runs through `take`, which delivers the response here instead
    of returning it. The waiter then `claim`s it, or `abandon`s on its way
    out. Both sides decide under one lock, so whichever is left holding the
    response closes it (`abandon_response`): the waiter when the response
    was already delivered, `take` when the waiter has left.

        handover = http.ResponseHandover()
        try:
            await run_cancellable(handover.take(lambda: fetch(request)), cancel)
        except BaseException:
            handover.abandon()
            raise
        response = handover.claim()

    `take` is given the call, not its coroutine: a wait cancelled before it
    starts never runs `take`, and a coroutine made for it would be dropped
    unawaited.
    """

    __slots__ = ("_abandoned", "_lock", "_response")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._abandoned = False
        self._response: Any = None

    async def take(self, fetch: Callable[[], Awaitable[Any]]) -> None:
        response = await fetch()
        with self._lock:
            if not self._abandoned:
                self._response = response
                return
        abandon_response(response)

    def claim(self) -> Any:
        with self._lock:
            response, self._response = self._response, None
        return response

    def abandon(self) -> None:
        with self._lock:
            self._abandoned = True
            response, self._response = self._response, None
        if response is not None:
            abandon_response(response)


def _unwinding_from_cancel(cancel: Any) -> bool:
    if cancel is not None and cancel.cancelled:
        return True
    return isinstance(sys.exception(), CancelledError)


async def finish_body(body: AsyncIterable[bytes], response: object, *, drain: bool, cancel: Any = None) -> None:
    """Settle the transport body an adapter stopped reading.

    Adapters stop at the terminal SSE event (`[DONE]`, `message_stop`), which
    leaves the transport's body generator suspended. Async generators are
    only finalized by `aclose()` or the garbage collector, and GC
    finalization cannot await — an abandoned body printed "async generator
    ignored GeneratorExit" on the user's terminal mid-turn (found by the boot
    smoke test) and held the pooled connection until GC ran.

    An SSE body ends immediately after its terminal event, so draining it
    lets the transport's own tail run (punkreq's `iter_raw` releases the
    response there) and nothing is left for the GC. The drain is bounded: a
    provider that keeps the connection open past the terminal event falls
    back to closing the response, which aborts the exchange. Error paths
    never drain — they abort. Cancel paths (the token fired, or the caller's
    `finally` is unwinding a `CancelledError`) abort without suspending: the
    close is handed to `abandon_response`, because nothing awaited from a
    cancelled chain runs. Injected test clients without a `close` are a
    no-op.
    """
    if _unwinding_from_cancel(cancel):
        abandon_response(response)
        return
    if drain:
        try:
            _result, completed = await tonio.time.timeout(_drain_body(body), _DRAIN_TIMEOUT_S)
            if completed:
                return
        except Exception:
            return
    await close_response(response)


async def _drain_body(body: AsyncIterable[bytes]) -> None:
    try:
        async for _chunk in body:
            pass
    except Exception:
        pass


async def close_response(response: object) -> None:
    """Abort a streaming response (punkreq's idempotent release).

    ``close`` is async-only (punkreq's and every adapter's is); the guard is
    for its *absence* on injected test clients, not for a sync variant.
    """
    close = getattr(response, "close", None)
    if close is None:
        return
    await close()


def request_timeout(timeout_ms: float | None) -> Timeout:
    """Per-request timeout for streaming LLM calls.

    pi forwards `timeoutMs` to the SDK's whole-request timeout; for streaming
    the practical bound is per-chunk idleness, so it maps to `read` here while
    `total` stays disabled (a legitimately long stream must not be cut off).
    """
    if timeout_ms is None:
        return STREAMING_TIMEOUT
    return Timeout(connect=30.0, read=timeout_ms / 1000, pool=30.0, total=None)


def timeout(*, connect: float | None, read: float | None, pool: float | None, total: float | None) -> Timeout:
    """A request timeout with every bound spelled out, in seconds (None: no
    bound), for callers whose defaults are not the LLM-streaming ones."""
    return Timeout(connect=connect, read=read, pool=pool, total=total)


def h1_server(transport: Any) -> H1Server:
    """A server-side HTTP/1 connection over an already-accepted tonio socket.

    The OAuth callback servers' side of the seam. httpunk owns the protocol —
    head parsing, keep-alive, the automatic 400/414/431 for a malformed or
    oversized head, `Expect: 100-continue`, the slowloris header-read timeout —
    and the caller owns accepting the socket, the same split
    `hyper::server::conn::http1` makes. A tonio `SocketStream` is already the
    transport httpunk wants: `receive_some`/`send_all`/`close`.
    """
    return H1Server(transport, backend=Backend.tonio)


async def h1_client_upgrade(
    transport: Any,
    target: str,
    headers: Mapping[str, str],
) -> tuple[int, dict[str, str], Any | None]:
    """Client HTTP/1 request expecting a `101 Switching Protocols` upgrade.

    Returns `(status, response headers, raw upgraded stream or None)`. The
    WebSocket side of the seam (see `utils/websocket.py`): httpunk owns the
    handshake's HTTP — writing the head, parsing the response, and handing back
    an `H1Upgraded` whose reads "first drain any bytes already received past the
    response head", the classic handshake footgun. The caller owns the transport
    from there and never touches the `H1Connection` again (the driver detaches on
    upgrade, so closing the connection would close the caller's stream).

    punkreq does not expose upgrades, so this reaches one layer below it, the
    same split `h1_server` makes for the serving side.
    """
    connection = H1Connection(transport, backend=Backend.tonio)
    response = await connection.request("GET", target, headers=headers)
    response_headers = {key: bytes(value).decode("latin-1") for key, value in response.headers.items()}
    upgraded = response.upgraded
    if upgraded is None:
        await response.aclose()
    return response.status, response_headers, upgraded


def oneshot_timeout(timeout_ms: float | None) -> Timeout:
    """Whole-request bound for the non-streaming calls (OAuth token exchanges).

    The streaming default deliberately leaves `total` unset because a long SSE
    stream is legitimate; a token exchange is one small round trip, so pi's
    `AbortSignal.timeout(...)` maps to `total` here.
    """
    if timeout_ms is None:
        return STREAMING_TIMEOUT
    seconds = timeout_ms / 1000
    return Timeout(connect=min(30.0, seconds), read=seconds, pool=min(30.0, seconds), total=seconds)


def create_client(
    *,
    base_url: str = "",
    headers: Mapping[str, str] | None = None,
    proxy: str | None = None,
    verify: bool = True,
    timeout: Timeout = STREAMING_TIMEOUT,
    limits: Limits = DEFAULT_LIMITS,
    trust_env: bool = True,
) -> Client:
    return Client(
        base_url=base_url,
        headers=headers,
        proxy=proxy,
        verify=verify,
        timeout=timeout,
        limits=limits,
        trust_env=trust_env,
    )
