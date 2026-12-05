"""Mirror of pi mcp src/client.ts.

The client owns request correlation, initialization, timeouts, cancellation,
server requests and the protocol-level helpers; the transport owns framing
and I/O.

What a server sends reaches the client one message at a time, in arrival
order (see `transports/transport.py`), and the client awaits its own
listeners for each message before the next: notification, progress and
close listeners are async and awaited in registration order. A listener
must not wait for a response from its own client, since the delivery that
would bring it is the one running the listener: start such work detached,
as pi's extension does for its tool refresh.

A request's pending entry is settled at most once, by whichever comes
first: its response, its timeout, its cancel token, a failed send, or the
close. Its message is queued on the transport under the client's lock, in
the same step as registering the entry, and a `notifications/cancelled` is
queued only after its request was claimed, so on a transport with one
outgoing stream a cancellation never goes out before the request it
cancels. Over HTTP the two are separate exchanges and can reach the server
in either order; a server ignores a cancellation for a request it does not
know.

On the stateless revision (2026-07-28) the client learns whether to speak it
before the first stateless request is built: the flag is set under the lock
before `server/discover` goes out, and every request reads it in the hold
that builds it. A subscription is registered in the same hold as its
request, so its acknowledgement or its end, which come through the same
delivery, always find it.
"""

import math
import threading
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

import tonio.colored as tonio
from tonio.colored.exceptions import CancelledError, ResourceBroken

from pidrei_utils import timers
from pidrei_utils.cancel import AbortError, CancelToken

from .protocol.content import CallToolResult
from .protocol.http_headers import ToolHeaderBinding, tool_header_bindings, tool_param_headers
from .protocol.jsonrpc import (
    JSON_RPC_ERROR_CODES,
    JsonRpcId,
    JsonRpcMessage,
    McpAbortError,
    McpConnectionClosedError,
    McpError,
    McpTimeoutError,
    is_json_rpc_id,
    is_json_rpc_notification,
    is_json_rpc_request,
    is_json_rpc_response,
    is_number,
    is_object,
    js_string,
    normalize_own_request_id,
)
from .protocol.stateless import (
    HEADER_MISMATCH_ERROR_CODE,
    STATELESS_ERROR_CODES,
    StatelessExtension,
    StatelessInputRequired,
    StatelessRequestMeta,
    read_stateless_result,
    read_subscription_filter,
    subscription_id_of,
    validate_discover_result,
    with_stateless_meta,
)
from .protocol.types import (
    LATEST_PROTOCOL_VERSION,
    STATELESS_PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    ClientCapabilities,
    Implementation,
    InitializeResult,
    InputRequest,
    ListResourcesResult,
    ListResourceTemplatesResult,
    LoggingLevel,
    McpProtocolMode,
    ProgressNotification,
    ReadResourceResult,
    Resource,
    ResourceTemplate,
    Root,
    ServerCapabilities,
    SubscriptionFilter,
    Tool,
)
from .transports.streamable_http import McpHttpError, json_rpc_error_in
from .transports.transport import McpTransport, SendResult


DEFAULT_REQUEST_TIMEOUT_MS = 30_000
MAX_LIST_PAGES = 1_000
# Bounds `server/discover` after a rejected `initialize`. The server already
# answered once, so a stateless server answers quickly; a legacy server that
# ignores the request must not hold up the error.
DISCOVER_AFTER_INITIALIZE_TIMEOUT_MS = 10_000
# Rounds of input a server may ask for before one request completes. Servers
# may ask again until they have what they need; this bounds a server that
# never does.
MAX_INPUT_ROUNDS = 16
# Methods whose results may ask for input in MCP 2026-07-28 (multi round-trip requests).
INPUT_METHODS = frozenset(("tools/call", "resources/read", "prompts/get"))

type ClientState = Literal["idle", "connecting", "connected", "closed"]
type NotificationListener = Callable[[Any], Awaitable[None]]
type ErrorListener = Callable[[Exception], Awaitable[None]]
type CloseListener = Callable[[], Awaitable[None]]
type ProgressListener = Callable[[ProgressNotification], Awaitable[None]]
type Roots = Sequence[Root] | Callable[[], Awaitable[Sequence[Root]]]


@dataclass(frozen=True, slots=True)
class RequestContext:
    """What a handler of a server request gets besides the params: a token
    cancelled when the server sends `notifications/cancelled` for the
    request, or the connection closes."""

    cancel: CancelToken


type RequestHandler = Callable[[Any, RequestContext], Awaitable[Any]]


class McpExtensionResultAnswer(TypedDict):
    requestState: str


# Answers a result whose `resultType` an MCP extension defines
# (`upload_required`, say) and returns the `requestState` to send the request
# again with. It gets the whole result, including `resultType`, as the server
# sent it (unchecked). Raising fails the request without sending it again.
type McpExtensionResultHandler = Callable[[dict[str, Any], RequestContext], Awaitable[McpExtensionResultAnswer]]


@dataclass(frozen=True, slots=True)
class McpClientOptions:
    name: str
    version: str
    title: str | None = None
    capabilities: ClientCapabilities | None = None
    # Version the `initialize` handshake asks for. Default: `LATEST_PROTOCOL_VERSION`.
    protocol_version: str | None = None
    request_timeout_ms: float | None = None
    roots: Roots | None = None
    # How the protocol is picked (see `McpProtocolMode`). Default: `auto`.
    protocol: McpProtocolMode | None = None
    # Servers on the stateless revision send log messages
    # (`notifications/message`) only for requests that name a level, so every
    # such request names this one. Without it, they send none.
    log_level: LoggingLevel | None = None
    # Timeout of the request that opens the connection (`initialize` or
    # `server/discover`). Default: `request_timeout_ms`.
    connect_timeout_ms: float | None = None


class McpInitializeRejectedError(Exception):
    """`connect()` failed after the server rejected `initialize`:
    `server/discover` on the same connection failed too. Some stdio servers
    that only speak the stateless revision exit after rejecting
    `initialize`, or refuse it on a process that saw `initialize`; a new
    process connected with `protocol="2026-07-28"` may still work."""

    def __init__(self, message: str, rejection: Exception, discover_error: Exception) -> None:
        super().__init__(message)
        # The server's answer to `initialize`.
        self.rejection = rejection
        # Why `server/discover` failed.
        self.discover_error = discover_error


class _StatelessInitializeError(Exception):
    """Raised for an `initialize` answered with the stateless revision, which has no handshake."""


def _initialize_rejection(error: Exception) -> Literal["stateless", "unknown"] | None:
    """What a failed `initialize` tells about the server. Servers that only
    speak the stateless revision reject it with a JSON-RPC error, over HTTP
    with a 400: `stateless` when the error has a code only that revision
    uses, `unknown` for other such rejections, and None for failures that are
    no answer (timeouts, closed connections, authorization)."""
    if isinstance(error, McpError):
        code: Any = error.code
    elif isinstance(error, McpHttpError) and error.status == 400:
        body_error = json_rpc_error_in(error.body)
        code = body_error["code"] if body_error is not None else None
    else:
        return None
    return "stateless" if code is not None and code in STATELESS_ERROR_CODES else "unknown"


def _is_connection_lost(error: Exception) -> bool:
    """The connection closed under a request: the transport closed, or the
    stdio server was gone when written to (the pipe's write error)."""
    return isinstance(error, McpConnectionClosedError | BrokenPipeError | ResourceBroken)


@dataclass(frozen=True, slots=True)
class _Session:
    protocol_version: str
    # None for a server on the stateless revision that does not name itself.
    server_info: Implementation | None
    server_capabilities: ServerCapabilities
    instructions: str | None


@dataclass(frozen=True, slots=True)
class _View:
    """The connection state and what initialization learned, published as one
    value so a reader never sees one without the other."""

    state: ClientState
    session: _Session | None


class _Pending:
    __slots__ = (
        "cancellable",
        "generation",
        "on_progress",
        "outcome",
        "progress_token",
        "send_cancel",
        "settled",
        "timeout_ms",
        "timer",
        "unsubscribe",
    )

    def __init__(
        self,
        timeout_ms: float,
        cancellable: bool,
        on_progress: ProgressListener | None,
        progress_token: JsonRpcId | None,
    ) -> None:
        self.timeout_ms = timeout_ms
        self.cancellable = cancellable
        self.on_progress = on_progress
        self.progress_token = progress_token
        self.timer: timers.Timeout | None = None
        # Identifies the armed timer: a fire that finds another one was
        # superseded by a progress renewal (a fire that checked just before
        # the renewal's cancel still runs).
        self.generation: object | None = None
        self.unsubscribe: Callable[[], None] | None = None
        # Fired when the request settles, so the transport does not dispatch (or retry) it afterwards.
        # It is fired under the client lock: the HTTP transport's callback on a
        # stateless request (closing its response) takes the transport's lock,
        # in that order, and only spawns.
        self.send_cancel = CancelToken()
        self.settled = tonio.Event()
        self.outcome: tuple[bool, Any] = (False, None)


class _Subscription:
    """A `subscriptions/listen` request. Registered under the client lock in
    the hold that sends its request, and dropped when that request settles;
    its acknowledgement and its end come through the one delivery, in
    arrival order."""

    __slots__ = ("acknowledged", "close_token", "closed", "end_error", "failure", "notifications")

    def __init__(self) -> None:
        # `close()`: cancels the request (stdio: `notifications/cancelled`;
        # stateless HTTP: its response stream is closed).
        self.close_token = CancelToken()
        self.acknowledged = tonio.Event()
        self.notifications = tonio.Result()  # SubscriptionFilter, stored before `acknowledged` is set
        self.closed = tonio.Event()
        self.failure = tonio.Result()  # the error `closed` raises, or None; stored before `closed` is set
        # The request fails with this very error when the server ends the
        # subscription: whichever settles the request first decides, so the
        # end is told apart from a failure by identity.
        self.end_error = McpConnectionClosedError("MCP subscription ended")

    def acknowledge(self, notifications: SubscriptionFilter) -> None:
        # Called by the delivery consumer only, one message at a time; the first acknowledgement counts.
        if not self.acknowledged.is_set():
            self.notifications.store(notifications)
            self.acknowledged.set()

    async def wait_closed(self) -> None:
        await self.closed.wait()
        failure = self.failure.fetch()
        if failure is not None:
            raise failure


class McpSubscription:
    """An open `subscriptions/listen` stream of a server on the stateless revision."""

    __slots__ = ("_subscription", "notifications")

    def __init__(self, notifications: SubscriptionFilter, subscription: _Subscription) -> None:
        # The notification types the server agreed to send.
        self.notifications = notifications
        self._subscription = subscription

    @property
    def closed(self) -> Awaitable[None]:
        """Settles when the subscription ends: returns when the server ended
        it or `close()` was called, raises when the connection or the stream
        failed."""
        return self._subscription.wait_closed()

    def close(self) -> None:
        self._subscription.close_token.cancel()


def validate_initialize_result(value: Any) -> InitializeResult:
    if (
        not is_object(value)
        or not isinstance(value.get("protocolVersion"), str)
        or not is_object(value.get("capabilities"))
        or not is_object(value.get("serverInfo"))
        or not isinstance(value["serverInfo"].get("name"), str)
        or not isinstance(value["serverInfo"].get("version"), str)
        or ("instructions" in value and not isinstance(value["instructions"], str))
    ):
        raise McpError(JSON_RPC_ERROR_CODES.invalid_request, "Invalid MCP initialize result")
    return value


def _invalid(message: str) -> McpError:
    return McpError(JSON_RPC_ERROR_CODES.invalid_request, message)


def _validate_list_page(
    method: str, key: str, value: Any, is_item: Callable[[dict[str, Any]], bool]
) -> tuple[list[dict[str, Any]], str | None]:
    """One page of a paginated list: the items under `key`, each checked by
    `is_item`, and the next cursor."""
    items = value.get(key) if is_object(value) else None
    if not is_object(value) or not isinstance(items, list):
        raise _invalid(f"Invalid MCP {method} result")
    for item in items:
        if not is_object(item) or not is_item(item):
            raise _invalid(f"Invalid entry in MCP {method} result")
    # Some servers end pagination with `null` or `""` instead of omitting the cursor.
    next_cursor = value.get("nextCursor")
    if next_cursor == "":
        next_cursor = None
    if next_cursor is not None and not isinstance(next_cursor, str):
        raise _invalid(f"Invalid MCP {method} cursor")
    return items, next_cursor


def _is_tool(tool: dict[str, Any]) -> bool:
    return isinstance(tool.get("name"), str) and is_object(tool.get("inputSchema"))


# `name` is required by the spec, but some servers omit it; the URI stands in.
def _is_resource(resource: dict[str, Any]) -> bool:
    return isinstance(resource.get("uri"), str) and ("name" not in resource or isinstance(resource["name"], str))


def _is_resource_template(template: dict[str, Any]) -> bool:
    return isinstance(template.get("uriTemplate"), str) and (
        "name" not in template or isinstance(template["name"], str)
    )


def _to_resource(item: dict[str, Any]) -> Resource:
    return {**item, "name": item.get("name", item["uri"])}


def _to_resource_template(item: dict[str, Any]) -> ResourceTemplate:
    return {**item, "name": item.get("name", item["uriTemplate"])}


def _validate_read_resource_result(value: Any) -> ReadResourceResult:
    if not is_object(value) or not isinstance(value.get("contents"), list):
        raise _invalid("Invalid MCP resources/read result")
    for contents in value["contents"]:
        if (
            not is_object(contents)
            or not isinstance(contents.get("uri"), str)
            or (not isinstance(contents.get("text"), str) and not isinstance(contents.get("blob"), str))
        ):
            raise _invalid("Invalid contents in MCP resources/read result")
    return value


def _validate_call_tool_result(value: Any) -> CallToolResult:
    """`content` is required by the spec, but servers that only return
    `structuredContent` omit it (the SDK defaults it too). `structuredContent`
    may be any JSON value, as MCP 2026-07-28 allows."""
    if not is_object(value) or ("content" in value and not isinstance(value["content"], list)):
        raise McpError(JSON_RPC_ERROR_CODES.invalid_request, "Invalid MCP tools/call result")
    return {**value, "content": []} if "content" not in value else value


class McpClient:
    def __init__(
        self,
        *,
        name: str,
        version: str,
        title: str | None = None,
        capabilities: ClientCapabilities | None = None,
        protocol_version: str | None = None,
        request_timeout_ms: float | None = None,
        roots: Roots | None = None,
        protocol: McpProtocolMode | None = None,
        log_level: LoggingLevel | None = None,
        connect_timeout_ms: float | None = None,
    ) -> None:
        self.options = McpClientOptions(
            name=name,
            version=version,
            title=title,
            capabilities=capabilities,
            protocol_version=protocol_version,
            request_timeout_ms=request_timeout_ms,
            roots=roots,
            protocol=protocol,
            log_level=log_level,
            connect_timeout_ms=connect_timeout_ms,
        )
        client_capabilities: ClientCapabilities = dict(capabilities or {})  # type: ignore[assignment]
        if roots is not None and "roots" not in client_capabilities:
            client_capabilities["roots"] = {}
        client_info: Implementation = {"name": name, "version": version}
        if title is not None:
            client_info["title"] = title
        # Built once and never changed: every stateless request and `initialize` share it.
        self._meta = StatelessRequestMeta(
            protocol_version=STATELESS_PROTOCOL_VERSION,
            client_info=client_info,
            client_capabilities=client_capabilities,
            log_level=log_level,
        )
        self._lock = threading.Lock()
        self._view = _View("idle", None)
        # Whether the connection speaks the stateless revision: every request carries `_meta`.
        # Written under `_lock` before `server/discover` is sent; requests read it in the hold that builds them.
        self._stateless = False
        # `Mcp-Param-*` bindings of the tools last listed, for servers on the
        # stateless revision. Rebound whole by each listing (the last one
        # wins, as in pi); readers pin one read.
        self._tool_headers: dict[str, tuple[ToolHeaderBinding, ...]] = {}
        # Open `subscriptions/listen` requests by id, under `_lock`.
        self._subscriptions: dict[JsonRpcId, _Subscription] = {}
        self._transport: McpTransport | None = None
        self._next_request_id = 1
        self._pending: dict[JsonRpcId, _Pending] = {}
        self._progress_requests: dict[JsonRpcId, JsonRpcId] = {}
        self._incoming: dict[JsonRpcId, CancelToken] = {}
        self._request_handlers: dict[str, RequestHandler] = {"ping": _answer_ping}
        # Insertion-ordered sets, as pi's `Set`s.
        self._notification_listeners: dict[str, dict[NotificationListener, None]] = {}
        self._error_listeners: dict[ErrorListener, None] = {}
        self._close_listeners: dict[CloseListener, None] = {}
        self._disposers: list[Callable[[], None]] = []
        if roots is not None:
            self._request_handlers["roots/list"] = self._answer_roots

    @property
    def connection_state(self) -> ClientState:
        return self._view.state

    @property
    def server_info(self) -> Implementation | None:
        session = self._view.session
        return session.server_info if session is not None else None

    @property
    def server_capabilities(self) -> ServerCapabilities | None:
        session = self._view.session
        return session.server_capabilities if session is not None else None

    @property
    def instructions(self) -> str | None:
        session = self._view.session
        return session.instructions if session is not None else None

    @property
    def protocol_version(self) -> str | None:
        session = self._view.session
        return session.protocol_version if session is not None else None

    async def connect(self, transport: McpTransport) -> InitializeResult:
        """Connect over `transport`. Returns what the server reported about
        itself; for servers on the stateless revision, a result in the shape
        of `initialize` built from `server/discover`."""
        with self._lock:
            if self._view.state != "idle":
                raise RuntimeError(f"Cannot connect MCP client in {self._view.state} state")
            self._view = _View("connecting", None)
            self._transport = transport
            self._disposers = [
                transport.on_message(self._handle_message),
                # Transport errors are reported only. Pending requests fail when the transport closes.
                transport.on_error(self._emit_error),
                transport.on_close(self._handle_transport_close),
            ]
        try:
            await transport.start()
            if self.options.protocol == STATELESS_PROTOCOL_VERSION:
                result = await self._discover(transport, self._connect_timeout_ms())
            else:
                result = await self._initialize_or_discover(transport)
            with self._lock:
                # The transport may have dropped since the last message went out.
                if self._view.state != "connecting":
                    raise McpConnectionClosedError(f"MCP client is {self._view.state}")
                self._view = _View("connected", self._view.session)
            return result
        except CancelledError:
            # Nothing can be awaited on a cancelled chain: the close runs detached.
            tonio.spawn.without_tracking(self._close_quietly())
            raise
        except Exception:
            await self._close_quietly()
            raise

    async def _initialize_or_discover(self, transport: McpTransport) -> InitializeResult:
        """`initialize` first, so servers of every earlier revision see what
        they always saw. Only a server that rejects it is asked with
        `server/discover`. When that fails too, the error is an
        `McpInitializeRejectedError` with the rejection's message, or with the
        message of `server/discover` when the rejection proved a stateless
        server that is still there. Such a server failing `server/discover`
        without answering it (sign-in required, say) fails with that error."""
        try:
            return await self._initialize(transport)
        except Exception as error:
            rejection = "stateless" if isinstance(error, _StatelessInitializeError) else _initialize_rejection(error)
            if rejection is None:
                raise
            initialize_error = error
        timeout_ms = (
            self._connect_timeout_ms()
            if rejection == "stateless"
            else min(self._connect_timeout_ms(), DISCOVER_AFTER_INITIALIZE_TIMEOUT_MS)
        )
        try:
            return await self._discover(transport, timeout_ms)
        except Exception as discover_error:
            answered = isinstance(discover_error, McpError)
            if rejection == "stateless" and not answered and not _is_connection_lost(discover_error):
                raise
            if rejection == "stateless" and isinstance(discover_error, McpError):
                message = discover_error.message
            else:
                message = str(initialize_error)
            raise McpInitializeRejectedError(message, initialize_error, discover_error) from discover_error

    async def _initialize(self, transport: McpTransport) -> InitializeResult:
        result = validate_initialize_result(
            await self._request_internal(
                "initialize",
                {
                    "protocolVersion": self.options.protocol_version or LATEST_PROTOCOL_VERSION,
                    "capabilities": self._meta.client_capabilities,
                    "clientInfo": self._meta.client_info,
                },
                timeout_ms=self._connect_timeout_ms(),
                allow_connecting=True,
            )
        )
        if result["protocolVersion"] == STATELESS_PROTOCOL_VERSION:
            raise _StatelessInitializeError("MCP server answered initialize with the stateless protocol revision")
        if result["protocolVersion"] not in SUPPORTED_PROTOCOL_VERSIONS:
            raise RuntimeError(f"MCP server selected unsupported protocol version {result['protocolVersion']}")
        self._publish_session(
            _Session(
                protocol_version=result["protocolVersion"],
                server_info=result["serverInfo"],
                server_capabilities=result["capabilities"],
                instructions=result.get("instructions"),
            )
        )
        transport.set_protocol_version(result["protocolVersion"])
        await self._notify_internal("notifications/initialized", None, allow_connecting=True)
        return result

    async def _discover(self, transport: McpTransport, timeout_ms: float) -> InitializeResult:
        """Speak the stateless revision: no handshake, `server/discover` tells
        what the server offers."""
        # Both in place before the first stateless request is built.
        with self._lock:
            self._stateless = True
        transport.set_protocol_version(STATELESS_PROTOCOL_VERSION)
        result, server_info = validate_discover_result(
            await self._request_internal("server/discover", None, timeout_ms=timeout_ms, allow_connecting=True)
        )
        if STATELESS_PROTOCOL_VERSION not in result["supportedVersions"]:
            # pi prints the array, which JavaScript joins with commas.
            raise RuntimeError(
                f"MCP server supports none of this client's protocol versions: {','.join(result['supportedVersions'])}"
            )
        self._publish_session(
            _Session(
                protocol_version=STATELESS_PROTOCOL_VERSION,
                server_info=server_info,
                server_capabilities=result["capabilities"],
                instructions=result.get("instructions"),
            )
        )
        initialize_result: InitializeResult = {
            "protocolVersion": STATELESS_PROTOCOL_VERSION,
            "capabilities": result["capabilities"],
            "serverInfo": server_info if server_info is not None else {"name": "", "version": ""},
        }
        if "instructions" in result:
            initialize_result["instructions"] = result["instructions"]
        return initialize_result

    def _publish_session(self, session: _Session) -> None:
        with self._lock:
            if self._view.state == "connecting":
                self._view = _View("connecting", session)

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        cancel: CancelToken | None = None,
        timeout_ms: float | None = None,
        on_progress: ProgressListener | None = None,
        on_extension_result: McpExtensionResultHandler | None = None,
    ) -> Awaitable[Any]:
        return self._request_connected(
            method,
            params,
            cancel=cancel,
            timeout_ms=timeout_ms,
            on_progress=on_progress,
            on_extension_result=on_extension_result,
        )

    def notify(self, method: str, params: dict[str, Any] | None = None) -> Awaitable[None]:
        return self._notify_internal(method, params, allow_connecting=False)

    def set_request_handler(self, method: str, handler: RequestHandler) -> Callable[[], None]:
        """Answer requests of `method` from the server: requests a legacy
        server sends, and the input requests of the same method that results
        of the stateless revision ask for (`roots/list`, say)."""
        with self._lock:
            self._request_handlers[method] = handler

        def dispose() -> None:
            with self._lock:
                if self._request_handlers.get(method) is handler:
                    del self._request_handlers[method]

        return dispose

    def on_notification(self, method: str, listener: NotificationListener) -> Callable[[], None]:
        with self._lock:
            listeners = self._notification_listeners.setdefault(method, {})
            listeners[listener] = None

        def dispose() -> None:
            with self._lock:
                listeners.pop(listener, None)
                if not listeners and self._notification_listeners.get(method) is listeners:
                    del self._notification_listeners[method]

        return dispose

    def on_error(self, listener: ErrorListener) -> Callable[[], None]:
        with self._lock:
            self._error_listeners[listener] = None

        def dispose() -> None:
            with self._lock:
                self._error_listeners.pop(listener, None)

        return dispose

    def on_close(self, listener: CloseListener) -> Callable[[], None]:
        """Called once when the connection closes, whether the transport
        dropped or `close()` was called."""
        with self._lock:
            self._close_listeners[listener] = None

        def dispose() -> None:
            with self._lock:
                self._close_listeners.pop(listener, None)

        return dispose

    async def ping(
        self,
        *,
        cancel: CancelToken | None = None,
        timeout_ms: float | None = None,
        on_extension_result: McpExtensionResultHandler | None = None,
    ) -> None:
        """Check that the server answers: `ping`, or `server/discover` on the
        stateless revision, which has no `ping`."""
        await self.request(
            "server/discover" if self._stateless else "ping",
            None,
            cancel=cancel,
            timeout_ms=timeout_ms,
            on_extension_result=on_extension_result,
        )

    async def list_tools(
        self,
        *,
        cancel: CancelToken | None = None,
        timeout_ms: float | None = None,
        on_extension_result: McpExtensionResultHandler | None = None,
    ) -> list[Tool]:
        """Every tool, following `nextCursor` through all pages. On the
        stateless revision over HTTP, tools whose `x-mcp-header` annotations
        are invalid are left out and reported through `on_error`."""
        tools: list[Tool] = await self._list_all(  # type: ignore[assignment]
            "tools/list", "tools", _is_tool, cancel, timeout_ms, on_extension_result
        )
        with self._lock:
            transport = self._transport
        if not self._stateless or transport is None or not transport.sends_headers:
            return tools
        kept: list[Tool] = []
        headers: dict[str, tuple[ToolHeaderBinding, ...]] = {}
        for tool in tools:
            bindings = tool_header_bindings(tool["inputSchema"])
            if bindings.kind == "invalid":
                await self._emit_error(RuntimeError(f'Excluded MCP tool "{tool["name"]}": {bindings.reason}'))
                continue
            if bindings.bindings:
                headers[tool["name"]] = bindings.bindings
            kept.append(tool)
        self._tool_headers = headers
        return kept

    async def list_resources(
        self,
        *,
        cancel: CancelToken | None = None,
        timeout_ms: float | None = None,
        on_extension_result: McpExtensionResultHandler | None = None,
    ) -> list[Resource]:
        """Every resource, following `nextCursor` through all pages."""
        items = await self._list_all(
            "resources/list", "resources", _is_resource, cancel, timeout_ms, on_extension_result
        )
        return [_to_resource(item) for item in items]

    async def list_resources_page(
        self,
        cursor: str | None = None,
        *,
        cancel: CancelToken | None = None,
        timeout_ms: float | None = None,
        on_extension_result: McpExtensionResultHandler | None = None,
    ) -> ListResourcesResult:
        """One page of resources, starting at `cursor`."""
        items, next_cursor = await self._list_page(
            "resources/list", "resources", _is_resource, cursor, cancel, timeout_ms, on_extension_result
        )
        page: ListResourcesResult = {"resources": [_to_resource(item) for item in items]}
        if next_cursor is not None:
            page["nextCursor"] = next_cursor
        return page

    async def list_resource_templates(
        self,
        *,
        cancel: CancelToken | None = None,
        timeout_ms: float | None = None,
        on_extension_result: McpExtensionResultHandler | None = None,
    ) -> list[ResourceTemplate]:
        """Every resource template, following `nextCursor` through all pages."""
        items = await self._list_all(
            "resources/templates/list",
            "resourceTemplates",
            _is_resource_template,
            cancel,
            timeout_ms,
            on_extension_result,
        )
        return [_to_resource_template(item) for item in items]

    async def list_resource_templates_page(
        self,
        cursor: str | None = None,
        *,
        cancel: CancelToken | None = None,
        timeout_ms: float | None = None,
        on_extension_result: McpExtensionResultHandler | None = None,
    ) -> ListResourceTemplatesResult:
        """One page of resource templates, starting at `cursor`."""
        items, next_cursor = await self._list_page(
            "resources/templates/list",
            "resourceTemplates",
            _is_resource_template,
            cursor,
            cancel,
            timeout_ms,
            on_extension_result,
        )
        page: ListResourceTemplatesResult = {"resourceTemplates": [_to_resource_template(item) for item in items]}
        if next_cursor is not None:
            page["nextCursor"] = next_cursor
        return page

    async def read_resource(
        self,
        uri: str,
        *,
        cancel: CancelToken | None = None,
        timeout_ms: float | None = None,
        on_extension_result: McpExtensionResultHandler | None = None,
    ) -> ReadResourceResult:
        return _validate_read_resource_result(
            await self.request(
                "resources/read",
                {"uri": uri},
                cancel=cancel,
                timeout_ms=timeout_ms,
                on_extension_result=on_extension_result,
            )
        )

    async def call_tool(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        *,
        cancel: CancelToken | None = None,
        timeout_ms: float | None = None,
        on_progress: ProgressListener | None = None,
        on_extension_result: McpExtensionResultHandler | None = None,
    ) -> CallToolResult:
        """Call a tool. On the stateless revision, arguments the tool marks
        with `x-mcp-header` go into `Mcp-Param-*` headers too; when the server
        reports that they do not match, the tools are listed again for their
        current annotations and the call is sent once more."""
        params: dict[str, Any] = {"name": name}
        if args is not None:
            params["arguments"] = args

        async def call() -> CallToolResult:
            bindings = self._tool_headers.get(name)
            headers = tool_param_headers(bindings, args) if bindings else None
            return _validate_call_tool_result(
                await self._request_connected(
                    "tools/call",
                    params,
                    cancel=cancel,
                    timeout_ms=timeout_ms,
                    on_progress=on_progress,
                    on_extension_result=on_extension_result,
                    headers=headers,
                )
            )

        try:
            return await call()
        except McpError as error:
            if not (self._stateless and error.code == HEADER_MISMATCH_ERROR_CODE):
                raise
        await self.list_tools(cancel=cancel)
        return await call()

    async def listen(self, filter: SubscriptionFilter, *, cancel: CancelToken | None = None) -> McpSubscription:
        """Open a `subscriptions/listen` stream of a server on the stateless
        revision, which delivers the notifications `filter` names to
        `on_notification` listeners. Returns once the server acknowledged it;
        servers of earlier revisions send their notifications without one."""
        if not self._stateless:
            raise RuntimeError("subscriptions/listen needs a server on the stateless revision")
        subscription = _Subscription()
        close = subscription.close_token
        unlink = cancel.on_cancel(lambda _reason: close.cancel()) if cancel is not None else None
        # pi does not await the request either: it settles `closed` on its own.
        tonio.spawn.without_tracking(self._hold_subscription(subscription, filter, unlink))
        try:
            await tonio.Waiter.any(subscription.acknowledged, subscription.closed)
        except BaseException:
            # pidrei-only: the caller was cancelled while waiting; nobody
            # would ever close the subscription, so it is closed here.
            close.cancel()
            raise
        # An acknowledgement delivered before the end counts, as in pi.
        if subscription.acknowledged.is_set():
            return McpSubscription(subscription.notifications.fetch(), subscription)
        failure = subscription.failure.fetch()
        if failure is not None:
            raise failure
        raise RuntimeError("MCP subscription ended before the server acknowledged it")

    async def _hold_subscription(
        self, subscription: _Subscription, filter: SubscriptionFilter, unlink: Callable[[], None] | None
    ) -> None:
        """Run the `subscriptions/listen` request until it settles. The server
        ends a subscription with a result or `notifications/cancelled`; the
        client by cancelling it (`close()`, which fails the request with
        `McpAbortError`). Anything else is a failure `closed` raises."""
        failure: Exception | None = None
        try:
            await self._request_internal(
                "subscriptions/listen",
                {"notifications": filter},
                cancel=subscription.close_token,
                timeout_ms=math.inf,
                allow_connecting=False,
                subscription=subscription,
            )
        except Exception as error:
            if error is not subscription.end_error and not isinstance(error, McpAbortError):
                failure = error
        finally:
            if unlink is not None:
                unlink()
            subscription.failure.store(failure)
            subscription.closed.set()

    async def close(self) -> None:
        with self._lock:
            transport = self._transport
            self._transport = None
            disposers, self._disposers = self._disposers, []
        for dispose in disposers:
            dispose()
        await self._mark_closed(McpConnectionClosedError())
        if transport is not None:
            await transport.close()

    async def _close_quietly(self) -> None:
        try:
            await self.close()
        except Exception:
            pass

    async def _list_page(
        self,
        method: str,
        key: str,
        is_item: Callable[[dict[str, Any]], bool],
        cursor: str | None,
        cancel: CancelToken | None,
        timeout_ms: float | None,
        on_extension_result: McpExtensionResultHandler | None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        params = None if cursor is None else {"cursor": cursor}
        return _validate_list_page(
            method,
            key,
            await self.request(
                method, params, cancel=cancel, timeout_ms=timeout_ms, on_extension_result=on_extension_result
            ),
            is_item,
        )

    async def _list_all(
        self,
        method: str,
        key: str,
        is_item: Callable[[dict[str, Any]], bool],
        cancel: CancelToken | None,
        timeout_ms: float | None,
        on_extension_result: McpExtensionResultHandler | None,
    ) -> list[dict[str, Any]]:
        """Every item of a paginated list method."""
        items: list[dict[str, Any]] = []
        cursors: set[str] = set()
        cursor: str | None = None
        for _page in range(MAX_LIST_PAGES):
            page_items, next_cursor = await self._list_page(
                method, key, is_item, cursor, cancel, timeout_ms, on_extension_result
            )
            items.extend(page_items)
            if next_cursor is None:
                return items
            if next_cursor in cursors:
                raise RuntimeError(f"MCP {method} returned duplicate cursor: {next_cursor}")
            cursors.add(next_cursor)
            cursor = next_cursor
        raise RuntimeError(f"MCP {method} exceeded {MAX_LIST_PAGES} pages")

    async def _request_connected(
        self,
        method: str,
        params: dict[str, Any] | None,
        *,
        cancel: CancelToken | None,
        timeout_ms: float | None,
        on_progress: ProgressListener | None,
        on_extension_result: McpExtensionResultHandler | None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        """A request on the connection. On the stateless revision, a result
        that asks for input is answered with the handlers of the input
        requests' methods, and one of an extension result type with
        `on_extension_result`; the request is sent again with the answers
        until it completes. Every attempt is a new JSON-RPC request."""
        if not self._stateless:
            return await self._request_internal(
                method,
                params,
                cancel=cancel,
                timeout_ms=timeout_ms,
                on_progress=on_progress,
                headers=headers,
                allow_connecting=False,
            )
        answers: dict[str, Any] = {}
        round_index = 0
        while True:
            response = await self._request_internal(
                method,
                {**(params or {}), **answers},
                cancel=cancel,
                timeout_ms=timeout_ms,
                on_progress=on_progress,
                headers=headers,
                allow_connecting=False,
            )
            result = read_stateless_result(method, response)
            if result.kind == "complete":
                return result.result
            if round_index + 1 >= MAX_INPUT_ROUNDS:
                raise RuntimeError(f"MCP {method} still asks for input after {MAX_INPUT_ROUNDS} rounds")
            answers = await self._answer_result(method, result, cancel, on_extension_result)
            round_index += 1

    async def _answer_result(
        self,
        method: str,
        result: StatelessInputRequired | StatelessExtension,
        cancel: CancelToken | None,
        on_extension_result: McpExtensionResultHandler | None,
    ) -> dict[str, Any]:
        """The params that answer a result asking for more, which the request
        is sent again with."""
        context = RequestContext(cancel if cancel is not None else CancelToken())
        if result.kind == "extension":
            if on_extension_result is None:
                raise _invalid(f"Unsupported MCP {method} result type: {result.result_type}")
            answer = await on_extension_result(result.result, context)
            return {"requestState": answer["requestState"]}
        if method not in INPUT_METHODS:
            raise RuntimeError(f"MCP {method} result asks for input, which it may not")
        answers: dict[str, Any] = {"inputResponses": await self._answer_input_requests(result.input_requests, context)}
        if result.request_state is not None:
            answers["requestState"] = result.request_state
        return answers

    async def _answer_input_requests(
        self, requests: dict[str, InputRequest], context: RequestContext
    ) -> dict[str, Any]:
        responses: dict[str, Any] = {}
        for key, request in requests.items():
            with self._lock:
                handler = self._request_handlers.get(request["method"])
            if handler is None:
                raise RuntimeError(f"MCP server asked for input this client does not provide: {request['method']}")
            response = await handler(request.get("params"), context)
            responses[key] = {} if response is None else response
        return responses

    def _request_timeout_ms(self) -> float:
        timeout_ms = self.options.request_timeout_ms
        return timeout_ms if timeout_ms is not None else DEFAULT_REQUEST_TIMEOUT_MS

    def _connect_timeout_ms(self) -> float:
        timeout_ms = self.options.connect_timeout_ms
        return timeout_ms if timeout_ms is not None else self._request_timeout_ms()

    async def _request_internal(
        self,
        method: str,
        params: dict[str, Any] | None,
        *,
        cancel: CancelToken | None = None,
        timeout_ms: float | None = None,
        on_progress: ProgressListener | None = None,
        headers: dict[str, str] | None = None,
        subscription: _Subscription | None = None,
        allow_connecting: bool,
    ) -> Any:
        # The spec forbids cancelling `initialize`.
        cancellable = method != "initialize"
        with self._lock:
            transport = self._require_transport_locked(allow_connecting)
            if cancel is not None and cancel.cancelled:
                raise McpAbortError()
            request_id = self._next_request_id
            self._next_request_id += 1
            if subscription is not None:
                # pi's `onId`: known before anything of the request can come back.
                self._subscriptions[request_id] = subscription
            progress_token = request_id if on_progress is not None else None
            meta_params = with_stateless_meta(params, self._meta) if self._stateless else params
            request_params = meta_params
            if progress_token is not None:
                meta = meta_params.get("_meta") if meta_params is not None else None
                request_params = {
                    **(meta_params or {}),
                    "_meta": {**(meta if is_object(meta) else {}), "progressToken": progress_token},
                }
            message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
            if request_params is not None:
                message["params"] = request_params
            entry = _Pending(
                timeout_ms if timeout_ms is not None else self._request_timeout_ms(),
                cancellable,
                on_progress,
                progress_token,
            )
            self._pending[request_id] = entry
            if progress_token is not None:
                self._progress_requests[progress_token] = request_id
            self._arm_timeout_locked(request_id, entry)
            # As pi, `headers` only when there are some.
            if headers is None:
                sent = transport.send(message, cancel=entry.send_cancel)  # type: ignore[arg-type]
            else:
                sent = transport.send(message, cancel=entry.send_cancel, headers=headers)  # type: ignore[arg-type]

        if cancel is not None:
            # Outside the lock: a token that already fired runs this at once.
            unsubscribe: Callable[[], None] | None = cancel.on_cancel(
                lambda reason: self._cancel_pending(
                    request_id, McpAbortError(), notify_server=cancellable, reason=str(reason)
                )
            )
            with self._lock:
                if self._pending.get(request_id) is entry:
                    entry.unsubscribe, unsubscribe = unsubscribe, None
            if unsubscribe is not None:
                unsubscribe()

        if sent.done:
            if sent.error is not None:
                self._cancel_pending(request_id, sent.error, notify_server=False)
        else:
            tonio.spawn.without_tracking(self._watch_request_send(request_id, sent))

        try:
            await entry.settled.wait()
        finally:
            if not entry.settled.is_set():
                # The caller was cancelled while waiting: the request is
                # abandoned, so the server is told and the entry dropped
                # (synchronously, on a cancelled chain).
                self._cancel_pending(request_id, McpAbortError(), notify_server=cancellable)
        failed, value = entry.outcome
        if failed:
            raise value
        return value

    async def _watch_request_send(self, request_id: JsonRpcId, sent: SendResult) -> None:
        try:
            await sent
        except Exception as error:
            self._cancel_pending(request_id, error, notify_server=False)

    async def _notify_internal(self, method: str, params: dict[str, Any] | None, *, allow_connecting: bool) -> None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        with self._lock:
            sent = self._require_transport_locked(allow_connecting).send(message)  # type: ignore[arg-type]
        await sent

    def _require_transport_locked(self, allow_connecting: bool) -> McpTransport:
        state = self._view.state
        if self._transport is not None and (state == "connected" or (allow_connecting and state == "connecting")):
            return self._transport
        raise McpConnectionClosedError(f"MCP client is {state}")

    async def _handle_message(self, message: JsonRpcMessage) -> None:
        if is_json_rpc_response(message):
            await self._handle_response(message)
            return
        if is_json_rpc_request(message):
            self._handle_request(message)
            return
        if is_json_rpc_notification(message):
            await self._handle_notification(message["method"], message.get("params"))
            return
        await self._emit_error(McpError(JSON_RPC_ERROR_CODES.invalid_request, "Received invalid JSON-RPC message"))

    async def _handle_response(self, message: Any) -> None:
        request_id = normalize_own_request_id(message["id"])
        with self._lock:
            entry = self._pending.get(request_id)
            if entry is not None:
                self._remove_pending_locked(request_id, entry)
        if entry is None:
            await self._emit_error(
                RuntimeError(f"Received response for unknown MCP request {js_string(message['id'])}")
            )
            return
        if "error" in message:
            error = message["error"]
            _settle(entry, True, McpError(error["code"], error["message"], error.get("data")))
        else:
            _settle(entry, False, message["result"])

    def _handle_request(self, message: Any) -> None:
        """Runs the handler detached. The request's cancel token is registered
        here, before the next message is handled, so a `notifications/cancelled`
        right behind the request finds it."""
        with self._lock:
            transport = self._transport
            if transport is None:
                return
            handler = self._request_handlers.get(message["method"])
            token = None
            if handler is not None:
                token = CancelToken()
                self._incoming[message["id"]] = token
        if handler is None or token is None:
            tonio.spawn.without_tracking(
                self._send_or_report(
                    transport,
                    {
                        "jsonrpc": "2.0",
                        "id": message["id"],
                        "error": {
                            "code": JSON_RPC_ERROR_CODES.method_not_found,
                            "message": f"Method not found: {message['method']}",
                        },
                    },
                )
            )
            return
        tonio.spawn.without_tracking(self._serve_request(transport, handler, token, message))

    async def _serve_request(
        self, transport: McpTransport, handler: RequestHandler, token: CancelToken, message: Any
    ) -> None:
        request_id = message["id"]
        try:
            result = await handler(message.get("params"), RequestContext(token))
            await transport.send({"jsonrpc": "2.0", "id": request_id, "result": {} if result is None else result})
        except Exception as error:
            if isinstance(error, McpError):
                response_error: dict[str, Any] = {"code": error.code, "message": error.message}
                if error.data is not None:
                    response_error["data"] = error.data
            else:
                response_error = {"code": JSON_RPC_ERROR_CODES.internal_error, "message": str(error)}
            await self._send_or_report(transport, {"jsonrpc": "2.0", "id": request_id, "error": response_error})
        finally:
            with self._lock:
                if self._incoming.get(request_id) is token:
                    del self._incoming[request_id]

    async def _send_or_report(self, transport: McpTransport, message: dict[str, Any]) -> None:
        try:
            await transport.send(message)  # type: ignore[arg-type]
        except Exception as error:
            await self._emit_error(error)

    async def _handle_notification(self, method: str, params: Any) -> None:
        if method == "notifications/progress":
            await self._handle_progress(params)
        elif method == "notifications/cancelled":
            self._handle_cancelled(params)
        elif method == "notifications/subscriptions/acknowledged":
            subscription = self._subscription_of(params)
            if subscription is not None:
                subscription.acknowledge(read_subscription_filter(params))
        with self._lock:
            listeners = list(self._notification_listeners.get(method, ()))
        for listener in listeners:
            try:
                await listener(params)
            except Exception as error:
                await self._emit_error(error)

    async def _handle_progress(self, params: Any) -> None:
        if (
            not is_object(params)
            or not is_json_rpc_id(params.get("progressToken"))
            or not is_number(params.get("progress"))
        ):
            return
        with self._lock:
            request_id = self._progress_requests.get(normalize_own_request_id(params["progressToken"]))
            entry = self._pending.get(request_id) if request_id is not None else None
            if request_id is None or entry is None:
                return
            self._arm_timeout_locked(request_id, entry)
            on_progress = entry.on_progress
        if on_progress is None:
            return
        try:
            await on_progress(params)
        except Exception as error:
            await self._emit_error(error)

    def _handle_cancelled(self, params: Any) -> None:
        """Servers cancel requests they sent, and on the stateless revision end
        subscriptions this way."""
        if not is_object(params) or not is_json_rpc_id(params.get("requestId")):
            return
        subscription_id = normalize_own_request_id(params["requestId"])
        with self._lock:
            token = self._incoming.get(params["requestId"])
            subscription = self._subscriptions.get(subscription_id)
        if token is not None:
            reason = params.get("reason")
            token.cancel(AbortError(reason) if isinstance(reason, str) else None)
        if subscription is not None:
            # Ended by the server: its request fails with the subscription's
            # own end error, unless something settled it first.
            self._cancel_pending(subscription_id, subscription.end_error, notify_server=False)

    def _subscription_of(self, params: Any) -> _Subscription | None:
        subscription_id = subscription_id_of(params)
        if not is_json_rpc_id(subscription_id):
            return None
        with self._lock:
            return self._subscriptions.get(normalize_own_request_id(subscription_id))

    def _arm_timeout_locked(self, request_id: JsonRpcId, entry: _Pending) -> None:
        if entry.timer is not None:
            entry.timer.cancel()
            entry.timer = None
        entry.generation = None
        if not math.isfinite(entry.timeout_ms) or entry.timeout_ms <= 0:
            return
        generation = object()
        entry.generation = generation
        entry.timer = timers.Timeout(
            entry.timeout_ms,
            lambda: self._cancel_pending(
                request_id,
                McpTimeoutError(entry.timeout_ms),
                notify_server=entry.cancellable,
                reason="Request timed out",
                generation=generation,
            ),
        )

    def _cancel_pending(
        self,
        request_id: JsonRpcId,
        error: Exception,
        *,
        notify_server: bool,
        reason: str | None = None,
        generation: object | None = None,
    ) -> None:
        """Fail a pending request (abort, timeout, failed send, abandoned
        caller) and, when asked, tell the server. Synchronous: it runs from
        timers, token callbacks and cancelled chains."""
        sent = None
        with self._lock:
            entry = self._pending.get(request_id)
            if entry is None or (generation is not None and entry.generation is not generation):
                return
            self._remove_pending_locked(request_id, entry)
            if notify_server and self._transport is not None:
                params: dict[str, Any] = {"requestId": request_id}
                if reason:
                    params["reason"] = reason
                sent = self._transport.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": params})
        _settle(entry, True, error)
        if sent is not None:
            self._report_send_failure(sent)

    def _report_send_failure(self, sent: SendResult) -> None:
        if sent.done:
            if sent.error is not None:
                tonio.spawn.without_tracking(self._emit_error(sent.error))
            return

        async def watch() -> None:
            try:
                await sent
            except Exception as error:
                await self._emit_error(error)

        tonio.spawn.without_tracking(watch())

    def _remove_pending_locked(self, request_id: JsonRpcId, entry: _Pending) -> None:
        del self._pending[request_id]
        # A settled `subscriptions/listen` is no subscription any more: what
        # the next delivery brings for it finds nothing (pi drops it from its
        # map before the next message is handled).
        self._subscriptions.pop(request_id, None)
        if entry.timer is not None:
            entry.timer.cancel()
            entry.timer = None
        entry.generation = None
        if entry.progress_token is not None:
            self._progress_requests.pop(entry.progress_token, None)
        if entry.unsubscribe is not None:
            entry.unsubscribe()
            entry.unsubscribe = None
        entry.send_cancel.cancel()

    def _handle_transport_close(self) -> Awaitable[None]:
        return self._mark_closed(McpConnectionClosedError())

    async def _mark_closed(self, error: Exception) -> None:
        """Idempotent: fails in-flight requests, cancels the server requests
        being served, and flips the state; the close listeners run once."""
        with self._lock:
            was_closed = self._view.state == "closed"
            self._view = _View("closed", self._view.session)
            pending = list(self._pending.items())
            for request_id, entry in pending:
                self._remove_pending_locked(request_id, entry)
            incoming = list(self._incoming.values())
            self._incoming.clear()
            listeners = [] if was_closed else list(self._close_listeners)
        for _request_id, entry in pending:
            _settle(entry, True, error)
        for token in incoming:
            token.cancel(error)
        for listener in listeners:
            try:
                await listener()
            except Exception as listener_error:
                await self._emit_error(listener_error)

    async def _emit_error(self, error: Exception) -> None:
        with self._lock:
            listeners = list(self._error_listeners)
        for listener in listeners:
            try:
                await listener(error)
            except Exception:
                # Nowhere left to report it (pi lets it escape as an uncaught exception).
                pass

    async def _answer_roots(self, _params: Any, _context: RequestContext) -> dict[str, Any]:
        roots = self.options.roots
        listed = await roots() if callable(roots) else roots
        return {"roots": list(listed or ())}


async def _answer_ping(_params: Any, _context: RequestContext) -> dict[str, Any]:
    return {}


def _settle(entry: _Pending, failed: bool, value: Any) -> None:
    """Called by whoever removed the entry from the pending map, so exactly
    once per entry."""
    entry.outcome = (failed, value)
    entry.settled.set()
