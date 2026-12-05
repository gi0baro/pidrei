"""Mirror of pi mcp test/client.test.ts.

Delivery is real parallelism here: a message one side sends reaches the
other on its own delivery coroutine, after `send` returned. Where pi asserts
right after a send (one microtask later), these tests wait for the server
to have received the message, through an Event its listener sets.

A request pi's fake server never answers (`new Promise(() => {})`) is one
whose handler waits for the test's `release` and then answers nothing
(`NO_ANSWER`), so no handler outlives its test.
"""

import threading
from typing import Any

import pytest
import tonio.colored as tonio
from fake_timers import fake_timers

from pidrei_mcp import (
    LATEST_PROTOCOL_VERSION,
    McpAbortError,
    McpClient,
    McpConnectionClosedError,
    McpError,
    McpInitializeRejectedError,
    McpTimeoutError,
)
from pidrei_mcp.protocol.jsonrpc import stringify
from pidrei_mcp.testing import InMemoryTransport, create_in_memory_transport_pair
from pidrei_utils.cancel import AbortError, CancelToken


_WAIT_S = 5.0
# What a handler returns for a request the server never answers (pi's `new Promise(() => {})`).
NO_ANSWER = object()


class FakeServer:
    def __init__(self, transport: InMemoryTransport) -> None:
        self.transport = transport
        self.messages: list[dict[str, Any]] = []
        self.handlers: dict[str, Any] = {}
        self.closed = tonio.Event()
        self._lock = threading.Lock()
        self._arrived = tonio.Event()

    def set_handler(self, method: str, handler) -> None:
        self.handlers[method] = handler

    async def on_message(self, message: dict[str, Any]) -> None:
        with self._lock:
            self.messages.append(message)
        self._arrived.set()
        if "id" not in message or "method" not in message:
            return
        tonio.spawn.without_tracking(self._answer(message, self.handlers.get(message["method"])))

    async def on_close(self) -> None:
        self.closed.set()

    async def _answer(self, request: dict[str, Any], handler) -> None:
        try:
            if handler is None:
                raise McpError(-32601, f"Method not found: {request['method']}")
            result = await handler(request)
            if result is NO_ANSWER:
                return
            await self.transport.send({"jsonrpc": "2.0", "id": request["id"], "result": result})
        except Exception as error:
            mcp_error = error if isinstance(error, McpError) else McpError(-32603, str(error))
            response_error = {"code": mcp_error.code, "message": mcp_error.message}
            if mcp_error.data is not None:
                response_error["data"] = mcp_error.data
            await self.transport.send({"jsonrpc": "2.0", "id": request["id"], "error": response_error})

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.messages)

    async def wait_for(self, predicate) -> dict[str, Any]:
        """The first message received that matches `predicate`."""
        deadline = tonio.time.time() + _WAIT_S
        while True:
            self._arrived.clear()
            for message in self.snapshot():
                if predicate(message):
                    return message
            remaining = deadline - tonio.time.time()
            if remaining <= 0:
                raise AssertionError(f"server never received the message; got {self.snapshot()}")
            await self._arrived.wait(remaining)


async def create_server() -> tuple[InMemoryTransport, FakeServer]:
    client_transport, server_transport = create_in_memory_transport_pair()
    server = FakeServer(server_transport)
    server_transport.on_message(server.on_message)
    server_transport.on_close(server.on_close)
    await server_transport.start()

    async def initialize(_request):
        return {
            "protocolVersion": LATEST_PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": True}},
            "serverInfo": {"name": "test-server", "version": "1.0.0"},
            "instructions": "Use test tools.",
        }

    server.set_handler("initialize", initialize)
    return client_transport, server


async def connect() -> tuple[McpClient, FakeServer]:
    client_transport, server = await create_server()
    client = McpClient(name="test-client", version="2.0.0")
    await client.connect(client_transport)
    return client, server


def is_method(method: str):
    return lambda message: message.get("method") == method


def _hang(release: tonio.Event):
    async def handler(_request):
        await release.wait()
        return {"content": []}

    return handler


@pytest.mark.tonio
async def test_initializes_the_connection_before_exposing_server_information():
    client, server = await connect()
    assert client.connection_state == "connected"
    assert client.protocol_version == LATEST_PROTOCOL_VERSION
    assert client.server_info == {"name": "test-server", "version": "1.0.0"}
    assert client.server_capabilities == {"tools": {"listChanged": True}}
    assert client.instructions == "Use test tools."
    await server.wait_for(is_method("notifications/initialized"))
    assert server.snapshot() == [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": LATEST_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "test-client", "version": "2.0.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
    ]
    await client.close()


@pytest.mark.tonio
async def test_paginates_tools_and_preserves_protocol_tool_definitions():
    client, server = await connect()

    async def list_tools(request):
        cursor = (request.get("params") or {}).get("cursor")
        if cursor is None:
            return {
                "tools": [{"name": "search", "description": "Search", "inputSchema": {"type": "object"}}],
                "nextCursor": "page-2",
            }
        return {
            "tools": [
                {
                    "name": "read",
                    "inputSchema": {"type": "object"},
                    "outputSchema": {"type": "object"},
                    "annotations": {"readOnlyHint": True},
                }
            ],
            # Some servers end pagination with an empty cursor instead of omitting it.
            "nextCursor": "",
        }

    server.set_handler("tools/list", list_tools)
    assert await client.list_tools() == [
        {"name": "search", "description": "Search", "inputSchema": {"type": "object"}},
        {
            "name": "read",
            "inputSchema": {"type": "object"},
            "outputSchema": {"type": "object"},
            "annotations": {"readOnlyHint": True},
        },
    ]
    await client.close()


@pytest.mark.tonio
async def test_lists_and_reads_resources():
    client, server = await connect()

    async def list_resources(request):
        if (request.get("params") or {}).get("cursor") is None:
            return {"resources": [{"uri": "file:///a", "name": "a", "mimeType": "text/plain"}], "nextCursor": "2"}
        return {"resources": [{"uri": "file:///b"}]}

    async def list_templates(_request):
        return {"resourceTemplates": [{"uriTemplate": "repo://{owner}/{repo}", "name": "repo"}]}

    async def read(request):
        return {"contents": [{"uri": request["params"]["uri"], "text": "hello"}]}

    server.set_handler("resources/list", list_resources)
    server.set_handler("resources/templates/list", list_templates)
    server.set_handler("resources/read", read)
    # A missing name falls back to the URI.
    assert await client.list_resources() == [
        {"uri": "file:///a", "name": "a", "mimeType": "text/plain"},
        {"uri": "file:///b", "name": "file:///b"},
    ]
    assert await client.list_resource_templates() == [{"uriTemplate": "repo://{owner}/{repo}", "name": "repo"}]
    # Single pages pass the cursor through.
    assert await client.list_resources_page() == {
        "resources": [{"uri": "file:///a", "name": "a", "mimeType": "text/plain"}],
        "nextCursor": "2",
    }
    assert await client.list_resources_page("2") == {"resources": [{"uri": "file:///b", "name": "file:///b"}]}
    assert await client.read_resource("file:///a") == {"contents": [{"uri": "file:///a", "text": "hello"}]}

    async def read_broken(_request):
        return {"contents": [{"uri": "file:///a"}]}

    async def list_broken(_request):
        return {"resources": [{"name": "no uri"}]}

    server.set_handler("resources/read", read_broken)
    with pytest.raises(McpError, match="Invalid contents in MCP resources/read result"):
        await client.read_resource("file:///a")
    server.set_handler("resources/list", list_broken)
    with pytest.raises(McpError, match="Invalid entry in MCP resources/list result"):
        await client.list_resources()
    await client.close()


@pytest.mark.tonio
async def test_returns_structured_tool_content_and_surfaces_json_rpc_errors():
    client, server = await connect()

    async def call(request):
        params = request["params"]
        if params["name"] == "fail":
            raise McpError(1234, "tool failed", {"retryable": False})
        return {
            "content": [{"type": "text", "text": "ok"}],
            "structuredContent": {"count": params["arguments"]["count"]},
        }

    server.set_handler("tools/call", call)
    assert await client.call_tool("count", {"count": 3}) == {
        "content": [{"type": "text", "text": "ok"}],
        "structuredContent": {"count": 3},
    }
    with pytest.raises(McpError) as caught:
        await client.call_tool("fail")
    assert (caught.value.code, caught.value.message, caught.value.data) == (1234, "tool failed", {"retryable": False})
    await client.close()


@pytest.mark.tonio
async def test_renews_the_timeout_on_progress():
    with fake_timers() as fake:
        client, server = await connect()
        release = tonio.Event()
        server.set_handler("tools/call", _hang(release))
        progress = []
        progressed = tonio.Event()

        async def on_progress(notification):
            progress.append(notification)
            progressed.set()

        call = tonio.spawn(client.call_tool("slow", {}, timeout_ms=50, on_progress=on_progress))
        request = await server.wait_for(is_method("tools/call"))
        token = request["params"]["_meta"]["progressToken"]
        fake.advance(40)
        await server.transport.send(
            {
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {"progressToken": token, "progress": 1, "total": 2},
            }
        )
        await progressed.wait(_WAIT_S)
        # 80 ms since the request, 40 since the progress renewed its 50 ms timeout.
        fake.advance(40)
        release.set()
        assert await call == {"content": []}
        assert progress == [{"progressToken": 2, "progress": 1, "total": 2}]
        await client.close()


@pytest.mark.tonio
async def test_cancels_aborted_and_timed_out_requests():
    client, server = await connect()
    release = tonio.Event()
    server.set_handler("tools/call", _hang(release))
    try:
        cancel = CancelToken()

        async def abort_once_received():
            await server.wait_for(is_method("tools/call"))
            cancel.cancel(AbortError("stop"))

        tonio.spawn.without_tracking(abort_once_received())
        with pytest.raises(McpAbortError):
            await client.call_tool("wait", {}, cancel=cancel)
        assert await server.wait_for(is_method("notifications/cancelled")) == {
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"requestId": 2, "reason": "stop"},
        }

        with pytest.raises(McpTimeoutError):
            await client.call_tool("wait", {}, timeout_ms=5)
    finally:
        release.set()
        await client.close()


@pytest.mark.tonio
async def test_reports_transport_errors_without_failing_pending_requests():
    client_transport, server = await create_server()
    client = McpClient(name="test-client", version="1.0.0")
    await client.connect(client_transport)
    errors = []

    async def on_error(error):
        errors.append(error)

    client.on_error(on_error)
    release = tonio.Event()
    server.set_handler("tools/call", _hang(release))

    async def stray_line_then_respond():
        await server.wait_for(is_method("tools/call"))
        client_transport.emit_error(RuntimeError("stray log line"))
        release.set()

    tonio.spawn.without_tracking(stray_line_then_respond())
    assert await client.call_tool("wait") == {"content": []}
    # The error was delivered before the response, which comes after it.
    assert [str(error) for error in errors] == ["stray log line"]
    await client.close()


@pytest.mark.tonio
async def test_accepts_servers_that_answer_with_an_older_protocol_version():
    client_transport, server = await create_server()

    async def old(_request):
        return {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "serverInfo": {"name": "old-server", "version": "0.1.0"},
        }

    server.set_handler("initialize", old)
    client = McpClient(name="test-client", version="1.0.0")
    await client.connect(client_transport)
    assert client.protocol_version == "2024-11-05"
    await client.close()

    unsupported_transport, unsupported = await create_server()

    async def ancient(_request):
        return {
            "protocolVersion": "1999-01-01",
            "capabilities": {},
            "serverInfo": {"name": "ancient-server", "version": "0.1.0"},
        }

    unsupported.set_handler("initialize", ancient)
    rejected = McpClient(name="test-client", version="1.0.0")
    with pytest.raises(Exception, match="unsupported protocol version"):
        await rejected.connect(unsupported_transport)
    assert rejected.connection_state == "closed"


@pytest.mark.tonio
async def test_defaults_missing_tool_result_content_to_an_empty_list():
    client, server = await connect()

    async def structured(_request):
        return {"structuredContent": {"ok": True}}

    async def broken(_request):
        return {"content": "not a list"}

    server.set_handler("tools/call", structured)
    assert await client.call_tool("structured") == {"content": [], "structuredContent": {"ok": True}}
    server.set_handler("tools/call", broken)
    with pytest.raises(McpError, match="Invalid MCP tools/call result"):
        await client.call_tool("broken")
    await client.close()


# pi #10416: MCP 2026-07-28 allows any JSON value as structured content.
@pytest.mark.tonio
async def test_accepts_structured_content_that_is_not_an_object():
    client, server = await connect()
    for structured_content in ([{"id": 1}, {"id": 2}], None, "text", 3, False):

        async def structured(_request, structured_content=structured_content):
            return {"content": [], "structuredContent": structured_content}

        server.set_handler("tools/call", structured)
        assert await client.call_tool("structured") == {"content": [], "structuredContent": structured_content}
    await client.close()


@pytest.mark.tonio
async def test_does_not_send_notifications_cancelled_for_a_timed_out_initialize():
    client_transport, server = await create_server()
    release = tonio.Event()

    async def hang(_request):
        await release.wait()
        return {}

    server.set_handler("initialize", hang)
    try:
        client = McpClient(name="test-client", version="1.0.0", request_timeout_ms=5)
        with pytest.raises(McpTimeoutError):
            await client.connect(client_transport)
        # The failed connect closed the transport; the server sees the close
        # only after every message sent before it.
        await server.closed.wait(_WAIT_S)
        assert server.closed.is_set()
        assert not any(message.get("method") == "notifications/cancelled" for message in server.snapshot())
    finally:
        release.set()


@pytest.mark.tonio
async def test_notifies_close_listeners_once_when_the_transport_drops():
    client, server = await connect()
    calls = []
    closed = tonio.Event()

    async def on_close():
        calls.append(None)
        closed.set()

    client.on_close(on_close)
    release = tonio.Event()
    server.set_handler("tools/call", _hang(release))
    try:

        async def drop_once_received():
            await server.wait_for(is_method("tools/call"))
            await server.transport.close()

        tonio.spawn.without_tracking(drop_once_received())
        with pytest.raises(McpConnectionClosedError, match="MCP connection closed"):
            await client.call_tool("wait")
        assert client.connection_state == "closed"
        await closed.wait(_WAIT_S)
        await client.close()
        assert len(calls) == 1
    finally:
        release.set()


@pytest.mark.tonio
async def test_answers_roots_list_and_dispatches_notifications():
    client_transport, server = await create_server()
    client = McpClient(name="test-client", version="1.0.0", roots=[{"uri": "file:///workspace", "name": "workspace"}])
    await client.connect(client_transport)
    changed = []
    notified = tonio.Event()

    async def on_changed(params):
        changed.append(params)
        notified.set()

    client.on_notification("notifications/tools/list_changed", on_changed)
    await server.transport.send({"jsonrpc": "2.0", "id": "roots", "method": "roots/list"})
    await server.transport.send({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
    assert await server.wait_for(lambda message: message.get("id") == "roots") == {
        "jsonrpc": "2.0",
        "id": "roots",
        "result": {"roots": [{"uri": "file:///workspace", "name": "workspace"}]},
    }
    await notified.wait(_WAIT_S)
    assert changed == [None]
    await client.close()


@pytest.mark.tonio
async def test_a_request_whose_caller_is_cancelled_is_cancelled_on_the_server():
    """pidrei-only: a coroutine awaiting a request can be cancelled by its
    scope, which pi has no counterpart for. The request is abandoned: the
    server is told, and the entry is gone, so a late answer is unknown."""
    client, server = await connect()
    release = tonio.Event()
    server.set_handler("tools/call", _hang(release))
    errors = []
    reported = tonio.Event()

    async def on_error(error):
        errors.append(str(error))
        reported.set()

    client.on_error(on_error)
    try:
        async with tonio.scope(cancel_on_exc=True) as scope:
            scope.spawn(client.call_tool("wait"))
            await server.wait_for(is_method("tools/call"))
            scope.cancel()
        assert await server.wait_for(is_method("notifications/cancelled")) == {
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"requestId": 2},
        }
        await server.transport.send({"jsonrpc": "2.0", "id": 2, "result": {"content": []}})
        await reported.wait(_WAIT_S)
        assert errors == ["Received response for unknown MCP request 2"]
    finally:
        release.set()
        await client.close()


STATELESS_META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientInfo": {"name": "test-client", "version": "1.0.0"},
    "io.modelcontextprotocol/clientCapabilities": {"roots": {}},
}
_ROOTS = [{"uri": "file:///workspace", "name": "workspace"}]


def _silent(release: tonio.Event):
    """A handler that never answers (until the test ends)."""

    async def handler(_request):
        await release.wait()
        return NO_ANSWER

    return handler


async def create_stateless_server() -> tuple[InMemoryTransport, FakeServer]:
    """A server that only speaks MCP 2026-07-28: it rejects `initialize` as
    SDK servers without legacy support do."""
    client_transport, server = await create_server()

    async def initialize(_request):
        raise McpError(
            -32022,
            "Unsupported protocol version: 2025-11-25",
            {"supported": ["2026-07-28"], "requested": "2025-11-25"},
        )

    async def discover(_request):
        return {
            "supportedVersions": ["2026-07-28"],
            "capabilities": {"tools": {}},
            "instructions": "Stateless tools.",
            "resultType": "complete",
            "_meta": {"io.modelcontextprotocol/serverInfo": {"name": "stateless-server", "version": "3.0.0"}},
        }

    server.set_handler("initialize", initialize)
    server.set_handler("server/discover", discover)
    return client_transport, server


def requests_of(server: FakeServer) -> list[dict[str, Any]]:
    return [message for message in server.snapshot() if "method" in message and "id" in message]


class HeaderRecordingTransport:
    """Stands in for HTTP when `sends_headers`, recording the headers the
    client asks for; the in-memory transport it wraps carries none."""

    def __init__(self, inner: InMemoryTransport, sends_headers: bool) -> None:
        self.sends_headers = sends_headers
        self.sent: list[dict[str, Any]] = []
        self._inner = inner

    def start(self):
        return self._inner.start()

    def send(self, message, *, cancel=None, headers=None):
        if "method" in message:
            self.sent.append({"method": message["method"], "headers": headers})
        return self._inner.send(message)

    def close(self):
        return self._inner.close()

    def on_message(self, listener):
        return self._inner.on_message(listener)

    def on_error(self, listener):
        return self._inner.on_error(listener)

    def on_close(self, listener):
        return self._inner.on_close(listener)

    def set_protocol_version(self, version: str) -> None:
        self._inner.set_protocol_version(version)


async def connect_stateless(
    *, protocol=None, log_level=None, sends_headers: bool = True, capabilities=None
) -> tuple[McpClient, FakeServer, list[dict[str, Any]]]:
    """A client connected to `create_stateless_server`, and what it sent with
    which headers."""
    client_transport, server = await create_stateless_server()
    transport = HeaderRecordingTransport(client_transport, sends_headers)
    client = McpClient(
        name="test-client",
        version="1.0.0",
        roots=_ROOTS,
        protocol=protocol,
        log_level=log_level,
        capabilities=capabilities,
    )
    await client.connect(transport)
    return client, server, transport.sent


def _methods(messages: list[dict[str, Any]]) -> list[str]:
    return [message["method"] for message in messages]


# McpClient on the stateless revision (2026-07-28)


@pytest.mark.tonio
async def test_asks_with_server_discover_only_when_the_server_rejects_initialize():
    client, server, _sent = await connect_stateless(log_level="info")
    assert client.protocol_version == "2026-07-28"
    assert client.server_info == {"name": "stateless-server", "version": "3.0.0"}
    assert client.server_capabilities == {"tools": {}}
    assert client.instructions == "Stateless tools."

    async def list_tools(_request):
        return {"tools": []}

    server.set_handler("tools/list", list_tools)
    await client.list_tools()
    requests = requests_of(server)
    assert _methods(requests) == ["initialize", "server/discover", "tools/list"]
    # No handshake notification; every request names the version, the client, and the log level.
    assert len(server.snapshot()) == len(requests)
    meta = {**STATELESS_META, "io.modelcontextprotocol/logLevel": "info"}
    assert requests[1]["params"] == {"_meta": meta}
    assert requests[2]["params"] == {"_meta": meta}
    await client.close()


@pytest.mark.tonio
async def test_speaks_only_the_stateless_revision_when_pinned():
    client, server, _sent = await connect_stateless(protocol="2026-07-28")
    assert client.protocol_version == "2026-07-28"
    assert _methods(requests_of(server)) == ["server/discover"]
    await client.close()

    legacy_transport, legacy = await create_server()
    pinned = McpClient(name="test-client", version="1.0.0", protocol="2026-07-28")
    with pytest.raises(McpError, match="Method not found: server/discover"):
        await pinned.connect(legacy_transport)
    assert _methods(requests_of(legacy)) == ["server/discover"]


@pytest.mark.tonio
async def test_reports_the_initialize_error_when_server_discover_fails_too():
    client_transport, server = await create_server()

    async def bad_initialize(_request):
        raise McpError(-32600, "bad initialize")

    server.set_handler("initialize", bad_initialize)
    client = McpClient(name="test-client", version="1.0.0")
    with pytest.raises(McpInitializeRejectedError, match="bad initialize"):
        await client.connect(client_transport)
    assert _methods(requests_of(server)) == ["initialize", "server/discover"]

    # A server that ignores the request does not hold up the error for longer than the request timeout.
    silent_transport, silent = await create_server()
    release = tonio.Event()
    silent.set_handler("initialize", bad_initialize)
    silent.set_handler("server/discover", _silent(release))
    try:
        waiting = McpClient(name="test-client", version="1.0.0", request_timeout_ms=20)
        with pytest.raises(McpInitializeRejectedError, match="bad initialize"):
            await waiting.connect(silent_transport)
    finally:
        release.set()


@pytest.mark.tonio
async def test_asks_with_server_discover_when_initialize_is_answered_with_the_stateless_revision():
    client_transport, server = await create_stateless_server()

    async def initialize(_request):
        return {
            "protocolVersion": "2026-07-28",
            "capabilities": {},
            "serverInfo": {"name": "stateless-server", "version": "3.0.0"},
        }

    server.set_handler("initialize", initialize)
    client = McpClient(name="test-client", version="1.0.0")
    await client.connect(client_transport)
    assert client.protocol_version == "2026-07-28"
    assert [message.get("method", "") for message in server.snapshot()] == ["initialize", "server/discover"]
    await client.close()


@pytest.mark.tonio
async def test_reports_the_server_discover_error_when_the_rejection_proved_a_stateless_server():
    client_transport, server = await create_stateless_server()

    async def discover(_request):
        raise McpError(-32021, "Missing required client capability: elicitation")

    server.set_handler("server/discover", discover)
    client = McpClient(name="test-client", version="1.0.0")
    with pytest.raises(McpInitializeRejectedError, match="Missing required client capability: elicitation"):
        await client.connect(client_transport)


@pytest.mark.tonio
async def test_reports_the_initialize_rejection_when_the_server_is_gone_after_it():
    client_transport, server = await create_stateless_server()
    release = tonio.Event()

    async def discover(_request):
        await server.transport.close()
        await release.wait()
        return NO_ANSWER

    server.set_handler("server/discover", discover)
    client = McpClient(name="test-client", version="1.0.0")
    try:
        with pytest.raises(McpInitializeRejectedError) as caught:
            await client.connect(client_transport)
    finally:
        release.set()
    error = caught.value
    assert str(error) == "Unsupported protocol version: 2025-11-25"
    assert isinstance(error.rejection, McpError)
    assert error.rejection.code == -32022
    assert isinstance(error.discover_error, McpConnectionClosedError)


@pytest.mark.tonio
async def test_bounds_the_request_that_opens_the_connection_with_connect_timeout_ms():
    client_transport, server = await create_stateless_server()
    release = tonio.Event()
    server.set_handler("server/discover", _silent(release))
    client = McpClient(
        name="test-client",
        version="1.0.0",
        protocol="2026-07-28",
        request_timeout_ms=60_000,
        connect_timeout_ms=20,
    )
    try:
        with pytest.raises(McpTimeoutError, match="MCP request timed out after 20ms"):
            await client.connect(client_transport)
    finally:
        release.set()


@pytest.mark.tonio
async def test_does_not_ask_with_server_discover_when_initialize_fails_without_an_answer():
    client_transport, server = await create_server()
    release = tonio.Event()
    server.set_handler("initialize", _silent(release))
    client = McpClient(name="test-client", version="1.0.0", request_timeout_ms=5)
    try:
        with pytest.raises(McpTimeoutError):
            await client.connect(client_transport)
    finally:
        release.set()
    assert _methods(requests_of(server)) == ["initialize"]


@pytest.mark.tonio
async def test_rejects_a_discover_result_without_this_clients_version():
    client_transport, server = await create_stateless_server()

    async def discover(_request):
        return {"supportedVersions": ["2027-01-01"], "capabilities": {}}

    server.set_handler("server/discover", discover)
    client = McpClient(name="test-client", version="1.0.0", protocol="2026-07-28")
    with pytest.raises(RuntimeError, match="MCP server supports none of this client's protocol versions: 2027-01-01"):
        await client.connect(client_transport)


@pytest.mark.tonio
async def test_answers_input_requests_and_sends_the_request_again_until_it_completes():
    client, server, _sent = await connect_stateless()

    async def call(request):
        params = request["params"]
        if "requestState" not in params:
            return {
                "resultType": "input_required",
                "inputRequests": {"roots": {"method": "roots/list"}},
                "requestState": "state-1",
            }
        return {"resultType": "complete", "content": [{"type": "text", "text": stringify(params["inputResponses"])}]}

    server.set_handler("tools/call", call)
    result = await client.call_tool("needs-roots", {"a": 1})
    assert result["content"] == [{"type": "text", "text": stringify({"roots": {"roots": _ROOTS}})}]
    calls = [request for request in requests_of(server) if request["method"] == "tools/call"]
    assert [request["params"] for request in calls] == [
        {"name": "needs-roots", "arguments": {"a": 1}, "_meta": STATELESS_META},
        {
            "name": "needs-roots",
            "arguments": {"a": 1},
            "inputResponses": {"roots": {"roots": _ROOTS}},
            "requestState": "state-1",
            "_meta": STATELESS_META,
        },
    ]
    # Every attempt is a new request.
    assert len({request["id"] for request in calls}) == 2
    await client.close()


@pytest.mark.tonio
async def test_fails_requests_that_ask_for_input_the_client_does_not_provide_or_that_never_complete():
    client, server, _sent = await connect_stateless()

    async def call(request):
        if request["params"]["name"] == "form":
            return {
                "resultType": "input_required",
                "inputRequests": {"form": {"method": "elicitation/create", "params": {}}},
            }
        return {"resultType": "input_required", "requestState": "again"}

    server.set_handler("tools/call", call)
    with pytest.raises(Exception, match="MCP server asked for input this client does not provide: elicitation/create"):
        await client.call_tool("form")
    with pytest.raises(Exception, match="MCP tools/call still asks for input after 16 rounds"):
        await client.call_tool("loop")

    for listed, error in (
        (
            {"resultType": "input_required", "requestState": "x"},
            "MCP tools/list result asks for input, which it may not",
        ),
        ({"resultType": "task", "tools": []}, "Unsupported MCP tools/list result type: task"),
        ({"resultType": 1, "tools": []}, "Unsupported MCP tools/list result type: 1"),
    ):

        async def list_tools(_request, listed=listed):
            return listed

        server.set_handler("tools/list", list_tools)
        with pytest.raises(Exception, match=error):
            await client.list_tools()

    async def upload(_request):
        return {"resultType": "upload_required", "uploads": [], "requestState": "s"}

    server.set_handler("tools/call", upload)
    with pytest.raises(Exception, match="Unsupported MCP tools/call result type: upload_required"):
        await client.call_tool("upload")
    await client.close()


@pytest.mark.tonio
async def test_declares_extensions_and_reads_the_servers():
    extensions = {"io.modelcontextprotocol/files": {"upload": {}}}
    client, server, _sent = await connect_stateless(capabilities={"extensions": extensions})

    async def list_tools(_request):
        return {"tools": []}

    server.set_handler("tools/list", list_tools)
    await client.list_tools()
    assert requests_of(server)[-1]["params"] == {
        "_meta": {
            **STATELESS_META,
            "io.modelcontextprotocol/clientCapabilities": {"extensions": extensions, "roots": {}},
        }
    }
    await client.close()

    client_transport, advertising = await create_stateless_server()

    async def discover(_request):
        return {
            "supportedVersions": ["2026-07-28"],
            "capabilities": {"tools": {}, "extensions": {"io.modelcontextprotocol/files": {"maxInlineBytes": 1024}}},
        }

    advertising.set_handler("server/discover", discover)
    discovering = McpClient(name="test-client", version="1.0.0", protocol="2026-07-28")
    await discovering.connect(client_transport)
    assert discovering.server_capabilities["extensions"] == {"io.modelcontextprotocol/files": {"maxInlineBytes": 1024}}
    await discovering.close()


@pytest.mark.tonio
async def test_answers_extension_results_with_on_extension_result_and_sends_the_same_request_again():
    client, server, sent = await connect_stateless()

    async def list_tools(_request):
        return {
            "tools": [
                {
                    "name": "save",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"folder": {"type": "string", "x-mcp-header": "Folder"}},
                    },
                }
            ]
        }

    server.set_handler("tools/list", list_tools)
    await client.list_tools()
    upload = {"resultType": "upload_required", "uploads": [{"fileId": "f1"}], "requestState": "uploaded"}

    async def call(request):
        params = request["params"]
        if "requestState" not in params:
            return upload
        # A later round of the same request may still ask for input.
        if params["requestState"] == "uploaded":
            return {
                "resultType": "input_required",
                "inputRequests": {"roots": {"method": "roots/list"}},
                "requestState": "r",
            }
        return {"content": [{"type": "text", "text": "saved"}]}

    server.set_handler("tools/call", call)
    args = {"folder": "docs", "file": {"id": "f1", "mimeType": "text/plain", "size": 3}}
    seen: list[Any] = []

    async def on_extension_result(extension_result, _context):
        seen.append(extension_result)
        return {"requestState": "uploaded"}

    result = await client.call_tool("save", args, on_extension_result=on_extension_result)
    assert result["content"] == [{"type": "text", "text": "saved"}]
    assert seen == [upload]

    calls = [request for request in requests_of(server) if request["method"] == "tools/call"]
    assert [request["params"] for request in calls] == [
        {"name": "save", "arguments": args, "_meta": STATELESS_META},
        {"name": "save", "arguments": args, "requestState": "uploaded", "_meta": STATELESS_META},
        {
            "name": "save",
            "arguments": args,
            "inputResponses": {"roots": {"roots": _ROOTS}},
            "requestState": "r",
            "_meta": STATELESS_META,
        },
    ]
    assert len({request["id"] for request in calls}) == 3
    assert [entry["headers"] for entry in sent[-3:]] == [
        {"Mcp-Param-Folder": "docs"},
        {"Mcp-Param-Folder": "docs"},
        {"Mcp-Param-Folder": "docs"},
    ]
    await client.close()


@pytest.mark.tonio
async def test_does_not_send_the_request_again_when_the_handler_throws_or_the_next_attempt_fails():
    client, server, _sent = await connect_stateless()
    release = tonio.Event()
    silent = _silent(release)

    async def call(request):
        if "requestState" not in request["params"]:
            return {"resultType": "upload_required", "uploads": [], "requestState": "s"}
        return await silent(request)

    server.set_handler("tools/call", call)

    def tool_calls() -> int:
        return sum(1 for request in requests_of(server) if request["method"] == "tools/call")

    async def failing(_result, _context):
        raise RuntimeError("upload failed")

    async def answering(_result, _context):
        return {"requestState": "s"}

    try:
        with pytest.raises(RuntimeError, match="upload failed"):
            await client.call_tool("save", {}, on_extension_result=failing)
        assert tool_calls() == 1

        # The outcome of an attempt that gets no answer is unknown: the tool may have run.
        with pytest.raises(McpTimeoutError):
            await client.call_tool("save", {}, timeout_ms=20, on_extension_result=answering)
        # pi waits 20 ms; here the wait is for the cancellation the timeout sends, which the
        # in-memory transport delivers after every request sent before it.
        await server.wait_for(is_method("notifications/cancelled"))
        assert tool_calls() == 3
    finally:
        release.set()
        await client.close()


@pytest.mark.tonio
async def test_mirrors_x_mcp_header_arguments_into_headers_and_leaves_out_tools_with_invalid_annotations():
    client, server, sent = await connect_stateless()
    errors: list[str] = []

    async def on_error(error):
        errors.append(str(error))

    client.on_error(on_error)
    region_tool = {
        "name": "deploy",
        "inputSchema": {"type": "object", "properties": {"region": {"type": "string", "x-mcp-header": "Region"}}},
    }
    invalid_tool = {
        "name": "broken",
        "inputSchema": {"type": "object", "properties": {"data": {"type": "object", "x-mcp-header": "Data"}}},
    }

    async def list_tools(_request):
        return {"tools": [region_tool, invalid_tool]}

    server.set_handler("tools/list", list_tools)
    assert [tool["name"] for tool in await client.list_tools()] == ["deploy"]
    assert errors == [
        'Excluded MCP tool "broken": x-mcp-header "Data" must be on a string, integer, or boolean property'
    ]

    async def call(_request):
        return {"content": []}

    server.set_handler("tools/call", call)
    await client.call_tool("deploy", {"region": "us-west1"})
    assert sent[-1] == {"method": "tools/call", "headers": {"Mcp-Param-Region": "us-west1"}}
    await client.close()


@pytest.mark.tonio
async def test_keeps_tools_with_invalid_x_mcp_header_annotations_on_transports_without_headers():
    client, server, sent = await connect_stateless(sends_headers=False)
    tool = {
        "name": "broken",
        "inputSchema": {"type": "object", "properties": {"data": {"type": "object", "x-mcp-header": "Data"}}},
    }

    async def list_tools(_request):
        return {"tools": [tool]}

    async def call(_request):
        return {"content": []}

    server.set_handler("tools/list", list_tools)
    assert [listed["name"] for listed in await client.list_tools()] == ["broken"]
    server.set_handler("tools/call", call)
    await client.call_tool("broken", {"data": {}})
    assert sent[-1] == {"method": "tools/call", "headers": None}
    await client.close()


@pytest.mark.tonio
async def test_pings_with_server_discover_as_the_stateless_revision_has_no_ping():
    client, server, _sent = await connect_stateless()
    await client.ping()
    assert requests_of(server)[-1]["method"] == "server/discover"
    await client.close()


@pytest.mark.tonio
async def test_lists_the_tools_again_and_retries_once_when_the_server_reports_mismatching_headers():
    client, server, sent = await connect_stateless()

    async def list_tools(_request):
        return {
            "tools": [
                {
                    "name": "deploy",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"region": {"type": "string", "x-mcp-header": "Region"}},
                    },
                }
            ]
        }

    server.set_handler("tools/list", list_tools)
    calls = 0

    async def call(_request):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise McpError(-32020, "Header mismatch: Mcp-Param-Region")
        return {"content": [{"type": "text", "text": "ok"}]}

    server.set_handler("tools/call", call)
    # Called before the tools were listed: no bindings yet.
    assert await client.call_tool("deploy", {"region": "eu"}) == {"content": [{"type": "text", "text": "ok"}]}
    assert sent[-3:] == [
        {"method": "tools/call", "headers": None},
        {"method": "tools/list", "headers": None},
        {"method": "tools/call", "headers": {"Mcp-Param-Region": "eu"}},
    ]

    async def mismatch(_request):
        raise McpError(-32020, "Header mismatch")

    server.set_handler("tools/call", mismatch)
    with pytest.raises(McpError, match="Header mismatch"):
        await client.call_tool("deploy", {"region": "eu"})
    await client.close()


# McpClient subscriptions (2026-07-28)


async def listening(release: tonio.Event, agreed: dict[str, Any] | None = None):
    """A stateless server whose `subscriptions/listen` acknowledges with
    `agreed` and stays open (until `release`)."""
    client, server, sent = await connect_stateless()
    listens: list[dict[str, Any]] = []
    silent = _silent(release)

    async def listen(request):
        listens.append(request)
        await server.transport.send(
            {
                "jsonrpc": "2.0",
                "method": "notifications/subscriptions/acknowledged",
                "params": {
                    "_meta": {"io.modelcontextprotocol/subscriptionId": request["id"]},
                    "notifications": {"toolsListChanged": True} if agreed is None else agreed,
                },
            }
        )
        return await silent(request)

    server.set_handler("subscriptions/listen", listen)
    return client, server, sent, listens


@pytest.mark.tonio
async def test_opens_a_stream_delivers_its_notifications_and_ends_it_when_closed():
    release = tonio.Event()
    client, server, _sent, listens = await listening(release, {"toolsListChanged": True, "bogus": 1})
    changed: list[Any] = []
    notified = tonio.Event()

    async def on_changed(params):
        changed.append(params)
        notified.set()

    client.on_notification("notifications/tools/list_changed", on_changed)
    try:
        subscription = await client.listen({"toolsListChanged": True, "promptsListChanged": True})
        assert subscription.notifications == {"toolsListChanged": True}
        assert listens[0]["params"] == {
            "notifications": {"toolsListChanged": True, "promptsListChanged": True},
            "_meta": STATELESS_META,
        }

        meta = {"io.modelcontextprotocol/subscriptionId": listens[0]["id"]}
        await server.transport.send(
            {"jsonrpc": "2.0", "method": "notifications/tools/list_changed", "params": {"_meta": meta}}
        )
        await notified.wait(_WAIT_S)
        assert changed == [{"_meta": meta}]

        subscription.close()
        await subscription.closed
        # Over stdio, a client ends a subscription with notifications/cancelled.
        cancelled = await server.wait_for(is_method("notifications/cancelled"))
        assert cancelled["params"]["requestId"] == listens[0]["id"]
    finally:
        release.set()
        await client.close()


@pytest.mark.tonio
async def test_ends_when_the_server_ends_it_with_a_result_or_notifications_cancelled():
    release = tonio.Event()
    client, server, _sent, listens = await listening(release)
    try:
        first = await client.listen({"toolsListChanged": True})
        await server.transport.send({"jsonrpc": "2.0", "id": listens[0]["id"], "result": {"resultType": "complete"}})
        assert await first.closed is None

        second = await client.listen({"toolsListChanged": True})
        await server.transport.send(
            {
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": listens[1]["id"], "reason": "shutdown"},
            }
        )
        assert await second.closed is None
        # pidrei-only barrier: a cancellation the client sent would reach the
        # server before this request, which goes out after it.
        await client.ping()
        # The client does not cancel a subscription the server already ended.
        assert not any(
            message.get("method") == "notifications/cancelled"
            and (message.get("params") or {}).get("requestId") == listens[1]["id"]
            for message in server.snapshot()
        )
    finally:
        release.set()
        await client.close()


@pytest.mark.tonio
async def test_fails_when_the_stream_ends_before_it_is_acknowledged_or_the_connection_closes():
    client, server, _sent = await connect_stateless()

    async def complete(_request):
        return {"resultType": "complete"}

    server.set_handler("subscriptions/listen", complete)
    with pytest.raises(RuntimeError, match="MCP subscription ended before the server acknowledged it"):
        await client.listen({"toolsListChanged": True})

    release = tonio.Event()
    try:
        open_client, open_server, _open_sent, _listens = await listening(release)
        subscription = await open_client.listen({"toolsListChanged": True})
        await open_server.transport.close()
        with pytest.raises(McpConnectionClosedError, match="MCP connection closed"):
            await subscription.closed
    finally:
        release.set()
    await client.close()


@pytest.mark.tonio
async def test_is_only_for_servers_on_the_stateless_revision():
    client, _server = await connect()
    with pytest.raises(RuntimeError, match="subscriptions/listen needs a server on the stateless revision"):
        await client.listen({"toolsListChanged": True})
    await client.close()
