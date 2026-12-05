"""Mirror of pi mcp test/streamable-http.test.ts.

Not ported: "calls fetch without a receiver", which pins JavaScript's `this`
binding for Cloudflare Workers' platform fetch.

The servers record what they receive in a `RequestLog`; where pi asserts on
a request the client sent without waiting for it (the GET stream opens on
its own after initialization), the test waits for the log to have it.
"""

import itertools
import json
import threading
from typing import Any

import pytest
import tonio.colored as tonio
from fake_timers import fake_timers
from mcp_helpers import header, headers_of, loopback_servers, read_json

from pidrei_mcp import (
    LATEST_PROTOCOL_VERSION,
    AuthProvider,
    McpAbortError,
    McpAuthRequiredError,
    McpClient,
    McpConnectionClosedError,
    McpError,
    McpHttpError,
    McpSessionExpiredError,
    McpTimeoutError,
    StreamableHttpReconnectOptions,
    StreamableHttpTransport,
)
from pidrei_mcp.protocol.jsonrpc import stringify
from pidrei_mcp.transports.streamable_http import SseEvent, consume_sse_stream
from pidrei_utils.cancel import AbortError, CancelToken


_WAIT_S = 5.0


class RequestLog:
    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._arrived = tonio.Event()

    def add(self, method: str, request: Any, message: dict[str, Any] | None = None) -> None:
        with self._lock:
            self.entries.append({"method": method, "headers": headers_of(request), "message": message})
        self._arrived.set()

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.entries)

    async def wait_for(self, predicate) -> dict[str, Any]:
        deadline = tonio.time.time() + _WAIT_S
        while True:
            self._arrived.clear()
            for entry in self.snapshot():
                if predicate(entry):
                    return entry
            remaining = deadline - tonio.time.time()
            if remaining <= 0:
                raise AssertionError(f"server never received the request; got {self.snapshot()}")
            await self._arrived.wait(remaining)


def _json_body(value: Any) -> bytes:
    return json.dumps(value).encode()


async def protocol_handler(request: Any, log: RequestLog, message: dict[str, Any] | None = None) -> None:
    if request.method == "GET":
        log.add("GET", request)
        await request.respond(405)
        return
    if request.method == "DELETE":
        log.add("DELETE", request)
        await request.respond(200)
        return
    if message is None:
        message = await read_json(request)
    log.add(request.method, request, message)
    if "id" not in message:
        await request.respond(202)
        return
    if message.get("method") == "initialize":
        await request.respond(
            200,
            headers={"content-type": "application/json", "mcp-session-id": "session-1"},
            body=_json_body(
                {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {
                        "protocolVersion": LATEST_PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "http-fixture", "version": "1.0.0"},
                    },
                }
            ),
        )
        return
    if message.get("method") == "tools/list":
        await request.respond(
            200,
            headers={"content-type": "application/json"},
            body=_json_body(
                {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]},
                }
            ),
        )
        return
    result = {"jsonrpc": "2.0", "id": message["id"], "result": {"content": [{"type": "text", "text": "hello"}]}}
    await request.respond(
        200,
        headers={"content-type": "text/event-stream"},
        body=f"id: tool-result\ndata: {json.dumps(result)}\n\n".encode(),
    )


async def start_server(http_servers, handler) -> tuple[str, RequestLog]:
    log = RequestLog()

    async def handle(request, _origin):
        await handler(request, log)

    origin = await http_servers.listen(handle)
    return f"{origin}/mcp", log


def _tool_name(message: dict[str, Any]) -> str | None:
    return (message.get("params") or {}).get("name")


async def _chunks(*parts: str):
    for part in parts:
        yield part.encode()


@pytest.mark.tonio
async def test_consume_sse_stream_parses_chunked_crlf_events_comments_ids_and_multiline_data():
    events: list[SseEvent] = []

    async def on_event(event: SseEvent) -> None:
        events.append(event)

    await consume_sse_stream(
        _chunks(': keepalive\r\nid: 7\r\ndata: {"one":\r\n', "data: 1}\r\n\r\n"), on_event=on_event
    )
    assert events == [SseEvent(id="7", data='{"one":\n1}')]


@pytest.mark.tonio
async def test_consume_sse_stream_recognizes_cr_lf_and_crlf_line_endings_including_crlf_split_across_chunks():
    async def parse(parts) -> list[SseEvent]:
        events: list[SseEvent] = []

        async def on_event(event: SseEvent) -> None:
            events.append(event)

        await consume_sse_stream(_chunks(*parts), on_event=on_event)
        return events

    expected = [SseEvent(id="1", data="a\nb"), SseEvent(data="c")]
    for separator in ("\n", "\r\n", "\r"):
        text = separator.join(["id: 1", "data: a", "data: b", "", "data: c", "", ""])
        assert await parse([text]) == expected, repr(separator)
        # One character per chunk splits every CRLF between chunks.
        assert await parse(list(text)) == expected, repr(separator)
    assert await parse(["id: 1\rdata: a\r\ndata: b\n\r", "\ndata: c\r\r"]) == expected


# Regression test for pi #12224. pi also counts the characters `Buffer.byteLength` measures (at most
# twice the event); there is no counterpart to observe here, so the case keeps the event itself.
@pytest.mark.tonio
async def test_consume_sse_stream_reads_a_large_event_split_across_many_chunks_in_linear_time():
    text = f"data: {'x' * (1024 * 1024)}\n\n"
    events: list[SseEvent] = []

    async def on_event(event: SseEvent) -> None:
        events.append(event)

    await consume_sse_stream(
        _chunks(*(text[index : index + 4096] for index in range(0, len(text), 4096))), on_event=on_event
    )
    assert events == [SseEvent(data="x" * (1024 * 1024))]


@pytest.mark.tonio
async def test_consume_sse_stream_dispatches_cr_terminated_events_while_the_stream_stays_open():
    received = tonio.Event()
    release = tonio.Event()
    events: list[SseEvent] = []

    async def chunks():
        yield b"data: first\r\r"
        await release.wait(_WAIT_S)

    async def on_event(event: SseEvent) -> None:
        events.append(event)
        received.set()

    async with tonio.scope(cancel_on_exc=True) as scope:
        scope.spawn(consume_sse_stream(chunks(), on_event=on_event))
        await received.wait(_WAIT_S)
        dispatched_while_open = received.is_set()
        release.set()
    assert dispatched_while_open
    assert events == [SseEvent(data="first")]


@pytest.mark.tonio
async def test_consume_sse_stream_rejects_events_whose_data_lines_exceed_the_limit_without_a_blank_line():
    sent = 0

    async def endless():
        nonlocal sent
        # Never sends a blank line, so the event is never dispatched.
        while sent <= 1000:
            sent += 1
            yield b"data: xxxxxxxxxxxxxxxx\n"

    async def on_event(_event: SseEvent) -> None:
        pass

    chunks = endless()
    with pytest.raises(RuntimeError, match="MCP SSE event exceeds 256 bytes"):
        await consume_sse_stream(chunks, on_event=on_event, max_event_bytes=256)
    await chunks.aclose()
    assert sent < 100


@pytest.mark.tonio
async def test_consume_sse_stream_rejects_a_line_that_exceeds_the_limit_before_its_line_ending_arrives():
    sent = 0

    async def endless():
        nonlocal sent
        # One data line that never ends.
        while sent <= 1000:
            sent += 1
            yield b"data: " if sent == 1 else b"xxxxxxxxxxxxxxxx"

    async def on_event(_event: SseEvent) -> None:
        pass

    chunks = endless()
    with pytest.raises(RuntimeError, match="MCP SSE event exceeds 256 bytes"):
        await consume_sse_stream(chunks, on_event=on_event, max_event_bytes=256)
    await chunks.aclose()
    assert sent < 100


class _Body:
    """A response whose body is `chunks`. `closed` is set when the response
    is closed; a body `held_open` ends only then, as a server that keeps the
    response open."""

    def __init__(self, chunks, *, status: int = 200, headers: dict[str, str] | None = None, held_open=False) -> None:
        self.status = status
        self.headers = headers or {}
        self._chunks = chunks
        self._held_open = held_open
        self.closed = tonio.Event()

    async def iter_bytes(self):
        for chunk in self._chunks:
            yield chunk
        if self._held_open:
            await self.closed.wait(_WAIT_S)

    async def close(self) -> None:
        self.closed.set()


def _fetch_returning(response: _Body):
    async def fetch(_url, *, method="GET", headers=None, body=None, timeout_ms=None):
        return response

    return fetch


# pi #11729: a failed stream must be cancelled, not left open.
@pytest.mark.tonio
async def test_cancels_the_stream_when_an_event_exceeds_the_limit():
    """pi checks the stream's `cancel` on `consumeSseStream`; here the owner
    of an SSE response closes it on any failure (`consume_sse_stream` only
    reads), so the case runs through the transport, and the response is
    closed before the request fails."""
    response = _Body([f"data: {'x' * 512}\n\n".encode()], headers={"content-type": "text/event-stream"}, held_open=True)
    transport = StreamableHttpTransport(
        "http://127.0.0.1/mcp", max_message_bytes=128, open_get_stream=False, fetch=_fetch_returning(response)
    )
    messages: list[dict[str, Any]] = []
    answered = tonio.Event()

    async def on_message(message) -> None:
        messages.append(message)
        answered.set()

    transport.on_message(on_message)
    await transport.start()
    await transport.send({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "echo"}})
    await answered.wait(_WAIT_S)
    # Before the transport's own close, which would close what it still holds.
    response_closed = response.closed.is_set()
    await transport.close()
    assert response_closed
    assert messages[0]["error"]["message"] == "MCP response stream failed: MCP SSE event exceeds 128 bytes"


@pytest.mark.tonio
async def test_handles_json_and_sse_responses_with_session_and_protocol_headers(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:
        url, log = await start_server(http_servers, protocol_handler)
        transport = StreamableHttpTransport(url)
        client = McpClient(name="http-test", version="1.0.0")
        await client.connect(transport)
        assert transport.session_id == "session-1"
        assert await client.list_tools() == [{"name": "echo", "inputSchema": {"type": "object"}}]
        assert await client.call_tool("echo", {"text": "hello"}) == {"content": [{"type": "text", "text": "hello"}]}
        await log.wait_for(lambda entry: entry["method"] == "GET")
        await client.close()

        list_request = next(e for e in log.snapshot() if (e["message"] or {}).get("method") == "tools/list")
        assert list_request["headers"]["mcp-session-id"] == "session-1"
        assert list_request["headers"]["mcp-protocol-version"] == LATEST_PROTOCOL_VERSION
        assert any(entry["method"] == "DELETE" for entry in log.snapshot())


# pi #10565: the auth provider may refresh over the network, which closing must not wait for.
@pytest.mark.tonio
async def test_closes_the_session_with_the_last_requests_token_without_asking_the_auth_provider(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:
        url, log = await start_server(http_servers, protocol_handler)
        calls = 0

        async def token() -> str:
            nonlocal calls
            calls += 1
            return f"token-{calls}"

        client = McpClient(name="http-test", version="1.0.0")
        await client.connect(
            StreamableHttpTransport(url, open_get_stream=False, auth_provider=AuthProvider(token=token))
        )
        before = calls
        await client.close()

        assert calls == before
        deletes = [entry for entry in log.snapshot() if entry["method"] == "DELETE"]
        assert [entry["headers"].get("authorization") for entry in deletes] == [f"Bearer token-{before}"]
        assert deletes[0]["headers"].get("mcp-session-id") == "session-1"


@pytest.mark.tonio
async def test_classifies_authentication_failures(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:

        async def handler(request, _log):
            await request.read()
            await request.respond(
                401,
                headers={"www-authenticate": 'Bearer resource_metadata="https://example.com/meta"'},
                body=b"login required",
            )

        url, _log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        with pytest.raises(McpAuthRequiredError) as caught:
            await client.connect(StreamableHttpTransport(url))
        error = caught.value
        assert (error.status, error.body, error.www_authenticate) == (
            401,
            "login required",
            'Bearer resource_metadata="https://example.com/meta"',
        )


@pytest.mark.tonio
async def test_fails_only_the_request_whose_sse_stream_breaks(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:
        release_slow = tonio.Event()

        async def handler(request, log):
            if request.method != "POST":
                await protocol_handler(request, log)
                return
            message = await read_json(request)
            if _tool_name(message) == "broken":
                await request.respond(200, headers={"content-type": "text/event-stream"}, body=b"data: not json\n\n")
                return
            if _tool_name(message) == "slow":
                await release_slow.wait()
            await protocol_handler(request, log, message)

        url, _log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        errors = []

        async def on_error(error):
            errors.append(error)

        client.on_error(on_error)
        await client.connect(StreamableHttpTransport(url, open_get_stream=False))
        try:
            slow = tonio.spawn(client.call_tool("slow"))
            with pytest.raises(Exception, match="MCP response stream failed"):
                await client.call_tool("broken")
            release_slow.set()
            assert await slow == {"content": [{"type": "text", "text": "hello"}]}
            assert len(errors) == 1
        finally:
            release_slow.set()
            await client.close()


@pytest.mark.tonio
async def test_opens_the_get_stream_after_initialization_and_sends_last_event_id_only_when_resuming(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:
        order: list[str] = []

        async def handler(request, log):
            if request.method == "POST":
                message = await read_json(request)
                order.append(str(message.get("method")))
                await protocol_handler(request, log, message)
                return
            order.append(request.method)
            await protocol_handler(request, log)

        url, log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        await client.connect(StreamableHttpTransport(url))
        await client.call_tool("echo")
        await client.list_tools()
        await log.wait_for(lambda entry: entry["method"] == "GET")
        await client.close()
        assert order.index("GET") > order.index("notifications/initialized")
        assert all("last-event-id" not in entry["headers"] for entry in log.snapshot())


@pytest.mark.tonio
async def test_resumes_a_response_stream_the_server_closed_before_answering(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:
        resume_headers: list[str] = []

        async def handler(request, log):
            if request.method == "GET" and header(request, "last-event-id"):
                resume_headers.append(header(request, "last-event-id"))
                result = {"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "resumed"}]}}
                await request.respond(
                    200,
                    headers={"content-type": "text/event-stream"},
                    body=f"id: 2\ndata: {json.dumps(result)}\n\n".encode(),
                )
                return
            if request.method != "POST":
                await protocol_handler(request, log)
                return
            message = await read_json(request)
            if message.get("method") != "tools/call":
                await protocol_handler(request, log, message)
                return
            # Priming event (ID, no data) and a retry hint, then the server drops the stream.
            await request.respond(
                200, headers={"content-type": "text/event-stream"}, body=b"id: 1\nretry: 5\ndata:\n\n"
            )

        url, _log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        errors = []

        async def on_error(error):
            errors.append(error)

        client.on_error(on_error)
        await client.connect(StreamableHttpTransport(url, open_get_stream=False))
        assert await client.call_tool("echo") == {"content": [{"type": "text", "text": "resumed"}]}
        assert resume_headers == ["1"]
        assert errors == []
        await client.close()


@pytest.mark.tonio
async def test_matches_a_streamed_response_that_echoes_the_request_id_as_a_string(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:

        async def handler(request, log):
            if request.method != "POST":
                await protocol_handler(request, log)
                return
            message = await read_json(request)
            if message.get("method") != "tools/call":
                await protocol_handler(request, log, message)
                return
            result = {
                "jsonrpc": "2.0",
                "id": str(message["id"]),
                "result": {"content": [{"type": "text", "text": "hello"}]},
            }
            await request.respond(
                200,
                headers={"content-type": "text/event-stream"},
                body=f"id: e1\nretry: 5\ndata: {json.dumps(result)}\n\n".encode(),
            )

        url, log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        errors = []

        async def on_error(error):
            errors.append(error)

        client.on_error(on_error)
        transport = StreamableHttpTransport(url, open_get_stream=False)
        # pi waits 50 ms for a resume GET; here the wait is for the response stream's reader to end.
        consumed = tonio.Event()
        consume_response_stream = transport._consume_response_stream

        async def consume_and_signal(*args):
            try:
                await consume_response_stream(*args)
            finally:
                consumed.set()

        transport._consume_response_stream = consume_and_signal
        await client.connect(transport)
        assert await client.call_tool("echo", {}, timeout_ms=2_000) == {"content": [{"type": "text", "text": "hello"}]}
        await consumed.wait(_WAIT_S)
        assert consumed.is_set()
        assert errors == []
        assert not any(entry["method"] == "GET" for entry in log.snapshot())
        await client.close()


@pytest.mark.tonio
async def test_fails_a_request_whose_response_stream_ends_without_an_answer(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:

        async def handler(request, log):
            if request.method != "POST":
                await protocol_handler(request, log)
                return
            message = await read_json(request)
            if message.get("method") != "tools/call":
                await protocol_handler(request, log, message)
                return
            await request.respond(200, headers={"content-type": "text/event-stream"}, body=b": nothing here\n\n")

        url, _log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        await client.connect(StreamableHttpTransport(url, open_get_stream=False))
        with pytest.raises(Exception, match="MCP response stream failed: stream ended without a response"):
            await client.call_tool("echo", {}, timeout_ms=5_000)
        await client.close()


@pytest.mark.tonio
async def test_reconnects_the_get_stream_after_it_drops(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:
        last_event_ids: list[str | None] = []
        notification = {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}

        async def handler(request, log):
            if request.method != "GET":
                await protocol_handler(request, log)
                return
            last_event_ids.append(header(request, "last-event-id"))
            if len(last_event_ids) == 1:
                await request.respond(
                    200,
                    headers={"content-type": "text/event-stream"},
                    body=f"id: g1\ndata: {json.dumps(notification)}\n\n".encode(),
                )
                return
            stream = await request.send_response(200, headers={"content-type": "text/event-stream"})
            await stream.send_data(f"id: g2\ndata: {json.dumps(notification)}\n\n".encode())
            await request.peer_closed()

        url, _log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        changes = []
        second_change = tonio.Event()

        async def on_changed(_params):
            changes.append(None)
            if len(changes) == 2:
                second_change.set()

        client.on_notification("notifications/tools/list_changed", on_changed)
        await client.connect(StreamableHttpTransport(url, reconnect=StreamableHttpReconnectOptions(initial_delay_ms=1)))
        await second_change.wait(_WAIT_S)
        assert second_change.is_set()
        assert last_event_ids == [None, "g1"]
        await client.close()


@pytest.mark.tonio
async def test_rejects_a_request_the_server_accepts_without_a_response(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:

        async def handler(request, log):
            if request.method != "POST":
                await protocol_handler(request, log)
                return
            message = await read_json(request)
            if message.get("method") != "tools/call":
                await protocol_handler(request, log, message)
                return
            await request.respond(202)

        url, _log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        await client.connect(StreamableHttpTransport(url, open_get_stream=False))
        with pytest.raises(Exception, match="without a response"):
            await client.call_tool("echo")
        await client.close()


async def _send_once(response: _Body, **options) -> tuple[list[dict[str, Any]], Exception | None]:
    """One request over a transport whose fetch answers `response`: the
    messages delivered before the close, and the send's error."""
    transport = StreamableHttpTransport(
        "http://127.0.0.1/mcp", open_get_stream=False, fetch=_fetch_returning(response), **options
    )
    messages: list[dict[str, Any]] = []
    closed = tonio.Event()

    async def on_message(message) -> None:
        messages.append(message)

    async def on_close() -> None:
        closed.set()

    transport.on_message(on_message)
    transport.on_close(on_close)
    await transport.start()
    error = None
    try:
        await transport.send({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    except Exception as caught:
        error = caught
    await transport.close()
    # Messages queued before the close are delivered before it.
    await closed.wait(_WAIT_S)
    assert closed.is_set()
    return messages, error


# pi #11335
@pytest.mark.tonio
async def test_applies_max_message_bytes_to_json_responses():
    def reply(description_bytes: int) -> _Body:
        body = stringify(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {"tools": [{"name": "echo", "description": "x" * description_bytes, "inputSchema": {}}]},
            }
        )
        return _Body([body.encode()], headers={"content-type": "application/json"})

    messages, error = await _send_once(reply(32), max_message_bytes=512)
    assert error is None
    assert len(messages) == 1

    oversized = reply(2048)
    messages, error = await _send_once(oversized, max_message_bytes=512)
    assert isinstance(error, RuntimeError)
    assert "MCP JSON response exceeds 512 bytes" in str(error)
    assert messages == []
    assert oversized.closed.is_set()


@pytest.mark.tonio
async def test_decodes_json_responses_split_inside_a_bom_and_a_multi_byte_character():
    data = f"﻿{stringify({'jsonrpc': '2.0', 'id': 1, 'result': {'text': 'é€'}})}".encode()
    response = _Body([bytes([byte]) for byte in data], headers={"content-type": "application/json"})
    messages, error = await _send_once(response)
    assert error is None
    assert messages == [{"jsonrpc": "2.0", "id": 1, "result": {"text": "é€"}}]


@pytest.mark.tonio
async def test_reads_only_an_excerpt_of_http_error_bodies_and_cancels_the_rest():
    # An endless error body: reading it whole would never finish.
    response = _Body(itertools.repeat(b"x" * 1024), status=500)
    _messages, error = await _send_once(response)
    assert isinstance(error, McpHttpError)
    assert len(error.body) == 8 * 1024
    assert response.closed.is_set()


@pytest.mark.tonio
async def test_includes_the_response_body_in_http_errors(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:

        async def handler(request, _log):
            await request.read()
            await request.respond(400, body=b"Invalid Accept header")

        url, _log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        with pytest.raises(Exception, match="MCP HTTP request failed with status 400: Invalid Accept header"):
            await client.connect(StreamableHttpTransport(url))


@pytest.mark.tonio
async def test_hands_401_and_insufficient_scope_403_responses_to_the_auth_provider_with_the_rejected_token(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:
        seen: list[dict[str, Any]] = []
        token = "old"

        async def handler(request, log):
            if request.method != "POST":
                await protocol_handler(request, log)
                return
            message = await read_json(request)
            authorization = header(request, "authorization")
            if authorization == "Bearer old":
                await request.respond(401, headers={"www-authenticate": "Bearer"})
                return
            if message.get("method") == "tools/call" and authorization == "Bearer new":
                await request.respond(
                    403, headers={"www-authenticate": 'Bearer error="insufficient_scope", scope="admin"'}
                )
                return
            await protocol_handler(request, log, message)

        async def current_token():
            return token

        async def on_unauthorized(context):
            nonlocal token
            seen.append({"status": context.response.status, "token": context.token})
            token = "new" if context.response.status == 401 else "admin"

        url, _log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        await client.connect(
            StreamableHttpTransport(
                url,
                open_get_stream=False,
                auth_provider=AuthProvider(token=current_token, on_unauthorized=on_unauthorized),
            )
        )
        assert await client.call_tool("echo") == {"content": [{"type": "text", "text": "hello"}]}
        assert seen == [{"status": 401, "token": "old"}, {"status": 403, "token": "new"}]
        await client.close()


# pi #10598: a request cancelled or timed out while waiting for a shared refresh must not be retried.
@pytest.mark.tonio
async def test_does_not_retry_requests_that_were_cancelled_while_authorization_was_recovering(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:
        token = "old"
        executed: list[str] = []

        async def handler(request, log):
            if request.method != "POST":
                await protocol_handler(request, log)
                return
            message = await read_json(request)
            if message.get("method") == "tools/call" and header(request, "authorization") == "Bearer old":
                await request.respond(401, headers={"www-authenticate": "Bearer"})
                return
            if message.get("method") == "tools/call":
                executed.append(_tool_name(message))
            await protocol_handler(request, log, message)

        release_refresh = tonio.Event()
        refreshed = tonio.Event()
        all_waiting = tonio.Event()
        state_lock = threading.Lock()
        state = {"refreshing": False, "refreshes": 0, "waiting": 0}

        async def current_token():
            return token

        async def on_unauthorized(_context):
            nonlocal token
            with state_lock:
                first = not state["refreshing"]
                if first:
                    state["refreshing"] = True
                    state["refreshes"] += 1
                state["waiting"] += 1
                if state["waiting"] == 3:
                    all_waiting.set()
            if first:
                await release_refresh.wait(_WAIT_S)
                token = "new"
                refreshed.set()
            else:
                await refreshed.wait(_WAIT_S)

        url, _log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        await client.connect(
            StreamableHttpTransport(
                url,
                open_get_stream=False,
                auth_provider=AuthProvider(token=current_token, on_unauthorized=on_unauthorized),
            )
        )
        cancel = CancelToken()
        with fake_timers() as fake:
            aborted = tonio.spawn(client.call_tool("aborted", {}, cancel=cancel))
            timed_out = tonio.spawn(client.call_tool("timed-out", {}, timeout_ms=200))
            kept = tonio.spawn(client.call_tool("kept"))
            await all_waiting.wait(_WAIT_S)
            assert all_waiting.is_set()
            # The request timeout fires only once all three wait on the refresh.
            fake.advance(200)
        cancel.cancel()
        with pytest.raises(BaseExceptionGroup) as aborted_error:
            await aborted
        assert aborted_error.group_contains(McpAbortError)
        with pytest.raises(BaseExceptionGroup) as timed_out_error:
            await timed_out
        assert timed_out_error.group_contains(McpTimeoutError)
        release_refresh.set()
        assert await kept == {"content": [{"type": "text", "text": "hello"}]}
        assert executed == ["kept"]
        assert state["refreshes"] == 1
        await client.close()


@pytest.mark.tonio
async def test_classifies_an_expired_established_session(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:
        posts = 0

        async def handler(request, log):
            nonlocal posts
            if request.method == "POST":
                posts += 1
                if posts > 2:
                    await request.read()
                    await request.respond(404, body=b"gone")
                    return
            await protocol_handler(request, log)

        url, _log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        await client.connect(StreamableHttpTransport(url, open_get_stream=False))
        with pytest.raises(McpSessionExpiredError):
            await client.list_tools()
        await client.close()


@pytest.mark.tonio
async def test_closing_the_transport_ends_an_open_server_to_client_stream(monkeypatch):
    """pidrei-only: the GET stream's reader is parked on an open response;
    the close closes that response, which ends its connection."""
    async with loopback_servers(monkeypatch) as http_servers:
        hung_up = tonio.Event()
        notification = {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}

        async def handler(request, log):
            if request.method != "GET":
                await protocol_handler(request, log)
                return
            stream = await request.send_response(200, headers={"content-type": "text/event-stream"})
            await stream.send_data(f"data: {json.dumps(notification)}\n\n".encode())
            if await request.peer_closed():
                hung_up.set()

        url, _log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        streaming = tonio.Event()

        async def on_changed(_params):
            streaming.set()

        client.on_notification("notifications/tools/list_changed", on_changed)
        await client.connect(StreamableHttpTransport(url))
        await streaming.wait(_WAIT_S)
        assert streaming.is_set()
        await client.close()
        await hung_up.wait(_WAIT_S)
        assert hung_up.is_set()


class _HeldStream:
    """An SSE response that stays open until it is closed. Its close waits
    for `gate`, as a close that has not finished yet."""

    status = 200

    def __init__(self, gate: tonio.Event, closing: tonio.Event) -> None:
        self.headers = {"content-type": "text/event-stream"}
        self._gate = gate
        self._closing = closing
        self._ended = tonio.Event()
        self.reading = tonio.Event()
        self.closed = tonio.Event()

    async def iter_bytes(self):
        self.reading.set()
        await self._ended.wait(_WAIT_S)
        yield b""

    async def read(self) -> bytes:
        return b""

    async def close(self) -> None:
        self._closing.set()
        await self._gate.wait(_WAIT_S)
        self._ended.set()
        self.closed.set()


class _Accepted:
    status = 202

    def __init__(self) -> None:
        self.headers: dict[str, str] = {}

    async def read(self) -> bytes:
        return b""

    async def close(self) -> None:
        pass


@pytest.mark.tonio
async def test_a_close_whose_caller_is_cancelled_still_closes_the_responses_it_holds():
    """pidrei-only: a coroutine closing the transport can be cancelled by its
    scope. The responses are out of the transport's reach by then, so the
    close must not stop with its caller."""
    gate = tonio.Event()
    closing = tonio.Event()
    opened = tonio.Event()
    streams: list[_HeldStream] = []

    async def fetch(_url, *, method="GET", headers=None, body=None, timeout_ms=None):
        # The GET stream, and the stream answering the request.
        if method == "GET" or "id" in json.loads(body):
            stream = _HeldStream(gate, closing)
            streams.append(stream)
            if len(streams) == 2:
                opened.set()
            return stream
        return _Accepted()

    transport = StreamableHttpTransport("http://server.invalid/mcp", fetch=fetch)
    await transport.start()
    await transport.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    await transport.send({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "wait"}})
    await opened.wait(_WAIT_S)
    assert len(streams) == 2
    # A stream that is being read is registered with the transport.
    for stream in streams:
        await stream.reading.wait(_WAIT_S)
        assert stream.reading.is_set()

    async with tonio.scope(cancel_on_exc=True) as scope:
        scope.spawn(transport.close())
        # The close is parked closing a response when its scope is cancelled.
        await closing.wait(_WAIT_S)
        assert closing.is_set()
        scope.cancel()
    gate.set()

    for stream in streams:
        await stream.closed.wait(_WAIT_S)
    assert [stream.closed.is_set() for stream in streams] == [True, True]


@pytest.mark.tonio
async def test_closing_the_transport_ends_a_request_waiting_for_its_response():
    """pidrei-only: pi's close aborts every fetch in flight through the
    transport's signal. Here the close fires a token, and a request still
    waiting for its response head is cancelled where it is parked."""
    waiting = tonio.Event()
    cancelled = tonio.Event()
    never = tonio.Event()

    async def fetch(_url, *, method="GET", headers=None, body=None, timeout_ms=None):
        answered = False
        waiting.set()
        try:
            await never.wait(_WAIT_S)
            answered = True
        finally:
            if not answered:
                cancelled.set()
        return _Accepted()

    transport = StreamableHttpTransport("http://server.invalid/mcp", fetch=fetch)
    await transport.start()
    sent = transport.send({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "wait"}})
    await waiting.wait(_WAIT_S)
    assert waiting.is_set()

    await transport.close()

    await cancelled.wait(_WAIT_S)
    assert cancelled.is_set()
    with pytest.raises(McpConnectionClosedError):
        await sent


@pytest.mark.tonio
async def test_a_request_whose_headers_resolve_after_the_close_is_not_sent():
    """pidrei-only: a request can be waiting for its auth token when the
    transport closes. It fails as closed without reaching the server."""
    asked = tonio.Event()
    release = tonio.Event()
    requests: list[str] = []

    async def token() -> str | None:
        asked.set()
        await release.wait(_WAIT_S)
        return "tok"

    async def fetch(_url, *, method="GET", headers=None, body=None, timeout_ms=None):
        requests.append(method)
        return _Accepted()

    transport = StreamableHttpTransport(
        "http://server.invalid/mcp", fetch=fetch, auth_provider=AuthProvider(token=token)
    )
    await transport.start()
    sent = transport.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    await asked.wait(_WAIT_S)
    assert asked.is_set()

    await transport.close()
    release.set()

    with pytest.raises(McpConnectionClosedError):
        await sent
    assert requests == []


async def stateless_handler(request: Any, log: RequestLog, message: dict[str, Any] | None = None) -> None:
    """A server that only speaks MCP 2026-07-28, answering like SDK servers
    without legacy support: `initialize` gets a 400 with an
    `UnsupportedProtocolVersionError`."""
    if request.method != "POST":
        log.add(request.method, request)
        await request.respond(405)
        return
    if message is None:
        message = await read_json(request)
    log.add("POST", request, message)

    async def reply(status: int, payload: dict[str, Any]) -> None:
        # A session header the client must not send back.
        await request.respond(
            status,
            headers={"content-type": "application/json", "mcp-session-id": "ignored"},
            body=_json_body({"jsonrpc": "2.0", "id": message.get("id"), **payload}),
        )

    method = message.get("method")
    if method == "initialize":
        await reply(
            400,
            {
                "error": {
                    "code": -32022,
                    "message": "Unsupported protocol version",
                    "data": {"supported": ["2026-07-28"]},
                }
            },
        )
    elif method == "server/discover":
        await reply(200, {"result": {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}}})
    elif method == "tools/list":
        tool = {
            "name": "deploy",
            "inputSchema": {"type": "object", "properties": {"region": {"type": "string", "x-mcp-header": "Region"}}},
        }
        await reply(200, {"result": {"tools": [tool]}})
    elif method == "resources/read":
        await reply(404, {"error": {"code": -32602, "message": "Unknown resource"}})
    else:
        result = {"jsonrpc": "2.0", "id": message["id"], "result": {"content": [{"type": "text", "text": "done"}]}}
        await request.respond(
            200, headers={"content-type": "text/event-stream"}, body=f"id: 1\ndata: {json.dumps(result)}\n\n".encode()
        )


def _method_of(entry: dict[str, Any]) -> str:
    return (entry["message"] or {}).get("method") or entry["method"]


# StreamableHttpTransport on the stateless revision (2026-07-28)


@pytest.mark.tonio
async def test_falls_back_from_a_rejected_initialize_and_sends_requests_without_a_session(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:
        url, log = await start_server(http_servers, stateless_handler)
        transport = StreamableHttpTransport(url)
        client = McpClient(name="http-test", version="1.0.0")
        await client.connect(transport)
        assert client.protocol_version == "2026-07-28"
        await client.list_tools()
        assert await client.call_tool("deploy", {"region": "Z\N{LATIN SMALL LETTER U WITH DIAERESIS}rich"}) == {
            "content": [{"type": "text", "text": "done"}]
        }
        with pytest.raises(McpError) as caught:
            await client.read_resource("file:///missing")
        assert (caught.value.code, caught.value.message) == (-32602, "Unknown resource")
        await client.close()
        assert transport.session_id is None

        entries = log.snapshot()
        # No GET stream, no session to delete, no handshake notification.
        assert [_method_of(entry) for entry in entries] == [
            "initialize",
            "server/discover",
            "tools/list",
            "tools/call",
            "resources/read",
        ]
        initialize, *stateless = entries
        assert "mcp-method" not in initialize["headers"]
        for entry in stateless:
            assert entry["headers"]["mcp-protocol-version"] == "2026-07-28"
            assert entry["headers"]["mcp-method"] == entry["message"]["method"]
            assert "mcp-session-id" not in entry["headers"]
        call = next(entry for entry in entries if _method_of(entry) == "tools/call")
        assert call["headers"]["mcp-name"] == "deploy"
        assert call["headers"]["mcp-param-region"] == "=?base64?WsO8cmljaA==?="
        read = next(entry for entry in entries if _method_of(entry) == "resources/read")
        assert read["headers"]["mcp-name"] == "file:///missing"


@pytest.mark.tonio
async def test_drops_the_session_of_an_initialize_answered_with_the_stateless_revision(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:

        async def handler(request, log):
            if request.method != "POST":
                await stateless_handler(request, log)
                return
            message = await read_json(request)
            if message.get("method") != "initialize":
                await stateless_handler(request, log, message)
                return
            log.add("POST", request, message)
            await request.respond(
                200,
                headers={"content-type": "application/json", "mcp-session-id": "session-1"},
                body=_json_body(
                    {
                        "jsonrpc": "2.0",
                        "id": message["id"],
                        "result": {
                            "protocolVersion": "2026-07-28",
                            "capabilities": {},
                            "serverInfo": {"name": "s", "version": "1"},
                        },
                    }
                ),
            )

        url, log = await start_server(http_servers, handler)
        transport = StreamableHttpTransport(url)
        client = McpClient(name="http-test", version="1.0.0")
        await client.connect(transport)
        await client.list_tools()
        await client.close()
        entries = log.snapshot()
        assert [_method_of(entry) for entry in entries] == ["initialize", "server/discover", "tools/list"]
        assert all("mcp-session-id" not in entry["headers"] for entry in entries[1:])


@pytest.mark.tonio
async def test_reports_a_sign_in_a_stateless_server_requires_after_rejecting_initialize(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:

        async def handler(request, _log):
            message = await read_json(request)
            if message.get("method") == "initialize":
                await request.respond(
                    400,
                    headers={"content-type": "application/json"},
                    body=_json_body(
                        {
                            "jsonrpc": "2.0",
                            "id": message["id"],
                            "error": {"code": -32020, "message": "Missing MCP-Protocol-Version header"},
                        }
                    ),
                )
                return
            await request.respond(
                401, headers={"www-authenticate": 'Bearer resource_metadata="https://example.com/meta"'}
            )

        url, _log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        with pytest.raises(McpAuthRequiredError) as caught:
            await client.connect(StreamableHttpTransport(url))
        assert caught.value.status == 401


@pytest.mark.tonio
async def test_keeps_a_subscription_on_its_response_stream_and_ends_it_by_closing_the_stream(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:
        stream_closed = tonio.Event()

        async def handler(request, log):
            if request.method != "POST":
                await stateless_handler(request, log)
                return
            message = await read_json(request)
            if message.get("method") != "subscriptions/listen":
                await stateless_handler(request, log, message)
                return
            log.add("POST", request, message)
            stream = await request.send_response(200, headers={"content-type": "text/event-stream"})
            meta = {"io.modelcontextprotocol/subscriptionId": message["id"]}
            ack = {
                "jsonrpc": "2.0",
                "method": "notifications/subscriptions/acknowledged",
                "params": {"_meta": meta, "notifications": {"toolsListChanged": True}},
            }
            changed = {"jsonrpc": "2.0", "method": "notifications/tools/list_changed", "params": {"_meta": meta}}
            await stream.send_data(f"data: {json.dumps(ack)}\n\ndata: {json.dumps(changed)}\n\n".encode())
            if await request.peer_closed():
                stream_closed.set()

        url, log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        await client.connect(StreamableHttpTransport(url))
        changes: list[Any] = []
        changed_once = tonio.Event()

        async def on_changed(params):
            changes.append(params)
            changed_once.set()

        client.on_notification("notifications/tools/list_changed", on_changed)
        subscription = await client.listen({"toolsListChanged": True})
        await changed_once.wait(_WAIT_S)
        assert len(changes) == 1
        subscription.close()
        await subscription.closed
        await stream_closed.wait(_WAIT_S)
        assert stream_closed.is_set()
        await client.close()
        listen = next(entry for entry in log.snapshot() if _method_of(entry) == "subscriptions/listen")
        assert listen["headers"]["mcp-method"] == "subscriptions/listen"
        assert not any(_method_of(entry) == "notifications/cancelled" for entry in log.snapshot())


@pytest.mark.tonio
async def test_cancels_a_request_by_closing_its_response_stream_and_does_not_resume_streams(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:
        closed: list[str] = []
        streaming = tonio.Event()
        hung_up = tonio.Event()

        async def handler(request, log):
            if request.method != "POST":
                await stateless_handler(request, log)
                return
            message = await read_json(request)
            if message.get("method") != "tools/call":
                await stateless_handler(request, log, message)
                return
            log.add("POST", request, message)
            name = _tool_name(message)
            if name == "dropped":
                # An event id would let a legacy client resume; this stream ends without an answer.
                await request.respond(
                    200, headers={"content-type": "text/event-stream"}, body=b"id: 1\nretry: 5\ndata:\n\n"
                )
                return
            stream = await request.send_response(200, headers={"content-type": "text/event-stream"})
            await stream.send_data(b": waiting\n\n")
            streaming.set()
            if await request.peer_closed():
                closed.append(str(name))
                hung_up.set()

        url, log = await start_server(http_servers, handler)
        client = McpClient(name="http-test", version="1.0.0")
        await client.connect(StreamableHttpTransport(url))

        cancel = CancelToken()

        async def abort_once_streaming():
            await streaming.wait(_WAIT_S)
            cancel.cancel(AbortError("stop"))

        tonio.spawn.without_tracking(abort_once_streaming())
        with pytest.raises(McpAbortError, match="MCP request aborted"):
            await client.call_tool("wait", {}, cancel=cancel)
        await hung_up.wait(_WAIT_S)
        assert closed == ["wait"]

        with pytest.raises(Exception, match="MCP response stream failed: stream ended without a response"):
            await client.call_tool("dropped")
        await client.close()
        assert not any(entry["method"] == "GET" for entry in log.snapshot())
        assert not any(_method_of(entry) == "notifications/cancelled" for entry in log.snapshot())
