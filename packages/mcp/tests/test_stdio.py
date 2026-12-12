"""Mirror of pi mcp test/stdio.test.ts. The Node fixtures are Python scripts
run with this interpreter.

Not mirrored: "kills the server's tree when the host exits without closing
it". pi kills the groups of servers still running from the transport's
`process` `exit` hook; `pidrei_mcp` registers no exit hook, the application
calls `kill_live_process_groups()` on its immediate exits (PiDrei's
`hard_exit()`, covered in the pidrei suite's `test_fd_io.py`).
"""

import os
import re
import signal
import sys
from pathlib import Path

import pytest
import tonio.colored as tonio
from tonio.colored import net

from pidrei_mcp import McpClient, StdioTransport
from pidrei_utils import timers


_FIXTURES = Path(__file__).resolve().parent / "fixtures"
_WAIT_S = 5.0


def _stderr_watch(needle: str):
    """An `on_stderr` collecting the chunks, and an Event set once they
    contain `needle`."""
    chunks: list[str] = []
    seen = tonio.Event()

    async def on_stderr(chunk: str) -> None:
        chunks.append(chunk)
        if needle in "".join(chunks):
            seen.set()

    return chunks, seen, on_stderr


@pytest.mark.tonio
async def test_connects_to_a_newline_delimited_mcp_server_and_captures_stderr():
    chunks, ready, on_stderr = _stderr_watch("stdio fixture ready")
    transport = StdioTransport(sys.executable, args=[str(_FIXTURES / "stdio_server.py")], on_stderr=on_stderr)
    client = McpClient(name="stdio-test", version="1.0.0")
    await client.connect(transport)
    assert await client.list_tools() == [{"name": "echo", "inputSchema": {"type": "object"}}]
    assert await client.call_tool("echo", {"text": "hello"}) == {"content": [{"type": "text", "text": "hello"}]}
    assert isinstance(transport.pid, int)
    await ready.wait(_WAIT_S)
    assert "stdio fixture ready" in "".join(chunks)
    assert "stdio fixture ready" in transport.stderr
    await client.close()
    assert client.connection_state == "closed"


@pytest.mark.tonio
async def test_kills_a_server_that_ignores_shutdown_including_its_children():
    _chunks, spawned, on_stderr = _stderr_watch("grandchild ")
    transport = StdioTransport(
        sys.executable, args=[str(_FIXTURES / "stubborn_server.py")], close_timeout_ms=100, on_stderr=on_stderr
    )
    client = McpClient(name="stdio-test", version="1.0.0")
    await client.connect(transport)
    await spawned.wait(_WAIT_S)
    assert spawned.is_set()

    # The close waits for the server's stderr to reach EOF, and the
    # grandchild held it: completing means both are gone.
    _result, completed = await tonio.time.timeout(client.close(), _WAIT_S)
    assert completed


@pytest.mark.tonio
async def test_kills_children_still_holding_the_pipes_after_the_server_process_exited():
    """pi polls `isAlive` for the server's death and the helper's; here the
    transport's reaped Event marks the first. A dead process answers
    `kill(pid, 0)` until it is reaped, and the helper's reaper is init, so
    its death is read from the close instead: the helper holds both pipes,
    and the close returns only once they reached EOF."""
    helper_pid: list[int] = []
    announced = tonio.Event()

    async def on_stderr(_chunk: str) -> None:
        match = re.search(r"helper (\d+)\n", transport.stderr)
        if match and not helper_pid:
            helper_pid.append(int(match[1]))
            announced.set()

    close_events = 0
    closed = tonio.Event()

    async def on_close() -> None:
        nonlocal close_events
        close_events += 1
        closed.set()

    transport = StdioTransport(
        sys.executable, args=[str(_FIXTURES / "exiting_parent_server.py")], close_timeout_ms=100, on_stderr=on_stderr
    )
    transport.on_close(on_close)
    await transport.start()
    helper_gone = False
    try:
        await announced.wait(_WAIT_S)
        assert announced.is_set()
        await transport._reaped.wait(_WAIT_S)
        assert transport._reaped.is_set()
        os.kill(helper_pid[0], 0)
        assert not closed.is_set()

        _result, completed = await tonio.time.timeout(transport.close(), _WAIT_S)
        assert completed
        helper_gone = True
        await closed.wait(_WAIT_S)
        assert close_events == 1
    finally:
        # Only a helper that may still run: a gone one's pid can belong to another process by now.
        if not helper_gone:
            for pid in helper_pid:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass


@pytest.mark.tonio
async def test_finishes_closing_at_the_deadline_when_an_unreachable_helper_keeps_the_pipes_open(monkeypatch):
    """pi #12749: the helper is outside every kill's reach (another process
    group), and holds the server's stdout and stderr.

    pi lets the deadline pass and checks that at least its 200 ms went by.
    Here the deadline timer is held back and fired by hand, so nothing is
    measured: the close is still waiting until the deadline fires, and the
    timer is armed for the stdin grace plus the close timeout."""
    helper_pid: list[int] = []
    announced = tonio.Event()

    async def on_stderr(_chunk: str) -> None:
        match = re.search(r"helper (\d+)\n", transport.stderr)
        if match and not helper_pid:
            helper_pid.append(int(match[1]))
            announced.set()

    close_events = 0
    closed = tonio.Event()

    async def on_close() -> None:
        nonlocal close_events
        close_events += 1
        closed.set()

    transport = StdioTransport(
        sys.executable,
        args=[str(_FIXTURES / "escaping_launcher_server.py")],
        close_timeout_ms=100,
        on_stderr=on_stderr,
    )
    transport.on_close(on_close)

    # The close deadline is held back; every other timer runs as usual.
    start_timer = timers._start
    deadline_delays: list[float] = []
    deadline_armed = tonio.Event()

    def hold_back_the_deadline(cancelled, delay_ms, fn, repeat, on_error) -> None:
        if fn == transport._close_deadline:
            deadline_delays.append(delay_ms)
            deadline_armed.set()
            return
        start_timer(cancelled, delay_ms, fn, repeat, on_error)

    monkeypatch.setattr(timers, "_start", hold_back_the_deadline)

    finished = tonio.Event()

    async def close() -> None:
        await transport.close()
        finished.set()

    await transport.start()
    try:
        await announced.wait(_WAIT_S)
        assert announced.is_set()

        async with tonio.scope(cancel_on_exc=True) as scope:
            scope.spawn(close())
            await deadline_armed.wait(_WAIT_S)
            # The deadline: the stdin grace (capped at close_timeout_ms) plus close_timeout_ms.
            assert deadline_delays == [200]
            # Only the deadline gives the pipes up: until it fires the close waits for them.
            assert not finished.is_set()
            assert close_events == 0
            transport._close_deadline()
            await finished.wait(_WAIT_S)
            assert finished.is_set()
        await closed.wait(_WAIT_S)
        assert close_events == 1
        # Still alive: raises if it is gone.
        os.kill(helper_pid[0], 0)
    finally:
        for pid in helper_pid:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


@pytest.mark.tonio
async def test_kills_the_children_of_a_server_that_exited_on_its_own_before_any_close():
    """pi polls `isAlive` for the helper's death. The helper holds none of the
    server's pipes, so the close says nothing about it; it holds a connection
    to the test instead, and its death is read as that connection's end of
    file."""
    helper_pid: list[int] = []
    announced = tonio.Event()

    async def on_stderr(_chunk: str) -> None:
        match = re.search(r"helper (\d+)\n", transport.stderr)
        if match and not helper_pid:
            helper_pid.append(int(match[1]))
            announced.set()

    closed = tonio.Event()

    async def on_close() -> None:
        closed.set()

    listener = (await net.open_tcp_listeners(0, host="127.0.0.1"))[0]
    watch = None
    helper_gone = False
    try:
        port = listener.socket.getsockname()[1]
        transport = StdioTransport(
            sys.executable, args=[str(_FIXTURES / "exiting_wrapper_server.py"), str(port)], on_stderr=on_stderr
        )
        transport.on_close(on_close)
        await transport.start()
        watch, accepted = await tonio.time.timeout(listener.accept(), _WAIT_S)
        assert accepted
        await announced.wait(_WAIT_S)
        assert announced.is_set()

        await closed.wait(_WAIT_S)
        assert closed.is_set()
        chunk, completed = await tonio.time.timeout(watch.receive_some(), _WAIT_S)
        assert (chunk, completed) == (b"", True), "the helper is still running"
        helper_gone = True
    finally:
        # Only a helper that may still run: a gone one's pid can belong to another process by now.
        if not helper_gone:
            for pid in helper_pid:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        if watch is not None:
            watch.close()
        listener.close()
