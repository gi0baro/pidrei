"""Mirror of pi mcp src/transports/stdio.ts.

The server runs in its own process group (`start_new_session`), so closing
the transport can terminate the server's children too: wrappers like `npx`
or `uvx` would otherwise leave the server behind.

"Closed" means what Node's child `close` event means: the process exited
and both of its output pipes reached EOF. A child of the server still
holding a pipe keeps the transport open until it exits too (or until the
close's deadline, below), and keeps the group tracked for
`kill_live_process_groups()`. Nothing here registers an exit hook: the
application calls that function on the exits that leave without closing
the transport.

The framing of stdout and the stderr tail are `lines.py`'s.

Messages to the server are written by one writer coroutine over a channel,
in the order they were sent. Closing ends stdin once the queued messages
are written (Node's `stdin.end()`), then escalates per the spec: SIGTERM to
the group after a grace period, SIGKILL after the close timeout, and once
the process has closed, SIGTERM again for children that ignored stdin
closing. A server that already exited gets the same escalation: children
it left behind can still hold its pipes. A server that closes on its own,
before any `close()`, gets that last SIGTERM too: a wrapper's server or a
helper with pipes of its own would otherwise outlive it. The escalation
keeps running if the coroutine awaiting `close()` is cancelled.

At the deadline (the grace plus the close timeout), after its SIGKILL, the
transport gives up the pipes: it closes its ends of stdout and stderr, and
each reader ends on the error its parked read gets. A process no kill
reaches (one that left the group) can otherwise hold them open forever, and
the close would wait for it. That process keeps running; a server still
alive is still waited for.
"""

import os
import signal
import subprocess
import threading
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import tonio.colored as tonio
from tonio.colored.sync import channel

from pidrei_utils import timers
from pidrei_utils.cancel import CancelToken

from ..protocol.jsonrpc import JsonRpcMessage, McpConnectionClosedError, stringify
from .lines import JsonRpcLineReader
from .transport import SendResult, TransportEvents


DEFAULT_CLOSE_TIMEOUT_MS = 2_000
# How long a server gets to exit on its own after stdin closes, before it is sent SIGTERM.
STDIN_CLOSE_GRACE_MS = 500

# Process groups of running servers, killed by `kill_live_process_groups()` if the host exits without closing them.
_live_process_groups: set[int] = set()
_live_guard = threading.Lock()


def _kill_process_tree(pid: int, sig: int, *, child_reaped: bool) -> None:
    try:
        # The whole group, so wrappers like `npx` or `uvx` do not leave the server behind.
        os.killpg(pid, sig)
        return
    except OSError:
        # The group is gone or was never created; fall back to the direct child.
        pass
    if child_reaped:
        # Node's `child.kill()` does nothing once the child is gone; a reaped
        # pid may already belong to another process.
        return
    try:
        os.kill(pid, sig)
    except OSError:
        pass


def kill_live_process_groups() -> None:
    """SIGTERM to the process group of every server not closed yet.

    For an exit that leaves without closing its transports (pi's `process`
    `exit` hook). The application calls it on such an exit: no hook is
    registered with the interpreter, since the runtime governs the exits.
    """
    with _live_guard:
        pids = list(_live_process_groups)
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            pass


def _track_process_group(pid: int) -> None:
    with _live_guard:
        _live_process_groups.add(pid)


def _untrack_process_group(pid: int) -> None:
    with _live_guard:
        _live_process_groups.discard(pid)


@dataclass(frozen=True, slots=True)
class StdioTransportOptions:
    command: str
    args: tuple[str, ...] | None = None
    cwd: str | None = None
    env: dict[str, str] | None = None
    inherit_env: bool = True
    stderr: Literal["pipe", "inherit"] = "pipe"
    on_stderr: Callable[[str], Awaitable[None]] | None = None
    max_message_bytes: int | None = None
    max_stderr_bytes: int | None = None
    # Time to wait for the server to exit after SIGTERM before sending SIGKILL. Default: 2000.
    close_timeout_ms: float | None = None


class StdioTransport(TransportEvents):
    def __init__(
        self,
        command: str,
        *,
        args: Sequence[str] | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        inherit_env: bool = True,
        stderr: Literal["pipe", "inherit"] = "pipe",
        on_stderr: Callable[[str], Awaitable[None]] | None = None,
        max_message_bytes: int | None = None,
        max_stderr_bytes: int | None = None,
        close_timeout_ms: float | None = None,
    ) -> None:
        super().__init__()
        self.options = StdioTransportOptions(
            command=command,
            args=tuple(args) if args is not None else None,
            cwd=cwd,
            env=dict(env) if env is not None else None,
            inherit_env=inherit_env,
            stderr=stderr,
            on_stderr=on_stderr,
            max_message_bytes=max_message_bytes,
            max_stderr_bytes=max_stderr_bytes,
            close_timeout_ms=close_timeout_ms,
        )
        self._lock = threading.Lock()
        self._process: Any = None
        self._pid: int | None = None
        self._started = False
        self._closed = False
        # Set once the server process exited and was reaped; its pipes may still be open.
        self._reaped = tonio.Event()
        self._escalation: tuple[timers.Timeout, timers.Timeout] | None = None
        # Set by the close's deadline before it closes the output pipes: the readers' errors from then on are its own.
        self._pipes_given_up = False
        self._process_closed = tonio.Event()
        self._lines = JsonRpcLineReader(
            max_message_bytes=max_message_bytes,
            max_stderr_bytes=max_stderr_bytes,
            on_stderr=on_stderr,
            on_message=self._emit_message,
            on_error=self._emit_error,
        )
        self._writes_sender, self._writes_receiver = channel.unbounded()

    @property
    def pid(self) -> int | None:
        return self._pid

    @property
    def stderr(self) -> str:
        return self._lines.stderr

    async def start(self) -> None:
        with self._lock:
            if self._started:
                raise RuntimeError("MCP stdio transport already started")
            if self._closed:
                raise McpConnectionClosedError()
            self._started = True
        options = self.options
        if options.inherit_env:
            env = {**os.environ, **(options.env or {})}
        else:
            env = dict(options.env or {})
        process = await tonio.open_process(
            [options.command, *(options.args or ())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None if options.stderr == "inherit" else subprocess.PIPE,
            cwd=options.cwd,
            env=env,
            start_new_session=True,
        )
        pid = process.pid
        _track_process_group(pid)
        with self._lock:
            closed_meanwhile = self._closed
            self._process = process
            self._pid = pid
        # Readers and the reaper run whatever happens next, so the process is
        # always reaped and its group untracked.
        stdout_done = tonio.Event()
        stderr_done = tonio.Event()
        tonio.spawn.without_tracking(self._read_stdout(process.stdout, stdout_done))
        if process.stderr is not None:
            tonio.spawn.without_tracking(self._read_stderr(process.stderr, stderr_done))
        else:
            stderr_done.set()
        tonio.spawn.without_tracking(self._reap(process, stdout_done, stderr_done))
        if closed_meanwhile:
            # `close()` ran while the process was being spawned and found no
            # child to stop: nothing will ever be sent to this one.
            process.stdin.close()
            _kill_process_tree(pid, signal.SIGKILL, child_reaped=False)
            raise McpConnectionClosedError()
        tonio.spawn.without_tracking(self._write_loop(process.stdin))

    def send(
        self, message: JsonRpcMessage, *, cancel: CancelToken | None = None, headers: dict[str, str] | None = None
    ) -> SendResult:
        payload = f"{stringify(message)}\n".encode()
        with self._lock:
            if not self._started or self._closed or self._process is None or self._process_closed.is_set():
                return SendResult.failed(McpConnectionClosedError())
            result = SendResult()
            self._writes_sender.send((payload, result))
            return result

    async def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            # Pi drops its child at the close event: a server already closed has nothing left to stop.
            no_child = self._process is None or self._process_closed.is_set()
            if not no_child:
                # The writer writes what is queued, then ends stdin.
                self._writes_sender.close()
                # Shutdown per the spec: close stdin and let the server exit,
                # then SIGTERM, then SIGKILL. A server that already exited
                # can leave children holding its pipes; the group cleanup
                # still has to run for them.
                close_timeout_ms = self.options.close_timeout_ms
                if close_timeout_ms is None:
                    close_timeout_ms = DEFAULT_CLOSE_TIMEOUT_MS
                grace = min(STDIN_CLOSE_GRACE_MS, close_timeout_ms)
                self._escalation = (
                    timers.Timeout(grace, lambda: self._signal_server(signal.SIGTERM)),
                    timers.Timeout(grace + close_timeout_ms, self._close_deadline),
                )
        if no_child:
            self._emit_close()
            return
        await self._process_closed.wait()

    def _signal_server(self, sig: int) -> None:
        """An escalation step. A timer that fired just before the reaper
        cancelled it still runs: the reaped flag keeps it off the bare pid."""
        with self._lock:
            pid, reaped = self._pid, self._reaped.is_set()
        if pid is not None:
            _kill_process_tree(pid, sig, child_reaped=reaped)

    def _close_deadline(self) -> None:
        """The last escalation step: SIGKILL, then the output pipes are given up.

        A process no kill reaches (another process group) can hold the pipes
        open forever, and the close waits for them. Closing the streams wakes
        each parked reader with an error, which it does not report. Like
        `_signal_server`, this can run just after the reaper finished: the
        readers are gone by then, and closing their streams changes nothing.
        """
        self._signal_server(signal.SIGKILL)
        with self._lock:
            self._pipes_given_up = True
            process = self._process
        for stream in (process.stdout, process.stderr):
            if stream is None:
                continue
            try:
                stream.close()
            except Exception:
                pass

    def _read_failed(self, error: OSError | RuntimeError) -> None:
        """A read that failed on its stream: `OSError` from a parked read,
        `RuntimeError` from one started on a stream already closed. Once the
        deadline gave the pipes up, that is the transport's own close: pi's
        `destroy()` emits no error."""
        with self._lock:
            given_up = self._pipes_given_up
        if not given_up:
            self._emit_error(error)

    async def _write_loop(self, stdin: Any) -> None:
        while True:
            try:
                payload, result = await self._writes_receiver.receive()
            except BrokenPipeError:
                break
            try:
                await stdin.send_all(payload)
            except Exception as error:
                result.settle(error)
                with self._lock:
                    closed = self._closed
                if not closed:
                    self._emit_error(error)
                continue
            result.settle()
        try:
            stdin.close()
        except Exception:
            pass

    async def _read_stdout(self, stream: Any, done: tonio.Event) -> None:
        try:
            while chunk := await stream.receive_some():
                self._lines.read_stdout(chunk)
        except (OSError, RuntimeError) as error:
            self._read_failed(error)
        except Exception as error:
            self._emit_error(error)
        finally:
            done.set()

    async def _read_stderr(self, stream: Any, done: tonio.Event) -> None:
        try:
            while chunk := await stream.receive_some():
                await self._lines.read_stderr(chunk)
        except (OSError, RuntimeError) as error:
            self._read_failed(error)
        except Exception as error:
            self._emit_error(error)
        finally:
            done.set()

    async def _reap(self, process: Any, stdout_done: tonio.Event, stderr_done: tonio.Event) -> None:
        try:
            try:
                await process.wait()
            finally:
                self._reaped.set()
            await tonio.Waiter(stdout_done, stderr_done)
            # Children of the server that ignored stdin closing would otherwise outlive it, and so would
            # those of a server that ended on its own (a wrapper's server, a helper with pipes of its own).
            # Signalled before the group is untracked, so an immediate exit in between still signals it, and
            # before the close is announced: `close()` returns on it, and the program may exit next.
            _kill_process_tree(process.pid, signal.SIGTERM, child_reaped=True)
        finally:
            # Not at the exit: children of the server can outlive it while still holding its pipes.
            _untrack_process_group(process.pid)
        self._lines.end()
        with self._lock:
            escalation, self._escalation = self._escalation, None
            # Nothing more can be written to a process that is gone.
            self._writes_sender.close()
            self._process_closed.set()
        if escalation is not None:
            for timer in escalation:
                timer.cancel()
        self._emit_close()
