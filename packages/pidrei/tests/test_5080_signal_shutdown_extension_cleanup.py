"""Mirror of pi's regressions/5080-signal-shutdown-extension-cleanup.test.ts.

On SIGTERM/SIGHUP the graceful shutdown must emit `session_shutdown`
(`runtime_host.dispose`) BEFORE touching the terminal. Extension teardown such
as removing a socket does not write to the tty, so it must not be skipped if a
later terminal-restore write fails on a dead or stalled terminal. The
interactive quit path (Ctrl+D, /quit) keeps the opposite order, to preserve the
final TUI frame.

pi calls the unbound prototype method with a duck-typed `this`; the same here,
with `InteractiveMode.shutdown` called on a stand-in object. pi stubs
`process.exit` to throw; pidrei exits through `os._exit`, so that is what gets
stubbed.
"""

import contextlib
import errno
import io
import os
import shutil
import tempfile
import termios
import threading
from types import SimpleNamespace

import pytest
import tonio.colored as tonio

from pidrei.config import APP_NAME
from pidrei.modes.interactive import interactive_mode
from pidrei.modes.interactive.interactive_mode import InteractiveMode
from pidrei.utils.colors import dim

from .ui_timer_helpers import manual_ui_timers


class ProcessExitError(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"os._exit({code})")
        self.code = code


@contextlib.contextmanager
def _stubbed_exit():
    """Context manager (predates tonio 0.9.14 yield-fixture support)."""
    original = os._exit

    def fake_exit(code: int) -> None:
        raise ProcessExitError(code)

    os._exit = fake_exit
    try:
        yield
    finally:
        os._exit = original


class _RecordedExits:
    """`os._exit` that records the code and returns, as pi's `process.exit`
    mock does for the lost-terminal cases: there the exit runs on a spawned
    coroutine, where a raise would go nowhere."""

    def __init__(self) -> None:
        self.codes: list[int] = []
        self._guard = threading.Lock()
        self._reached: dict[int, tonio.Event] = {}

    def _event(self, count: int) -> tonio.Event:
        return self._reached.setdefault(count, tonio.Event())

    def __call__(self, code: int) -> None:
        with self._guard:
            self.codes.append(code)
            event = self._event(len(self.codes))
        event.set()

    async def wait_for(self, count: int) -> bool:
        """Wait (bounded) until `count` exits were recorded."""
        with self._guard:
            event = self._event(count)
        await event.wait(5)
        return event.is_set()


@contextlib.contextmanager
def _recorded_exits():
    """Leave it only once every exit a spawned coroutine still holds has run:
    after it, `os._exit` is the real one again."""
    original = os._exit
    exits = _RecordedExits()
    os._exit = exits
    try:
        yield exits
    finally:
        os._exit = original


class _TtyBuffer(io.StringIO):
    """pi sets `process.stdout.isTTY`; `format_resume_command` gates on
    `stdout_isatty()`, which asks `sys.stdout`, so the stand-in has to claim to
    be one."""

    def isatty(self) -> bool:
        return True


@contextlib.contextmanager
def _captured_stdout():
    """The resume hint is written with the output guard's `write_stdout`,
    swapped on the module; `sys.stdout` only answers `isatty()`."""
    import sys

    from pidrei.modes.interactive import interactive_mode

    original = sys.stdout
    original_write_stdout = interactive_mode.write_stdout
    buffer = _TtyBuffer()
    sys.stdout = buffer
    interactive_mode.write_stdout = buffer.write
    try:
        yield buffer
    finally:
        sys.stdout = original
        interactive_mode.write_stdout = original_write_stdout


def create_session_manager(session_file: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        is_persisted=lambda: session_file is not None,
        get_session_file=lambda: session_file,
        # The session manager's record of the file, which the resume hint asks in place of pi's `existsSync`.
        has_session_file=lambda: session_file is not None,
        get_session_id=lambda: "test-session",
        get_session_dir=lambda: session_file and os.path.dirname(session_file),
        get_custom_session_dir=lambda: None,
    )


async def _noop_async() -> None:
    """`InteractiveThemeController.disable_auto_sync` is async (it toggles
    terminal notifications, which is a terminal write)."""


def create_context(order: list[str], session_manager=None) -> SimpleNamespace:
    async def dispose() -> None:
        order.append("dispose")

    async def drain_input(_timeout_ms) -> None:
        order.append("drainInput")

    async def stop() -> None:
        order.append("stop")

    context = SimpleNamespace(
        _is_shutting_down=False,
        _terminal_lost=False,
        _shutdown_guard=threading.Lock(),
        _unregister_signal_handlers=lambda: None,
        runtime_host=SimpleNamespace(dispose=dispose),
        ui=SimpleNamespace(terminal=SimpleNamespace(drain_input=drain_input)),
        _theme_controller=SimpleNamespace(disable_auto_sync=_noop_async),
        stop=stop,
        session_manager=session_manager if session_manager is not None else create_session_manager(),
        # No OSC 7577 token: pi's `programResume` is undefined on its stand-in.
        _program_resume=None,
    )
    context._handle_terminal_lost = lambda: InteractiveMode._handle_terminal_lost(context)
    return context


async def call_shutdown(context, options: dict | None = None) -> None:
    with contextlib.suppress(ProcessExitError):
        await InteractiveMode.shutdown(context, options)


@pytest.fixture
def temp_session_file(request):
    directory = tempfile.mkdtemp(prefix="pidrei-shutdown-resume-hint-")
    request.addfinalizer(lambda: shutil.rmtree(directory, ignore_errors=True))
    path = os.path.join(directory, "session.jsonl")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n")
    return path


@pytest.mark.tonio
async def test_signal_triggered_shutdown_emits_session_shutdown_before_terminal_writes():
    order: list[str] = []
    context = create_context(order)

    with _stubbed_exit():
        await call_shutdown(context, {"fromSignal": True})

    assert order == ["dispose", "drainInput", "stop"]
    assert context._is_shutting_down is True


@pytest.mark.tonio
async def test_interactive_quit_stops_the_tui_before_emitting_session_shutdown():
    order: list[str] = []
    context = create_context(order)

    with _stubbed_exit():
        await call_shutdown(context)

    assert order == ["drainInput", "stop", "dispose"]


@pytest.mark.tonio
async def test_interactive_quit_prints_a_resume_hint_for_persisted_sessions(temp_session_file):
    order: list[str] = []
    context = create_context(order, create_session_manager(temp_session_file))

    with _stubbed_exit(), _captured_stdout() as out:
        await call_shutdown(context)
        # `dim()` decides on colour from the *current* stdout, so the expected
        # string has to be built while the tty stand-in is still installed.
        # Command on its own line (#12237).
        expected = f"{dim('To resume this session:')}\n{APP_NAME} --session test-session\n"

    assert order == ["drainInput", "stop", "dispose"]
    assert out.getvalue() == expected


@pytest.mark.tonio
async def test_signal_triggered_shutdown_does_not_print_a_resume_hint(temp_session_file):
    order: list[str] = []
    context = create_context(order, create_session_manager(temp_session_file))

    with _stubbed_exit(), _captured_stdout() as out:
        await call_shutdown(context, {"fromSignal": True})

    assert "To resume this session:" not in out.getvalue()


@pytest.mark.tonio
async def test_re_entrant_shutdown_is_a_no_op():
    order: list[str] = []
    context = create_context(order)
    context._is_shutting_down = True

    with _stubbed_exit():
        await call_shutdown(context, {"fromSignal": True})

    assert order == []


# No pi counterpart: pi's restore writes report a dead terminal to the stream
# error handler while `shutdown` goes on; here they raise out of `stop()`, and
# shutdown's own arm hands the error to `_handle_terminal_lost`, which only
# bounds the running shutdown (pi's "a running shutdown (SIGHUP) is not cut
# short, only bounded", below, from the shutdown's side).
@pytest.mark.tonio
@pytest.mark.parametrize(
    ("options", "expected_order"),
    [({"fromSignal": True}, ["dispose", "drainInput", "stop"]), (None, ["drainInput", "stop", "dispose"])],
    ids=["signal", "interactive quit"],
)
async def test_a_dead_terminal_during_shutdown_bounds_it_instead_of_cutting_it_short(options, expected_order):
    order: list[str] = []
    context = create_context(order)

    async def stop() -> None:
        order.append("stop")
        raise OSError(errno.EIO, "write EIO")

    context.stop = stop

    with manual_ui_timers() as timers, _stubbed_exit(), pytest.raises(ProcessExitError) as exited:
        await InteractiveMode.shutdown(context, options)

    assert order == expected_order
    assert exited.value.code == 0
    assert [delay_ms for delay_ms, _cancelled, _fire in timers.scheduled] == [5000]


# Regression for the `read EIO` crash reports (crash_tty_read_eio) and pi #12317.
#
# When the terminal goes away, stdin reads and raw mode fail with EIO (pidrei
# is left in an orphaned background process group) or ENOTTY (macOS revoked
# the tty). The input reader hands a failed read to the crash handler
# (`_uncaught_crash`, through the TUI's `report_error`), and a raw-mode
# failure reaches it as an uncaught error. pidrei must then shut down like a
# hangup: let extensions clean up (session_shutdown) without writing to the
# terminal, then exit with 129.
#
# pi tests its stream `error` listeners and `uncaughtCrash` apart; here the
# terminal's errors reach `_uncaught_crash`, so the cases below call it. Not
# mirrored:
# - pi's stdout rows ("write EIO", and "write EPIPE", a Windows console host
#   that died): the output pump swallows a failed write, so a lost terminal is
#   noticed through SIGHUP, a failed stdin read or raw mode.
# - The crash record (`terminal_lost`, `/bug`): pidrei has no crash log. "Not
#   recorded" is the terminal left alone (`ui.stop` not called) and nothing on
#   stderr, "recorded" is the crash report.
# - "uncaught EPIPE from outside the terminal is recorded as a crash": the
#   crash handler still chooses by errno, since the terminal's errors arrive
#   through it; "other errors still crash" keeps the non-terminal rows.
# - "handlers are removed on unregister": Node listener bookkeeping.
# The reader's hand-off is covered in pidrei_tui's test_terminal_pty.py.
#
# `manual_ui_timers()` holds the forced exit's timer, which the cases fire by
# hand (pi's fake timers); a real one would call the real `os._exit` later.


def create_crash_context(calls: list[str], dispose=None) -> SimpleNamespace:
    async def stop() -> None:
        calls.append("ui.stop")

    async def close() -> None:
        calls.append("ui.close")

    async def record_dispose() -> None:
        calls.append("dispose")

    context = SimpleNamespace(
        _is_shutting_down=False,
        _terminal_lost=False,
        _shutdown_guard=threading.Lock(),
        _unregister_signal_handlers=lambda: None,
        runtime_host=SimpleNamespace(dispose=dispose if dispose is not None else record_dispose),
        ui=SimpleNamespace(stop=stop, close=close),
    )
    context._handle_terminal_lost = lambda: InteractiveMode._handle_terminal_lost(context)
    return context


async def capture_crash_exit(context, error: BaseException) -> int:
    with _stubbed_exit(), pytest.raises(ProcessExitError) as exited:
        await InteractiveMode._uncaught_crash(context, error)
    return exited.value.code


@pytest.mark.tonio
@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.EIO, "read EIO"),
        termios.error(errno.EIO, "setRawMode EIO"),
        termios.error(errno.ENOTTY, "setRawMode ENOTTY"),
    ],
    ids=["stdin read EIO", "stdin setRawMode EIO", "stdin setRawMode ENOTTY"],
)
async def test_runs_session_cleanup_then_exits_with_129(monkeypatch, error):
    calls: list[str] = []
    report = io.StringIO()
    monkeypatch.setattr(interactive_mode, "write_stderr", report.write)
    release = tonio.Event()

    async def dispose() -> None:
        calls.append("dispose")
        await release.wait()

    context = create_crash_context(calls, dispose)

    with manual_ui_timers(), _recorded_exits() as exits:
        try:
            await InteractiveMode._uncaught_crash(context, error)
            assert exits.codes == []
        finally:
            release.set()
            exited = await exits.wait_for(1)

    assert exited
    assert exits.codes == [129]
    assert calls == ["dispose"]
    assert report.getvalue() == ""


@pytest.mark.tonio
async def test_repeated_errors_run_session_cleanup_once():
    calls: list[str] = []
    context = create_crash_context(calls)

    with manual_ui_timers() as timers, _recorded_exits() as exits:
        await InteractiveMode._uncaught_crash(context, OSError(errno.EPIPE, "write EPIPE"))
        await InteractiveMode._uncaught_crash(context, OSError(errno.EPIPE, "write EPIPE"))
        await InteractiveMode._uncaught_crash(context, OSError(errno.EIO, "read EIO"))
        assert await exits.wait_for(1)

    assert len(timers.scheduled) == 1
    assert calls == ["dispose"]
    assert exits.codes == [129]


@pytest.mark.tonio
async def test_hung_session_cleanup_is_cut_off_by_the_exit_timeout():
    release = tonio.Event()

    async def dispose() -> None:
        await release.wait()

    context = create_crash_context([], dispose)

    with manual_ui_timers() as timers, _recorded_exits() as exits:
        try:
            await InteractiveMode._uncaught_crash(context, OSError(errno.EPIPE, "write EPIPE"))
            [(delay_ms, _cancelled, fire)] = timers.scheduled
            assert delay_ms == 5000
            assert exits.codes == []
            fire()
            assert exits.codes == [129]
        finally:
            # The cleanup coroutine still holds an exit: let it run before `os._exit` is restored.
            release.set()
            assert await exits.wait_for(2)


@pytest.mark.tonio
async def test_a_running_shutdown_sighup_is_not_cut_short_only_bounded():
    calls: list[str] = []
    context = create_crash_context(calls)
    context._is_shutting_down = True

    with manual_ui_timers() as timers, _recorded_exits() as exits:
        await InteractiveMode._uncaught_crash(context, OSError(errno.EIO, "write EIO"))
        [(delay_ms, _cancelled, fire)] = timers.scheduled
        assert delay_ms == 5000
        assert calls == []
        assert exits.codes == []
        fire()

    assert exits.codes == [129]


@pytest.mark.tonio
@pytest.mark.parametrize(
    "error",
    [OSError(errno.ECONNREFUSED, "read ECONNREFUSED"), RuntimeError("boom")],
    ids=["other stdin error", "other uncaught error"],
)
async def test_other_errors_still_crash(monkeypatch, error):
    calls: list[str] = []
    report = io.StringIO()
    monkeypatch.setattr(interactive_mode, "write_stderr", report.write)

    assert await capture_crash_exit(create_crash_context(calls), error) == 1
    assert calls == ["ui.stop", "ui.close"]
    assert report.getvalue().startswith(f"{APP_NAME} exiting due to uncaught exception:\n")
