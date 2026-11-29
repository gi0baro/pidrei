"""Mirror of pi coding-agent src/modes/interactive/program-resume-reporter.ts.

Divergence: pi calls the reporter on its one thread. Here it is called under
the UI state lock (session events, the session rebind) and without it (init,
shutdown, the resume after a suspend), from different coroutines, so its state
is under its own lock. Every method writes to the terminal while still holding
it, so the order of writes is the order of state changes when two callers
race. Lock order: UI state lock, then this lock, then the session manager's
lock (the command getter reads `has_session_file()`).

Divergence: pi's shutdown clears and unsubscribes from the session without
an await in between, so nothing reports after the clear. Here a session event
on another thread can reach the reporter after `clear()`, so the clear also
closes the reporter, in the same hold: the clear stays the last report.
"""

import os
import threading
from collections.abc import Callable

from pidrei_tui import (
    ProgramResumeCommand,
    ProgramResumeSender,
    Terminal,
    format_program_resume,
    format_program_resume_clear,
)
from pidrei_utils import clock


class ProgramResumeReporter:
    """Tells the terminal how to resume the current session after the
    terminal restarts (OSC 7577). Only created when the terminal supplied a
    token. The terminal holds one command per process; it is replaced when the
    command changes (new, resumed or forked session, first message written)
    and cleared when the session has no file to resume or the user quits.
    Ending pidrei through the terminal (SIGHUP, SIGTERM) keeps it, because
    that is when the terminal needs it."""

    def __init__(
        self,
        token: str,
        get_terminal: Callable[[], Terminal],
        get_resume_command: Callable[[], ProgramResumeCommand | None],
    ) -> None:
        self._token = token
        self._get_terminal = get_terminal
        self._get_resume_command = get_resume_command
        self._lock = threading.Lock()
        # The command the terminal holds for this process (pi keeps it as JSON). None when it holds none.
        self._reported: ProgramResumeCommand | None = None
        # Set by `clear()`: the user quit, and nothing is reported after that.
        self._closed = False

    def report(self) -> None:
        """Report the current command if it changed since the last report."""
        with self._lock:
            if self._closed:
                return
            self._report_locked()

    def report_if_none(self) -> None:
        """Report once the session gets a file to resume. No work while a
        command is reported: after that it only changes on a session switch,
        which calls `report`."""
        with self._lock:
            if self._closed:
                return
            if self._reported is None:
                self._report_locked()

    def report_again(self) -> None:
        """Report the current command even if unchanged. A program that ran
        while pidrei did not own the terminal (suspended, or in the external
        editor) may have replaced pidrei's command in a terminal that keeps
        only the latest one, and a report queued meanwhile reaches the
        terminal late, which ignores a report far from its clock."""
        with self._lock:
            if self._closed:
                return
            command = self._get_resume_command()
            if command is not None or self._reported is not None:
                self._send_locked(command)

    def clear(self) -> None:
        """Remove the command because the user quit. Later reports do nothing."""
        with self._lock:
            self._closed = True
            if self._reported is not None:
                self._send_locked(None)

    def _report_locked(self) -> None:
        command = self._get_resume_command()
        if command != self._reported:
            self._send_locked(command)

    def _send_locked(self, command: ProgramResumeCommand | None) -> None:
        sender = ProgramResumeSender(token=self._token, pid=os.getpid(), time=clock.now_ms() // 1000)
        sequence = format_program_resume(command, sender) if command is not None else None
        if sequence is None:
            # A command the protocol cannot carry is cleared, so the terminal does not resume an older one in its place.
            sequence = format_program_resume_clear(sender)
        self._reported = command
        self._get_terminal().write_sync(sequence)
