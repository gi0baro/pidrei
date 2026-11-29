"""Mirror of pi coding-agent test/program-resume-reporter.test.ts (pi #12557).

pi's fake terminal records `write`; the reporter writes with `write_sync`
here, so the fake records that. `vi.setSystemTime` is the `clock.now_ms` seam.
"""

import base64
import hashlib
import os
import re
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from pidrei.modes.interactive.program_resume_reporter import ProgramResumeReporter
from pidrei_tui import ProgramResumeCommand
from pidrei_utils import clock


TOKEN = "test-token-0123456789abcdef"
NOW_MS = int(datetime(2026, 11, 25, 12, 0, 0, tzinfo=UTC).timestamp() * 1000)


@pytest.fixture(autouse=True)
def _fake_clock(monkeypatch):
    monkeypatch.setattr(clock, "now_ms", lambda: NOW_MS)


def decode(sequence: str) -> dict:
    """Decode a report and check its mac, pid and time like a terminal would."""
    match = re.fullmatch(r"\x1b\]7577;(.*):mac=([0-9a-f]{64})\x1b\\", sequence, re.DOTALL)
    assert match is not None
    body, mac = match.group(1), match.group(2)
    assert hashlib.sha256(f"{body}:{TOKEN}".encode()).hexdigest() == mac
    pairs = dict(pair.split("=", 1) for pair in body.split(":"))
    assert pairs.get("pid") == str(os.getpid())
    assert pairs.get("time") == str(NOW_MS // 1000)
    if pairs.get("clear") == "1":
        return {"kind": "clear"}

    def decode_text(value: str) -> str:
        return base64.b64decode(value).decode("utf-8")

    argv_match = re.search(r"(?:^|:)argv=([^:]*)", body)
    assert argv_match is not None
    report = {"kind": "resume", "argv": tuple(decode_text(value) for value in argv_match.group(1).split(","))}
    if "cwd" in pairs:
        report["cwd"] = decode_text(pairs["cwd"])
    return report


class _FakeTerminal:
    def __init__(self) -> None:
        self.writes: list[str] = []

    def write_sync(self, data: str) -> None:
        self.writes.append(data)


def setup(initial: ProgramResumeCommand | None = None):
    terminal = _FakeTerminal()
    state = SimpleNamespace(command=initial)
    reporter = ProgramResumeReporter(TOKEN, lambda: terminal, lambda: state.command)

    def reports() -> list[dict]:
        return [decode(write) for write in terminal.writes]

    return reporter, state, reports


def session(session_id: str) -> ProgramResumeCommand:
    return ProgramResumeCommand(argv=("pi", "--session", session_id), cwd="/home/user/project")


def resume(session_id: str) -> dict:
    command = session(session_id)
    return {"kind": "resume", "argv": command.argv, "cwd": command.cwd}


def test_reports_the_resume_command_with_an_authenticated_pid_and_time():
    reporter, _state, reports = setup(session("a"))
    reporter.report()
    assert reports() == [resume("a")]


def test_reports_only_when_the_command_changes():
    reporter, state, reports = setup(session("a"))
    reporter.report()
    reporter.report()
    state.command = session("b")
    reporter.report()
    assert reports() == [resume("a"), resume("b")]


def test_sends_nothing_until_there_is_a_session_to_resume_and_clears_when_it_goes_away():
    reporter, state, reports = setup()
    reporter.report()
    assert reports() == []
    state.command = session("a")
    reporter.report()
    # For example /new: the new session has no file until its first message.
    state.command = None
    reporter.report()
    assert reports() == [resume("a"), {"kind": "clear"}]


def test_report_if_none_checks_only_while_no_command_is_reported():
    state = SimpleNamespace(command=None, calls=0)

    def get_resume_command() -> ProgramResumeCommand | None:
        state.calls += 1
        return state.command

    terminal = _FakeTerminal()
    reporter = ProgramResumeReporter(TOKEN, lambda: terminal, get_resume_command)
    reporter.report_if_none()
    assert terminal.writes == []
    # The first message creates the session file.
    state.command = session("a")
    reporter.report_if_none()
    reporter.report_if_none()
    reporter.report_if_none()
    assert [decode(write) for write in terminal.writes] == [resume("a")]
    assert state.calls == 2
    # A session switch (/new) clears through report(); report_if_none() checks again until the next file.
    state.command = None
    reporter.report()
    reporter.report_if_none()
    assert [decode(write) for write in terminal.writes] == [resume("a"), {"kind": "clear"}]
    assert state.calls == 4


def test_reports_an_unchanged_command_again_after_a_suspend():
    reporter, _state, reports = setup(session("a"))
    reporter.report()
    reporter.report_again()
    assert reports() == [resume("a"), resume("a")]


def test_does_not_report_again_when_there_was_and_is_nothing_to_resume():
    reporter, _state, reports = setup()
    reporter.report_again()
    assert reports() == []


def test_clears_the_command_on_quit_once():
    # Adapted: pi's case clears a reporter that reported nothing and goes on reporting with it. Here a
    # clear closes the reporter (the user quit, and nothing reports after that), so each half has its own.
    reporter, _state, reports = setup(session("a"))
    reporter.clear()
    assert reports() == []

    reporter, _state, reports = setup(session("a"))
    reporter.report()
    reporter.clear()
    reporter.clear()
    assert reports() == [resume("a"), {"kind": "clear"}]


def test_clears_instead_of_reporting_a_command_the_protocol_cannot_carry():
    reporter, state, reports = setup(session("a"))
    reporter.report()
    state.command = ProgramResumeCommand(argv=("pi", "--session", "a"), cwd="/home/user/line\nbreak")
    reporter.report()
    assert reports() == [resume("a"), {"kind": "clear"}]
