"""Mirror of pi coding-agent test/format-resume-command.test.ts.

pi sets `process.stdout.isTTY`; `format_resume_command` asks
`stdout_isatty()`, swapped on the module. pi's fake session manager is a
plain object with the accessors; here it also answers `has_session_file()`,
which replaces pi's `fs.existsSync(sessionFile)`: where a pi case writes a
temp file or names a missing one only to drive `existsSync`, the fake's
`has_session_file` answers instead.
"""

import os
from types import SimpleNamespace

import pytest

from pidrei.config import APP_NAME, CONFIG_DIR_NAME, ENV_AGENT_DIR
from pidrei.modes.interactive import interactive_mode
from pidrei.modes.interactive.interactive_mode import format_resume_command, get_program_resume_command
from pidrei_tui import ProgramResumeCommand


@pytest.fixture(autouse=True)
def _agent_dir_env(monkeypatch):
    # The setenv records the original value, which a delenv of an unset variable would not.
    monkeypatch.setenv(ENV_AGENT_DIR, "")
    monkeypatch.delenv(ENV_AGENT_DIR)


@pytest.fixture
def set_stdout_is_tty(monkeypatch):
    def set_value(value: bool) -> None:
        monkeypatch.setattr(interactive_mode, "stdout_isatty", lambda: value)

    return set_value


SESSION_FILE = "/tmp/pidrei-format-resume-command/session.jsonl"


def create_session_manager(
    *,
    persisted: bool = True,
    session_file: str | None = None,
    has_session_file: bool = True,
    session_id: str = "0197f6e4-4cf9-7f44-a2d8-f8f7f49ee9d3",
    session_dir: str | None = None,
    custom_session_dir: str | None = None,
    cwd: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        is_persisted=lambda: persisted,
        get_session_file=lambda: session_file,
        has_session_file=lambda: has_session_file,
        get_session_id=lambda: session_id,
        # By default the session file is in the session directory, as for sessions pidrei created.
        get_session_dir=lambda: (
            session_dir if session_dir is not None else session_file and os.path.dirname(session_file)
        ),
        get_custom_session_dir=lambda: custom_session_dir,
        get_cwd=lambda: cwd if cwd is not None else os.getcwd(),
    )


class TestFormatResumeCommand:
    def test_returns_a_session_resume_command_for_default_session_dirs(self, set_stdout_is_tty):
        set_stdout_is_tty(True)
        session_manager = create_session_manager(session_file=SESSION_FILE, session_id="test-session")

        assert format_resume_command(session_manager) == f"{APP_NAME} --session test-session"

    def test_includes_unquoted_safe_session_dirs_for_non_default_session_dirs(self, set_stdout_is_tty):
        set_stdout_is_tty(True)
        session_manager = create_session_manager(
            session_file=SESSION_FILE,
            session_id="test-session",
            custom_session_dir="/tmp/custom-pidrei-sessions",
        )

        assert (
            format_resume_command(session_manager)
            == f"{APP_NAME} --session-dir /tmp/custom-pidrei-sessions --session test-session"
        )

    def test_quotes_session_dirs_containing_spaces(self, set_stdout_is_tty):
        set_stdout_is_tty(True)
        session_manager = create_session_manager(
            session_file=SESSION_FILE,
            session_id="test-session",
            custom_session_dir="/tmp/custom pidrei sessions",
        )

        assert (
            format_resume_command(session_manager)
            == f"{APP_NAME} --session-dir '/tmp/custom pidrei sessions' --session test-session"
        )

    def test_quotes_session_dirs_containing_single_quotes(self, set_stdout_is_tty):
        set_stdout_is_tty(True)
        session_manager = create_session_manager(
            session_file=SESSION_FILE,
            session_id="test-session",
            custom_session_dir="/tmp/custom pidrei's sessions",
        )

        assert (
            format_resume_command(session_manager)
            == f"{APP_NAME} --session-dir '/tmp/custom pidrei'\\''s sessions' --session test-session"
        )

    def test_includes_a_non_default_agent_dir_which_the_environment_would_not_carry_to_a_resumed_process(
        self, set_stdout_is_tty, monkeypatch
    ):
        set_stdout_is_tty(True)
        monkeypatch.setenv(ENV_AGENT_DIR, "/tmp/custom-pidrei-agent")
        session_manager = create_session_manager(
            session_file=SESSION_FILE,
            session_id="test-session",
            custom_session_dir="/tmp/custom-pidrei-agent/sessions",
        )

        assert (
            format_resume_command(session_manager)
            == f"{APP_NAME} --agent-dir /tmp/custom-pidrei-agent --session-dir /tmp/custom-pidrei-agent/sessions"
            " --session test-session"
        )

    def test_leaves_out_an_agent_dir_that_names_the_default_one(self, set_stdout_is_tty, monkeypatch):
        set_stdout_is_tty(True)
        monkeypatch.setenv(ENV_AGENT_DIR, os.path.join(os.path.expanduser("~"), CONFIG_DIR_NAME, "agent"))
        session_manager = create_session_manager(session_file=SESSION_FILE, session_id="test-session")

        assert format_resume_command(session_manager) == f"{APP_NAME} --session test-session"

    def test_resumes_a_session_file_outside_the_session_directory_by_its_path(self, set_stdout_is_tty):
        set_stdout_is_tty(True)
        session_manager = create_session_manager(
            session_file=SESSION_FILE, session_dir="/tmp/pidrei-sessions/--project--"
        )

        assert format_resume_command(session_manager) == f"{APP_NAME} --session {SESSION_FILE}"

    def test_returns_none_when_stdout_is_not_a_tty(self, set_stdout_is_tty):
        set_stdout_is_tty(False)
        session_manager = create_session_manager(session_file=SESSION_FILE)

        assert format_resume_command(session_manager) is None

    def test_returns_none_for_in_memory_sessions(self, set_stdout_is_tty):
        set_stdout_is_tty(True)
        session_manager = create_session_manager(persisted=False, session_file=SESSION_FILE)

        assert format_resume_command(session_manager) is None

    def test_returns_none_when_the_session_file_is_missing(self, set_stdout_is_tty):
        set_stdout_is_tty(True)
        session_manager = create_session_manager(
            session_file="/tmp/pidrei-missing-session.jsonl", has_session_file=False
        )

        assert format_resume_command(session_manager) is None

    def test_returns_none_when_the_session_file_is_not_set(self, set_stdout_is_tty):
        set_stdout_is_tty(True)
        session_manager = create_session_manager(session_file=None)

        assert format_resume_command(session_manager) is None


class TestGetProgramResumeCommand:
    def test_appends_the_flags_as_typed_after_the_session_in_the_sessions_directory(self):
        session_manager = create_session_manager(session_file=SESSION_FILE, session_id="test-session")

        assert get_program_resume_command(session_manager, ["-t", "read", "-e", "./ext.ts"]) == ProgramResumeCommand(
            argv=(APP_NAME, "--session", "test-session", "-t", "read", "-e", "./ext.ts"),
            cwd=os.getcwd(),
        )

    def test_does_not_change_the_command_printed_on_exit(self, set_stdout_is_tty):
        set_stdout_is_tty(True)
        session_manager = create_session_manager(session_file=SESSION_FILE, session_id="test-session")

        get_program_resume_command(session_manager, ["-t", "read"])

        assert format_resume_command(session_manager) == f"{APP_NAME} --session test-session"

    def test_is_none_when_flags_were_typed_in_another_directory_than_the_sessions(self):
        session_manager = create_session_manager(session_file=SESSION_FILE, cwd="/tmp/other-project")

        assert get_program_resume_command(session_manager, ["-e", "./ext.ts"]) is None

    def test_resumes_a_session_from_another_directory_when_pidrei_was_started_without_flags(self):
        session_manager = create_session_manager(
            session_file=SESSION_FILE, session_id="test-session", cwd="/tmp/other-project"
        )

        assert get_program_resume_command(session_manager, []) == ProgramResumeCommand(
            argv=(APP_NAME, "--session", "test-session"), cwd="/tmp/other-project"
        )
