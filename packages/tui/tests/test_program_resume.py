"""Mirror of pi tui test/program-resume.test.ts (pi #12557)."""

import re

from pidrei_tui.program_resume import (
    ProgramResumeCommand,
    ProgramResumeSender,
    format_program_resume,
    format_program_resume_clear,
    take_program_resume_token,
)


# Token, pid and time of the examples in the spec, whose mac values are the real hashes.
sender = ProgramResumeSender(token="dummy-token-replace-me", pid=74877, time=1795543200)


class TestFormatProgramResume:
    def test_matches_the_specs_neovim_example(self):
        assert (
            format_program_resume(
                ProgramResumeCommand(argv=("nvim", "-S", "/home/user/.local/state/nvim/sessions/8f2c1d.vim")), sender
            )
            == "\x1b]7577;pid=74877:time=1795543200:argv=bnZpbQ==,LVM=,L2hvbWUvdXNlci8ubG9jYWwvc3RhdGUvbnZpbS9zZXNzaW9ucy84ZjJjMWQudmlt:mac=9dbb99bfb856749a87563839d7ce9062818d78cf25909db93f309e0cd3b1909b\x1b\\"
        )

    def test_matches_the_specs_lazygit_example_with_a_cwd(self):
        assert (
            format_program_resume(ProgramResumeCommand(argv=("lazygit",), cwd="/home/user/src/project"), sender)
            == "\x1b]7577;pid=74877:time=1795543200:argv=bGF6eWdpdA==:cwd=L2hvbWUvdXNlci9zcmMvcHJvamVjdA==:mac=35cb909805c380336efd3689a125acc774a9dec8422a1d21492ebec06ca758e1\x1b\\"
        )

    def test_matches_the_specs_wrapper_example(self):
        assert (
            format_program_resume(
                ProgramResumeCommand(argv=("resume-wrap", "ssh", "devbox")),
                ProgramResumeSender(token=sender.token, pid=90412, time=sender.time),
            )
            == "\x1b]7577;pid=90412:time=1795543200:argv=cmVzdW1lLXdyYXA=,c3No,ZGV2Ym94:mac=e76149d0ba54a83570ffab0583867dacdfa23928ba9d18604f0badea88b62b65\x1b\\"
        )

    def test_keeps_empty_arguments_after_the_program(self):
        assert re.search(
            r":argv=cGk=,:mac=", format_program_resume(ProgramResumeCommand(argv=("pi", "")), sender) or ""
        )

    def test_returns_none_for_commands_the_protocol_cannot_carry(self):
        unreportable = [
            ProgramResumeCommand(argv=()),
            ProgramResumeCommand(argv=("",)),
            ProgramResumeCommand(argv=("./run.sh",)),
            ProgramResumeCommand(argv=("bin/pi",)),
            ProgramResumeCommand(argv=("-pi",)),
            ProgramResumeCommand(argv=("pi", "line\nbreak")),
            ProgramResumeCommand(argv=("pi", "c1\u009bcontrol")),
            ProgramResumeCommand(argv=("pi", "lone \ud800 surrogate")),
            # The form a non-UTF-8 argv byte takes in Python (surrogateescape).
            ProgramResumeCommand(argv=("pi", b"not \xff utf-8".decode("utf-8", "surrogateescape"))),
            ProgramResumeCommand(argv=("pi",), cwd="project"),
            ProgramResumeCommand(argv=("pi",), cwd="/tmp/\x1b"),
            ProgramResumeCommand(argv=("pi", *("x" for _ in range(64)))),
            ProgramResumeCommand(argv=("pi", "x" * 2048)),
        ]
        for command in unreportable:
            assert format_program_resume(command, sender) is None, repr(command)
        assert format_program_resume(ProgramResumeCommand(argv=("/usr/local/bin/pi",), cwd="/"), sender) is not None


class TestFormatProgramResumeClear:
    def test_matches_the_specs_neovim_clear_example(self):
        assert (
            format_program_resume_clear(sender)
            == "\x1b]7577;pid=74877:time=1795543200:clear=1:mac=c30603369f98fef581a4098be889175b0c74f0641e49f8b25f4326cb38f97c93\x1b\\"
        )


class TestTakeProgramResumeToken:
    def test_returns_the_token_and_removes_it_from_the_environment(self):
        env = {"OSC7577_TOKEN": "abc", "PATH": "/bin"}
        assert take_program_resume_token(env) == "abc"
        assert env == {"PATH": "/bin"}

    def test_treats_a_missing_or_empty_token_as_no_support(self):
        env = {"OSC7577_TOKEN": ""}
        assert take_program_resume_token(env) is None
        assert env == {}
        assert take_program_resume_token({}) is None
