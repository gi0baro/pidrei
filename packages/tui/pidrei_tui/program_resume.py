"""Mirror of pi tui src/program-resume.ts.

Program Resume Protocol (OSC 7577): a program tells the terminal which command
brings it back after the terminal restarts. Reports are authenticated with a
token the terminal puts in the environment, so output that merely passes
through the terminal (`cat`, logs, `ssh`) cannot register commands.

Spec: https://www.superlogical.com/rex/docs/build/program-resume
"""

import base64
import hashlib
import os
import re
from collections.abc import MutableMapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ProgramResumeCommand:
    """The command a terminal runs to resume a program."""

    # Program and arguments. The program is a bare command name looked up on PATH, or an absolute path.
    argv: tuple[str, ...]
    # Absolute working directory to resume in.
    cwd: str | None = None


@dataclass(frozen=True, slots=True)
class ProgramResumeSender:
    """Who sends a report. `time` is in seconds since the Unix epoch; terminals ignore reports far from their clock."""

    token: str
    pid: int
    time: int


# Environment variable through which the terminal hands its token to the first process.
_PROGRAM_RESUME_TOKEN_ENV = "OSC7577_TOKEN"  # noqa: S105 - a variable name, not a secret


def take_program_resume_token(env: MutableMapping[str, str] | None = None) -> str | None:
    """Remove the token from `env` and return it. A program that reports must
    not pass the token on: a child that kept it could replace the parent's
    command or, if it runs with fewer rights, register one that later runs
    with the user's full rights."""
    if env is None:
        env = os.environ
    token = env.pop(_PROGRAM_RESUME_TOKEN_ENV, None)
    # pi's `token || undefined`: an empty token is no support.
    return token or None


# Limits every terminal accepts. Longer reports may be ignored, which would leave an older command in place.
_MAX_SEQUENCE_BYTES = 2048
_MAX_ARGV_ELEMENTS = 64


def format_program_resume(command: ProgramResumeCommand, sender: ProgramResumeSender) -> str | None:
    """Encode a report of `command`. Returns None when the protocol cannot
    carry the command (control characters, a relative program or cwd, or over
    the limits); the caller then sends `format_program_resume_clear` so the
    terminal does not resume an older command in its place."""
    if not _is_reportable_command(command):
        return None
    pairs = [f"argv={','.join(_encode_text(arg) for arg in command.argv)}"]
    if command.cwd is not None:
        pairs.append(f"cwd={_encode_text(command.cwd)}")
    sequence = _format_report(pairs, sender)
    return sequence if len(sequence.encode("utf-8")) <= _MAX_SEQUENCE_BYTES else None


def format_program_resume_clear(sender: ProgramResumeSender) -> str:
    """Encode a report that removes the sender's command, for example when the user quits the program."""
    return _format_report(["clear=1"], sender)


def _format_report(pairs: list[str], sender: ProgramResumeSender) -> str:
    body = ":".join([f"pid={sender.pid}", f"time={sender.time}", *pairs])
    # Plain SHA-256 with the token last, not an HMAC: the spec chose it so shell scripts can report with sha256sum.
    mac = hashlib.sha256(f"{body}:{sender.token}".encode()).hexdigest()
    return f"\x1b]7577;{body}:mac={mac}\x1b\\"


_CONTROL_CHARACTER = re.compile(r"[\u0000-\u001f\u007f-\u009f]")


def _is_well_formed(text: str) -> bool:
    """pi's `text.isWellFormed()`: the text has a UTF-8 encoding. Lone
    surrogates (argv bytes that are not UTF-8, decoded with surrogateescape)
    have none."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_reportable_text(text: str) -> bool:
    # Lone surrogates have no UTF-8 encoding; encoding them anyway would change the argument.
    return _is_well_formed(text) and not _CONTROL_CHARACTER.search(text)


def _is_reportable_command(command: ProgramResumeCommand) -> bool:
    if not command.argv or len(command.argv) > _MAX_ARGV_ELEMENTS:
        return False
    program = command.argv[0]
    is_bare_name = len(program) > 0 and not program.startswith("-") and not re.search(r"[\\/]", program)
    if not is_bare_name and not os.path.isabs(program):
        return False
    if command.cwd is not None and not (os.path.isabs(command.cwd) and _is_reportable_text(command.cwd)):
        return False
    return all(_is_reportable_text(arg) for arg in command.argv)


def _encode_text(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")
