"""Mirror of pi coding-agent src/cli/agent-dir-arg.ts.

`--agent-dir <dir>`, the command-line form of PIDREI_CODING_AGENT_DIR. The
flag is applied by setting the variable, because pidrei, extensions (through
`get_agent_dir()`) and child processes all read the agent dir from it.
main() applies it after all modules loaded: never cache the agent dir at
module load (see config.py).
"""

import os
from dataclasses import dataclass
from typing import Literal

from ..config import ENV_AGENT_DIR, expand_tilde_path


@dataclass(frozen=True, slots=True)
class AgentDirArgOk:
    """The arguments without `--agent-dir <dir>`, and the directory it named (the last one wins)."""

    args: list[str]
    agent_dir: str | None
    kind: Literal["ok"] = "ok"


@dataclass(frozen=True, slots=True)
class AgentDirArgError:
    message: str
    kind: Literal["error"] = "error"


AgentDirArg = AgentDirArgOk | AgentDirArgError


def apply_agent_dir_arg(args: list[str]) -> AgentDirArg:
    """Take `--agent-dir <dir>` out of the arguments and set
    PIDREI_CODING_AGENT_DIR to it, as an absolute path so the resume command
    pidrei reports does not depend on the directory it runs in. Arguments
    after `--` are messages."""
    result = _take_agent_dir_arg(args)
    if isinstance(result, AgentDirArgOk) and result.agent_dir:
        os.environ[ENV_AGENT_DIR] = os.path.abspath(expand_tilde_path(result.agent_dir))
    return result


def _take_agent_dir_arg(args: list[str]) -> AgentDirArg:
    rest: list[str] = []
    agent_dir: str | None = None
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            rest.extend(args[i:])
            break
        if arg != "--agent-dir":
            rest.append(arg)
            i += 1
            continue
        i += 1
        agent_dir = args[i] if i < len(args) else None
        # pi's `!agentDir`: an empty value is missing too.
        if not agent_dir:
            return AgentDirArgError("--agent-dir requires a directory")
        i += 1
    return AgentDirArgOk(rest, agent_dir)
