"""Mirror of pi coding-agent test/agent-dir-arg.test.ts (pi #12595).

pi spawns `node src/cli.ts` without the agent and session dir variables; the
mirror spawns `python -m pidrei` through `run_cli`, as
`test_models_json_error_diagnostic.py` does, on the blocking pool. `run_cli`
always sets PIDREI_CODING_AGENT_DIR, so the child gets an empty agent dir
there (never the user's ~/.pidrei/agent): the flag must win over it.
"""

import json
import os

import pytest
import tonio.colored as tonio

from pidrei.cli.agent_dir_arg import AgentDirArgError, AgentDirArgOk, apply_agent_dir_arg
from pidrei.config import ENV_AGENT_DIR

from .cli_spawn_helpers import CliResult, run_cli


@pytest.fixture(autouse=True)
def _agent_dir_env(monkeypatch):
    # Registered with monkeypatch so whatever apply_agent_dir_arg() sets is restored. The setenv records the
    # original value: a delenv of an unset variable records nothing, and a value set later would leak.
    monkeypatch.setenv(ENV_AGENT_DIR, "")
    monkeypatch.delenv(ENV_AGENT_DIR)


class TestApplyAgentDirArg:
    def test_returns_the_arguments_unchanged_and_leaves_the_variable_alone_without_agent_dir(self):
        assert apply_agent_dir_arg(["--session", "abc"]) == AgentDirArgOk(args=["--session", "abc"], agent_dir=None)
        assert os.environ.get(ENV_AGENT_DIR) is None

    def test_takes_the_flag_out_in_any_position_so_subcommands_still_come_first(self):
        assert apply_agent_dir_arg(["--agent-dir", "/tmp/agent", "install", "npm:foo"]) == AgentDirArgOk(
            args=["install", "npm:foo"], agent_dir="/tmp/agent"
        )
        assert apply_agent_dir_arg(["--session", "abc", "--agent-dir", "/tmp/agent"]) == AgentDirArgOk(
            args=["--session", "abc"], agent_dir="/tmp/agent"
        )

    def test_sets_the_variable_to_the_last_agent_dir(self):
        apply_agent_dir_arg(["--agent-dir", "/a", "--agent-dir", "/b"])

        assert os.environ.get(ENV_AGENT_DIR) == os.path.abspath("/b")

    def test_sets_an_absolute_path_so_a_resume_command_does_not_depend_on_the_directory_it_runs_in(self):
        apply_agent_dir_arg(["--agent-dir", "relative/agent"])
        assert os.environ.get(ENV_AGENT_DIR) == os.path.abspath("relative/agent")

        apply_agent_dir_arg(["--agent-dir", "~/custom-agent"])
        assert os.environ.get(ENV_AGENT_DIR) == os.path.join(os.path.expanduser("~"), "custom-agent")

    def test_leaves_arguments_after_double_dash_as_messages(self):
        assert apply_agent_dir_arg(["-p", "--", "--agent-dir", "/a"]) == AgentDirArgOk(
            args=["-p", "--", "--agent-dir", "/a"], agent_dir=None
        )
        assert os.environ.get(ENV_AGENT_DIR) is None

    def test_reports_a_missing_directory(self):
        assert apply_agent_dir_arg(["--agent-dir"]) == AgentDirArgError(message="--agent-dir requires a directory")


def _run_list_models_with_agent_dir_flag_blocking(temp_root: str) -> CliResult:
    """Writes `agent/models.json` under `temp_root` and lists models from there with a relative --agent-dir."""
    # Real path: the child's os.getcwd() resolves symlinks such as macOS's /var -> /private/var.
    directory = os.path.realpath(temp_root)
    os.makedirs(os.path.join(directory, "agent"))
    with open(os.path.join(directory, "agent", "models.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "providers": {
                    "local": {
                        "baseUrl": "http://127.0.0.1:9/v1",
                        "api": "openai-completions",
                        "apiKey": "test",
                        "models": [{"id": "agent-dir-model"}],
                    }
                }
            },
            handle,
        )
    environment_agent_dir = os.path.join(directory, "environment-agent")
    os.makedirs(environment_agent_dir)
    return run_cli(
        ["--list-models", "agent-dir", "--agent-dir", "agent"], cwd=directory, agent_dir=environment_agent_dir
    )


class TestAgentDirAtStartup:
    @pytest.mark.tonio
    async def test_makes_the_cli_read_models_json_from_that_directory(self, tmp_path):
        result = await tonio.spawn_blocking(_run_list_models_with_agent_dir_flag_blocking, str(tmp_path))

        assert result.stderr == ""
        assert "agent-dir-model" in result.stdout
