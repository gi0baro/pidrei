"""Mirror of pi coding-agent test/models-json-error-diagnostic.test.ts.

pi spawns `node src/cli.ts`; the mirror spawns `python -m pidrei` through `run_cli`, and RPC mode
through `RpcCli`, which waits for the command's response before ending stdin, as
`test_model_fallback_diagnostic.py` does. The children are driven on the blocking pool.
"""

import json
import os

import pytest
import tonio.colored as tonio

from pidrei.core.agent_session_services import CreateAgentSessionServicesOptions, create_agent_session_services

from .cli_spawn_helpers import CliResult, RpcCli, run_cli


def _create_dirs_with_invalid_models_json_blocking(temp_root: str) -> tuple[str, str]:
    """Creates an agent dir whose models.json has a string contextWindow, and an empty project dir."""
    agent_dir = os.path.join(temp_root, "agent")
    project_dir = os.path.join(temp_root, "project")
    os.makedirs(agent_dir, exist_ok=True)
    os.makedirs(project_dir, exist_ok=True)
    with open(os.path.join(agent_dir, "models.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "providers": {
                    "local": {
                        "baseUrl": "http://127.0.0.1:9/v1",
                        "api": "openai-completions",
                        "apiKey": "test",
                        "models": [{"id": "local-model", "contextWindow": "32000"}],
                    }
                }
            },
            handle,
        )
    return agent_dir, project_dir


def _run_with_invalid_models_json_blocking(temp_root: str, args: list[str]) -> CliResult:
    """Runs the CLI with an agent dir whose models.json is invalid, and returns its output."""
    agent_dir, project_dir = _create_dirs_with_invalid_models_json_blocking(temp_root)
    return run_cli(args, cwd=project_dir, agent_dir=agent_dir)


def _run_rpc_with_invalid_models_json_blocking(temp_root: str, args: list[str], command: dict) -> CliResult:
    agent_dir, project_dir = _create_dirs_with_invalid_models_json_blocking(temp_root)
    with RpcCli(args, cwd=project_dir, agent_dir=agent_dir) as child:
        child.request(command)
        return child.close()


def _count_occurrences(text: str, search: str) -> int:
    return len(text.split(search)) - 1


# Regression tests for https://github.com/earendil-works/pi/issues/12522: only interactive mode and --list-models
# reported models.json errors, so print, JSON and RPC modes failed with "Model not found" or "No API key found" and
# never named the cause.
class TestModelsJsonError:
    @pytest.mark.tonio
    async def test_is_a_warning_in_the_services_diagnostics_so_sdk_runtimes_report_it_too(self, tmp_path):
        agent_dir, project_dir = await tonio.spawn_blocking(
            _create_dirs_with_invalid_models_json_blocking, str(tmp_path)
        )

        services = await create_agent_session_services(
            CreateAgentSessionServicesOptions(
                cwd=project_dir,
                agent_dir=agent_dir,
                resource_loader_options={
                    "no_extensions": True,
                    "no_skills": True,
                    "no_prompt_templates": True,
                    "no_themes": True,
                },
            )
        )

        models_json_diagnostics = [d for d in services.diagnostics if d.message.startswith("models.json error:")]
        assert len(models_json_diagnostics) == 1
        assert models_json_diagnostics[0].type == "warning"
        assert "providers.local.models.0.contextWindow" in models_json_diagnostics[0].message

    @pytest.mark.tonio
    async def test_is_written_to_stderr_once_in_print_mode(self, tmp_path):
        result = await tonio.spawn_blocking(
            _run_with_invalid_models_json_blocking, str(tmp_path), ["-p", "--model", "local/local-model", "hi"]
        )

        assert _count_occurrences(result.stderr, "Warning: models.json error:") == 1
        assert _count_occurrences(result.stderr, "providers.local.models.0.contextWindow") == 1

    @pytest.mark.tonio
    async def test_is_written_to_stderr_once_in_json_mode(self, tmp_path):
        result = await tonio.spawn_blocking(
            _run_with_invalid_models_json_blocking,
            str(tmp_path),
            ["--mode", "json", "--model", "local/local-model", "hi"],
        )

        assert _count_occurrences(result.stderr, "Warning: models.json error:") == 1
        assert "models.json error" not in result.stdout

    @pytest.mark.tonio
    async def test_is_written_to_stderr_once_in_rpc_mode(self, tmp_path):
        result = await tonio.spawn_blocking(
            _run_rpc_with_invalid_models_json_blocking,
            str(tmp_path),
            ["--no-session"],
            {"id": "1", "type": "get_state"},
        )

        assert _count_occurrences(result.stderr, "Warning: models.json error:") == 1
        assert "models.json error" not in result.stdout

    @pytest.mark.tonio
    async def test_is_written_to_stderr_once_by_list_models(self, tmp_path):
        result = await tonio.spawn_blocking(_run_with_invalid_models_json_blocking, str(tmp_path), ["--list-models"])

        assert _count_occurrences(result.stderr, "Warning: models.json error:") == 1
        assert _count_occurrences(result.stderr, "contextWindow") == 1
