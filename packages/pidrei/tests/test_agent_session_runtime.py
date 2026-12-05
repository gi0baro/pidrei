"""Mirrors pi coding-agent test/agent-session-runtime-events.test.ts,
agent-session-branching.test.ts, sdk-session-manager.test.ts, and
session-info-modified-timestamp.test.ts.

Substitutions (documented): pi loads inline extensions through the extension
loader (Phase 5 here); these mirrors hand-build Extension records with the
same handler shapes. pi's faux-provider/real-LLM streams become a patched
`model_runtime.stream_simple` returning canned assistant messages.
"""

import json
import os
from datetime import UTC, datetime

import pytest
import tonio.colored as tonio

from pidrei.core.agent_session_runtime import create_agent_session_runtime
from pidrei.core.agent_session_services import (
    AgentSessionServices,
    CreateAgentSessionFromServicesOptions,
    create_agent_session_from_services,
)
from pidrei.core.auth_storage import AuthStorage
from pidrei.core.extensions import Extension, ExtensionRuntime, LoadExtensionsResult
from pidrei.core.model_runtime import ModelRuntime
from pidrei.core.sdk import CreateAgentSessionOptions, create_agent_session
from pidrei.core.session_cwd import MissingSessionCwdError
from pidrei.core.session_manager import SessionManager
from pidrei_ai.auth.types import ApiKeyCredential
from pidrei_ai.providers.all import get_builtin_model
from pidrei_ai.types import DoneEvent, StartEvent, Usage, UsageCost
from pidrei_ai.utils.event_stream import AssistantMessageEventStream

from .agent_session_helpers import create_assistant_message, create_test_resource_loader, push_done
from .coding_session_helpers import now_ms, user_msg


def _canned_stream_simple(_model, _context, _options=None):
    stream = AssistantMessageEventStream()
    message = create_assistant_message(
        "canned",
        provider="anthropic",
        model="claude-sonnet-4-5",
        usage=Usage(input=5, output=5, total_tokens=10, cost=UsageCost()),
    )
    stream.push(StartEvent(partial=create_assistant_message("")))
    stream.push(DoneEvent(reason="stop", message=message))
    return stream


async def _create_model_runtime(temp_dir: str, stream_simple=None) -> ModelRuntime:
    auth_storage = AuthStorage.in_memory()

    async def set_key(_credential):
        return ApiKeyCredential(key="test-key")

    await auth_storage.modify("anthropic", set_key)
    model_runtime = await ModelRuntime(
        credentials=auth_storage,
        models_path=os.path.join(temp_dir, "models.json"),
        allow_model_network=False,
    )
    model_runtime.stream_simple = stream_simple if stream_simple is not None else _canned_stream_simple
    return model_runtime


async def _create_runtime_host(
    temp_dir: str, extensions: list[Extension], stream_simple=None, session_dir: str | None = None
):
    """pi's createRuntimeHost with inline extensions and a faux provider.
    `session_dir` defaults to `temp_dir`."""
    temp_dir = str(temp_dir)
    model = get_builtin_model("anthropic", "claude-sonnet-4-6")
    model_runtime = await _create_model_runtime(temp_dir, stream_simple)
    extensions_result = LoadExtensionsResult(extensions=extensions, runtime=ExtensionRuntime())

    async def create_runtime(*, cwd, agent_dir, session_manager, session_start_event=None, **_kwargs):
        services = AgentSessionServices(
            cwd=cwd,
            agent_dir=agent_dir,
            model_runtime=model_runtime,
            settings_manager=await __import__(
                "pidrei.core.settings_manager", fromlist=["SettingsManager"]
            ).SettingsManager(cwd, agent_dir),
            resource_loader=create_test_resource_loader(extensions_result),
        )
        result = await create_agent_session_from_services(
            CreateAgentSessionFromServicesOptions(
                services=services,
                session_manager=session_manager,
                session_start_event=session_start_event,
                model=model,
            )
        )
        from pidrei.core.agent_session_runtime import CreateAgentSessionRuntimeResult

        return CreateAgentSessionRuntimeResult(
            session=result.session,
            services=services,
            extensions_result=result.extensions_result,
            model_fallback_message=result.model_fallback_message,
            diagnostics=services.diagnostics,
        )

    runtime_host = await create_agent_session_runtime(
        create_runtime,
        cwd=temp_dir,
        agent_dir=temp_dir,
        session_manager=await SessionManager(temp_dir, session_dir if session_dir is not None else temp_dir),
    )
    await runtime_host.session.bind_extensions(
        __import__("pidrei.core.agent_session", fromlist=["ExtensionBindings"]).ExtensionBindings()
    )
    return runtime_host


def _extension(handlers: dict) -> Extension:
    return Extension(path="<inline:1>", handlers={key: [value] for key, value in handlers.items()})


def _recorder(events: list):
    async def record(event, _ctx):
        events.append(event)

    return record


class TestRuntimeSessionLifecycleEvents:
    @pytest.mark.tonio
    async def test_keeps_a_custom_session_directory_across_resume_new_session_and_fork(self, tmp_path):
        cwd = str(tmp_path)
        session_dir = os.path.join(cwd, "custom-sessions")
        runtime = await _create_runtime_host(cwd, [], session_dir=session_dir)
        await runtime.session.prompt("hello")
        first_session_file = runtime.session.session_file
        await runtime.new_session()

        await runtime.switch_session(first_session_file)
        assert runtime.session.session_manager.get_custom_session_dir() == session_dir

        await runtime.new_session()
        assert os.path.dirname(runtime.session.session_file) == session_dir

        await runtime.switch_session(first_session_file)
        await runtime.fork(runtime.session.session_manager.get_leaf_id(), position="at")
        assert os.path.dirname(runtime.session.session_file) == session_dir
        await runtime.dispose()

    @pytest.mark.tonio
    async def test_clones_a_session_continued_in_another_cwd_into_that_cwd(self, tmp_path):
        cwd = str(tmp_path)
        session_dir = os.path.join(cwd, "custom-sessions")
        runtime = await _create_runtime_host(cwd, [], session_dir=session_dir)
        removed_cwd = os.path.join(cwd, "removed")
        os.makedirs(removed_cwd)
        original = await SessionManager(removed_cwd, session_dir)
        await original.append_message(user_msg("hello"))
        os.rmdir(removed_cwd)

        await runtime.switch_session(original.get_session_file(), cwd_override=cwd)
        await runtime.fork(runtime.session.session_manager.get_leaf_id(), position="at")

        assert runtime.cwd == os.path.realpath(cwd)
        assert runtime.session.session_manager.get_header()["cwd"] == os.path.realpath(cwd)
        await runtime.dispose()

    # #11060
    @pytest.mark.tonio
    async def test_leaves_no_copy_behind_when_an_import_fails_on_a_missing_session_cwd(self, tmp_path):
        temp_dir = str(tmp_path)
        runtime = await _create_runtime_host(temp_dir, [])
        session_dir = runtime.session.session_manager.get_session_dir()
        import_dir = os.path.join(temp_dir, "import")
        import_path = os.path.join(import_dir, "orphan.jsonl")
        os.makedirs(import_dir, exist_ok=True)
        with open(import_path, "w", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "type": "session",
                        "version": 3,
                        "id": "orphan",
                        "timestamp": datetime.now(UTC).isoformat(),
                        "cwd": os.path.join(temp_dir, "renamed-away"),
                    }
                )
                + "\n"
            )

        with pytest.raises(MissingSessionCwdError):
            await runtime.import_from_jsonl(import_path)
        assert not os.path.exists(os.path.join(session_dir, "orphan.jsonl"))

        await runtime.import_from_jsonl(import_path, temp_dir)
        assert runtime.session.session_file == os.path.join(session_dir, "orphan.jsonl")
        assert not os.path.exists(os.path.join(session_dir, "orphan-1.jsonl"))
        await runtime.dispose()

    @pytest.mark.tonio
    async def test_preserves_an_existing_session_when_importing_a_file_with_the_same_name(self, tmp_path):
        temp_dir = str(tmp_path)
        runtime = await _create_runtime_host(temp_dir, [])
        session_dir = runtime.session.session_manager.get_session_dir()
        import_dir = os.path.join(temp_dir, "import")
        filename = "collision.jsonl"
        stored_path = os.path.join(session_dir, filename)
        import_path = os.path.join(import_dir, filename)
        timestamp = datetime.now(UTC).isoformat()
        # `JSON.stringify` spacing, so the id assertion below matches the raw file.
        stored_session = (
            json.dumps(
                {"type": "session", "version": 3, "id": "stored", "timestamp": timestamp, "cwd": temp_dir},
                separators=(",", ":"),
            )
            + "\n"
        )
        imported_session = (
            json.dumps(
                {"type": "session", "version": 3, "id": "imported", "timestamp": timestamp, "cwd": temp_dir},
                separators=(",", ":"),
            )
            + "\n"
        )
        os.makedirs(session_dir, exist_ok=True)
        os.makedirs(import_dir, exist_ok=True)
        with open(stored_path, "w", encoding="utf-8") as handle:
            handle.write(stored_session)
        with open(import_path, "w", encoding="utf-8") as handle:
            handle.write(imported_session)

        await runtime.import_from_jsonl(import_path)

        with open(stored_path, encoding="utf-8") as handle:
            assert handle.read() == stored_session
        assert runtime.session.session_file != stored_path
        with open(runtime.session.session_file, encoding="utf-8") as handle:
            assert '"id":"imported"' in handle.read()
        await runtime.dispose()

    @pytest.mark.tonio
    async def test_emits_before_switch_and_session_start_for_new_and_resume(self, tmp_path):
        events = []
        runtime_host = await _create_runtime_host(
            tmp_path,
            [
                _extension(
                    {
                        "session_before_switch": _recorder(events),
                        "session_shutdown": _recorder(events),
                        "session_start": _recorder(events),
                    }
                )
            ],
        )

        assert events == [{"type": "session_start", "reason": "startup"}]
        events.clear()

        await runtime_host.session.prompt("hello")
        original_session_file = runtime_host.session.session_file
        assert original_session_file

        new_session_result = await runtime_host.new_session()
        assert new_session_result["cancelled"] is False
        from pidrei.core.agent_session import ExtensionBindings

        await runtime_host.session.bind_extensions(ExtensionBindings())
        second_session_file = runtime_host.session.session_file
        assert events == [
            {"type": "session_before_switch", "reason": "new", "targetSessionFile": None},
            {"type": "session_shutdown", "reason": "new", "targetSessionFile": second_session_file},
            {"type": "session_start", "reason": "new", "previousSessionFile": original_session_file},
        ]

        events.clear()
        assert second_session_file

        switch_result = await runtime_host.switch_session(original_session_file)
        assert switch_result["cancelled"] is False
        await runtime_host.session.bind_extensions(ExtensionBindings())
        assert events == [
            {"type": "session_before_switch", "reason": "resume", "targetSessionFile": original_session_file},
            {"type": "session_shutdown", "reason": "resume", "targetSessionFile": original_session_file},
            {"type": "session_start", "reason": "resume", "previousSessionFile": second_session_file},
        ]
        await runtime_host.dispose()

    @pytest.mark.tonio
    async def test_settles_the_active_response_before_session_replacement(self, tmp_path):
        from pidrei.core.agent_session import ExtensionBindings
        from pidrei.core.extensions import RegisteredTool, ToolDefinition
        from pidrei_ai.types import ToolCall

        tool_started = tonio.Event()

        async def block_execute(_tool_call_id, _params, cancel=None, _on_update=None, _ctx=None):
            from pidrei_agent.types import AgentToolResult
            from pidrei_ai.types import TextContent

            tool_started.set()
            done = tonio.Event()
            if cancel is not None:
                cancel.on_cancel(lambda _reason: done.set())
            await done.wait()
            return AgentToolResult(content=[TextContent(text="tool aborted")], details={})

        block_tool = ToolDefinition(
            name="block",
            label="Block",
            description="Blocks until aborted",
            parameters={"type": "object", "properties": {}},
            execute=block_execute,
        )

        calls = {"count": 0}

        def stream_simple(_model, _context, _options=None):
            calls["count"] += 1
            stream = AssistantMessageEventStream()
            if calls["count"] == 2:
                message = create_assistant_message(
                    "", content=[ToolCall(id="tool-1", name="block", arguments={})], stop_reason="toolUse"
                )
                push_done(stream, message, "toolUse")
            else:
                push_done(stream, create_assistant_message("canned"))
            return stream

        runtime_host = await _create_runtime_host(
            tmp_path,
            [Extension(path="<inline:1>", tools={"block": RegisteredTool(definition=block_tool)})],
            stream_simple,
        )

        await runtime_host.session.prompt("hello")
        first_session_file = runtime_host.session.session_file
        assert first_session_file
        await runtime_host.new_session()
        await runtime_host.session.bind_extensions(ExtensionBindings())

        outgoing_session = runtime_host.session
        prompt_task = tonio.spawn(outgoing_session.prompt("start blocking tool"))
        await tool_started.wait()

        switch_result = await runtime_host.switch_session(first_session_file)
        await prompt_task

        assert switch_result["cancelled"] is False
        assert runtime_host.session.session_file == first_session_file
        # The outgoing session settled before replacement: the interrupted tool
        # call has a persisted tool result instead of dangling forever.
        outgoing_manager = await SessionManager(session_file=outgoing_session.session_file)
        outgoing_entries = [entry for entry in outgoing_manager.get_entries() if entry["type"] == "message"]
        assert [entry["message"].role for entry in outgoing_entries] == [
            "system",
            "user",
            "assistant",
            "toolResult",
            "assistant",
        ]
        await runtime_host.dispose()

    @pytest.mark.tonio
    async def test_honors_session_before_switch_cancellation(self, tmp_path):
        events = []

        async def before_switch(event, _ctx):
            events.append(event)
            return {"cancel": True}

        runtime_host = await _create_runtime_host(
            tmp_path,
            [
                _extension(
                    {
                        "session_before_switch": before_switch,
                        "session_start": _recorder(events),
                    }
                )
            ],
        )

        assert events == [{"type": "session_start", "reason": "startup"}]
        events.clear()

        await runtime_host.session.prompt("hello")
        original_session_file = runtime_host.session.session_file

        result = await runtime_host.new_session()
        assert result["cancelled"] is True
        assert runtime_host.session.session_file == original_session_file
        assert events == [{"type": "session_before_switch", "reason": "new", "targetSessionFile": None}]
        await runtime_host.dispose()

    @pytest.mark.tonio
    async def test_runs_before_session_invalidate_after_shutdown_and_before_rebind(self, tmp_path):
        phases = []

        async def on_shutdown(_event, _ctx):
            phases.append("session_shutdown")

        runtime_host = await _create_runtime_host(
            tmp_path,
            [_extension({"session_shutdown": on_shutdown})],
        )
        old_session = runtime_host.session

        def before_invalidate():
            phases.append("beforeSessionInvalidate")
            assert old_session.extension_runner.create_context().cwd == old_session.session_manager.get_cwd()

        async def rebind(_session, swap):
            swap()
            phases.append("rebindSession")

        runtime_host.set_before_session_invalidate(before_invalidate)
        runtime_host.set_rebind_session(rebind)

        await runtime_host.new_session()

        assert phases == ["session_shutdown", "beforeSessionInvalidate", "rebindSession"]
        with pytest.raises(Exception, match="This extension ctx is stale after session replacement or reload"):
            _ = old_session.extension_runner.create_context().cwd
        runtime_host.set_before_session_invalidate(None)
        runtime_host.set_rebind_session(None)
        await runtime_host.dispose()

    @pytest.mark.tonio
    async def test_emits_session_start_after_reload_when_extensions_were_bound_without_bindings(self, tmp_path):
        events = []
        # `_create_runtime_host` binds with an empty `ExtensionBindings()`, pi's `bindExtensions({})`.
        runtime_host = await _create_runtime_host(
            tmp_path,
            [_extension({"session_shutdown": _recorder(events), "session_start": _recorder(events)})],
        )
        events.clear()

        await runtime_host.session.reload()

        assert events == [
            {"type": "session_shutdown", "reason": "reload"},
            {"type": "session_start", "reason": "reload"},
        ]
        await runtime_host.dispose()

    @pytest.mark.tonio
    async def test_emits_session_before_fork_and_honors_cancellation(self, tmp_path):
        events = []
        cancel_next_fork = {"value": False}

        async def before_fork(event, _ctx):
            events.append(event)
            if cancel_next_fork["value"]:
                cancel_next_fork["value"] = False
                return {"cancel": True}
            return None

        runtime_host = await _create_runtime_host(
            tmp_path,
            [
                _extension(
                    {
                        "session_before_fork": before_fork,
                        "session_shutdown": _recorder(events),
                        "session_start": _recorder(events),
                    }
                )
            ],
        )

        assert events == [{"type": "session_start", "reason": "startup"}]
        events.clear()

        await runtime_host.session.prompt("hello")
        user_message = runtime_host.session.get_user_messages_for_forking()[0]
        previous_session_file = runtime_host.session.session_file

        success_result = await runtime_host.fork(user_message["entryId"])
        assert success_result["cancelled"] is False
        assert success_result["selectedText"] == "hello"
        from pidrei.core.agent_session import ExtensionBindings

        await runtime_host.session.bind_extensions(ExtensionBindings())
        assert events == [
            {"type": "session_before_fork", "entryId": user_message["entryId"], "position": "before"},
            {"type": "session_shutdown", "reason": "fork", "targetSessionFile": runtime_host.session.session_file},
            {"type": "session_start", "reason": "fork", "previousSessionFile": previous_session_file},
        ]

        events.clear()
        cancel_next_fork["value"] = True
        cancel_result = await runtime_host.fork(user_message["entryId"])
        assert cancel_result == {"cancelled": True}
        assert events == [{"type": "session_before_fork", "entryId": user_message["entryId"], "position": "before"}]

        events.clear()
        cancel_next_fork["value"] = True
        cancel_at_result = await runtime_host.fork("missing-entry", position="at")
        assert cancel_at_result == {"cancelled": True}
        assert events == [{"type": "session_before_fork", "entryId": "missing-entry", "position": "at"}]
        await runtime_host.dispose()


class TestForkingSuite:
    @pytest.mark.tonio
    async def test_allows_forking_from_single_message(self, tmp_path):
        runtime_host = await _create_runtime_host(tmp_path, [])
        session = runtime_host.session

        await session.prompt("Say hello")
        await session.agent.wait_for_idle()

        user_messages = session.get_user_messages_for_forking()
        assert len(user_messages) == 1
        assert user_messages[0]["text"] == "Say hello"

        result = await runtime_host.fork(user_messages[0]["entryId"])
        assert result["cancelled"] is False
        session = runtime_host.session
        assert result["selectedText"] == "Say hello"

        # pi's live-API-gated suite still asserts an empty transcript; since 9e05370b the
        # fork keeps the leading system message persisted before the first user message
        # (pi's own 8724 regression asserts the same).
        assert [message.role for message in session.messages] == ["system"]
        assert session.session_file is not None
        assert not os.path.exists(session.session_file)
        await runtime_host.dispose()

    @pytest.mark.tonio
    async def test_supports_in_memory_forking_in_no_session_mode(self, tmp_path):
        temp_dir = str(tmp_path)
        model = get_builtin_model("anthropic", "claude-sonnet-4-6")
        model_runtime = await _create_model_runtime(temp_dir)
        extensions_result = LoadExtensionsResult(runtime=ExtensionRuntime())

        async def create_runtime(*, cwd, agent_dir, session_manager, session_start_event=None, **_kwargs):
            from pidrei.core.agent_session_runtime import CreateAgentSessionRuntimeResult
            from pidrei.core.settings_manager import SettingsManager

            services = AgentSessionServices(
                cwd=cwd,
                agent_dir=agent_dir,
                model_runtime=model_runtime,
                settings_manager=await SettingsManager(cwd, agent_dir),
                resource_loader=create_test_resource_loader(extensions_result),
            )
            result = await create_agent_session_from_services(
                CreateAgentSessionFromServicesOptions(
                    services=services,
                    session_manager=session_manager,
                    session_start_event=session_start_event,
                    model=model,
                )
            )
            return CreateAgentSessionRuntimeResult(
                session=result.session, services=services, diagnostics=services.diagnostics
            )

        runtime_host = await create_agent_session_runtime(
            create_runtime,
            cwd=temp_dir,
            agent_dir=temp_dir,
            session_manager=SessionManager.in_memory(temp_dir),
        )
        session = runtime_host.session
        session.subscribe(lambda _event: None)

        assert session.session_file is None

        await session.prompt("Say hi")
        await session.agent.wait_for_idle()

        user_messages = session.get_user_messages_for_forking()
        assert len(user_messages) == 1
        assert len(session.messages) > 0

        result = await runtime_host.fork(user_messages[0]["entryId"])
        assert result["cancelled"] is False
        session = runtime_host.session
        assert result["selectedText"] == "Say hi"

        assert [message.role for message in session.messages] == ["system"]
        assert session.session_file is None
        await runtime_host.dispose()

    @pytest.mark.tonio
    async def test_forks_from_middle_of_conversation(self, tmp_path):
        runtime_host = await _create_runtime_host(tmp_path, [])
        session = runtime_host.session

        await session.prompt("Say one")
        await session.agent.wait_for_idle()
        await session.prompt("Say two")
        await session.agent.wait_for_idle()
        await session.prompt("Say three")
        await session.agent.wait_for_idle()

        user_messages = session.get_user_messages_for_forking()
        assert len(user_messages) == 3

        second_message = user_messages[1]
        result = await runtime_host.fork(second_message["entryId"])
        assert result["cancelled"] is False
        session = runtime_host.session
        assert result["selectedText"] == "Say two"

        assert [message.role for message in session.messages] == ["system", "user", "assistant"]
        await runtime_host.dispose()


class TestSdkSessionManagerDefaults:
    @pytest.mark.tonio
    async def test_uses_agent_dir_for_default_persisted_session_path(self, tmp_path):
        import re

        cwd = os.path.join(str(tmp_path), "project")
        agent_dir = os.path.join(str(tmp_path), "agent")
        os.makedirs(cwd)
        os.makedirs(agent_dir)

        model = get_builtin_model("anthropic", "claude-sonnet-4-6")
        result = await create_agent_session(CreateAgentSessionOptions(cwd=cwd, agent_dir=agent_dir, model=model))
        session = result.session

        safe_path = "--" + re.sub(r"[/\\:]", "-", re.sub(r"^[/\\]", "", cwd)) + "--"
        expected_session_dir = os.path.join(agent_dir, "sessions", safe_path)
        session_dir = session.session_manager.get_session_dir()
        session_file = session.session_manager.get_session_file()

        assert session_dir == expected_session_dir
        assert session_file.startswith(expected_session_dir + "/")

        session.dispose()

    @pytest.mark.tonio
    async def test_keeps_explicit_session_manager_override(self, tmp_path):
        cwd = os.path.join(str(tmp_path), "project")
        agent_dir = os.path.join(str(tmp_path), "agent")
        os.makedirs(cwd)
        os.makedirs(agent_dir)

        model = get_builtin_model("anthropic", "claude-sonnet-4-6")
        session_manager = SessionManager.in_memory(cwd)
        result = await create_agent_session(
            CreateAgentSessionOptions(cwd=cwd, agent_dir=agent_dir, model=model, session_manager=session_manager)
        )
        session = result.session

        assert session.session_manager is session_manager
        assert session.session_manager.is_persisted() is False

        session.dispose()

    @pytest.mark.tonio
    async def test_derives_cwd_from_explicit_session_manager_when_cwd_omitted(self, tmp_path):
        agent_dir = os.path.join(str(tmp_path), "agent")
        os.makedirs(agent_dir)
        session_cwd = os.path.join(str(tmp_path), "session-project")
        os.makedirs(session_cwd)

        model = get_builtin_model("anthropic", "claude-sonnet-4-6")
        session_manager = SessionManager.in_memory(session_cwd)
        result = await create_agent_session(
            CreateAgentSessionOptions(agent_dir=agent_dir, model=model, session_manager=session_manager)
        )
        session = result.session

        assert session.session_manager is session_manager
        assert f"<cwd>\n{session_cwd}\n</cwd>" in session.system_prompt

        bash_tool = next((tool for tool in session.agent.state.tools if tool.name == "bash"), None)
        assert bash_tool is not None
        tool_result = await bash_tool.execute("test", {"command": "pwd"})
        output = "".join(block.text for block in tool_result.content if getattr(block, "type", None) == "text")

        assert os.path.realpath(output.strip()) == os.path.realpath(session_cwd)

        session.dispose()

    @pytest.mark.tonio
    async def test_exposes_current_session_state_to_built_in_bash_tool(self, tmp_path):
        cwd = os.path.join(str(tmp_path), "project")
        agent_dir = os.path.join(str(tmp_path), "agent")
        os.makedirs(cwd)
        os.makedirs(agent_dir)

        model = get_builtin_model("anthropic", "claude-sonnet-4-6")
        result = await create_agent_session(
            CreateAgentSessionOptions(cwd=cwd, agent_dir=agent_dir, model=model, thinking_level="high")
        )
        session = result.session

        assert session.session_file
        assert (
            "You can inspect PIDREI_* environment variables for current model and session details."
            in session.system_prompt
        )

        bash_tool = next((tool for tool in session.agent.state.tools if tool.name == "bash"), None)
        assert bash_tool is not None
        command = (
            'printf \'%s\\n\' "$PIDREI_SESSION_ID" "$PIDREI_SESSION_FILE" '
            '"$PIDREI_PROVIDER" "$PIDREI_MODEL" "$PIDREI_REASONING_LEVEL"'
        )
        tool_result = await bash_tool.execute("test", {"command": command})
        output = "".join(block.text for block in tool_result.content if getattr(block, "type", None) == "text")

        assert output.strip().split("\n") == [
            session.session_id,
            session.session_file,
            model.provider,
            model.id,
            session.thinking_level,
        ]

        session.dispose()


@pytest.mark.tonio
async def test_session_info_modified_uses_last_message_timestamp(tmp_path):
    """Mirrors pi test/session-info-modified-timestamp.test.ts."""
    from .coding_session_helpers import assistant_msg

    file_path = os.path.join(str(tmp_path), "session-modified.jsonl")
    header = {
        "type": "session",
        "id": "test-session",
        "version": 3,
        "timestamp": "1970-01-01T00:00:00.000Z",
        "cwd": "/tmp",
    }
    with open(file_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(header) + "\n")

    # SessionManager only persists once it has seen at least one assistant
    # message; add one so subsequent appends are persisted.
    first_time = now_ms()
    mgr = await SessionManager(session_file=file_path)
    await mgr.append_message(assistant_msg("hi", api="openai-completions", provider="openai", timestamp=first_time))

    before_mtime = os.stat(file_path).st_mtime

    mgr = await SessionManager(session_file=file_path)
    # A minute past the first message instead of a short real pause: the
    # later message's time can then equal neither the first one nor the
    # file's mtime, however slow the runner.
    msg_time = first_time + 60_000
    await mgr.append_message(assistant_msg("later", api="openai-completions", provider="openai", timestamp=msg_time))

    sessions = await SessionManager.list("/tmp", os.path.dirname(file_path))
    session_info = next((s for s in sessions if s.path == file_path), None)
    assert session_info is not None
    assert int(session_info.modified.timestamp() * 1000) == msg_time
    assert session_info.modified != datetime.fromtimestamp(before_mtime, tz=UTC)


class TestSessionReplacementGuards:
    """pidrei-specific (spec/ui-island.md, "Flows that await several times" and "The guards")."""

    @pytest.mark.tonio
    async def test_the_rebind_callback_makes_the_new_session_current_with_swap(self, tmp_path):
        # The host applies the swap together with its first rebind block, so
        # the replaced session stays current until the callback swaps.
        runtime_host = await _create_runtime_host(tmp_path, [])
        old_session = runtime_host.session
        observed: list = []

        async def rebind(new_session, swap):
            observed.append(runtime_host.session is old_session)
            swap()
            observed.append(runtime_host.session is new_session)

        runtime_host.set_rebind_session(rebind)
        await runtime_host.new_session()

        assert observed == [True, True]
        runtime_host.set_rebind_session(None)
        await runtime_host.dispose()

    @pytest.mark.tonio
    async def test_a_rebind_callback_that_never_swaps_fails_loudly(self, tmp_path):
        runtime_host = await _create_runtime_host(tmp_path, [])

        async def rebind(_new_session, _swap):
            pass

        runtime_host.set_rebind_session(rebind)
        with pytest.raises(RuntimeError, match="must call swap"):
            await runtime_host.new_session()
        runtime_host.set_rebind_session(None)

    @pytest.mark.tonio
    async def test_overlapping_session_replacements_run_one_at_a_time(self, tmp_path):
        before_switches: list = []
        second_started = tonio.Event()

        async def before_switch(event, _ctx):
            before_switches.append(event["reason"])
            if len(before_switches) == 2:
                second_started.set()

        runtime_host = await _create_runtime_host(tmp_path, [_extension({"session_before_switch": before_switch})])
        first_rebinding = tonio.Event()
        release_first = tonio.Event()
        rebinds = 0

        async def rebind(_new_session, swap):
            nonlocal rebinds
            rebinds += 1
            swap()
            if rebinds == 1:
                first_rebinding.set()
                await release_first.wait(5)

        runtime_host.set_rebind_session(rebind)
        first = tonio.spawn(runtime_host.new_session())
        await first_rebinding.wait(5)
        assert first_rebinding.is_set()
        second = tonio.spawn(runtime_host.new_session())
        # The second replacement waits for the first: its before-switch hook
        # does not run meanwhile (a bounded wait for something that must not
        # happen).
        await second_started.wait(0.1)
        assert not second_started.is_set()

        release_first.set()
        await first
        await second
        assert before_switches == ["new", "new"]
        assert rebinds == 2
        runtime_host.set_rebind_session(None)
        await runtime_host.dispose()
