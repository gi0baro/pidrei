"""Mirror of pi coding-agent test/file-mutation-queue.test.ts."""

import os
from types import SimpleNamespace

import pytest
import tonio.colored as tonio
from tonio.colored import time as tonio_time

from pidrei.core.tools.edit import LocalEditOperations, create_edit_tool, create_edit_tool_definition
from pidrei.core.tools.file_mutation_queue import with_file_mutation_queue, with_file_mutation_queues
from pidrei.core.tools.tool_definition_wrapper import wrap_tool_definition
from pidrei.core.tools.write import create_write_tool, create_write_tool_definition
from pidrei_agent.agent_loop import agent_loop
from pidrei_agent.types import AgentContext, AgentLoopConfig
from pidrei_ai.providers.faux import create_faux_core, faux_assistant_message, faux_tool_call
from pidrei_ai.types import UserMessage


class TestWithFileMutationQueue:
    @pytest.mark.tonio
    async def test_serializes_operations_for_the_same_file(self, tmp_path):
        order: list[str] = []
        path = str(tmp_path / "file-mutation-queue-same")

        async def first_op():
            order.append("first:start")
            await tonio_time.sleep(0.03)
            order.append("first:end")

        async def second_op():
            order.append("second:start")
            order.append("second:end")

        first = with_file_mutation_queue(path, first_op)
        second = with_file_mutation_queue(path, second_op)
        await first
        await second

        assert order == ["first:start", "first:end", "second:start", "second:end"]

    @pytest.mark.tonio
    async def test_allows_different_files_to_proceed_in_parallel(self, tmp_path):
        order: list[str] = []
        a_started = tonio.Event()
        b_started = tonio.Event()

        # Each op ends only once the other has started (pi overlaps them with
        # equal delays, which a slow runner can serialize by accident).
        # Serialized ops would hit the bounded wait and fail the order checks.
        async def op_a():
            order.append("a:start")
            a_started.set()
            await b_started.wait(5)
            order.append("a:end")

        async def op_b():
            order.append("b:start")
            b_started.set()
            await a_started.wait(5)
            order.append("b:end")

        first = with_file_mutation_queue(str(tmp_path / "file-mutation-queue-a"), op_a)
        second = with_file_mutation_queue(str(tmp_path / "file-mutation-queue-b"), op_b)
        await first
        await second

        assert order.index("a:start") < order.index("a:end")
        assert order.index("b:start") < order.index("b:end")
        assert order.index("b:start") < order.index("a:end")
        assert order.index("a:start") < order.index("b:end")

    @pytest.mark.tonio
    async def test_uses_the_same_queue_for_symlink_aliases(self, tmp_path):
        """pidrei: two names of one file never overlap, but nothing orders two
        calls made at once (pi orders them through its registration chain), so
        the second call is made once the first runs."""
        target_path = tmp_path / "target.txt"
        symlink_path = tmp_path / "alias.txt"
        target_path.write_text("original")
        os.symlink(target_path, symlink_path)

        order: list[str] = []
        target_started = tonio.Event()
        finish_target = tonio.Event()
        alias_started = tonio.Event()

        async def through_target():
            order.append("target:start")
            target_started.set()
            await finish_target.wait(5)
            order.append("target:end")

        async def through_alias():
            order.append("alias:start")
            alias_started.set()
            order.append("alias:end")

        target = with_file_mutation_queue(str(target_path), through_target)
        await target_started.wait(5)
        alias = with_file_mutation_queue(str(symlink_path), through_alias)
        # A window for the alias to overlap the target, if it could.
        await alias_started.wait(0.05)
        finish_target.set()
        await target
        await alias

        assert order == ["target:start", "target:end", "alias:start", "alias:end"]

    @pytest.mark.tonio
    async def test_a_queued_mutation_runs_in_turn_when_its_caller_is_cancelled(self, tmp_path):
        """pidrei-only: pi's queued mutation cannot be cancelled; here the
        scope of its caller can be. The mutation still runs in its turn, and
        the ones behind it after it."""
        order: list[str] = []
        path = str(tmp_path / "file-mutation-queue-cancelled")
        first_started = tonio.Event()
        finish_first = tonio.Event()
        second_queued = tonio.Event()
        third_started = tonio.Event()

        async def first_op():
            order.append("first:start")
            first_started.set()
            await finish_first.wait(5)
            order.append("first:end")

        async def second_op():
            order.append("second:start")

        async def third_op():
            order.append("third:start")
            third_started.set()

        async def queue_second():
            queued = with_file_mutation_queue(path, second_op)
            second_queued.set()
            await queued

        async with tonio.scope(cancel_on_exc=True) as mutations:
            mutations.spawn(with_file_mutation_queue(path, first_op))
            await first_started.wait(5)
            assert first_started.is_set()

            async with tonio.scope() as cancelled:
                cancelled.spawn(queue_second())
                await second_queued.wait(5)
                assert second_queued.is_set()
                cancelled.cancel()

            mutations.spawn(with_file_mutation_queue(path, third_op))
            # A window for the queued mutations to overlap the first, if they could.
            await third_started.wait(0.05)
            assert order == ["first:start"]
            finish_first.set()
            await third_started.wait(5)
            assert third_started.is_set(), "the queue is stranded behind the cancelled caller"

        assert order == ["first:start", "first:end", "second:start", "third:start"]

    @pytest.mark.tonio
    async def test_raises_the_operation_error_itself(self, tmp_path):
        """pidrei-only: the mutation runs detached; its error reaches the caller unwrapped."""
        path = str(tmp_path / "file-mutation-queue-error")

        async def failing_op():
            raise PermissionError("denied")

        with pytest.raises(PermissionError, match="denied"):
            await with_file_mutation_queue(path, failing_op)

    @pytest.mark.tonio
    async def test_a_written_path_that_does_not_resolve_fails_the_call_and_strands_nothing(self, tmp_path):
        """pidrei-only: the lookup runs inside the turn, so its failure is the call's outcome."""
        path = tmp_path / "loop"
        os.symlink("loop", path)
        ran: list[str] = []

        async def op():
            ran.append("op")

        failing = with_file_mutation_queue(str(path), op)
        with pytest.raises(OSError):
            await failing
        assert ran == []
        path.unlink()
        await with_file_mutation_queue(str(path), op)
        assert ran == ["op"]

    @pytest.mark.tonio
    async def test_serializes_concurrent_write_tool_calls_to_the_same_file(self, tmp_path):
        write_tool = create_write_tool(str(tmp_path))
        test_file = tmp_path / "concurrent.txt"

        first = write_tool.execute("write-1", {"path": str(test_file), "content": "one\n" * 200})
        second = write_tool.execute("write-2", {"path": str(test_file), "content": "two\n" * 200})
        await first
        await second

        # The calls run in the order they were made.
        assert test_file.read_text() == "two\n" * 200


class TestAnEditAndALaterWriteOfOneFile:
    """pi's `an edit and a later write of one file`: an edit looks its file up
    among the path's spellings inside the queue, so it keeps its place in it."""

    @pytest.mark.parametrize(
        ("edit_path", "write_path"),
        [("a.txt", "a.txt"), ("meeting\u3000notes.md", "meeting notes.md")],
        ids=["one spelling", "an edit found by another spelling"],
    )
    @pytest.mark.tonio
    async def test_stay_in_request_order(self, tmp_path, edit_path, write_path):
        (tmp_path / write_path).write_text("before")
        edit = create_edit_tool(str(tmp_path)).execute(
            "call-1", {"path": edit_path, "edits": [{"oldText": "before", "newText": "after"}]}
        )
        write = create_write_tool(str(tmp_path)).execute(
            "call-2", {"path": write_path, "content": "before replacement"}
        )
        await edit
        await write
        assert (tmp_path / write_path).read_text() == "before replacement"

    @pytest.mark.parametrize(
        ("name", "loop"),
        [("meeting\u3000notes.md", "meeting notes.md"), (f"{'a' * 250} AM.x", None)],
        ids=["a link loop", "a name too long"],
    )
    @pytest.mark.tonio
    async def test_never_fail_on_a_spelling_that_does_not_resolve_unused_by_the_lookup(self, tmp_path, name, loop):
        (tmp_path / name).write_text("before")
        if loop is not None:
            (tmp_path / loop).symlink_to(loop)
        await create_edit_tool(str(tmp_path)).execute(
            "call-1", {"path": name, "edits": [{"oldText": "before", "newText": "after"}]}
        )
        assert (tmp_path / name).read_text() == "after"

    @pytest.mark.tonio
    async def test_let_another_files_mutation_run_while_the_edit_looks_its_file_up(self, tmp_path):
        (tmp_path / "meeting notes.md").write_text("before")
        lookup_started = tonio.Event()
        finish_lookup = tonio.Event()

        class HeldLookup(LocalEditOperations):
            async def access(self, absolute_path):
                lookup_started.set()
                await finish_lookup.wait(5)
                await super().access(absolute_path)

        edit = create_edit_tool(str(tmp_path), operations=HeldLookup()).execute(
            "call-1", {"path": "meeting\u3000notes.md", "edits": [{"oldText": "before", "newText": "after"}]}
        )
        await lookup_started.wait(5)
        await create_write_tool(str(tmp_path)).execute("call-2", {"path": "other.md", "content": "other"})
        assert (tmp_path / "meeting notes.md").read_text() == "before"
        finish_lookup.set()
        await edit
        assert (tmp_path / "meeting notes.md").read_text() == "after"

    @pytest.mark.parametrize(
        ("calls", "expected"),
        [(("write", "edit"), "after replacement"), (("edit", "write"), "before replacement")],
        ids=["write then edit", "edit then write"],
    )
    @pytest.mark.tonio
    async def test_run_in_the_models_order_through_the_agent_loop(self, tmp_path, calls, expected):
        """pidrei-only: the order holds through the loop and the tool wrapper a session uses."""
        (tmp_path / "a.txt").write_text("before")
        arguments = {
            "write": {"path": "a.txt", "content": "before replacement"},
            "edit": {"path": "a.txt", "edits": [{"oldText": "before", "newText": "after"}]},
        }

        def create_context(_tool_call_id, _cancel, _scope):
            return SimpleNamespace(cwd=str(tmp_path))

        tools = [
            wrap_tool_definition(create_definition("/"), create_context)
            for create_definition in (create_write_tool_definition, create_edit_tool_definition)
        ]
        faux = create_faux_core()
        faux.set_responses(
            [
                faux_assistant_message(
                    [faux_tool_call(name, arguments[name]) for name in calls], stop_reason="toolUse"
                ),
                faux_assistant_message("done"),
            ]
        )

        async def stream_fn(model, context, options):
            return faux.stream_simple(model, context, options)

        async def convert_to_llm(messages):
            return messages

        config = AgentLoopConfig(model=faux.get_model(), convert_to_llm=convert_to_llm, tool_execution="parallel")
        stream = agent_loop(
            [UserMessage(content="go", timestamp=0)], AgentContext(messages=[], tools=tools), config, None, stream_fn
        )
        results = [message for message in await stream.result() if message.role == "toolResult"]

        assert [(result.tool_name, result.is_error) for result in results] == [(name, False) for name in calls]
        assert (tmp_path / "a.txt").read_text() == expected


class TestWithFileMutationQueues:
    @pytest.mark.tonio
    async def test_orders_mutations_sharing_any_path_also_after_one_fails_and_runs_disjoint_ones_at_once(
        self, tmp_path
    ):
        a, b, c, d = (str(tmp_path / name) for name in "abcd")
        first_started = tonio.Event()
        held = tonio.Event()
        order: list[int] = []

        async def first_op():
            order.append(1)
            first_started.set()
            await held.wait(5)
            raise Exception("first failed")

        def record(number: int):
            async def op():
                order.append(number)

            return op

        first = with_file_mutation_queues([a, b, a], first_op)
        second = with_file_mutation_queues([c, b], record(2))
        third = with_file_mutation_queues([a, c], record(3))
        # pidrei: the first runs in parallel, so wait for it before the disjoint one.
        await first_started.wait(5)
        await with_file_mutation_queues([d], record(4))
        assert order == [1, 4]
        held.set()
        with pytest.raises(Exception, match="first failed"):
            await first
        await second
        await third
        assert order == [1, 4, 2, 3]
