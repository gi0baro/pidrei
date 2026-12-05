"""Mirror of pi's suite/regressions/12576-tree-summary-selected-user-message.test.ts.

pi's session manager appends are sync calls; they are awaited here. pi records
`JSON.stringify(context.messages)` per summary request; here the text of the
request's messages is recorded, which is what the cases search.
"""

import dataclasses

import pytest

from pidrei.core.agent_session import NavigateTreeResult
from pidrei_ai.providers.faux import faux_assistant_message
from pidrei_ai.types import DoneEvent, Usage, UsageCost
from pidrei_ai.utils.event_stream import AssistantMessageEventStream

from .coding_session_helpers import assistant_msg, user_msg
from .harness import create_harness, get_message_text


REQUEST = "migrate the parser to streaming, keep the public API"


@pytest.fixture
def harnesses(request):
    created: list = []
    request.addfinalizer(lambda: [harness.cleanup() for harness in created])
    return created


def _capture_summary_requests(harness) -> list[str]:
    """Answers every summary request with fixed text and records the text each request contained."""
    requests: list[str] = []

    async def stream_fn(model, context, _options=None):
        requests.append("\n".join(get_message_text(message) for message in context.messages))
        stream = AssistantMessageEventStream()
        stream.push(
            DoneEvent(
                reason="stop",
                message=dataclasses.replace(
                    faux_assistant_message("branch summary text"),
                    api=model.api,
                    provider=model.provider,
                    model=model.id,
                    usage=Usage(input=1, output=1, cache_read=0, cache_write=0, total_tokens=2, cost=UsageCost()),
                ),
            )
        )
        return stream

    harness.session.agent.stream_function = stream_fn
    return requests


def _record_preparation(preparation: dict):
    async def factory(pi) -> None:
        async def on_session_before_tree(event, _ctx):
            preparation.update(event["preparation"])

        pi.on("session_before_tree", on_session_before_tree)

    return factory


@pytest.mark.tonio
async def test_includes_the_selected_user_message_which_leaves_the_context(harnesses):
    preparation: dict = {}
    harness = await create_harness(extension_factories=[_record_preparation(preparation)])
    harnesses.append(harness)
    requests = _capture_summary_requests(harness)

    await harness.session_manager.append_message(user_msg("hello"))
    await harness.session_manager.append_message(assistant_msg("hi"))
    target_id = await harness.session_manager.append_message(user_msg(REQUEST))
    await harness.session_manager.append_message(assistant_msg("Done."))

    result = await harness.session.navigate_tree(target_id, {"summarize": True})

    assert result.editor_text == REQUEST
    assert target_id in [entry["id"] for entry in preparation["entriesToSummarize"]]
    assert len(requests) == 1
    assert REQUEST in requests[0]


@pytest.mark.tonio
async def test_includes_the_selected_first_user_message_when_navigating_to_the_root(harnesses):
    harness = await create_harness()
    harnesses.append(harness)
    requests = _capture_summary_requests(harness)

    target_id = await harness.session_manager.append_message(user_msg(REQUEST))
    await harness.session_manager.append_message(assistant_msg("Done."))

    result = await harness.session.navigate_tree(target_id, {"summarize": True})

    assert result.summary_entry is not None
    assert result.summary_entry["parentId"] is None
    assert len(requests) == 1
    assert REQUEST in requests[0]


@pytest.mark.tonio
async def test_includes_a_selected_custom_message_which_leaves_the_context(harnesses):
    harness = await create_harness()
    harnesses.append(harness)
    requests = _capture_summary_requests(harness)

    await harness.session_manager.append_message(user_msg("hello"))
    await harness.session_manager.append_message(assistant_msg("hi"))
    target_id = await harness.session_manager.append_custom_message_entry("note", REQUEST, True)
    await harness.session_manager.append_message(assistant_msg("Done."))

    result = await harness.session.navigate_tree(target_id, {"summarize": True})

    assert result.editor_text == REQUEST
    assert len(requests) == 1
    assert REQUEST in requests[0]


@pytest.mark.tonio
async def test_moves_a_user_message_at_the_leaf_back_to_the_editor_and_summarizes_it(harnesses):
    harness = await create_harness()
    harnesses.append(harness)
    requests = _capture_summary_requests(harness)

    await harness.session_manager.append_message(user_msg("hello"))
    parent_id = await harness.session_manager.append_message(assistant_msg("hi"))
    target_id = await harness.session_manager.append_message(user_msg(REQUEST))

    result = await harness.session.navigate_tree(target_id, {"summarize": True})

    assert result.editor_text == REQUEST
    assert result.summary_entry is not None
    assert result.summary_entry["parentId"] == parent_id
    assert len(requests) == 1
    assert REQUEST in requests[0]


@pytest.mark.tonio
async def test_keeps_selecting_an_assistant_message_at_the_leaf_a_no_op(harnesses):
    harness = await create_harness()
    harnesses.append(harness)
    requests = _capture_summary_requests(harness)

    await harness.session_manager.append_message(user_msg("hello"))
    leaf_id = await harness.session_manager.append_message(assistant_msg("hi"))

    result = await harness.session.navigate_tree(leaf_id, {"summarize": True})

    assert result == NavigateTreeResult(cancelled=False)
    assert harness.session_manager.get_leaf_id() == leaf_id
    assert len(requests) == 0


@pytest.mark.tonio
async def test_summarizes_only_the_abandoned_branch_when_the_target_is_on_a_sibling_branch(harnesses):
    preparation: dict = {}
    harness = await create_harness(extension_factories=[_record_preparation(preparation)])
    harnesses.append(harness)
    _capture_summary_requests(harness)

    # A - B - C - D (old leaf), and a sibling branch B - E - F.
    await harness.session_manager.append_message(user_msg("hello"))
    b = await harness.session_manager.append_message(assistant_msg("hi"))
    c = await harness.session_manager.append_message(user_msg(REQUEST))
    d = await harness.session_manager.append_message(assistant_msg("Done."))
    harness.session_manager.branch(b)
    e = await harness.session_manager.append_message(user_msg("other prompt"))
    f = await harness.session_manager.append_message(assistant_msg("other reply"))

    for target_id in (e, f):
        harness.session_manager.branch(d)
        await harness.session.navigate_tree(target_id, {"summarize": True})
        assert preparation["commonAncestorId"] == b
        assert [entry["id"] for entry in preparation["entriesToSummarize"]] == [c, d]


@pytest.mark.tonio
async def test_still_summarizes_only_the_entries_after_a_selected_assistant_message(harnesses):
    harness = await create_harness()
    harnesses.append(harness)
    requests = _capture_summary_requests(harness)

    await harness.session_manager.append_message(user_msg("hello"))
    target_id = await harness.session_manager.append_message(assistant_msg("kept reply"))
    await harness.session_manager.append_message(user_msg(REQUEST))
    await harness.session_manager.append_message(assistant_msg("Done."))

    await harness.session.navigate_tree(target_id, {"summarize": True})

    assert len(requests) == 1
    assert REQUEST in requests[0]
    assert "kept reply" not in requests[0]
