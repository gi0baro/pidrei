"""Mirror of pi coding-agent test/interactive-mode-compaction.test.ts."""

import threading
from functools import partial
from types import SimpleNamespace

import pytest
import tonio.colored as tonio

from pidrei.core.agent_session import CompactionEndEvent, PromptOptions
from pidrei.modes.interactive.interactive_mode import InteractiveMode
from pidrei.modes.interactive.theme import init_theme
from pidrei.utils.ansi import strip_ansi
from pidrei_ai.types import Usage, UsageCost, UserMessage
from pidrei_tui import Container, Text

from .flow_helpers import SpawnedFlows


def _usage(total_cost: float) -> Usage:
    return Usage(
        input=10,
        output=20,
        cache_read=30,
        cache_write=40,
        total_tokens=100,
        cost=UsageCost(input=0.01, output=0.02, cache_read=0.03, cache_write=total_cost - 0.06, total=total_cost),
    )


def _compaction_entry(entry_id: str, parent_id: str | None, summary: str, tokens_before: int, usage: Usage) -> dict:
    return {
        "type": "compaction",
        "id": entry_id,
        "parentId": parent_id,
        "timestamp": "2025-01-02T00:00:00Z",
        "summary": summary,
        "firstKeptEntryId": "kept",
        "tokensBefore": tokens_before,
        "usage": usage,
    }


@pytest.mark.tonio
async def test_uses_the_compaction_cost_notice_setting_for_compaction_and_branch_summary_costs():
    usage = _usage(0.125)
    await init_theme("dark")

    enabled = SimpleNamespace(
        _chat_container=Container(),
        settings_manager=SimpleNamespace(get_notices=lambda: {"compactionCosts": True}),
    )
    InteractiveMode._add_compaction_cost_notice(
        enabled, {"type": "compaction_cost", "kind": "compaction", "usage": usage}
    )
    InteractiveMode._add_compaction_cost_notice(
        enabled, {"type": "compaction_cost", "kind": "branch_summary", "usage": usage}
    )
    output = strip_ansi("\n".join(enabled._chat_container.render(120)))
    # pi's fixture cost of 0.125 is an exact binary tie: JS `toFixed(2)` rounds it
    # half-up to 0.13, Python's `:.2f` rounds half-even to 0.12. The pre-existing
    # cache-miss notice below formats the same way, so both notices stay consistent.
    assert "Compaction: 100 tokens billed (~$0.12)" in output
    assert "Branch summary: 100 tokens billed (~$0.12)" in output

    disabled = SimpleNamespace(
        _chat_container=Container(),
        settings_manager=SimpleNamespace(get_notices=lambda: {"compactionCosts": False}),
    )
    InteractiveMode._add_compaction_cost_notice(
        disabled, {"type": "compaction_cost", "kind": "compaction", "usage": usage}
    )
    assert disabled._chat_container.children == []


def test_renders_each_compaction_cost_after_its_summary():
    current_usage = _usage(0.1)
    previous_usage = Usage(
        input=1,
        output=2,
        cache_read=3,
        cache_write=4,
        total_tokens=10,
        cost=UsageCost(input=0.001, output=0.002, cache_read=0.003, cache_write=0.004, total=0.01),
    )
    entries = [
        _compaction_entry("current", "previous", "current summary", 200, current_usage),
        {
            **_compaction_entry("previous", None, "previous summary", 100, previous_usage),
            "timestamp": "2025-01-01T00:00:00Z",
        },
    ]
    render_calls: list = []
    # pi's fake has no `renderer`; its `instanceof TuiAltScreen` is then false.
    fake = SimpleNamespace(_renderer=None)
    fake._render_session_items = lambda items, message_meta, options=None: render_calls.append(
        (items, message_meta, options)
    )

    InteractiveMode._render_session_entries(fake, entries)

    assert len(render_calls) == 1
    items, message_meta, options = render_calls[0]
    assert options is None
    assert message_meta[id(items[0])] == {"id": "current", "timestamp": "2025-01-02T00:00:00Z"}
    assert message_meta[id(items[2])] == {"id": "previous", "timestamp": "2025-01-01T00:00:00Z"}
    assert items[0].role == "compactionSummary"
    assert items[0].summary == "current summary"
    assert items[1] == {"type": "compaction_cost", "kind": "compaction", "usage": current_usage}
    assert items[2].role == "compactionSummary"
    assert items[2].summary == "previous summary"
    assert items[3] == {"type": "compaction_cost", "kind": "compaction", "usage": previous_usage}
    assert len(items) == 4


@pytest.mark.tonio
async def test_renders_retained_entries_and_appends_the_latest_summary_cost_at_the_bottom():
    usage = _usage(0.125)
    latest_compaction = _compaction_entry("latest", "previous", "summary", 123, usage)
    previous_compaction = _compaction_entry("previous", None, "previous summary", 100, usage)
    flush_calls: list = []

    def flush_compaction_queue(options=None):
        flush_calls.append(options)

    fake = SimpleNamespace(
        _is_initialized=True,
        invalidate_calls=[],
        _auto_compaction_escape_handler=None,
        _default_editor=SimpleNamespace(),
        clear_status_calls=[],
        chat_clear_calls=[],
        render_kept_calls=[],
        cost_notices=[],
        added_messages=[],
        session_manager=SimpleNamespace(build_context_entries=lambda: [latest_compaction, previous_compaction]),
        show_error_calls=[],
        show_status_calls=[],
        request_render_calls=[],
        _flush_compaction_queue=flush_compaction_queue,
        settings_manager=SimpleNamespace(get_show_terminal_progress=lambda: False),
        _program_status=SimpleNamespace(handle_event=lambda _event: None),
    )
    fake._footer = SimpleNamespace(invalidate=lambda: fake.invalidate_calls.append(True))
    fake._clear_status_indicator = lambda kind=None: fake.clear_status_calls.append(kind)
    fake._chat_container = SimpleNamespace(clear=lambda: fake.chat_clear_calls.append(True))
    fake._render_kept_entries_below_notice = lambda entries, tokens_before: fake.render_kept_calls.append(
        (entries, tokens_before)
    )
    fake._add_message_to_chat = fake.added_messages.append
    fake._add_compaction_cost_notice = fake.cost_notices.append
    fake.show_error = fake.show_error_calls.append
    fake.show_status = fake.show_status_calls.append
    fake.ui = SimpleNamespace(
        request_render=lambda force=False: fake.request_render_calls.append(force),
        terminal=SimpleNamespace(set_progress=lambda active: None),
    )

    InteractiveMode._handle_event(
        fake,
        CompactionEndEvent(
            reason="manual",
            result=SimpleNamespace(tokens_before=123, summary="summary", usage=usage),
            aborted=False,
            will_retry=False,
        ),
    )
    assert fake.chat_clear_calls == [True]
    assert fake.render_kept_calls == [([previous_compaction], 123)]
    assert len(fake.added_messages) == 1
    message = fake.added_messages[0]
    assert message.role == "compactionSummary"
    assert message.tokens_before == 123
    assert message.summary == "summary"
    assert fake.cost_notices == [{"type": "compaction_cost", "kind": "compaction", "usage": usage}]
    assert flush_calls == [{"willRetry": False}]


def _kept_entry() -> dict:
    return {
        "type": "message",
        "id": "kept",
        "parentId": None,
        "timestamp": "2025-01-01T00:00:00Z",
        "message": UserMessage(content="kept", timestamp=0),
    }


@pytest.mark.tonio
async def test_puts_a_notice_above_the_kept_messages_only_when_some_are_drawn():
    def create_fake() -> SimpleNamespace:
        chat_container = Container()

        def render_session_entries(entries: list) -> None:
            for entry in entries:
                chat_container.add_child(Text(f"entry {entry['id']}", 0, 0))

        return SimpleNamespace(
            _chat_container=chat_container, _output_pad=1, _render_session_entries=render_session_entries
        )

    await init_theme("dark")
    with_kept = create_fake()
    InteractiveMode._render_kept_entries_below_notice(with_kept, [_kept_entry()], 987_637)
    output = strip_ansi("\n".join(with_kept._chat_container.render(200)))
    assert "[earlier messages compacted]" in output
    assert (
        "Messages before this point (987,637 tokens) were compacted into the summary below. "
        "/tree shows the full history."
    ) in output
    assert output.index("[earlier messages compacted]") < output.index("entry kept")

    # Nothing kept: the summary drawn next is the top of the chat, so the notice would repeat it.
    nothing_kept = create_fake()
    InteractiveMode._render_kept_entries_below_notice(nothing_kept, [], 987_637)
    assert nothing_kept._chat_container.children == []


def test_marks_the_top_of_the_chat_when_a_compaction_entry_is_appended_at_a_turn_boundary():
    kept = _kept_entry()
    compaction = {
        "type": "compaction",
        "id": "compaction",
        "parentId": "kept",
        "timestamp": "2025-01-02T00:00:00Z",
        "summary": "summary",
        "firstKeptEntryId": "kept",
        "tokensBefore": 456,
    }
    chat_clear_calls: list = []
    render_kept_calls: list = []
    added_messages: list = []
    fake = SimpleNamespace(
        _is_initialized=True,
        _footer=SimpleNamespace(invalidate=lambda: None),
        _program_status=SimpleNamespace(handle_event=lambda _event: None),
        _entries_rendered_by_boundary_compaction=set(),
        _chat_container=SimpleNamespace(clear=lambda: chat_clear_calls.append(True)),
        session_manager=SimpleNamespace(
            build_context_entries=lambda: [compaction, kept], get_branch=lambda: [kept, compaction]
        ),
        _render_kept_entries_below_notice=lambda entries, tokens_before: render_kept_calls.append(
            (entries, tokens_before)
        ),
        _render_session_entries=lambda _entries: None,
        _add_message_to_chat=added_messages.append,
        ui=SimpleNamespace(request_render=lambda: None),
    )
    fake._render_boundary_compaction = partial(InteractiveMode._render_boundary_compaction, fake)

    InteractiveMode._handle_event(fake, SimpleNamespace(type="entry_appended", entry=compaction))

    assert chat_clear_calls == [True]
    assert render_kept_calls == [([kept], 456)]
    assert [(message.role, message.tokens_before) for message in added_messages] == [("compactionSummary", 456)]


def test_updates_the_working_state_when_the_same_agent_run_resumes_after_compaction():
    show_working_calls: list = []
    clear_status_calls: list = []
    set_progress_calls: list = []
    request_render_calls: list = []
    fake = SimpleNamespace(
        _is_initialized=True,
        _footer=SimpleNamespace(invalidate=lambda: None),
        _program_status=SimpleNamespace(handle_event=lambda _event: None),
        _active_status_indicator=None,
        _working_visible=True,
        settings_manager=SimpleNamespace(get_show_terminal_progress=lambda: True),
        ui=SimpleNamespace(
            request_render=lambda force=False: request_render_calls.append(force),
            terminal=SimpleNamespace(set_progress=set_progress_calls.append),
        ),
    )
    fake._show_working_status_indicator = lambda: show_working_calls.append(True)
    fake._clear_status_indicator = lambda kind=None: clear_status_calls.append(kind)

    InteractiveMode._handle_event(fake, SimpleNamespace(type="turn_start"))

    assert set_progress_calls == [True]
    assert show_working_calls == [True]
    assert clear_status_calls == []
    assert len(request_render_calls) == 1

    fake._working_visible = False
    InteractiveMode._handle_event(fake, SimpleNamespace(type="turn_start"))

    assert show_working_calls == [True]
    assert len(clear_status_calls) == 1
    assert len(request_render_calls) == 2


@pytest.mark.tonio
async def test_routes_interactive_response_aborts_through_agent_session():
    # Regression test for #9340.
    # pi spies `session.abort()`, whose cancel runs before its first await;
    # pidrei routes to that synchronous prefix (`_request_abort`) directly, so
    # the abort must have landed by the time the call returns (regression #8935).
    abort_calls: list[bool] = []

    context = SimpleNamespace(
        _clear_all_queues=lambda: {"steering": [], "followUp": []},
        _update_pending_messages_display=lambda: None,
        session=SimpleNamespace(_request_abort=lambda: abort_calls.append(True)),
        ui=SimpleNamespace(state_lock=threading.RLock()),
    )

    InteractiveMode._restore_queued_messages_to_editor(context, {"abort": True})

    assert abort_calls == [True]


@pytest.mark.tonio
async def test_preserves_steering_behavior_when_flushing_into_an_active_agent_run():
    prompt_calls: list = []
    prompt_dispatched = tonio.Event()

    async def prompt(text, options=None):
        prompt_calls.append((text, options))
        prompt_dispatched.set()

    async def steer(text):
        raise AssertionError("steer should not be used for the first prompt")

    async def follow_up(text):
        raise AssertionError("followUp should not be used for steer messages")

    fake = SimpleNamespace(
        _compaction_queued_messages=[{"text": "change direction", "mode": "steer"}],
        _compaction_queue_guard=threading.Lock(),
        session=SimpleNamespace(
            clear_queue=lambda: {"steering": [], "followUp": []},
            prompt=prompt,
            steer=steer,
            follow_up=follow_up,
        ),
        _is_extension_command=lambda text: False,
        update_display_calls=[],
        show_error_calls=[],
        ui=SimpleNamespace(state_lock=threading.RLock()),
        _spawn_flow=SpawnedFlows(),
    )
    fake._update_pending_messages_display = lambda: fake.update_display_calls.append(True)
    fake.show_error = fake.show_error_calls.append
    fake._send_compaction_queue = partial(InteractiveMode._send_compaction_queue, fake)

    InteractiveMode._flush_compaction_queue(fake, {"willRetry": False})
    # Sending the queue and its first prompt are spawned flows.
    await fake._spawn_flow.finish()
    assert prompt_dispatched.is_set(), "spawned first prompt must be dispatched"

    assert prompt_calls == [("change direction", PromptOptions(streaming_behavior="steer"))]
    assert fake._compaction_queued_messages == []
    assert fake.show_error_calls == []
