"""Mirror of pi coding-agent test/session-selector-rename.test.ts."""

from datetime import UTC, datetime

import pytest
import tonio.colored as tonio

from pidrei.core.keybindings import KeybindingsManager
from pidrei.core.session_manager import SessionInfo
from pidrei.modes.interactive.components import SessionSelectorComponent
from pidrei.modes.interactive.theme import init_theme
from pidrei_tui import set_keybindings

from .session_selector_helpers import InputCompletions, StateUpdates, lists_sessions


def make_session(*, id, **overrides):
    epoch = datetime.fromtimestamp(0, tz=UTC)
    return SessionInfo(
        path=overrides.get("path", f"/tmp/{id}.jsonl"),
        id=id,
        cwd=overrides.get("cwd", ""),
        name=overrides.get("name"),
        created=overrides.get("created", epoch),
        modified=overrides.get("modified", epoch),
        message_count=overrides.get("message_count", 1),
        first_message=overrides.get("first_message", "hello"),
        all_messages_text=overrides.get("all_messages_text", "hello"),
    )


# Kitty keyboard protocol encoding for Ctrl+R
CTRL_R = "\x1b[114;5u"


def _make_loader(sessions):
    async def loader(on_progress=None, cancel=None):
        return sessions

    return loader


@pytest.fixture(autouse=True)
async def _setup():
    await init_theme("dark")
    # Ensure test isolation: keybindings are a global singleton
    set_keybindings(KeybindingsManager.in_memory())


class TestSessionSelectorRename:
    @pytest.mark.tonio
    async def test_shows_rename_hint_in_interactive_resume_picker_configuration(self):
        sessions = [make_session(id="a")]
        keybindings = KeybindingsManager.in_memory()
        # pidrei-only `state_lock`: pi's `flushPromises()` becomes waiting for the state.
        state_updates = StateUpdates()
        selector = SessionSelectorComponent(
            _make_loader(sessions),
            _make_loader([]),
            lambda path: None,
            lambda: None,
            lambda: None,
            lambda: None,
            {"showRenameHint": True, "keybindings": keybindings},
            state_lock=state_updates,
            finish_before_next_input=InputCompletions(),
        )
        await state_updates.until(lists_sessions(selector, sessions))

        output = "\n".join(selector.render(120))
        assert "ctrl+r" in output
        assert "rename" in output

    @pytest.mark.tonio
    async def test_does_not_show_rename_hint_in_resume_picker_configuration(self):
        sessions = [make_session(id="a")]
        keybindings = KeybindingsManager.in_memory()
        state_updates = StateUpdates()
        selector = SessionSelectorComponent(
            _make_loader(sessions),
            _make_loader([]),
            lambda path: None,
            lambda: None,
            lambda: None,
            lambda: None,
            {"showRenameHint": False, "keybindings": keybindings},
            state_lock=state_updates,
            finish_before_next_input=InputCompletions(),
        )
        await state_updates.until(lists_sessions(selector, sessions))

        output = "\n".join(selector.render(120))
        assert "ctrl+r" not in output
        assert "rename" not in output

    @pytest.mark.tonio
    async def test_enters_rename_mode_on_ctrl_r_and_submits_with_enter(self):
        sessions = [make_session(id="a", name="Old")]
        rename_calls = []
        renamed = tonio.Event()

        async def rename_session(session_path, name):
            rename_calls.append((session_path, name))
            renamed.set()

        keybindings = KeybindingsManager.in_memory()
        state_updates = StateUpdates()
        selector = SessionSelectorComponent(
            _make_loader(sessions),
            _make_loader([]),
            lambda path: None,
            lambda: None,
            lambda: None,
            lambda: None,
            {"renameSession": rename_session, "showRenameHint": True, "keybindings": keybindings},
            state_lock=state_updates,
            finish_before_next_input=InputCompletions(),
        )
        await state_updates.until(lists_sessions(selector, sessions))

        # Entering rename mode is synchronous.
        selector.get_session_list().handle_input(CTRL_R)

        # Rename mode layout
        output = "\n".join(selector.render(120))
        assert "Rename Session" in output
        assert "Resume Session" not in output

        # Typing continues the prefilled name (the rename runs on a detached coroutine)
        selector.handle_input("X")
        selector.handle_input("\r")
        await renamed.wait(5)

        assert rename_calls == [(sessions[0].path, "OldX")]

    @pytest.mark.tonio
    async def test_names_the_key_that_submits_the_rename(self):
        sessions = [make_session(id="a")]

        async def rename_session(session_path, name):
            pass

        keybindings = KeybindingsManager.in_memory({"tui.input.submit": "ctrl+s"})
        set_keybindings(keybindings)
        try:
            state_updates = StateUpdates()
            selector = SessionSelectorComponent(
                _make_loader(sessions),
                _make_loader([]),
                lambda path: None,
                lambda: None,
                lambda: None,
                lambda: None,
                {"renameSession": rename_session, "showRenameHint": True, "keybindings": keybindings},
                state_lock=state_updates,
                finish_before_next_input=InputCompletions(),
            )
            await state_updates.until(lists_sessions(selector, sessions))

            # Entering rename mode is synchronous.
            selector.get_session_list().handle_input(CTRL_R)

            assert "ctrl+s to save" in "\n".join(selector.render(120))
        finally:
            # pidrei-only: the keybindings are process-global, and the suite is one process.
            set_keybindings(KeybindingsManager.in_memory())

    @pytest.mark.tonio
    async def test_keeps_the_renamed_session_selected_when_the_reload_starts_with_another_session(self):
        sessions = [
            make_session(id=f"s{i}", modified=datetime.fromtimestamp((10_000 - i * 1000) / 1000, tz=UTC))
            for i in range(1, 6)
        ]
        loads = 0

        async def loader(on_progress=None, cancel=None):
            nonlocal loads
            # On reload, the first partial list holds only the file that finished loading first
            reload = loads > 0
            loads += 1
            if reload and on_progress is not None:
                on_progress(1, len(sessions), [sessions[4]])
            return sessions

        async def rename_session(session_path, name):
            pass

        keybindings = KeybindingsManager.in_memory()
        state_updates = StateUpdates()
        selector = SessionSelectorComponent(
            loader,
            _make_loader([]),
            lambda path: None,
            lambda: None,
            lambda: None,
            lambda: None,
            {"renameSession": rename_session, "showRenameHint": True, "keybindings": keybindings},
            state_lock=state_updates,
            finish_before_next_input=InputCompletions(),
        )
        await state_updates.until(lists_sessions(selector, sessions))

        session_list = selector.get_session_list()
        session_list.handle_input("\x1b[B")
        session_list.handle_input("\x1b[B")
        assert session_list.get_selected_session_path() == sessions[2].path

        session_list.handle_input(CTRL_R)
        selector.handle_input("X")
        selector.handle_input("\r")
        # The rename and the reload run on detached coroutines; rename mode ends after the reload's
        # lists have applied.
        await state_updates.until(lambda: loads == 2 and selector._current_load is None and selector._mode == "list")

        assert loads == 2
        assert selector.get_session_list().get_selected_session_path() == sessions[2].path
