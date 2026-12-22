"""Mirror of pi coding-agent test/interactive-tui.test.ts.

The renderer choice and the one behaviour that differs between the two
renderers: the main screen reserves a status row so clear-on-shrink has
something to overwrite, the alternate screen repaints the whole viewport and
does not need it.

pi's fake `this` for `clearStatusIndicator` becomes a `_BareInteractiveMode`
(the same pattern as test_interactive_mode_status.py) so the real method runs
against plain attributes.
"""

import contextlib
import re
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pyte
import pytest
import tonio.colored as tonio

from pidrei.core.keybindings import KeybindingsManager
from pidrei.modes.interactive import interactive_mode, tui_renderer
from pidrei.modes.interactive.chat_viewport import create_chat_viewport
from pidrei.modes.interactive.components.status_indicator import (
    BranchSummaryStatusIndicator,
    CompactionStatusIndicator,
    RetryStatusIndicator,
    WorkingStatusIndicator,
)
from pidrei.modes.interactive.interactive_mode import InteractiveMode, create_interactive_tui
from pidrei.modes.interactive.theme import get_editor_theme, init_theme
from pidrei_tui import Container, Editor, ScrollView, Text, get_keybindings, is_viewport_tui, set_keybindings

from .flow_helpers import SpawnedFlows
from .ui_timer_helpers import manual_ui_timers


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tui" / "tests"))
from virtual_terminal import VirtualTerminal


@contextlib.contextmanager
def _recording_clipboard(copied: list[str]):
    """pi mocks the clipboard module; here the imported names are swapped back.

    Two importers: the renderer's `copy_selection` (tui_renderer) and the
    interactive mode's own copy paths.
    """

    async def copy(text: str, _write_terminal) -> None:
        copied.append(text)

    originals = (interactive_mode.copy_to_clipboard, tui_renderer.copy_to_clipboard)
    interactive_mode.copy_to_clipboard = copy
    tui_renderer.copy_to_clipboard = copy
    try:
        yield
    finally:
        interactive_mode.copy_to_clipboard, tui_renderer.copy_to_clipboard = originals


class RecordingTerminal(VirtualTerminal):
    """VirtualTerminal that records every write and counts start/stop."""

    def __init__(self, columns: int = 80, rows: int = 24) -> None:
        super().__init__(columns, rows)
        self.writes: list[str] = []
        self.start_count = 0
        self.stop_count = 0

    async def start(self, on_input, on_resize, on_reply=None, on_error=None) -> None:
        self.start_count += 1
        await super().start(on_input, on_resize, on_reply, on_error)

    async def write(self, data: str) -> None:
        self.writes.append(data)
        await super().write(data)

    async def stop(self) -> None:
        self.stop_count += 1
        await super().stop()


class _BareInteractiveMode(InteractiveMode):
    """InteractiveMode without the constructor, for the fake-this case."""

    def __init__(self) -> None:
        pass


class _DisposeRecorder:
    def __init__(self, kind: str = "working") -> None:
        self.kind = kind
        self.calls = 0

    def dispose(self) -> None:
        self.calls += 1


@pytest.mark.tonio
async def test_selects_the_alternate_screen_renderer_only_when_requested():
    main_terminal = RecordingTerminal()
    main_tui = create_interactive_tui(
        tui_mode="regular", show_hardware_cursor=False, log_directory="/tmp", terminal=main_terminal
    )
    assert main_tui.mode == "regular"
    assert is_viewport_tui(main_tui) is False
    await main_tui.start()
    await main_terminal.wait_for_render()
    assert not any("\x1b[?1049h" in write for write in main_terminal.writes)
    await main_tui.stop()

    alt_terminal = RecordingTerminal()
    alt_tui = create_interactive_tui(
        tui_mode="fullscreen", show_hardware_cursor=False, log_directory="/tmp", terminal=alt_terminal
    )
    assert alt_tui.mode == "fullscreen"
    assert is_viewport_tui(alt_tui) is True
    await alt_tui.start()
    await alt_terminal.wait_for_render()
    assert any("\x1b[?1049h" in write for write in alt_terminal.writes)
    await alt_tui.stop()


class _SwitchContext(_BareInteractiveMode):
    """Fake `this` for `_switch_tui_mode`/`_stop_interactive_tui`.

    pi builds the same shape with `Object.create(InteractiveMode.prototype)`.
    """

    def __init__(self, renderer, layout_root) -> None:
        self._renderer = renderer
        self._main_screen_render_state = None
        self._fullscreen_layout_root = layout_root
        self._options = {"tuiMode": "regular"}
        self._theme_controller = SimpleNamespace(rebind_tui=_noop_async)
        self._extension_terminal_input_subscriptions = set()
        self._extension_registry_guard = threading.Lock()
        self.runtime_host = SimpleNamespace(
            session=SimpleNamespace(
                settings_manager=SimpleNamespace(
                    get_fullscreen_copy_on_select=lambda: True, get_fullscreen_wheel_scroll_lines=lambda: "auto"
                )
            )
        )
        self.ui = interactive_mode.create_interactive_tui_reference(lambda: self._renderer)


async def _noop_async() -> None:
    return None


class _InvalidationProbe:
    """Component that records the renderer mode active at each invalidate()."""

    def __init__(self, get_mode) -> None:
        self.focused = False
        self._get_mode = get_mode
        self.invalidated_modes: list[str] = []

    def render(self, _width: int) -> list[str]:
        return ["content"]

    def invalidate(self) -> None:
        self.invalidated_modes.append(self._get_mode())


@pytest.mark.tonio
async def test_replaces_the_renderer_and_restores_the_previous_screen_for_resume_hint_exits():
    terminal = RecordingTerminal(40, 8)
    renderer = create_interactive_tui(
        tui_mode="regular", show_hardware_cursor=False, log_directory="/tmp", terminal=terminal
    )
    context = _SwitchContext(renderer, None)
    component = _InvalidationProbe(lambda: context.ui.mode)
    context._fullscreen_layout_root = component
    renderer.add_child(component)
    renderer.set_focus(component)

    await renderer.start()
    await terminal.wait_for_render()
    assert await context._switch_tui_mode("fullscreen", restore_progress=False) is True
    await terminal.wait_for_render()

    assert context.ui.mode == "fullscreen"
    assert context._renderer.children == [component]
    assert context._renderer.get_focused_component() is component
    assert component.focused is True
    assert component.invalidated_modes == ["fullscreen"]
    assert [terminal.start_count, terminal.stop_count] == [2, 1]

    await context._stop_interactive_tui("resume-hint")

    assert context.ui.mode == "fullscreen"
    assert [terminal.start_count, terminal.stop_count] == [2, 2]


class _SettingsKeyProbe(_InvalidationProbe):
    """The settings list: "m" changes the TUI mode, as its change callback
    does from input handling; every key is recorded with the renderer
    handling it."""

    def __init__(self, context) -> None:
        super().__init__(lambda: context.ui.mode)
        self._context = context
        self.keys: list[tuple[str, str]] = []

    def handle_input(self, data: str) -> None:
        self.keys.append((data, self._context.ui.mode))
        if data == "m":
            self._context._on_settings_tui_mode_change("fullscreen", selector=None)


@pytest.mark.tonio
async def test_the_key_after_a_settings_tui_mode_change_goes_to_the_new_renderer():
    # pi switches in place from the settings input. Here the switch is the
    # key's completion (spec/ui-island.md, "Stopping the UI from inside a key"): the next key waits for it and
    # reaches the new renderer.
    terminal = RecordingTerminal(40, 8)
    renderer = create_interactive_tui(
        tui_mode="regular", show_hardware_cursor=False, log_directory="/tmp", terminal=terminal
    )
    context = _SwitchContext(renderer, None)
    component = _SettingsKeyProbe(context)
    context._fullscreen_layout_root = component
    renderer.add_child(component)
    renderer.set_focus(component)
    saved_modes: list[str] = []
    context.runtime_host.session.settings_manager.set_tui_mode = saved_modes.append
    context.runtime_host.session.settings_manager.get_show_terminal_progress = lambda: False
    context._active_status_indicator = None
    context._status_container = Container()
    statuses: list[str] = []
    context.show_status = statuses.append

    await renderer.start()
    await terminal.wait_for_render()

    # `send_input` returns once the item is handled, completions included.
    await terminal.send_input("m")

    assert statuses == ["TUI mode: fullscreen"]
    assert saved_modes == ["fullscreen"]
    assert context.ui.mode == "fullscreen"
    assert context._renderer is not renderer
    assert context._renderer.children == [component]

    await terminal.send_input("x")
    assert component.keys == [("m", "regular"), ("x", "fullscreen")]
    await context._stop_interactive_tui("resume-hint")


class _GatedStopTerminal(RecordingTerminal):
    """Its stop parks until `unblock`, once one is set: a window in which
    another task can change the UI while the renderer is stopping."""

    def __init__(self, columns: int, rows: int) -> None:
        super().__init__(columns, rows)
        self.stopping = tonio.Event()
        self.unblock: tonio.Event | None = None

    async def stop(self) -> None:
        if self.unblock is not None:
            self.stopping.set()
            await self.unblock.wait(5)
        await super().stop()


@pytest.mark.tonio
async def test_an_overlay_opened_while_the_switch_stops_the_renderer_keeps_the_previous_one():
    # Overlays cannot be carried to the next renderer. One opened by another
    # task while the switch is stopping the renderer is shown by the time the
    # renderer has stopped: the switch must see it, and resume the previous
    # renderer with it instead of dropping it.
    terminal = _GatedStopTerminal(40, 8)
    renderer = create_interactive_tui(
        tui_mode="regular", show_hardware_cursor=False, log_directory="/tmp", terminal=terminal
    )
    context = _SwitchContext(renderer, None)
    base = _InvalidationProbe(lambda: context.ui.mode)
    renderer.add_child(base)
    await renderer.start()
    await terminal.wait_for_render()

    overlay = _InvalidationProbe(lambda: context.ui.mode)
    terminal.unblock = tonio.Event()
    switched = tonio.Result()

    async def switch() -> None:
        switched.store(await context._switch_tui_mode("fullscreen", restore_progress=False))

    async with tonio.scope() as scope:
        scope.spawn(switch())
        await terminal.stopping.wait(5)
        assert terminal.stopping.is_set()
        with renderer.state_lock:
            renderer.show_overlay(overlay)
        terminal.unblock.set()

    assert switched.fetch() is False
    assert context._renderer is renderer
    assert renderer.has_overlay_entries
    assert renderer.children == [base]
    assert [terminal.start_count, terminal.stop_count] == [2, 1]
    await renderer.stop()


class _AltBufferTerminal(RecordingTerminal):
    """RecordingTerminal with an alternate screen buffer, which pyte does not
    have (xterm.js does): entering it shows an empty screen without
    scrollback, leaving it shows the main screen and its scrollback again."""

    def __init__(self, columns: int, rows: int) -> None:
        super().__init__(columns, rows)
        self._main_screen: pyte.HistoryScreen | None = None

    def _feed(self, data: str) -> None:
        for part in re.split(r"(\x1b\[\?1049[hl])", data):
            if part == "\x1b[?1049h":
                with self._feed_lock:
                    self._main_screen = self._screen
                    self._show(pyte.HistoryScreen(self._columns, self._rows))
            elif part == "\x1b[?1049l":
                with self._feed_lock:
                    self._show(self._main_screen)
            else:
                super()._feed(part)

    def _show(self, screen: pyte.HistoryScreen) -> None:
        self._screen = screen
        self._stream = pyte.Stream(screen)


class _ExternalEditorContext(_BareInteractiveMode):
    """Fake `this` for `_open_external_editor` and the edit it spawns."""

    def __init__(self, ui, editor) -> None:
        self.ui = ui
        self.editor = editor
        self.runtime_host = SimpleNamespace(
            session=SimpleNamespace(settings_manager=SimpleNamespace(get_external_editor_command=lambda: "editor"))
        )
        self._main_screen_render_state = None
        self._program_resume = None
        self._spawn_flow = SpawnedFlows()


@pytest.mark.tonio
async def test_prints_one_full_transcript_for_each_launch_and_resumes_fullscreen_with_the_edited_prompt(monkeypatch):
    await init_theme("dark")
    terminal = _AltBufferTerminal(60, 10)
    renderer = create_interactive_tui(
        tui_mode="fullscreen", show_hardware_cursor=False, log_directory="/tmp", terminal=terminal
    )
    ui = interactive_mode.create_interactive_tui_reference(lambda: renderer)
    editor = Editor(ui, get_editor_theme())
    messages = [f"message {i}" for i in range(30)]
    parts = {
        "document": Text("\n".join(messages), 0, 0),
        "pending_messages": Container(),
        "status": Container(),
        "editor": editor,
        "footer": Text("footer", 0, 0),
    }
    for part in parts.values():
        ui.add_child(part)
    renderer.set_layout_root(create_chat_viewport(**parts).root)
    ui.set_focus(editor)
    context = _ExternalEditorContext(ui, editor)
    prompts = ["first edit", "second edit"]
    printed: list[list[str]] = []
    handed_off: list[bool] = []

    async def fake_edit(_options: dict) -> dict:
        printed.append([line for line in terminal.get_scroll_buffer() if line.startswith("message ")])
        handed_off.append(terminal.handed_off)
        return {"status": "complete", "content": prompts[len(printed) - 1]}

    monkeypatch.setattr(interactive_mode, "edit_in_external_editor", fake_edit)
    await ui.start()
    try:
        await terminal.wait_for_render()
        for prompt in prompts:
            context._main_screen_render_state = {"previousLines": ["stale"]}
            await context._open_external_editor()
            # The dump replaced the main screen saved at the mode switch.
            assert context._main_screen_render_state is None
            # The edit and the restart are a spawned flow here.
            await context._spawn_flow.finish()
            await terminal.wait_for_render()
            assert printed[-1] == messages
            assert prompt in "\n".join(terminal.get_viewport())
            assert len(terminal.get_scroll_buffer()) == terminal.rows
        assert handed_off == [True, True]
    finally:
        await ui.stop({"preserveScreen": True})


class _CopyRecorder:
    """Fake `this` for `_handle_copy_command` (pi calls the prototype method)."""

    def __init__(self, ui) -> None:
        self.ui = ui
        self._renderer = ui
        self.session = SimpleNamespace(get_last_assistant_text=lambda: "assistant response")
        self.statuses: list[str] = []
        self.errors: list[str] = []
        self.flows: list = []

    def show_status(self, message: str) -> None:
        self.statuses.append(message)

    def show_error(self, message: str) -> None:
        self.errors.append(message)

    def _spawn_flow(self, flow) -> None:
        self.flows.append(flow)

    def _copy_last_message(self, text: str, options: dict):
        return InteractiveMode._copy_last_message(self, text, options)


async def _run_copy_action(context, options: dict) -> None:
    """Run the copy action: its first part here (under the UI state lock: the
    selection is UI state), then the clipboard write it spawns."""
    InteractiveMode._handle_copy_command(context, options)
    while context.flows:
        await context.flows.pop(0)


@pytest.mark.tonio
async def test_copies_an_active_fullscreen_selection_when_copy_on_select_is_disabled():
    copied: list[str] = []
    terminal = RecordingTerminal(40, 4)
    ui = create_interactive_tui(
        tui_mode="fullscreen",
        show_hardware_cursor=False,
        log_directory="/tmp",
        terminal=terminal,
        fullscreen_copy_on_select=False,
    )
    context = _CopyRecorder(ui)
    last_text_calls: list[bool] = []

    def get_last_assistant_text() -> str:
        last_text_calls.append(True)
        return "assistant response"

    context.session = SimpleNamespace(get_last_assistant_text=get_last_assistant_text)
    ui.add_child(Text("alpha\nbeta\ngamma\ndelta", 0, 0))

    await ui.start()
    try:
        await terminal.wait_for_render()
        with _recording_clipboard(copied):
            since = terminal.frames
            await terminal.send_input("\x1b[<0;1;1M")
            await terminal.send_input("\x1b[<32;4;2M")
            await terminal.send_input("\x1b[<0;4;2m")
            await terminal.wait_for_render(since)
            copied.clear()

            since = terminal.frames
            await _run_copy_action(context, {"flashConfirmation": True, "preferSelection": True})
            await terminal.wait_for_render(since)

        assert copied == ["alpha\nbeta"]
        assert last_text_calls == []
        assert context.statuses == []
        assert context.errors == []
        assert any("Copied!" in line for line in terminal.get_viewport())
    finally:
        await ui.stop()


@pytest.mark.tonio
async def test_copies_the_last_assistant_message_with_an_active_fullscreen_selection_when_copy_on_select_is_enabled():
    copied: list[str] = []
    terminal = RecordingTerminal(40, 4)
    ui = create_interactive_tui(
        tui_mode="fullscreen", show_hardware_cursor=False, log_directory="/tmp", terminal=terminal
    )
    context = _CopyRecorder(ui)
    last_text_calls: list[bool] = []

    def get_last_assistant_text() -> str:
        last_text_calls.append(True)
        return "assistant response"

    context.session = SimpleNamespace(get_last_assistant_text=get_last_assistant_text)
    ui.add_child(Text("alpha\nbeta\ngamma\ndelta", 0, 0))

    await ui.start()
    try:
        await terminal.wait_for_render()
        with _recording_clipboard(copied):
            since = terminal.frames
            await terminal.send_input("\x1b[<0;1;1M")
            await terminal.send_input("\x1b[<32;4;2M")
            await terminal.send_input("\x1b[<0;4;2m")
            await terminal.wait_for_render(since)
            copied.clear()

            since = terminal.frames
            await _run_copy_action(context, {"flashConfirmation": True, "preferSelection": True})
            await terminal.wait_for_render(since)

        assert copied == ["assistant response"]
        assert last_text_calls == [True]
        assert context.statuses == []
        assert context.errors == []
        assert any("Copied!" in line for line in terminal.get_viewport())
    finally:
        await ui.stop()


@pytest.mark.tonio
async def test_flashes_copied_for_the_copy_shortcut_in_fullscreen_mode():
    copied: list[str] = []
    terminal = RecordingTerminal(40, 4)
    ui = create_interactive_tui(
        tui_mode="fullscreen", show_hardware_cursor=False, log_directory="/tmp", terminal=terminal
    )
    context = _CopyRecorder(ui)

    await ui.start()
    try:
        await terminal.wait_for_render()
        with _recording_clipboard(copied):
            since = terminal.frames
            await _run_copy_action(context, {"flashConfirmation": True, "preferSelection": True})
            await terminal.wait_for_render(since)

        assert copied == ["assistant response"]
        assert context.statuses == []
        assert context.errors == []
        assert any("Copied!" in line for line in terminal.get_viewport())
    finally:
        await ui.stop()


@pytest.mark.tonio
async def test_keeps_the_status_line_confirmation_for_the_copy_shortcut_in_regular_mode():
    copied: list[str] = []
    ui = create_interactive_tui(
        tui_mode="regular", show_hardware_cursor=False, log_directory="/tmp", terminal=RecordingTerminal()
    )
    context = _CopyRecorder(ui)

    with _recording_clipboard(copied):
        await _run_copy_action(context, {"flashConfirmation": True, "preferSelection": True})

    assert context.statuses == ["Copied last agent message to clipboard"]
    assert context.errors == []


@pytest.mark.tonio
async def test_drops_the_fullscreen_selection_when_session_entries_are_re_rendered():
    # Regression test for pi #9311: selection coordinates survived session switches.
    terminal = RecordingTerminal(40, 4)
    ui = create_interactive_tui(
        tui_mode="fullscreen",
        show_hardware_cursor=False,
        log_directory="/tmp",
        terminal=terminal,
        fullscreen_copy_on_select=False,
    )
    ui.add_child(Text("alpha\nbeta\ngamma\ndelta", 0, 0))
    # pi calls the prototype method with `{ renderer, renderSessionItems }` as `this`.
    context = SimpleNamespace(_renderer=ui, _render_session_items=lambda _items, _meta, _options: None)

    await ui.start()
    try:
        await terminal.wait_for_render()
        since = terminal.frames
        await terminal.send_input("\x1b[<0;1;1M")
        await terminal.send_input("\x1b[<32;4;2M")
        await terminal.send_input("\x1b[<0;4;2m")
        await terminal.wait_for_render(since)
        assert ui.has_active_selection() is True

        InteractiveMode._render_session_entries(context, [])

        assert ui.has_active_selection() is False
    finally:
        await ui.stop()


class _StatusEditor:
    """pi's StatusEditor fake: the two members `is_embedded_status` checks."""

    def __init__(self, embed_working_status: bool) -> None:
        self.embed_working_status = embed_working_status
        self.indicators: list = []

    def set_working_status_indicator(self, indicator) -> None:
        self.indicators.append(indicator)


def _clear_status_context(*, tui_mode: str, indicator, embedded: bool, default_editor, editor):
    mode = _BareInteractiveMode()
    mode._active_status_indicator = indicator
    mode._active_working_indicator_embedded = embedded
    mode._status_container = Container()
    mode._default_editor = default_editor
    mode.editor = editor
    mode._options = {"tuiMode": tui_mode}
    mode.ui = type(
        "_Ui",
        (),
        {"get_clear_on_shrink": staticmethod(lambda: True), "state_lock": threading.RLock()},
    )()
    mode._idle_status = Text("", 0, 0)
    return mode


@pytest.mark.tonio
@pytest.mark.parametrize("embed_working_status", [True, False])
async def test_routes_every_status_through_the_editor_opt_in(embed_working_status):
    await init_theme("dark")
    tui = SimpleNamespace(request_render=lambda force=False: None)
    editor = _StatusEditor(embed_working_status=embed_working_status)
    mode = _clear_status_context(
        tui_mode="regular",
        indicator=None,
        embedded=False,
        default_editor=_StatusEditor(embed_working_status=True),
        editor=editor,
    )
    # The retry countdown would expire on another task while the test disposes it.
    with manual_ui_timers():
        indicators = [
            WorkingStatusIndicator(tui, "Working"),
            CompactionStatusIndicator(tui, "manual"),
            CompactionStatusIndicator(tui, "threshold"),
            CompactionStatusIndicator(tui, "overflow"),
            BranchSummaryStatusIndicator(tui),
            RetryStatusIndicator(tui, 1, 3, 1000),
        ]
    try:
        for indicator in indicators:
            mode._show_status_indicator(indicator)
            assert mode._active_status_indicator is indicator
            assert mode._active_working_indicator_embedded is embed_working_status
            if embed_working_status:
                assert editor.indicators[-1] is indicator
                assert len(mode._status_container.children) == 0
            else:
                assert mode._status_container.children == [indicator]
    finally:
        for indicator in indicators:
            indicator.dispose()


@pytest.mark.parametrize("kind", ["working", "compaction", "branchSummary", "retry"])
def test_does_not_reserve_separate_status_height_for_an_embedded_indicator(kind):
    indicator = _DisposeRecorder(kind)
    editor = _StatusEditor(embed_working_status=True)
    mode = _clear_status_context(
        tui_mode="regular", indicator=indicator, embedded=True, default_editor=editor, editor=editor
    )

    mode._clear_status_indicator()

    assert indicator.calls == 1
    # pi asserts `toHaveBeenCalledWith(undefined)`: the editor is both the
    # default and the active one, so the border is cleared through each role.
    assert editor.indicators and all(cleared is None for cleared in editor.indicators)
    assert len(mode._status_container.children) == 0


@pytest.mark.parametrize(("tui_mode", "expected_children"), [("regular", 1), ("fullscreen", 0)])
def test_uses_the_standalone_row_for_a_custom_editor_that_has_not_opted_in(tui_mode, expected_children):
    default_editor = _StatusEditor(embed_working_status=True)
    custom_editor = _StatusEditor(embed_working_status=False)
    mode = _clear_status_context(
        tui_mode=tui_mode,
        indicator=_DisposeRecorder(),
        embedded=False,
        default_editor=default_editor,
        editor=custom_editor,
    )

    mode._clear_status_indicator()

    assert default_editor.indicators and all(cleared is None for cleared in default_editor.indicators)
    assert custom_editor.indicators == []
    assert len(mode._status_container.children) == expected_children


@pytest.mark.tonio
async def test_shows_the_configured_jump_to_bottom_shortcut_while_scrolled_up():
    await init_theme("dark")
    previous_keybindings = get_keybindings()
    set_keybindings(KeybindingsManager.in_memory({"tui.altScreen.bottom": "ctrl+j"}))
    terminal = RecordingTerminal(50, 4)
    ui = create_interactive_tui(
        tui_mode="fullscreen", show_hardware_cursor=False, log_directory="/tmp", terminal=terminal
    )
    ui.set_layout_root(
        ScrollView(Text("\n".join(f"line {index + 1}" for index in range(8)), 0, 0), {"follow": "end", "primary": True})
    )
    await ui.start()
    try:
        await terminal.wait_for_render()
        await terminal.send_input("\x1b[<64;1;1M")
        assert await terminal.until(lambda: "↓ Jump to latest message · Ctrl+J" in terminal.get_viewport()[3]), (
            terminal.get_viewport()
        )
    finally:
        await ui.stop()
        set_keybindings(previous_keybindings)


@pytest.mark.tonio
async def test_debug_run_as_work_a_key_waits_for_completes(monkeypatch, tmp_path):
    """pidrei-only regression (spec/ui-island.md, "When a key must wait for I/O"): `/debug` is work the
    next key waits for. Its tree render used to wait on the UI owner, which
    that very input job was parked on, so input froze for good."""
    await init_theme("dark")
    log_path = tmp_path / "debug.log"
    monkeypatch.setattr(interactive_mode, "get_debug_log_path", lambda: str(log_path))
    terminal = RecordingTerminal(40, 6)
    ui = create_interactive_tui(tui_mode="regular", show_hardware_cursor=False, log_directory="/tmp", terminal=terminal)
    appended: list = []
    context = SimpleNamespace(
        ui=ui,
        session=SimpleNamespace(messages=[]),
        _append_to_chat=lambda *components: appended.append(components),
    )

    class DebugKey:
        def render(self, _width):
            return ["debug key"]

        def invalidate(self):
            pass

        def handle_input(self, _data):
            ui.finish_before_next_input(tonio.spawn(InteractiveMode._handle_debug_command(context)))

    key = DebugKey()
    ui.add_child(key)
    ui.set_focus(key)
    await ui.start()
    handled = tonio.Event()

    async def press() -> None:
        await terminal.send_input("x")
        handled.set()

    tonio.spawn.without_tracking(press())
    await handled.wait(5)
    assert handled.is_set(), "input froze on /debug"
    await ui.stop()
    assert len(appended) == 1
    assert "debug key" in log_path.read_text()
