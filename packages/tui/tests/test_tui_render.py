"""Mirror of pi tui test/tui-render.test.ts.

Viewport expectations are right-stripped (see virtual_terminal.py). pi's
Termux height-change case is not mirrored: Android is not a pidrei platform.
"""

import os
import re
import threading
from contextlib import contextmanager

import pytest
import tonio.colored as tonio
from tonio.colored import fs

from pidrei_tui import tui as tui_module, tui_main_screen
from pidrei_tui.components.image import Image
from pidrei_tui.components.input import Input
from pidrei_tui.terminal_image import (
    delete_kitty_image,
    encode_kitty,
    get_max_kitty_image_rows,
    register_kitty_image_metadata,
    reset_capabilities_cache,
    set_capabilities,
    set_cell_dimensions,
)
from pidrei_tui.tui import CURSOR_MARKER, render_fake_cursor
from pidrei_tui.tui_main_screen import TuiMainScreen
from pidrei_tui.utils import slice_by_column

from .tui_helpers import env_var
from .virtual_terminal import LoggingVirtualTerminal, VirtualTerminal


class TestComponent:
    __test__ = False  # not a pytest class

    def __init__(self):
        self.lines = []

    def render(self, width):
        return self.lines

    def invalidate(self):
        pass


class InputComponent(TestComponent):
    __test__ = False

    def __init__(self):
        super().__init__()
        self.render_count = 0

    def render(self, width):
        self.render_count += 1
        return super().render(width)

    def handle_input(self, data):
        self.lines = [data]


# TUI render scheduling


# TUI debug logging


@pytest.mark.tonio
async def test_writes_redraw_logs_to_the_provided_directory(tmp_path):
    with env_var("PIDREI_TUI_DEBUG_REDRAW", "1"):
        terminal = VirtualTerminal(40, 10)
        tui = TuiMainScreen(terminal, None, str(tmp_path))
        component = TestComponent()
        tui.add_child(component)
        component.lines = ["test"]
        await tui.start()
        await terminal.wait_for_render()

        with open(os.path.join(str(tmp_path), "pidrei-tui-debug.log"), encoding="utf-8") as log_file:
            assert "fullRender: first render" in log_file.read()
        await tui.stop()


@pytest.mark.tonio
async def test_writes_the_crash_dump_to_the_os_temp_directory_instead_of_a_home_directory_default(tmp_path):
    # The TUI falls back to the OS temp directory when no log directory is
    # configured. pi points TMPDIR/TEMP/TMP at a fresh directory; pidrei resolves
    # the temp directory once at import, so the resolved fallback is swapped instead.
    crash_dir = str(tmp_path / "crash")
    os.makedirs(crash_dir)
    crash_log_path = os.path.join(crash_dir, "pidrei-tui-crash.log")
    previous_log_directory = tui_main_screen._DEFAULT_LOG_DIRECTORY
    tui_main_screen._DEFAULT_LOG_DIRECTORY = fs.Path(crash_dir)
    try:
        terminal = VirtualTerminal(40, 10)
        tui = TuiMainScreen(terminal)
        component = TestComponent()
        tui.add_child(component)
        component.lines = ["ok"]
        await tui.render_now()

        # Width overflow is detected in the differential render path
        component.lines = ["ok", "x" * 60]
        with pytest.raises(Exception, match=re.escape(crash_log_path)):
            await tui.render_now()
        with open(crash_log_path, encoding="utf-8") as crash_file:
            assert "Terminal width: 40" in crash_file.read()
    finally:
        tui_main_screen._DEFAULT_LOG_DIRECTORY = previous_log_directory


# #10585: a full or unwritable temp dir must not replace the width error. pi also asserts that the
# terminal is stopped once before the error propagates; pidrei's renderer never stops the terminal
# itself (the crash handler does), so that assertion has no counterpart. pi starts the TUI first;
# like the case above, the frame is rendered directly here.
@pytest.mark.tonio
async def test_reports_the_width_error_when_the_crash_dump_cannot_be_written(tmp_path):
    # A regular file where the log directory should be makes the dump fail to write.
    log_directory = tmp_path / "not-a-directory"
    await fs.Path(log_directory).write_text("")
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal, False, str(log_directory))
    component = TestComponent()
    tui.add_child(component)
    component.lines = ["ok"]
    await tui.render_now()

    component.lines = ["ok", "x" * 60]
    with pytest.raises(Exception) as raised:
        await tui.render_now()
    assert re.search(r"exceeds terminal width", str(raised.value))
    assert re.search(r"Could not write debug log to ", str(raised.value))


# TUI Kitty image cleanup (encode_kitty-based cases)


@pytest.mark.tonio
async def test_deletes_changed_image_ids_before_drawing_moved_placements():
    terminal = LoggingVirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)

    old_image = encode_kitty("AAAA", columns=2, rows=2, image_id=42, move_cursor=False)
    component.lines = ["top", old_image]
    await tui.start()
    await terminal.wait_for_render()
    terminal.clear_writes()

    new_image = encode_kitty("BBBB", columns=2, rows=1, image_id=42, move_cursor=False)
    component.lines = [new_image, ""]
    tui.request_render()
    await terminal.wait_for_render()

    writes = terminal.get_writes()
    delete_index = writes.find(delete_kitty_image(42))
    draw_index = writes.find(new_image)
    assert delete_index >= 0, "changed old image should be deleted"
    assert draw_index >= 0, "new image should be drawn"
    assert delete_index < draw_index, "old image must be deleted before the new placement is drawn"

    await tui.stop()


@pytest.mark.tonio
async def test_redraws_image_lines_when_an_earlier_reserved_image_row_changes():
    terminal = LoggingVirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)

    image = encode_kitty("AAAA", columns=2, rows=2, image_id=88, move_cursor=False)
    component.lines = ["", image]
    await tui.start()
    await terminal.wait_for_render()
    terminal.clear_writes()

    component.lines = ["covered", image]
    tui.request_render()
    await terminal.wait_for_render()

    writes = terminal.get_writes()
    delete_index = writes.find(delete_kitty_image(88))
    draw_index = writes.find(image)
    assert delete_index >= 0, "image should be deleted when a reserved row changes"
    assert draw_index >= 0, "unchanged image line should be redrawn after deleting the placement"
    assert delete_index < draw_index, "old placement must be deleted before the image line is redrawn"
    assert "\x1b[2J" not in writes, "reserved row changes should not force a full redraw"

    await tui.stop()


@pytest.mark.tonio
async def test_deletes_previously_rendered_image_ids_during_full_redraws():
    terminal = LoggingVirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)

    component.lines = [encode_kitty("AAAA", columns=2, rows=2, image_id=77, move_cursor=False)]
    await tui.start()
    await terminal.wait_for_render()
    terminal.clear_writes()

    component.lines = ["plain text"]
    tui.request_render(True)
    await terminal.wait_for_render()

    writes = terminal.get_writes()
    delete_index = writes.find(delete_kitty_image(77))
    clear_index = writes.find("\x1b[2J")
    assert delete_index >= 0, "previous image should be deleted during full redraw"
    assert clear_index >= 0, "full redraw should clear the screen"
    assert delete_index < clear_index, "old image should be deleted before the screen is cleared"

    await tui.stop()


# TUI resize handling


@pytest.mark.tonio
async def test_triggers_full_re_render_when_terminal_height_changes():
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)

    component.lines = ["Line 0", "Line 1", "Line 2"]
    await tui.start()
    await terminal.wait_for_render()

    initial_redraws = tui.full_redraws

    # Resize height
    terminal.resize(40, 15)
    await terminal.wait_for_render()

    # Should have triggered a full redraw
    assert tui.full_redraws > initial_redraws, "Height change should trigger full redraw"

    viewport = terminal.get_viewport()
    assert "Line 0" in viewport[0], "Content preserved after height change"

    await tui.stop()


@pytest.mark.tonio
async def test_triggers_full_re_render_when_terminal_width_changes():
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)

    component.lines = ["Line 0", "Line 1", "Line 2"]
    await tui.start()
    await terminal.wait_for_render()

    initial_redraws = tui.full_redraws

    # Resize width
    terminal.resize(60, 10)
    await terminal.wait_for_render()

    # Should have triggered a full redraw
    assert tui.full_redraws > initial_redraws, "Width change should trigger full redraw"

    await tui.stop()


# TUI content shrinkage


@pytest.mark.tonio
async def test_clears_empty_rows_when_content_shrinks_significantly():
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    tui.set_clear_on_shrink(True)  # Explicitly enable (may be disabled via env var)
    component = TestComponent()
    tui.add_child(component)

    # Start with many lines
    component.lines = ["Line 0", "Line 1", "Line 2", "Line 3", "Line 4", "Line 5"]
    await tui.start()
    await terminal.wait_for_render()

    initial_redraws = tui.full_redraws

    # Shrink to fewer lines
    component.lines = ["Line 0", "Line 1"]
    tui.request_render()
    await terminal.wait_for_render()

    # Should have triggered a full redraw to clear empty rows
    assert tui.full_redraws > initial_redraws, "Content shrinkage should trigger full redraw"

    viewport = terminal.get_viewport()
    assert "Line 0" in viewport[0], "First line preserved"
    assert "Line 1" in viewport[1], "Second line preserved"
    # Lines below should be empty (cleared)
    assert viewport[2].strip() == "", "Line 2 should be cleared"
    assert viewport[3].strip() == "", "Line 3 should be cleared"

    await tui.stop()


@pytest.mark.tonio
async def test_handles_shrink_to_single_line():
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    tui.set_clear_on_shrink(True)
    component = TestComponent()
    tui.add_child(component)

    component.lines = ["Line 0", "Line 1", "Line 2", "Line 3"]
    await tui.start()
    await terminal.wait_for_render()

    # Shrink to single line
    component.lines = ["Only line"]
    tui.request_render()
    await terminal.wait_for_render()

    viewport = terminal.get_viewport()
    assert "Only line" in viewport[0], "Single line rendered"
    assert viewport[1].strip() == "", "Line 1 should be cleared"

    await tui.stop()


@pytest.mark.tonio
async def test_handles_shrink_to_empty():
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    tui.set_clear_on_shrink(True)
    component = TestComponent()
    tui.add_child(component)

    component.lines = ["Line 0", "Line 1", "Line 2"]
    await tui.start()
    await terminal.wait_for_render()

    # Shrink to empty
    component.lines = []
    tui.request_render()
    await terminal.wait_for_render()

    viewport = terminal.get_viewport()
    # All lines should be empty
    assert viewport[0].strip() == "", "Line 0 should be cleared"
    assert viewport[1].strip() == "", "Line 1 should be cleared"

    await tui.stop()


# TUI differential rendering


@pytest.mark.tonio
async def test_tracks_cursor_correctly_when_content_shrinks_with_unchanged_remaining_lines():
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)

    # Initial render: 5 identical lines
    component.lines = ["Line 0", "Line 1", "Line 2", "Line 3", "Line 4"]
    await tui.start()
    await terminal.wait_for_render()

    # Shrink to 3 lines, all identical to before (no content changes in remaining lines)
    component.lines = ["Line 0", "Line 1", "Line 2"]
    tui.request_render()
    await terminal.wait_for_render()

    # cursor_row should be 2 (last line of new content)
    # Verify by doing another render with a change on line 1
    component.lines = ["Line 0", "CHANGED", "Line 2"]
    tui.request_render()
    await terminal.wait_for_render()

    viewport = terminal.get_viewport()
    # Line 1 should show "CHANGED", proving cursor tracking was correct
    assert "CHANGED" in viewport[1], f'Expected "CHANGED" on line 1, got: {viewport[1]}'

    await tui.stop()


@pytest.mark.tonio
async def test_renders_correctly_when_only_a_middle_line_changes_spinner_case():
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)

    # Initial render
    component.lines = ["Header", "Working...", "Footer"]
    await tui.start()
    await terminal.wait_for_render()

    # Simulate spinner animation - only middle line changes
    for frame in ["|", "/", "-", "\\"]:
        component.lines = ["Header", f"Working {frame}", "Footer"]
        tui.request_render()
        await terminal.wait_for_render()

        viewport = terminal.get_viewport()
        assert "Header" in viewport[0], f"Header preserved: {viewport[0]}"
        assert f"Working {frame}" in viewport[1], f"Spinner updated: {viewport[1]}"
        assert "Footer" in viewport[2], f"Footer preserved: {viewport[2]}"

    await tui.stop()


@pytest.mark.tonio
async def test_resets_styles_after_each_rendered_line():
    terminal = VirtualTerminal(20, 6)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)

    component.lines = ["\x1b[3mItalic", "Plain"]
    await tui.start()
    await terminal.wait_for_render()

    assert terminal.get_cell_italic(1, 0) == 0
    await tui.stop()


@pytest.mark.tonio
async def test_renders_correctly_when_first_line_changes_but_rest_stays_same():
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)

    component.lines = ["Line 0", "Line 1", "Line 2", "Line 3"]
    await tui.start()
    await terminal.wait_for_render()

    # Change only first line
    component.lines = ["CHANGED", "Line 1", "Line 2", "Line 3"]
    tui.request_render()
    await terminal.wait_for_render()

    viewport = terminal.get_viewport()
    assert "CHANGED" in viewport[0], f"First line changed: {viewport[0]}"
    assert "Line 1" in viewport[1], f"Line 1 preserved: {viewport[1]}"
    assert "Line 2" in viewport[2], f"Line 2 preserved: {viewport[2]}"
    assert "Line 3" in viewport[3], f"Line 3 preserved: {viewport[3]}"

    await tui.stop()


@pytest.mark.tonio
async def test_renders_correctly_when_last_line_changes_but_rest_stays_same():
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)

    component.lines = ["Line 0", "Line 1", "Line 2", "Line 3"]
    await tui.start()
    await terminal.wait_for_render()

    # Change only last line
    component.lines = ["Line 0", "Line 1", "Line 2", "CHANGED"]
    tui.request_render()
    await terminal.wait_for_render()

    viewport = terminal.get_viewport()
    assert "Line 0" in viewport[0], f"Line 0 preserved: {viewport[0]}"
    assert "Line 1" in viewport[1], f"Line 1 preserved: {viewport[1]}"
    assert "Line 2" in viewport[2], f"Line 2 preserved: {viewport[2]}"
    assert "CHANGED" in viewport[3], f"Last line changed: {viewport[3]}"

    await tui.stop()


@pytest.mark.tonio
async def test_renders_correctly_when_multiple_non_adjacent_lines_change():
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)

    component.lines = ["Line 0", "Line 1", "Line 2", "Line 3", "Line 4"]
    await tui.start()
    await terminal.wait_for_render()

    # Change lines 1 and 3, keep 0, 2, 4 the same. Frame-counted wait: the
    # settle-sleep default lost this race on a loaded macOS runner.
    frame = terminal.frames
    component.lines = ["Line 0", "CHANGED 1", "Line 2", "CHANGED 3", "Line 4"]
    tui.request_render()
    await terminal.wait_for_render(frame)

    viewport = terminal.get_viewport()
    assert "Line 0" in viewport[0], f"Line 0 preserved: {viewport[0]}"
    assert "CHANGED 1" in viewport[1], f"Line 1 changed: {viewport[1]}"
    assert "Line 2" in viewport[2], f"Line 2 preserved: {viewport[2]}"
    assert "CHANGED 3" in viewport[3], f"Line 3 changed: {viewport[3]}"
    assert "Line 4" in viewport[4], f"Line 4 preserved: {viewport[4]}"

    await tui.stop()


@pytest.mark.tonio
async def test_handles_transition_from_content_to_empty_and_back_to_content():
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)

    # Start with content
    component.lines = ["Line 0", "Line 1", "Line 2"]
    await tui.start()
    await terminal.wait_for_render()

    viewport = terminal.get_viewport()
    assert "Line 0" in viewport[0], "Initial content rendered"

    # Clear to empty
    component.lines = []
    tui.request_render()
    await terminal.wait_for_render()

    # Add content back - this should work correctly even after empty state
    component.lines = ["New Line 0", "New Line 1"]
    tui.request_render()
    await terminal.wait_for_render()

    viewport = terminal.get_viewport()
    assert "New Line 0" in viewport[0], f"New content rendered: {viewport[0]}"
    assert "New Line 1" in viewport[1], f"New content line 1: {viewport[1]}"

    await tui.stop()


@pytest.mark.tonio
async def test_full_re_renders_when_deleted_lines_move_the_viewport_upward():
    terminal = VirtualTerminal(20, 5)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)

    component.lines = [f"Line {i}" for i in range(12)]
    await tui.start()
    await terminal.wait_for_render()

    initial_redraws = tui.full_redraws

    component.lines = [f"Line {i}" for i in range(7)]
    tui.request_render()
    await terminal.wait_for_render()

    assert tui.full_redraws > initial_redraws, "Shrink should trigger a full redraw"
    assert terminal.get_viewport() == ["Line 2", "Line 3", "Line 4", "Line 5", "Line 6"]

    await tui.stop()


@pytest.mark.tonio
async def test_appends_after_a_shrink_without_another_full_redraw_once_the_viewport_is_reset():
    terminal = VirtualTerminal(20, 5)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)

    component.lines = [f"Line {i}" for i in range(8)]
    await tui.start()
    await terminal.wait_for_render()

    initial_redraws = tui.full_redraws

    component.lines = ["Line 0", "Line 1"]
    tui.request_render()
    await terminal.wait_for_render()

    assert tui.full_redraws > initial_redraws, "Shrink should reset the viewport with a full redraw"
    redraws_after_shrink = tui.full_redraws

    component.lines = ["Line 0", "Line 1", "Line 2"]
    tui.request_render()
    await terminal.wait_for_render()

    assert tui.full_redraws == redraws_after_shrink, "Append should stay on the differential path"
    assert terminal.get_viewport() == ["Line 0", "Line 1", "Line 2", "", ""]

    await tui.stop()


@pytest.mark.tonio
async def test_clears_stale_content_when_max_lines_rendered_was_inflated_by_a_transient_component():
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    chat = TestComponent()
    editor = TestComponent()
    tui.add_child(chat)
    tui.add_child(editor)

    long_chat = [f"Chat {i}" for i in range(15)]
    short_chat = [f"Chat {i}" for i in range(12)]
    editor_lines = ["Editor 0", "Editor 1", "Editor 2"]
    selector_lines = [f"Selector {i}" for i in range(8)]

    chat.lines = long_chat
    editor.lines = editor_lines
    await tui.start()
    await terminal.wait_for_render()

    editor.lines = selector_lines
    tui.request_render()
    await terminal.wait_for_render()

    editor.lines = editor_lines
    tui.request_render()
    await terminal.wait_for_render()

    redraws_before_switch = tui.full_redraws
    chat.lines = short_chat
    tui.request_render()
    await terminal.wait_for_render()

    assert tui.full_redraws > redraws_before_switch, "Branch switch should trigger a full redraw"

    viewport = terminal.get_viewport()
    for i in range(10):
        line = viewport[i]
        assert "Chat 12" not in line, f'Stale "Chat 12" at viewport row {i}'
        assert "Chat 13" not in line, f'Stale "Chat 13" at viewport row {i}'
        assert "Chat 14" not in line, f'Stale "Chat 14" at viewport row {i}'

    assert viewport == [
        "Chat 5",
        "Chat 6",
        "Chat 7",
        "Chat 8",
        "Chat 9",
        "Chat 10",
        "Chat 11",
        "Editor 0",
        "Editor 1",
        "Editor 2",
    ]

    await tui.stop()


# TUI Kitty image handling (Image-component cases, deferred from the renderer slice)


@contextmanager
def kitty_capabilities():
    set_capabilities({"images": "kitty", "trueColor": True, "hyperlinks": True})
    set_cell_dimensions({"widthPx": 10, "heightPx": 10})
    try:
        yield
    finally:
        reset_capabilities_cache()
        set_cell_dimensions({"widthPx": 9, "heightPx": 18})


@pytest.mark.tonio
async def test_clears_reserved_kitty_image_rows_before_drawing_appended_image_placements():
    with kitty_capabilities():
        terminal = LoggingVirtualTerminal(40, 10)
        tui = TuiMainScreen(terminal)
        component = TestComponent()
        tui.add_child(component)

        component.lines = ["before"]
        await tui.start()
        await terminal.wait_for_render()
        terminal.clear_writes()

        image = Image(
            tui,
            "AAAA",
            "image/png",
            {"fallbackColor": lambda value: value},
            {"maxWidthCells": 2},
            {"widthPx": 20, "heightPx": 20},
        )
        image_lines = image.render(40)
        image_sequence = image_lines[0]
        component.lines = ["before", *image_lines, "after"]
        tui.request_render()
        await terminal.wait_for_render()

        writes = terminal.get_writes()
        assert f"\x1b[2K\r\n\x1b[2K\x1b[1A{image_sequence}\x1b[1B" in writes, (
            "reserved rows should be cleared before the image placement is drawn"
        )
        assert f"{image_sequence}\r\n\x1b[2K" not in writes, (
            "reserved row clears must not run after the image placement is drawn"
        )

        await tui.stop()


@pytest.mark.tonio
async def test_falls_back_to_full_redraw_when_a_kitty_image_is_taller_than_the_screen():
    with kitty_capabilities():
        terminal = LoggingVirtualTerminal(40, 2)
        tui = TuiMainScreen(terminal)
        component = TestComponent()
        tui.add_child(component)

        component.lines = ["before"]
        await tui.start()
        await terminal.wait_for_render()
        redraws_before_image = tui.full_redraws
        terminal.clear_writes()

        image = Image(
            tui,
            "AAAA",
            "image/png",
            {"fallbackColor": lambda value: value},
            {"maxWidthCells": 3},
            {"widthPx": 30, "heightPx": 30},
        )
        component.lines = ["before", *image.render(40), "after"]
        tui.request_render()
        await terminal.wait_for_render()

        assert tui.full_redraws > redraws_before_image, "an image taller than the screen should force a full redraw"
        assert "\x1b[2J" in terminal.get_writes(), "fallback should clear and fully redraw"

        await tui.stop()


# #12548
@pytest.mark.tonio
async def test_appends_kitty_images_that_scroll_the_screen_without_a_full_redraw():
    with kitty_capabilities():
        terminal = LoggingVirtualTerminal(40, 5)
        tui = TuiMainScreen(terminal)
        component = TestComponent()
        tui.add_child(component)

        component.lines = ["l0", "l1", "l2", "l3", "l4"]
        await tui.start()
        await terminal.wait_for_render()
        redraws_before_image = tui.full_redraws
        terminal.clear_writes()

        image = Image(
            tui,
            "AAAA",
            "image/png",
            {"fallbackColor": lambda value: value},
            {"maxWidthCells": 3},
            {"widthPx": 30, "heightPx": 30},
        )
        image_lines = image.render(40)
        image_sequence = image_lines[0]
        component.lines = ["l0", "l1", "l2", "l3", "l4", *image_lines, "after"]
        tui.request_render()
        await terminal.wait_for_render()

        writes = terminal.get_writes()
        assert tui.full_redraws == redraws_before_image, "appended image should stay differential"
        assert "\x1b[2J" not in writes, "appended image must not clear the screen"
        assert "\x1b[3J" not in writes, "appended image must not clear the scrollback"
        assert f"\x1b[2K\r\n\x1b[2K\r\n\x1b[2K\x1b[2A{image_sequence}\x1b[2B" in writes, (
            "reserved rows should scroll into view before the image placement is drawn"
        )

        viewport = terminal.get_viewport()
        assert viewport[0].strip() == "l4"
        assert viewport[4].strip() == "after"

        component.lines = [*component.lines, "more"]
        tui.request_render()
        await terminal.wait_for_render()
        assert tui.full_redraws == redraws_before_image, "later output should stay differential"
        assert terminal.get_viewport()[4].strip() == "more"

        await tui.stop()


@pytest.mark.tonio
async def test_reserves_kitty_image_rows_before_drawing_during_full_redraws():
    with kitty_capabilities():
        terminal = LoggingVirtualTerminal(40, 5)
        tui = TuiMainScreen(terminal)
        component = TestComponent()
        tui.add_child(component)

        component.lines = ["l0", "l1", "l2", "l3", "l4"]
        await tui.start()
        await terminal.wait_for_render()
        redraws_before_image = tui.full_redraws
        terminal.clear_writes()

        image = Image(
            tui,
            "AAAA",
            "image/png",
            {"fallbackColor": lambda value: value},
            {"maxWidthCells": 3},
            {"widthPx": 30, "heightPx": 30},
        )
        image_lines = image.render(40)
        image_sequence = image_lines[0]
        component.lines = ["l0", "l1", "l2", "l3", "l4", *image_lines, "after"]
        tui.request_render(True)
        await terminal.wait_for_render()

        writes = terminal.get_writes()
        assert tui.full_redraws > redraws_before_image, "forced render should be a full redraw"
        assert f"\r\n\r\n\x1b[2A{image_sequence}\x1b[2B" in writes, (
            "full redraw should reserve visible image rows before drawing the placement"
        )
        assert f"{image_sequence}\r\n\x1b[0m" not in writes, (
            "full redraw must not write reserved padding rows after drawing the placement"
        )

        await tui.stop()


@pytest.mark.tonio
async def test_does_not_use_cursor_up_placement_for_kitty_images_taller_than_the_viewport():
    with kitty_capabilities():
        terminal = LoggingVirtualTerminal(40, 5)
        tui = TuiMainScreen(terminal)
        component = TestComponent()
        tui.add_child(component)

        component.lines = ["before"]
        await tui.start()
        await terminal.wait_for_render()
        terminal.clear_writes()

        image = Image(
            tui,
            "AAAA",
            "image/png",
            {"fallbackColor": lambda value: value},
            {"maxWidthCells": 6},
            {"widthPx": 60, "heightPx": 60},
        )
        image_lines = image.render(40)
        image_sequence = image_lines[0]
        assert len(image_lines) > terminal.rows, "test image should exceed the viewport height"

        component.lines = ["before", *image_lines, "after"]
        tui.request_render(True)
        await terminal.wait_for_render()

        writes = terminal.get_writes()
        assert image_sequence in writes, "image placement should be drawn"
        assert f"\x1b[{len(image_lines) - 1}A{image_sequence}" not in writes, (
            "taller-than-viewport images must keep the #4461 first-row placement path"
        )

        await tui.stop()


# single-writer discipline: the render loop is the only task writing terminal
# bytes while it runs (PLAN "cursor writes through the render loop")


class CursorCallCountingTerminal(LoggingVirtualTerminal):
    """Counts the sync cursor methods, which bypass the render loop's writes."""

    def __init__(self, columns: int = 80, rows: int = 24) -> None:
        super().__init__(columns, rows)
        self.sync_cursor_calls = 0

    def hide_cursor(self) -> None:
        self.sync_cursor_calls += 1
        super().hide_cursor()

    def show_cursor(self) -> None:
        self.sync_cursor_calls += 1
        super().show_cursor()


@pytest.mark.tonio
async def test_overlay_and_cursor_changes_write_cursor_state_only_from_the_render_loop():
    """pi hides the cursor synchronously from showOverlay/hideOverlay/
    setShowHardwareCursor. Tasks run on several OS threads here, so those
    bytes could land inside a frame; the cursor state is instead carried by
    every frame's tail, written by the render loop alone."""
    terminal = CursorCallCountingTerminal(40, 10)
    tui = TuiMainScreen(terminal, show_hardware_cursor=True)
    component = TestComponent()
    component.lines = ["content"]
    tui.add_child(component)
    await tui.start()
    await terminal.wait_for_render()
    # start() hides the cursor before the loop exists; only what follows counts.
    terminal.sync_cursor_calls = 0

    overlay = TestComponent()
    overlay.lines = ["overlay"]
    since = terminal.frames
    handle = tui.show_overlay(overlay, {"width": 10})
    await terminal.wait_for_render(since, timeout=1.0)
    assert terminal.get_writes().endswith("\x1b[?25l"), "frame tail must carry the cursor state"

    since = terminal.frames
    handle.hide()
    await terminal.wait_for_render(since, timeout=1.0)

    since = terminal.frames
    tui.set_show_hardware_cursor(False)
    tui.request_render(True)  # unchanged content renders as a cursor-only write, not a frame
    await terminal.wait_for_render(since, timeout=1.0)
    assert terminal.get_writes().endswith("\x1b[?25l")

    assert terminal.sync_cursor_calls == 0, "no task other than the render loop may write cursor bytes"
    await tui.stop()


# The island: mutation and the frame's tree walk run under the UI state lock


@pytest.mark.tonio
async def test_applied_mutation_lands_before_the_frame_it_requests():
    """The island's replacement for the old `post_before_render` hook: a
    mutation applied under the UI state lock (`apply`) runs before the frame
    its `request_render()` schedules, never in between that frame's
    component renders — the frame's tree walk holds the same lock."""
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = InputComponent()
    component.lines = ["before"]
    tui.add_child(component)
    await tui.start()
    await terminal.wait_for_render()

    since = terminal.frames
    render_count = component.render_count

    def mutate() -> None:
        assert component.render_count == render_count
        component.lines = ["after"]
        tui.request_render()

    tui.apply(mutate)
    await terminal.wait_for_render(since, timeout=1.0)

    assert component.render_count > render_count
    assert component.lines == ["after"]
    assert any("after" in line for line in terminal.get_viewport())
    await tui.stop()


@pytest.mark.tonio
async def test_renders_requested_from_other_tasks_and_input_both_draw():
    """Renders requested from arbitrary coroutines and input through the
    terminal both reach the render loop — frames and key effects keep
    flowing."""
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = InputComponent()
    component.lines = ["initial"]
    tui.add_child(component)
    tui.set_focus(component)
    await tui.start()
    await terminal.wait_for_render()

    since = terminal.frames

    async def request_from_elsewhere() -> None:
        tui.request_render(True)

    async with tonio.scope() as scope:
        scope.spawn(request_from_elsewhere())
    await terminal.wait_for_render(since, timeout=1.0)
    assert terminal.frames > since

    since = terminal.frames
    await terminal.send_input("typed")
    await terminal.wait_for_render(since, timeout=1.0)
    assert component.lines == ["typed"]
    await tui.stop()


@pytest.mark.tonio
async def test_next_key_waits_for_work_a_key_registered_and_its_error_takes_the_input_error_path():
    """pidrei-only: a synchronous key handler spawns the I/O pi does
    synchronously and registers it with `finish_before_next_input`; the next
    key is handled only once that work has finished, and the work's error
    reaches the installed error handler."""
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    handled: list[str] = []
    errors: list[BaseException] = []
    reported = tonio.Event()

    async def on_error(error: BaseException) -> None:
        errors.append(error)
        reported.set()

    async def persist() -> None:
        await tonio.yield_now()
        handled.append("persisted")
        raise RuntimeError("write failed")

    class Sink:
        def render(self, width):
            return []

        def invalidate(self):
            pass

        def handle_input(self, data):
            handled.append(data)
            if data == "a":
                tui.finish_before_next_input(tonio.spawn(persist()))

    sink = Sink()
    tui.add_child(sink)
    tui.set_focus(sink)
    tui.set_render_error_handler(on_error)
    await tui.start()

    await terminal.send_input("a")
    await terminal.send_input("b")

    assert handled == ["a", "persisted", "b"]
    await reported.wait(5)
    assert [str(error) for error in errors] == ["write failed"]
    await tui.stop()


@pytest.mark.tonio
async def test_finish_before_next_input_is_refused_outside_input_handling():
    """pidrei-only (spec/ui-island.md, "When a key must wait for I/O"): a completion registered outside
    input handling would be awaited by an unrelated key, or never."""
    tui = TuiMainScreen(VirtualTerminal(40, 10))

    with pytest.raises(RuntimeError, match="outside input handling"):
        tui.finish_before_next_input(object())


@pytest.mark.tonio
async def test_apply_refuses_what_would_await_under_the_lock():
    """pidrei-only: `apply` runs a synchronous change under the UI state lock,
    so a coroutine function, or a callable returning a coroutine, is refused
    (and the coroutine closed, not left unawaited)."""
    tui = TuiMainScreen(VirtualTerminal(40, 10))
    created: list = []

    async def change() -> None:
        pass

    def returns_coroutine():
        coroutine = change()
        created.append(coroutine)
        return coroutine

    with pytest.raises(TypeError):
        tui.apply(change)
    with pytest.raises(TypeError):
        tui.apply(returns_coroutine)
    assert created[0].cr_frame is None  # closed
    assert tui.apply(lambda: "result") == "result"


def _held(lock) -> bool:
    """Whether `lock` is held: a probe thread cannot take it without waiting."""
    taken: list[bool] = []

    def probe() -> None:
        acquired = lock.acquire(blocking=False)
        if acquired:
            lock.release()
        taken.append(acquired)

    thread = threading.Thread(target=probe)
    thread.start()
    thread.join()
    return not taken[0]


class _LockProbe:
    """A focusable component recording whether the UI state lock is held
    while the TUI renders it and hands it input."""

    def __init__(self) -> None:
        self.tui = None
        self.held_in_render: list[bool] = []
        self.held_in_input: list[bool] = []

    def render(self, width):
        self.held_in_render.append(_held(self.tui.state_lock))
        return ["probe"]

    def invalidate(self):
        pass

    def handle_input(self, data):
        self.held_in_input.append(_held(self.tui.state_lock))


async def _started_probe_tui():
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    probe = _LockProbe()
    probe.tui = tui
    tui.add_child(probe)
    tui.set_focus(probe)
    await tui.start()
    await terminal.wait_for_render()
    return terminal, tui, probe


@pytest.mark.tonio
async def test_tree_walk_input_and_apply_hold_the_ui_state_lock():
    """pidrei-only (spec/ui-island.md, "The guards"): the tree walk, input handling and
    `apply` each hold the UI state lock."""
    terminal, tui, probe = await _started_probe_tui()
    assert not _held(tui.state_lock)
    assert probe.held_in_render and all(probe.held_in_render)

    await terminal.send_input("x")
    assert probe.held_in_input == [True]

    assert tui.apply(lambda: _held(tui.state_lock)) is True
    await tui.stop()


@pytest.mark.tonio
async def test_color_scheme_listeners_run_without_the_ui_state_lock():
    """pidrei-only: the listeners can load a theme from disk, so the
    terminal-event loop awaits them without the UI state lock."""
    terminal, tui, _probe = await _started_probe_tui()
    held_in_listener: list[bool] = []
    notified = tonio.Event()

    async def listener(scheme: str) -> None:
        held_in_listener.append(_held(tui.state_lock))
        notified.set()

    tui.on_terminal_color_scheme_change(listener)
    await terminal.send_input("\x1b[?997;2n")
    await notified.wait(5)
    assert held_in_listener == [False]
    await tui.stop()


@pytest.mark.tonio
async def test_render_error_is_handed_to_the_installed_handler():
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)
    await tui.start()
    await terminal.wait_for_render()

    failed = tonio.Event()
    seen: list = []

    async def on_error(error) -> None:
        seen.append(error)
        failed.set()

    tui.set_render_error_handler(on_error)

    def broken_render(_width):
        raise RuntimeError("torn cache")

    component.render = broken_render
    tui.request_render()
    await failed.wait(1.0)

    assert failed.is_set()
    assert isinstance(seen[0], RuntimeError)
    await tui.stop()


class _RequestsWhileRendered(InputComponent):
    """Makes `requests` render requests from inside its next render: the
    render loop is mid-frame then, past its receive."""

    __test__ = False

    def __init__(self, tui) -> None:
        super().__init__()
        self._tui = tui
        self.requests: list[bool] = []

    def render(self, width):
        requests, self.requests = self.requests, []
        for force in requests:
            self._tui.request_render(force)
        return super().render(width)


@pytest.mark.tonio
async def test_a_forced_request_that_finds_one_pending_still_repaints_everything():
    """pidrei-only (spec/ui-island.md, "Rendering"): `force` rides in the pending
    request, so a forced request whose send finds the channel full is not
    lost (the Ctrl+Z resume: `start()`'s request, then `request_render(True)`)."""
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = _RequestsWhileRendered(tui)
    component.lines = ["content"]
    tui.add_child(component)
    await tui.start()
    await terminal.wait_for_render()
    full_redraws = tui.full_redraws

    # The first fills the channel, the forced one finds it full.
    component.requests = [False, True]
    tui.request_render()
    await terminal.wait_for_render()
    # That settle covered only this request; the component's in-render
    # requests came later and get their own frame.
    await terminal.settle()

    assert tui.full_redraws == full_redraws + 1
    await tui.stop()


@pytest.mark.tonio
async def test_requests_made_during_a_frame_queue_exactly_one_more_frame():
    """pidrei-only (spec/ui-island.md, "Rendering"): the loop receives before it walks
    the tree, so changes after the receive get one more frame, and
    duplicate requests collapse into it."""
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = _RequestsWhileRendered(tui)
    component.lines = ["content"]
    tui.add_child(component)
    await tui.start()
    await terminal.wait_for_render()
    renders = component.render_count

    component.requests = [False, False, False]
    tui.request_render()
    await terminal.wait_for_render()
    # That settle covered only this request; the component's in-render
    # requests came later and get their own frame.
    await terminal.settle()

    assert component.render_count == renders + 2
    await tui.stop()


@pytest.mark.tonio
async def test_a_frame_holds_the_ui_state_lock_for_the_tree_walk_only():
    """pidrei-only (spec/ui-island.md, "Rendering"): the diff and the output run under
    the render lock only."""
    terminal = VirtualTerminal(40, 10)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    component.lines = ["content"]
    tui.add_child(component)
    held: list[tuple[str, bool]] = []
    compose_frame, write_frame = tui._compose_frame, tui._write_frame

    def recorded_compose(content_changed):
        held.append(("walk", _held(tui.state_lock)))
        return compose_frame(content_changed)

    def recorded_write(frame):
        held.append(("diff", _held(tui.state_lock)))
        write_frame(frame)

    tui._compose_frame = recorded_compose
    tui._write_frame = recorded_write
    await tui.start()
    await terminal.wait_for_render()

    assert held and held[:2] == [("walk", True), ("diff", False)]
    await tui.stop()


@pytest.mark.tonio
async def test_next_frame_is_computed_while_the_previous_one_is_still_on_the_wire():
    # A slow terminal (SSH) must pace the loop, not serialize compute behind
    # flush: the frame after a blocked write is rendered before that write
    # completes, and no more than that (one-slot pipeline).
    terminal = VirtualTerminal(40, 10)
    release = tonio.Event()
    blocked = tonio.Event()
    slow_writes: list[str] = []
    original_write = terminal.write

    async def slow_write(data: str) -> None:
        if slow_writes or release.is_set():
            await original_write(data)
            return
        slow_writes.append(data)
        blocked.set()
        await release.wait(None)
        await original_write(data)

    tui = TuiMainScreen(terminal)
    component = InputComponent()
    component.lines = ["one"]
    tui.add_child(component)
    await tui.start()
    await terminal.wait_for_render()

    terminal.write = slow_write
    seen: dict[str, tonio.Event] = {"two": tonio.Event(), "three": tonio.Event()}
    original_render = component.render

    def render(width):
        lines = original_render(width)
        if lines and lines[0] in seen:
            seen[lines[0]].set()
        return lines

    component.render = render
    component.lines = ["two"]
    tui.request_render()
    await blocked.wait(1.0)
    assert blocked.is_set()
    await seen["two"].wait(1.0)
    # The frame holding "two" is stuck in the writer; a further frame must
    # still be computed while it waits.
    component.lines = ["three"]
    tui.request_render()
    await seen["three"].wait(1.0)
    assert seen["three"].is_set()
    assert not release.is_set()

    release.set()
    await tui.stop()
    assert any("three" in line for line in terminal.get_viewport())


# TUI bounded render output (pi's BoundedTerminalWriter; enforced at the
# island's write seam — see MAX_RENDER_WRITE_CHARS in tui.py)


class _BoundedWriteTerminal(VirtualTerminal):
    """Record-only terminal for the megabyte renders (pi's BoundedWriteTerminal):
    feeding 1.2M-char kitty payloads through pyte would dominate the suite."""

    def __init__(self, columns: int = 80, rows: int = 24) -> None:
        super().__init__(columns, rows)
        self._writes: list[str] = []

    async def write(self, data: str) -> None:
        self._writes.append(data)
        if "\x1b[?2026h" in data:
            self._frames += 1
        self._notify_waiters()  # what `wait_for_render` waits on

    def get_writes(self) -> str:
        return "".join(self._writes)

    def clear_writes(self) -> None:
        self._writes = []


@pytest.mark.tonio
async def test_does_not_write_duplicate_cursor_markers_to_the_terminal():
    terminal = _BoundedWriteTerminal(80, 24)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    # Regression for #9257: terminals may render the payload of a leaked APC marker.
    component.lines = [f"\x1b[31m界🙂\x1b[0m{CURSOR_MARKER} world{CURSOR_MARKER}"]
    tui.add_child(component)

    await tui.render_now()

    output = terminal.get_writes()
    assert "\x1b[31m界🙂\x1b[0m world" in output, "visible styled text should be preserved"
    assert CURSOR_MARKER not in output, "internal cursor markers must not reach the terminal"
    assert "\x1b[5G" in output, "the first marker should keep the cursor at visible column 4"


@pytest.mark.tonio
async def test_does_not_write_cursor_markers_from_other_visible_or_scrollback_lines():
    terminal = _BoundedWriteTerminal(80, 2)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    # Regression for #9257: cursor extraction must not leave markers on other rendered lines.
    component.lines = [f"offscreen{CURSOR_MARKER}", f"a{CURSOR_MARKER}", f"visible-b{CURSOR_MARKER}"]
    tui.add_child(component)

    await tui.render_now()

    output = terminal.get_writes()
    assert "offscreen" in output, "full renders should preserve scrollback content"
    assert "a" in output, "full renders should preserve other visible lines"
    assert CURSOR_MARKER not in output, "internal cursor markers must not reach the terminal"
    assert "\x1b[10G" in output, "the bottom visible marker should determine the cursor column"


@pytest.mark.tonio
async def test_splits_a_large_full_render_without_changing_its_output():
    terminal = _BoundedWriteTerminal(80, 24)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    kitty_line = "\x1b_Ga=T,f=100;" + "A" * 1_200_000 + "\x1b\\"
    component.lines = [kitty_line, kitty_line]
    tui.add_child(component)

    await tui.start()
    await terminal.wait_for_render()
    await tui.stop()

    writes = terminal._writes
    assert len(writes) > 2, "large output should be split across terminal writes"
    assert all(len(write) <= tui_module.MAX_RENDER_WRITE_CHARS for write in writes), (
        "each terminal write should stay below the configured limit"
    )
    # Chunking must preserve the synchronized render output.
    output = terminal.get_writes()
    assert f"\x1b[?2026h{kitty_line}\r\n{kitty_line}\x1b[?2026l" in output


@pytest.mark.tonio
async def test_splits_large_differential_updates_without_a_full_redraw():
    terminal = _BoundedWriteTerminal(80, 24)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)
    component.lines = ["before"]
    await tui.start()
    await terminal.wait_for_render()
    terminal.clear_writes()

    kitty_line = "\x1b_Ga=T,f=100;" + "A" * 1_200_000 + "\x1b\\"
    component.lines = ["before", kitty_line, kitty_line]
    since = terminal.frames
    tui.request_render()
    await terminal.wait_for_render(since)
    await tui.stop()

    writes = terminal._writes
    assert len(writes) > 2, "large output should be split across terminal writes"
    assert all(len(write) <= tui_module.MAX_RENDER_WRITE_CHARS for write in writes)
    output = terminal.get_writes()
    assert output.startswith("\x1b[?2026h")
    assert "\x1b[?2026l" in output
    assert "\x1b[2J" not in output, "the update should stay on the differential render path"


# TUI OSC 133 markers


@pytest.mark.tonio
async def test_does_not_write_osc_133_prompt_markers_to_the_terminal():
    # Terminals read 133;A as a new shell prompt and drop the OSC 7501 program status.
    terminal = _BoundedWriteTerminal(80, 24)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)
    component.lines = ["\x1b]133;A\x07prompt", "\x1b]133;B\x07\x1b]133;C\x07output"]
    await tui.start()
    await terminal.wait_for_render()
    component.lines = [*component.lines, "\x1b]133;A\x1b\\reply", "\x1b]133;B\x1b\\\x1b]133;C\x1b\\done"]
    since = terminal.frames
    tui.request_render()
    await terminal.wait_for_render(since)
    await tui.stop()

    output = terminal.get_writes()
    assert "\x1b]133;" not in output, "regular mode must not emit OSC 133 markers"
    for text in ["prompt", "output", "reply", "done"]:
        assert text in output


class CountingTuiMainScreen(TuiMainScreen):
    """Counts the lines made ready for the terminal per frame."""

    def __init__(self, terminal) -> None:
        super().__init__(terminal)
        self.prepared_lines = 0

    def _prepare_text_line(self, line: str) -> str:
        self.prepared_lines += 1
        return super()._prepare_text_line(line)


class _RegistersTallImage:
    """Rendering it registers an image as tall as `rows`."""

    def __init__(self, rows: int) -> None:
        self._rows = rows

    def render(self, width):
        register_kitty_image_metadata({"imageId": 94, "columns": 2, "rows": self._rows, "widthPx": 20, "heightPx": 20})
        return ["OVERLAY"]

    def invalidate(self):
        pass


# TUI line reuse
# #6665: a frame must not process every transcript line again.


@pytest.mark.tonio
async def test_prepares_only_changed_rows_and_the_bottom_screen():
    terminal = LoggingVirtualTerminal(20, 5)
    tui = CountingTuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)
    component.lines = [f"Line {i}" for i in range(30)]
    await tui.start()
    await terminal.wait_for_render()

    tui.prepared_lines = 0
    component.lines = [*component.lines[:29], "Status"]
    tui.request_render()
    await terminal.wait_for_render()
    assert tui.prepared_lines == 5
    assert terminal.get_viewport() == ["Line 25", "Line 26", "Line 27", "Line 28", "Status"]

    # A changed line above the screen is prepared again and redrawn.
    tui.prepared_lines = 0
    terminal.clear_writes()
    component.lines = ["Changed 0", *component.lines[1:]]
    tui.request_render()
    await terminal.wait_for_render()
    assert tui.prepared_lines == 6
    assert "Changed 0" in terminal.get_writes()

    await tui.stop()


@pytest.mark.tonio
async def test_clears_a_removed_trailing_empty_line_and_appends_after_it():
    terminal = LoggingVirtualTerminal(20, 5)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)
    component.lines = ["top", "a", ""]
    await tui.start()
    await terminal.wait_for_render()

    # The removed row stores "" (lines are kept without their reset), so it must still count as changed.
    terminal.clear_writes()
    component.lines = ["top", "a"]
    tui.request_render()
    await terminal.wait_for_render()
    assert "\x1b[2K" in terminal.get_writes(), "the removed row is cleared"
    component.lines = ["top", "a", "b"]
    tui.request_render()
    await terminal.wait_for_render()
    assert terminal.get_viewport() == ["top", "a", "b", "", ""]

    await tui.stop()


@pytest.mark.tonio
async def test_resolves_fake_cursors_above_the_screen_again_when_the_hardware_cursor_setting_changes():
    terminal = LoggingVirtualTerminal(20, 5)
    tui = TuiMainScreen(terminal)
    input_component = Input()
    input_component.set_value("abc")
    input_component.handle_input("\x01")  # Ctrl+A: the cursor on "a"
    filler = TestComponent()
    filler.lines = [f"Line {i}" for i in range(10)]
    tui.add_child(input_component)
    tui.add_child(filler)
    tui.set_focus(input_component)
    await tui.start()
    await terminal.wait_for_render()
    tui.request_render()
    await terminal.wait_for_render()

    terminal.clear_writes()
    tui.set_show_hardware_cursor(True)
    await terminal.wait_for_render()
    assert "> abc" in terminal.get_writes(), "the input row is drawn again without its fake cursor"
    assert "\x1b[7m" not in terminal.get_writes()

    await tui.stop()


@pytest.mark.tonio
async def test_restores_the_rows_an_overlay_covered_once_it_closes():
    terminal = VirtualTerminal(20, 5)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)
    component.lines = [f"Line {i}" for i in range(30)]
    await tui.start()
    await terminal.wait_for_render()

    overlay = TestComponent()
    overlay.lines = ["OVERLAY"]
    handle = tui.show_overlay(overlay, {"width": 10, "anchor": "top-left"})
    await terminal.wait_for_render()
    assert terminal.get_viewport()[0].startswith("OVERLAY")

    handle.hide()
    await terminal.wait_for_render()
    assert terminal.get_viewport() == ["Line 25", "Line 26", "Line 27", "Line 28", "Line 29"]

    await tui.stop()


@pytest.mark.tonio
async def test_draws_an_image_above_the_screen_again_after_an_overlay_that_registered_a_taller_image_hid_it():
    terminal = LoggingVirtualTerminal(40, 5)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)
    # The image starts above the screen and reaches its first row. Its rows are not registered yet, so the
    # tallest registered image does not yet cover the distance from its line to the screen.
    reach = get_max_kitty_image_rows() + 3
    image = encode_kitty("AAAA", columns=2, rows=reach, image_id=93, move_cursor=False)
    filler = [f"Line {i}" for i in range(30)]
    image_row = len(filler) - 5 - (reach - 1)
    component.lines = [*filler[:image_row], image, *filler[image_row + 1 :]]
    await tui.start()
    await terminal.wait_for_render()

    # Rendering the overlay registers an image as tall as the reach, so the overlay hides the image.
    handle = tui.show_overlay(_RegistersTallImage(reach), {"width": 10, "anchor": "top-left"})
    await terminal.wait_for_render()

    terminal.clear_writes()
    handle.hide()
    await terminal.wait_for_render()
    assert image in terminal.get_writes(), "the image line is drawn again once the overlay closes"

    await tui.stop()


@pytest.mark.tonio
async def test_redraws_former_image_rows_after_restoring_render_state_also_when_they_became_empty():
    terminal = LoggingVirtualTerminal(40, 5)
    first = TuiMainScreen(terminal)
    component = TestComponent()
    first.add_child(component)
    component.lines = ["top", encode_kitty("AAAA", columns=2, rows=1, image_id=95, move_cursor=False)]
    await first.start()
    await terminal.wait_for_render()
    state = first.capture_render_state()
    await first.stop({"preserveScreen": True})

    second = TuiMainScreen(terminal)
    second.add_child(component)
    second.restore_render_state(state)
    component.lines = ["top", ""]
    terminal.clear_writes()
    await second.start()
    await terminal.wait_for_render()
    assert "\x1b[2K" in terminal.get_writes(), "the former image row is cleared"

    await second.stop()


@pytest.mark.tonio
async def test_deletes_images_of_reused_rows_above_the_screen_during_full_redraws():
    terminal = LoggingVirtualTerminal(40, 5)
    tui = TuiMainScreen(terminal)
    component = TestComponent()
    tui.add_child(component)
    image = encode_kitty("AAAA", columns=2, rows=1, image_id=91, move_cursor=False)
    lines = [image, *[f"Line {i}" for i in range(10)]]
    component.lines = lines
    await tui.start()
    await terminal.wait_for_render()
    component.lines = [*lines[:10], "Status"]
    tui.request_render()
    await terminal.wait_for_render()

    terminal.clear_writes()
    terminal.resize(50, 5)
    await terminal.wait_for_render()
    assert delete_kitty_image(91) in terminal.get_writes()

    await tui.stop()


# TUI fake cursor

_CURSOR_VISIBILITY_TAIL = re.compile(r"\x1b\[\?25[hl]$")


def _without_cursor_visibility(writes: str) -> str:
    """pi shows or hides the cursor in a separate terminal call its test terminal does not log;
    here that sequence ends the positioning write (`_position_hardware_cursor`)."""
    return _CURSOR_VISIBILITY_TAIL.sub("", writes)


@pytest.mark.tonio
async def test_draws_the_focused_fake_cursor_in_reverse_video_and_omits_it_when_the_hardware_cursor_is_shown():
    terminal = LoggingVirtualTerminal(20, 5)
    tui = TuiMainScreen(terminal)
    input_component = Input()
    input_component.set_value("abc")
    input_component.handle_input("\x01")  # Ctrl+A: the cursor on "a"
    tui.add_child(input_component)
    tui.set_focus(input_component)
    await tui.start()
    await terminal.wait_for_render()
    assert "> \x1b[7ma\x1b[27mbc" in terminal.get_writes()

    terminal.clear_writes()
    since = terminal.frames
    tui.set_show_hardware_cursor(True)
    await terminal.wait_for_render(since)
    assert "\x1b[7m" not in terminal.get_writes()
    assert "\x1b_pidrei:" not in terminal.get_writes()

    await tui.stop()


@pytest.mark.tonio
async def test_keeps_the_fake_cursor_of_an_unfocused_input_when_the_hardware_cursor_is_shown():
    terminal = LoggingVirtualTerminal(20, 5)
    tui = TuiMainScreen(terminal, True)
    input_component = Input()
    input_component.set_value("abc")
    input_component.handle_input("\x01")  # Ctrl+A: the cursor on "a"
    tui.add_child(input_component)
    await tui.start()
    await terminal.wait_for_render()
    assert "> \x1b[7ma\x1b[27mbc" in terminal.get_writes()
    await tui.stop()


@pytest.mark.tonio
async def test_omits_the_focused_fake_cursor_when_truncation_dropped_its_end_marker():
    terminal = LoggingVirtualTerminal(20, 5)
    tui = TuiMainScreen(terminal, True)
    base = TestComponent()
    base.lines = [slice_by_column(f"ab{CURSOR_MARKER}{render_fake_cursor('c')}def", 0, 3, True)]
    tui.add_child(base)
    await tui.start()
    await terminal.wait_for_render()
    assert "\x1b[7m" not in terminal.get_writes()
    assert _without_cursor_visibility(terminal.get_writes()).endswith("\x1b[3G")
    await tui.stop()


@pytest.mark.tonio
@pytest.mark.parametrize("show_hardware_cursor", [False, True])
async def test_keeps_the_cursor_when_an_overlay_ends_directly_left_of_it(show_hardware_cursor):
    terminal = LoggingVirtualTerminal(20, 5)
    tui = TuiMainScreen(terminal, show_hardware_cursor)
    base = TestComponent()
    base.lines = [f"abc{CURSOR_MARKER}{render_fake_cursor('d')}ef"]
    tui.add_child(base)
    overlay = TestComponent()
    overlay.lines = ["XXX"]
    tui.show_overlay(overlay, {"row": 0, "col": 0, "width": 3})
    await tui.start()
    await terminal.wait_for_render()

    writes = terminal.get_writes()
    assert "XXX" in writes
    assert ("\x1b[7md" in writes) is (not show_hardware_cursor)
    # The hardware cursor is positioned at column 4 in both modes
    assert _without_cursor_visibility(writes).endswith("\x1b[4G")
    await tui.stop()
