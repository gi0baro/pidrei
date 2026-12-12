"""Mirror of pi tui src/tui-main-screen.ts.

The differential renderer for the terminal's main screen and scrollback: it
diffs frame against frame, moves the cursor to the first changed row, and
repaints only what changed. ``tui_alt_screen`` is the other renderer; the
machinery both share lives in ``tui``.

Port deviations: the exit sequence is async (the terminal driver is); pi's
``doRender`` is split in two (spec/ui-island.md, "Rendering"): ``_compose_frame``
walks the tree under the UI state lock and ``_write_frame`` diffs and emits
under the render lock only. pi's ``prepareFrame()`` is the compose half and
``commitFrame()`` the write half's; the compose half reads the previous
frame's rows, which both halves touch under the render lock only. pi's
``setShowHardwareCursor()`` override (drop row reuse on a change) is not
ported: the setter holds the UI state lock only, so the commit keeps the
setting each frame was composed with and the compose half reuses no row when
the current setting differs. ``REDRAW_LINE`` is branded "pidrei:redraw"
(pi's "pi:redraw"). The crash/debug logs a frame writes are deferred
until the frame is done (``_defer_frame_io``) and go through the async fs /
``spawn_blocking`` rather than Node's sync fs calls; env renames
PI_TUI_DEBUG_REDRAW → PIDREI_TUI_DEBUG_REDRAW,
PI_TUI_DEBUG → PIDREI_TUI_DEBUG, log files pidrei-tui-debug.log /
pidrei-tui-crash.log.
"""

import functools
import os
import secrets
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass

import tonio.colored as tonio
from tonio.colored import fs

from pidrei_utils import clock

from .layout import OSC133_ZONE_PREFIX_RE
from .terminal_image import delete_kitty_image, get_max_kitty_image_rows, is_image_line
from .tui import SEGMENT_RESET, TuiBase
from .utils import visible_width


KITTY_SEQUENCE_PREFIX = "\x1b_G"

# Crash-dump fallback when no log directory is configured. Resolved once at
# import, before the runtime starts: the first gettempdir() probes the filesystem.
_DEFAULT_LOG_DIRECTORY = fs.Path(tempfile.gettempdir())


async def _write_log(path: fs.Path, data: str) -> None:
    await path.parent.mkdir(parents=True, exist_ok=True)
    await path.write_text(data, encoding="utf-8")


async def _write_crash_log(error: Exception, head: list[str], path: fs.Path, data: str) -> None:
    """Write the width crash log; on failure, amend `error`, which `_render_frame`
    re-raises only after this ran, to say so. A failed write (full or unwritable temp dir) must not hide the
    width error."""
    try:
        await _write_log(path, data)
    except Exception as write_error:
        error.args = ("\n".join([*head, f"Could not write debug log to {path}: {write_error}"]),)


def _parse_kitty_image_header(line: str) -> dict | None:
    """Parse ids/rows from a Kitty graphics sequence: {"ids": [int], "rows": int}."""
    sequence_start = line.find(KITTY_SEQUENCE_PREFIX)
    if sequence_start == -1:
        return None

    params_start = sequence_start + len(KITTY_SEQUENCE_PREFIX)
    params_end = line.find(";", params_start)
    if params_end == -1:
        return None

    ids: list[int] = []
    rows = 1
    params = line[params_start:params_end]
    for param in params.split(","):
        key, _, value = param.partition("=")
        if not _:
            continue
        try:
            number_value = int(value)
        except ValueError:
            continue
        if number_value <= 0 or number_value > 0xFFFFFFFF:
            continue
        if key == "i":
            ids.append(number_value)
        elif key == "r":
            rows = number_value
    return {"ids": ids, "rows": rows}


def _extract_kitty_image_ids(line: str) -> list[int]:
    header = _parse_kitty_image_header(line)
    return header["ids"] if header else []


def _extract_kitty_image_rows(line: str) -> int:
    header = _parse_kitty_image_header(line)
    return header["rows"] if header else 1


# Stands for a row whose terminal content is unknown: no rendered line equals it, so the next frame redraws the row.
REDRAW_LINE = "\x1b_pidrei:redraw\x07"


@dataclass(frozen=True, slots=True)
class _MainScreenFrame:
    """What `_compose_frame` read under the UI state lock, for `_write_frame` (pi's ``PreparedFrame``,
    with the state the frame was composed with). `lines` are ready for the terminal except for the
    SEGMENT_RESET written after each text line."""

    width: int
    height: int
    # Component output the lines were made from.
    raw_lines: Sequence[str]
    lines: list[str]
    # Rows below this index were made from their component line alone; `_compose_frame` may reuse them.
    pure_rows: int
    # Rows whose line may hold a Kitty image.
    kitty_rows: set[int]
    cursor_pos: dict | None
    overlays_shown: bool
    clear_on_shrink: bool
    show_hardware_cursor: bool


def _append_debug_log_blocking(path: str, message: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as log_file:
        log_file.write(message)


class TuiMainScreen(TuiBase):
    """TUI implementation that renders into the terminal's main screen and scrollback."""

    mode = "regular"

    def __init__(self, terminal, show_hardware_cursor: bool | None = None, log_directory: str | None = None) -> None:
        super().__init__(terminal, show_hardware_cursor, log_directory)
        self._previous_lines: list[str] = []
        # The frame `_previous_lines` was made from; `_compose_frame` reuses its rows. Render-private,
        # like the rest of the previous frame: read and written under the render lock.
        self._previous_raw_lines: Sequence[str] = []
        self._previous_pure_rows = 0
        self._previous_kitty_rows: set[int] = set()
        # The hardware cursor setting the previous frame was composed with (see the module docstring).
        self._previous_show_hardware_cursor = False
        self._previous_kitty_image_ids: set[int] = set()
        self._previous_width = 0
        self._previous_height = 0
        self._cursor_row = 0  # Logical cursor row (end of rendered content)
        self._hardware_cursor_row = 0  # Actual terminal cursor row (may differ due to IME positioning)
        self._max_lines_rendered = 0  # Track terminal's working area (max lines ever rendered)
        self._previous_viewport_top = 0  # Track previous viewport top for resize-aware cursor moves

    def capture_render_state(self) -> dict:
        """The differential state, so a re-created renderer can pick it up.

        pi's ``TuiMainScreenRenderState`` — a plain record here, keyed like pi's
        fields, because the only consumer is ``restore_render_state``.
        """
        return {
            "previousLines": list(self._previous_lines),
            "previousWidth": self._previous_width,
            "previousHeight": self._previous_height,
            "cursorRow": self._cursor_row,
            "hardwareCursorRow": self._hardware_cursor_row,
            "maxLinesRendered": self._max_lines_rendered,
            "previousViewportTop": self._previous_viewport_top,
        }

    def restore_render_state(self, state: dict) -> None:
        # Image rows are marked for redraw: their kitty placements belong to the previous
        # renderer's uploads, so this renderer must repaint them from scratch.
        self._previous_lines = [REDRAW_LINE if is_image_line(line) else line for line in state["previousLines"]]
        self._previous_raw_lines = []
        self._previous_pure_rows = 0
        self._previous_kitty_rows = set()
        self._previous_kitty_image_ids = set()
        self._previous_width = state["previousWidth"]
        self._previous_height = state["previousHeight"]
        self._cursor_row = state["cursorRow"]
        self._hardware_cursor_row = state["hardwareCursorRow"]
        self._max_lines_rendered = state["maxLinesRendered"]
        self._previous_viewport_top = state["previousViewportTop"]

    def _reset_render_state(self) -> None:
        self._previous_lines = []
        self._previous_raw_lines = []
        self._previous_pure_rows = 0
        self._previous_kitty_rows = set()
        self._previous_width = -1  # -1 triggers width_changed, forcing a full clear
        self._previous_height = -1  # -1 triggers height_changed, forcing a full clear
        self._cursor_row = 0
        self._hardware_cursor_row = 0
        self._max_lines_rendered = 0
        self._previous_viewport_top = 0

    async def _before_terminal_stop(self, options: dict) -> None:
        # Move cursor to the end of the content to prevent overwriting/artifacts on exit
        if options.get("preserveScreen") or not self._previous_lines:
            return
        # Overwrite the inverted cursor with a normal space to clear the artifact
        await self.terminal.write(" ")
        target_row = len(self._previous_lines)  # Line after the last content
        line_diff = target_row - self._hardware_cursor_row
        if line_diff > 0:
            await self.terminal.write(f"\x1b[{line_diff}B")
        elif line_diff < 0:
            await self.terminal.write(f"\x1b[{-line_diff}A")
        await self.terminal.write("\r\n")

    def _prepare_line(self, line: str, row: int, kitty_rows: set[int]) -> str:
        """Prepare one line and note its row in `kitty_rows` if it may hold a Kitty image."""
        if not is_image_line(line):
            return self._prepare_text_line(line)
        if KITTY_SEQUENCE_PREFIX in line:
            kitty_rows.add(row)
        return line

    def _commit_frame(self, frame: _MainScreenFrame) -> None:
        """Keep a frame's lines as the terminal's content, for the next frame's diff and reuse."""
        self._previous_lines = frame.lines
        self._previous_raw_lines = frame.raw_lines
        self._previous_pure_rows = frame.pure_rows
        self._previous_kitty_rows = frame.kitty_rows
        self._previous_show_hardware_cursor = frame.show_hardware_cursor
        self._previous_kitty_image_ids = self._collect_kitty_image_ids(frame.lines, frame.kitty_rows)

    def _collect_kitty_image_ids(self, lines: list[str], kitty_rows: set[int]) -> set[int]:
        ids: set[int] = set()
        for row in kitty_rows:
            for image_id in _extract_kitty_image_ids(lines[row]):
                ids.add(image_id)
        return ids

    def _delete_kitty_images(self, ids) -> str:
        buffer = ""
        for image_id in ids:
            buffer += delete_kitty_image(image_id)
        return buffer

    def _get_kitty_image_reserved_rows(self, lines: list[str], index: int, max_index: int | None = None) -> int:
        if max_index is None:
            max_index = len(lines) - 1
        rows = _extract_kitty_image_rows(lines[index] if index < len(lines) else "")
        if rows <= 1:
            return 1

        max_rows = min(rows, max_index - index + 1, len(lines) - index)
        reserved_rows = 1
        while reserved_rows < max_rows:
            line = lines[index + reserved_rows] if index + reserved_rows < len(lines) else ""
            if is_image_line(line) or visible_width(line) > 0:
                break
            reserved_rows += 1
        return reserved_rows

    def _expand_changed_range_for_kitty_images(
        self, first_changed: int, last_changed: int, new_lines: list[str], new_kitty_rows: set[int]
    ) -> tuple[int, int]:
        expanded_first_changed = first_changed
        expanded_last_changed = last_changed

        def expand_for_lines(lines: list[str], kitty_rows: set[int]) -> None:
            nonlocal expanded_first_changed, expanded_last_changed
            for i in kitty_rows:
                if not _extract_kitty_image_ids(lines[i]):
                    continue
                block_end = i + self._get_kitty_image_reserved_rows(lines, i) - 1
                if i >= first_changed or (i <= last_changed and block_end >= first_changed):
                    expanded_first_changed = min(expanded_first_changed, i)
                    expanded_last_changed = max(expanded_last_changed, block_end)

        expand_for_lines(self._previous_lines, self._previous_kitty_rows)
        expand_for_lines(new_lines, new_kitty_rows)
        return expanded_first_changed, expanded_last_changed

    def _delete_changed_kitty_images(self, first_changed: int, last_changed: int) -> str:
        if first_changed < 0 or last_changed < first_changed:
            return ""

        ids: set[int] = set()
        max_line = min(last_changed, len(self._previous_lines) - 1)
        for i in range(first_changed, max_line + 1):
            for image_id in _extract_kitty_image_ids(self._previous_lines[i]):
                ids.add(image_id)

        return self._delete_kitty_images(ids)

    # ------------------------------------------------------------------
    # Differential rendering
    # ------------------------------------------------------------------

    def _compose_frame(self, _content_changed: bool) -> _MainScreenFrame | None:
        """Render the components and make their lines ready for the terminal (pi's ``prepareFrame``).

        Rows above the bottom screen depend only on their component line: overlays and the hardware
        cursor work on the bottom screen. The exceptions, images an overlay hides and a change of the
        hardware cursor setting, are handled below. Components return the same string objects while
        their output is unchanged, so a row above the screen whose line is the same as last frame's
        takes last frame's result. A frame of a long transcript then does real work only for changed
        lines and the bottom screen, and the diff compares the reused rows by identity.

        The SEGMENT_RESET ending each text line is written with it, not stored: most lines then need
        no change and are kept as the components' own strings instead of a second copy.

        Reads the previous frame's rows, which `_write_frame` commits: both run under the render lock.
        """
        # Renders the whole document every frame: there is no component output to reuse.
        if self._stopped:
            return None
        width = self.terminal.columns
        height = self.terminal.rows

        raw_lines = self.render(width)
        pure_rows = max(0, len(raw_lines) - height)
        # The hardware cursor setting changes how fake cursors resolve: no row made with the other one stays valid.
        reuse_end = (
            min(self._previous_pure_rows, pure_rows)
            if self._show_hardware_cursor == self._previous_show_hardware_cursor
            else 0
        )
        previous_raw_lines = self._previous_raw_lines
        previous_lines = self._previous_lines
        previous_kitty_rows = self._previous_kitty_rows
        lines: list[str] = []
        kitty_rows: set[int] = set()
        for i, raw in enumerate(raw_lines):
            if i < reuse_end and raw == previous_raw_lines[i]:
                lines.append(previous_lines[i])
                if i in previous_kitty_rows:
                    kitty_rows.add(i)
                continue
            # Resolve fake cursors before compositing so overlays and line slicing see plain SGR codes.
            # Drop OSC 133 markers: the terminal reads 133;A as a new shell prompt, which ends program status (OSC 7501).
            line = self._resolve_fake_cursor(OSC133_ZONE_PREFIX_RE.sub("", raw))
            if i < pure_rows:
                line = self._prepare_line(line, i, kitty_rows)
            lines.append(line)

        # Composite overlays into the rendered lines (before differential compare)
        if self._overlay_stack:
            composited = self._composite_overlays(lines, width, height)
            # An overlay hides the images that reach into it, also those whose line is above the screen. Such a
            # row is not pure this frame: prepare it again below (preparing is idempotent), so it is not reused.
            for i in range(max(0, pure_rows - get_max_kitty_image_rows()), pure_rows):
                if composited[i] != lines[i]:
                    pure_rows = i
                    break
            lines = composited

        # Extract cursor position before preparing the lines, which drops the markers
        cursor_pos = self._extract_cursor_position(lines, height)

        for i in range(pure_rows, len(lines)):
            lines[i] = self._prepare_line(lines[i], i, kitty_rows)
        return _MainScreenFrame(
            width=width,
            height=height,
            raw_lines=raw_lines,
            lines=lines,
            pure_rows=pure_rows,
            kitty_rows=kitty_rows,
            cursor_pos=cursor_pos,
            overlays_shown=bool(self._overlay_stack),
            clear_on_shrink=self._clear_on_shrink,
            show_hardware_cursor=self._show_hardware_cursor,
        )

    def _write_frame(self, frame: _MainScreenFrame) -> None:
        width = frame.width
        height = frame.height
        cursor_pos = frame.cursor_pos
        width_changed = self._previous_width != 0 and self._previous_width != width
        height_changed = self._previous_height != 0 and self._previous_height != height
        previous_buffer_length = (
            self._previous_viewport_top + self._previous_height if self._previous_height > 0 else height
        )
        prev_viewport_top = max(0, previous_buffer_length - height) if height_changed else self._previous_viewport_top
        viewport_top = prev_viewport_top
        hardware_cursor_row = self._hardware_cursor_row

        def compute_line_diff(target_row: int) -> int:
            current_screen_row = hardware_cursor_row - prev_viewport_top
            target_screen_row = target_row - viewport_top
            return target_screen_row - current_screen_row

        new_lines = frame.lines

        # Helper to clear scrollback and viewport and render all new lines
        def full_render(clear: bool) -> None:
            self._full_redraw_count += 1
            buffer = "\x1b[?2026h"  # Begin synchronized output
            if clear:
                buffer += self._delete_kitty_images(self._previous_kitty_image_ids)
                buffer += "\x1b[2J\x1b[H\x1b[3J"  # Clear screen, home, then clear scrollback
            i = 0
            while i < len(new_lines):
                if i > 0:
                    buffer += "\r\n"
                line = new_lines[i]
                is_image = is_image_line(line)
                image_reserved_rows = self._get_kitty_image_reserved_rows(new_lines, i) if is_image else 1
                if image_reserved_rows > 1 and image_reserved_rows <= height:
                    buffer += "\r\n" * (image_reserved_rows - 1)
                    buffer += f"\x1b[{image_reserved_rows - 1}A"
                    buffer += line
                    buffer += f"\x1b[{image_reserved_rows - 1}B"
                    i += image_reserved_rows
                    continue
                buffer += line
                if not is_image:
                    buffer += SEGMENT_RESET
                i += 1
            buffer += "\x1b[?2026l"  # End synchronized output
            self._emit(buffer)
            self._cursor_row = max(0, len(new_lines) - 1)
            self._hardware_cursor_row = self._cursor_row
            # Reset max lines when clearing, otherwise track growth
            if clear:
                self._max_lines_rendered = len(new_lines)
            else:
                self._max_lines_rendered = max(self._max_lines_rendered, len(new_lines))
            buffer_length = max(height, len(new_lines))
            self._previous_viewport_top = max(0, buffer_length - height)
            self._position_hardware_cursor(cursor_pos, len(new_lines), frame.show_hardware_cursor)
            self._commit_frame(frame)
            self._previous_width = width
            self._previous_height = height

        redraw_log_directory = self._log_directory if os.environ.get("PIDREI_TUI_DEBUG_REDRAW") == "1" else None

        def log_redraw(reason: str) -> None:
            if redraw_log_directory is None:
                return
            log_path = os.path.join(redraw_log_directory, "pidrei-tui-debug.log")
            timestamp = clock.now_iso()
            msg = (
                f"[{timestamp}] fullRender: {reason} "
                f"(prev={len(self._previous_lines)}, new={len(new_lines)}, height={height})\n"
            )
            self._defer_frame_io(functools.partial(tonio.spawn_blocking, _append_debug_log_blocking, log_path, msg))

        # First render - just output everything without clearing (assumes clean screen)
        if not self._previous_lines and not width_changed and not height_changed:
            log_redraw("first render")
            full_render(False)
            return

        # Width changes always need a full re-render because wrapping changes.
        if width_changed:
            log_redraw(f"terminal width changed ({self._previous_width} -> {width})")
            full_render(True)
            return

        # Height changes need a full re-render to keep the visible viewport aligned.
        # (pi skips it under Termux; Android is not a pidrei platform.)
        if height_changed:
            log_redraw(f"terminal height changed ({self._previous_height} -> {height})")
            full_render(True)
            return

        # Content shrunk below the working area and no overlays - re-render to clear empty rows
        # (overlays need the padding, so only do this when no overlays are active)
        if frame.clear_on_shrink and len(new_lines) < self._max_lines_rendered and not frame.overlays_shown:
            log_redraw(f"clearOnShrink (maxLinesRendered={self._max_lines_rendered})")
            full_render(True)
            return

        # Find first and last changed lines
        first_changed = -1
        last_changed = -1
        max_lines = max(len(new_lines), len(self._previous_lines))
        for i in range(max_lines):
            # A missing row differs from every line, also from an empty one, so added and removed rows count as changed.
            old_line = self._previous_lines[i] if i < len(self._previous_lines) else None
            new_line = new_lines[i] if i < len(new_lines) else None

            if old_line != new_line:
                if first_changed == -1:
                    first_changed = i
                last_changed = i
        appended_lines = len(new_lines) > len(self._previous_lines)
        if first_changed != -1:
            first_changed, last_changed = self._expand_changed_range_for_kitty_images(
                first_changed, last_changed, new_lines, frame.kitty_rows
            )
        append_start = appended_lines and first_changed == len(self._previous_lines) and first_changed > 0

        # No changes - but still need to update hardware cursor position if it moved
        if first_changed == -1:
            self._position_hardware_cursor(cursor_pos, len(new_lines), frame.show_hardware_cursor)
            # Same content, but rows made again this frame are new string objects: keep them for the next frame's reuse.
            self._commit_frame(frame)
            self._previous_viewport_top = prev_viewport_top
            self._previous_height = height
            return

        # All changes are in deleted lines (nothing to render, just clear)
        if first_changed >= len(new_lines):
            if len(self._previous_lines) > len(new_lines):
                buffer = "\x1b[?2026h"
                buffer += self._delete_changed_kitty_images(first_changed, last_changed)
                # Move to end of new content (clamp to 0 for empty content)
                target_row = max(0, len(new_lines) - 1)
                if target_row < prev_viewport_top:
                    log_redraw(f"deleted lines moved viewport up ({target_row} < {prev_viewport_top})")
                    full_render(True)
                    return
                line_diff = compute_line_diff(target_row)
                if line_diff > 0:
                    buffer += f"\x1b[{line_diff}B"
                elif line_diff < 0:
                    buffer += f"\x1b[{-line_diff}A"
                buffer += "\r"
                # Clear extra lines without scrolling
                extra_lines = len(self._previous_lines) - len(new_lines)
                if extra_lines > height:
                    log_redraw(f"extraLines > height ({extra_lines} > {height})")
                    full_render(True)
                    return
                clear_start_offset = 0 if len(new_lines) == 0 else 1
                if extra_lines > 0 and clear_start_offset > 0:
                    buffer += f"\x1b[{clear_start_offset}B"
                for i in range(extra_lines):
                    buffer += "\r\x1b[2K"
                    if i < extra_lines - 1:
                        buffer += "\x1b[1B"
                move_back = max(0, extra_lines - 1 + clear_start_offset)
                if move_back > 0:
                    buffer += f"\x1b[{move_back}A"
                buffer += "\x1b[?2026l"
                self._emit(buffer)
                self._cursor_row = target_row
                self._hardware_cursor_row = target_row
            self._position_hardware_cursor(cursor_pos, len(new_lines), frame.show_hardware_cursor)
            self._commit_frame(frame)
            self._previous_width = width
            self._previous_height = height
            self._previous_viewport_top = prev_viewport_top
            return

        # Differential rendering can only touch what was actually visible.
        # If the first changed line is above the previous viewport, we need a full redraw.
        if first_changed < prev_viewport_top:
            log_redraw(f"firstChanged < viewportTop ({first_changed} < {prev_viewport_top})")
            full_render(True)
            return

        # Render from first changed line to end
        # Build buffer with all updates wrapped in synchronized output
        buffer = "\x1b[?2026h"  # Begin synchronized output
        buffer += self._delete_changed_kitty_images(first_changed, last_changed)
        prev_viewport_bottom = prev_viewport_top + height - 1
        move_target_row = first_changed - 1 if append_start else first_changed
        if move_target_row > prev_viewport_bottom:
            current_screen_row = max(0, min(height - 1, hardware_cursor_row - prev_viewport_top))
            move_to_bottom = height - 1 - current_screen_row
            if move_to_bottom > 0:
                buffer += f"\x1b[{move_to_bottom}B"
            scroll = move_target_row - prev_viewport_bottom
            buffer += "\r\n" * scroll
            prev_viewport_top += scroll
            viewport_top += scroll
            hardware_cursor_row = move_target_row

        # Move cursor to first changed line (use hardware_cursor_row for actual position)
        line_diff = compute_line_diff(move_target_row)
        if line_diff > 0:
            buffer += f"\x1b[{line_diff}B"  # Move down
        elif line_diff < 0:
            buffer += f"\x1b[{-line_diff}A"  # Move up

        buffer += "\r\n" if append_start else "\r"  # Move to column 0

        # Only render changed lines (first_changed to last_changed), not all lines to end
        # This reduces flicker when only a single line changes (e.g., spinner animation)
        render_end = min(last_changed, len(new_lines) - 1)
        i = first_changed
        while i <= render_end:
            if i > first_changed:
                buffer += "\r\n"
            line = new_lines[i]
            is_image = is_image_line(line)
            image_reserved_rows = self._get_kitty_image_reserved_rows(new_lines, i, render_end) if is_image else 1
            if image_reserved_rows > 1:
                # Pre-clearing may scroll the screen when the image is appended at the bottom, like any appended line.
                # Moving back up to the image's first row only fails when the image is taller than the screen.
                if image_reserved_rows > height:
                    log_redraw(f"kitty image taller than screen ({image_reserved_rows} > {height})")
                    full_render(True)
                    return

                buffer += "\x1b[2K"
                buffer += "\r\n\x1b[2K" * (image_reserved_rows - 1)
                buffer += f"\x1b[{image_reserved_rows - 1}A"
                buffer += line
                buffer += f"\x1b[{image_reserved_rows - 1}B"
                i += image_reserved_rows
                continue

            buffer += "\x1b[2K"  # Clear current line
            if not is_image and visible_width(line) > width:
                # Log all lines to crash file for debugging
                log_directory = (
                    fs.Path(self._log_directory) if self._log_directory is not None else _DEFAULT_LOG_DIRECTORY
                )
                crash_log_path = log_directory / "pidrei-tui-crash.log"
                timestamp = clock.now_iso()
                crash_data = "\n".join(
                    [
                        f"Crash at {timestamp}",
                        f"Terminal width: {width}",
                        f"Line {i} visible width: {visible_width(line)}",
                        "",
                        "=== All rendered lines ===",
                        *[f"[{idx}] (w={visible_width(l)}) {l}" for idx, l in enumerate(new_lines)],
                        "",
                    ]
                )
                head = [
                    f"Rendered line {i} exceeds terminal width ({visible_width(line)} > {width}).",
                    "",
                    "This is likely caused by a custom TUI component not truncating its output.",
                    "Use visible_width() to measure and truncate_to_width() to truncate lines.",
                    "",
                ]
                # The log is written after this frame raises (`_defer_frame_io`), before the error
                # propagates: the queued write amends the error's last line when it fails.
                error = Exception("\n".join([*head, f"Debug log written to: {crash_log_path}"]))

                self._defer_frame_io(functools.partial(_write_crash_log, error, head, crash_log_path, crash_data))

                # Terminal cleanup happens in the caller's shutdown path; pi
                # calls the sync stop() here, but stop() is async in the port
                # and this runs inside the render loop's frame.
                raise error
            buffer += line
            if not is_image:
                buffer += SEGMENT_RESET
            i += 1

        # Track where cursor ended up after rendering
        final_cursor_row = render_end

        # If we had more lines before, clear them and move cursor back
        if len(self._previous_lines) > len(new_lines):
            # Move to end of new content first if we stopped before it
            if render_end < len(new_lines) - 1:
                move_down = len(new_lines) - 1 - render_end
                buffer += f"\x1b[{move_down}B"
                final_cursor_row = len(new_lines) - 1
            extra_lines = len(self._previous_lines) - len(new_lines)
            buffer += "\r\n\x1b[2K" * extra_lines
            # Move cursor back to end of new content
            buffer += f"\x1b[{extra_lines}A"

        buffer += "\x1b[?2026l"  # End synchronized output

        if os.environ.get("PIDREI_TUI_DEBUG") == "1":
            debug_dir = fs.Path("/tmp/tui")  # noqa: S108
            debug_path = debug_dir / f"render-{clock.now_ms()}-{secrets.token_hex(6)}.log"
            debug_data = "\n".join(
                [
                    f"firstChanged: {first_changed}",
                    f"viewportTop: {viewport_top}",
                    f"cursorRow: {self._cursor_row}",
                    f"height: {height}",
                    f"lineDiff: {line_diff}",
                    f"hardwareCursorRow: {hardware_cursor_row}",
                    f"renderEnd: {render_end}",
                    f"finalCursorRow: {final_cursor_row}",
                    f"cursorPos: {cursor_pos!r}",
                    f"newLines.length: {len(new_lines)}",
                    f"previousLines.length: {len(self._previous_lines)}",
                    "",
                    "=== newLines ===",
                    repr(new_lines),
                    "",
                    "=== previousLines ===",
                    repr(self._previous_lines),
                    "",
                    "=== buffer ===",
                    repr(buffer),
                ]
            )
            self._defer_frame_io(functools.partial(_write_log, debug_path, debug_data))

        # Write entire buffer at once
        self._emit(buffer)

        # Track cursor position for next render
        # cursor_row tracks end of content (for viewport calculation)
        # hardware_cursor_row tracks actual terminal cursor position (for movement)
        self._cursor_row = max(0, len(new_lines) - 1)
        self._hardware_cursor_row = final_cursor_row
        # Track terminal's working area (grows but doesn't shrink unless cleared)
        self._max_lines_rendered = max(self._max_lines_rendered, len(new_lines))
        self._previous_viewport_top = max(prev_viewport_top, final_cursor_row - height + 1)

        # Position hardware cursor for IME
        self._position_hardware_cursor(cursor_pos, len(new_lines), frame.show_hardware_cursor)

        self._commit_frame(frame)
        self._previous_width = width
        self._previous_height = height

    def _position_hardware_cursor(self, cursor_pos: dict | None, total_lines: int, show: bool) -> None:
        """Position the hardware cursor for IME candidate window.

        Port deviation: pi ends with `terminal.showCursor()/hideCursor()` as
        separate writes; here the cursor sequence is part of the positioning
        buffer so the frame tail is one write from the render job.
        """
        if not cursor_pos or total_lines <= 0:
            self._emit("\x1b[?25l")
            return

        # Clamp cursor position to valid range
        target_row = max(0, min(cursor_pos["row"], total_lines - 1))
        target_col = max(0, cursor_pos["col"])

        # Move cursor from current position to target
        row_delta = target_row - self._hardware_cursor_row
        buffer = ""
        if row_delta > 0:
            buffer += f"\x1b[{row_delta}B"  # Move down
        elif row_delta < 0:
            buffer += f"\x1b[{-row_delta}A"  # Move up
        # Move to absolute column (1-indexed)
        buffer += f"\x1b[{target_col + 1}G"
        buffer += "\x1b[?25h" if show else "\x1b[?25l"
        self._emit(buffer)
        self._hardware_cursor_row = target_row
