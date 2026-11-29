"""Mirror of pi coding-agent src/modes/interactive/components/session-selector.ts."""

import os
import re
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any

import tonio.colored as tonio
from tonio.colored import fs

from pidrei_tui import Container, Input, Spacer, Text, get_keybindings, truncate_to_width, visible_width
from pidrei_utils import clock
from pidrei_utils.cancel import CancelToken
from pidrei_utils.timers import Timeout

from ....utils.paths import (
    canonicalize_path_blocking as _canonicalize_path_blocking,
    get_path_comparison_key,
    shorten_home_path,
)
from ....utils.process import run_command
from ..theme import theme
from .dynamic_border import DynamicBorder
from .keybinding_hints import key_hint, key_text
from .session_selector_search import MessageTextCache, filter_and_sort_sessions, has_session_name


_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


def format_session_date(date: datetime) -> str:
    now = clock.now_ms() / 1000
    diff_s = now - date.timestamp()
    diff_mins = int(diff_s // 60)
    diff_hours = int(diff_s // 3600)
    diff_days = int(diff_s // 86400)

    if diff_mins < 1:
        return "now"
    if diff_mins < 60:
        return f"{diff_mins}m"
    if diff_hours < 24:
        return f"{diff_hours}h"
    if diff_days < 7:
        return f"{diff_days}d"
    if diff_days < 30:
        return f"{diff_days // 7}w"
    if diff_days < 365:
        return f"{diff_days // 30}mo"
    return f"{diff_days // 365}y"


class SessionSelectorHeader:
    def __init__(self, scope: str, sort_mode: str, name_filter: str, request_render) -> None:
        self._scope = scope
        self._sort_mode = sort_mode
        self._name_filter = name_filter
        self._request_render = request_render
        self._loading = False
        self._load_progress: dict | None = None
        self._show_path = False
        self._confirming_delete_path: str | None = None
        self._status_message: dict | None = None
        # Until when (monotonic seconds) an auto-hiding status shows, or None.
        # The timer only asks for the frame at that deadline: it runs on its
        # own task and mutates nothing, so a fire racing a newer status is
        # one extra frame (pi's timer clears the message itself).
        self._status_hide_at: float | None = None
        self._status_timeout: Timeout | None = None
        self._show_rename_hint = False

    def set_scope(self, scope: str) -> None:
        self._scope = scope

    def set_sort_mode(self, sort_mode: str) -> None:
        self._sort_mode = sort_mode

    def set_name_filter(self, name_filter: str) -> None:
        self._name_filter = name_filter

    def set_loading(self, loading: bool) -> None:
        self._loading = loading
        # Progress is scoped to the current load; clear whenever the loading
        # state is set
        self._load_progress = None

    def set_progress(self, loaded: int, total: int) -> None:
        self._load_progress = {"loaded": loaded, "total": total}

    def set_show_path(self, show_path: bool) -> None:
        self._show_path = show_path

    def set_show_rename_hint(self, show: bool) -> None:
        self._show_rename_hint = show

    def set_confirming_delete_path(self, path: str | None) -> None:
        self._confirming_delete_path = path

    def _clear_status_timeout(self) -> None:
        if self._status_timeout is None:
            return
        self._status_timeout.cancel()
        self._status_timeout = None

    def set_status_message(self, msg: dict | None, auto_hide_ms: float | None = None) -> None:
        """``msg`` is a ``{"type": "info" | "error", "message"}`` record."""
        self._clear_status_timeout()
        self._status_message = msg
        self._status_hide_at = None
        if not msg or not auto_hide_ms:
            return
        self._status_hide_at = clock.monotonic() + auto_hide_ms / 1000

        def hidden() -> None:
            # A fire ahead of the clock asks again for the remainder.
            hide_at = self._status_hide_at
            remaining = hide_at - clock.monotonic() if hide_at is not None else 0
            if remaining > 0:
                Timeout(remaining * 1000, hidden)
                return
            self._request_render()

        self._status_timeout = Timeout(auto_hide_ms, hidden)

    def _visible_status_message(self) -> dict | None:
        hide_at = self._status_hide_at
        if hide_at is not None and clock.monotonic() >= hide_at:
            return None
        return self._status_message

    def invalidate(self) -> None:
        pass

    def render(self, width: int) -> list:
        title = "Resume Session (Current Folder)" if self._scope == "current" else "Resume Session (All)"
        left_text = theme.bold(title)

        if self._sort_mode == "threaded":
            sort_label = "Threaded"
        elif self._sort_mode == "recent":
            sort_label = "Recent"
        else:
            sort_label = "Fuzzy"
        sort_text = theme.fg("muted", "Sort: ") + theme.fg("accent", sort_label)

        name_label = "All" if self._name_filter == "all" else "Named"
        name_text = theme.fg("muted", "Name: ") + theme.fg("accent", name_label)

        if self._loading:
            if self._load_progress:
                progress_text = f"{self._load_progress['loaded']}/{self._load_progress['total']}"
            else:
                progress_text = "..."
            scope_text = theme.fg("muted", "○ Current Folder | ") + theme.fg("accent", f"Loading {progress_text}")
        elif self._scope == "current":
            scope_text = theme.fg("accent", "◉ Current Folder") + theme.fg("muted", " | ○ All")
        else:
            scope_text = theme.fg("muted", "○ Current Folder | ") + theme.fg("accent", "◉ All")

        right_text = truncate_to_width(f"{scope_text}  {name_text}  {sort_text}", width, "")
        available_left = max(0, width - visible_width(right_text) - 1)
        left = truncate_to_width(left_text, available_left, "")
        spacing = max(0, width - visible_width(left) - visible_width(right_text))

        # Build hint lines - changes based on state (all branches truncate to
        # width)
        if self._confirming_delete_path is not None:
            confirm_hint = (
                f"Delete session? {key_hint('tui.select.confirm', 'confirm')} · "
                f"{key_hint('tui.select.cancel', 'cancel')}"
            )
            hint_line1 = theme.fg("error", truncate_to_width(confirm_hint, width, "…"))
            hint_line2 = ""
        elif status_message := self._visible_status_message():
            color = "error" if status_message["type"] == "error" else "accent"
            hint_line1 = theme.fg(color, truncate_to_width(status_message["message"], width, "…"))
            hint_line2 = ""
        else:
            path_state = "(on)" if self._show_path else "(off)"
            sep = theme.fg("muted", " · ")
            hint1 = key_hint("tui.input.tab", "scope") + sep + theme.fg("muted", 're:<pattern> regex · "phrase" exact')
            hint2_parts = [
                key_hint("app.session.toggleSort", "sort"),
                key_hint("app.session.toggleNamedFilter", "named"),
                key_hint("app.session.delete", "delete"),
                key_hint("app.session.togglePath", f"path {path_state}"),
            ]
            if self._show_rename_hint:
                hint2_parts.append(key_hint("app.session.rename", "rename"))
            hint2 = sep.join(hint2_parts)
            hint_line1 = truncate_to_width(hint1, width, "…")
            hint_line2 = truncate_to_width(hint2, width, "…")

        return [f"{left}{' ' * spacing}{right_text}", hint_line1, hint_line2]


def build_canonical_path_map_blocking(sessions: list, *paths: str | None) -> dict[str, str]:
    """Canonical form of every path a session tree needs (plus `paths`),
    resolved once.

    Blocking (one `realpath` per entry), so callers offload it. It is kept
    out of `build_session_tree` because that runs on every keystroke in the
    search box, and resolving symlinks per keypress meant a filesystem storm
    on a runtime worker.
    """
    canonical: dict[str, str] = {}
    for path in (*(p for session in sessions for p in (session.path, session.parent_session_path)), *paths):
        if path and path not in canonical:
            canonical[path] = get_path_comparison_key(_canonicalize_path_blocking(path))
    return canonical


def build_session_tree(sessions: list, canonical_by_path: dict[str, str]) -> list:
    """Build a tree from sessions based on parent_session_path.

    Returns root ``{"session", "children", "latestActivity"}`` nodes sorted
    by latest subtree activity (descending).

    `canonical_by_path` comes from `build_canonical_path_map_blocking` over
    the same sessions; a path it lacks is taken as-is (no filesystem access).
    """

    def canonical(path: str | None) -> str | None:
        if not path:
            return path
        return canonical_by_path.get(path, path)

    by_path: dict = {}

    for session in sessions:
        session_path = canonical(session.path) or session.path
        by_path[session_path] = {
            "session": session,
            "children": [],
            "latestActivity": session.modified.timestamp(),
        }

    roots: list = []

    for session in sessions:
        session_path = canonical(session.path) or session.path
        node = by_path[session_path]
        parent_path = canonical(session.parent_session_path)

        if parent_path and parent_path in by_path:
            by_path[parent_path]["children"].append(node)
        else:
            roots.append(node)

    def update_latest_activity(node: dict) -> float:
        latest_activity = node["session"].modified.timestamp()
        for child in node["children"]:
            latest_activity = max(latest_activity, update_latest_activity(child))
        node["latestActivity"] = latest_activity
        return latest_activity

    for root in roots:
        update_latest_activity(root)

    # Sort children and roots by latest activity in each subtree (descending)
    def sort_nodes(nodes: list) -> None:
        nodes.sort(key=lambda n: -n["latestActivity"])
        for node in nodes:
            sort_nodes(node["children"])

    sort_nodes(roots)

    return roots


def flatten_session_tree(roots: list) -> list:
    """Flatten tree into ``{"session", "depth", "isLast", "ancestorContinues"}`` nodes."""
    result: list = []

    def walk(node: dict, depth: int, ancestor_continues: list, is_last: bool) -> None:
        result.append(
            {"session": node["session"], "depth": depth, "isLast": is_last, "ancestorContinues": ancestor_continues}
        )

        for i, child in enumerate(node["children"]):
            child_is_last = i == len(node["children"]) - 1
            # Only show continuation line for non-root ancestors
            continues = (not is_last) if depth > 0 else False
            walk(child, depth + 1, [*ancestor_continues, continues], child_is_last)

    for i, root in enumerate(roots):
        walk(root, 0, [], i == len(roots) - 1)

    return result


class SessionList:
    """Custom session list component with multi-line items and search."""

    def __init__(
        self,
        sessions: list,
        show_cwd: bool,
        sort_mode: str,
        name_filter: str,
        keybindings,
        current_session_file_path: str | None = None,
        *,
        state_lock,
    ) -> None:
        # The UI state lock (`TUI.state_lock`): `set_sessions` finishes on
        # another task and applies under it.
        self._state_lock = state_lock
        self._all_sessions = sessions
        # Populated by `set_sessions`; empty here because a constructor cannot
        # await, and `build_session_tree` falls back to resolving inline.
        self._canonical_by_path: dict[str, str] = {}
        self._filtered_sessions: list = []
        # Lowercased message text for the search, reused across keystrokes.
        self._message_text = MessageTextCache()
        self._selected_index = 0
        self._selection_touched = False
        # Session to select once it appears, while a progressive reload has not yet delivered it
        self._pending_selected_path: str | None = None
        # Set once the latest `set_sessions` call has applied (or failed); the
        # next call applies after it. Under the UI state lock.
        self._sessions_applied: tonio.Event | None = None
        self._search_input = Input()
        self._show_cwd = show_cwd
        self._sort_mode = sort_mode
        self._name_filter = name_filter
        self._keybindings = keybindings
        self._show_path = False
        self._confirming_delete_path: str | None = None
        # Resolved with the session paths in `set_sessions`, off the runtime;
        # there is no row to compare it with until then.
        self._current_session_file_path = current_session_file_path
        self._current_session_canonical_path: str | None = None
        self._max_visible = 10  # Max sessions visible (one line each)
        self._focused = False

        self.on_select = None
        self.on_cancel = None
        self.on_exit = lambda: None
        self.on_toggle_scope = None
        self.on_toggle_sort = None
        self.on_toggle_name_filter = None
        self.on_toggle_path = None
        self.on_delete_confirmation_change = None
        self.on_delete_session = None  # async callable
        self.on_rename_session = None
        self.on_error = None

        self._filter_sessions("")

        # Handle Enter in search input - select current item
        def on_submit(_value=None) -> None:
            if 0 <= self._selected_index < len(self._filtered_sessions) and self.on_select is not None:
                self.on_select(self._filtered_sessions[self._selected_index]["session"].path)

        self._search_input.on_submit = on_submit

    # Focusable implementation - propagate to search input for IME cursor
    # positioning
    @property
    def focused(self) -> bool:
        return self._focused

    @focused.setter
    def focused(self, value: bool) -> None:
        self._focused = value
        self._search_input.focused = value

    def get_selected_session_path(self) -> str | None:
        if 0 <= self._selected_index < len(self._filtered_sessions):
            return self._filtered_sessions[self._selected_index]["session"].path
        return None

    def set_sort_mode(self, sort_mode: str) -> None:
        self._sort_mode = sort_mode
        self._filter_sessions(self._search_input.get_value())

    def set_name_filter(self, name_filter: str) -> None:
        self._name_filter = name_filter
        self._filter_sessions(self._search_input.get_value())

    def set_sessions(self, sessions: list, show_cwd: bool, partial: bool = False) -> Awaitable[None]:
        """Replace the listed sessions; returns the awaitable remainder.

        `partial` is True when more sessions are still loading; a selected
        session missing from a partial list stays the selection target until
        it arrives.

        pi's setSessions is synchronous, so every call takes effect, in call
        order. Here the canonical-path map is built off the runtime first, so
        progressive loads can have several calls in flight. A call takes its
        place in line now (callers hold the UI state lock, so registration
        order is call order), builds its map in parallel with the others, and
        applies under the UI state lock once the call before it has applied,
        as `with_file_mutation_queue` chains mutations. The awaitable resolves
        once the list is applied.
        """
        applied = tonio.Event()
        with self._state_lock:
            previous = self._sessions_applied
            self._sessions_applied = applied
        return self._apply_sessions(previous, applied, sessions, show_cwd, partial)

    async def sessions_applied(self) -> None:
        """Wait until every `set_sessions` call made so far has applied."""
        with self._state_lock:
            # The last call's Event: each call applies after the one before it.
            applied = self._sessions_applied
        if applied is not None:
            await applied.wait()

    async def _apply_sessions(
        self, previous: tonio.Event | None, applied: tonio.Event, sessions: list, show_cwd: bool, partial: bool
    ) -> None:
        try:
            # Resolve every session path once here, off the runtime, so the
            # per-keystroke filter below and the rows never touch the filesystem.
            current_path = self._current_session_file_path
            canonical_by_path = await tonio.spawn_blocking(build_canonical_path_map_blocking, sessions, current_path)
            if previous is not None:
                await previous.wait()

            # Input handling and rendering read this state under the UI state
            # lock; pi's setSessions body runs in this hold.
            with self._state_lock:
                pending_path = self._pending_selected_path if self._selection_touched else None
                # pi's `pendingPath ?? getSelectedSessionPath()`.
                selected_path = (
                    (pending_path if pending_path is not None else self.get_selected_session_path())
                    if self._selection_touched
                    else None
                )
                self._all_sessions = sessions
                self._show_cwd = show_cwd
                self._canonical_by_path = canonical_by_path
                self._current_session_canonical_path = canonical_by_path.get(current_path) if current_path else None
                self._filter_sessions(self._search_input.get_value())
                if not self._selection_touched:
                    self._selected_index = 0
                elif selected_path:
                    selected_index = next(
                        (i for i, node in enumerate(self._filtered_sessions) if node["session"].path == selected_path),
                        -1,
                    )
                    if selected_index >= 0:
                        self._selected_index = selected_index
                        self._pending_selected_path = None
                    elif partial:
                        # The selected session may not have loaded yet: keep it as the target instead of
                        # adopting whichever session the index now points to.
                        self._pending_selected_path = selected_path
                    else:
                        self._pending_selected_path = None
        finally:
            # Synchronous, so a call that fails or is cancelled never strands
            # the calls behind it.
            applied.set()

    def _filter_sessions(self, query: str) -> None:
        trimmed = query.strip()
        if self._name_filter == "all":
            name_filtered = self._all_sessions
        else:
            name_filtered = [session for session in self._all_sessions if has_session_name(session)]

        if self._sort_mode == "threaded" and not trimmed:
            # Threaded mode without search: show tree structure
            roots = build_session_tree(name_filtered, self._canonical_by_path)
            self._filtered_sessions = flatten_session_tree(roots)
        else:
            # Other modes or with search: flat list
            filtered = filter_and_sort_sessions(name_filtered, query, self._sort_mode, "all", self._message_text)
            self._filtered_sessions = [
                {"session": session, "depth": 0, "isLast": True, "ancestorContinues": []} for session in filtered
            ]
        self._selected_index = min(self._selected_index, max(0, len(self._filtered_sessions) - 1))

    def _set_confirming_delete_path(self, path: str | None) -> None:
        self._confirming_delete_path = path
        if self.on_delete_confirmation_change is not None:
            self.on_delete_confirmation_change(path)

    def _start_delete_confirmation_for_selected_session(self) -> None:
        if not (0 <= self._selected_index < len(self._filtered_sessions)):
            return
        selected = self._filtered_sessions[self._selected_index]

        # Prevent deleting current session
        if self._is_current_session_path(selected["session"].path):
            if self.on_error is not None:
                self.on_error("Cannot delete the currently active session")
            return

        self._set_confirming_delete_path(selected["session"].path)

    def _is_current_session_path(self, path: str) -> bool:
        if not self._current_session_canonical_path:
            return False
        return self._canonical_by_path.get(path, path) == self._current_session_canonical_path

    def invalidate(self) -> None:
        pass

    def render(self, width: int) -> list:
        lines: list = []

        # Render search input
        lines.extend(self._search_input.render(width))
        lines.append("")  # Blank line after search

        if not self._filtered_sessions:
            if self._name_filter == "named":
                toggle_key = key_text("app.session.toggleNamedFilter")
                if self._show_cwd:
                    empty_message = f"  No named sessions found. Press {toggle_key} to show all."
                else:
                    empty_message = (
                        f"  No named sessions in current folder. Press {toggle_key} to show all, "
                        f"or {key_text('tui.input.tab')} to view all."
                    )
            elif self._show_cwd:
                # "All" scope - no sessions anywhere that match filter
                empty_message = "  No sessions found"
            else:
                # "Current folder" scope - hint to try "all"
                empty_message = f"  No sessions in current folder. Press {key_text('tui.input.tab')} to view all."
            lines.append(theme.fg("muted", truncate_to_width(empty_message, width, "…")))
            return lines

        # Calculate visible range with scrolling
        start_index = max(
            0,
            min(self._selected_index - self._max_visible // 2, len(self._filtered_sessions) - self._max_visible),
        )
        end_index = min(start_index + self._max_visible, len(self._filtered_sessions))

        # Render visible sessions (one line each with tree structure)
        for i in range(start_index, end_index):
            node = self._filtered_sessions[i]
            session = node["session"]
            is_selected = i == self._selected_index
            is_confirming_delete = session.path == self._confirming_delete_path
            is_current = self._is_current_session_path(session.path)

            # Build tree prefix
            prefix = self._build_tree_prefix(node)

            # Session display text (name or first message)
            has_name = bool(session.name)
            display_text = session.name if session.name is not None else session.first_message
            normalized_message = _CONTROL_CHARS_RE.sub(" ", display_text).strip()

            # Right side: message count and age
            age = format_session_date(session.modified)
            msg_count = str(session.message_count)
            right_part = f"{msg_count} {age}"
            if self._show_cwd and session.cwd:
                right_part = f"{shorten_home_path(session.cwd)} {right_part}"
            if self._show_path:
                right_part = f"{shorten_home_path(session.path)} {right_part}"

            # Cursor
            cursor = theme.fg("accent", "› ") if is_selected else "  "

            # Calculate available width for message
            prefix_width = visible_width(prefix)
            right_width = visible_width(right_part) + 2  # +2 for spacing
            available_for_msg = width - 2 - prefix_width - right_width  # -2 for cursor

            truncated_msg = truncate_to_width(normalized_message, max(10, available_for_msg), "…")

            # Style message
            if is_confirming_delete:
                message_color = "error"
            elif is_current:
                message_color = "accent"
            elif has_name:
                message_color = "warning"
            else:
                message_color = None
            styled_msg = theme.fg(message_color, truncated_msg) if message_color else truncated_msg
            if is_selected:
                styled_msg = theme.bold(styled_msg)

            # Build line
            left_part = cursor + theme.fg("dim", prefix) + styled_msg
            left_width = visible_width(left_part)
            spacing = max(1, width - left_width - visible_width(right_part))
            styled_right = theme.fg("error" if is_confirming_delete else "dim", right_part)

            line = left_part + " " * spacing + styled_right
            if is_selected:
                line = theme.bg("selectedBg", line)
            lines.append(truncate_to_width(line, width))

        # Add scroll indicator if needed
        if start_index > 0 or end_index < len(self._filtered_sessions):
            scroll_text = f"  ({self._selected_index + 1}/{len(self._filtered_sessions)})"
            lines.append(theme.fg("muted", truncate_to_width(scroll_text, width, "")))

        return lines

    def _build_tree_prefix(self, node: dict) -> str:
        if node["depth"] == 0:
            return ""

        parts = ["│  " if continues else "   " for continues in node["ancestorContinues"]]
        branch = "└─ " if node["isLast"] else "├─ "
        return "".join(parts) + branch

    def handle_input(self, key_data: str) -> None:
        kb = get_keybindings()

        # Handle delete confirmation state first - intercept all keys
        if self._confirming_delete_path is not None:
            if kb.matches(key_data, "tui.select.confirm"):
                path_to_delete = self._confirming_delete_path
                self._set_confirming_delete_path(None)
                if self.on_delete_session is not None:
                    tonio.spawn.without_tracking(self.on_delete_session(path_to_delete))
                return
            if kb.matches(key_data, "tui.select.cancel"):
                self._set_confirming_delete_path(None)
                return
            # Ignore all other keys while confirming
            return

        if kb.matches(key_data, "tui.input.tab"):
            if self.on_toggle_scope is not None:
                self.on_toggle_scope()
            return

        if kb.matches(key_data, "app.session.toggleSort"):
            if self.on_toggle_sort is not None:
                self.on_toggle_sort()
            return

        if self._keybindings.matches(key_data, "app.session.toggleNamedFilter"):
            if self.on_toggle_name_filter is not None:
                self.on_toggle_name_filter()
            return

        # Ctrl+P: toggle path display
        if kb.matches(key_data, "app.session.togglePath"):
            self._show_path = not self._show_path
            if self.on_toggle_path is not None:
                self.on_toggle_path(self._show_path)
            return

        # Ctrl+D: initiate delete confirmation (useful on terminals that
        # don't distinguish Ctrl+Backspace from Backspace)
        if kb.matches(key_data, "app.session.delete"):
            self._start_delete_confirmation_for_selected_session()
            return

        # Rename selected session
        if kb.matches(key_data, "app.session.rename"):
            if 0 <= self._selected_index < len(self._filtered_sessions) and self.on_rename_session is not None:
                self.on_rename_session(self._filtered_sessions[self._selected_index]["session"].path)
            return

        # Ctrl+Backspace: non-invasive convenience alias for delete. Only
        # triggers deletion when the query is empty; otherwise it is
        # forwarded to the input
        if kb.matches(key_data, "app.session.deleteNoninvasive"):
            if len(self._search_input.get_value()) > 0:
                self._handle_search_input(key_data)
                return

            self._start_delete_confirmation_for_selected_session()
            return

        self._selection_touched = True
        self._pending_selected_path = None
        # Up arrow
        if kb.matches(key_data, "tui.select.up"):
            self._selected_index = max(0, self._selected_index - 1)
        # Down arrow
        elif kb.matches(key_data, "tui.select.down"):
            self._selected_index = min(len(self._filtered_sessions) - 1, self._selected_index + 1)
        # Page up - jump up by max_visible items
        elif kb.matches(key_data, "tui.select.pageUp"):
            self._selected_index = max(0, self._selected_index - self._max_visible)
        # Page down - jump down by max_visible items
        elif kb.matches(key_data, "tui.select.pageDown"):
            self._selected_index = min(len(self._filtered_sessions) - 1, self._selected_index + self._max_visible)
        # Enter
        elif kb.matches(key_data, "tui.select.confirm"):
            if 0 <= self._selected_index < len(self._filtered_sessions) and self.on_select is not None:
                self.on_select(self._filtered_sessions[self._selected_index]["session"].path)
        # Escape - cancel
        elif kb.matches(key_data, "tui.select.cancel"):
            if self.on_cancel is not None:
                self.on_cancel()
        # Pass everything else to search input
        else:
            self._handle_search_input(key_data)

    def _handle_search_input(self, key_data: str) -> None:
        """Applies a key to the search query; a changed, non-empty query selects the top row, the best match."""
        previous_query = self._search_input.get_value()
        self._search_input.handle_input(key_data)
        query = self._search_input.get_value()
        # Cursor keys leave the query as it is and must not move the selection.
        if query == previous_query:
            return
        self._filter_sessions(query)
        if not query.strip():
            return
        self._selected_index = 0
        # Untouched, sessions that are still loading keep the selection on the top row instead of on this session.
        self._selection_touched = False
        self._pending_selected_path = None


async def delete_session_file(session_path: str) -> dict:
    """Delete a session file: `trash` CLI first, then unlink fallback.

    Returns ``{"ok", "method", "error"?}``.
    """
    # Try `trash` first (if installed)
    trash_args = ["--", session_path] if session_path.startswith("-") else [session_path]

    try:
        trash_result: Any = await run_command(
            ["trash", *trash_args],  # PATH lookup, like pi's spawnSync
            capture_output=True,
        )
    except OSError as error:
        trash_result = error

    def get_trash_error_hint() -> str | None:
        parts: list = []
        if isinstance(trash_result, OSError):
            parts.append(str(trash_result))
        else:
            stderr = (trash_result.stderr or b"").decode("utf-8", "replace").strip()
            if stderr:
                parts.append(stderr.split("\n")[0])
        if not parts:
            return None
        return f"trash: {' · '.join(parts)[:200]}"

    # If trash reports success, or the file is gone afterwards, treat it as
    # successful
    trash_status = None if isinstance(trash_result, OSError) else trash_result.returncode
    if trash_status == 0 or not await fs.Path(session_path).exists():
        return {"ok": True, "method": "trash"}

    # Fallback to permanent deletion
    try:
        await tonio.spawn_blocking(os.unlink, session_path)
        return {"ok": True, "method": "unlink"}
    except OSError as err:
        trash_error_hint = get_trash_error_hint()
        error = f"{err} ({trash_error_hint})" if trash_error_hint else str(err)
        return {"ok": False, "method": "unlink", "error": error}


class SessionSelectorComponent(Container):
    """Component that renders a session selector."""

    def __init__(
        self,
        current_sessions_loader,
        all_sessions_loader,
        on_select,
        on_cancel,
        on_exit,
        request_render,
        options: dict | None = None,
        current_session_file_path: str | None = None,
        *,
        state_lock,
        finish_before_next_input,
    ) -> None:
        """pidrei-only arguments: `state_lock` (`TUI.state_lock`): loads,
        deletes and renames finish on their own tasks and apply their selector
        changes under it. `finish_before_next_input`
        (`TUI.finish_before_next_input`) holds the next key until a scope
        toggle's list update has applied."""
        super().__init__()
        options = options or {}
        self._state_lock = state_lock
        self._finish_before_next_input = finish_before_next_input
        # Construction-time reads are hoisted out of constructors (PLAN: never
        # block the runtime). Both callers pass `keybindings`; the fallback is
        # the already-loaded global rather than a fresh read from disk.
        self._keybindings = options.get("keybindings") or get_keybindings()
        self._current_sessions_loader = current_sessions_loader
        self._all_sessions_loader = all_sessions_loader
        self._request_render = request_render
        self._scope = "current"
        self._sort_mode = "threaded"
        self._name_filter = "all"
        self._current_sessions: list | None = None
        self._all_sessions: list | None = None
        # The in-flight load per scope (pi's AbortControllers); None when idle.
        self._current_load: CancelToken | None = None
        self._all_load: CancelToken | None = None
        self._mode = "list"
        self._rename_input = Input()
        self._rename_target_path: str | None = None
        self._focused = False

        self._header = SessionSelectorHeader(self._scope, self._sort_mode, self._name_filter, self._request_render)
        rename_session = options.get("renameSession")
        self._rename_session = rename_session
        self._can_rename = bool(rename_session)
        show_rename_hint = options.get("showRenameHint")
        self._header.set_show_rename_hint(show_rename_hint if show_rename_hint is not None else self._can_rename)

        # Create session list (starts empty, will be populated after load)
        self._session_list = SessionList(
            [],
            False,
            self._sort_mode,
            self._name_filter,
            self._keybindings,
            current_session_file_path,
            state_lock=state_lock,
        )

        self._build_base_layout(self._session_list)

        self._rename_input.on_submit = self._confirm_rename

        # Ensure header status timeouts are cleared when leaving the selector
        def clear_status_message() -> None:
            self._header.set_status_message(None)

        def handle_select(session_path: str) -> None:
            clear_status_message()
            self._cancel_loads()
            on_select(session_path)

        def handle_cancel() -> None:
            clear_status_message()
            self._cancel_loads()
            on_cancel()

        def handle_exit() -> None:
            clear_status_message()
            self._cancel_loads()
            on_exit()

        self._session_list.on_select = handle_select
        self._session_list.on_cancel = handle_cancel
        self._session_list.on_exit = handle_exit
        self._session_list.on_toggle_scope = self._toggle_scope
        self._session_list.on_toggle_sort = self._toggle_sort_mode
        self._session_list.on_toggle_name_filter = self._toggle_name_filter

        def handle_rename(session_path: str) -> None:
            if rename_session is None:
                return
            if (self._current_load if self._scope == "current" else self._all_load) is not None:
                return

            sessions = (self._all_sessions or []) if self._scope == "all" else (self._current_sessions or [])
            session = next((s for s in sessions if s.path == session_path), None)
            self._enter_rename_mode(session_path, session.name if session is not None else None)

        self._session_list.on_rename_session = handle_rename

        # Sync list events to header
        def handle_toggle_path(show_path: bool) -> None:
            self._header.set_show_path(show_path)
            self._request_render()

        def handle_delete_confirmation_change(path: str | None) -> None:
            self._header.set_confirming_delete_path(path)
            self._request_render()

        def handle_error(msg: str) -> None:
            self._header.set_status_message({"type": "error", "message": msg}, 3000)
            self._request_render()

        self._session_list.on_toggle_path = handle_toggle_path
        self._session_list.on_delete_confirmation_change = handle_delete_confirmation_change
        self._session_list.on_error = handle_error

        # Handle session deletion (runs detached; the outcome applies under the lock)
        async def handle_delete_session(session_path: str) -> None:
            result = await delete_session_file(session_path)

            with self._state_lock:
                if result["ok"]:
                    if self._current_sessions is not None:
                        self._current_sessions = [s for s in self._current_sessions if s.path != session_path]
                    if self._all_sessions is not None:
                        self._all_sessions = [s for s in self._all_sessions if s.path != session_path]

                    sessions = (self._all_sessions or []) if self._scope == "all" else (self._current_sessions or [])
                    show_cwd = self._scope == "all"
                    self._show_sessions(sessions, show_cwd)

                    msg = "Session moved to trash" if result["method"] == "trash" else "Session deleted"
                    self._header.set_status_message({"type": "info", "message": msg}, 2000)
                    self._refresh_sessions_after_mutation()
                else:
                    error_message = result.get("error") or "Unknown error"
                    self._header.set_status_message(
                        {"type": "error", "message": f"Failed to delete: {error_message}"}, 3000
                    )

                self._request_render()

        self._session_list.on_delete_session = handle_delete_session

        # Start loading current sessions immediately
        self._load_scope("current")

    # Focusable implementation - propagate to session list for IME cursor
    # positioning
    @property
    def focused(self) -> bool:
        return self._focused

    @focused.setter
    def focused(self, value: bool) -> None:
        self._focused = value
        self._session_list.focused = value
        self._rename_input.focused = value
        if value and self._mode == "rename":
            self._rename_input.focused = True

    @property
    def captures_viewport_input(self) -> bool:
        return self._mode != "rename"

    def handle_input(self, data: str) -> None:
        if self._mode == "rename":
            kb = get_keybindings()
            if kb.matches(data, "tui.select.cancel"):
                self._exit_rename_mode()
                return
            self._rename_input.handle_input(data)
            return

        self._session_list.handle_input(data)

    def _build_base_layout(self, content, options: dict | None = None) -> None:
        options = options or {}
        self.clear()
        self.add_child(Spacer(1))
        self.add_child(DynamicBorder(lambda s: theme.fg("accent", s)))
        self.add_child(Spacer(1))
        show_header = options.get("showHeader")
        if show_header if show_header is not None else True:
            self.add_child(self._header)
            self.add_child(Spacer(1))
        self.add_child(content)
        self.add_child(Spacer(1))
        self.add_child(DynamicBorder(lambda s: theme.fg("accent", s)))

    def _cancel_loads(self) -> None:
        if self._current_load is not None:
            self._current_load.cancel()
            self._current_load = None
            self._current_sessions = None
        if self._all_load is not None:
            self._all_load.cancel()
            self._all_load = None
            self._all_sessions = None

    def _enter_rename_mode(self, session_path: str, current_name: str | None) -> None:
        self._mode = "rename"
        self._rename_target_path = session_path
        self._rename_input.set_value(current_name or "")
        self._rename_input.focused = True

        panel = Container()
        panel.add_child(Text(theme.bold("Rename Session"), 1, 0))
        panel.add_child(Spacer(1))
        panel.add_child(self._rename_input)
        panel.add_child(Spacer(1))
        panel.add_child(
            Text(
                theme.fg(
                    "muted",
                    f"{key_text('tui.input.submit')} to save · {key_text('tui.select.cancel')} to cancel",
                ),
                1,
                0,
            )
        )

        self._build_base_layout(panel, {"showHeader": False})
        self._request_render()

    def _exit_rename_mode(self) -> None:
        self._mode = "list"
        self._rename_target_path = None

        self._build_base_layout(self._session_list)

        self._request_render()

    def _confirm_rename(self, value: str) -> None:
        """From the rename input's submit: pi's part before its first await
        (leaving rename mode when there is nothing to rename) runs here; the
        rename is spawned."""
        next_name = value.strip()
        if not next_name:
            return
        target = self._rename_target_path
        rename_session = self._rename_session
        if not target or rename_session is None:
            self._exit_rename_mode()
            return
        tonio.spawn.without_tracking(self._rename(target, next_name, rename_session))

    async def _rename(self, target: str, next_name: str, rename_session) -> None:
        try:
            await rename_session(target, next_name)
        except BaseException:
            with self._state_lock:
                self._exit_rename_mode()
            raise
        # pi awaits the reload before leaving rename mode.
        self._refresh_sessions_after_mutation(then=self._exit_rename_mode)

    def _load_scope(self, scope: str) -> None:
        """Start a scope load, unless one is in flight.

        pi's async loadScope runs synchronously up to its first await, so the
        in-flight load is observable immediately after the call; that part
        runs here, and the load itself is spawned.
        """
        cancel = self._claim_load(scope)
        if cancel is not None:
            tonio.spawn.without_tracking(self._load_scope_rest(scope, cancel))

    def _claim_load(self, scope: str) -> CancelToken | None:
        """`_load_scope`'s synchronous part: the in-flight load's token, or
        None when that scope is already loading."""
        with self._state_lock:
            if (self._current_load if scope == "current" else self._all_load) is not None:
                return None
            cancel = CancelToken()
            if scope == "current":
                self._current_load = cancel
            else:
                self._all_load = cancel
            self._header.set_scope(scope)
            self._header.set_loading(True)
            self._request_render()
            return cancel

    def _set_scope_sessions(self, scope: str, sessions: list | None) -> None:
        if scope == "current":
            self._current_sessions = sessions
        else:
            self._all_sessions = sessions

    def _show_sessions(self, sessions: list, show_cwd: bool, partial: bool = False) -> None:
        """pi's `sessionList.setSessions(...)` + `requestRender()`: the call
        takes its place in line now, and the list applies and renders once its
        canonical-path map is built off the runtime and the calls before it
        have applied."""
        update = self._session_list.set_sessions(sessions, show_cwd, partial)

        async def finish() -> None:
            await update
            self._request_render()

        tonio.spawn.without_tracking(finish())

    async def _load_scope_rest(self, scope: str, cancel: CancelToken) -> None:
        # Runs detached, and progress arrives from the loader's parallel tasks:
        # every selector read and write below is under the UI state lock, which
        # orders them against input and `_cancel_loads()` (the active check).
        show_cwd = scope == "all"

        def is_active() -> bool:
            return (self._current_load if scope == "current" else self._all_load) is cancel

        def finish_load(sessions: list | None) -> None:
            self._set_scope_sessions(scope, sessions)
            if scope == "current":
                self._current_load = None
            else:
                self._all_load = None

        def on_progress(loaded: int, total: int, partial_sessions: list | None) -> None:
            sessions = [*partial_sessions] if partial_sessions is not None else None

            with self._state_lock:
                if not is_active():
                    return
                if sessions is not None:
                    self._set_scope_sessions(scope, sessions)
                    if scope == self._scope:
                        self._show_sessions(sessions, show_cwd, True)
                if scope != self._scope:
                    return
                self._header.set_progress(loaded, total)
                self._request_render()

        loader = self._current_sessions_loader if scope == "current" else self._all_sessions_loader
        try:
            sessions = await loader(on_progress, cancel)
        except Exception as err:
            with self._state_lock:
                if not is_active():
                    return
                finish_load(None)
                if scope != self._scope:
                    return
                self._header.set_loading(False)
                self._header.set_status_message({"type": "error", "message": f"Failed to load sessions: {err}"}, 4000)
                self._show_sessions([], show_cwd)
            return

        with self._state_lock:
            if not is_active():
                return
            finish_load(sessions)
            if scope != self._scope:
                return
            self._header.set_loading(False)
            self._show_sessions(sessions, show_cwd)

    def _toggle_sort_mode(self) -> None:
        # Cycle: threaded -> recent -> relevance -> threaded
        if self._sort_mode == "threaded":
            self._sort_mode = "recent"
        elif self._sort_mode == "recent":
            self._sort_mode = "relevance"
        else:
            self._sort_mode = "threaded"
        self._header.set_sort_mode(self._sort_mode)
        self._session_list.set_sort_mode(self._sort_mode)
        self._request_render()

    def _toggle_name_filter(self) -> None:
        self._name_filter = "named" if self._name_filter == "all" else "all"
        self._header.set_name_filter(self._name_filter)
        self._session_list.set_name_filter(self._name_filter)
        self._request_render()

    def _refresh_sessions_after_mutation(self, then: Callable[[], None] | None = None) -> None:
        """pi's refresh (cancel loads, reload the scope). pi's callers await
        the reload before their follow-up; `then` is that follow-up, applied
        once the reload has settled and its lists have applied (pi's
        `setSessions` is synchronous, so its final list is in place by then;
        here `_show_sessions` detaches the apply)."""
        with self._state_lock:
            self._cancel_loads()
            self._current_sessions = None
            self._all_sessions = None
            scope = self._scope
            cancel = self._claim_load(scope)

        async def reload_then() -> None:
            try:
                if cancel is not None:
                    await self._load_scope_rest(scope, cancel)
                await self._session_list.sessions_applied()
            finally:
                if then is not None:
                    with self._state_lock:
                        then()

        tonio.spawn.without_tracking(reload_then())

    def _toggle_scope(self) -> None:
        # From the session list's input handling. pi's setSessions is
        # synchronous, so the next key waits for the list update.
        self._scope = "all" if self._scope == "current" else "current"
        sessions = self._current_sessions if self._scope == "current" else self._all_sessions
        loading = (self._current_load if self._scope == "current" else self._all_load) is not None
        self._header.set_scope(self._scope)
        self._header.set_loading(loading)
        update = self._session_list.set_sessions(
            sessions if sessions is not None else [], self._scope == "all", loading or sessions is None
        )
        self._request_render()
        # Start the load before the list update, as pi's synchronous
        # setSessions lets it (the in-flight load is visible immediately).
        if sessions is None and not loading:
            self._load_scope(self._scope)
        self._finish_before_next_input(tonio.spawn(update))

    def get_session_list(self) -> SessionList:
        return self._session_list
