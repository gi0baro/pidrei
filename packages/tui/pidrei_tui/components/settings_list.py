"""SettingsList component (port of pi tui ``components/settings-list.ts``).

Items are ``{"id", "label", "description"?, "currentValue", "values"?,
"submenu"?}`` records (``submenu`` is a callable receiving the current value
and a ``done(selected_value=None, options=None)`` callback and
returning a component; ``options`` may carry ``{"navigateTo": item_id}`` to
move the cursor onto another item and open its submenu once this one closes);
``theme`` is a ``{"label", "value", "description", "cursor",
"hint"}`` record (``label``/``value`` take ``(text, selected)``); ``options``
mirrors ``SettingsListOptions`` (``{"enableSearch": bool}``).

``on_change``/``on_cancel`` and ``done`` are synchronous, as in pi: a
consumer with slow work spawns it (see ``TuiBase.finish_before_next_input``).
"""

import math
from collections.abc import Sequence
from dataclasses import replace

from ..fuzzy import fuzzy_filter
from ..keybindings import get_keybindings, get_select_page_index
from ..tui import TuiMouseEvent, TuiMouseEventResult
from ..utils import truncate_to_width, visible_width, wrap_text_with_ansi
from .input import Input


__all__ = ["SettingsList"]


class SettingsList:
    captures_viewport_input = True

    def __init__(
        self,
        items: list[dict],
        max_visible: int,
        theme: dict,
        on_change,
        on_cancel,
        options: dict | None = None,
    ) -> None:
        self._items = items
        self._filtered_items = items
        self._theme = theme
        self._selected_index = 0
        self._mouse_pressed_index: int | None = None
        self._max_visible = max_visible
        self._on_change = on_change
        self._on_cancel = on_cancel
        options = options if options is not None else {}
        self._search_enabled = options.get("enableSearch", False)
        self._search_input = Input() if self._search_enabled else None

        # Submenu state
        self._submenu_component = None
        self._submenu_item_index: int | None = None
        self._navigate_after_close: str | None = None

    def update_value(self, item_id: str, new_value: str) -> None:
        """Update an item's currentValue."""
        for item in self._items:
            if item["id"] == item_id:
                item["currentValue"] = new_value
                return

    def select_item(self, item_id: str) -> None:
        """Move selection to the item with the given id (no-op if not found)."""
        items = self._filtered_items if self._search_enabled else self._items
        for index, item in enumerate(items):
            if item["id"] == item_id:
                self._selected_index = index
                return

    def invalidate(self) -> None:
        if self._submenu_component is not None:
            invalidate = getattr(self._submenu_component, "invalidate", None)
            if invalidate is not None:
                invalidate()

    def render(self, width: int) -> Sequence[str]:
        # If submenu is active, render it instead
        if self._submenu_component is not None:
            return self._submenu_component.render(width)

        return self._render_main_list(width)

    def _render_main_list(self, width: int) -> list[str]:
        lines: list[str] = []

        if self._search_enabled and self._search_input is not None:
            lines.extend(self._search_input.render(width))
            lines.append("")

        if not self._items:
            lines.append(self._theme["hint"]("  No settings available"))
            if self._search_enabled:
                self._add_hint_line(lines, width)
            return lines

        display_items = self._get_display_items()
        if not display_items:
            lines.append(truncate_to_width(self._theme["hint"]("  No matching settings"), width))
            self._add_hint_line(lines, width)
            return lines

        # Calculate visible range with scrolling
        start_index, end_index = self._get_visible_range(display_items)

        # Calculate max label width for alignment
        max_label_width = min(36, max(visible_width(item["label"]) for item in self._items))

        # Render visible items
        for i in range(start_index, end_index):
            item = display_items[i]

            is_selected = i == self._selected_index
            prefix = self._theme["cursor"] if is_selected else "  "
            prefix_width = visible_width(prefix)

            # Pad label to align values
            label_padded = item["label"] + " " * max(0, max_label_width - visible_width(item["label"]))
            label_text = self._theme["label"](label_padded, is_selected)

            # Calculate space for value
            separator = "  "
            used_width = prefix_width + max_label_width + visible_width(separator)
            value_max_width = width - used_width - 2

            value_text = self._theme["value"](truncate_to_width(item["currentValue"], value_max_width, ""), is_selected)

            lines.append(truncate_to_width(prefix + label_text + separator + value_text, width))

        # Add scroll indicator if needed
        if start_index > 0 or end_index < len(display_items):
            scroll_text = f"  ({self._selected_index + 1}/{len(display_items)})"
            lines.append(self._theme["hint"](truncate_to_width(scroll_text, width - 2, "")))

        # Add description for selected item
        selected_item = display_items[self._selected_index] if 0 <= self._selected_index < len(display_items) else None
        if selected_item is not None and selected_item.get("description"):
            lines.append("")
            wrapped_desc = wrap_text_with_ansi(selected_item["description"], width - 4)
            for line in wrapped_desc:
                lines.append(self._theme["description"](f"  {line}"))

        # Add hint
        self._add_hint_line(lines, width)

        return lines

    def handle_mouse(self, event: TuiMouseEvent) -> TuiMouseEventResult | None:
        if self._submenu_component is not None:
            handle_mouse = getattr(self._submenu_component, "handle_mouse", None)
            result = handle_mouse(event) if handle_mouse is not None else None
            return replace(result, focus=True) if result is not None else None

        if self._search_enabled and self._search_input is not None:
            if event.y == 0:
                result = self._search_input.handle_mouse(event)
                return replace(result, focus=True) if result is not None else None
            if event.y == 1:
                return None

        display_items = self._get_display_items()
        if not display_items:
            return None
        if event.type == "wheel" and event.wheel_delta:
            delta = -1 if event.wheel_delta < 0 else 1
            previous_index = self._selected_index
            self._selected_index = max(0, min(len(display_items) - 1, self._selected_index + delta))
            return TuiMouseEventResult(handled=True, render=self._selected_index != previous_index)
        # Hover must not change selection: the visible range is centered on it.
        if event.button != "left" or event.type not in ("press", "click"):
            return None

        row_offset = 2 if self._search_enabled else 0
        start_index, end_index = self._get_visible_range(display_items)
        item_index = start_index + event.y - row_offset
        if item_index < start_index or item_index >= end_index:
            return None
        if event.type == "press":
            self._mouse_pressed_index = item_index
            self._selected_index = item_index
            return TuiMouseEventResult(handled=True, focus=True)
        if event.type == "click":
            self._selected_index = self._mouse_pressed_index if self._mouse_pressed_index is not None else item_index
            self._mouse_pressed_index = None
            self._activate_item()
            return TuiMouseEventResult(handled=True)
        return None

    def handle_input(self, data: str) -> None:
        # If submenu is active, delegate all input to it
        # The submenu's onCancel (triggered by escape) will call done() which closes it
        if self._submenu_component is not None:
            handle_input = getattr(self._submenu_component, "handle_input", None)
            if handle_input is not None:
                handle_input(data)
            return

        # Main list input handling
        kb = get_keybindings()
        display_items = self._get_display_items()
        page_index = get_select_page_index(kb, data, self._selected_index, len(display_items), self._max_visible)
        if kb.matches(data, "tui.select.up"):
            if not display_items:
                return
            self._selected_index = len(display_items) - 1 if self._selected_index == 0 else self._selected_index - 1
        elif kb.matches(data, "tui.select.down"):
            if not display_items:
                return
            self._selected_index = 0 if self._selected_index == len(display_items) - 1 else self._selected_index + 1
        elif page_index is not None:
            if not display_items:
                return
            self._selected_index = page_index
        elif kb.matches(data, "tui.select.confirm") or (
            data == " " and (not self._search_enabled or len(self._search_input.get_value()) == 0)
        ):
            self._activate_item()
        elif kb.matches(data, "tui.select.cancel"):
            self._on_cancel()
        elif self._search_enabled and self._search_input is not None:
            # Cursor keys leave the query as it is and must not move the selection.
            previous_query = self._search_input.get_value()
            self._search_input.handle_input(data)
            query = self._search_input.get_value()
            if query != previous_query:
                self._apply_filter(query)

    def _get_display_items(self) -> list[dict]:
        return self._filtered_items if self._search_enabled else self._items

    def _get_visible_range(self, display_items: list[dict]) -> tuple[int, int]:
        start_index = max(
            0,
            min(self._selected_index - math.floor(self._max_visible / 2), len(display_items) - self._max_visible),
        )
        return start_index, min(start_index + self._max_visible, len(display_items))

    def _activate_item(self) -> None:
        items = self._get_display_items()
        item = items[self._selected_index] if 0 <= self._selected_index < len(items) else None
        if item is None:
            return

        if item.get("submenu") is not None:
            # Open submenu, passing current value so it can pre-select correctly
            self._submenu_item_index = self._selected_index

            def done(selected_value: str | None = None, options: dict | None = None) -> None:
                if selected_value is not None:
                    item["currentValue"] = selected_value
                    self._on_change(item["id"], selected_value)
                if options is not None and options.get("navigateTo"):
                    self._navigate_after_close = options["navigateTo"]
                self._close_submenu()

            self._submenu_component = item["submenu"](item["currentValue"], done)
        elif item.get("values"):
            # Cycle through values
            values = item["values"]
            try:
                current_index = values.index(item["currentValue"])
            except ValueError:
                current_index = -1
            next_index = (current_index + 1) % len(values)
            new_value = values[next_index]
            item["currentValue"] = new_value
            self._on_change(item["id"], new_value)

    def _close_submenu(self) -> None:
        self._submenu_component = None
        if self._navigate_after_close is not None:
            item_id = self._navigate_after_close
            self._navigate_after_close = None
            self._submenu_item_index = None
            self.select_item(item_id)
            # Open the target item's submenu automatically
            self._activate_item()
        elif self._submenu_item_index is not None:
            # Restore selection to the item that opened the submenu
            self._selected_index = self._submenu_item_index
            self._submenu_item_index = None

    def _apply_filter(self, query: str) -> None:
        self._filtered_items = fuzzy_filter(self._items, query, lambda item: item["label"])
        self._selected_index = 0

    def _add_hint_line(self, lines: list[str], width: int) -> None:
        kb = get_keybindings()
        confirm = "/".join([*kb.get_keys("tui.select.confirm"), "space"])
        keys_hint = f"{confirm} to change · {'/'.join(kb.get_keys('tui.select.cancel'))} to cancel"
        lines.append("")
        lines.append(
            truncate_to_width(
                self._theme["hint"](f"  Type to search · {keys_hint}" if self._search_enabled else f"  {keys_hint}"),
                width,
            )
        )
