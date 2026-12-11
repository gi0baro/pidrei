"""Mirror of pi coding-agent src/modes/interactive/components/model-selector.ts.

Scoped model items are ``{"model", "thinkingLevel"?}`` records; ``default_model``
is a ``{"provider", "id"}`` record naming the persisted default.
"""

import tonio.colored as tonio

from pidrei_ai.registry import models_are_equal
from pidrei_tui import Container, Input, Spacer, Text, fuzzy_filter, get_keybindings, get_select_page_index
from pidrei_utils.cancel import CancelToken
from pidrei_utils.timers import Timeout

from ..model_catalog_refresh import refresh_model_catalogs
from ..model_search import get_distinct_model_name, get_model_search_penalty, get_model_selector_search_text
from ..theme import theme
from .dynamic_border import DynamicBorder
from .keybinding_hints import key_display_text, key_hint


_MAX_VISIBLE = 10


class ModelSelectorComponent(Container):
    """Component that renders a model selector with search."""

    captures_viewport_input = True

    def __init__(
        self,
        tui,
        current_model,
        model_runtime,
        scoped_models: list,
        on_select,
        on_cancel,
        initial_search_input: str | None = None,
        on_select_as_default=None,
        default_model: dict | None = None,
    ) -> None:
        super().__init__()

        self._tui = tui
        self._current_model = current_model
        self._model_runtime = model_runtime
        self._scoped_models = list(scoped_models)
        self._default_model = default_model
        self._scope = "scoped" if scoped_models else "all"
        self._on_select_callback = on_select
        self._on_select_as_default_callback = on_select_as_default
        self._on_cancel_callback = on_cancel

        self._all_models: list = []
        self._scoped_model_items: list = []
        self._active_models: list = []
        self._filtered_models: list = []
        self._selected_index = 0
        self._error_message: str | None = None
        self._refresh_status_message = "Refreshing model catalogs…"
        self._refresh_status_success = False
        self._scope_text: Text | None = None
        self._scope_hint_text: Text | None = None
        self._refresh_abort_controller = CancelToken()
        self._refresh_timeout: Timeout | None = None
        self._closed = False
        self._focused = False

        # Add top border
        self.add_child(DynamicBorder())
        self.add_child(Spacer(1))

        # Add hint about model filtering
        if scoped_models:
            self._scope_text = Text(self._get_scope_text(), 0, 0)
            self.add_child(self._scope_text)
            self._scope_hint_text = Text(self._get_scope_hint_text(), 0, 0)
            self.add_child(self._scope_hint_text)
        else:
            hint_text = "Only showing models from configured providers. Use /login to add providers."
            self.add_child(Text(theme.fg("warning", hint_text), 0, 0))
        self.add_child(Spacer(1))

        # Create search input
        self._search_input = Input()
        if initial_search_input:
            self._search_input.set_value(initial_search_input)

        def on_submit(_value=None) -> None:
            # Enter on search input selects the first filtered item
            if 0 <= self._selected_index < len(self._filtered_models):
                self._handle_select(self._filtered_models[self._selected_index]["model"])

        self._search_input.on_submit = on_submit
        self.add_child(self._search_input)

        self.add_child(Spacer(1))

        # Create list container
        self._list_container = Container()
        self.add_child(self._list_container)

        self.add_child(Spacer(1))

        # Hint
        if self._on_select_as_default_callback is not None:
            self.add_child(
                Text(
                    theme.fg(
                        "dim",
                        f"  {key_display_text('tui.select.confirm')} to select · "
                        f"{key_display_text('app.models.save')} to set as default · "
                        f"{key_display_text('tui.select.cancel')} to cancel",
                    ),
                    0,
                    0,
                )
            )

        # Add bottom border
        self.add_child(DynamicBorder())

        # Render the current snapshot immediately, then refresh in the
        # background.
        self._load_models_from_snapshot()
        if initial_search_input:
            self._filter_models(initial_search_input)
        else:
            self._update_list()
        self._tui.request_render()
        tonio.spawn.without_tracking(self._refresh_models())

    # Focusable implementation - propagate to search input for IME cursor
    # positioning
    @property
    def focused(self) -> bool:
        return self._focused

    @focused.setter
    def focused(self, value: bool) -> None:
        self._focused = value
        self._search_input.focused = value

    def _load_models_from_snapshot(self) -> None:
        models = [
            {"provider": model.provider, "id": model.id, "model": model}
            for model in self._model_runtime.get_available_snapshot()
        ]
        self._all_models = self._sort_models(models)
        refreshed_scoped = []
        for scoped in self._scoped_models:
            refreshed = self._model_runtime.get_model(scoped["model"].provider, scoped["model"].id)
            refreshed_scoped.append({**scoped, "model": refreshed} if refreshed is not None else scoped)
        self._scoped_models = refreshed_scoped
        self._scoped_model_items = [
            {"provider": scoped["model"].provider, "id": scoped["model"].id, "model": scoped["model"]}
            for scoped in self._scoped_models
        ]
        self._active_models = self._scoped_model_items if self._scope == "scoped" else self._all_models
        self._filtered_models = self._active_models
        current_index = next(
            (i for i, item in enumerate(self._filtered_models) if models_are_equal(self._current_model, item["model"])),
            -1,
        )
        if current_index >= 0:
            self._selected_index = current_index
        else:
            self._selected_index = min(self._selected_index, max(0, len(self._filtered_models) - 1))

    async def _refresh_models(self) -> None:
        timeout_ms = 15_000
        timed_out = False

        def on_timeout() -> None:
            nonlocal timed_out
            timed_out = True
            self._refresh_abort_controller.cancel()

        self._refresh_timeout = Timeout(timeout_ms, on_timeout)
        # Detached: the refresh is awaited here, its outcome applied under the
        # UI state lock, which the list's input handling (and the timeout
        # fire) take too.
        try:
            result = await refresh_model_catalogs(self._model_runtime, self._refresh_abort_controller)
        except Exception as error:
            failure = f"Could not refresh model catalogs: {error}"
            with self._tui.state_lock:
                if not self._closed:
                    self._refresh_status_message = ""
                    self._error_message = "Model refresh timed out; showing cached models." if timed_out else failure
                    self._filter_models(self._search_input.get_value())
                    self._tui.request_render()
        else:
            with self._tui.state_lock:
                if self._closed:
                    return
                self._refresh_status_message = ""
                if result.aborted and timed_out:
                    self._error_message = "Model refresh timed out; showing cached models."
                elif len(result.errors) == 1:
                    provider = next(iter(result.errors))
                    self._error_message = f"Could not refresh {provider}; showing cached models."
                elif len(result.errors) > 1:
                    self._error_message = (
                        f"Could not refresh {len(result.errors)} model catalogs "
                        f"({', '.join(result.errors)}); showing cached models."
                    )
                else:
                    self._error_message = self._model_runtime.get_error()
                    if not self._error_message:
                        self._refresh_status_message = "Model catalogs refreshed."
                        self._refresh_status_success = True
                selected_model = (
                    self._filtered_models[self._selected_index]["model"]
                    if 0 <= self._selected_index < len(self._filtered_models)
                    else None
                )
                self._load_models_from_snapshot()
                # The user may have moved while the refresh was in flight, and the refresh can shift rows.
                self._filter_models(self._search_input.get_value(), selected_model)
                self._tui.request_render()
        finally:
            if self._refresh_timeout is not None:
                self._refresh_timeout.cancel()

    def dispose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._refresh_timeout is not None:
            self._refresh_timeout.cancel()
        self._refresh_abort_controller.cancel()

    def _sort_models(self, models: list) -> list:
        # Sort: current model first, default model second, then by provider.
        def sort_key(item: dict):
            is_current = models_are_equal(self._current_model, item["model"])
            is_default = self._is_default_model(item["model"])
            rank = 0 if is_current else 1 if is_default else 2
            return (rank, item["provider"].lower(), item["provider"])

        return sorted(models, key=sort_key)

    def _is_default_model(self, model) -> bool:
        return (
            self._default_model is not None
            and self._default_model["provider"] == model.provider
            and self._default_model["id"] == model.id
        )

    def _is_default_search(self, query: str) -> bool:
        normalized = query.strip().lower()
        return len(normalized) > 0 and "default".startswith(normalized)

    def _get_scope_text(self) -> str:
        all_text = theme.fg("accent", "all") if self._scope == "all" else theme.fg("muted", "all")
        scoped_text = theme.fg("accent", "scoped") if self._scope == "scoped" else theme.fg("muted", "scoped")
        return f"{theme.fg('muted', 'Scope: ')}{all_text}{theme.fg('muted', ' | ')}{scoped_text}"

    def _get_scope_hint_text(self) -> str:
        return key_hint("tui.input.tab", "scope") + theme.fg("muted", " (all/scoped)")

    def _set_scope(self, scope: str) -> None:
        if self._scope == scope:
            return
        self._scope = scope
        self._active_models = self._scoped_model_items if self._scope == "scoped" else self._all_models
        current_index = next(
            (i for i, item in enumerate(self._active_models) if models_are_equal(self._current_model, item["model"])),
            -1,
        )
        self._selected_index = max(current_index, 0)
        self._filter_models(self._search_input.get_value())
        if self._scope_text is not None:
            self._scope_text.set_text(self._get_scope_text())

    def _filter_models(self, query: str, preferred_model=None) -> None:
        if query:

            def search_text(item: dict) -> str:
                model = item["model"]
                default_text = " default" if self._is_default_model(model) else ""
                base = get_model_selector_search_text(
                    {"id": model.id, "provider": model.provider, "name": model.name, "label": model.label}
                )
                return f"{base}{default_text}"

            filtered = fuzzy_filter(
                self._active_models,
                query,
                search_text,
                lambda item: get_model_search_penalty(item["model"]),
            )
            if self._is_default_search(query):
                default_items = [item for item in self._active_models if self._is_default_model(item["model"])]
                default_keys = {(item["provider"], item["id"]) for item in default_items}
                self._filtered_models = [
                    *default_items,
                    *[item for item in filtered if (item["provider"], item["id"]) not in default_keys],
                ]
            else:
                self._filtered_models = filtered
        else:
            self._filtered_models = self._active_models
        # Keep the preferred model selected if it is still listed. Otherwise, when filtering
        # by a query, move the selector to the top row so the best match is highlighted.
        # When the query is cleared, keep the current position clamped to the (restored) list length.
        preferred_index = (
            next(
                (i for i, item in enumerate(self._filtered_models) if models_are_equal(preferred_model, item["model"])),
                -1,
            )
            if preferred_model is not None
            else -1
        )
        if preferred_index >= 0:
            self._selected_index = preferred_index
        else:
            self._selected_index = 0 if query else min(self._selected_index, max(0, len(self._filtered_models) - 1))
        self._update_list()

    def _update_list(self) -> None:
        # Built into a local list and published in one step: `_refresh_models`
        # runs detached, so a clear-then-repopulate would let a concurrent
        # render see the list container empty (see `Container.set_children`).
        rows: list = []

        start_index = max(
            0,
            min(self._selected_index - _MAX_VISIBLE // 2, len(self._filtered_models) - _MAX_VISIBLE),
        )
        end_index = min(start_index + _MAX_VISIBLE, len(self._filtered_models))

        # Show visible slice of filtered models
        for i in range(start_index, end_index):
            item = self._filtered_models[i]
            is_selected = i == self._selected_index
            is_current = models_are_equal(self._current_model, item["model"])
            default_badge = theme.fg("muted", " · default") if self._is_default_model(item["model"]) else ""

            cursor = theme.fg("accent", "→ ") if is_selected else "  "
            current_marker = theme.fg("accent", "✓ ") if is_current else "  "
            model_text = theme.fg("accent", item["id"]) if is_selected else item["id"]
            name = get_distinct_model_name(item["id"], item["model"].name)
            name_text = theme.fg("muted", f" ({name})") if name else ""
            label_text = theme.fg("muted", f" · {item['model'].label}") if item["model"].label else ""
            provider_badge = theme.fg("muted", f"[{item['provider']}]")
            line = f"{cursor}{current_marker}{model_text}{name_text}{label_text} {provider_badge}{default_badge}"

            rows.append(Text(line, 0, 0))

        # Add scroll indicator if needed
        if start_index > 0 or end_index < len(self._filtered_models):
            scroll_info = theme.fg("muted", f"  ({self._selected_index + 1}/{len(self._filtered_models)})")
            rows.append(Text(scroll_info, 0, 0))

        # Show error message or "no results" if empty
        if self._error_message:
            # Show error in red
            for line in self._error_message.split("\n"):
                rows.append(Text(theme.fg("error", line), 0, 0))
        elif not self._filtered_models:
            rows.append(Text(theme.fg("muted", "  No matching models"), 0, 0))
        else:
            selected = self._filtered_models[self._selected_index]
            rows.append(Spacer(1))
            rows.append(Text(theme.fg("muted", f"  Model Name: {selected['model'].name}"), 0, 0))
        if self._refresh_status_message:
            rows.append(Spacer(1))
            rows.append(
                Text(
                    theme.fg(
                        "success" if self._refresh_status_success else "muted",
                        f"  {self._refresh_status_message}",
                    ),
                    0,
                    0,
                )
            )

        self._list_container.set_children(rows)

    def handle_input(self, key_data: str) -> None:
        kb = get_keybindings()
        page_index = get_select_page_index(kb, key_data, self._selected_index, len(self._filtered_models), _MAX_VISIBLE)
        if kb.matches(key_data, "tui.input.tab"):
            if self._scoped_model_items:
                next_scope = "scoped" if self._scope == "all" else "all"
                self._set_scope(next_scope)
                if self._scope_hint_text is not None:
                    self._scope_hint_text.set_text(self._get_scope_hint_text())
            return
        # Up arrow - wrap to bottom when at top
        if kb.matches(key_data, "tui.select.up"):
            if not self._filtered_models:
                return
            self._selected_index = (
                len(self._filtered_models) - 1 if self._selected_index == 0 else self._selected_index - 1
            )
            self._update_list()
        # Down arrow - wrap to top when at bottom
        elif kb.matches(key_data, "tui.select.down"):
            if not self._filtered_models:
                return
            self._selected_index = (
                0 if self._selected_index == len(self._filtered_models) - 1 else self._selected_index + 1
            )
            self._update_list()
        # Page up/down
        elif page_index is not None:
            if not self._filtered_models:
                return
            self._selected_index = page_index
            self._update_list()
        # Enter
        elif kb.matches(key_data, "tui.select.confirm"):
            if 0 <= self._selected_index < len(self._filtered_models):
                self._handle_select(self._filtered_models[self._selected_index]["model"])
        # Escape or Ctrl+C
        elif kb.matches(key_data, "tui.select.cancel"):
            self.dispose()
            self._on_cancel_callback()
        # Select and save as default
        elif kb.matches(key_data, "app.models.save") and self._on_select_as_default_callback is not None:
            if 0 <= self._selected_index < len(self._filtered_models):
                selected_model = self._filtered_models[self._selected_index]["model"]
                self.dispose()
                self._on_select_as_default_callback(selected_model)
        # Pass everything else to search input. Cursor keys leave the query as it is and must not move the selection.
        else:
            previous_query = self._search_input.get_value()
            self._search_input.handle_input(key_data)
            query = self._search_input.get_value()
            if query != previous_query:
                self._filter_models(query)

    def _handle_select(self, model) -> None:
        self.dispose()
        self._on_select_callback(model)

    def get_search_input(self) -> Input:
        return self._search_input
