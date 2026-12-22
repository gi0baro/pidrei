"""Mirror of pi coding-agent src/modes/interactive/components/settings-selector.ts.

``config``/``callbacks`` are camelCase dict records mirroring pi's
SettingsConfig/SettingsCallbacks interfaces.
"""

from pidrei_ai.registry import get_supported_thinking_levels
from pidrei_tui import Container, SettingsList, Spacer, Text, get_capabilities

from ....core.http_config import HTTP_IDLE_TIMEOUT_CHOICES, format_http_idle_timeout_ms
from ....core.settings_defaults import SETTINGS_DEFAULTS
from ....core.settings_manager import CACHE_WARMING_MODES
from ..theme import SYSTEM_THEME_NAME, get_settings_list_theme, parse_auto_theme_setting, theme
from .dynamic_border import DynamicBorder
from .keybinding_hints import key_display_text
from .settings_submenu import SelectSubmenu, SteppedSubmenu


MODEL_PICKER_LAYOUT = {"minPrimaryColumnWidth": 12, "maxPrimaryColumnWidth": 46}

THINKING_DESCRIPTIONS = {
    "off": "No reasoning",
    "minimal": "Very brief reasoning (~1k tokens)",
    "low": "Light reasoning (~2k tokens)",
    "medium": "Moderate reasoning (~8k tokens)",
    "high": "Deep reasoning (~16k tokens)",
    "xhigh": "Extra-high reasoning (~32k tokens)",
    "max": "Maximum reasoning",
}

DEFAULT_PROJECT_TRUST_LABELS = {
    "ask": "Ask",
    "always": "Always trust",
    "never": "Never trust",
}

DEFAULT_PROJECT_TRUST_BY_LABEL = {label: value for value, label in DEFAULT_PROJECT_TRUST_LABELS.items()}


# Toggle settings: `{"key", "label", "description"}` records.
WARNING_TOGGLES = (
    {
        "key": "anthropicExtraUsage",
        "label": "Anthropic extra usage",
        "description": "Warn when Anthropic subscription auth may use paid extra usage",
    },
)

NOTICE_TOGGLES = (
    {
        "key": "cacheMisses",
        "label": "Cache misses",
        "description": "Show a notice when a response re-bills a significant part of the prompt cache",
    },
    {
        "key": "cacheWarming",
        "label": "Cache warming",
        "description": "Show the cost of cache warming requests",
    },
    {
        "key": "compactionCosts",
        "label": "Compaction costs",
        "description": "Show the cost of compactions and branch summaries",
    },
    {
        "key": "reasoningDrops",
        "label": "Reasoning drops",
        "description": "Show a notice when a provider drops reasoning items from a request",
    },
)


class ToggleSettingsSubmenu(Container):
    """A submenu of true/false settings that are stored together in one settings object, such as `warnings`."""

    def __init__(self, toggles, values: dict, defaults: dict, on_change, on_cancel) -> None:
        super().__init__()

        items = []
        for toggle in toggles:
            value = values.get(toggle["key"])
            items.append(
                {
                    "id": toggle["key"],
                    "label": toggle["label"],
                    "description": toggle["description"],
                    "currentValue": "true" if (value if value is not None else defaults[toggle["key"]]) else "false",
                    "values": ["true", "false"],
                }
            )

        self._settings_list = SettingsList(
            items,
            min(len(items), 10),
            get_settings_list_theme(),
            # Item ids are the toggle keys.
            lambda item_id, new_value: on_change(item_id, new_value == "true"),
            on_cancel,
        )

        self.add_child(self._settings_list)

    def handle_input(self, data: str) -> None:
        self._settings_list.handle_input(data)


CLEAR_OVERRIDE_VALUE = "__clear__"


def _model_setting_key(model) -> str:
    return f"{model.provider}/{model.id}"


def _model_display_label(model) -> str:
    return f"{model.id} [{model.provider}]"


def _model_thinking_overrides_summary(overrides: dict) -> str:
    count = len(overrides)
    return "none" if count == 0 else f"{count} configured"


def _model_item_label(model) -> str:
    return f"{model.id} {theme.fg('muted', f'[{model.provider}]')}"


def _theme_items(available_themes: list, current_theme: str) -> list:
    return [
        {
            "value": name,
            "label": f"{'✓ ' if name == current_theme else '  '}{name}",
            **({"description": "Theme created from your terminal's colors"} if name == SYSTEM_THEME_NAME else {}),
        }
        for name in available_themes
    ]


AUTOMATIC_THEME_VALUE = "/"


def _single_mode_theme_items(available_themes: list, current_theme: str) -> list:
    """The system theme comes first, then automatic mode, then the remaining themes."""
    items = _theme_items(available_themes, current_theme)
    system = [item for item in items if item["value"] == SYSTEM_THEME_NAME][:1]
    if system:
        items.remove(system[0])
    return [
        *system,
        {
            "value": AUTOMATIC_THEME_VALUE,
            "label": "  automatic",
            "description": "Use separate themes for light and dark terminal appearance",
        },
        *items,
    ]


def _preferred_theme(available_themes: list, preferred: str | None, fallback: str) -> str:
    if preferred and preferred in available_themes:
        return preferred
    if fallback in available_themes:
        return fallback
    return available_themes[0] if available_themes else fallback


def _default_automatic_themes(current_theme_setting: str, available_themes: list) -> dict:
    auto_theme = parse_auto_theme_setting(current_theme_setting)
    if auto_theme:
        return auto_theme

    current_fixed_theme = None if "/" in current_theme_setting else current_theme_setting
    theme_name = _preferred_theme(available_themes, current_fixed_theme, SYSTEM_THEME_NAME)
    return {"lightTheme": theme_name, "darkTheme": theme_name}


class ThemeSubmenu(Container):
    def __init__(
        self,
        current_theme_setting: str,
        terminal_theme: str,
        available_themes: list,
        callbacks: dict,
        on_done,
    ) -> None:
        super().__init__()
        self._callbacks = callbacks
        self._available_themes = available_themes
        self._terminal_theme = terminal_theme
        self._on_done = on_done
        self._original_theme_setting = current_theme_setting
        self._input_component = None
        auto_theme = parse_auto_theme_setting(current_theme_setting)
        automatic_themes = _default_automatic_themes(current_theme_setting, available_themes)
        fixed_theme = None if (auto_theme or "/" in current_theme_setting) else current_theme_setting
        self._mode = "automatic" if auto_theme else "single"
        self._light_theme = automatic_themes["lightTheme"]
        self._dark_theme = automatic_themes["darkTheme"]
        self._single_theme = _preferred_theme(
            available_themes,
            fixed_theme if fixed_theme is not None else (self._get_active_automatic_theme() if auto_theme else None),
            SYSTEM_THEME_NAME,
        )

        if self._mode == "automatic":
            self._show_automatic_menu()
        else:
            self._show_single_menu()

    def handle_input(self, data: str) -> None:
        if self._input_component is not None:
            handle = getattr(self._input_component, "handle_input", None)
            if handle is not None:
                handle(data)

    def _preview(self, value: str) -> None:
        on_theme_preview = self._callbacks.get("onThemePreview")
        if on_theme_preview is not None:
            on_theme_preview(value)

    def _set_content(self, render_component, input_component=None) -> None:
        self.clear()
        self.add_child(render_component)
        self._input_component = input_component if input_component is not None else render_component

    def _show_single_menu(self) -> None:
        self._mode = "single"

        def on_select(value: str) -> None:
            if value == AUTOMATIC_THEME_VALUE:
                self._mode = "automatic"
                self._preview(self._get_theme_setting())
                self._show_automatic_menu()
                return

            self._single_theme = value
            self._apply(value)

        def on_selection_change(value: str) -> None:
            self._preview(self._get_automatic_theme_setting() if value == AUTOMATIC_THEME_VALUE else value)

        menu = SelectSubmenu(
            "Theme",
            "Select a theme, or choose automatic to follow terminal appearance.",
            _single_mode_theme_items(self._available_themes, self._single_theme),
            self._single_theme,
            on_select,
            lambda: self._cancel(),
            on_selection_change,
        )
        self._set_content(menu)

    def _show_automatic_menu(self) -> None:
        self._mode = "automatic"
        content = Container()
        content.add_child(Text(theme.bold(theme.fg("accent", "Automatic Theme")), 0, 0))
        content.add_child(Spacer(1))
        content.add_child(Text(theme.fg("muted", "Choose themes for terminal light and dark appearance."), 0, 0))
        content.add_child(Text(theme.fg("muted", "Light/dark detection requires terminal support."), 0, 0))
        content.add_child(Spacer(1))

        def light_submenu(current_value, done):
            def on_select(value: str) -> None:
                self._light_theme = value
                self._preview(self._get_theme_setting())
                done(value)

            return self._create_theme_select(
                "Light Theme",
                "Select the theme to use for light terminal appearance",
                current_value,
                done,
                on_select,
            )

        def dark_submenu(current_value, done):
            def on_select(value: str) -> None:
                self._dark_theme = value
                self._preview(self._get_theme_setting())
                done(value)

            return self._create_theme_select(
                "Dark Theme",
                "Select the theme to use for dark terminal appearance",
                current_value,
                done,
                on_select,
            )

        items = [
            {
                "id": "light-theme",
                "label": "Light theme",
                "description": "Theme to use in automatic mode when the terminal is light",
                "currentValue": self._light_theme,
                "submenu": light_submenu,
            },
            {
                "id": "dark-theme",
                "label": "Dark theme",
                "description": "Theme to use in automatic mode when the terminal is dark",
                "currentValue": self._dark_theme,
                "submenu": dark_submenu,
            },
            {
                "id": "apply",
                "label": "Apply",
                "description": "Save and go back",
                "currentValue": "save and go back",
                "values": ["save and go back"],
            },
            {
                "id": "single-mode",
                "label": "Change mode",
                "description": "Switch to one theme for light and dark",
                "currentValue": "switch to single theme",
                "values": ["switch to single theme"],
            },
        ]

        def handle_change(item_id: str, _new_value: str) -> None:
            if item_id == "single-mode":
                self._mode = "single"
                self._single_theme = self._get_active_automatic_theme()
                self._preview(self._single_theme)
                self._show_single_menu()
            elif item_id == "apply":
                self._apply(self._get_automatic_theme_setting())

        settings_list = SettingsList(
            items,
            min(len(items), 10),
            get_settings_list_theme(),
            handle_change,
            lambda: self._cancel(),
        )
        content.add_child(settings_list)
        self._set_content(content, settings_list)

    def _create_theme_select(self, title: str, description: str, current_value: str, done, on_select) -> SelectSubmenu:
        def on_cancel() -> None:
            self._preview(self._get_theme_setting())
            done()

        return SelectSubmenu(
            title,
            description,
            _theme_items(self._available_themes, current_value),
            current_value,
            on_select,
            on_cancel,
            lambda value: self._preview(value),
        )

    def _get_theme_setting(self) -> str:
        return self._get_automatic_theme_setting() if self._mode == "automatic" else self._single_theme

    def _get_active_automatic_theme(self) -> str:
        return self._light_theme if self._terminal_theme == "light" else self._dark_theme

    def _get_automatic_theme_setting(self) -> str:
        return f"{self._light_theme}/{self._dark_theme}"

    def _apply(self, theme_setting: str) -> None:
        self._on_done(theme_setting)

    def _cancel(self) -> None:
        self._preview(self._original_theme_setting)
        self._on_done()


def _make_model_thinking_submenu(config: dict, callbacks: dict, current_model_thinking_levels: dict):
    """Build the "Default thinking level per model" submenu opener.

    pi keeps this inline in the constructor; here it lives at module scope so
    the constructor stays under the project's complexity budget. The mutable
    `current_model_thinking_levels` is shared with the caller so the item's
    summary value and the option descriptions stay in step with the edits.
    """
    default_model_by_value = {_model_setting_key(model): model for model in config["availableDefaultModels"]}
    current_default_model_key = config["defaultModel"] if config["defaultModel"] in default_model_by_value else None
    current_model_key = _model_setting_key(config["currentModel"]) if config.get("currentModel") else None

    def submenu(_current_value, done):
        def model_options(_context) -> list:
            def sort_key(model):
                key = _model_setting_key(model)
                # pi's comparator returns -1/1 for the current and default
                # models before falling back to provider order; the same
                # ordering as a sort key, with the provider as the tiebreak.
                rank = 0 if key == current_model_key else 1 if key == current_default_model_key else 2
                provider = model.provider if rank == 2 else ""
                return (rank, provider.lower(), provider)

            sorted_models = sorted(config["availableDefaultModels"], key=sort_key)
            items = [
                {
                    "value": _model_setting_key(model),
                    "label": _model_item_label(model),
                    "description": current_model_thinking_levels.get(_model_setting_key(model)),
                }
                for model in sorted_models
            ]
            if not items:
                items.append(
                    {
                        "value": "__none__",
                        "label": "No models available",
                        "description": "Log in to a provider or configure an API key first",
                    }
                )
            return items

        def level_title(context) -> str:
            model = default_model_by_value.get(context["model"])
            target = _model_display_label(model) if model is not None else context["model"]
            return f"Thinking Level for {target}"

        def level_options(context) -> list:
            model = default_model_by_value.get(context["model"])
            if model is None:
                return []
            levels = get_supported_thinking_levels(model) if model.reasoning else ["off"]
            active_level = current_model_thinking_levels.get(context["model"])
            items = [
                {
                    "value": level,
                    "label": f"{'✓ ' if level == active_level else '  '}{level}",
                    "description": THINKING_DESCRIPTIONS[level],
                }
                for level in levels
            ]
            if current_model_thinking_levels.get(context["model"]) is not None:
                items.append(
                    {
                        "value": CLEAR_OVERRIDE_VALUE,
                        "label": "  (clear override)",
                        "description": f"Revert to global default ({config['thinkingLevel']})",
                    }
                )
            return items

        steps = [
            {
                "key": "model",
                "title": "Per-Model Thinking Level",
                "description": "Select a model to configure",
                "options": model_options,
                "preselect": lambda _context: current_model_key or current_default_model_key,
                "searchable": True,
                "layout": MODEL_PICKER_LAYOUT,
            },
            {
                "key": "level",
                "title": level_title,
                "description": "Select default thinking level for this model",
                "options": level_options,
                "preselect": lambda context: current_model_thinking_levels.get(context["model"]),
            },
        ]

        def on_complete(selections: dict) -> None:
            model = default_model_by_value.get(selections["model"])
            if model is None:
                return
            if selections["level"] == CLEAR_OVERRIDE_VALUE:
                callbacks["onModelThinkingLevelRemove"](model.provider, model.id)
                current_model_thinking_levels.pop(selections["model"], None)
            else:
                callbacks["onModelThinkingLevelChange"](model.provider, model.id, selections["level"])
                current_model_thinking_levels[selections["model"]] = selections["level"]

        def on_cancel() -> None:
            done(_model_thinking_overrides_summary(current_model_thinking_levels))

        return SteppedSubmenu(steps, on_complete, on_cancel, {"loop": True})

    return submenu


class SettingsSelectorComponent(Container):
    """Main settings selector component."""

    def __init__(self, config: dict, callbacks: dict) -> None:
        super().__init__()

        supports_images = get_capabilities()["images"]
        follow_up_key = key_display_text("app.message.followUp")
        cycle_thinking_key = key_display_text("app.thinking.cycle")
        current_warnings = dict(config["warnings"])
        current_notices = dict(config["notices"])
        current_model_thinking_levels = dict(config["modelThinkingLevels"])
        model_thinking_submenu = _make_model_thinking_submenu(config, callbacks, current_model_thinking_levels)

        def warnings_submenu(_current_value, done):
            def on_change(key: str, value: bool) -> None:
                nonlocal current_warnings
                current_warnings = {**current_warnings, key: value}
                callbacks["onWarningsChange"](current_warnings)

            return ToggleSettingsSubmenu(
                WARNING_TOGGLES, current_warnings, SETTINGS_DEFAULTS["warnings"], on_change, lambda: done()
            )

        def notices_submenu(_current_value, done):
            def on_change(key: str, shown: bool) -> None:
                nonlocal current_notices
                current_notices = {**current_notices, key: shown}
                callbacks["onNoticeChange"](key, shown)

            return ToggleSettingsSubmenu(
                NOTICE_TOGGLES, current_notices, SETTINGS_DEFAULTS["notices"], on_change, lambda: done()
            )

        def theme_submenu(current_value, done):
            return ThemeSubmenu(current_value, config["terminalTheme"], config["availableThemes"], callbacks, done)

        items = [
            {
                "id": "autocompact",
                "label": "Auto-compact",
                "description": "Automatically compact context when it gets too large",
                "currentValue": "true" if config["autoCompact"] else "false",
                "values": ["true", "false"],
            },
            {
                "id": "steering-mode",
                "label": "Steering mode",
                "description": (
                    "Enter while streaming queues steering messages. 'one-at-a-time': deliver one, "
                    "wait for response. 'all': deliver all at once."
                ),
                "currentValue": config["steeringMode"],
                "values": ["one-at-a-time", "all"],
            },
            {
                "id": "follow-up-mode",
                "label": "Follow-up mode",
                "description": (
                    f"{follow_up_key} queues follow-up messages until agent stops. 'one-at-a-time': "
                    "deliver one, wait for response. 'all': deliver all at once."
                ),
                "currentValue": config["followUpMode"],
                "values": ["one-at-a-time", "all"],
            },
            {
                "id": "transport",
                "label": "Transport",
                "description": "Preferred transport for providers that support multiple transports",
                "currentValue": config["transport"],
                "values": ["sse", "websocket", "websocket-cached", "auto"],
            },
            {
                "id": "http-idle-timeout",
                "label": "HTTP idle timeout",
                "description": (
                    "Maximum idle gap while waiting for HTTP headers or body chunks. Disable for "
                    "local models that pause longer than five minutes."
                ),
                "currentValue": format_http_idle_timeout_ms(config["httpIdleTimeoutMs"]),
                "values": [choice["label"] for choice in HTTP_IDLE_TIMEOUT_CHOICES],
            },
            {
                "id": "cache-warming-mode",
                "label": "Cache warming",
                "description": (
                    "off; streaming while the agent runs; idle also between runs while continuation stays profitable"
                ),
                "currentValue": config["cacheWarmingMode"],
                "values": list(CACHE_WARMING_MODES),
            },
            {
                "id": "hide-thinking",
                "label": "Hide thinking",
                "description": "Hide thinking blocks in assistant responses",
                "currentValue": "true" if config["hideThinkingBlock"] else "false",
                "values": ["true", "false"],
            },
            {
                "id": "show-link-urls",
                "label": "Show link URLs",
                "description": "Print link targets after link text, also when the terminal makes links clickable",
                "currentValue": "true" if config["showLinkUrls"] else "false",
                "values": ["true", "false"],
            },
            {
                "id": "collapse-changelog",
                "label": "Collapse changelog",
                "description": "Show condensed changelog after updates",
                "currentValue": "true" if config["collapseChangelog"] else "false",
                "values": ["true", "false"],
            },
            {
                "id": "quiet-startup",
                "label": "Quiet startup",
                "description": "Disable verbose printing at startup (header: keep only the startup header)",
                "currentValue": (
                    "header" if config["quietStartup"] == "header" else "true" if config["quietStartup"] else "false"
                ),
                "values": ["true", "header", "false"],
            },
            {
                "id": "default-project-trust",
                "label": "Default project trust",
                "description": "Fallback behavior when no extension or saved trust decision decides project trust",
                "currentValue": DEFAULT_PROJECT_TRUST_LABELS[config["defaultProjectTrust"]],
                "values": list(DEFAULT_PROJECT_TRUST_LABELS.values()),
            },
            {
                "id": "double-escape-action",
                "label": "Double-escape action",
                "description": "Action when pressing Escape twice with empty editor",
                "currentValue": config["doubleEscapeAction"],
                "values": ["tree", "fork", "none"],
            },
            {
                "id": "tree-filter-mode",
                "label": "Tree filter mode",
                "description": "Default filter when opening /tree",
                "currentValue": config["treeFilterMode"],
                "values": ["default", "no-tools", "user-only", "labeled-only", "all"],
            },
            {
                "id": "warnings",
                "label": "Warnings",
                "description": "Enable or disable individual warnings",
                "currentValue": "configure",
                "submenu": warnings_submenu,
            },
            {
                "id": "notices",
                "label": "Notices",
                "description": "Notices about cache misses, cache warming, compaction costs and dropped reasoning",
                "currentValue": "configure",
                "submenu": notices_submenu,
            },
            {
                "id": "model-thinking",
                "label": "Default thinking level per model",
                "description": (
                    f"Override the default thinking level for specific models. {cycle_thinking_key} cycles in-session."
                ),
                "currentValue": _model_thinking_overrides_summary(current_model_thinking_levels),
                "submenu": model_thinking_submenu,
            },
            {
                "id": "tui-mode",
                "label": "TUI mode",
                "description": "Interface layout; regular mode uses the terminal's normal scrollback",
                "currentValue": config["tuiMode"],
                "values": ["regular", "fullscreen"],
            },
            {
                "id": "fullscreen-exit-output",
                "label": "Fullscreen exit output",
                "description": "Print the transcript or only a session resume hint when exiting fullscreen mode",
                "currentValue": config["fullscreenExitOutput"],
                "values": ["transcript", "resume-hint"],
            },
            {
                "id": "fullscreen-scrollbar",
                "label": "Fullscreen scrollbar",
                "description": "Scrollbar behavior in fullscreen mode; has no effect in regular mode",
                "currentValue": config["fullscreenScrollbar"],
                "values": ["auto", "always", "hidden"],
            },
            {
                "id": "fullscreen-copy-on-select",
                "label": "Fullscreen copy on select",
                "description": (
                    "Automatically copy selected text in fullscreen mode; disable to copy selections with "
                    f"{key_display_text('app.message.copy')}"
                ),
                "currentValue": "true" if config["fullscreenCopyOnSelect"] else "false",
                "values": ["true", "false"],
            },
            {
                "id": "fullscreen-wheel-scroll-lines",
                "label": "Fullscreen wheel scrolling",
                "description": (
                    "Lines per mouse-wheel event in fullscreen mode; "
                    "'auto' speeds up fast wheel spins where the terminal does not"
                ),
                "currentValue": str(config["fullscreenWheelScrollLines"]),
                "values": [
                    "auto",
                    *(
                        str(lines)
                        for lines in sorted(
                            {1, 2, 3, 5, 10, config["fullscreenWheelScrollLines"]} - {"auto"},
                        )
                    ),
                ],
            },
            {
                "id": "theme",
                "label": "Theme",
                "description": "Color theme for the interface",
                "currentValue": config["currentTheme"],
                "submenu": theme_submenu,
            },
        ]

        # Only show image toggle if terminal supports it
        if supports_images:
            # Insert after autocompact
            items.insert(
                1,
                {
                    "id": "show-images",
                    "label": "Show images",
                    "description": "Render images inline in terminal",
                    "currentValue": "true" if config["showImages"] else "false",
                    "values": ["true", "false"],
                },
            )
            items.insert(
                2,
                {
                    "id": "image-width-cells",
                    "label": "Image width",
                    "description": "Preferred inline image width in terminal cells",
                    "currentValue": str(config["imageWidthCells"]),
                    "values": ["60", "80", "120"],
                },
            )

        # Image auto-resize toggle (always available, affects both attached
        # and read images)
        items.insert(
            3 if supports_images else 1,
            {
                "id": "auto-resize-images",
                "label": "Auto-resize images",
                "description": "Resize large images to 2000x2000 max for better model compatibility",
                "currentValue": "true" if config["autoResizeImages"] else "false",
                "values": ["true", "false"],
            },
        )

        def insert_after(anchor_id: str, item: dict) -> None:
            anchor_index = next(i for i, entry in enumerate(items) if entry["id"] == anchor_id)
            items.insert(anchor_index + 1, item)

        # Block images toggle (always available, insert after auto-resize-images)
        insert_after(
            "auto-resize-images",
            {
                "id": "block-images",
                "label": "Block images",
                "description": "Prevent images from being sent to LLM providers",
                "currentValue": "true" if config["blockImages"] else "false",
                "values": ["true", "false"],
            },
        )

        # Skill commands toggle (insert after block-images)
        insert_after(
            "block-images",
            {
                "id": "skill-commands",
                "label": "Skill commands",
                "description": "Register skills as /skill:name commands",
                "currentValue": "true" if config["enableSkillCommands"] else "false",
                "values": ["true", "false"],
            },
        )

        # Hardware cursor toggle (insert after skill-commands)
        insert_after(
            "skill-commands",
            {
                "id": "show-hardware-cursor",
                "label": "Show hardware cursor",
                "description": "Use the terminal cursor instead of PiDrei's drawn cursor",
                "currentValue": "true" if config["showHardwareCursor"] else "false",
                "values": ["true", "false"],
            },
        )

        # Editor padding toggle (insert after show-hardware-cursor)
        insert_after(
            "show-hardware-cursor",
            {
                "id": "editor-padding",
                "label": "Editor padding",
                "description": "Horizontal padding for input editor (0-3)",
                "currentValue": str(config["editorPaddingX"]),
                "values": ["0", "1", "2", "3"],
            },
        )

        # Output padding toggle (insert after editor-padding)
        insert_after(
            "editor-padding",
            {
                "id": "output-padding",
                "label": "Output padding",
                "description": "Horizontal padding for messages, tool output, and command output",
                "currentValue": str(config["outputPad"]),
                "values": ["0", "1"],
            },
        )

        # Autocomplete max visible toggle (insert after output-padding)
        insert_after(
            "output-padding",
            {
                "id": "autocomplete-max-visible",
                "label": "Autocomplete max items",
                "description": "Max visible items in autocomplete dropdown (3-20)",
                "currentValue": str(config["autocompleteMaxVisible"]),
                "values": ["3", "5", "7", "10", "15", "20"],
            },
        )

        # Clear on shrink toggle (insert after autocomplete-max-visible)
        insert_after(
            "autocomplete-max-visible",
            {
                "id": "clear-on-shrink",
                "label": "Clear on shrink",
                "description": "Clear empty rows when content shrinks (may cause flicker)",
                "currentValue": "true" if config["clearOnShrink"] else "false",
                "values": ["true", "false"],
            },
        )

        # Terminal progress toggle (insert after clear-on-shrink)
        insert_after(
            "clear-on-shrink",
            {
                "id": "terminal-progress",
                "label": "Terminal progress",
                "description": "Show OSC 9;4 progress indicators in the terminal tab bar",
                "currentValue": "true" if config["showTerminalProgress"] else "false",
                "values": ["true", "false"],
            },
        )

        # Add borders
        self.add_child(DynamicBorder())

        def handle_change(item_id: str, new_value: str) -> None:
            if item_id == "autocompact":
                callbacks["onAutoCompactChange"](new_value == "true")
            elif item_id == "show-images":
                callbacks["onShowImagesChange"](new_value == "true")
            elif item_id == "image-width-cells":
                callbacks["onImageWidthCellsChange"](int(new_value))
            elif item_id == "auto-resize-images":
                callbacks["onAutoResizeImagesChange"](new_value == "true")
            elif item_id == "block-images":
                callbacks["onBlockImagesChange"](new_value == "true")
            elif item_id == "skill-commands":
                callbacks["onEnableSkillCommandsChange"](new_value == "true")
            elif item_id == "steering-mode":
                callbacks["onSteeringModeChange"](new_value)
            elif item_id == "follow-up-mode":
                callbacks["onFollowUpModeChange"](new_value)
            elif item_id == "transport":
                callbacks["onTransportChange"](new_value)
            elif item_id == "http-idle-timeout":
                choice = next((item for item in HTTP_IDLE_TIMEOUT_CHOICES if item["label"] == new_value), None)
                if choice is not None:
                    callbacks["onHttpIdleTimeoutMsChange"](choice["timeout_ms"])
            elif item_id == "cache-warming-mode":
                callbacks["onCacheWarmingModeChange"](new_value)
            elif item_id == "hide-thinking":
                callbacks["onHideThinkingBlockChange"](new_value == "true")
            elif item_id == "show-link-urls":
                callbacks["onShowLinkUrlsChange"](new_value == "true")
            elif item_id == "collapse-changelog":
                callbacks["onCollapseChangelogChange"](new_value == "true")
            elif item_id == "quiet-startup":
                callbacks["onQuietStartupChange"]("header" if new_value == "header" else new_value == "true")
            elif item_id == "default-project-trust":
                default_project_trust = DEFAULT_PROJECT_TRUST_BY_LABEL.get(new_value)
                if default_project_trust:
                    callbacks["onDefaultProjectTrustChange"](default_project_trust)
            elif item_id == "double-escape-action":
                callbacks["onDoubleEscapeActionChange"](new_value)
            elif item_id == "tree-filter-mode":
                callbacks["onTreeFilterModeChange"](new_value)
            elif item_id == "show-hardware-cursor":
                callbacks["onShowHardwareCursorChange"](new_value == "true")
            elif item_id == "editor-padding":
                callbacks["onEditorPaddingXChange"](int(new_value))
            elif item_id == "output-padding":
                callbacks["onOutputPadChange"](0 if new_value == "0" else 1)
            elif item_id == "autocomplete-max-visible":
                callbacks["onAutocompleteMaxVisibleChange"](int(new_value))
            elif item_id == "clear-on-shrink":
                callbacks["onClearOnShrinkChange"](new_value == "true")
            elif item_id == "terminal-progress":
                callbacks["onShowTerminalProgressChange"](new_value == "true")
            elif item_id == "tui-mode":
                callbacks["onTuiModeChange"](new_value)
            elif item_id == "fullscreen-exit-output":
                callbacks["onFullscreenExitOutputChange"](new_value)
            elif item_id == "fullscreen-scrollbar":
                callbacks["onFullscreenScrollbarChange"](new_value)
            elif item_id == "fullscreen-copy-on-select":
                callbacks["onFullscreenCopyOnSelectChange"](new_value == "true")
            elif item_id == "fullscreen-wheel-scroll-lines":
                callbacks["onFullscreenWheelScrollLinesChange"](new_value if new_value == "auto" else int(new_value))
            elif item_id == "theme":
                callbacks["onThemeChange"](new_value)

        self._settings_list = SettingsList(
            items,
            10,
            get_settings_list_theme(),
            handle_change,
            callbacks["onCancel"],
            {"enableSearch": True},
        )

        self.add_child(self._settings_list)
        self.add_child(DynamicBorder())

    def get_settings_list(self) -> SettingsList:
        return self._settings_list
