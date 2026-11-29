"""Mirror of pi tui test/settings-list.test.ts."""

import re

import pytest

from pidrei_tui.components.settings_list import SettingsList
from pidrei_tui.keybindings import TUI_KEYBINDINGS, KeybindingsManager, get_keybindings, set_keybindings


TEST_THEME = {
    # label/value also take the selected flag here; pi's SettingsListTheme
    # types them as `(text, selected?) => string` and its test omits the arg.
    "label": lambda text, selected=False: text,
    "value": lambda text, selected=False: text,
    "description": lambda text: text,
    "cursor": "> ",
    "hint": lambda text: text,
}

ITEMS = [{"id": "tui-mode", "label": "TUI mode", "currentValue": "regular", "values": ["regular", "fullscreen"]}]


def _make_list(changes: list[dict]) -> SettingsList:
    def on_change(item_id, value) -> None:
        changes.append({"id": item_id, "value": value})

    def on_cancel() -> None:
        pass

    return SettingsList([dict(item) for item in ITEMS], 10, TEST_THEME, on_change, on_cancel, {"enableSearch": True})


@pytest.mark.tonio
async def test_includes_spaces_in_an_active_search_instead_of_changing_the_selected_setting():
    changes: list[dict] = []
    settings_list = _make_list(changes)

    for character in "TUI mode":
        settings_list.handle_input(character)

    assert changes == []
    assert re.search("TUI mode", settings_list.render(80)[0])

    settings_list.handle_input("\r")
    assert changes == [{"id": "tui-mode", "value": "fullscreen"}]


@pytest.mark.tonio
async def test_keeps_the_selection_when_a_cursor_key_leaves_the_query_unchanged():
    changes: list[dict] = []

    def on_change(item_id, value) -> None:
        changes.append({"id": item_id, "value": value})

    settings_list = SettingsList(
        [
            {"id": label, "label": label, "currentValue": "off", "values": ["off", "on"]}
            for label in ["Alpha mode", "Beta mode", "Other"]
        ],
        10,
        TEST_THEME,
        on_change,
        lambda: None,
        {"enableSearch": True},
    )

    # Line 0 is the search input; the selected setting is the row with the cursor below it.
    def selected_row() -> str | None:
        return next((line for line in settings_list.render(80)[1:] if line.startswith("> ")), None)

    for character in "mode":
        settings_list.handle_input(character)
    settings_list.handle_input("\x1b[B")
    browsed = selected_row()
    settings_list.handle_input("\x1b[D")  # Left
    settings_list.handle_input("\x1b[H")  # Home

    assert browsed is not None
    assert selected_row() == browsed
    settings_list.handle_input("\r")
    assert len(changes) == 1
    assert changes[0]["id"] in browsed


@pytest.mark.tonio
async def test_keeps_space_as_a_change_shortcut_before_a_search_query_is_entered():
    changes: list[dict] = []
    settings_list = _make_list(changes)

    settings_list.handle_input(" ")

    assert changes == [{"id": "tui-mode", "value": "fullscreen"}]


def test_moves_by_one_visible_page_with_selection_page_keys():
    # #7629
    settings_list = SettingsList(
        [{"id": f"setting-{index}", "label": f"Setting {index}", "currentValue": str(index)} for index in range(12)],
        5,
        TEST_THEME,
        lambda *args: None,
        lambda: None,
    )

    settings_list.handle_input("\x1b[6~")
    assert re.search("> Setting 5", "\n".join(settings_list.render(80)))
    settings_list.handle_input("\x1b[6~")
    settings_list.handle_input("\x1b[6~")
    assert re.search("> Setting 11", "\n".join(settings_list.render(80)))
    settings_list.handle_input("\x1b[5~")
    assert re.search("> Setting 6", "\n".join(settings_list.render(80)))


def test_names_the_configured_select_keys_in_the_hint():
    previous_keybindings = get_keybindings()
    set_keybindings(
        KeybindingsManager(TUI_KEYBINDINGS, {"tui.select.confirm": "ctrl+y", "tui.select.cancel": "ctrl+q"})
    )
    try:
        settings_list = SettingsList([dict(item) for item in ITEMS], 10, TEST_THEME, lambda *args: None, lambda: None)

        assert re.search(r"ctrl\+y/space to change · ctrl\+q to cancel", "\n".join(settings_list.render(80)))
    finally:
        set_keybindings(previous_keybindings)
