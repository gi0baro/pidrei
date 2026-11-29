"""Mirror of pi coding-agent test/extension-editor.test.ts."""

import sys
from pathlib import Path

import pytest

from pidrei.core.keybindings import KeybindingsManager
from pidrei.modes.interactive.components.extension_editor import ExtensionEditorComponent
from pidrei.modes.interactive.theme import init_theme
from pidrei_tui import set_keybindings, strip_terminal_sequences
from pidrei_tui.tui_main_screen import TuiMainScreen


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tui" / "tests"))
from virtual_terminal import VirtualTerminal


@pytest.fixture(autouse=True)
async def _restore_keybindings(request):
    await init_theme("dark")
    request.addfinalizer(lambda: set_keybindings(KeybindingsManager.in_memory()))


# ExtensionEditorComponent hint


@pytest.mark.tonio
async def test_names_the_key_that_submits_the_editor():
    keybindings = KeybindingsManager.in_memory({"tui.input.submit": "ctrl+s"})
    set_keybindings(keybindings)
    submitted: list[str] = []
    component = ExtensionEditorComponent(
        TuiMainScreen(VirtualTerminal()),
        keybindings,
        "Title",
        "text",
        submitted.append,
        lambda: None,
    )

    output = strip_terminal_sequences("\n".join(component.render(120)))
    assert "ctrl+s submit" in output

    component.handle_input("\x1b[115;5u")  # ctrl+s (Kitty keyboard protocol)
    assert submitted == ["text"]
