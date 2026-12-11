"""Mirror of pi's regressions/5433-extension-oauth-prompt-input.test.ts.

The login dialog an extension's OAuth flow drives must keep every earlier
prompt's rendered value stable once a later prompt is active — a second prompt
must not re-render the first one's answer, or echo its own twice.

pi mocks `openBrowser`; `show_auth` calls it here too, so the auth case swaps
the login dialog's binding for a recorder — without it the suite launches a
real browser tab at the fake URL on every run.
"""

import contextlib
import re
import threading

import pytest

from pidrei.modes.interactive.components import login_dialog as login_dialog_module
from pidrei.modes.interactive.components.login_dialog import LoginDialogComponent
from pidrei.modes.interactive.theme import init_theme
from pidrei.utils.ansi import strip_ansi
from pidrei_ai.auth.types import AuthInfoLink


class _FakeTui:
    def __init__(self) -> None:
        self.state_lock = threading.RLock()

    def request_render(self) -> None:
        pass


@contextlib.contextmanager
def mock_open_browser():
    """pi's `vi.mock(openBrowser)`: record instead of launching. Manual swap —
    hand-rolled swap predating tonio 0.9.14 yield-fixture support."""
    opened: list[str] = []
    original = login_dialog_module.open_browser
    login_dialog_module.open_browser = opened.append
    try:
        yield opened
    finally:
        login_dialog_module.open_browser = original


async def create_dialog() -> LoginDialogComponent:
    await init_theme("dark")
    return LoginDialogComponent(_FakeTui(), "prompt-repro", lambda *_args: None, "Prompt Repro")


def render_dialog(dialog: LoginDialogComponent) -> list[str]:
    # strip_ansi keeps APC sequences, so drop the TUI's zero-width cursor markers (e.g. \x1b_pidrei:fc\x07) first
    rendered = re.sub(r"\x1b_[^\x07]*\x07", "", "\n".join(dialog.render(120)))
    return [line.rstrip() for line in strip_ansi(rendered).split("\n")]


def count_rendered_value(lines: list[str], value: str) -> int:
    return sum(1 for line in lines if line.strip() == f"> {value}")


@pytest.mark.tonio
async def test_keeps_previous_prompt_input_stable_when_a_later_prompt_is_active():
    dialog = await create_dialog()

    first_prompt = dialog.show_prompt("First prompt:", "first-value")
    dialog.handle_input("first-value")
    dialog.handle_input("\n")
    assert await first_prompt == "first-value"

    second_prompt = dialog.show_prompt("Second prompt:")
    dialog.handle_input("second-secret-demo")

    lines = render_dialog(dialog)
    output = "\n".join(lines)
    assert "First prompt:" in output
    assert "Second prompt:" in output
    assert count_rendered_value(lines, "first-value") == 1
    assert count_rendered_value(lines, "second-secret-demo") == 1

    dialog.handle_input("\n")
    assert await second_prompt == "second-secret-demo"


@pytest.mark.tonio
async def test_preserves_auth_instructions_when_showing_a_prompt():
    dialog = await create_dialog()

    with mock_open_browser() as opened:
        dialog.show_auth("https://example.invalid/login", "Authorize the extension")
        dialog.show_prompt("First prompt:").close()

    assert opened == ["https://example.invalid/login"]
    output = "\n".join(render_dialog(dialog))
    assert "https://example.invalid/login" in output
    assert "Authorize the extension" in output
    assert "First prompt:" in output


@pytest.mark.tonio
async def test_preserves_neutral_information_and_links_when_showing_a_prompt():
    dialog = await create_dialog()

    dialog.show_info(
        "Configure credentials outside pidrei.",
        [AuthInfoLink(label="Provider documentation", url="https://example.invalid/docs")],
    )
    dialog.show_prompt("Press Enter to continue:").close()

    output = "\n".join(render_dialog(dialog))
    assert "Configure credentials outside pidrei." in output
    assert "Provider documentation: https://example.invalid/docs" in output
    assert "Press Enter to continue:" in output


@pytest.mark.tonio
async def test_preserves_setup_details_when_showing_a_prompt():
    dialog = await create_dialog()

    dialog.show_details(["AWS credential setup:", "providers.md"])
    dialog.show_prompt("Enter API key:").close()

    output = "\n".join(render_dialog(dialog))
    assert "AWS credential setup:" in output
    assert "providers.md" in output
    assert "Enter API key:" in output


@pytest.mark.tonio
async def test_keeps_previous_manual_input_stable_when_a_later_prompt_is_active():
    dialog = await create_dialog()

    manual_input = dialog.show_manual_input("Paste callback URL:")
    dialog.handle_input("callback-value")
    dialog.handle_input("\n")
    assert await manual_input == "callback-value"

    prompt = dialog.show_prompt("Second prompt:")
    dialog.handle_input("second-secret-demo")

    lines = render_dialog(dialog)
    output = "\n".join(lines)
    assert "Paste callback URL:" in output
    assert "Second prompt:" in output
    assert count_rendered_value(lines, "callback-value") == 1
    assert count_rendered_value(lines, "second-secret-demo") == 1

    dialog.handle_input("\n")
    assert await prompt == "second-secret-demo"
