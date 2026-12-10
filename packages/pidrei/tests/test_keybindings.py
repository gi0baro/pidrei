"""Mirror of pi coding-agent test/keybindings.test.ts.

pi's first case asserts native win32 also gets Windows defaults; pidrei is
POSIX-only and `use_windows_keybindings` has no win32 arm, so that case is
dropped and the `tui.editor.undo` expectation loses its native-Windows
branch. The rest is pi's, including that `WT_SESSION` alone is not WSL.

pi's "keeps ctrl+v as a paste key on WSL" re-imports the module under a
stubbed WSL check. `KEYBINDINGS` is built once at import here too,
and reloading the module in the shared runtime would leave a second
`KEYBINDINGS` behind, so that case is not mirrored; the WSL value is asserted
by "applies the detected defaults consistently" on a WSL host.

WSL detection itself is covered by test_wsl.py; the cases that pass their own
platform and env stub it, so the results do not depend on the host. pi stubs
it for "applies the detected defaults consistently" too, where its re-import
built `KEYBINDINGS` with the stub; here `KEYBINDINGS` was built with the real
check at import, so that case keeps the real check.
"""

import json

import pytest

from pidrei.core import keybindings
from pidrei.core.keybindings import KEYBINDINGS, KeybindingsManager, use_windows_keybindings


class _WslCheck:
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.result = False

    def __call__(self, *args):
        self.calls.append(args)
        return self.result


@pytest.fixture
def wsl_check(monkeypatch):
    fake = _WslCheck()
    monkeypatch.setattr(keybindings, "is_wsl_blocking", fake)
    return fake


def test_uses_windows_keybindings_in_wsl_detected_by_the_shared_wsl_check(wsl_check):
    wsl_check.result = True
    env = {"WSL_DISTRO_NAME": "Ubuntu"}
    assert use_windows_keybindings("linux", env) is True
    assert wsl_check.calls == [("linux", env)]


def test_does_not_use_windows_keybindings_from_wt_session_alone(wsl_check):
    assert use_windows_keybindings("linux", {"WT_SESSION": "session"}) is False


def test_keeps_non_windows_defaults_on_other_platforms(wsl_check):
    assert use_windows_keybindings("linux", {}) is False
    assert use_windows_keybindings("darwin", {}) is False


def test_applies_the_detected_defaults_consistently():
    windows_keybindings = use_windows_keybindings()

    assert KEYBINDINGS["app.clipboard.pasteImage"]["defaultKeys"] == (
        ["alt+v", "ctrl+v"] if windows_keybindings else "ctrl+v"
    )
    assert KEYBINDINGS["tui.altScreen.search"]["defaultKeys"] == ("ctrl+f" if windows_keybindings else "ctrl+shift+f")
    assert KEYBINDINGS["app.message.followUp"]["defaultKeys"] == ("ctrl+q" if windows_keybindings else "alt+enter")
    assert KEYBINDINGS["app.model.cycleBackward"]["defaultKeys"] == ("alt+p" if windows_keybindings else "shift+ctrl+p")
    assert KEYBINDINGS["tui.editor.undo"]["defaultKeys"] == ("alt+z" if windows_keybindings else "ctrl+-")
    assert KEYBINDINGS["tui.altScreen.previousPrompt"]["defaultKeys"] == (
        "ctrl+up" if windows_keybindings else ["ctrl+shift+up", "ctrl+up"]
    )
    assert KEYBINDINGS["tui.altScreen.nextPrompt"]["defaultKeys"] == (
        "ctrl+down" if windows_keybindings else ["ctrl+shift+down", "ctrl+down"]
    )
    assert KEYBINDINGS["app.message.dequeue"]["defaultKeys"] == ("alt+q" if windows_keybindings else "alt+up")


@pytest.mark.tonio
async def test_awaiting_the_manager_reads_the_users_keybindings_over_the_defaults(tmp_path):
    """pidrei-only: `__init__` yields the defaults with no I/O; awaiting the
    manager reads `keybindings.json` on top of them."""
    (tmp_path / "keybindings.json").write_text(json.dumps({"app.models.save": "ctrl+alt+x"}))

    assert KeybindingsManager(str(tmp_path)).get_keys("app.models.save") != ["ctrl+alt+x"]
    assert (await KeybindingsManager(str(tmp_path))).get_keys("app.models.save") == ["ctrl+alt+x"]


@pytest.mark.tonio
async def test_reports_a_parse_error_in_keybindings_json_and_falls_back_to_defaults(tmp_path):
    """The parse message is Python's where pi's is V8's, so only the prefix is
    asserted, as pi's `toMatch` does."""
    path = tmp_path / "keybindings.json"
    path.write_text('{"app.exit": ["ctrl+q"],}\n')
    manager = await KeybindingsManager(str(tmp_path))
    assert manager.get_load_error().startswith(f"Invalid keybindings file {path}: ")
    assert manager.get_keys("app.exit") == ["ctrl+d"]

    path.write_text('{"app.exit": ["ctrl+q"]}\n')
    await manager.reload()
    assert manager.get_load_error() is None
    assert manager.get_keys("app.exit") == ["ctrl+q"]

    path.write_text("[]\n")
    await manager.reload()
    assert manager.get_load_error() == f"Invalid keybindings file {path}: expected a JSON object"
