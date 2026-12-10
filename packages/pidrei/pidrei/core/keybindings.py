"""Mirror of pi coding-agent src/core/keybindings.ts.

App-level keybinding definitions layered over the tui defaults, plus the
legacy config-name migration and the file-backed KeybindingsManager.
POSIX-only: pi's native-win32 default-key variants are not ported. Its WSL
variants are, because WSL is Linux: a Windows terminal eats the same chords
there, and `use_windows_keybindings` is pi's detector minus the win32 arm.
"""

import json
import os
import sys
from collections.abc import Mapping

import jsonschema
from tonio.colored import fs

from pidrei_tui.keybindings import TUI_KEYBINDINGS, KeybindingsManager as TuiKeybindingsManager

from ..config import get_agent_dir
from ..utils.text import strip_bom
from ..utils.wsl import is_wsl_blocking
from .key_id_schema import RUNTIME_KEYBINDING_VALUE_SCHEMA


_DARWIN = sys.platform == "darwin"


def use_windows_keybindings(platform: str = sys.platform, env: Mapping[str, str] = os.environ) -> bool:
    """Whether a Windows terminal is intercepting chords (pi #8372).

    pi also returns True on native win32; that arm is dropped here. WSL is
    detected by the shared WSL check rather than `WT_SESSION`, which any
    Windows Terminal tab exports even for a plain Linux SSH session.

    The check may read `/proc/version`; it runs once at import, before the
    runtime starts.
    """
    return is_wsl_blocking(platform, env)


_WINDOWS_KEYBINDINGS = use_windows_keybindings()

KEYBINDINGS = {
    **TUI_KEYBINDINGS,
    "tui.editor.undo": {
        **TUI_KEYBINDINGS["tui.editor.undo"],
        # `ctrl+z` is pi's native-Windows default; on WSL it has to stay free
        # for app.suspend, so WSL gets `alt+z`.
        "defaultKeys": "alt+z" if _WINDOWS_KEYBINDINGS else "ctrl+-",
    },
    "tui.altScreen.previousPrompt": {
        **TUI_KEYBINDINGS["tui.altScreen.previousPrompt"],
        "defaultKeys": "ctrl+up" if _WINDOWS_KEYBINDINGS else ["ctrl+shift+up", "ctrl+up"],
    },
    "tui.altScreen.nextPrompt": {
        **TUI_KEYBINDINGS["tui.altScreen.nextPrompt"],
        "defaultKeys": "ctrl+down" if _WINDOWS_KEYBINDINGS else ["ctrl+shift+down", "ctrl+down"],
    },
    "tui.altScreen.search": {
        **TUI_KEYBINDINGS["tui.altScreen.search"],
        "defaultKeys": "ctrl+f" if _WINDOWS_KEYBINDINGS else "ctrl+shift+f",
    },
    "app.interrupt": {"defaultKeys": "escape", "description": "Cancel or abort"},
    "app.clear": {"defaultKeys": "ctrl+c", "description": "Clear editor"},
    "app.exit": {"defaultKeys": "ctrl+d", "description": "Exit when editor is empty"},
    "app.suspend": {"defaultKeys": "ctrl+z", "description": "Suspend to background"},
    "app.thinking.cycle": {"defaultKeys": "shift+tab", "description": "Cycle thinking level"},
    "app.thinking.save": {"defaultKeys": "ctrl+s", "description": "Save thinking level"},
    "app.model.cycleForward": {"defaultKeys": "ctrl+p", "description": "Cycle to next model"},
    "app.model.cycleBackward": {
        "defaultKeys": "alt+p" if _WINDOWS_KEYBINDINGS else "shift+ctrl+p",
        "description": "Cycle to previous model",
    },
    "app.model.select": {"defaultKeys": "ctrl+l", "description": "Open model selector"},
    "app.tools.expand": {"defaultKeys": "ctrl+o", "description": "Toggle tool output"},
    "app.thinking.toggle": {"defaultKeys": "ctrl+t", "description": "Toggle thinking blocks"},
    "app.session.toggleNamedFilter": {"defaultKeys": "ctrl+n", "description": "Toggle named session filter"},
    "app.editor.external": {"defaultKeys": "ctrl+g", "description": "Open external editor"},
    "app.message.copy": {"defaultKeys": "ctrl+x", "description": "Copy selection or last assistant message"},
    "app.message.followUp": {
        "defaultKeys": "ctrl+q" if _WINDOWS_KEYBINDINGS else "alt+enter",
        "description": "Queue follow-up message",
    },
    "app.message.dequeue": {
        "defaultKeys": "alt+q" if _WINDOWS_KEYBINDINGS else "alt+up",
        "description": "Restore queued messages",
    },
    "app.clipboard.pasteImage": {
        "defaultKeys": ["alt+v", "ctrl+v"] if _WINDOWS_KEYBINDINGS else "ctrl+v",
        "description": "Paste files on macOS, images, or text from clipboard",
    },
    "app.session.new": {"defaultKeys": [], "description": "Start a new session"},
    "app.session.tree": {"defaultKeys": [], "description": "Open session tree"},
    "app.session.fork": {"defaultKeys": [], "description": "Fork current session"},
    "app.session.resume": {"defaultKeys": [], "description": "Resume a session"},
    "app.tree.foldOrUp": {
        "defaultKeys": ["alt+left", "ctrl+left"] if _DARWIN else ["ctrl+left", "alt+left"],
        "description": "Fold tree branch or move up",
    },
    "app.tree.unfoldOrDown": {
        "defaultKeys": ["alt+right", "ctrl+right"] if _DARWIN else ["ctrl+right", "alt+right"],
        "description": "Unfold tree branch or move down",
    },
    "app.tree.editLabel": {"defaultKeys": "shift+l", "description": "Edit tree label"},
    "app.tree.toggleLabelTimestamp": {"defaultKeys": "shift+t", "description": "Toggle tree label timestamps"},
    "app.session.togglePath": {"defaultKeys": "ctrl+p", "description": "Toggle session path display"},
    "app.session.toggleSort": {"defaultKeys": "ctrl+s", "description": "Toggle session sort mode"},
    "app.session.rename": {"defaultKeys": "ctrl+r", "description": "Rename session"},
    "app.session.delete": {"defaultKeys": "ctrl+d", "description": "Delete session"},
    "app.session.deleteNoninvasive": {
        "defaultKeys": "ctrl+backspace",
        "description": "Delete session when query is empty",
    },
    "app.models.save": {"defaultKeys": "ctrl+s", "description": "Save model selection"},
    "app.models.enableAll": {"defaultKeys": "ctrl+a", "description": "Enable all models"},
    "app.models.clearAll": {"defaultKeys": "ctrl+x", "description": "Clear all models"},
    "app.models.toggleProvider": {"defaultKeys": "ctrl+p", "description": "Toggle all models for provider"},
    "app.models.reorderUp": {"defaultKeys": "alt+up", "description": "Move model up in order"},
    "app.models.reorderDown": {"defaultKeys": "alt+down", "description": "Move model down in order"},
    "app.tree.filter.default": {"defaultKeys": "ctrl+d", "description": "Tree filter: default view"},
    "app.tree.filter.noTools": {"defaultKeys": "ctrl+t", "description": "Tree filter: hide tool results"},
    "app.tree.filter.userOnly": {"defaultKeys": "ctrl+u", "description": "Tree filter: user messages only"},
    "app.tree.filter.labeledOnly": {"defaultKeys": "ctrl+l", "description": "Tree filter: labeled entries only"},
    "app.tree.filter.all": {"defaultKeys": "ctrl+a", "description": "Tree filter: show all entries"},
    "app.tree.filter.cycleForward": {"defaultKeys": "ctrl+o", "description": "Tree filter: cycle forward"},
    "app.tree.filter.cycleBackward": {"defaultKeys": "shift+ctrl+o", "description": "Tree filter: cycle backward"},
}

KEYBINDING_NAME_MIGRATIONS = {
    "cursorUp": "tui.editor.cursorUp",
    "cursorDown": "tui.editor.cursorDown",
    "cursorLeft": "tui.editor.cursorLeft",
    "cursorRight": "tui.editor.cursorRight",
    "cursorWordLeft": "tui.editor.cursorWordLeft",
    "cursorWordRight": "tui.editor.cursorWordRight",
    "cursorLineStart": "tui.editor.cursorLineStart",
    "cursorLineEnd": "tui.editor.cursorLineEnd",
    "jumpForward": "tui.editor.jumpForward",
    "jumpBackward": "tui.editor.jumpBackward",
    "pageUp": "tui.editor.pageUp",
    "pageDown": "tui.editor.pageDown",
    "deleteCharBackward": "tui.editor.deleteCharBackward",
    "deleteCharForward": "tui.editor.deleteCharForward",
    "deleteWordBackward": "tui.editor.deleteWordBackward",
    "deleteWordForward": "tui.editor.deleteWordForward",
    "deleteToLineStart": "tui.editor.deleteToLineStart",
    "deleteToLineEnd": "tui.editor.deleteToLineEnd",
    "yank": "tui.editor.yank",
    "yankPop": "tui.editor.yankPop",
    "undo": "tui.editor.undo",
    "newLine": "tui.input.newLine",
    "submit": "tui.input.submit",
    "tab": "tui.input.tab",
    "copy": "tui.input.copy",
    "selectUp": "tui.select.up",
    "selectDown": "tui.select.down",
    "selectPageUp": "tui.select.pageUp",
    "selectPageDown": "tui.select.pageDown",
    "selectConfirm": "tui.select.confirm",
    "selectCancel": "tui.select.cancel",
    "interrupt": "app.interrupt",
    "clear": "app.clear",
    "exit": "app.exit",
    "suspend": "app.suspend",
    "cycleThinkingLevel": "app.thinking.cycle",
    "cycleModelForward": "app.model.cycleForward",
    "cycleModelBackward": "app.model.cycleBackward",
    "selectModel": "app.model.select",
    "expandTools": "app.tools.expand",
    "toggleThinking": "app.thinking.toggle",
    "toggleSessionNamedFilter": "app.session.toggleNamedFilter",
    "externalEditor": "app.editor.external",
    "followUp": "app.message.followUp",
    "dequeue": "app.message.dequeue",
    "pasteImage": "app.clipboard.pasteImage",
    "newSession": "app.session.new",
    "tree": "app.session.tree",
    "fork": "app.session.fork",
    "resume": "app.session.resume",
    "treeFoldOrUp": "app.tree.foldOrUp",
    "treeUnfoldOrDown": "app.tree.unfoldOrDown",
    "treeEditLabel": "app.tree.editLabel",
    "treeToggleLabelTimestamp": "app.tree.toggleLabelTimestamp",
    "toggleSessionPath": "app.session.togglePath",
    "toggleSessionSort": "app.session.toggleSort",
    "renameSession": "app.session.rename",
    "deleteSession": "app.session.delete",
    "deleteSessionNoninvasive": "app.session.deleteNoninvasive",
}


_KEYBINDING_VALUE_VALIDATOR = jsonschema.Draft202012Validator(RUNTIME_KEYBINDING_VALUE_SCHEMA)


def _to_keybindings_config(value: dict) -> dict:
    config: dict = {}
    for key, binding in value.items():
        if key == "$schema":
            continue
        if _KEYBINDING_VALUE_VALIDATOR.is_valid(binding):
            config[key] = binding
    return config


def migrate_keybindings_config(raw_config: dict) -> dict:
    """Rename legacy keybinding names; returns ``{"config", "migrated"}``."""
    config: dict = {}
    migrated = False

    for key, value in raw_config.items():
        next_key = KEYBINDING_NAME_MIGRATIONS.get(key, key)
        if next_key != key:
            migrated = True
        if key != next_key and next_key in raw_config:
            migrated = True
            continue
        config[next_key] = value

    return {"config": _order_keybindings_config(config), "migrated": migrated}


def _order_keybindings_config(config: dict) -> dict:
    ordered: dict = {}
    for keybinding in KEYBINDINGS:
        if keybinding in config:
            ordered[keybinding] = config[keybinding]

    for key in sorted(key for key in config if key not in ordered):
        ordered[key] = config[key]

    return ordered


async def _load_raw_config(path: str) -> tuple[dict | None, str | None]:
    """The parsed config or the reason it cannot be used, `(None, None)` for a missing file."""
    if not await fs.Path(path).exists():
        return None, None
    try:
        parsed = json.loads(strip_bom(await fs.Path(path).read_text(encoding="utf-8")))
    except Exception as error:
        return None, str(error)
    if not isinstance(parsed, dict):
        return None, "expected a JSON object"
    return parsed, None


class KeybindingsManager(TuiKeybindingsManager):
    """`await KeybindingsManager(agent_dir)` loads the user's `keybindings.json`.

    `__init__` does no I/O and already yields a complete manager with the
    default bindings; awaiting it reads the file on top. Interactive mode relies
    on that: it hands the un-awaited instance out at construction and loads the
    file into it later with `reload()`.
    """

    def __init__(self, agent_dir: str | None = None) -> None:
        super().__init__(KEYBINDINGS, {})
        self._config_path: str | None = os.path.join(
            agent_dir if agent_dir is not None else get_agent_dir(), "keybindings.json"
        )
        self._load_error: str | None = None

    def __await__(self):
        return self._start().__await__()

    async def _start(self) -> KeybindingsManager:
        await self.reload()
        return self

    @staticmethod
    def in_memory(user_bindings: dict | None = None) -> KeybindingsManager:
        """The defaults plus `user_bindings`, with no file behind them (`reload()` is a no-op)."""
        manager = KeybindingsManager()
        manager._config_path = None
        manager.set_user_bindings(user_bindings or {})
        return manager

    async def reload(self) -> None:
        if not self._config_path:
            return
        bindings, error = await KeybindingsManager._load_from_file(self._config_path)
        self._load_error = error
        self.set_user_bindings(bindings)

    def get_load_error(self) -> str | None:
        """Warning for a keybindings file that could not be used, or None when it loaded or does not exist."""
        return self._load_error

    def get_effective_config(self) -> dict:
        return self.get_resolved_bindings()

    @staticmethod
    async def _load_from_file(path: str) -> tuple[dict, str | None]:
        config, error = await _load_raw_config(path)
        if error:
            return {}, f"Invalid keybindings file {path}: {error}"
        if config is None:
            return {}, None
        return _to_keybindings_config(migrate_keybindings_config(config)["config"]), None
