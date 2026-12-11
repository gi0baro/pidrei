"""Mirror of pi coding-agent test/interactive-mode-status.test.ts.

pi drives InteractiveMode.prototype methods with fake `this` objects; here
the unbound methods run against bare InteractiveMode instances created with
``__new__`` (real helper methods stay available) or SimpleNamespace fakes.
The Windows npm-sibling labeling test is not ported (POSIX-only port).
"""

import os
import re
import sys
import threading
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import tonio.colored as tonio

from pidrei.core.agent_session import AgentSettledEvent
from pidrei.core.keybindings import KeybindingsManager
from pidrei.core.messages import BashExecutionMessage
from pidrei.core.source_info import SourceInfo
from pidrei.modes.interactive.components.custom_editor import CustomEditor
from pidrei.modes.interactive.components.status_indicator import (
    BranchSummaryStatusIndicator,
    CompactionStatusIndicator,
    RetryStatusIndicator,
    WorkingStatusIndicator,
)
from pidrei.modes.interactive.extension_tui import ExtensionTui
from pidrei.modes.interactive.interactive_mode import InteractiveMode
from pidrei.modes.interactive.theme import get_editor_theme, get_theme_by_name, init_theme, theme
from pidrei.utils.ansi import strip_ansi
from pidrei_tui import TUI, CombinedAutocompleteProvider, Container, TuiMainScreen, visible_width

from .ui_timer_helpers import manual_ui_timers


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tui" / "tests"))
from virtual_terminal import VirtualTerminal


@pytest.fixture(autouse=True)
async def _theme():
    # showStatus and showLoadedResources use the global theme instance
    await init_theme("dark")


class _BareInteractiveMode(InteractiveMode):
    """InteractiveMode with the runtime-delegating properties replaced by
    plain attributes, so fake-this tests can assign them directly (pi's fake
    `this` objects override the same accessors implicitly)."""

    session = None
    session_manager = None
    settings_manager = None

    def __init__(self) -> None:
        pass


def render_last_line(container: Container, width: int = 120) -> str:
    if not container.children:
        return ""
    return "\n".join(container.children[-1].render(width))


def render_all(container: Container, width: int = 120) -> str:
    return "\n".join(line for child in container.children for line in child.render(width))


def normalize_rendered_output(container: Container, width: int = 220) -> str:
    output = re.sub(r"\x1b\[[0-9;]*m", "", render_all(container, width))
    return "\n".join(line.rstrip() for line in output.split("\n")).strip()


class FakeFocusableComponent:
    def __init__(self, label: str) -> None:
        self.focused = False
        self.inputs: list = []
        self._label = label
        self._text = ""

    def handle_input(self, data: str) -> None:
        self.inputs.append(data)

    def get_text(self) -> str:
        return self._text

    def set_text(self, text: str) -> None:
        self._text = text

    def render(self, _width=None) -> list:
        return [self._label]

    def invalidate(self) -> None:
        pass


async def flush_tui(ui: TUI, terminal: VirtualTerminal) -> None:
    ui.request_render(True)
    await terminal.wait_for_render()


class _OtherComponent:
    def render(self, _width=None) -> list:
        return ["OTHER"]

    def invalidate(self) -> None:
        pass


class TestShowStatus:
    def _create_fake(self):
        fake = SimpleNamespace(
            _chat_container=Container(),
            request_render_calls=[],
            _last_status_spacer=None,
            _last_status_text=None,
        )
        # Helpers take the UI state lock.
        fake.ui = SimpleNamespace(
            request_render=lambda force=False: fake.request_render_calls.append(force),
            state_lock=threading.RLock(),
        )
        fake.show_status = partial(InteractiveMode.show_status, fake)
        return fake

    def test_coalesces_immediately_sequential_status_messages(self):
        fake = self._create_fake()

        InteractiveMode.show_status(fake, "STATUS_ONE")
        assert len(fake._chat_container.children) == 2
        assert "STATUS_ONE" in render_last_line(fake._chat_container)

        InteractiveMode.show_status(fake, "STATUS_TWO")
        # second status updates the previous line instead of appending
        assert len(fake._chat_container.children) == 2
        assert "STATUS_TWO" in render_last_line(fake._chat_container)
        assert "STATUS_ONE" not in render_last_line(fake._chat_container)

    def test_appends_a_new_status_line_if_something_else_was_added_in_between(self):
        fake = self._create_fake()

        InteractiveMode.show_status(fake, "STATUS_ONE")
        assert len(fake._chat_container.children) == 2

        # Something else gets added to the chat in between status updates
        fake._chat_container.add_child(_OtherComponent())
        assert len(fake._chat_container.children) == 3

        InteractiveMode.show_status(fake, "STATUS_TWO")
        # adds spacer + text
        assert len(fake._chat_container.children) == 5
        assert "STATUS_TWO" in render_last_line(fake._chat_container)


class TestSetToolsExpanded:
    def test_applies_expansion_state_to_the_active_header_and_chat_entries(self):
        header_calls: list = []
        loaded_calls: list = []
        chat_calls: list = []
        status_calls: list = []
        fake = SimpleNamespace(
            _tool_output_expanded=False,
            _custom_header=None,
            _built_in_header=SimpleNamespace(set_expanded=header_calls.append),
            _loaded_resources_container=SimpleNamespace(children=[SimpleNamespace(set_expanded=loaded_calls.append)]),
            _chat_container=SimpleNamespace(children=[SimpleNamespace(set_expanded=chat_calls.append)]),
            _pending_messages_container=SimpleNamespace(children=[]),
            ui=SimpleNamespace(request_render=lambda force=False: None, state_lock=threading.RLock()),
            show_status=status_calls.append,
        )

        InteractiveMode.set_tools_expanded(fake, True)

        assert fake._tool_output_expanded is True
        assert header_calls == [True]
        assert loaded_calls == [True]
        assert chat_calls == [True]
        assert status_calls == ["Tool output: expanded"]


# Regression tests for https://github.com/earendil-works/pi/issues/11875
class TestPendingUserBashOutput:
    class _PendingBashComponent:
        def __init__(self) -> None:
            self.expanded_calls: list = []

        def render(self, _width=None) -> list:
            return []

        def invalidate(self) -> None:
            pass

        def set_expanded(self, expanded: bool) -> None:
            self.expanded_calls.append(expanded)

    def _create_context(self, pending_bash_components: list):
        pending_messages_container = Container()
        for component in pending_bash_components:
            pending_messages_container.add_child(component)
        noop = lambda *_args: None
        fake = SimpleNamespace(
            _is_initialized=True,
            _tool_output_expanded=False,
            _custom_header=None,
            _built_in_header=None,
            _loaded_resources_container=Container(),
            _chat_container=Container(),
            _pending_messages_container=pending_messages_container,
            _pending_bash_components=pending_bash_components,
            _compaction_queued_messages=[],
            _compaction_queue_guard=threading.Lock(),
            session=SimpleNamespace(get_steering_messages=lambda: ["steer"], get_follow_up_messages=list),
            _footer=SimpleNamespace(invalidate=noop),
            _program_status=SimpleNamespace(handle_event=noop),
            _program_resume=None,
            ui=SimpleNamespace(request_render=lambda force=False: None, state_lock=threading.RLock()),
            show_status=noop,
            # pi's `checkShutdownRequested` mock: the spawned flow is recorded, not run.
            _check_shutdown_requested=lambda: "check-shutdown",
            _spawn_flow=noop,
            _get_app_key_display=lambda _action: "alt+up",
        )
        for name in (
            "set_tools_expanded",
            "_update_pending_messages_display",
            "_get_all_queued_messages",
            "_flush_pending_bash_components",
            "_handle_event",
        ):
            setattr(fake, name, partial(getattr(InteractiveMode, name), fake))
        return fake

    def test_ctrl_o_expands_user_bash_output_in_the_pending_area(self):
        component = self._PendingBashComponent()
        fake = self._create_context([component])

        fake.set_tools_expanded(True)

        assert component.expanded_calls == [True]

    def test_queued_message_updates_keep_user_bash_output_in_the_pending_area(self):
        component = self._PendingBashComponent()
        fake = self._create_context([component])

        fake._update_pending_messages_display()
        fake.set_tools_expanded(True)

        assert component in fake._pending_messages_container.children
        assert "Steering: steer" in render_all(fake._pending_messages_container)
        assert component.expanded_calls == [True]

    def test_settling_the_agent_run_moves_user_bash_output_to_the_chat(self):
        component = self._PendingBashComponent()
        fake = self._create_context([component])

        fake._handle_event(AgentSettledEvent(aborted=False))

        assert component not in fake._pending_messages_container.children
        assert fake._chat_container.children == [component]
        assert fake._pending_bash_components == []


# Regression test for https://github.com/earendil-works/pi/issues/12426
class TestRebuiltUserBashOutput:
    @pytest.mark.parametrize("expanded", [True, False])
    def test_follows_ctrl_o_state_when_rebuilt_from_the_session(self, expanded):
        fake = SimpleNamespace(
            _tool_output_expanded=expanded,
            _chat_container=Container(),
            ui=SimpleNamespace(request_render=lambda force=False: None, state_lock=threading.RLock()),
            _output_pad=1,
        )
        output = "\n".join(f"line-{i + 1}" for i in range(40))

        InteractiveMode._add_message_to_chat(
            fake,
            BashExecutionMessage(
                command="seq 1 40", output=output, exit_code=0, cancelled=False, truncated=False, timestamp=0
            ),
        )

        rendered = normalize_rendered_output(fake._chat_container)
        assert "line-40" in rendered
        assert ("line-1\n" in rendered) is expanded
        assert ("to expand" in rendered) is (not expanded)


class TestCreateExtensionUIContextSetTheme:
    @pytest.mark.tonio
    async def test_persists_theme_changes_to_settings_manager(self):
        state = {"theme": "dark"}
        set_theme_calls: list = []
        settings_manager = SimpleNamespace(
            get_theme=lambda: state["theme"],
            set_theme=lambda name: (set_theme_calls.append(name), state.update(theme=name)),
        )
        set_theme_name_calls: list = []
        request_render_calls: list = []
        fake = SimpleNamespace(
            session=SimpleNamespace(settings_manager=settings_manager),
            settings_manager=settings_manager,
        )
        fake.ui = SimpleNamespace(request_render=lambda force=False: request_render_calls.append(force))

        async def set_theme_name(name):
            # Async: the production controller method is awaited by setTheme.
            set_theme_name_calls.append(name)
            fake.ui.request_render()
            return {"success": True}

        async def set_theme_instance(_instance):
            return {"success": True}

        fake._theme_controller = SimpleNamespace(
            set_theme_instance=set_theme_instance,
            set_theme_name=set_theme_name,
        )

        ui_context = InteractiveMode._create_extension_ui_context(fake)
        result = await ui_context.set_theme("light")

        assert result["success"] is True
        assert set_theme_name_calls == ["light"]
        assert set_theme_calls == ["light"]
        assert state["theme"] == "light"
        assert len(request_render_calls) == 1

    @pytest.mark.tonio
    async def test_does_not_persist_invalid_theme_names(self):
        set_theme_calls: list = []
        settings_manager = SimpleNamespace(
            get_theme=lambda: "dark",
            set_theme=set_theme_calls.append,
        )
        set_theme_name_calls: list = []
        request_render_calls: list = []
        fake = SimpleNamespace(
            session=SimpleNamespace(settings_manager=settings_manager),
            settings_manager=settings_manager,
            ui=SimpleNamespace(request_render=lambda force=False: request_render_calls.append(force)),
        )

        async def set_theme_name(name):
            set_theme_name_calls.append(name)
            return {"success": False, "error": "Theme not found"}

        async def set_theme_instance(_instance):
            return {"success": True}

        fake._theme_controller = SimpleNamespace(
            set_theme_instance=set_theme_instance,
            set_theme_name=set_theme_name,
        )

        ui_context = InteractiveMode._create_extension_ui_context(fake)
        result = await ui_context.set_theme("__missing_theme__")

        assert result["success"] is False
        assert set_theme_name_calls == ["__missing_theme__"]
        assert set_theme_calls == []
        assert request_render_calls == []

    @pytest.mark.tonio
    async def test_applies_a_theme_instance(self):
        # pidrei-only: the controller's instance path is async and must be awaited.
        applied: list = []
        fake = SimpleNamespace()

        async def set_theme_instance(instance):
            applied.append(instance)
            return {"success": True}

        fake._theme_controller = SimpleNamespace(set_theme_instance=set_theme_instance)
        light = await get_theme_by_name("light")

        ui_context = InteractiveMode._create_extension_ui_context(fake)
        result = await ui_context.set_theme(light)

        assert result == {"success": True}
        assert applied == [light]


# Inline custom components go through the extension dialog stack.
def _with_extension_dialog_state(fake):
    fake._extension_dialogs = []
    fake._extension_overlays = {}
    fake._program_status = SimpleNamespace(set_blocked=lambda *_args: None)
    for name in ("_push_extension_dialog", "_remove_extension_dialog", "_show_top_extension_dialog"):
        setattr(fake, name, partial(getattr(InteractiveMode, name), fake))
    return fake


@pytest.mark.tonio
async def test_overlay_custom_ui_reclaims_input_after_non_overlay_custom_ui_closes():
    await init_theme("dark")
    terminal = VirtualTerminal(80, 24)
    ui = TuiMainScreen(terminal)
    editor_container = Container()
    editor = FakeFocusableComponent("EDITOR")
    palette = FakeFocusableComponent("PALETTE")
    overlay = FakeFocusableComponent("OVERLAY")
    replacement = FakeFocusableComponent("REPLACEMENT")
    closers: dict = {}
    results: dict = {}
    fake = SimpleNamespace(
        editor=editor,
        _editor_container=editor_container,
        _keybindings={},
        ui=ui,
        _extension_tui=ExtensionTui(ui, None),
        _dispose_active_selector=lambda: None,
    )
    _with_extension_dialog_state(fake)
    fake._set_editor_text = partial(InteractiveMode._set_editor_text, fake)

    async def collect(key, handle) -> None:
        results[key] = await handle

    def show_extension_custom(key, factory, options=None):
        # Mounted before this returns; the handle yields the result.
        return tonio.spawn(collect(key, InteractiveMode._show_extension_custom(fake, factory, options)))

    editor_container.add_child(editor)
    ui.add_child(editor_container)
    ui.add_child(palette)
    ui.set_focus(palette)
    await ui.start()
    try:

        def overlay_factory(_tui, _theme, _keybindings, done):
            closers["overlay"] = done
            return overlay

        overlay_done = show_extension_custom("overlay", overlay_factory, {"overlay": True})
        await flush_tui(ui, terminal)
        assert overlay.focused is True

        def replacement_factory(_tui, _theme, _keybindings, done):
            closers["replacement"] = done
            return replacement

        replacement_done = show_extension_custom("replacement", replacement_factory)
        await flush_tui(ui, terminal)
        assert replacement.focused is True

        # `done` takes the UI state lock itself: callable from anywhere.
        closers["replacement"]("done")
        await replacement_done
        await flush_tui(ui, terminal)
        await terminal.send_input("x")
        await flush_tui(ui, terminal)

        assert overlay.inputs == ["x"]
        assert editor.inputs == []
        assert overlay.focused is True

        closers["overlay"]("closed")
        await overlay_done
        assert results == {"overlay": "closed", "replacement": "done"}
    finally:
        await ui.stop()


# Regression test for #10648: closing a lower overlay removed the topmost overlay instead.
@pytest.mark.tonio
@pytest.mark.parametrize("non_capturing", [False, True], ids=["capturing", "non-capturing"])
async def test_closing_a_lower_overlay_custom_ui_removes_its_own_overlay_not_the_topmost_one(non_capturing):
    terminal = VirtualTerminal(80, 24)
    ui = TuiMainScreen(terminal)
    editor_container = Container()
    editor = FakeFocusableComponent("EDITOR")
    lower = FakeFocusableComponent("LOWER")
    upper = FakeFocusableComponent("UPPER")
    closers: dict = {}
    fake = SimpleNamespace(
        editor=editor,
        _editor_container=editor_container,
        _keybindings={},
        ui=ui,
        _extension_tui=ExtensionTui(ui, None),
        _dispose_active_selector=lambda: None,
    )
    _with_extension_dialog_state(fake)

    def lower_factory(_tui, _theme, _keybindings, done):
        closers["lower"] = done
        return lower

    def upper_factory(_tui, _theme, _keybindings, done):
        closers["upper"] = done
        return upper

    editor_container.add_child(editor)
    ui.add_child(editor_container)
    ui.set_focus(editor)
    await ui.start()
    try:
        lower_done = InteractiveMode._show_extension_custom(
            fake, lower_factory, {"overlay": True, "overlayOptions": {"nonCapturing": non_capturing}}
        )
        await flush_tui(ui, terminal)
        upper_done = InteractiveMode._show_extension_custom(fake, upper_factory, {"overlay": True})
        await flush_tui(ui, terminal)
        assert upper.focused is True

        closers["lower"]("lower closed")
        assert await lower_done == "lower closed"
        await flush_tui(ui, terminal)

        viewport = "\n".join(terminal.get_viewport())
        assert "UPPER" in viewport
        assert "LOWER" not in viewport
        await terminal.send_input("x")
        await flush_tui(ui, terminal)
        assert upper.inputs == ["x"]
        assert lower.inputs == []

        closers["upper"]("upper closed")
        assert await upper_done == "upper closed"
        await flush_tui(ui, terminal)
        assert ui.has_overlay() is False
        assert editor.focused is True
    finally:
        await ui.stop()


class _DisposableFocusableComponent(FakeFocusableComponent):
    def __init__(self, label: str) -> None:
        super().__init__(label)
        self.dispose_calls = 0

    def dispose(self) -> None:
        self.dispose_calls += 1


# Regression: reset hid only the topmost overlay, so lower extension overlays stayed and kept input.
@pytest.mark.tonio
async def test_reset_extension_ui_removes_every_extension_overlay_but_keeps_pidreis_own_overlays():
    terminal = VirtualTerminal(80, 24)
    ui = TuiMainScreen(terminal)
    editor_container = Container()
    editor = FakeFocusableComponent("EDITOR")
    internal = FakeFocusableComponent("INTERNAL")
    lower = _DisposableFocusableComponent("LOWER")
    hidden = _DisposableFocusableComponent("HIDDEN")
    upper = _DisposableFocusableComponent("UPPER")
    noop = lambda *_args: None
    fake = SimpleNamespace(
        editor=editor,
        _editor_container=editor_container,
        _keybindings={},
        ui=ui,
        _extension_tui=ExtensionTui(ui, None),
        _dispose_active_selector=noop,
        # The rest of _reset_extension_ui is not under test here.
        _clear_extension_terminal_input_listeners=noop,
        _set_extension_footer=noop,
        _set_extension_header=noop,
        _clear_extension_widgets=noop,
        _footer_data_provider=SimpleNamespace(clear_extension_statuses=noop),
        _footer=SimpleNamespace(invalidate=noop),
        _extension_registry_guard=threading.Lock(),
        _set_custom_editor_component=noop,
        _setup_autocomplete_provider=noop,
        _default_editor=SimpleNamespace(),
        _update_terminal_title=noop,
        _set_working_indicator=noop,
        _active_status_indicator=None,
        _set_hidden_thinking_label=noop,
    )
    _with_extension_dialog_state(fake)

    def show_overlay(component, on_handle=None):
        options = {"overlay": True}
        if on_handle is not None:
            options["onHandle"] = on_handle
        return InteractiveMode._show_extension_custom(
            fake, lambda _tui, _theme, _keybindings, _done: component, options
        )

    editor_container.add_child(editor)
    ui.add_child(editor_container)
    ui.set_focus(editor)
    await ui.start()
    try:
        # A pidrei-internal overlay (for example the header easter egg) opened below the extension overlays.
        ui.show_overlay(internal)
        show_overlay(lower)
        show_overlay(hidden, lambda handle: handle.set_hidden(True))
        show_overlay(upper)
        await flush_tui(ui, terminal)
        assert upper.focused is True

        InteractiveMode._reset_extension_ui(fake)
        await flush_tui(ui, terminal)

        viewport = "\n".join(terminal.get_viewport())
        assert "INTERNAL" in viewport
        assert "LOWER" not in viewport
        assert "UPPER" not in viewport
        assert lower.dispose_calls == 1
        assert hidden.dispose_calls == 1
        assert upper.dispose_calls == 1
        await terminal.send_input("x")
        await flush_tui(ui, terminal)
        assert internal.inputs == ["x"]
        assert lower.inputs == []

        ui.hide_overlay()
        assert ui.has_overlay() is False
        assert editor.focused is True
    finally:
        await ui.stop()


class TestCreateExtensionUIContextAddAutocompleteProvider:
    def test_stores_wrapper_factories_and_rebuilds_autocomplete_immediately(self):
        def wrapper(current):
            return current

        setup_calls: list = []
        fake = SimpleNamespace(_autocomplete_provider_wrappers=(), _extension_registry_guard=threading.Lock())
        fake._setup_autocomplete_provider = lambda: setup_calls.append(True)

        ui_context = InteractiveMode._create_extension_ui_context(fake)
        ui_context.add_autocomplete_provider(wrapper)

        assert list(fake._autocomplete_provider_wrappers) == [wrapper]
        assert setup_calls == [True]


class TestSetupAutocompleteProvider:
    @pytest.mark.tonio
    async def test_stacks_wrapper_factories_over_a_fresh_base_provider(self):
        default_editor_providers: list = []
        custom_editor_providers: list = []
        calls: list = []

        def make_wrap(tag):
            def wrap(current):
                async def get_suggestions(lines, cursor_line, cursor_col, options):
                    calls.append(f"getSuggestions:{tag}")
                    return await current.get_suggestions(lines, cursor_line, cursor_col, options)

                def apply_completion(lines, cursor_line, cursor_col, item, prefix):
                    calls.append(f"applyCompletion:{tag}")
                    return current.apply_completion(lines, cursor_line, cursor_col, item, prefix)

                def should_trigger_file_completion(lines, cursor_line, cursor_col):
                    calls.append(f"shouldTrigger:{tag}")
                    inner = getattr(current, "should_trigger_file_completion", None)
                    return inner(lines, cursor_line, cursor_col) if inner is not None else True

                return SimpleNamespace(
                    get_suggestions=get_suggestions,
                    apply_completion=apply_completion,
                    should_trigger_file_completion=should_trigger_file_completion,
                )

            return wrap

        fake = SimpleNamespace(
            _autocomplete_provider_wrappers=[make_wrap("wrap1"), make_wrap("wrap2")],
            ui=SimpleNamespace(state_lock=threading.RLock()),
        )
        fake._create_base_autocomplete_provider = lambda: CombinedAutocompleteProvider([], "/tmp/project", None)
        fake._default_editor = SimpleNamespace(set_autocomplete_provider=default_editor_providers.append)
        fake.editor = SimpleNamespace(set_autocomplete_provider=custom_editor_providers.append)

        InteractiveMode._setup_autocomplete_provider(fake)

        assert len(default_editor_providers) == 1
        assert len(custom_editor_providers) == 1
        provider = default_editor_providers[0]
        assert provider is custom_editor_providers[0]
        assert provider.should_trigger_file_completion(["foo"], 0, 3) is True
        assert calls == ["shouldTrigger:wrap2", "shouldTrigger:wrap1"]

    def test_merges_trigger_characters_from_wrapper_factories(self):
        default_editor_providers: list = []

        def pass_through(trigger_characters):
            def wrap(current):
                return SimpleNamespace(
                    trigger_characters=trigger_characters,
                    get_suggestions=current.get_suggestions,
                    apply_completion=current.apply_completion,
                )

            return wrap

        fake = SimpleNamespace(
            _autocomplete_provider_wrappers=[pass_through(["$"]), pass_through(["!"])],
            ui=SimpleNamespace(state_lock=threading.RLock()),
        )
        fake._create_base_autocomplete_provider = lambda: CombinedAutocompleteProvider([], "/tmp/project", None)
        fake._default_editor = SimpleNamespace(set_autocomplete_provider=default_editor_providers.append)
        fake.editor = SimpleNamespace(set_autocomplete_provider=lambda provider: None)

        InteractiveMode._setup_autocomplete_provider(fake)

        provider = default_editor_providers[0]
        assert provider.trigger_characters == ["$", "!"]


def _create_base_provider_fake(models=None, login_provider_options=None):
    def get_available_snapshot():
        return models or []

    fake = _BareInteractiveMode()
    fake.session = SimpleNamespace(
        scoped_models=[],
        model_runtime=SimpleNamespace(get_available_snapshot=get_available_snapshot),
        prompt_templates=[],
        extension_runner=SimpleNamespace(get_registered_commands=list),
        resource_loader=SimpleNamespace(get_skills=lambda: SimpleNamespace(skills=[])),
    )
    fake.settings_manager = SimpleNamespace(get_enable_skill_commands=lambda: False)
    fake._skill_commands = {}
    fake.session_manager = SimpleNamespace(get_cwd=lambda: "/tmp")
    fake._fd_path = None
    if login_provider_options is not None:
        fake.get_login_provider_options = lambda auth_type=None: login_provider_options
    return fake


class TestCreateBaseAutocompleteProvider:
    @pytest.mark.tonio
    async def test_matches_model_command_arguments_across_provider_model_order(self):
        models = [
            SimpleNamespace(id="gpt-5.2-codex", provider="github-copilot", name="GPT-5.2 Codex", rank=None, label=None),
            SimpleNamespace(id="gpt-5.5", provider="openai-codex", name="GPT-5.5", rank=None, label=None),
        ]
        fake = _create_base_provider_fake(models=models)

        provider = InteractiveMode._create_base_autocomplete_provider(fake)
        line = "/model codexgpt"
        suggestions = await provider.get_suggestions([line], 0, len(line), {})

        assert [item["value"] for item in suggestions["items"]] == [
            "openai-codex/gpt-5.5",
            "github-copilot/gpt-5.2-codex",
        ]

    @pytest.mark.tonio
    async def test_matches_login_command_arguments_by_provider_id_and_name(self):
        fake = _create_base_provider_fake(
            login_provider_options=[
                {"id": "anthropic", "name": "Anthropic", "authType": "oauth", "subscription": True},
                {"id": "anthropic", "name": "Anthropic", "authType": "api_key", "subscription": True},
                {"id": "openai", "name": "OpenAI", "authType": "api_key"},
                {"id": "radius", "name": "Radius", "authType": "oauth", "subscription": False},
            ]
        )

        provider = InteractiveMode._create_base_autocomplete_provider(fake)
        line = "/login subscription anthrop"
        suggestions = await provider.get_suggestions([line], 0, len(line), {})

        assert suggestions["items"] == [
            {
                "value": "anthropic",
                "label": "anthropic",
                "description": "Anthropic · subscription/API key",
            }
        ]

        # OAuth sign-in without a subscription, such as Radius, is an account.
        radius_line = "/login radius"
        radius_suggestions = await provider.get_suggestions([radius_line], 0, len(radius_line), {})
        assert radius_suggestions["items"] == [
            {"value": "radius", "label": "radius", "description": "Radius · account"}
        ]


def create_source_info(file_path, *, source, scope, origin, base_dir=None):
    return SourceInfo(path=file_path, source=source, scope=scope, origin=origin, base_dir=base_dir)


def create_show_loaded_resources_fake(
    *,
    quiet_startup,
    verbose=False,
    tool_output_expanded=False,
    cwd=None,
    context_files=None,
    system_prompt_source=None,
    append_system_prompt_sources=None,
    extensions=None,
    skills=None,
    skill_diagnostics=None,
    use_real_scope_groups=False,
):
    fake = _BareInteractiveMode()
    # Helpers take the UI state lock.
    fake.ui = SimpleNamespace(state_lock=threading.RLock())
    fake._options = {"verbose": verbose}
    fake._tool_output_expanded = tool_output_expanded
    fake._loaded_resources_container = Container()
    fake._chat_container = Container()
    fake.settings_manager = SimpleNamespace(get_quiet_startup=lambda: quiet_startup)
    fake.session_manager = SimpleNamespace(get_cwd=lambda: cwd if cwd is not None else "/tmp/project")
    fake.session = SimpleNamespace(
        prompt_templates=[],
        extension_runner=SimpleNamespace(
            get_command_diagnostics=list,
            get_shortcut_diagnostics=list,
        ),
        resource_loader=SimpleNamespace(
            get_agents_files=lambda: [SimpleNamespace(path=item["path"]) for item in (context_files or [])],
            get_system_prompt_source=lambda: (
                SimpleNamespace(path=system_prompt_source["path"]) if system_prompt_source is not None else None
            ),
            get_append_system_prompt_sources=lambda: [
                SimpleNamespace(path=item["path"]) for item in (append_system_prompt_sources or [])
            ],
            get_skills=lambda: SimpleNamespace(
                skills=[
                    SimpleNamespace(file_path=skill["filePath"], name=skill["name"], source_info=None)
                    for skill in (skills or [])
                ],
                diagnostics=list(skill_diagnostics or []),
            ),
            get_prompts=lambda: SimpleNamespace(prompts=[], diagnostics=[]),
            get_extensions=lambda: SimpleNamespace(
                extensions=[
                    SimpleNamespace(path=ext["path"], source_info=ext.get("sourceInfo"), hidden=False)
                    for ext in (extensions or [])
                ],
                errors=[],
                warnings=[],
            ),
            get_themes=lambda: {"themes": [], "diagnostics": []},
        ),
    )
    if not use_real_scope_groups:
        fake._build_scope_groups = lambda items: []
        fake._format_scope_groups = lambda groups, options=None: "resource-list"
    fake._format_diagnostics = lambda diagnostics, source_infos: "diagnostics"
    fake._get_built_in_command_conflict_diagnostics = lambda runner: []
    return fake


def create_extension_fixtures():
    return [
        {
            "path": "/tmp/project/.pi/extensions/answer.py",
            "sourceInfo": create_source_info(
                "/tmp/project/.pi/extensions/answer.py",
                source="local",
                scope="project",
                origin="top-level",
                base_dir="/tmp/project/.pi/extensions",
            ),
        },
        {
            "path": "/tmp/project/.pi/extensions/local-index/__init__.py",
            "sourceInfo": create_source_info(
                "/tmp/project/.pi/extensions/local-index/__init__.py",
                source="local",
                scope="project",
                origin="top-level",
                base_dir="/tmp/project/.pi/extensions",
            ),
        },
        {
            "path": "/tmp/agent/extensions/user-index/__init__.py",
            "sourceInfo": create_source_info(
                "/tmp/agent/extensions/user-index/__init__.py",
                source="local",
                scope="user",
                origin="top-level",
                base_dir="/tmp/agent/extensions",
            ),
        },
        {
            "path": "/tmp/project/.pi/npm/node_modules/pi-markdown-preview/extensions/__init__.py",
            "sourceInfo": create_source_info(
                "/tmp/project/.pi/npm/node_modules/pi-markdown-preview/extensions/__init__.py",
                source="npm:pi-markdown-preview",
                scope="project",
                origin="package",
                base_dir="/tmp/project/.pi/npm/node_modules/pi-markdown-preview",
            ),
        },
        {
            "path": "/tmp/project/.pi/npm/node_modules/@scope/pi-scoped/extensions/__init__.py",
            "sourceInfo": create_source_info(
                "/tmp/project/.pi/npm/node_modules/@scope/pi-scoped/extensions/__init__.py",
                source="npm:@scope/pi-scoped",
                scope="project",
                origin="package",
                base_dir="/tmp/project/.pi/npm/node_modules/@scope/pi-scoped",
            ),
        },
        {
            "path": "/tmp/project/.pi/git/github.com/HazAT/pi-interactive-subagents/extensions/__init__.py",
            "sourceInfo": create_source_info(
                "/tmp/project/.pi/git/github.com/HazAT/pi-interactive-subagents/extensions/__init__.py",
                source="git:github.com/HazAT/pi-interactive-subagents",
                scope="project",
                origin="package",
                base_dir="/tmp/project/.pi/git/github.com/HazAT/pi-interactive-subagents",
            ),
        },
        {
            "path": "/tmp/project/.pi/git/github.com/HazAT/pi-interactive-subagents/extensions/subagents/__init__.py",
            "sourceInfo": create_source_info(
                "/tmp/project/.pi/git/github.com/HazAT/pi-interactive-subagents/extensions/subagents/__init__.py",
                source="git:github.com/HazAT/pi-interactive-subagents",
                scope="project",
                origin="package",
                base_dir="/tmp/project/.pi/git/github.com/HazAT/pi-interactive-subagents",
            ),
        },
        {
            "path": "/tmp/temp/cli-extension.py",
            "sourceInfo": create_source_info(
                "/tmp/temp/cli-extension.py",
                source="cli",
                scope="temporary",
                origin="top-level",
                base_dir="/tmp/temp",
            ),
        },
    ]


class TestShowLoadedResources:
    def test_shows_system_prompt_context_paths_before_project_context_files(self):
        cwd = "/tmp/project"
        fake = create_show_loaded_resources_fake(
            quiet_startup=False,
            cwd=cwd,
            system_prompt_source={"path": f"{cwd}/.pidrei/SYSTEM.md"},
            append_system_prompt_sources=[{"path": f"{cwd}/.pidrei/APPEND_SYSTEM.md"}],
            context_files=[{"path": f"{cwd}/AGENTS.md"}],
        )

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        output = render_all(fake._loaded_resources_container)
        assert "[Context]" in output
        assert ".pidrei/SYSTEM.md, .pidrei/APPEND_SYSTEM.md, AGENTS.md" in output

    def test_shows_a_compact_resource_listing_by_default(self):
        fake = create_show_loaded_resources_fake(
            quiet_startup=False,
            skills=[{"filePath": "/tmp/skill/SKILL.md", "name": "commit"}],
        )

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        output = render_all(fake._loaded_resources_container)
        assert "[Skills]" in output
        assert "commit" in output
        assert "resource-list" not in output

    def test_shows_full_resource_listing_when_expanded(self):
        fake = create_show_loaded_resources_fake(
            quiet_startup=False,
            tool_output_expanded=True,
            skills=[{"filePath": "/tmp/skill/SKILL.md", "name": "commit"}],
        )

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        output = render_all(fake._loaded_resources_container)
        assert "[Skills]" in output
        assert "resource-list" in output
        assert "commit" not in output

    def test_shows_full_resource_listing_on_verbose_startup_even_when_tool_output_is_collapsed(self):
        fake = create_show_loaded_resources_fake(
            quiet_startup=True,
            verbose=True,
            tool_output_expanded=False,
            skills=[{"filePath": "/tmp/skill/SKILL.md", "name": "commit"}],
        )

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        output = render_all(fake._loaded_resources_container)
        assert "[Skills]" in output
        assert "resource-list" in output
        assert "commit" not in output

    def test_abbreviates_extensions_in_compact_listing(self):
        fake = create_show_loaded_resources_fake(
            quiet_startup=False,
            extensions=[{"path": "/tmp/extensions/answer.py"}, {"path": "/tmp/extensions/btw.py"}],
        )

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        output = render_all(fake._loaded_resources_container)
        assert "[Extensions]" in output
        assert "answer.py, btw.py" in output
        assert "extensions/answer.py" not in output

    def test_captures_mixed_extension_layouts_in_compact_output(self):
        fake = create_show_loaded_resources_fake(
            quiet_startup=False,
            extensions=create_extension_fixtures(),
            use_real_scope_groups=True,
        )

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        assert normalize_rendered_output(fake._loaded_resources_container) == (
            "[Extensions]\n"
            "  @scope/pi-scoped, answer.py, cli-extension.py, HazAT/pi-interactive-subagents, "
            "HazAT/pi-interactive-subagents:subagents, local-index, pi-markdown-preview, user-index"
        )

    def test_adds_more_parent_folders_until_local_extension_labels_are_unique(self):
        extensions = [
            {
                "path": f"/tmp/{name}/one/__init__.py",
                "sourceInfo": create_source_info(
                    f"/tmp/{name}/one/__init__.py",
                    source="cli",
                    scope="temporary",
                    origin="top-level",
                    base_dir=f"/tmp/{name}",
                ),
            }
            for name in ("alpha", "beta", "gamma")
        ]

        fake = create_show_loaded_resources_fake(
            quiet_startup=False,
            extensions=extensions,
            use_real_scope_groups=True,
        )

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        assert normalize_rendered_output(fake._loaded_resources_container) == (
            "[Extensions]\n  alpha/one, beta/one, gamma/one"
        )

    def test_strips_init_py_from_local_extension_label_showing_parent_dir(self):
        extensions = [
            {
                "path": "/tmp/extensions/plan-mode/__init__.py",
                "sourceInfo": create_source_info(
                    "/tmp/extensions/plan-mode/__init__.py",
                    source="local",
                    scope="project",
                    origin="top-level",
                    base_dir="/tmp/extensions",
                ),
            }
        ]

        fake = create_show_loaded_resources_fake(quiet_startup=False, extensions=extensions, use_real_scope_groups=True)

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        assert normalize_rendered_output(fake._loaded_resources_container) == "[Extensions]\n  plan-mode"

    def test_mixed_single_file_and_subdirectory_init_py_extensions_strip_init_py(self):
        extensions = [
            {
                "path": "/tmp/extensions/webfetch.py",
                "sourceInfo": create_source_info(
                    "/tmp/extensions/webfetch.py",
                    source="local",
                    scope="project",
                    origin="top-level",
                    base_dir="/tmp/extensions",
                ),
            },
            {
                "path": "/tmp/extensions/plan-mode/__init__.py",
                "sourceInfo": create_source_info(
                    "/tmp/extensions/plan-mode/__init__.py",
                    source="local",
                    scope="project",
                    origin="top-level",
                    base_dir="/tmp/extensions",
                ),
            },
        ]

        fake = create_show_loaded_resources_fake(quiet_startup=False, extensions=extensions, use_real_scope_groups=True)

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        assert normalize_rendered_output(fake._loaded_resources_container) == ("[Extensions]\n  plan-mode, webfetch.py")

    def test_multiple_init_py_with_unique_parent_dirs_need_no_disambiguation(self):
        extensions = [
            {
                "path": f"/tmp/extensions/{name}/__init__.py",
                "sourceInfo": create_source_info(
                    f"/tmp/extensions/{name}/__init__.py",
                    source="local",
                    scope="project",
                    origin="top-level",
                    base_dir="/tmp/extensions",
                ),
            }
            for name in ("foo", "bar")
        ]

        fake = create_show_loaded_resources_fake(quiet_startup=False, extensions=extensions, use_real_scope_groups=True)

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        assert normalize_rendered_output(fake._loaded_resources_container) == "[Extensions]\n  bar, foo"

    def test_multiple_init_py_with_same_parent_dir_name_disambiguated_with_grandparent(self):
        extensions = [
            {
                "path": f"/tmp/{name}/tools/__init__.py",
                "sourceInfo": create_source_info(
                    f"/tmp/{name}/tools/__init__.py",
                    source="cli",
                    scope="temporary",
                    origin="top-level",
                    base_dir=f"/tmp/{name}",
                ),
            }
            for name in ("alpha", "beta")
        ]

        fake = create_show_loaded_resources_fake(quiet_startup=False, extensions=extensions, use_real_scope_groups=True)

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        assert normalize_rendered_output(fake._loaded_resources_container) == (
            "[Extensions]\n  alpha/tools, beta/tools"
        )

    def test_non_init_file_in_subdirectory_stays_as_filename(self):
        extensions = [
            {
                "path": "/tmp/extensions/my-ext/main.py",
                "sourceInfo": create_source_info(
                    "/tmp/extensions/my-ext/main.py",
                    source="local",
                    scope="project",
                    origin="top-level",
                    base_dir="/tmp/extensions",
                ),
            }
        ]

        fake = create_show_loaded_resources_fake(quiet_startup=False, extensions=extensions, use_real_scope_groups=True)

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        assert normalize_rendered_output(fake._loaded_resources_container) == "[Extensions]\n  main.py"

    def test_package_extensions_still_strip_init_py_correctly_regression_guard(self):
        extensions = [
            {
                "path": "/tmp/project/.pi/npm/node_modules/pi-markdown-preview/extensions/__init__.py",
                "sourceInfo": create_source_info(
                    "/tmp/project/.pi/npm/node_modules/pi-markdown-preview/extensions/__init__.py",
                    source="npm:pi-markdown-preview",
                    scope="project",
                    origin="package",
                    base_dir="/tmp/project/.pi/npm/node_modules/pi-markdown-preview",
                ),
            }
        ]

        fake = create_show_loaded_resources_fake(quiet_startup=False, extensions=extensions, use_real_scope_groups=True)

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        assert normalize_rendered_output(fake._loaded_resources_container) == ("[Extensions]\n  pi-markdown-preview")

    def test_labels_npm_sibling_extensions_relative_to_the_declaring_package(self):
        extensions = [
            {
                "path": "/tmp/project/.pi/npm/node_modules/primary-package/__init__.py",
                "sourceInfo": create_source_info(
                    "/tmp/project/.pi/npm/node_modules/primary-package/__init__.py",
                    source="npm:primary-package",
                    scope="project",
                    origin="package",
                    base_dir="/tmp/project/.pi/npm/node_modules/primary-package",
                ),
            },
            {
                "path": "/tmp/project/.pi/npm/node_modules/sibling-package/__init__.py",
                "sourceInfo": create_source_info(
                    "/tmp/project/.pi/npm/node_modules/sibling-package/__init__.py",
                    source="npm:primary-package",
                    scope="project",
                    origin="package",
                    base_dir="/tmp/project/.pi/npm/node_modules/primary-package",
                ),
            },
        ]

        fake = create_show_loaded_resources_fake(quiet_startup=False, extensions=extensions, use_real_scope_groups=True)

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        assert normalize_rendered_output(fake._loaded_resources_container) == (
            "[Extensions]\n  primary-package, primary-package:../sibling-package"
        )

    def test_captures_mixed_extension_layouts_in_expanded_output(self):
        fake = create_show_loaded_resources_fake(
            quiet_startup=False,
            tool_output_expanded=True,
            extensions=create_extension_fixtures(),
            use_real_scope_groups=True,
        )

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        assert normalize_rendered_output(fake._loaded_resources_container) == (
            "[Extensions]\n"
            "  project\n"
            "    /tmp/project/.pi/extensions/answer.py\n"
            "    /tmp/project/.pi/extensions/local-index\n"
            "    git:github.com/HazAT/pi-interactive-subagents\n"
            "      extensions\n"
            "      extensions/subagents\n"
            "    npm:@scope/pi-scoped\n"
            "      extensions\n"
            "    npm:pi-markdown-preview\n"
            "      extensions\n"
            "  user\n"
            "    /tmp/agent/extensions/user-index\n"
            "  path\n"
            "    /tmp/temp/cli-extension.py"
        )

    def test_shows_context_paths_relative_to_cwd_while_preserving_full_external_paths(self):
        home = os.path.expanduser("~")
        cwd = os.path.join(home, "Development", "pi-mono")
        fake = create_show_loaded_resources_fake(
            quiet_startup=False,
            cwd=cwd,
            context_files=[
                {"path": os.path.join(home, ".pi", "agent", "AGENTS.md")},
                {"path": os.path.join(cwd, "AGENTS.md")},
            ],
        )

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        output = render_all(fake._loaded_resources_container)
        assert "[Context]" in output
        assert "~/.pi/agent/AGENTS.md, AGENTS.md" in output
        assert f"{cwd}/AGENTS.md" not in output

    def test_shows_full_context_paths_when_expanded(self):
        home = os.path.expanduser("~")
        cwd = os.path.join(home, "Development", "pi-mono")
        fake = create_show_loaded_resources_fake(
            quiet_startup=False,
            tool_output_expanded=True,
            cwd=cwd,
            context_files=[
                {"path": os.path.join(home, ".pi", "agent", "AGENTS.md")},
                {"path": os.path.join(cwd, "AGENTS.md")},
            ],
        )

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        output = render_all(fake._loaded_resources_container)
        assert "[Context]" in output
        assert "~/.pi/agent/AGENTS.md" in output
        assert "~/Development/pi-mono/AGENTS.md" in output
        assert "~/.pi/agent/AGENTS.md, AGENTS.md" not in output

    def test_does_not_show_verbose_listing_on_quiet_startup_during_reload(self):
        fake = create_show_loaded_resources_fake(
            quiet_startup=True,
            skills=[{"filePath": "/tmp/skill/SKILL.md", "name": "commit"}],
        )

        InteractiveMode._show_loaded_resources(
            fake,
            {"extensions": [{"path": "/tmp/ext/__init__.py"}], "force": False, "showDiagnosticsWhenQuiet": True},
        )

        assert len(fake._loaded_resources_container.children) == 0

    def test_hides_resource_listing_but_keeps_the_startup_header_with_header_only_quiet_startup(self):
        fake = create_show_loaded_resources_fake(
            quiet_startup="header",
            skills=[{"filePath": "/tmp/skill/SKILL.md", "name": "commit"}],
        )

        InteractiveMode._show_loaded_resources(fake, {"force": False})

        assert len(fake._loaded_resources_container.children) == 0
        assert InteractiveMode._should_show_startup_header(fake) is True
        assert InteractiveMode._should_show_startup_details(fake) is False

    def test_hides_the_startup_header_with_full_quiet_startup_unless_verbose(self):
        quiet = create_show_loaded_resources_fake(quiet_startup=True)
        assert InteractiveMode._should_show_startup_header(quiet) is False
        verbose = create_show_loaded_resources_fake(quiet_startup="header", verbose=True)
        assert InteractiveMode._should_show_startup_details(verbose) is True

    def test_still_shows_diagnostics_on_quiet_startup_when_requested(self):
        fake = create_show_loaded_resources_fake(
            quiet_startup=True,
            skills=[{"filePath": "/tmp/skill/SKILL.md", "name": "commit"}],
            skill_diagnostics=[{"type": "warning", "message": "duplicate skill name"}],
        )

        InteractiveMode._show_loaded_resources(fake, {"force": False, "showDiagnosticsWhenQuiet": True})

        output = render_all(fake._loaded_resources_container)
        assert "[Skill warnings]" in output
        assert "[Skills]" not in output


class TestWorkingStatusEmbedding:
    """Mirror of pi's status-indicator.test.ts editor-border cases."""

    @pytest.mark.tonio
    async def test_keeps_the_top_border_unchanged_unless_the_editor_opts_in(self):
        await init_theme("dark")
        tui = SimpleNamespace(request_render=lambda: None, terminal=SimpleNamespace(rows=10))
        editor = CustomEditor(tui, get_editor_theme(), KeybindingsManager.in_memory())
        indicator = WorkingStatusIndicator(tui, "Working")
        editor.set_working_status_indicator(indicator)

        assert strip_ansi(editor.render(20)[0]) == "─" * 20
        standalone_line = indicator.render(20)[1]
        assert theme.get_fg_ansi("accent") in standalone_line
        assert theme.get_fg_ansi("muted") in standalone_line
        indicator.dispose()

    @pytest.mark.tonio
    async def test_embeds_the_working_indicator_when_the_editor_opts_in(self):
        await init_theme("dark")
        tui = SimpleNamespace(request_render=lambda: None, terminal=SimpleNamespace(rows=10))
        editor = CustomEditor(tui, get_editor_theme(), KeybindingsManager.in_memory(), {"embedWorkingStatus": True})
        assert editor.embed_working_status is True
        editor.border_color = theme.get_thinking_border_color("high")
        with manual_ui_timers():
            indicator = WorkingStatusIndicator(tui, "Working", None, lambda text: editor.border_color(text))
        editor.set_working_status_indicator(indicator)

        top_border = editor.render(20)[0]
        assert strip_ansi(top_border) == "── ⠋ Working ───────"
        assert visible_width(top_border) == 20
        assert len(top_border.split(theme.get_fg_ansi("thinkingHigh"))) == 5
        indicator.dispose()

    @pytest.mark.tonio
    async def test_embeds_compaction_summary_and_retry_labels_within_the_border_width(self):
        await init_theme("dark")
        tui = SimpleNamespace(
            request_render=lambda: None, terminal=SimpleNamespace(rows=10), state_lock=threading.RLock()
        )
        editor = CustomEditor(tui, get_editor_theme(), KeybindingsManager.in_memory(), {"embedWorkingStatus": True})
        # Spinners and the retry countdown stay put until the test ticks them.
        with manual_ui_timers():
            retry = RetryStatusIndicator(tui, 1, 3, 3000)
            indicators = [
                CompactionStatusIndicator(tui, "manual"),
                CompactionStatusIndicator(tui, "threshold"),
                CompactionStatusIndicator(tui, "overflow"),
                BranchSummaryStatusIndicator(tui),
                retry,
            ]
        try:
            for indicator in indicators:
                editor.set_working_status_indicator(indicator)
                label = strip_ansi(indicator.render(120)[1]).strip()
                assert f"── {label} " in strip_ansi(editor.render(120)[0])
                for width in (1, 4, 10, 20, 80, 120):
                    assert visible_width(editor.render(width)[0]) == width
            # pi advances fake timers by one second; the countdown's tick is
            # what that fires.
            retry._countdown._tick()
            assert "Retrying (1/3) in 2s" in strip_ansi(editor.render(120)[0])
            editor.set_working_status_indicator(None)
            assert strip_ansi(editor.render(120)[0]) == "─" * 120
        finally:
            for indicator in indicators:
                indicator.dispose()


class TestShowManagedToolStatus:
    @pytest.mark.tonio
    async def test_renders_tool_updates_as_one_contiguous_group(self):
        await init_theme("dark")
        fake = SimpleNamespace(
            _chat_container=Container(),
            _managed_tool_status_started=False,
            _last_status_spacer=None,
            _last_status_text=None,
        )
        # Helpers take the UI state lock.
        fake.ui = SimpleNamespace(request_render=lambda force=False: None, state_lock=threading.RLock())

        InteractiveMode._show_managed_tool_status(fake, {"type": "info", "message": "fd downloading"})
        InteractiveMode._show_managed_tool_status(fake, {"type": "info", "message": "rg downloading"})
        InteractiveMode._show_managed_tool_status(fake, {"type": "warning", "message": "rg failed"})

        assert len(fake._chat_container.children) == 4
        assert normalize_rendered_output(fake._chat_container) == (
            "fd downloading\n rg downloading\n Warning: rg failed"
        )
