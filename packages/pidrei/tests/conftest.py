import importlib
import os
import signal
import warnings

import pytest

from pidrei.core import output_guard
from pidrei.utils import fd_io
from pidrei_ai import classifier_api_registry, images_api_registry
from pidrei_ai.api import anthropic_messages, strict_tool_rejections
from pidrei_ai.auth import anthropic_federation, google_adc
from pidrei_ai.providers.classifiers import register_builtins as _classifiers  # noqa: F401 - registers on import
from pidrei_ai.providers.images import register_builtins as _images  # noqa: F401 - registers on import
from pidrei_http import http
from pidrei_mcp.transports import stdio
from pidrei_tui import keybindings as tui_keybindings, terminal_image, utils as tui_utils


_HTTP_SEAM_FUNCTIONS = {"client_for": http.client_for, "shared_client": http.shared_client}
_CLASSIFIER_API_BUILTINS = classifier_api_registry.snapshot_classifier_api_registry()
_IMAGES_API_BUILTINS = images_api_registry.snapshot_images_api_registry()


@pytest.fixture(autouse=True)
def _tonio_runtime(tonio_runtime):
    """Every test pulls in the runtime, so async fixtures run for plain sync
    tests too (tonio's plugin only handles them where `tonio_runtime` is part
    of the test's fixture closure)."""


@pytest.fixture(autouse=True)
def _http_seam_guard():
    """Fail-loud restore of the HTTP seam's client lookups.

    Tests reach the seam through the management and catalog requests; one
    that replaces `http.client_for` (or `shared_client`) and leaves it would
    serve its fake client to every later request in the shared runtime. The
    warning names the polluting test; the restore keeps the fake from
    spreading.
    """
    yield
    for name, original in _HTTP_SEAM_FUNCTIONS.items():
        if getattr(http, name) is not original:
            setattr(http, name, original)
            warnings.warn(f"test left pidrei_http.http.{name} replaced; restored", stacklevel=1)


@pytest.fixture(autouse=True)
def _live_process_groups_guard():
    """Fail-loud cleanup of stdio MCP servers a test left running (see the
    mcp package's conftest): the MCP extension and `pidrei mcp` suites start
    real ones."""
    yield
    with stdio._live_guard:
        leftover = list(stdio._live_process_groups)
        stdio._live_process_groups.clear()
    for pid in leftover:
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass
    if leftover:
        warnings.warn(f"test left stdio MCP servers running (process groups {leftover}); killed", stacklevel=1)


@pytest.fixture(autouse=True, scope="session")
def _jieba_loaded():
    """Word segmentation loads jieba in the background on the first Han run;
    tests see it loaded from the start, so a Han expectation never depends on
    whether an earlier test happened to start the load."""
    tui_utils._initialize_jieba()


@pytest.fixture(autouse=True)
def _theme_json_validator_guard():
    """Fail-loud check of the process-wide theme JSON validator.

    `set_theme_json_validator` is a set-once startup install (pi's module
    `let`); a test that installs it would make every later custom-theme load
    validate, which no test may rely on by accident. The install is left in
    place so the warning names the polluting test rather than masking it.
    """
    # The package re-exports the `theme` proxy under the submodule's name, so
    # attribute-style imports resolve to the proxy; go through the registry.
    theme_module = importlib.import_module("pidrei.modes.interactive.theme.theme")
    before = theme_module._theme_json_validator
    yield
    if theme_module._theme_json_validator is not before:
        warnings.warn(
            "test changed the theme JSON validator (set_theme_json_validator) and did not restore it",
            stacklevel=1,
        )


@pytest.fixture(autouse=True)
def _terminal_colors_guard():
    """Fail-loud reset of the process-wide terminal colors in the theme module.

    `set_terminal_colors`/`set_terminal_color_scheme` record what the terminal
    reported, and every theme resolves "" tokens (and the system theme its
    whole palette and light/dark appearance) from them; a test that feeds
    reports and leaves them set changes every later test's colors. The warning
    names the polluting test; the reset keeps the poison from spreading. The
    pending flag is reset silently: every `InteractiveThemeController`
    construction sets it (production behavior), so only its reset matters.
    """
    theme_module = importlib.import_module("pidrei.modes.interactive.theme.theme")
    yield
    # A timed-out query records a report of Nones: nothing reported, nothing left.
    left_colors = (
        any(value is not None for value in theme_module._terminal_colors.values())
        or theme_module._terminal_color_scheme is not None
    )
    theme_module.set_terminal_colors({})
    theme_module.set_terminal_color_scheme(None)
    if left_colors:
        warnings.warn(
            "test left the theme module's terminal colors set "
            "(set_terminal_colors/set_terminal_color_scheme were not reset); reset",
            stacklevel=1,
        )


@pytest.fixture(autouse=True)
def _capability_overrides_guard():
    """Fail-loud reset of the process-wide terminal capability overrides.

    `set_capability_overrides` (0.84.4) keeps a module-level override dict and
    invalidates the capability cache when it changes; this suite reaches it
    through production paths (`InteractiveMode.__init__`,
    `_apply_runtime_settings`, `create_startup_tui`), so a test driving those
    with terminal settings would silently rewrite `get_capabilities()` for
    every later test in the shared runtime. The warning names the polluting
    test; the reset keeps the poison from spreading.
    """
    yield
    if terminal_image.get_capability_overrides():
        terminal_image.set_capability_overrides({})
        warnings.warn(
            "test left pidrei_tui's terminal capability overrides set "
            "(set_capability_overrides was not restored); reset to auto-detection",
            stacklevel=1,
        )


@pytest.fixture(autouse=True)
def _global_keybindings_guard():
    """Reset of pidrei_tui's process-wide keybindings.

    `set_keybindings` installs the manager every component reads its keys
    and key hints from, and `get_keybindings` installs the TUI defaults on
    first use. A manager left behind decides what later tests see: a test
    then passes or fails by the tests that ran before it. Reset silently:
    production paths (`InteractiveMode`) install it too, so only the reset
    matters. A test that needs app keybindings installs them itself.
    """
    yield
    tui_keybindings._global_keybindings = None


@pytest.fixture(autouse=True)
def _anthropic_federation_cache_guard():
    """Fail-loud reset of pidrei_ai's process-wide Anthropic federation token
    cache: a session streaming Anthropic with the federation variables set
    publishes it, and a leftover cache would serve its token to every later
    federated request in the shared runtime."""
    yield
    if anthropic_federation.reset_federation_token_cache():
        warnings.warn(
            "test left the Anthropic federation token cache set (reset_federation_token_cache was not called); reset",
            stacklevel=1,
        )


@pytest.fixture(autouse=True)
def _anthropic_thread_state_guard():
    """Fail-loud reset of pidrei_ai's process-wide Anthropic message thread
    state: a session streaming Anthropic on a threads endpoint records where
    its next request can continue, and an entry a test leaves behind (no
    session dispose, no `cleanup_session_resources`) would turn a later
    test's request with the same session id into a `continue` without
    `system` and `tools`."""
    yield
    if anthropic_messages.reset_thread_state():
        warnings.warn(
            "test left Anthropic message thread state set (cleanup_session_resources was not called); reset",
            stacklevel=1,
        )


@pytest.fixture(autouse=True)
def _strict_tool_rejection_sessions_guard():
    """Fail-loud reset of pidrei_ai's process-wide set of sessions whose
    strict tools Claude rejected: a session whose Anthropic or Bedrock strict
    tools were rejected is remembered, and one a test leaves marked would send
    a later test's `strict: "prefer"` tools non-strict from the first request."""
    yield
    if strict_tool_rejections.reset_sessions_with_rejected_strict_tools():
        warnings.warn(
            "test left sessions marked with rejected strict tools (cleanup_session_resources was not called); reset",
            stacklevel=1,
        )


@pytest.fixture(autouse=True)
def _google_adc_token_cache_guard():
    """Fail-loud reset of pidrei_ai's process-wide Google ADC token cache: a
    session streaming Vertex AI on ADC fills it, and a leftover token would be
    served to every later Vertex request for that credential."""
    yield
    if google_adc.reset_google_adc_token_cache():
        warnings.warn(
            "test left Google ADC access tokens cached (reset_google_adc_token_cache was not called); reset",
            stacklevel=1,
        )


@pytest.fixture(autouse=True)
def _classifier_api_registry_guard():
    """Fail-loud reset of pidrei_ai's process-wide classifier API registry:
    the composer falls back to it for every api a provider does not implement,
    so an implementation a test registers and leaves would serve later tests."""
    yield
    if classifier_api_registry.reset_classifier_api_registry(_CLASSIFIER_API_BUILTINS):
        warnings.warn(
            "test left the classifier API registry changed (register_classifier_api_provider was not undone); reset",
            stacklevel=1,
        )


@pytest.fixture(autouse=True)
def _images_api_registry_guard():
    """Fail-loud reset of pidrei_ai's process-wide images API registry, as
    `_classifier_api_registry_guard`."""
    yield
    if images_api_registry.reset_images_api_registry(_IMAGES_API_BUILTINS):
        warnings.warn(
            "test left the images API registry changed (register_images_api_provider was not undone); reset",
            stacklevel=1,
        )


@pytest.fixture(autouse=True)
def _suspended_stdio_guard():
    """Fail-loud reset of the flags `suspend_stdio` keeps for the resume.

    `fd_io.suspend_stdio` stores the stdio flags it found in a module-level
    value until `resume_stdio` puts them back; a test that calls the first
    without the second would have a later suspend keep the stale ones.
    """
    yield
    if fd_io._suspended_flags is not None:
        fd_io._suspended_flags = None
        warnings.warn(
            "test left stdio suspended (fd_io.suspend_stdio without resume_stdio); reset",
            stacklevel=1,
        )


@pytest.fixture(autouse=True)
def _output_guard_guard():
    """Fail-loud check of the process-wide stdio writer and stdout takeover.

    With the writer stopped, every stdio write in the suite goes straight to
    the (captured) fd; a test that leaves it running would queue every later
    test's writes behind a writer bound to whatever fds that test installed,
    and a leftover takeover reroutes every later `write_stdout` to stderr. The
    takeover is undone here; the writer cannot be (stopping it awaits), so the
    warning names the polluting test.
    """
    yield
    if output_guard._sender is not None:
        warnings.warn(
            "test left the output guard's writer running (start_output_writer without stop_output_writer)",
            stacklevel=1,
        )
    if output_guard.is_stdout_taken_over():
        output_guard.restore_stdout()
        warnings.warn("test left stdout taken over (take_over_stdout without restore_stdout); restored", stacklevel=1)


def pytest_configure(config):
    # pi's model-registry tests used to really fetch pi.dev catalogs; since
    # 0.83.0 pi also runs its suite with PI_OFFLINE=1 (opt-out per test via
    # allowNetwork()). pidrei tests stay hermetic the same way: the PI_OFFLINE
    # equivalent disables the remote-catalog network path for every runtime
    # built in this suite; tests that exercise network code paths against
    # local mocks pop the variable themselves.
    os.environ["PIDREI_OFFLINE"] = "1"
