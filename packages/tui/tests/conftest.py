import warnings

import pytest

from pidrei_tui import keybindings, terminal_image, utils


@pytest.fixture(autouse=True)
def _tonio_runtime(tonio_runtime):
    """Every test pulls in the runtime: `clock.monotonic` reads its clock, and
    async fixtures then run for plain sync tests too. The clock seams are
    guarded by the root conftest."""


@pytest.fixture(autouse=True, scope="session")
def _jieba_loaded():
    """Word segmentation loads jieba in the background on the first Han run;
    tests see it loaded from the start, so a Han expectation never depends on
    whether an earlier test happened to start the load."""
    utils._initialize_jieba()


@pytest.fixture(autouse=True)
def _global_keybindings_guard():
    """Reset of the process-wide keybindings.

    `set_keybindings` installs the manager every component reads its keys
    and key hints from, and `get_keybindings` installs the defaults on first
    use. A manager left behind decides what later tests see: a test then
    passes or fails by the tests that ran before it. Reset silently: the
    lazy default sets it too, so only the reset matters.
    """
    yield
    keybindings._global_keybindings = None


@pytest.fixture(autouse=True)
def _capability_overrides_guard():
    """Fail-loud reset of the process-wide terminal capability overrides.

    `set_capability_overrides` (0.84.4) keeps a module-level override dict and
    invalidates the capability cache when it changes; a test that leaves it
    populated silently rewrites `get_capabilities()` for every later test in
    the shared runtime. The warning names the polluting test; the reset keeps
    the poison from spreading.
    """
    yield
    if terminal_image.get_capability_overrides():
        terminal_image.set_capability_overrides({})
        warnings.warn(
            "test left pidrei_tui's terminal capability overrides set "
            "(set_capability_overrides was not restored); reset to auto-detection",
            stacklevel=1,
        )
