"""Mirror of pi coding-agent test/wsl.test.ts.

pi mocks `readFileSync`; here the `/proc/version` read is swapped by
shadowing `open` in the `wsl` module.
"""

import io

import pytest

from pidrei.utils import wsl
from pidrei.utils.wsl import is_wsl_blocking


WSL2_RELEASE = "Linux version 6.6.87.2-microsoft-standard-WSL2 (root@...) #1 SMP PREEMPT_DYNAMIC"
LINUX_RELEASE = "Linux version 6.8.0-45-generic (buildd@...) #45-Ubuntu SMP PREEMPT_DYNAMIC"


class _ProcVersion:
    """Stands in for `open` in the `wsl` module: records each call and
    answers with `release`, or raises `error` when set."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.release = LINUX_RELEASE
        self.error: OSError | None = None

    def __call__(self, path, **kwargs):
        self.calls.append((path, kwargs))
        if self.error is not None:
            raise self.error
        return io.StringIO(self.release)


@pytest.fixture
def proc_version(monkeypatch):
    fake = _ProcVersion()
    monkeypatch.setattr(wsl, "open", fake, raising=False)
    return fake


@pytest.mark.parametrize(
    "env",
    [{"WSL_DISTRO_NAME": "Ubuntu"}, {"WSL_INTEROP": "/run/WSL/123_interop"}, {"WSLENV": "WT_SESSION/u"}],
    ids=["WSL_DISTRO_NAME", "WSL_INTEROP", "WSLENV"],
)
def test_detects_wsl_from_env_without_reading_proc_version(proc_version, env):
    assert is_wsl_blocking("linux", env) is True
    assert proc_version.calls == []


def test_detects_wsl_from_the_kernel_release_when_the_wsl_variables_are_missing(proc_version):
    # A shell started by a systemd user service (the Rex terminal) has no WSL variables.
    proc_version.release = WSL2_RELEASE
    assert is_wsl_blocking("linux", {}) is True
    assert proc_version.calls == [("/proc/version", {"encoding": "utf-8", "errors": "replace"})]


def test_is_false_on_plain_linux_and_when_proc_version_cannot_be_read(proc_version):
    assert is_wsl_blocking("linux", {}) is False
    proc_version.error = FileNotFoundError("ENOENT")
    assert is_wsl_blocking("linux", {}) is False


def test_is_false_on_other_platforms_even_with_wsl_variables_set(proc_version):
    # Windows can carry WSLENV in its own environment.
    assert is_wsl_blocking("win32", {"WSLENV": "WT_SESSION/u"}) is False
    assert is_wsl_blocking("darwin", {"WSL_DISTRO_NAME": "Ubuntu"}) is False
    assert proc_version.calls == []
