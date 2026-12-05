"""Mirror of pi coding-agent test/clipboard-image.test.ts.

pi mocks `runClipboardCommand` and its native clipboard helper; here
`run_clipboard_command` is swapped on the module. pidrei has no native helper
(see `clipboard_image.py`), so the darwin/win32 native-read cases, "returns null
without a native helper" and the native-error propagation cases have nothing to
mirror, and the Linux cases where pi's last resort is the native X11 reader
assert pidrei's end of the chain instead: no image. pi's Termux case is not
mirrored: Android is not a pidrei platform.
"""

import builtins
import contextlib

import pytest
from tonio.colored import fs

from pidrei.utils import clipboard_image, wsl
from pidrei.utils.clipboard_image import read_clipboard_image


PNG = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52])


def _open_hiding_proc_version(path, *args, **kwargs):
    if path == "/proc/version":
        raise FileNotFoundError("ENOENT")
    return builtins.open(path, *args, **kwargs)


@contextlib.contextmanager
def _commands(result):
    """Swap the command runner; `result(command, args)` is awaited per call."""
    calls: list[tuple[str, list[str]]] = []

    async def run(command, args, **_options):
        calls.append((command, list(args)))
        return await result(command, args)

    original = clipboard_image.run_clipboard_command
    clipboard_image.run_clipboard_command = run
    # Tests select WSL through its variables; hide the host's /proc/version so a WSL host behaves like any Linux host.
    wsl.open = _open_hiding_proc_version
    try:
        yield calls
    finally:
        del wsl.open
        clipboard_image.run_clipboard_command = original


@pytest.mark.tonio
@pytest.mark.parametrize("present", [True, False])
@pytest.mark.parametrize(
    ("backend", "command", "env"),
    [
        ("wayland", "wl-paste", {"WAYLAND_DISPLAY": "1", "DISPLAY": ":0"}),
        ("x11", "xclip", {"DISPLAY": ":0"}),
    ],
)
async def test_command_image_presence_stops_fallback(backend, command, env, present):
    async def result(name, args):
        assert name == command
        listing = "--list-types" in args or "TARGETS" in args
        if listing:
            return b"text/plain\nimage/png\n" if present else b"text/plain\n"
        return PNG

    with _commands(result) as calls:
        image = await read_clipboard_image({"platform": "linux", "env": env})

    assert image == ({"bytes": PNG, "mimeType": "image/png"} if present else None)
    assert len(calls) == (2 if present else 1)


@pytest.mark.tonio
async def test_x11_command_failures_read_as_no_image():
    # pi's native X11 reader answers after these failures; pidrei has none.
    async def result(_name, _args):
        return None

    with _commands(result) as calls:
        assert await read_clipboard_image({"platform": "linux", "env": {"DISPLAY": ":0"}}) is None

    assert [name for name, _ in calls] == ["xclip"]


@pytest.mark.tonio
async def test_x11_does_not_probe_image_types_when_targets_fails():
    # Regression test for #9786.
    async def result(_name, args):
        return None if "TARGETS" in args else b"hello"

    with _commands(result) as calls:
        assert await read_clipboard_image({"platform": "linux", "env": {"DISPLAY": ":0"}}) is None

    assert calls == [("xclip", ["-selection", "clipboard", "-t", "TARGETS", "-o"])]


@pytest.mark.tonio
async def test_x11_does_not_probe_unadvertised_image_types():
    async def result(_name, args):
        if "TARGETS" in args:
            return b"image/png\n"
        if "image/png" in args:
            return None
        return b"hello"

    with _commands(result) as calls:
        assert await read_clipboard_image({"platform": "linux", "env": {"DISPLAY": ":0"}}) is None

    assert [args[3] for _, args in calls] == ["TARGETS", "image/png"]


@pytest.mark.tonio
async def test_wayland_falls_back_to_x11_after_wl_paste_fails():
    async def result(name, args):
        if name == "wl-paste":
            return None
        return b"image/png\n" if "TARGETS" in args else PNG

    with _commands(result):
        image = await read_clipboard_image({"platform": "linux", "env": {"WAYLAND_DISPLAY": "1"}})

    assert image == {"bytes": PNG, "mimeType": "image/png"}


@pytest.mark.tonio
async def test_wsl_tries_powershell_after_the_linux_tools_fail():
    tmp_file: str | None = None

    async def result(name, args):
        nonlocal tmp_file
        if name in ("wl-paste", "xclip"):
            return None
        if name == "wslpath":
            tmp_file = args[1]
            return b"C:\\Users\\O'Hare\\clip.png\n"
        if name == "powershell.exe":
            assert "$path = 'C:\\Users\\O''Hare\\clip.png'" in args[2]
            assert tmp_file is not None, "wslpath should be called before powershell.exe"
            await fs.Path(tmp_file).write_bytes(PNG)
            return b"ok\n"
        raise AssertionError(f"Unexpected command: {name}")

    with _commands(result):
        image = await read_clipboard_image({"platform": "linux", "env": {"WSL_DISTRO_NAME": "Ubuntu"}})

    assert image == {"bytes": PNG, "mimeType": "image/png"}
