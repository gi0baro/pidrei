"""Mirror of pi coding-agent src/modes/interactive/external-editor.ts."""

import os
import re
import shutil
import signal
import tempfile

import tonio.colored as tonio
from tonio.colored import fs

from pidrei_tui import TUI, TuiMainScreen

from ...core.output_guard import drain_output, write_stdout
from ...utils.text import strip_bom


async def stop_for_external_editor(tui: TUI) -> None:
    """Leave the transcript in terminal scrollback while the external editor owns the terminal."""
    if tui.mode == "regular":
        await tui.stop()
        return

    # Without a viewport height the fullscreen layout gives the transcript just one row.
    # Render the same children directly, clearing the previous dump on repeated launches.
    await tui.stop({"preserveScreen": True})
    # The agent keeps changing the tree meanwhile; the new renderer shares the terminal's state lock.
    with tui.state_lock:
        transcript = TuiMainScreen(tui.terminal, tui.get_show_hardware_cursor())
        for child in tui.children:
            transcript.add_child(child)
    # The fullscreen renderer released the terminal when it stopped; the stop below releases it again.
    tui.terminal.arm()
    await transcript.render_now(True)
    await transcript.stop()


def _signal_name(signum: int) -> str:
    try:
        return signal.Signals(signum).name
    except ValueError:
        return f"signal {signum}"


async def edit_in_external_editor(options: dict) -> dict:
    """Run ``options["command"]`` on ``options["content"]`` in a temp file.

    Returns ``{"status": "complete", "content": ...}`` or
    ``{"status": "failed", "message": ...}``.
    """
    directory: str | None = None
    try:
        directory = await tonio.spawn_blocking(tempfile.mkdtemp, prefix="pidrei-editor-")
        file_path = os.path.join(directory, "prompt.md")
        # pi does these synchronously around the editor process; here they go
        # through `fs` like every other read/write. `tempfile` and
        # `shutil.rmtree` have no `fs` equivalent, so those use the pool
        # directly.
        await fs.Path(file_path).write_text(options["content"], encoding="utf-8")
        editor, *editor_args = options["command"].split(" ")
        write_stdout(f"Launching external editor: {options['command']}\npidrei will resume when the editor exits.\n")
        # On the terminal before the editor takes it over.
        await drain_output()

        # The editor inherits pidrei's cwd so project-relative paths, integrated terminals,
        # and similar editor features keep working.
        try:
            process = await tonio.open_process([editor, *editor_args, file_path])
            exit_code = await process.wait()
        except Exception:
            # The editor could not be launched.
            return {"status": "failed", "message": f"Failed to launch external editor: {options['command']}"}

        if exit_code != 0:
            # A negative return code is the signal that ended the editor.
            exit_text = f"code {exit_code}" if exit_code > 0 else _signal_name(-exit_code)
            return {"status": "failed", "message": f"External editor exited with {exit_text}; prompt unchanged"}

        content = strip_bom(await fs.Path(file_path).read_text(encoding="utf-8"))
        return {"status": "complete", "content": re.sub(r"\n$", "", content)}
    except Exception as error:
        # Callers start the editor from key handlers, where a raised error would crash pidrei. A full or
        # unwritable temp dir lands here.
        return {"status": "failed", "message": f"External editor failed: {error}; prompt unchanged"}
    finally:
        # Cleanup is best effort.
        if directory is not None:
            await tonio.spawn_blocking(shutil.rmtree, directory, ignore_errors=True)
