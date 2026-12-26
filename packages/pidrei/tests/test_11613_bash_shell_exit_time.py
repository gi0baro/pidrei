"""Mirror of pi's suite/regressions/11613-bash-shell-exit-time.test.ts.

When a timeout hits after the shell exited, the tool reports how long the
shell ran. That clock started after the setup that follows `open_process()`,
while the shell already runs once `open_process()` returned. Slow setup made
a shell that ran `sleep 0.2` report "after 0 seconds". The clock now starts
before that setup.

Adaptations:
- pi busy-waits 400 ms in `trackDetachedChildPid` and asserts a reported run
  time of at least 0.2 s. Here `clock.monotonic` is a manual clock that only
  the patched `track_detached_child_pid` advances, by 0.4 s, so the reported
  time is exact and nothing measured is asserted.
- The shell does not sleep first: its run time is the manual clock's, and the
  deadline is a real wait for the 0.6 s left of the timeout, which the shell
  has to beat.
- The post-exit grace window is widened and the background writer and the
  call are bounded, as in test_11613_bash_timeout_after_shell_exit.py.
"""

import pytest
from tonio.colored import time as tonio_time

import pidrei.core.tools.bash as bash_module
from pidrei.core.tools import create_bash_tool
from pidrei_utils import clock as clock_module


# Bounds the call: far past the deadline, well short of the writer's own end.
CALL_BOUND_S = 5
# Prints `tick` every 20 ms for about ten seconds, then stops by itself.
BOUNDED_WRITER = "i=0; while [ $i -lt 500 ]; do echo tick; sleep 0.02; i=$((i + 1)); done"


@pytest.mark.tonio
async def test_counts_the_shells_run_time_from_when_open_process_returned(tmp_path, monkeypatch):
    clock = {"now_s": 0.0}
    monkeypatch.setattr(clock_module, "monotonic", lambda: clock["now_s"])
    track_detached_child_pid = bash_module.track_detached_child_pid

    def slow_track_detached_child_pid(pid: int) -> None:
        clock["now_s"] += 0.4
        track_detached_child_pid(pid)

    monkeypatch.setattr(bash_module, "track_detached_child_pid", slow_track_detached_child_pid)
    monkeypatch.setattr(bash_module, "EXIT_STDIO_GRACE_S", 30.0)
    bash_tool = create_bash_tool(str(tmp_path))

    with pytest.raises(Exception) as excinfo:
        await tonio_time.timeout(
            bash_tool.execute(
                "test-11613-clock", {"command": f"({BOUNDED_WRITER}) & echo boom >&2; exit 3", "timeout": 1}
            ),
            CALL_BOUND_S,
        )

    assert "The shell exited with code 3 after 0.4 seconds" in str(excinfo.value)
