"""Mirror of pi coding-agent test/grep-abort-before-spawn.test.ts.

pi mocks `child_process.spawn` and `ensureTool`. The seams here are grep's own
module bindings, as in `test_find_abort_before_spawn.py`: `ensure_tool`, and
`_run_streaming_lines`, which records a call instead of starting ripgrep.
"""

import pytest

import pidrei.core.tools.grep as grep_module
from pidrei.core.tools.grep import create_grep_tool_definition
from pidrei_utils.cancel import CancelToken


@pytest.mark.tonio
async def test_does_not_start_ripgrep_after_an_abort_while_it_looks_up_the_paths_spellings(monkeypatch, tmp_path):
    cancel = CancelToken()
    spawned: list[list[str]] = []

    async def fake_ensure_tool(_tool, _on_status=None):
        return "rg"

    async def recording_run_streaming_lines(argv, _cancel, _on_line, *, cwd=None):
        spawned.append(argv)
        return 0, ""

    monkeypatch.setattr(grep_module, "ensure_tool", fake_ensure_tool)
    monkeypatch.setattr(grep_module, "_run_streaming_lines", recording_run_streaming_lines)

    class Operations:
        async def is_directory(self, _absolute_path: str) -> bool:
            cancel.cancel()
            raise FileNotFoundError("missing")

    definition = create_grep_tool_definition(str(tmp_path), operations=Operations())
    with pytest.raises(Exception, match="Operation aborted"):
        await definition.execute("call-1", {"pattern": "a", "path": "meeting\u3000notes"}, cancel, None, None)

    assert spawned == []
