"""Mirror of pi coding-agent test/tools.test.ts.

Adaptations: the win32-only shell tests (stdin transport, legacy WSL bash)
are not ported; the getShellConfig spy tests patch the bash module binding
in-test; grep/find tests run against the system rg/fd (skipped when absent);
the unified patch is applied with the same hand-rolled applier used by the
agent-package mirror.
"""

import base64
import dataclasses
import errno
import math
import os
import re
import shutil
import struct
import sys
from types import SimpleNamespace

import pytest
import tonio.colored as tonio
from tonio.colored import time as tonio_time

import pidrei.core.tools.bash as bash_module
import pidrei.core.tools.find as find_module
import pidrei.core.tools.grep as grep_module
import pidrei.core.tools.ls as ls_module
import pidrei.core.tools.read as read_module
from pidrei.core.bash_executor import execute_bash_with_operations
from pidrei.core.extensions.types import ExtensionContext
from pidrei.core.tools import (
    create_bash_tool,
    create_edit_tool,
    create_find_tool,
    create_grep_tool,
    create_local_bash_operations,
    create_ls_tool,
    create_read_tool,
    create_write_tool,
)
from pidrei.core.tools.bash import (
    BASH_TOOL_CONFIG,
    BashExecResult,
    ShellToolConfig,
    create_bash_tool_definition,
    create_shell_tool_definition,
)
from pidrei.core.tools.edit import create_edit_tool_definition
from pidrei.core.tools.edit_diff import (
    Edit,
    EditDiffError,
    TextReplacement,
    apply_edits_to_normalized_content,
    apply_replacements_to_original,
    compute_edits_diff,
    normalize_to_lf,
)
from pidrei.core.tools.find import FindToolDetails, create_find_tool_definition
from pidrei.core.tools.grep import create_grep_tool_definition
from pidrei.core.tools.ls import LsToolDetails, create_ls_tool_definition
from pidrei.core.tools.read import create_read_tool_definition
from pidrei.core.tools.renderers.bash import _format_shell_call
from pidrei.core.tools.truncate import truncate_head
from pidrei.core.tools.write import create_write_tool_definition
from pidrei.modes.interactive.components import ToolExecutionComponent
from pidrei.modes.interactive.theme import init_theme
from pidrei.utils.ansi import strip_ansi
from pidrei_utils.cancel import CancelToken


HAS_RG = shutil.which("rg") is not None
HAS_FD = shutil.which("fd") is not None


def get_text_output(result) -> str:
    return "\n".join(block.text for block in result.content if getattr(block, "type", None) == "text")


def apply_patch(original: str, patch: str) -> str:
    """Minimal unified-diff applier (mirror of the agent-package test helper)."""
    lines = original.split("\n")
    result: list[str] = []
    cursor = 0
    for line in patch.split("\n"):
        if line.startswith(("---", "+++")) or not line:
            continue
        if line.startswith("@@"):
            header = line.split("@@")[1].strip()
            old_start = int(header.split(" ")[0].lstrip("-").split(",")[0])
            while cursor < old_start - 1:
                result.append(lines[cursor])
                cursor += 1
            continue
        if line.startswith("+"):
            result.append(line[1:])
        elif line.startswith("-"):
            cursor += 1
        elif line.startswith(" "):
            result.append(line[1:])
            cursor += 1
        elif line == "\\ No newline at end of file":
            continue
    result.extend(lines[cursor:])
    return "\n".join(result)


def create_tiny_bmp_1x1_red_24bpp() -> bytes:
    buffer = bytearray(58)
    buffer[0:2] = b"BM"
    struct.pack_into("<I", buffer, 2, len(buffer))
    struct.pack_into("<I", buffer, 10, 54)
    struct.pack_into("<I", buffer, 14, 40)
    struct.pack_into("<i", buffer, 18, 1)
    struct.pack_into("<i", buffer, 22, 1)
    struct.pack_into("<H", buffer, 26, 1)
    struct.pack_into("<H", buffer, 28, 24)
    struct.pack_into("<I", buffer, 30, 0)
    struct.pack_into("<I", buffer, 34, 4)
    buffer[56] = 0xFF
    return bytes(buffer)


PNG_1X1_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAX+XDSwAAAABJRU5ErkJggg=="


class TestReadTool:
    @pytest.mark.tonio
    async def test_reads_file_contents_that_fit_within_limits(self, tmp_path):
        test_file = tmp_path / "test.txt"
        content = "Hello, world!\nLine 2\nLine 3"
        test_file.write_text(content)
        read_tool = create_read_tool(str(tmp_path))

        result = await read_tool.execute("test-call-1", {"path": str(test_file)})

        assert get_text_output(result) == content
        assert "Use offset=" not in get_text_output(result)
        assert result.details is None
        assert result.structured_content == content

    @pytest.mark.tonio
    async def test_handles_non_existent_files(self, tmp_path):
        read_tool = create_read_tool(str(tmp_path))
        with pytest.raises(Exception, match="No such file|not found"):
            await read_tool.execute("test-call-2", {"path": str(tmp_path / "nonexistent.txt")})

    @pytest.mark.tonio
    async def test_truncates_files_exceeding_line_limit(self, tmp_path):
        test_file = tmp_path / "large.txt"
        test_file.write_text("\n".join(f"Line {i + 1}" for i in range(2500)))
        read_tool = create_read_tool(str(tmp_path))

        result = await read_tool.execute("test-call-3", {"path": str(test_file)})
        output = get_text_output(result)

        assert "Line 1" in output
        assert "Line 2000" in output
        assert "Line 2001" not in output
        assert "[Showing lines 1-2000 of 2500. Use offset=2001 to continue.]" in output

    @pytest.mark.tonio
    async def test_truncates_when_byte_limit_exceeded(self, tmp_path):
        import re

        test_file = tmp_path / "large-bytes.txt"
        test_file.write_text("\n".join(f"Line {i + 1}: {'x' * 200}" for i in range(500)))
        read_tool = create_read_tool(str(tmp_path))

        result = await read_tool.execute("test-call-4", {"path": str(test_file)})
        output = get_text_output(result)

        assert "Line 1:" in output
        assert re.search(r"\[Showing lines 1-\d+ of 500 \(.* limit\)\. Use offset=\d+ to continue\.\]", output)

    @pytest.mark.tonio
    async def test_handles_offset_parameter(self, tmp_path):
        test_file = tmp_path / "offset-test.txt"
        test_file.write_text("\n".join(f"Line {i + 1}" for i in range(100)))
        read_tool = create_read_tool(str(tmp_path))

        result = await read_tool.execute("test-call-5", {"path": str(test_file), "offset": 51})
        output = get_text_output(result)

        assert "Line 50" not in output
        assert "Line 51" in output
        assert "Line 100" in output
        assert "Use offset=" not in output

    @pytest.mark.tonio
    async def test_handles_limit_parameter(self, tmp_path):
        test_file = tmp_path / "limit-test.txt"
        test_file.write_text("\n".join(f"Line {i + 1}" for i in range(100)))
        read_tool = create_read_tool(str(tmp_path))

        result = await read_tool.execute("test-call-6", {"path": str(test_file), "limit": 10})
        output = get_text_output(result)

        assert "Line 1" in output
        assert "Line 10" in output
        assert "Line 11" not in output
        assert "[90 more lines in file. Use offset=11 to continue.]" in output

    @pytest.mark.tonio
    async def test_handles_offset_and_limit_together(self, tmp_path):
        test_file = tmp_path / "offset-limit-test.txt"
        test_file.write_text("\n".join(f"Line {i + 1}" for i in range(100)))
        read_tool = create_read_tool(str(tmp_path))

        result = await read_tool.execute("test-call-7", {"path": str(test_file), "offset": 41, "limit": 20})
        output = get_text_output(result)

        assert "Line 40" not in output
        assert "Line 41" in output
        assert "Line 60" in output
        assert "Line 61" not in output
        assert "[40 more lines in file. Use offset=61 to continue.]" in output

    @pytest.mark.tonio
    async def test_shows_error_when_offset_is_beyond_file_length(self, tmp_path):
        test_file = tmp_path / "short.txt"
        test_file.write_text("Line 1\nLine 2\nLine 3")
        read_tool = create_read_tool(str(tmp_path))

        with pytest.raises(Exception, match=r"Offset 100 is beyond end of file \(3 lines total\)"):
            await read_tool.execute("test-call-8", {"path": str(test_file), "offset": 100})

    @pytest.mark.tonio
    async def test_includes_truncation_details_when_truncated(self, tmp_path):
        test_file = tmp_path / "large-file.txt"
        test_file.write_text("\n".join(f"Line {i + 1}" for i in range(2500)))
        read_tool = create_read_tool(str(tmp_path))

        result = await read_tool.execute("test-call-9", {"path": str(test_file)})

        assert result.details is not None
        assert result.details.truncation is not None
        assert result.details.truncation.truncated is True
        assert result.details.truncation.truncated_by == "lines"
        assert result.details.truncation.total_lines == 2500
        assert result.details.truncation.output_lines == 2000

    @pytest.mark.tonio
    async def test_detects_image_mime_type_from_file_magic_not_extension(self, tmp_path):
        test_file = tmp_path / "image.txt"
        test_file.write_bytes(base64.b64decode(PNG_1X1_BASE64))
        read_tool = create_read_tool(str(tmp_path))

        result = await read_tool.execute("test-call-img-1", {"path": str(test_file)})

        assert result.content[0].type == "text"
        assert f"Read image file {test_file} [image/png]" in get_text_output(result)

        image_block = next((block for block in result.content if block.type == "image"), None)
        assert image_block is not None
        assert image_block.mime_type == "image/png"
        assert isinstance(image_block.data, str)
        assert len(image_block.data) > 0
        # Programmatic callers get the same image as a block. https://github.com/earendil-works/pi/issues/10251
        assert result.structured_content == {
            "type": "image",
            "data": image_block.data,
            "mimeType": "image/png",
            "note": get_text_output(result),
        }

    @pytest.mark.tonio
    async def test_keeps_a_text_only_models_image_warning_out_of_what_the_model_gets(self, tmp_path):
        test_file = tmp_path / "text-model.png"
        test_file.write_bytes(base64.b64decode(PNG_1X1_BASE64))
        model = SimpleNamespace(id="text-only", input=["text"], input_limits=None)
        ctx = ExtensionContext(cwd=str(tmp_path), model=model)

        result = await create_read_tool_definition(str(tmp_path)).execute(
            "test-call-img-text-model", {"path": str(test_file)}, None, None, ctx
        )

        # The result is replayed after a switch to a vision model, so it keeps the image and no
        # note saying the model cannot see it; pidrei-ai replaces the image per request instead.
        assert get_text_output(result) == f"Read image file {test_file} [image/png]"
        assert any(block.type == "image" for block in result.content)

        # The user still sees the warning, collapsed and expanded.
        await init_theme("dark")
        component = ToolExecutionComponent(
            "read",
            "test-call-img-text-model",
            {"path": str(test_file)},
            {},
            create_read_tool_definition(str(tmp_path)),
            SimpleNamespace(request_render=lambda: None),
            str(tmp_path),
        )
        component.update_result({"content": result.content, "details": result.details, "isError": False})
        warning = "[text-only does not support images; it saw a placeholder instead]"
        assert warning in strip_ansi("\n".join(component.render(120)))
        component.set_expanded(True)
        assert warning in strip_ansi("\n".join(component.render(120)))

    @pytest.mark.tonio
    async def test_reads_bmp_files_from_disk_as_png_image_attachments(self, tmp_path):
        test_file = tmp_path / "image.bmp"
        test_file.write_bytes(create_tiny_bmp_1x1_red_24bpp())
        read_tool = create_read_tool(str(tmp_path))

        result = await read_tool.execute("test-call-img-bmp", {"path": str(test_file)})

        assert result.content[0].type == "text"
        assert f"Read image file {test_file} [image/png]" in get_text_output(result)
        assert "[Image converted from image/bmp to image/png.]" in get_text_output(result)

        image_block = next((block for block in result.content if block.type == "image"), None)
        assert image_block is not None
        assert image_block.mime_type == "image/png"
        assert base64.b64decode(image_block.data)[0] == 0x89

    @pytest.mark.tonio
    async def test_treats_files_with_image_extension_but_non_image_content_as_text(self, tmp_path):
        test_file = tmp_path / "not-an-image.png"
        test_file.write_text("definitely not a png")
        read_tool = create_read_tool(str(tmp_path))

        result = await read_tool.execute("test-call-img-2", {"path": str(test_file)})
        output = get_text_output(result)

        assert "definitely not a png" in output
        assert not any(block.type == "image" for block in result.content)


class TestWriteTool:
    @pytest.mark.tonio
    async def test_writes_file_contents(self, tmp_path):
        test_file = tmp_path / "write-test.txt"
        write_tool = create_write_tool(str(tmp_path))

        result = await write_tool.execute("test-call-3", {"path": str(test_file), "content": "Test content"})

        assert get_text_output(result) == f"Successfully wrote to {test_file}"
        assert result.details is None

    @pytest.mark.tonio
    async def test_creates_parent_directories(self, tmp_path):
        test_file = tmp_path / "nested" / "dir" / "test.txt"
        write_tool = create_write_tool(str(tmp_path))

        result = await write_tool.execute("test-call-4", {"path": str(test_file), "content": "Nested content"})

        assert "Successfully wrote" in get_text_output(result)


class TestEditTool:
    @pytest.mark.tonio
    async def test_replaces_text_in_file(self, tmp_path):
        test_file = tmp_path / "edit-test.txt"
        original_content = "Hello, world!"
        test_file.write_text(original_content)
        edit_tool = create_edit_tool(str(tmp_path))

        result = await edit_tool.execute(
            "test-call-5", {"path": str(test_file), "edits": [{"oldText": "world", "newText": "testing"}]}
        )

        assert "Successfully replaced" in get_text_output(result)
        assert result.details is not None
        assert isinstance(result.details.diff, str)
        assert "testing" in result.details.diff
        assert "--- " in result.details.patch
        assert "+++ " in result.details.patch
        assert "@@" in result.details.patch
        assert "-Hello, world!" in result.details.patch
        assert "+Hello, testing!" in result.details.patch
        assert apply_patch(original_content, result.details.patch) == "Hello, testing!"

    @pytest.mark.tonio
    async def test_fails_if_text_not_found(self, tmp_path):
        test_file = tmp_path / "edit-test.txt"
        test_file.write_text("Hello, world!")
        edit_tool = create_edit_tool(str(tmp_path))

        with pytest.raises(Exception, match="Could not find the exact text"):
            await edit_tool.execute(
                "test-call-6", {"path": str(test_file), "edits": [{"oldText": "nonexistent", "newText": "testing"}]}
            )

    @pytest.mark.tonio
    async def test_includes_enoent_when_the_edit_target_does_not_exist(self, tmp_path):
        missing_file = tmp_path / "missing.txt"
        edit_tool = create_edit_tool(str(tmp_path))

        with pytest.raises(Exception) as excinfo:
            await edit_tool.execute(
                "test-call-6b", {"path": str(missing_file), "edits": [{"oldText": "hello", "newText": "world"}]}
            )
        assert str(excinfo.value) == f"Could not edit file: {missing_file}. Error code: ENOENT."

    @pytest.mark.tonio
    async def test_fails_if_text_appears_multiple_times(self, tmp_path):
        test_file = tmp_path / "edit-test.txt"
        test_file.write_text("foo foo foo")
        edit_tool = create_edit_tool(str(tmp_path))

        with pytest.raises(Exception, match="Found 3 occurrences"):
            await edit_tool.execute(
                "test-call-7", {"path": str(test_file), "edits": [{"oldText": "foo", "newText": "bar"}]}
            )

    @pytest.mark.tonio
    async def test_replaces_multiple_disjoint_regions_in_one_call(self, tmp_path):
        test_file = tmp_path / "edit-multi.txt"
        test_file.write_text("alpha\nbeta\ngamma\ndelta\n")
        edit_tool = create_edit_tool(str(tmp_path))

        result = await edit_tool.execute(
            "test-call-8",
            {
                "path": str(test_file),
                "edits": [
                    {"oldText": "alpha\n", "newText": "ALPHA\n"},
                    {"oldText": "gamma\n", "newText": "GAMMA\n"},
                ],
            },
        )

        assert "Successfully replaced 2 block(s)" in get_text_output(result)
        assert test_file.read_text() == "ALPHA\nbeta\nGAMMA\ndelta\n"
        assert "ALPHA" in result.details.diff
        assert "GAMMA" in result.details.diff

    @pytest.mark.tonio
    async def test_collapses_large_unchanged_gaps_in_multi_edit_diffs(self, tmp_path):
        test_file = tmp_path / "edit-multi-large-gap.txt"
        lines = [f"line {str(i + 1).zfill(3)}" for i in range(600)]
        test_file.write_text("\n".join(lines) + "\n")
        edit_tool = create_edit_tool(str(tmp_path))

        result = await edit_tool.execute(
            "test-call-8b",
            {
                "path": str(test_file),
                "edits": [
                    {"oldText": "line 100\n", "newText": "LINE 100\n"},
                    {"oldText": "line 300\n", "newText": "LINE 300\n"},
                    {"oldText": "line 500\n", "newText": "LINE 500\n"},
                ],
            },
        )

        diff = result.details.diff
        assert "LINE 100" in diff
        assert "LINE 300" in diff
        assert "LINE 500" in diff
        assert "..." in diff
        assert "line 250" not in diff
        assert len(diff.split("\n")) < 50

    @pytest.mark.tonio
    async def test_matches_edits_against_the_original_file_not_incrementally(self, tmp_path):
        test_file = tmp_path / "edit-multi-original.txt"
        test_file.write_text("foo\nbar\nbaz\n")
        edit_tool = create_edit_tool(str(tmp_path))

        await edit_tool.execute(
            "test-call-9",
            {
                "path": str(test_file),
                "edits": [
                    {"oldText": "foo\n", "newText": "foo bar\n"},
                    {"oldText": "bar\n", "newText": "BAR\n"},
                ],
            },
        )

        assert test_file.read_text() == "foo bar\nBAR\nbaz\n"

    @pytest.mark.tonio
    async def test_fails_when_edits_is_empty(self, tmp_path):
        test_file = tmp_path / "edit-empty-edits.txt"
        test_file.write_text("hello\nworld\n")
        edit_tool = create_edit_tool(str(tmp_path))

        with pytest.raises(Exception, match="edits must contain at least one replacement"):
            await edit_tool.execute("test-call-11", {"path": str(test_file), "edits": []})

    @pytest.mark.tonio
    async def test_fails_when_multi_edit_regions_overlap(self, tmp_path):
        test_file = tmp_path / "edit-overlap.txt"
        test_file.write_text("one\ntwo\nthree\n")
        edit_tool = create_edit_tool(str(tmp_path))

        with pytest.raises(Exception, match="overlap"):
            await edit_tool.execute(
                "test-call-12",
                {
                    "path": str(test_file),
                    "edits": [
                        {"oldText": "one\ntwo\n", "newText": "ONE\nTWO\n"},
                        {"oldText": "two\nthree\n", "newText": "TWO\nTHREE\n"},
                    ],
                },
            )

    @pytest.mark.tonio
    async def test_does_not_partially_apply_edits_when_one_edit_fails(self, tmp_path):
        test_file = tmp_path / "edit-no-partial.txt"
        original_content = "alpha\nbeta\ngamma\n"
        test_file.write_text(original_content)
        edit_tool = create_edit_tool(str(tmp_path))

        with pytest.raises(Exception, match="Could not find"):
            await edit_tool.execute(
                "test-call-13",
                {
                    "path": str(test_file),
                    "edits": [
                        {"oldText": "alpha\n", "newText": "ALPHA\n"},
                        {"oldText": "missing\n", "newText": "MISSING\n"},
                    ],
                },
            )

        assert test_file.read_text() == original_content

    @pytest.mark.tonio
    async def test_includes_eacces_for_read_only_files(self, tmp_path):
        test_file = tmp_path / "edit-readonly.txt"
        test_file.write_text("hello\n")
        os.chmod(test_file, 0o444)
        edit_tool = create_edit_tool(str(tmp_path))

        with pytest.raises(Exception) as excinfo:
            await edit_tool.execute(
                "test-call-14", {"path": str(test_file), "edits": [{"oldText": "hello", "newText": "world"}]}
            )
        assert str(excinfo.value) == f"Could not edit file: {test_file}. Error code: EACCES."

    @pytest.mark.tonio
    async def test_includes_the_original_error_message_for_unknown_edit_access_errors(self, tmp_path):
        class FailingOperations:
            async def access(self, _absolute_path):
                raise Exception("disk offline")

            async def read_file(self, _absolute_path):
                return b"hello\n"

            async def write_file(self, _absolute_path, _content):
                pass

        generic_failure_tool = create_edit_tool(str(tmp_path), operations=FailingOperations())

        with pytest.raises(Exception) as excinfo:
            await generic_failure_tool.execute(
                "test-call-16", {"path": "broken.txt", "edits": [{"oldText": "hello", "newText": "world"}]}
            )
        assert str(excinfo.value) == "Could not edit file: broken.txt. Exception: disk offline."

    @pytest.mark.tonio
    async def test_includes_enoent_in_diff_preview_for_missing_files(self, tmp_path):
        from pidrei.core.tools.edit_diff import Edit

        missing_file = tmp_path / "missing-preview.txt"
        result = await compute_edits_diff(str(missing_file), [Edit(old_text="hello", new_text="world")], str(tmp_path))

        assert isinstance(result, EditDiffError)
        assert result.error == f"Could not edit file: {missing_file}. Error code: ENOENT."

    @pytest.mark.tonio
    async def test_includes_eacces_in_diff_preview_for_unreadable_files(self, tmp_path):
        from pidrei.core.tools.edit_diff import Edit

        unreadable_file = tmp_path / "unreadable-preview.txt"
        unreadable_file.write_text("hello\n")
        os.chmod(unreadable_file, 0o222)

        result = await compute_edits_diff(
            str(unreadable_file), [Edit(old_text="hello", new_text="world")], str(tmp_path)
        )

        assert isinstance(result, EditDiffError)
        assert result.error == f"Could not edit file: {unreadable_file}. Error code: EACCES."


class ChattyFailOperations:
    def __init__(self, error_message: str):
        self._error_message = error_message

    async def exec(self, _command, _cwd, *, on_data, cancel=None, timeout=None, env=None):
        for i in range(1, 3001):
            on_data(f"{i}\n".encode())
        raise Exception(self._error_message)


class TestBashTool:
    @pytest.mark.tonio
    async def test_executes_simple_commands(self, tmp_path):
        bash_tool = create_bash_tool(str(tmp_path))
        result = await bash_tool.execute("test-call-8", {"command": "echo 'test output'"})

        assert "test output" in get_text_output(result)
        assert result.details is None

    @pytest.mark.tonio
    async def test_reports_non_zero_exit_codes_as_error_results_with_structured_content(self, tmp_path):
        bash_tool = create_bash_tool(str(tmp_path))
        result = await bash_tool.execute("test-call-9", {"command": "echo out; exit 3"})
        assert result.is_error is True
        assert get_text_output(result) == "out\n\n\nCommand exited with code 3"
        wall_time = result.structured_content["wall_time_seconds"]
        assert isinstance(wall_time, float)
        assert result.structured_content == {
            "output": "out\n",
            "truncated": False,
            "exit_code": 3,
            "wall_time_seconds": wall_time,
        }

        ok = await bash_tool.execute("test-call-9b", {"command": "echo fine"})
        assert ok.is_error is None
        assert (ok.structured_content["output"], ok.structured_content["exit_code"]) == ("fine\n", 0)

        empty = await bash_tool.execute("test-call-9c", {"command": "true"})
        assert get_text_output(empty) == "(no output)"
        assert (empty.structured_content["output"], empty.structured_content["truncated"]) == ("", False)

    @pytest.mark.tonio
    async def test_returns_up_to_1_mib_of_output_in_structured_content(self, tmp_path):
        bash_tool = create_bash_tool(str(tmp_path))
        # 3000 lines exceed the model-facing 2000 line limit but not 1 MiB.
        medium = await bash_tool.execute("test-call-9d", {"command": "seq 1 3000"})
        assert "\n1\n2\n" not in get_text_output(medium)
        assert medium.details.truncation.truncated is True
        assert medium.structured_content["truncated"] is False
        assert medium.structured_content["output"] == "".join(f"{i}\n" for i in range(1, 3001))

        # About 2 MB: keeps the first and last 512 KiB around an omission marker.
        large = await bash_tool.execute("test-call-9e", {"command": "seq 1 300000"})
        output = large.structured_content["output"]
        assert large.structured_content["truncated"] is True
        assert output.startswith("1\n2\n3\n")
        assert output.endswith("299999\n300000\n")
        assert re.search(r"\n\n\[\.\.\. \d+ bytes omitted \.\.\.\]\n\n", output)
        assert len(output.encode()) < 1024 * 1024 + 100
        assert large.structured_content["full_output_path"] == large.details.full_output_path
        with open(large.structured_content["full_output_path"], encoding="utf-8") as full:
            assert full.read().endswith("300000\n")

    # Regression tests for https://github.com/earendil-works/pi/issues/9577
    @pytest.mark.tonio
    async def test_maps_signal_killed_commands_to_128_plus_the_signal_number(self, tmp_path):
        operations = create_local_bash_operations()
        for signal, exit_code in (("KILL", 137), ("TERM", 143)):
            result = await operations.exec(f"kill -{signal} $$", str(tmp_path), on_data=lambda _chunk: None)
            assert result.exit_code == exit_code

    @pytest.mark.tonio
    async def test_reports_signal_killed_commands_as_errors_while_preserving_partial_output(self, tmp_path):
        bash_tool = create_bash_tool(str(tmp_path))
        for signal, exit_code in (("KILL", 137), ("TERM", 143)):
            result = await bash_tool.execute(
                f"test-call-signal-{signal}", {"command": f"printf 'before-kill\\n'; kill -{signal} $$"}
            )
            assert result.is_error is True
            assert re.search(rf"before-kill\s+Command exited with code {exit_code}$", get_text_output(result))

    @pytest.mark.tonio
    async def test_rejects_a_none_exit_code_from_custom_operations(self, tmp_path):
        class NoExitCodeOperations:
            async def exec(self, _command, _cwd, *, on_data, cancel=None, timeout=None, env=None):
                on_data(b"partial\n")
                return BashExecResult(exit_code=None)

        bash = create_bash_tool(str(tmp_path), operations=NoExitCodeOperations())

        with pytest.raises(Exception, match=r"partial\s+Command terminated without an exit code$"):
            await bash.execute("test-call-null-exit", {"command": "remote"})

    @pytest.mark.tonio
    async def test_respects_timeout(self, tmp_path):
        bash_tool = create_bash_tool(str(tmp_path))
        with pytest.raises(Exception, match="timed out"):
            await bash_tool.execute("test-call-10", {"command": "sleep 5", "timeout": 0.05})

    @pytest.mark.tonio
    async def test_includes_full_output_path_for_truncated_timeout_and_abort_errors(self, tmp_path):
        import re

        for error_message, expected in (
            ("timeout:5", "Command timed out after 5 seconds"),
            ("aborted", "Command aborted"),
        ):
            bash = create_bash_tool(str(tmp_path), operations=ChattyFailOperations(error_message))

            with pytest.raises(Exception) as excinfo:
                await bash.execute(f"test-call-{error_message}", {"command": "chatty-fail"})

            message = str(excinfo.value)
            assert expected in message
            assert re.search(r"\[Showing lines \d+-\d+ of \d+\. Full output: ", message)
            assert "Full output: None" not in message
            full_output_path = re.search(r"Full output: ([^\]\n]+)", message).group(1)
            assert os.path.exists(full_output_path)
            with open(full_output_path, encoding="utf-8") as f:
                full_output = f.read()
            assert "1\n2\n3" in full_output
            assert "2998\n2999\n3000" in full_output

    @pytest.mark.tonio
    async def test_throws_error_when_cwd_does_not_exist(self):
        bash_tool = create_bash_tool("/this/directory/definitely/does/not/exist/12345")
        with pytest.raises(Exception, match="Working directory does not exist"):
            await bash_tool.execute("test-call-11", {"command": "echo test"})

    @pytest.mark.tonio
    async def test_handles_process_spawn_errors(self, tmp_path):
        from pidrei.utils.shell import ShellConfig

        original = bash_module.get_shell_config_blocking
        bash_module.get_shell_config_blocking = lambda _custom=None: ShellConfig(  # noqa: S604
            shell="/nonexistent-shell-path-xyz123", args=["-c"]
        )
        try:
            bash_with_bad_shell = create_bash_tool(str(tmp_path))
            with pytest.raises(Exception, match="No such file|ENOENT"):
                await bash_with_bad_shell.execute("test-call-12", {"command": "echo test"})
        finally:
            bash_module.get_shell_config_blocking = original

    @pytest.mark.tonio
    async def test_passes_shell_path_through_to_shell_resolution(self, tmp_path):
        ops = create_local_bash_operations(shell_path="/custom/bash")
        with pytest.raises(Exception, match="Custom shell path not found: /custom/bash"):
            await ops.exec("echo test", str(tmp_path), on_data=lambda _data: None)

    @pytest.mark.tonio
    async def test_prepends_command_prefix_when_configured(self, tmp_path):
        bash_with_prefix = create_bash_tool(str(tmp_path), command_prefix="export TEST_VAR=hello")
        result = await bash_with_prefix.execute("test-prefix-1", {"command": "echo $TEST_VAR"})
        assert get_text_output(result).strip() == "hello"

    @pytest.mark.tonio
    async def test_includes_output_from_both_prefix_and_command(self, tmp_path):
        bash_with_prefix = create_bash_tool(str(tmp_path), command_prefix="echo prefix-output")
        result = await bash_with_prefix.execute("test-prefix-2", {"command": "echo command-output"})
        assert get_text_output(result).strip() == "prefix-output\ncommand-output"

    @pytest.mark.tonio
    async def test_works_without_command_prefix(self, tmp_path):
        bash_without_prefix = create_bash_tool(str(tmp_path))
        result = await bash_without_prefix.execute("test-prefix-3", {"command": "echo no-prefix"})
        assert get_text_output(result).strip() == "no-prefix"

    @pytest.mark.tonio
    async def test_coalesces_streaming_updates_for_chatty_output(self, tmp_path):
        class ChattyOperations:
            async def exec(self, _command, _cwd, *, on_data, cancel=None, timeout=None, env=None):
                for i in range(5000):
                    on_data(f"line {i}\n".encode())
                return BashExecResult(exit_code=0)

        updates = []
        bash = create_bash_tool(str(tmp_path), operations=ChattyOperations())

        result = await bash.execute(
            "test-call-chatty-updates", {"command": "chatty"}, None, lambda update: updates.append(update)
        )

        assert len(updates) < 25
        assert "line 4999" in get_text_output(result)

    @pytest.mark.tonio
    async def test_does_not_count_a_trailing_newline_as_an_extra_truncated_line(self, tmp_path):
        import re

        class ManyLinesOperations:
            async def exec(self, _command, _cwd, *, on_data, cancel=None, timeout=None, env=None):
                for i in range(1, 4001):
                    on_data(f"line-{str(i).zfill(4)}\n".encode())
                return BashExecResult(exit_code=0)

        bash = create_bash_tool(str(tmp_path), operations=ManyLinesOperations())

        result = await bash.execute("test-call-trailing-newline-line-count", {"command": "many-lines"})
        output = get_text_output(result)

        assert result.details.truncation.total_lines == 4000
        assert result.details.truncation.output_lines == 2000
        assert "line-2001" in output
        assert "line-4000" in output
        assert re.search(r"\[Showing lines 2001-4000 of 4000\. Full output: ", output)
        assert "line-4001" not in output

    # #12062: a short line followed by one line far past the limit returned no output at all.
    @pytest.mark.tonio
    async def test_shows_the_end_of_an_over_long_last_line_after_a_short_line(self, tmp_path):
        import re

        long_line = f"{'y' * 219_000}END"

        class LongLastLineOperations:
            async def exec(self, _command, _cwd, *, on_data, cancel=None, timeout=None, env=None):
                data = f"first line\n{long_line}\n".encode()
                for i in range(0, len(data), 8192):
                    on_data(data[i : i + 8192])
                return BashExecResult(exit_code=0)

        bash = create_bash_tool(str(tmp_path), operations=LongLastLineOperations())

        result = await bash.execute("test-call-long-last-line", {"command": "grep -n x bundle.min.js"})
        output = get_text_output(result)

        assert result.details.truncation.last_line_partial is True
        assert "yyyyEND" in output
        assert re.search(r"\[Showing last 50\.0KB of line 2 ", output)

    # #12350: an over-long line followed by a blank line returned "(no output)".
    @pytest.mark.tonio
    @pytest.mark.parametrize(("length", "eol"), [(60_000, "\n"), (219_000, "\n"), (219_000, "\r\n")])
    async def test_shows_the_end_of_an_over_long_line_followed_by_a_blank_line(self, tmp_path, length, eol):
        import re

        long_line = f"{'y' * length}END"

        class LongLineBlankLineOperations:
            async def exec(self, _command, _cwd, *, on_data, cancel=None, timeout=None, env=None):
                data = f"first line{eol}{long_line}{eol}{eol}".encode()
                for i in range(0, len(data), 8192):
                    on_data(data[i : i + 8192])
                return BashExecResult(exit_code=0)

        bash = create_bash_tool(str(tmp_path), operations=LongLineBlankLineOperations())

        result = await bash.execute("test-call-long-line-blank-line", {"command": "long-line"})
        output = get_text_output(result)

        assert result.details.truncation.last_line_partial is True
        assert re.search(r"^y+END\r?\n", output)
        assert re.search(r"\[Showing last 50\.0KB of line 2 ", output)

    @pytest.mark.tonio
    async def test_decodes_utf8_characters_split_across_output_chunks(self, tmp_path):
        euro = "€\n".encode()

        class SplitUtf8Operations:
            async def exec(self, _command, _cwd, *, on_data, cancel=None, timeout=None, env=None):
                on_data(euro[:1])
                on_data(euro[1:])
                return BashExecResult(exit_code=0)

        bash = create_bash_tool(str(tmp_path), operations=SplitUtf8Operations())

        result = await bash.execute("test-call-split-utf8", {"command": "split-utf8"})

        assert get_text_output(result).strip() == "€"

    @pytest.mark.tonio
    async def test_exposes_local_bash_operations_for_extension_reuse(self, tmp_path):
        ops = create_local_bash_operations()
        chunks: list[bytes] = []

        result = await ops.exec(
            "echo $TEST_LOCAL_BASH_OPS",
            str(tmp_path),
            on_data=lambda data: chunks.append(data),
            env={**os.environ, "TEST_LOCAL_BASH_OPS": "from-local-ops"},
        )

        assert result.exit_code == 0
        assert b"".join(chunks).decode().strip() == "from-local-ops"

    @pytest.mark.tonio
    async def test_preserves_execute_bash_sanitization_when_using_local_bash_operations(self):
        result = await execute_bash_with_operations(
            "printf '\\033[31mred\\033[0m\\r\\n'", os.getcwd(), create_local_bash_operations()
        )

        assert result.exit_code == 0
        assert result.output == "red\n"

    @pytest.mark.tonio
    async def test_persists_full_output_when_truncation_happens_by_line_count_only(self, tmp_path):
        import re

        bash = create_bash_tool(str(tmp_path))
        result = await bash.execute("test-call-line-truncation", {"command": "seq 3000"})
        output = get_text_output(result)
        full_output_path = result.details.full_output_path

        assert result.details.truncation.truncated is True
        assert result.details.truncation.truncated_by == "lines"
        assert full_output_path is not None
        assert re.search(r"\[Showing lines \d+-\d+ of \d+\. Full output: ", output)
        assert "Full output: None" not in output

        # No polling: the tool drains and closes the temp file before it
        # returns (`OutputAccumulator.close_temp_file`).
        assert os.path.exists(full_output_path)
        with open(full_output_path, encoding="utf-8") as f:
            full_output = f.read()
        assert "1\n2\n3" in full_output
        assert "2998\n2999\n3000" in full_output

    @pytest.mark.tonio
    async def test_execute_bash_persists_full_output_when_truncated_by_line_count(self):
        result = await execute_bash_with_operations("seq 3000", os.getcwd(), create_local_bash_operations())
        full_output_path = result.full_output_path

        assert result.truncated is True
        assert full_output_path is not None
        assert os.path.exists(full_output_path)
        with open(full_output_path, encoding="utf-8") as f:
            full_output = f.read()
        assert "1\n2\n3" in full_output
        assert "2998\n2999\n3000" in full_output

    @pytest.mark.tonio
    async def test_keeps_output_the_readers_have_not_consumed_when_the_command_exits(self, monkeypatch):
        """pidrei-only (the macOS CI flake): the post-exit grace window must
        not close pipes that still hold output just because the readers were
        not scheduled yet. A zero window is the extreme of that."""
        monkeypatch.setattr(bash_module, "EXIT_STDIO_GRACE_S", 0.0)

        result = await execute_bash_with_operations("seq 3000", os.getcwd(), create_local_bash_operations())

        assert result.exit_code == 0
        assert result.truncated is True
        with open(result.full_output_path, encoding="utf-8") as f:
            assert f.read().splitlines() == [str(n) for n in range(1, 3001)]

    @pytest.mark.tonio
    async def test_abort_kills_running_command(self, tmp_path):
        bash = create_bash_tool(str(tmp_path))
        cancel = CancelToken()
        running = tonio.Event()

        # The command announces itself so the abort lands while it runs (a
        # fixed delay could abort before the spawn on a slow runner).
        def on_update(result) -> None:
            if any("started" in getattr(block, "text", "") for block in result.content):
                running.set()

        async def abort_once_running():
            await running.wait(5)
            cancel.cancel()

        aborter = tonio.spawn(abort_once_running())

        with pytest.raises(Exception, match="Command aborted"):
            await bash.execute("test-call-abort", {"command": "echo started; sleep 5"}, cancel, on_update)
        await aborter
        assert running.is_set()

    @pytest.mark.tonio
    async def test_shell_tool_config_drives_the_shared_definition(self, tmp_path):
        """pi shares one implementation between `bash` and its Windows-only
        `powershell` tool; powershell is dropped surface (POSIX-only), so the
        seam is exercised with a config of its own instead."""
        config = ShellToolConfig(
            name="shellish",
            label="Shellish",
            shell_name="shellish",
            prompt=">",
            prompt_snippet="Run shellish commands",
            prompt_guidelines=("Prefer shellish.",),
            temp_file_prefix="pidrei-shellish",
        )
        await init_theme("dark")
        definition = create_shell_tool_definition(str(tmp_path), config)

        assert definition.name == "shellish"
        assert definition.label == "Shellish"
        assert definition.description.startswith("Execute a shellish command in the current working directory.")
        assert definition.prompt_snippet == "Run shellish commands"
        assert definition.prompt_guidelines == ["Prefer shellish."]
        without_env = create_shell_tool_definition(str(tmp_path), config, expose_session_environment=False)
        assert without_env.prompt_guidelines is None
        assert strip_ansi(_format_shell_call({"command": "ls"}, config.prompt)) == "> ls"
        assert strip_ansi(_format_shell_call({"command": "ls"}, BASH_TOOL_CONFIG.prompt)) == "$ ls"


@pytest.mark.skipif(not HAS_RG, reason="ripgrep not installed")
class TestGrepTool:
    @pytest.mark.tonio
    async def test_includes_filename_when_searching_a_single_file(self, tmp_path):
        test_file = tmp_path / "example.txt"
        test_file.write_text("first line\nmatch line\nlast line")
        grep_tool = create_grep_tool(str(tmp_path))

        result = await grep_tool.execute("test-call-11", {"pattern": "match", "path": str(test_file)})

        assert "example.txt:2: match line" in get_text_output(result)

    @pytest.mark.tonio
    async def test_respects_global_limit_and_includes_context_lines(self, tmp_path):
        test_file = tmp_path / "context.txt"
        test_file.write_text("before\nmatch one\nafter\nmiddle\nmatch two\nafter two")
        grep_tool = create_grep_tool(str(tmp_path))

        result = await grep_tool.execute(
            "test-call-12", {"pattern": "match", "path": str(test_file), "limit": 1, "context": 1}
        )

        output = get_text_output(result)
        assert "context.txt-1- before" in output
        assert "context.txt:2: match one" in output
        assert "context.txt-3- after" in output
        assert "[1 matches limit reached. Use limit=2 for more, or refine pattern]" in output
        assert "match two" not in output

    # https://github.com/earendil-works/pi/issues/11398
    @pytest.mark.tonio
    async def test_keeps_context_line_numbers_aligned_with_ripgrep_when_a_file_contains_a_lone_cr(self, tmp_path):
        test_file = tmp_path / "lone-cr.txt"
        test_file.write_bytes(b"before\rprogress\nneedle\nafter")
        grep_tool = create_grep_tool(str(tmp_path))

        result = await grep_tool.execute(
            "test-call-lone-cr", {"pattern": "needle", "path": str(test_file), "context": 1}
        )

        output = get_text_output(result)
        # A lone CR inside a line is kept, as the read tool shows it, so the text can be copied into edit.
        assert "lone-cr.txt-1- before\rprogress" in output
        assert "lone-cr.txt:2: needle" in output
        assert "lone-cr.txt-3- after" in output

    # https://github.com/earendil-works/pi/issues/9276
    @pytest.mark.tonio
    async def test_prints_overlapping_context_once_and_keeps_the_last_matchs_trailing_context(self, tmp_path):
        test_file = tmp_path / "rg-context.txt"
        test_file.write_text("a\nmatch one\nb\nmatch two\nmatch three\nc\nmatch four")
        grep_tool = create_grep_tool(str(tmp_path))

        result = await grep_tool.execute(
            "test-call-rg-context", {"pattern": "match", "path": str(test_file), "context": 1, "limit": 2}
        )
        assert get_text_output(result).split("\n\n")[0] == (
            "rg-context.txt-1- a\n"
            "rg-context.txt:2: match one\n"
            "rg-context.txt-3- b\n"
            "rg-context.txt:4: match two\n"
            # A match inside the last allowed match's trailing context is shown as context.
            "rg-context.txt-5- match three"
        )

    # https://github.com/earendil-works/pi/issues/9276
    @pytest.mark.tonio
    async def test_keeps_counting_matches_past_the_byte_cap(self, tmp_path):
        test_file = tmp_path / "byte-cap.txt"
        line = f"match {'x' * 400}"
        test_file.write_text("\n".join([line] * 200))
        grep_tool = create_grep_tool(str(tmp_path))

        result = await grep_tool.execute(
            "test-call-byte-cap", {"pattern": "match", "path": str(test_file), "limit": 150}
        )

        output = get_text_output(result)
        assert "150 matches limit reached" in output
        assert "50.0KB limit reached" in output
        assert result.details.match_limit_reached == 150
        assert result.details.truncation.total_lines == 150

    # https://github.com/earendil-works/pi/issues/9276
    @pytest.mark.tonio
    async def test_reports_truncation_when_stored_output_ends_exactly_at_the_byte_cap(self, tmp_path):
        test_file = tmp_path / "x"
        # 103 rows of 500 bytes plus one of 12 bytes, with newlines, join to exactly 50KB; one more match follows.
        test_file.write_text("\n".join([*(["x" * 490] * 103), "x" * 7, "extra x"]))
        grep_tool = create_grep_tool(str(tmp_path))

        result = await grep_tool.execute(
            "test-call-byte-cap-boundary", {"pattern": "x", "path": str(test_file), "limit": 1000}
        )

        assert "[50.0KB limit reached]" in get_text_output(result)
        assert result.details.truncation.total_lines == 105

    # https://github.com/earendil-works/pi/issues/9276
    @pytest.mark.tonio
    async def test_accepts_a_huge_context_value(self, tmp_path):
        test_file = tmp_path / "huge-context.txt"
        test_file.write_text("before\nneedle\nafter")
        grep_tool = create_grep_tool(str(tmp_path))

        result = await grep_tool.execute(
            "test-call-huge-context", {"pattern": "needle", "path": str(test_file), "context": 1e30}
        )

        assert get_text_output(result) == (
            "huge-context.txt-1- before\nhuge-context.txt:2: needle\nhuge-context.txt-3- after"
        )

    # Context lines come from ripgrep, which decodes UTF-16; rereading the file as UTF-8 corrupted them (#11423).
    @pytest.mark.tonio
    async def test_decodes_utf16_files_with_context(self, tmp_path):
        test_file = tmp_path / "utf16.txt"
        test_file.write_bytes("﻿before\nneedle 中文\nafter\n".encode("utf-16-le"))
        grep_tool = create_grep_tool(str(tmp_path))

        result = await grep_tool.execute(
            "test-call-utf16-context", {"pattern": "needle", "path": str(test_file), "context": 1}
        )

        assert get_text_output(result) == "utf16.txt-1- before\nutf16.txt:2: needle 中文\nutf16.txt-3- after"

    @pytest.mark.tonio
    async def test_keeps_a_lone_cr_inside_a_line_and_strips_crlf_terminators(self, tmp_path):
        test_file = tmp_path / "mixed-cr.txt"
        test_file.write_bytes(b"one\rtwo needle\r\nnext\r\n")
        grep_tool = create_grep_tool(str(tmp_path))

        plain = await grep_tool.execute("test-call-cr-plain", {"pattern": "needle", "path": str(test_file)})
        assert get_text_output(plain) == "mixed-cr.txt:1: one\rtwo needle"

        with_context = await grep_tool.execute(
            "test-call-cr-context", {"pattern": "needle", "path": str(test_file), "context": 1}
        )
        assert get_text_output(with_context) == "mixed-cr.txt:1: one\rtwo needle\nmixed-cr.txt-2- next"

    @pytest.mark.tonio
    async def test_does_not_report_the_match_limit_when_exactly_limit_matches_exist(self, tmp_path):
        test_file = tmp_path / "exact-limit.txt"
        test_file.write_text("match one\nx\nmatch two\ny")
        grep_tool = create_grep_tool(str(tmp_path))

        for context in (0, 1):
            exact = await grep_tool.execute(
                "test-call-exact-limit", {"pattern": "match", "path": str(test_file), "limit": 2, "context": context}
            )
            assert "limit reached" not in get_text_output(exact)
            assert exact.details is None or exact.details.match_limit_reached is None

            over = await grep_tool.execute(
                "test-call-over-limit", {"pattern": "match", "path": str(test_file), "limit": 1, "context": context}
            )
            assert "[1 matches limit reached. Use limit=2 for more, or refine pattern]" in get_text_output(over)
            assert over.details.match_limit_reached == 1

        fractional = await grep_tool.execute(
            "test-call-fractional-limit", {"pattern": "match", "path": str(test_file), "limit": 1.5}
        )
        assert "[1 matches limit reached. Use limit=2 for more, or refine pattern]" in get_text_output(fractional)

    # https://github.com/earendil-works/pi/issues/11203
    @pytest.mark.tonio
    async def test_ignores_ripgrep_config_path(self, tmp_path, monkeypatch):
        config_file = tmp_path / "rg-config"
        test_file = tmp_path / "fixture.txt"
        config_file.write_text("--fixed-strings\n")
        test_file.write_text("aXb\na.b\n")
        monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(config_file))
        grep_tool = create_grep_tool(str(tmp_path))

        result = await grep_tool.execute(
            "test-call-rg-config", {"pattern": "a.b", "path": str(test_file), "literal": False}
        )

        output = get_text_output(result)
        assert "fixture.txt:1: aXb" in output
        assert "fixture.txt:2: a.b" in output

    # https://github.com/earendil-works/pi/issues/11807
    @pytest.mark.tonio
    async def test_resolves_folder_globs_relative_to_path(self, tmp_path):
        repo = tmp_path / "repo"
        (repo / "migrations" / "main").mkdir(parents=True)
        (repo / "nested" / "migrations" / "main").mkdir(parents=True)
        (repo / "migrations" / "main" / "a.js").write_text("hello\n")
        (repo / "nested" / "migrations" / "main" / "b.js").write_text("hello\n")
        # rg canonicalizes its cwd, so a symlinked path must still anchor the glob.
        link = tmp_path / "repo-link"
        link.symlink_to(repo)
        grep_tool = create_grep_tool(str(tmp_path))

        for search_path in (repo, link):
            anchored = await grep_tool.execute(
                "test-call-glob-anchored",
                {"pattern": "hello", "path": str(search_path), "glob": "migrations/main/*.js"},
            )
            # The decoy under nested/ stays out: the glob is anchored at path.
            assert get_text_output(anchored) == "migrations/main/a.js:1: hello"

            any_depth = await grep_tool.execute(
                "test-call-glob-any-depth",
                {"pattern": "hello", "path": str(search_path), "glob": "**/migrations/main/*.js"},
            )
            assert sorted(get_text_output(any_depth).split("\n")) == [
                "migrations/main/a.js:1: hello",
                "nested/migrations/main/b.js:1: hello",
            ]

            # rg matches nothing for a leading "./", so the tool drops it.
            dot_slash = await grep_tool.execute(
                "test-call-glob-dot-slash",
                {"pattern": "hello", "path": str(search_path), "glob": "./migrations/main/*.js"},
            )
            assert get_text_output(dot_slash) == "migrations/main/a.js:1: hello"

            negated = await grep_tool.execute(
                "test-call-glob-negated-dot-slash",
                {"pattern": "hello", "path": str(search_path), "glob": "!./migrations/**"},
            )
            assert get_text_output(negated) == "nested/migrations/main/b.js:1: hello"

    @pytest.mark.tonio
    async def test_treats_flag_like_patterns_as_search_text(self, tmp_path):
        marker = tmp_path / "grep-injection-marker"
        payload = tmp_path / "payload.sh"
        test_file = tmp_path / "target.txt"
        payload.write_text(f'#!/bin/sh\necho executed > {marker}\ncat "$1"\n')
        os.chmod(payload, 0o755)
        test_file.write_text("target\n")
        grep_tool = create_grep_tool(str(tmp_path))

        result = await grep_tool.execute(
            "test-call-grep-injection", {"pattern": f"--pre={payload}", "path": str(tmp_path)}
        )

        assert "No matches found" in get_text_output(result)
        assert not marker.exists()


@pytest.mark.tonio
async def test_streaming_lines_kills_the_process_at_the_limit():
    # An unbounded producer: only killing it once `on_line` says "enough"
    # (pi's killedDueToLimit) lets this return instead of reading to EOF.
    from pidrei.core.tools.grep import _run_streaming_lines

    seen: list[str] = []

    def on_line(line: str) -> bool:
        seen.append(line)
        return len(seen) >= 3

    script = (
        "import sys\nn = 0\nwhile True:\n    n += 1\n    sys.stdout.write(f'line {n}\\n')\n    sys.stdout.flush()\n"
    )
    _, completed = await tonio_time.timeout(_run_streaming_lines([sys.executable, "-c", script], None, on_line), 10)

    assert completed
    assert seen[:3] == ["line 1", "line 2", "line 3"]


@pytest.mark.skipif(not HAS_FD, reason="fd not installed")
class TestFindTool:
    @pytest.mark.tonio
    async def test_includes_hidden_files_that_are_not_gitignored(self, tmp_path):
        hidden_dir = tmp_path / ".secret"
        hidden_dir.mkdir()
        (hidden_dir / "hidden.txt").write_text("hidden")
        (tmp_path / "visible.txt").write_text("visible")
        find_tool = create_find_tool(str(tmp_path))

        result = await find_tool.execute("test-call-13", {"pattern": "**/*.txt", "path": str(tmp_path)})

        output_lines = [line.strip() for line in get_text_output(result).split("\n") if line.strip()]
        assert "visible.txt" in output_lines
        assert ".secret/hidden.txt" in output_lines

    @pytest.mark.tonio
    async def test_respects_gitignore(self, tmp_path):
        (tmp_path / ".gitignore").write_text("ignored.txt\n")
        (tmp_path / "ignored.txt").write_text("ignored")
        (tmp_path / "kept.txt").write_text("kept")
        find_tool = create_find_tool(str(tmp_path))

        result = await find_tool.execute("test-call-14", {"pattern": "**/*.txt", "path": str(tmp_path)})

        output = get_text_output(result)
        assert "kept.txt" in output
        assert "ignored.txt" not in output

    @pytest.mark.tonio
    async def test_surfaces_fd_glob_parse_errors(self, tmp_path):
        find_tool = create_find_tool(str(tmp_path))
        with pytest.raises(Exception, match="error parsing glob|fd exited with code 1|fd error"):
            await find_tool.execute("test-call-15", {"pattern": "[", "path": str(tmp_path)})

    @pytest.mark.tonio
    async def test_treats_flag_like_patterns_as_search_text(self, tmp_path):
        find_tool = create_find_tool(str(tmp_path))
        result = await find_tool.execute("test-call-find-flag-pattern", {"pattern": "--help", "path": str(tmp_path)})
        assert "No files found matching pattern" in get_text_output(result)

    # #12020: fd matches nothing for a leading "./", so the tool drops it.
    @pytest.mark.tonio
    async def test_ignores_a_leading_dot_slash_in_the_pattern(self, tmp_path):
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "a.ts").write_text("a")
        (tmp_path / "package.json").write_text("{}")
        find_tool = create_find_tool(str(tmp_path))

        for pattern in ("./src/*.ts", "./src/**/*.ts", "././src/*.ts"):
            result = await find_tool.execute("test-call-find-dot-slash", {"pattern": pattern, "path": str(tmp_path)})
            assert get_text_output(result) == "src/a.ts", pattern
        # Without a "/" left, "./*.json" matches basenames at any depth, like "*.json".
        (tmp_path / "src" / "b.json").write_text("{}")
        json = await find_tool.execute("test-call-find-dot-slash-json", {"pattern": "./*.json", "path": str(tmp_path)})
        assert sorted(get_text_output(json).split("\n")) == ["package.json", "src/b.json"]

    # #7121: exactly `limit` matches must not report that the limit was reached.
    @pytest.mark.tonio
    async def test_reports_the_result_limit_only_when_more_results_exist(self, tmp_path):
        for name in ("a.txt", "b.txt", "c.txt"):
            (tmp_path / name).write_text(name)
        find_tool = create_find_tool(str(tmp_path))

        exact = await find_tool.execute(
            "test-call-find-exact-limit", {"pattern": "*.txt", "path": str(tmp_path), "limit": 3}
        )
        assert sorted(get_text_output(exact).split("\n")) == ["a.txt", "b.txt", "c.txt"]
        assert exact.details is None

        over = await find_tool.execute(
            "test-call-find-over-limit", {"pattern": "*.txt", "path": str(tmp_path), "limit": 2}
        )
        listing, notice = get_text_output(over).split("\n\n")
        assert len(listing.split("\n")) == 2
        assert notice == "[2 results limit reached. Use limit=4 for more, or refine pattern]"
        assert over.details == FindToolDetails(result_limit_reached=2)

    @pytest.mark.tonio
    async def test_treats_limits_below_1_as_1_and_floors_fractional_limits(self, tmp_path):
        for name in ("a.txt", "b.txt", "c.txt"):
            (tmp_path / name).write_text(name)
        find_tool = create_find_tool(str(tmp_path))

        for limit in (0, -5, 0.5, 1.9):
            result = await find_tool.execute(
                "test-call-find-small-limit", {"pattern": "*.txt", "path": str(tmp_path), "limit": limit}
            )
            listing, notice = get_text_output(result).split("\n\n")
            assert len(listing.split("\n")) == 1
            assert notice == "[1 results limit reached. Use limit=2 for more, or refine pattern]"
            assert result.details == FindToolDetails(result_limit_reached=1)

    @pytest.mark.tonio
    async def test_reports_full_output_totals_past_the_byte_cap(self, tmp_path):
        # 300 names of 200 bytes join to about 60KB; equal lengths make the kept prefix independent of fd's order.
        names = [f"{i:03d}{'x' * 193}.txt" for i in range(300)]
        for name in names:
            (tmp_path / name).write_text("")
        find_tool = create_find_tool(str(tmp_path))

        result = await find_tool.execute("test-call-find-byte-cap", {"pattern": "*.txt", "path": str(tmp_path)})
        expected = truncate_head("\n".join(names), max_lines=2**53 - 1)
        truncation = result.details.truncation
        assert truncation == dataclasses.replace(expected, content=truncation.content)
        assert len(truncation.content.split("\n")) == expected.output_lines
        assert result.details.result_limit_reached is None
        assert re.search(r"\n\n\[50\.0KB limit reached\]$", get_text_output(result))

    @pytest.mark.tonio
    async def test_asks_custom_glob_operations_for_one_result_past_the_limit(self, tmp_path):
        requested_limits: list[int] = []

        def create_tool(results: list[str]):
            class Operations:
                async def exists(self, _path: str) -> bool:
                    return True

                async def glob(self, _pattern, _cwd, *, ignore, limit):
                    requested_limits.append(limit)
                    return results[:limit]

            return create_find_tool_definition(str(tmp_path), operations=Operations())

        exact = await create_tool(["a.txt", "b.txt"]).execute(
            "test-call-find-custom-exact",
            {"pattern": "*.txt", "limit": 2},
            None,
            None,
            ExtensionContext(cwd=str(tmp_path)),
        )
        assert get_text_output(exact) == "a.txt\nb.txt"
        assert exact.details is None

        over = await create_tool(["a.txt", "b.txt", "c.txt"]).execute(
            "test-call-find-custom-over",
            {"pattern": "*.txt", "limit": 0},
            None,
            None,
            ExtensionContext(cwd=str(tmp_path)),
        )
        assert get_text_output(over) == "a.txt\n\n[1 results limit reached]"
        assert over.details == FindToolDetails(result_limit_reached=1)
        assert requested_limits == [3, 2]


class TestLsTool:
    @pytest.mark.tonio
    async def test_lists_dotfiles_and_directories(self, tmp_path):
        (tmp_path / ".hidden-file").write_text("secret")
        (tmp_path / ".hidden-dir").mkdir()
        ls_tool = create_ls_tool(str(tmp_path))

        result = await ls_tool.execute("test-call-15", {"path": str(tmp_path)})
        output = get_text_output(result)

        assert ".hidden-file" in output
        assert ".hidden-dir/" in output

    @pytest.mark.tonio
    async def test_treats_limits_below_1_as_1_and_floors_fractional_limits(self, tmp_path):
        for name in ("a.txt", "b.txt", "c.txt"):
            (tmp_path / name).write_text(name)
        ls_tool = create_ls_tool(str(tmp_path))

        for limit in (0, -5, 0.5, 1.9):
            result = await ls_tool.execute("test-call-ls-small-limit", {"path": str(tmp_path), "limit": limit})
            assert get_text_output(result) == "a.txt\n\n[1 entries limit reached. Use limit=2 for more]"
            assert result.details == LsToolDetails(entry_limit_reached=1)

    @pytest.mark.tonio
    async def test_reports_the_entry_limit_only_when_more_entries_exist(self, tmp_path):
        for name in ("a.txt", "b.txt", "c.txt"):
            (tmp_path / name).write_text(name)
        ls_tool = create_ls_tool(str(tmp_path))

        result = await ls_tool.execute("test-call-ls-exact-limit", {"path": str(tmp_path), "limit": 3})
        assert get_text_output(result) == "a.txt\nb.txt\nc.txt"
        assert result.details is None


class TestToolCwdResolution:
    """pi passes `{ cwd } as ExtensionContext`; the duck-typed stand-in carries the same field."""

    @pytest.mark.tonio
    async def test_read_uses_ctx_cwd_when_provided(self, tmp_path):
        (tmp_path / "ctx-cwd-read.txt").write_text("hello from ctx.cwd")
        tool = create_read_tool_definition("/")
        result = await tool.execute(
            "test-read-ctx-cwd", {"path": "ctx-cwd-read.txt"}, None, None, ExtensionContext(cwd=str(tmp_path))
        )
        assert "hello from ctx.cwd" in get_text_output(result)

    @pytest.mark.tonio
    async def test_write_uses_ctx_cwd_when_provided(self, tmp_path):
        tool = create_write_tool_definition("/")
        await tool.execute(
            "test-write-ctx-cwd",
            {"path": "ctx-cwd-write.txt", "content": "written via ctx.cwd"},
            None,
            None,
            ExtensionContext(cwd=str(tmp_path)),
        )
        assert (tmp_path / "ctx-cwd-write.txt").read_text() == "written via ctx.cwd"

    @pytest.mark.tonio
    async def test_edit_uses_ctx_cwd_when_provided(self, tmp_path):
        test_file = tmp_path / "ctx-cwd-edit.txt"
        test_file.write_text("old text")
        tool = create_edit_tool_definition("/")
        await tool.execute(
            "test-edit-ctx-cwd",
            {"path": "ctx-cwd-edit.txt", "edits": [{"oldText": "old text", "newText": "new text"}]},
            None,
            None,
            ExtensionContext(cwd=str(tmp_path)),
        )
        assert test_file.read_text() == "new text"

    @pytest.mark.tonio
    @pytest.mark.skipif(not HAS_RG, reason="rg not installed")
    async def test_grep_uses_ctx_cwd_when_provided(self, tmp_path):
        (tmp_path / "ctx-cwd-grep.txt").write_text("match in ctx.cwd")
        tool = create_grep_tool_definition("/")
        result = await tool.execute(
            "test-grep-ctx-cwd", {"pattern": "match"}, None, None, ExtensionContext(cwd=str(tmp_path))
        )
        assert "ctx-cwd-grep.txt" in get_text_output(result)

    @pytest.mark.tonio
    @pytest.mark.skipif(not HAS_FD, reason="fd not installed")
    async def test_find_uses_ctx_cwd_when_provided(self, tmp_path):
        (tmp_path / "ctx-cwd-find.txt").write_text("find me")
        tool = create_find_tool_definition("/")
        result = await tool.execute(
            "test-find-ctx-cwd", {"pattern": "ctx-cwd-find.txt"}, None, None, ExtensionContext(cwd=str(tmp_path))
        )
        assert "ctx-cwd-find.txt" in get_text_output(result)

    @pytest.mark.tonio
    async def test_ls_uses_ctx_cwd_when_provided(self, tmp_path):
        (tmp_path / "ctx-cwd-ls.txt").write_text("list me")
        tool = create_ls_tool_definition("/")
        result = await tool.execute("test-ls-ctx-cwd", {}, None, None, ExtensionContext(cwd=str(tmp_path)))
        assert "ctx-cwd-ls.txt" in get_text_output(result)

    @pytest.mark.tonio
    async def test_bash_uses_ctx_cwd_when_provided(self, tmp_path):
        tool = create_bash_tool_definition("/", expose_session_environment=False)
        result = await tool.execute(
            "test-bash-ctx-cwd", {"command": "pwd"}, None, None, ExtensionContext(cwd=str(tmp_path))
        )
        assert os.path.realpath(str(tmp_path)) in get_text_output(result)


def execute(definition, params, cwd, cancel=None):
    return definition.execute("x", params, cancel, None, ExtensionContext(cwd=str(cwd)))


class RecordingOperations:
    """Custom operations of every tool: each check records its path, and every path names an entry."""

    def __init__(self):
        self.asked: list[str] = []

    async def access(self, path: str) -> None:
        self.asked.append(path)

    async def exists(self, path: str) -> bool:
        self.asked.append(path)
        return True

    async def is_directory(self, _path: str) -> bool:
        return True

    async def readdir(self, _path: str) -> list[str]:
        return []

    async def glob(self, _pattern, _path, *, ignore, limit) -> list[str]:
        return []

    async def read_file(self, _path: str) -> bytes:
        return b"before"

    async def write_file(self, _path: str, _content: str) -> None:
        pass


class RecordingGrepOperations:
    def __init__(self):
        self.asked: list[str] = []

    async def is_directory(self, path: str) -> bool:
        self.asked.append(path)
        return True


class TestToolPathsWithUnicodeSpaces:
    """pi's `tool paths with Unicode spaces`: a name holding a Unicode space
    is read, edited and written as written; a plain space typed for a macOS
    screenshot's U+202F still finds the file.

    pi's `code` on a rejection is an exception class here (`ENOENT` is
    `FileNotFoundError`), and its `stat` is `is_directory`. Not mirrored: `asks
    custom operations as methods of their object`, which tests the JS receiver
    (`this`); a Python bound method carries its object."""

    CJK = "会議\u3000メモ.md"
    CJK_PLAIN = "会議 メモ.md"
    SCREENSHOT = "Screenshot 2024-01-01 at 10.00.00\u202fAM.txt"
    EDITS = [{"oldText": "before", "newText": "after"}]  # noqa: RUF012

    @pytest.mark.tonio
    async def test_reads_and_edits_a_u3000_name_not_its_plain_space_sibling(self, tmp_path):
        (tmp_path / self.CJK).write_text("before: real")
        (tmp_path / self.CJK_PLAIN).write_text("before: sibling")
        result = await execute(create_read_tool_definition("/"), {"path": self.CJK}, tmp_path)
        assert get_text_output(result) == "before: real"
        await execute(create_edit_tool_definition("/"), {"path": self.CJK, "edits": self.EDITS}, tmp_path)
        assert (tmp_path / self.CJK).read_text() == "after: real"
        assert (tmp_path / self.CJK_PLAIN).read_text() == "before: sibling"

    @pytest.mark.tonio
    async def test_writes_a_u3000_or_u00a0_name_exactly(self, tmp_path):
        names = [self.CJK, "my\u00a0notes.md"]
        for name in names:
            await execute(create_write_tool_definition("/"), {"path": name, "content": "written"}, tmp_path)
            assert (tmp_path / name).read_text() == "written"
        assert sorted(os.listdir(tmp_path)) == sorted(names)

    @pytest.mark.tonio
    async def test_edits_a_screenshot_name_typed_with_a_plain_space_and_writes_that_spelling_as_a_new_file(
        self, tmp_path
    ):
        (tmp_path / self.SCREENSHOT).write_text("before: shot")
        plain = self.SCREENSHOT.replace("\u202f", " ")
        await execute(create_edit_tool_definition("/"), {"path": plain, "edits": self.EDITS}, tmp_path)
        assert (tmp_path / self.SCREENSHOT).read_text() == "after: shot"
        await execute(create_write_tool_definition("/"), {"path": plain, "content": "new"}, tmp_path)
        assert (tmp_path / self.SCREENSHOT).read_text() == "after: shot"
        assert (tmp_path / plain).read_text() == "new"

    @pytest.mark.tonio
    async def test_lists_a_folder_whose_name_holds_u3000(self, tmp_path):
        folder = tmp_path / "会議\u3000資料"
        folder.mkdir()
        (folder / "a.txt").write_text("a")
        result = await execute(create_ls_tool_definition("/"), {"path": folder.name}, tmp_path)
        assert get_text_output(result) == "a.txt"

    @pytest.mark.skipif(not (HAS_RG and HAS_FD), reason="rg or fd not installed")
    @pytest.mark.tonio
    async def test_greps_and_finds_in_a_plain_space_folder_named_with_a_no_break_space(self, tmp_path):
        (tmp_path / "my dir").mkdir()
        (tmp_path / "my dir" / "a.txt").write_text("needle")
        grepped = await execute(
            create_grep_tool_definition("/"), {"pattern": "needle", "path": "my\u00a0dir"}, tmp_path
        )
        assert "a.txt:1: needle" in get_text_output(grepped)
        found = await execute(create_find_tool_definition("/"), {"pattern": "*.txt", "path": "my\u00a0dir"}, tmp_path)
        assert get_text_output(found) == "a.txt"

    @pytest.mark.tonio
    async def test_reads_through_custom_operations_asking_them_about_each_spelling(self, tmp_path):
        plain = str(tmp_path / "my notes.md")

        class Operations(RecordingOperations):
            async def access(self, path):
                self.asked.append(path)
                if path != plain:
                    raise FileNotFoundError("missing")

            async def read_file(self, path):
                return f"read {'plain' if path == plain else path}".encode()

        operations = Operations()
        result = await execute(
            create_read_tool_definition(str(tmp_path), operations=operations), {"path": "my\u00a0notes.md"}, tmp_path
        )
        assert get_text_output(result) == "read plain"
        assert operations.asked == [str(tmp_path / "my\u00a0notes.md"), plain]

    # An entry named as written wins even when it can't be opened: the tool reports why, never touches a sibling.
    WRITTEN = "my 10.00 AM.md"
    SIBLING = "my 10.00\u202fAM.md"

    @pytest.mark.parametrize("kind", ["a read-only file", "a dangling link"])
    @pytest.mark.tonio
    async def test_an_existing_entry_named_as_written_wins_for_edit(self, tmp_path, kind):
        (tmp_path / self.SIBLING).write_text("before: sibling")
        if kind == "a read-only file":
            (tmp_path / self.WRITTEN).write_text("before: written")
            (tmp_path / self.WRITTEN).chmod(0o444)
        else:
            (tmp_path / self.WRITTEN).symlink_to("missing")
        with pytest.raises(Exception, match=rf"^Could not edit file: {re.escape(self.WRITTEN)}\."):
            await execute(
                create_edit_tool_definition(str(tmp_path)), {"path": self.WRITTEN, "edits": self.EDITS}, tmp_path
            )
        assert (tmp_path / self.SIBLING).read_text() == "before: sibling"

    @pytest.mark.tonio
    async def test_an_unreadable_file_named_as_written_wins_for_read(self, tmp_path):
        (tmp_path / self.SIBLING).write_text("before: sibling")
        (tmp_path / self.WRITTEN).write_text("before: written")
        (tmp_path / self.WRITTEN).chmod(0o200)
        with pytest.raises(PermissionError):
            await execute(create_read_tool_definition(str(tmp_path)), {"path": self.WRITTEN}, tmp_path)

    @pytest.mark.tonio
    async def test_a_file_custom_operations_cannot_reach_named_as_written_wins_for_edit(self, tmp_path):
        writes: list[str] = []

        class Operations(RecordingOperations):
            async def access(self, path):
                if path == written:
                    raise Exception("disk offline")

            async def write_file(self, path, _content):
                writes.append(path)

        written = str(tmp_path / self.WRITTEN)
        edit = create_edit_tool_definition(str(tmp_path), operations=Operations())
        with pytest.raises(Exception, match="disk offline"):
            await execute(edit, {"path": self.WRITTEN, "edits": self.EDITS}, tmp_path)
        assert writes == []

    @pytest.mark.tonio
    async def test_a_folder_named_as_written_wins_for_edit_and_its_preview(self, tmp_path):
        (tmp_path / self.WRITTEN).mkdir()
        (tmp_path / self.SIBLING).write_text("before: sibling")
        with pytest.raises(Exception, match=rf"^Could not edit file: {re.escape(self.WRITTEN)}\."):
            await execute(
                create_edit_tool_definition(str(tmp_path)), {"path": self.WRITTEN, "edits": self.EDITS}, tmp_path
            )
        preview = await compute_edits_diff(self.WRITTEN, [Edit(old_text="before", new_text="after")], str(tmp_path))
        assert isinstance(preview, EditDiffError)
        assert (tmp_path / self.SIBLING).read_text() == "before: sibling"

    # ls, find and grep find their path by the same rule: a dangling link or a denied path named as written wins.
    LS = pytest.param(create_ls_tool_definition, {}, id="ls")
    FIND = pytest.param(
        create_find_tool_definition,
        {"pattern": "*.txt"},
        id="find",
        marks=pytest.mark.skipif(not HAS_FD, reason="fd not installed"),
    )
    GREP = pytest.param(
        create_grep_tool_definition,
        {"pattern": "needle"},
        id="grep",
        marks=pytest.mark.skipif(not HAS_RG, reason="rg not installed"),
    )

    @pytest.mark.parametrize(("create_definition", "params"), [LS, FIND, GREP])
    @pytest.mark.tonio
    async def test_a_dangling_link_named_as_written_wins_for_a_search(self, tmp_path, create_definition, params):
        (tmp_path / "my\u3000dir").symlink_to("missing")
        (tmp_path / "my dir").mkdir()
        (tmp_path / "my dir" / "needle.txt").write_text("needle")
        with pytest.raises(Exception, match="my\u3000dir"):
            await execute(create_definition(str(tmp_path)), {**params, "path": "my\u3000dir"}, tmp_path)

    @pytest.mark.parametrize(("create_definition", "params"), [LS, FIND])
    @pytest.mark.tonio
    async def test_a_path_under_a_folder_it_may_not_enter_wins_for_a_search(self, tmp_path, create_definition, params):
        (tmp_path / "my\u3000dir").mkdir()
        (tmp_path / "my dir" / "sub").mkdir(parents=True)
        (tmp_path / "my dir" / "sub" / "needle.txt").write_text("needle")
        (tmp_path / "my\u3000dir").chmod(0)
        try:
            with pytest.raises(Exception, match=r"^Could not check .*my\u3000dir/sub: .*Permission denied"):
                await execute(create_definition(str(tmp_path)), {**params, "path": "my\u3000dir/sub"}, tmp_path)
        finally:
            (tmp_path / "my\u3000dir").chmod(0o700)

    @pytest.mark.tonio
    async def test_moves_to_another_spelling_only_when_one_names_nothing_not_on_enotdir(self, tmp_path):
        (tmp_path / "my\u3000dir").write_text("a file")
        (tmp_path / "my dir").mkdir()
        (tmp_path / "my dir" / "file.md").write_text("before")
        with pytest.raises(Exception, match="ENOTDIR"):
            await execute(
                create_edit_tool_definition(str(tmp_path)),
                {"path": "my\u3000dir/file.md", "edits": self.EDITS},
                tmp_path,
            )
        writes: list[str] = []

        class Operations(RecordingOperations):
            async def access(self, path):
                if path == str(tmp_path / "meeting\u3000notes.md"):
                    raise NotADirectoryError(errno.ENOTDIR, "not a directory")

            async def write_file(self, path, _content):
                writes.append(path)

        custom = create_edit_tool_definition(str(tmp_path), operations=Operations())
        with pytest.raises(Exception, match="ENOTDIR"):
            await execute(custom, {"path": "meeting\u3000notes.md", "edits": self.EDITS}, tmp_path)
        assert writes == []
        assert (tmp_path / "my dir" / "file.md").read_text() == "before"

    @pytest.mark.skipif(not HAS_RG, reason="rg not installed")
    @pytest.mark.tonio
    async def test_reports_a_probe_that_failed_on_the_spelling_it_failed_on_never_as_a_miss(self, tmp_path):
        class Operations(RecordingOperations):
            async def access(self, path):
                if path == str(tmp_path / "meeting\u3000notes.md"):
                    raise FileNotFoundError("missing")
                raise OSError(errno.EIO, "disk offline")

            is_directory = access

        edit = create_edit_tool_definition(str(tmp_path), operations=Operations())
        with pytest.raises(Exception) as excinfo:
            await execute(edit, {"path": "meeting\u3000notes.md", "edits": self.EDITS}, tmp_path)
        assert str(excinfo.value) == "Could not edit file: meeting notes.md. Error code: EIO."
        grep = create_grep_tool_definition(str(tmp_path), operations=Operations())
        with pytest.raises(Exception) as excinfo:
            await execute(grep, {"pattern": "a", "path": "meeting\u3000notes.md"}, tmp_path)
        assert str(excinfo.value) == f"Could not check {tmp_path / 'meeting notes.md'}: [Errno 5] disk offline"

    # A file URL's forms are written back name by name, percent-encoded: a `%`, `\`, tab or `#` in a name stays in it.
    @pytest.mark.parametrize(
        ("given", "wrong"),
        [
            ("Q%20A\u3000B.md", "Q A\u3000B.md"),
            ("Q\\A\u3000B.md", "Q/A\u3000B.md"),
            ("Q\tA\u3000B.md", "QA\u3000B.md"),
            ("Q#A\u3000B.md", "Q/A\u3000B.md"),
        ],
    )
    @pytest.mark.tonio
    async def test_edits_only_the_plain_space_spelling_of_a_file_url(self, tmp_path, given, wrong):
        expected = tmp_path / given.replace("\u3000", " ")
        sibling = tmp_path / wrong
        sibling.parent.mkdir(parents=True, exist_ok=True)
        expected.write_text("before")
        sibling.write_text("before")
        url = (tmp_path / given).as_uri()
        await execute(create_edit_tool_definition(str(tmp_path)), {"path": url, "edits": self.EDITS}, tmp_path)
        assert (expected.read_text(), sibling.read_text()) == ("after", "before")

    @pytest.mark.parametrize("name", ["100%.md", "100%\u3000done.md"])
    @pytest.mark.tonio
    async def test_edits_a_name_with_a_percent_sign_through_its_own_url(self, tmp_path, name):
        (tmp_path / name).write_text("before")
        url = (tmp_path / name).as_uri()
        await execute(create_edit_tool_definition(str(tmp_path)), {"path": url, "edits": self.EDITS}, tmp_path)
        assert (tmp_path / name).read_text() == "after"

    @pytest.mark.tonio
    async def test_reads_a_macos_screenshot_through_a_file_url_typed_with_a_plain_space(self, tmp_path):
        (tmp_path / "10\u202fAM.txt").write_text("needle")
        url = (tmp_path / "10 AM.txt").as_uri()
        result = await execute(create_read_tool_definition(str(tmp_path)), {"path": url}, tmp_path)
        assert get_text_output(result) == "needle"

    @pytest.mark.parametrize(
        ("module", "create_definition", "operations_cls", "params"),
        [
            (read_module, create_read_tool_definition, RecordingOperations, {"path": "file.md"}),
            (ls_module, create_ls_tool_definition, RecordingOperations, {"path": "."}),
            (find_module, create_find_tool_definition, RecordingOperations, {"pattern": "*.txt", "path": "."}),
            (grep_module, create_grep_tool_definition, RecordingGrepOperations, {"pattern": "needle", "path": "."}),
        ],
        ids=["read", "ls", "find", "grep"],
    )
    @pytest.mark.tonio
    async def test_asks_nothing_more_once_aborted_right_after_a_call_with_a_single_spelling(
        self, tmp_path, monkeypatch, module, create_definition, operations_cls, params
    ):
        """pi aborts between the call and its first microtask. Here the token
        fires while the tool places the path, after its first abort check."""
        cancel = CancelToken()
        read_candidates = module.read_candidates

        def cancelling_read_candidates(path, cwd):
            cancel.cancel()
            return read_candidates(path, cwd)

        async def fake_ensure_tool(tool, _on_status=None):
            return tool

        monkeypatch.setattr(module, "read_candidates", cancelling_read_candidates)
        if module is grep_module:
            monkeypatch.setattr(module, "ensure_tool", fake_ensure_tool)
        operations = operations_cls()

        with pytest.raises(Exception, match="Operation aborted"):
            await execute(create_definition(str(tmp_path), operations=operations), params, tmp_path, cancel)
        assert operations.asked == []

    @pytest.mark.tonio
    async def test_varies_only_the_given_spelling_never_the_working_folder(self, tmp_path):
        cwd = tmp_path / "O'Brien"
        other = tmp_path / "O\u2019Brien"
        cwd.mkdir()
        other.mkdir()
        (other / "plan.md").write_text("before")
        with pytest.raises(Exception, match="ENOENT"):
            await execute(create_edit_tool_definition(str(cwd)), {"path": "plan.md", "edits": self.EDITS}, cwd)
        assert (other / "plan.md").read_text() == "before"

    @pytest.mark.tonio
    async def test_names_the_file_a_fallback_edit_changed_in_its_message_and_patch(self, tmp_path):
        (tmp_path / "meeting notes.md").write_text("before")
        result = await execute(
            create_edit_tool_definition(str(tmp_path)), {"path": "meeting\u3000notes.md", "edits": self.EDITS}, tmp_path
        )
        assert get_text_output(result) == "Successfully replaced 1 block(s) in meeting notes.md."
        assert "meeting notes.md" in result.details.patch
        assert "meeting\u3000notes.md" not in result.details.patch

    @pytest.mark.parametrize(
        ("create_definition", "operations_cls", "params"),
        [
            pytest.param(create_read_tool_definition, RecordingOperations, {"path": "a"}, id="read"),
            pytest.param(create_edit_tool_definition, RecordingOperations, {"path": "a", "edits": EDITS}, id="edit"),
            pytest.param(create_ls_tool_definition, RecordingOperations, {"path": "."}, id="ls"),
            pytest.param(create_find_tool_definition, RecordingOperations, {"pattern": "*", "path": "."}, id="find"),
            pytest.param(
                create_grep_tool_definition,
                RecordingGrepOperations,
                {"pattern": "before", "path": "."},
                id="grep",
                marks=pytest.mark.skipif(not HAS_RG, reason="rg not installed"),
            ),
        ],
    )
    @pytest.mark.tonio
    async def test_asks_once_about_a_path_with_a_single_spelling(
        self, tmp_path, create_definition, operations_cls, params
    ):
        (tmp_path / "a").write_text("before")
        operations = operations_cls()
        await execute(create_definition(str(tmp_path), operations=operations), params, tmp_path)
        assert operations.asked == [str(tmp_path / params["path"])]

    @pytest.mark.tonio
    async def test_a_found_spellings_probe_answers_for_the_tool_one_check_per_spelling(self, tmp_path):
        plain = str(tmp_path / "my notes.md")

        class Operations(RecordingOperations):
            async def access(self, path):
                self.asked.append(path)
                if path != plain:
                    raise FileNotFoundError("missing")

        operations = Operations()
        edit = create_edit_tool_definition(str(tmp_path), operations=operations)
        await execute(edit, {"path": "my\u00a0notes.md", "edits": self.EDITS}, tmp_path)
        assert operations.asked == [str(tmp_path / "my\u00a0notes.md"), plain]

    @pytest.mark.parametrize("aborted", ["before the call", "by the first probe"])
    @pytest.mark.tonio
    async def test_an_aborted_lookup_asks_about_no_further_spelling(self, tmp_path, aborted):
        """pi's two cases of `an aborted lookup`."""
        cancel = CancelToken()

        class Operations(RecordingOperations):
            async def access(self, path):
                self.asked.append(path)
                cancel.cancel()
                raise FileNotFoundError("missing")

        if aborted == "before the call":
            cancel.cancel()
        operations = Operations()
        edit = create_edit_tool_definition(str(tmp_path), operations=operations)
        with pytest.raises(Exception, match="Operation aborted"):
            await execute(edit, {"path": "meeting\u3000notes.md", "edits": self.EDITS}, tmp_path, cancel)
        first = [str(tmp_path / "meeting\u3000notes.md")]
        assert operations.asked == ([] if aborted == "before the call" else first)


class TestEditToolFuzzyMatching:
    @pytest.mark.tonio
    async def test_matches_text_with_trailing_whitespace_stripped(self, tmp_path):
        test_file = tmp_path / "trailing-ws.txt"
        test_file.write_text("line one   \nline two  \nline three\n")
        edit_tool = create_edit_tool(str(tmp_path))

        result = await edit_tool.execute(
            "test-fuzzy-1",
            {"path": str(test_file), "edits": [{"oldText": "line one\nline two\n", "newText": "replaced\n"}]},
        )

        assert "Successfully replaced" in get_text_output(result)
        assert test_file.read_text() == "replaced\nline three\n"

    @pytest.mark.tonio
    async def test_matches_fullwidth_punctuation_in_chinese_text(self, tmp_path):
        test_file = tmp_path / "chinese-punctuation.txt"
        test_file.write_text("你好，世界\n你好（世界）\n")
        edit_tool = create_edit_tool(str(tmp_path))

        result = await edit_tool.execute(
            "test-fuzzy-chinese",
            {
                "path": str(test_file),
                "edits": [{"oldText": "你好,世界\n你好(世界)\n", "newText": "你好，pidrei\n你好(pidrei)\n"}],
            },
        )

        assert "Successfully replaced" in get_text_output(result)
        assert test_file.read_text() == "你好，pidrei\n你好(pidrei)\n"

    @pytest.mark.tonio
    async def test_matches_compatibility_equivalent_unicode_forms(self, tmp_path):
        test_file = tmp_path / "unicode-compatibility.txt"
        test_file.write_text("ＡＢＣ１２３\ncafé\n")
        edit_tool = create_edit_tool(str(tmp_path))

        result = await edit_tool.execute(
            "test-fuzzy-unicode",
            {"path": str(test_file), "edits": [{"oldText": "ABC123\ncafé\n", "newText": "XYZ789\ncoffee\n"}]},
        )

        assert "Successfully replaced" in get_text_output(result)
        assert test_file.read_text() == "XYZ789\ncoffee\n"

    @pytest.mark.tonio
    async def test_matches_smart_single_quotes_to_ascii_quotes(self, tmp_path):
        test_file = tmp_path / "smart-quotes.txt"
        test_file.write_text("console.log(\u2018hello\u2019);\n")
        edit_tool = create_edit_tool(str(tmp_path))

        result = await edit_tool.execute(
            "test-fuzzy-2",
            {
                "path": str(test_file),
                "edits": [{"oldText": "console.log('hello');", "newText": "console.log('world');"}],
            },
        )

        assert "Successfully replaced" in get_text_output(result)
        assert "world" in test_file.read_text()

    @pytest.mark.tonio
    async def test_matches_smart_double_quotes_to_ascii_quotes(self, tmp_path):
        test_file = tmp_path / "smart-double-quotes.txt"
        test_file.write_text("const msg = \u201cHello World\u201d;\n")
        edit_tool = create_edit_tool(str(tmp_path))

        result = await edit_tool.execute(
            "test-fuzzy-3",
            {
                "path": str(test_file),
                "edits": [{"oldText": 'const msg = "Hello World";', "newText": 'const msg = "Goodbye";'}],
            },
        )

        assert "Successfully replaced" in get_text_output(result)
        assert "Goodbye" in test_file.read_text()

    @pytest.mark.tonio
    async def test_matches_unicode_dashes_to_ascii_hyphen(self, tmp_path):
        test_file = tmp_path / "unicode-dashes.txt"
        test_file.write_text("range: 1\u20135\nbreak\u2014here\n")
        edit_tool = create_edit_tool(str(tmp_path))

        result = await edit_tool.execute(
            "test-fuzzy-4",
            {
                "path": str(test_file),
                "edits": [{"oldText": "range: 1-5\nbreak-here", "newText": "range: 10-50\nbreak--here"}],
            },
        )

        assert "Successfully replaced" in get_text_output(result)
        assert "10-50" in test_file.read_text()

    @pytest.mark.tonio
    async def test_matches_non_breaking_space_to_regular_space(self, tmp_path):
        test_file = tmp_path / "nbsp.txt"
        test_file.write_text("hello world\n")
        edit_tool = create_edit_tool(str(tmp_path))

        result = await edit_tool.execute(
            "test-fuzzy-5",
            {"path": str(test_file), "edits": [{"oldText": "hello world", "newText": "hello universe"}]},
        )

        assert "Successfully replaced" in get_text_output(result)
        assert "universe" in test_file.read_text()

    @pytest.mark.tonio
    async def test_prefers_exact_match_over_fuzzy_match(self, tmp_path):
        test_file = tmp_path / "exact-preferred.txt"
        test_file.write_text("const x = 'exact';\nconst y = 'other';\n")
        edit_tool = create_edit_tool(str(tmp_path))

        result = await edit_tool.execute(
            "test-fuzzy-6",
            {"path": str(test_file), "edits": [{"oldText": "const x = 'exact';", "newText": "const x = 'changed';"}]},
        )

        assert "Successfully replaced" in get_text_output(result)
        assert test_file.read_text() == "const x = 'changed';\nconst y = 'other';\n"

    @pytest.mark.tonio
    async def test_still_fails_when_text_is_not_found_even_with_fuzzy_matching(self, tmp_path):
        test_file = tmp_path / "no-match.txt"
        test_file.write_text("completely different content\n")
        edit_tool = create_edit_tool(str(tmp_path))

        with pytest.raises(Exception, match="Could not find the exact text"):
            await edit_tool.execute(
                "test-fuzzy-7",
                {"path": str(test_file), "edits": [{"oldText": "this does not exist", "newText": "replacement"}]},
            )

    @pytest.mark.tonio
    async def test_detects_duplicates_after_fuzzy_normalization(self, tmp_path):
        test_file = tmp_path / "fuzzy-dups.txt"
        test_file.write_text("hello world   \nhello world\n")
        edit_tool = create_edit_tool(str(tmp_path))

        with pytest.raises(Exception, match="Found 2 occurrences"):
            await edit_tool.execute(
                "test-fuzzy-8", {"path": str(test_file), "edits": [{"oldText": "hello world", "newText": "replaced"}]}
            )

    @pytest.mark.tonio
    async def test_supports_fuzzy_matching_in_multi_edit_mode(self, tmp_path):
        test_file = tmp_path / "fuzzy-multi.txt"
        test_file.write_text("console.log(‘hello’);\nhello world\n")
        edit_tool = create_edit_tool(str(tmp_path))

        await edit_tool.execute(
            "test-fuzzy-9",
            {
                "path": str(test_file),
                "edits": [
                    {"oldText": "console.log('hello');\n", "newText": "console.log('world');\n"},
                    {"oldText": "hello world\n", "newText": "hello universe\n"},
                ],
            },
        )

        assert test_file.read_text() == "console.log('world');\nhello universe\n"

    @pytest.mark.tonio
    async def test_preserves_the_correct_occurrence_when_fuzzy_replacement_equals_a_nearby_line(self, tmp_path):
        test_file = tmp_path / "fuzzy-preserve-duplicate-line.txt"
        original_content = "replace me   \nafter   \n"
        test_file.write_text(original_content)
        edit_tool = create_edit_tool(str(tmp_path))

        result = await edit_tool.execute(
            "test-fuzzy-preserve-duplicate-line",
            {"path": str(test_file), "edits": [{"oldText": "replace me\n", "newText": "after\n"}]},
        )

        expected_content = "after\nafter   \n"
        assert test_file.read_text() == expected_content
        assert apply_patch(original_content, result.details.patch) == expected_content

    @pytest.mark.tonio
    async def test_preserves_untouched_lines_and_produces_an_applicable_patch_for_fuzzy_multi_edits(self, tmp_path):
        test_file = tmp_path / "fuzzy-preserve-multi.txt"
        original_content = (
            "keep before  \nfirst target  \nfirst after\nkeep middle   \nsecond target  \nsecond after\nkeep after  \n"
        )
        test_file.write_text(original_content)
        edit_tool = create_edit_tool(str(tmp_path))

        result = await edit_tool.execute(
            "test-fuzzy-preserve-multi",
            {
                "path": str(test_file),
                "edits": [
                    {"oldText": "first target\nfirst after", "newText": "FIRST\nFIRST2"},
                    {"oldText": "second target\nsecond after", "newText": "SECOND\nSECOND2"},
                ],
            },
        )

        expected_content = "keep before  \nFIRST\nFIRST2\nkeep middle   \nSECOND\nSECOND2\nkeep after  \n"
        assert test_file.read_text() == expected_content
        assert apply_patch(original_content, result.details.patch) == expected_content


class TestEditToolCrlfHandling:
    @pytest.mark.tonio
    async def test_matches_lf_old_text_against_crlf_file_content(self, tmp_path):
        test_file = tmp_path / "crlf-test.txt"
        test_file.write_bytes(b"line one\r\nline two\r\nline three\r\n")
        edit_tool = create_edit_tool(str(tmp_path))

        result = await edit_tool.execute(
            "test-crlf-1",
            {"path": str(test_file), "edits": [{"oldText": "line two\n", "newText": "replaced line\n"}]},
        )

        assert "Successfully replaced" in get_text_output(result)

    @pytest.mark.tonio
    async def test_preserves_crlf_line_endings_after_edit(self, tmp_path):
        test_file = tmp_path / "crlf-preserve.txt"
        test_file.write_bytes(b"first\r\nsecond\r\nthird\r\n")
        edit_tool = create_edit_tool(str(tmp_path))

        await edit_tool.execute(
            "test-crlf-2", {"path": str(test_file), "edits": [{"oldText": "second\n", "newText": "REPLACED\n"}]}
        )

        assert test_file.read_bytes() == b"first\r\nREPLACED\r\nthird\r\n"

    @pytest.mark.tonio
    async def test_preserves_lf_line_endings_for_lf_files(self, tmp_path):
        test_file = tmp_path / "lf-preserve.txt"
        test_file.write_bytes(b"first\nsecond\nthird\n")
        edit_tool = create_edit_tool(str(tmp_path))

        await edit_tool.execute(
            "test-lf-1", {"path": str(test_file), "edits": [{"oldText": "second\n", "newText": "REPLACED\n"}]}
        )

        assert test_file.read_bytes() == b"first\nREPLACED\nthird\n"

    @pytest.mark.tonio
    async def test_detects_duplicates_across_crlf_lf_variants(self, tmp_path):
        test_file = tmp_path / "mixed-endings.txt"
        test_file.write_bytes(b"hello\r\nworld\r\n---\r\nhello\nworld\n")
        edit_tool = create_edit_tool(str(tmp_path))

        with pytest.raises(Exception, match="Found 2 occurrences"):
            await edit_tool.execute(
                "test-crlf-dup",
                {"path": str(test_file), "edits": [{"oldText": "hello\nworld\n", "newText": "replaced\n"}]},
            )

    @pytest.mark.tonio
    async def test_preserves_utf8_bom_after_edit(self, tmp_path):
        test_file = tmp_path / "bom-test.txt"
        test_file.write_bytes("\ufefffirst\r\nsecond\r\nthird\r\n".encode())
        edit_tool = create_edit_tool(str(tmp_path))

        await edit_tool.execute(
            "test-bom", {"path": str(test_file), "edits": [{"oldText": "second\n", "newText": "REPLACED\n"}]}
        )

        assert test_file.read_bytes().decode("utf-8") == "\ufefffirst\r\nREPLACED\r\nthird\r\n"

    @pytest.mark.tonio
    async def test_preserves_crlf_line_endings_and_bom_in_multi_edit_mode(self, tmp_path):
        test_file = tmp_path / "bom-crlf-multi.txt"
        test_file.write_bytes("\ufefffirst\r\nsecond\r\nthird\r\nfourth\r\n".encode())
        edit_tool = create_edit_tool(str(tmp_path))

        await edit_tool.execute(
            "test-crlf-multi",
            {
                "path": str(test_file),
                "edits": [
                    {"oldText": "second\n", "newText": "SECOND\n"},
                    {"oldText": "fourth\n", "newText": "FOURTH\n"},
                ],
            },
        )

        assert test_file.read_bytes().decode("utf-8") == "\ufefffirst\r\nSECOND\r\nthird\r\nFOURTH\r\n"

    @pytest.mark.tonio
    async def test_writes_crlf_for_inserted_lines_in_crlf_files(self, tmp_path):
        test_file = tmp_path / "crlf-bytes.txt"
        test_file.write_bytes(b"first\r\nsecond\r\nthird")
        edit_tool = create_edit_tool(str(tmp_path))

        await edit_tool.execute(
            "test-crlf-bytes",
            {"path": str(test_file), "edits": [{"oldText": "second\nthird", "newText": "2a\r\n2b\nthird!"}]},
        )

        assert test_file.read_bytes() == b"first\r\n2a\r\n2b\r\nthird!"

    @pytest.mark.tonio
    async def test_writes_lf_for_inserted_lines_in_lf_files(self, tmp_path):
        test_file = tmp_path / "lf-bytes.txt"
        test_file.write_bytes(b"first\nsecond\nthird")
        edit_tool = create_edit_tool(str(tmp_path))

        await edit_tool.execute(
            "test-lf-bytes",
            {"path": str(test_file), "edits": [{"oldText": "second\nthird", "newText": "2a\r\n2b\nthird!"}]},
        )

        assert test_file.read_bytes() == b"first\n2a\n2b\nthird!"

    # #8544
    @pytest.mark.tonio
    async def test_keeps_crlf_lines_when_the_first_line_ends_with_lf(self, tmp_path):
        test_file = tmp_path / "mixed-lf-first.txt"
        test_file.write_bytes(b"a\nb\r\nX = 1\r\n")
        edit_tool = create_edit_tool(str(tmp_path))

        await edit_tool.execute(
            "test-mixed-lf-first", {"path": str(test_file), "edits": [{"oldText": "X = 1", "newText": "X = 2"}]}
        )

        assert test_file.read_bytes() == b"a\nb\r\nX = 2\r\n"

    # #8544
    @pytest.mark.tonio
    async def test_keeps_lf_lines_when_the_first_line_ends_with_crlf(self, tmp_path):
        test_file = tmp_path / "mixed-crlf-first.txt"
        test_file.write_bytes(b"a\r\nb\nc")
        edit_tool = create_edit_tool(str(tmp_path))

        await edit_tool.execute(
            "test-mixed-crlf-first", {"path": str(test_file), "edits": [{"oldText": "c", "newText": "C"}]}
        )

        assert test_file.read_bytes() == b"a\r\nb\nC"

    # #8544
    @pytest.mark.tonio
    async def test_keeps_a_lone_cr_in_an_untouched_line(self, tmp_path):
        test_file = tmp_path / "lone-cr.txt"
        test_file.write_bytes(b"a\rb\nX = 1\n")
        edit_tool = create_edit_tool(str(tmp_path))

        await edit_tool.execute(
            "test-lone-cr", {"path": str(test_file), "edits": [{"oldText": "X = 1", "newText": "X = 2"}]}
        )

        assert test_file.read_bytes() == b"a\rb\nX = 2\n"

    # #8544
    @pytest.mark.tonio
    async def test_gives_inserted_lines_the_line_ending_of_the_line_they_replace_in_multi_edit_mode(self, tmp_path):
        test_file = tmp_path / "mixed-multi.txt"
        test_file.write_bytes(b"lf1\nlf2\ncr1\r\ncr2\r\n")
        edit_tool = create_edit_tool(str(tmp_path))

        await edit_tool.execute(
            "test-mixed-multi",
            {
                "path": str(test_file),
                "edits": [
                    {"oldText": "lf1\n", "newText": "A\nB\n"},
                    {"oldText": "cr1\n", "newText": "C\nD\n"},
                ],
            },
        )

        assert test_file.read_bytes() == b"A\nB\nlf2\nC\r\nD\r\ncr2\r\n"

    # #8544
    @pytest.mark.tonio
    async def test_keeps_untouched_line_endings_when_fuzzy_matching_widens_the_edit_to_whole_lines(self, tmp_path):
        test_file = tmp_path / "mixed-fuzzy.txt"
        test_file.write_bytes(b"a\r\nfoo   \r\nb\n")
        edit_tool = create_edit_tool(str(tmp_path))

        await edit_tool.execute(
            "test-mixed-fuzzy", {"path": str(test_file), "edits": [{"oldText": "foo\n", "newText": "FOO\n"}]}
        )

        assert test_file.read_bytes() == b"a\r\nFOO\r\nb\n"

    # A kept CR and an LF meeting at a splice seam must not merge into one CRLF line break.
    @pytest.mark.tonio
    async def test_does_not_merge_a_kept_lone_cr_with_a_line_feed_after_it(self, tmp_path):
        cases = [
            # Inserted text starting with LF after a kept lone CR.
            ({"oldText": "b", "newText": "\nB"}, b"a\r\n\nB\nc", "a\n\nB\nc"),
            # Deleted text between a kept lone CR and a kept LF.
            ({"oldText": "b", "newText": ""}, b"a\r\n\nc", "a\n\nc"),
        ]
        edit_tool = create_edit_tool(str(tmp_path))
        for index, (edit, written, diffed) in enumerate(cases):
            test_file = tmp_path / f"cr-seam-{index}.txt"
            test_file.write_bytes(b"a\rb\nc")

            result = await edit_tool.execute("test-cr-seam", {"path": str(test_file), "edits": [edit]})

            assert test_file.read_bytes() == written
            assert apply_patch("a\nb\nc", result.details.patch) == diffed

    def test_does_not_merge_an_inserted_cr_line_ending_with_a_kept_line_feed_after_it(self):
        # Only files without LF give inserted text CR line endings, so check the seam directly.
        written = apply_replacements_to_original(
            "a\rb\nc", [TextReplacement(match_index=2, match_length=1, new_text="\r")]
        )

        assert normalize_to_lf(written) == "a\n\n\nc"

    def test_writes_content_that_normalizes_to_the_diffed_content_for_random_mixed_line_endings(self):
        seed = 1

        def random(n: int) -> int:
            nonlocal seed
            seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
            # The high bits: the low bits of this generator repeat with a short period.
            return math.floor((seed / 0x80000000) * n)

        endings = ["\n", "\r\n", "\r", ""]
        for _run in range(3000):
            original = ""
            line = random(12) + 1
            while line > 0:
                original += f"w{random(100)}{'  ' if random(5) == 0 else ''}{endings[random(4)]}"
                line -= 1
            normalized = normalize_to_lf(original)
            start = random(len(normalized))
            old_text = normalized[start : start + 1 + random(12)]
            new_text = ["", "\n", "X\n", "\nY", "\r", "Z"][random(6)]
            try:
                applied = apply_edits_to_normalized_content(
                    normalized, [Edit(old_text=old_text, new_text=new_text)], "f.txt"
                )
            except Exception:  # noqa: S112
                continue  # duplicate, not found or no change

            assert (
                normalize_to_lf(apply_replacements_to_original(original, applied.replacements)) == applied.new_content
            )
