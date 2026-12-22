"""Mirror of pi coding-agent src/core/tools/grep.ts."""

import base64
import json
import math
import os
import re
import stat
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import tonio.colored as tonio
from tonio.colored import fs

from pidrei_agent.types import AgentToolResult
from pidrei_ai.types import TextContent

from ...utils.tools_manager import ensure_tool, missing_tool_message
from ..extensions.types import ToolDefinition
from .path_utils import find_existing, local_entry, lookup_failure, read_candidates
from .renderers.grep import grep_renderers
from .tool_definition_wrapper import WrappedDefinitionTool, wrap_tool_definition
from .truncate import (
    DEFAULT_MAX_BYTES,
    GREP_MAX_LINE_LENGTH,
    TruncationResult,
    format_size,
    truncate_head,
    truncate_line,
    utf8_byte_length,
)


GREP_SCHEMA = {
    "type": "object",
    "properties": {
        "pattern": {"type": "string", "description": "Search pattern (regex or literal string)"},
        "path": {"type": "string", "description": "Directory or file to search (default: current directory)"},
        "glob": {
            "type": "string",
            "description": (
                "Filter files by glob pattern relative to path, e.g. 'src/**/*.ts'. "
                "Without '/', e.g. '*.ts', it matches file names at any depth"
            ),
        },
        "ignoreCase": {"type": "boolean", "description": "Case-insensitive search (default: false)"},
        "literal": {
            "type": "boolean",
            "description": "Treat pattern as literal string instead of regex (default: false)",
        },
        "context": {
            "type": "number",
            "description": "Number of lines to show before and after each match (default: 0)",
        },
        "limit": {"type": "number", "description": "Maximum number of matches to return (default: 100)"},
    },
    "required": ["pattern"],
}

GREP_TOOL_SYSTEM_PROMPT_CONTRIBUTION: dict[str, Any] = {
    "snippet": "Search file contents for patterns (respects .gitignore)",
    "guidelines": (),
}

DEFAULT_LIMIT = 100
# JS `Number.MAX_SAFE_INTEGER`.
_MAX_SAFE_INTEGER = 2**53 - 1
# pi's `/\r?\n?$/`: only the line terminator; JS `$` without the m flag is Python's `\Z`.
_LINE_TERMINATOR_RE = re.compile(r"\r?\n?\Z")
# rg never matches a leading "./" ("./src/*.ts" finds nothing), so drop it; "!" negates.
_GLOB_DOT_SLASH_RE = re.compile(r"^(!?)(?:\./)+")


@dataclass(slots=True)
class GrepToolDetails:
    truncation: TruncationResult | None = None
    match_limit_reached: int | None = None
    lines_truncated: bool | None = None


class LocalGrepOperations:
    """The default operations of the grep tool (pi's `GrepOperations`).

    The search itself always runs the local ripgrep; to search a remote system,
    override the tool's execute(). A custom object may still carry the
    deprecated `read_file`: it is ignored, since context lines come directly
    from ripgrep.
    """

    async def is_directory(self, absolute_path: str) -> bool:
        """Check if path is a directory. Raises if path does not exist, with
        `FileNotFoundError`: only then does the tool try the path's other
        spellings (Unicode spaces, macOS screenshot names)."""
        return stat.S_ISDIR((await fs.Path(absolute_path).stat()).st_mode)


def _decode_rg_text(data: Any) -> str:
    """Decode a ripgrep JSON text field (path or line). Non-UTF-8 data arrives base64-encoded in `bytes`."""
    if isinstance(data, dict):
        if isinstance(text := data.get("text"), str):
            return text
        if isinstance(encoded := data.get("bytes"), str):
            return base64.b64decode(encoded).decode("utf-8", "replace")
    return ""


async def _run_streaming_lines(
    argv: list[str], cancel, on_line: Callable[[str], bool], *, cwd: str | None = None
) -> tuple[int | None, str]:
    """Spawn a process and feed stdout to `on_line` as lines arrive.

    `on_line` returns True once it has seen enough; the process is then killed
    (pi's `killedDueToLimit`) instead of being read to EOF. Also kills on
    cancel. Returns the exit code and the captured stderr text.
    """
    process = await tonio.open_process(
        argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd
    )
    stderr_parts: list[bytes] = []

    unsubscribe = None
    if cancel is not None:
        if cancel.cancelled:
            process.kill()
        else:
            unsubscribe = cancel.on_cancel(lambda _reason: process.kill())

    async def read_lines(stream) -> None:
        if stream is None:
            return
        pending = b""
        try:
            while True:
                chunk = await stream.receive_some()
                if not chunk:
                    break
                pending += chunk
                *complete, pending = pending.split(b"\n")
                for raw in complete:
                    if on_line(raw.decode("utf-8", "replace")):
                        process.kill()
                        return
            if pending and on_line(pending.decode("utf-8", "replace")):
                process.kill()
        except Exception:
            pass

    async def read_all(stream, parts: list[bytes]) -> None:
        if stream is None:
            return
        try:
            while True:
                chunk = await stream.receive_some()
                if not chunk:
                    return
                parts.append(chunk)
        except Exception:
            pass

    try:
        await tonio.spawn(read_lines(process.stdout), read_all(process.stderr, stderr_parts))
        exit_code = await process.wait()
    finally:
        if unsubscribe is not None:
            unsubscribe()

    return exit_code, b"".join(stderr_parts).decode("utf-8", "replace")


def create_grep_tool_definition(cwd: str, *, operations: Any = None) -> ToolDefinition:
    custom_ops = operations

    async def execute(_tool_call_id, params, cancel=None, _on_update=None, ctx=None):
        pattern = params["pattern"]
        search_dir = params.get("path")
        glob = params.get("glob")
        ignore_case = params.get("ignoreCase")
        literal = params.get("literal")
        context = params.get("context")
        limit = params.get("limit")

        # Before each step that asks the file system: an abort since the last one ends the search.
        def throw_if_aborted() -> None:
            if cancel is not None and cancel.cancelled:
                raise Exception("Operation aborted")

        throw_if_aborted()

        rg_path = await ensure_tool("rg")
        if not rg_path:
            raise Exception(missing_tool_message("rg"))
        throw_if_aborted()

        ops = custom_ops if custom_ops is not None else LocalGrepOperations()
        # Custom `is_directory` raises FileNotFoundError for a path that names nothing; the lookup keeps its
        # answer, where False is one too. Locally the entry is found by lstat and then asked.
        lookup = await find_existing(
            read_candidates(search_dir or ".", (ctx.cwd if ctx is not None else None) or cwd),
            local_entry if custom_ops is None else ops.is_directory,
            cancel,
        )
        throw_if_aborted()
        search_path = lookup.candidate.absolute_path
        if lookup.kind == "missing":
            raise Exception(f"Path not found: {search_path}")
        if lookup.kind == "failed":
            raise lookup_failure(lookup.candidate, lookup.error)
        if lookup.kind == "found" and lookup.answer != "entry":
            is_directory = lookup.answer
        else:
            try:
                is_directory = await ops.is_directory(search_path)
            except FileNotFoundError:
                raise Exception(f"Path not found: {search_path}")
            except Exception as error:
                raise lookup_failure(lookup.candidate, error)
            throw_if_aborted()

        # pi clamps so String() never yields exponent notation, which rg rejects; the same bound here.
        context_value = int(min(context, _MAX_SAFE_INTEGER)) if context and context > 0 else 0
        effective_limit = max(1, math.floor(limit if limit is not None else DEFAULT_LIMIT))

        def format_path(file_path: str) -> str:
            if is_directory:
                relative = os.path.relpath(os.path.join(search_path, file_path), search_path)
                if relative and not relative.startswith(".."):
                    return relative
            return os.path.basename(file_path)

        # --no-config: the tool contract (literal, glob, limit, ...) must not depend on
        # ambient user config like RIPGREP_CONFIG_PATH. Users can customize via bash or extensions.
        args: list[str] = [rg_path, "--no-config", "--json", "--line-number", "--color=never", "--hidden"]
        if ignore_case:
            args.append("--ignore-case")
        if literal:
            args.append("--fixed-strings")
        if glob:
            args.extend(["--glob", _GLOB_DOT_SLASH_RE.sub(r"\1", glob, count=1)])
        # rg emits the surrounding lines as `context` events, so no matched file is ever read here (#9276).
        if context_value > 0:
            args.extend(["--context", str(context_value)])
        # rg roots --glob at its own cwd, so a directory search runs inside search_path (#11807).
        # It searches "." because rg canonicalizes its cwd: with an absolute path, a symlinked
        # search_path (macOS /tmp) would no longer lie under the glob root.
        args.extend(["--", pattern, "." if is_directory else search_path])

        match_count = 0
        match_limit_reached = False
        lines_truncated = False
        killed_due_to_limit = False
        output_lines: list[str] = []
        # Size of the full output, including lines past the byte cap that are counted but not stored.
        output_bytes = 0
        output_line_count = 0
        last_file: str | None = None
        # Set at the last allowed match. rg still sends that match's trailing context, kept up to
        # trailing_context_end, and the limit notice waits for proof of one more match.
        limit_hit = False
        trailing_context_end = 0

        def push_line(file_path: str, line_number: int, line_text: str, is_match: bool) -> None:
            nonlocal last_file, lines_truncated, output_bytes, output_line_count
            last_file = file_path
            relative_path = format_path(file_path)
            # Strip only the line terminator: a lone CR inside a line is content, as in the read tool.
            sanitized = _LINE_TERMINATOR_RE.sub("", line_text, count=1)
            # Truncate long lines so grep output stays compact.
            truncated = truncate_line(sanitized)
            if truncated.was_truncated:
                lines_truncated = True
            line = (
                f"{relative_path}:{line_number}: {truncated.text}"
                if is_match
                else f"{relative_path}-{line_number}- {truncated.text}"
            )
            # Byte truncation below drops everything past the cap, so keep counting but stop storing (#9276).
            # output_bytes counts a newline after every line; the joined output has one fewer.
            if output_bytes - 1 <= DEFAULT_MAX_BYTES:
                output_lines.append(line)
            output_bytes += utf8_byte_length(line) + 1
            output_line_count += 1

        # Called per stdout line as rg streams; returning True stops rg (pi's `finish()`).
        def on_line(line: str) -> bool:
            nonlocal match_count, match_limit_reached, killed_due_to_limit, limit_hit, trailing_context_end
            if not line.strip():
                return False
            try:
                event = json.loads(line)
            except Exception:
                return False
            if not isinstance(event, dict):
                return False
            is_match = event.get("type") == "match"
            if not is_match and event.get("type") != "context":
                return False
            data = event.get("data")
            if not isinstance(data, dict):
                return False
            file_path = _decode_rg_text(data.get("path"))
            line_number = data.get("line_number")
            if not file_path or not isinstance(line_number, int):
                return False
            line_text = _decode_rg_text(data.get("lines"))
            if not limit_hit:
                push_line(file_path, line_number, line_text, is_match)
                if not is_match:
                    return False
                match_count += 1
                if match_count >= effective_limit:
                    limit_hit = True
                    trailing_context_end = line_number + context_value
                return False
            in_window = file_path == last_file and line_number <= trailing_context_end
            # A match inside the last match's trailing context is shown as context.
            if in_window:
                push_line(file_path, line_number, line_text, False)
            # Only another match proves that the limit cut results off.
            if is_match:
                match_limit_reached = True
            if match_limit_reached and not (in_window and line_number < trailing_context_end):
                killed_due_to_limit = True
                return True
            return False

        exit_code, stderr = await _run_streaming_lines(args, cancel, on_line, cwd=search_path if is_directory else None)
        throw_if_aborted()
        if not killed_due_to_limit and exit_code not in (0, 1):
            raise Exception(stderr.strip() or f"ripgrep exited with code {exit_code}")
        if match_count == 0:
            return AgentToolResult(content=[TextContent(text="No matches found")], details=None)

        raw_output = "\n".join(output_lines)
        # Apply byte truncation. There is no line limit here because the match limit already capped rows.
        truncation = truncate_head(raw_output, max_lines=_MAX_SAFE_INTEGER)
        truncation.total_lines = output_line_count
        truncation.total_bytes = output_bytes - 1
        output = truncation.content
        details = GrepToolDetails()
        has_details = False
        # Build actionable notices for truncation and match limits.
        notices: list[str] = []
        if match_limit_reached:
            notices.append(
                f"{effective_limit} matches limit reached. Use limit={effective_limit * 2} for more, or refine pattern"
            )
            details.match_limit_reached = effective_limit
            has_details = True
        if truncation.truncated:
            notices.append(f"{format_size(DEFAULT_MAX_BYTES)} limit reached")
            details.truncation = truncation
            has_details = True
        if lines_truncated:
            notices.append(f"Some lines truncated to {GREP_MAX_LINE_LENGTH} chars. Use read tool to see full lines")
            details.lines_truncated = True
            has_details = True
        if notices:
            output += f"\n\n[{'. '.join(notices)}]"
        return AgentToolResult(content=[TextContent(text=output)], details=details if has_details else None)

    return ToolDefinition(
        name="grep",
        label="grep",
        description=(
            "Search file contents for a pattern. Returns matching lines with file paths and line numbers. "
            f"Respects .gitignore. Output is truncated to {DEFAULT_LIMIT} matches or "
            f"{DEFAULT_MAX_BYTES // 1024}KB (whichever is hit first). Long lines are truncated to "
            f"{GREP_MAX_LINE_LENGTH} chars."
        ),
        prompt_snippet=GREP_TOOL_SYSTEM_PROMPT_CONTRIBUTION["snippet"],
        parameters=GREP_SCHEMA,
        execute=execute,
        render_call=grep_renderers.render_call,
        render_result=grep_renderers.render_result,
    )


def create_grep_tool(cwd: str, **options) -> WrappedDefinitionTool:
    return wrap_tool_definition(create_grep_tool_definition(cwd, **options))
