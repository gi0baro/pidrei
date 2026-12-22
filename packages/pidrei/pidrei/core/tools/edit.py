"""Mirror of pi coding-agent src/core/tools/edit.ts."""

import json
from dataclasses import dataclass
from typing import Any

import tonio.colored as tonio
from tonio.colored import fs

from pidrei_agent.types import AgentToolResult
from pidrei_ai.types import JsonSchemaConstrainedSampling, TextContent

from ...utils.text import split_bom
from ..extensions.types import ToolDefinition
from .edit_diff import (
    Edit,
    access_error_text,
    apply_edits_to_normalized_content,
    apply_replacements_to_original,
    generate_edit_diff,
    normalize_to_lf,
)
from .file_mutation_queue import with_file_mutation_queues
from .path_utils import find_file, read_candidates
from .renderers.edit import edit_renderers
from .tool_definition_wrapper import WrappedDefinitionTool, wrap_tool_definition


@dataclass(slots=True)
class EditToolDetails:
    # Display-oriented diff of the changes made
    diff: str
    # Standard unified patch of the changes made
    patch: str
    # Line number of the first change in the new file (for editor navigation)
    first_changed_line: int | None = None


EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "Path to the file to edit (relative or absolute)"},
        "edits": {
            "type": "array",
            "description": (
                "One or more targeted replacements. Each edit is matched against the original file, not "
                "incrementally. Do not include overlapping or nested edits. If two changes touch the same "
                "block or nearby lines, merge them into one edit instead."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "oldText": {
                        "type": "string",
                        "description": (
                            "Exact text for one targeted replacement. It must be unique in the original file "
                            "and must not overlap with any other edits[].oldText in the same call."
                        ),
                    },
                    "newText": {"type": "string", "description": "Replacement text for this targeted edit."},
                },
                "required": ["oldText", "newText"],
            },
        },
    },
    "required": ["path", "edits"],
}

EDIT_TOOL_SYSTEM_PROMPT_CONTRIBUTION: dict[str, Any] = {
    "snippet": "Make precise file edits with exact text replacement, including multiple disjoint edits in one call",
    "guidelines": (
        "Use edit for targeted changes. Batch changes to one file in a single call.",
        (
            "Each edits[].oldText must exactly and uniquely match the original file. Keep matches short and "
            "non-overlapping; merge nearby changes without including large unchanged regions."
        ),
    ),
}


class LocalEditOperations:
    async def read_file(self, absolute_path: str) -> bytes:
        return await fs.Path(absolute_path).read_bytes()

    async def write_file(self, absolute_path: str, content: str) -> None:
        await fs.Path(absolute_path).write_text(content, encoding="utf-8", newline="")

    async def access(self, absolute_path: str) -> None:
        """Check the file is readable and writable (raise if not). Custom
        operations raise `FileNotFoundError` for a path that names nothing:
        only then does the tool try the path's other spellings (Unicode
        spaces, macOS screenshot names)."""

        def check_blocking() -> None:
            with open(absolute_path, "rb"):
                pass
            with open(absolute_path, "r+b"):
                pass

        await tonio.spawn_blocking(check_blocking)


def _is_single_edit_input(value: Any) -> bool:
    """pi's `isSingleEditInput`: a bare `{oldText, newText}` sent instead of a one-element array."""
    if not isinstance(value, dict):
        return False
    return isinstance(value.get("oldText"), str) and isinstance(value.get("newText"), str)


def prepare_edit_arguments(input: Any) -> Any:
    """pi normalizes the arguments in place and returns the same object. They
    belong to the published assistant message here, so a change goes into a
    copy instead; input that needs none comes back unchanged, as in pi."""
    if not input or not isinstance(input, dict):
        return input

    args = input

    # Some models (Opus 4.6, GLM-5.1) send edits as a JSON string instead of an array.
    # Others send a single edit object instead of a one-element edits array.
    if isinstance(args.get("edits"), str):
        try:
            parsed = json.loads(args["edits"])
            if isinstance(parsed, list):
                args = {**args, "edits": parsed}
            elif _is_single_edit_input(parsed):
                args = {**args, "edits": [parsed]}
        except Exception:
            pass
    elif _is_single_edit_input(args.get("edits")):
        args = {**args, "edits": [args["edits"]]}

    if not isinstance(args.get("oldText"), str) or not isinstance(args.get("newText"), str):
        return args

    edits = list(args["edits"]) if isinstance(args.get("edits"), list) else []
    edits.append({"oldText": args["oldText"], "newText": args["newText"]})
    rest = {key: value for key, value in args.items() if key not in ("oldText", "newText")}
    return {**rest, "edits": edits}


def _validate_edit_input(params: dict) -> tuple[str, list[Edit]]:
    edits = params.get("edits")
    if not isinstance(edits, list) or len(edits) == 0:
        raise Exception("Edit tool input is invalid. edits must contain at least one replacement.")
    return params["path"], [Edit(old_text=edit["oldText"], new_text=edit["newText"]) for edit in edits]


def create_edit_tool_definition(cwd: str, *, operations: Any = None) -> ToolDefinition:
    ops = operations if operations is not None else LocalEditOperations()

    # A plain function: the call itself takes the place in the mutation queue,
    # so mutations of one file run in the order the model wrote them.
    def execute(_tool_call_id, params, cancel=None, _on_update=None, ctx=None):
        path, edits = _validate_edit_input(params)
        candidates = read_candidates(path, (ctx.cwd if ctx is not None else None) or cwd)

        async def run():
            # Do not release the mutation queue while an in-flight filesystem
            # operation may still finish: check cancellation after each await.
            def throw_if_aborted() -> None:
                if cancel is not None and cancel.cancelled:
                    raise Exception("Operation aborted")

            throw_if_aborted()

            # Find the file and check it exists and is writable. Messages and the patch name the spelling found.
            lookup = await find_file(candidates, ops.access, "local" if operations is None else "custom", cancel)
            throw_if_aborted()
            shown, absolute_path = lookup.candidate.spelling, lookup.candidate.absolute_path
            if lookup.error is not None:
                raise Exception(f"Could not edit file: {shown}. {access_error_text(lookup.error)}.")

            # Read the file.
            buffer = await ops.read_file(absolute_path)
            raw_content = buffer.decode("utf-8")
            throw_if_aborted()

            # Strip BOM before matching. The model will not include an invisible BOM in oldText.
            bom, content = split_bom(raw_content)
            normalized_content = normalize_to_lf(content)
            applied = apply_edits_to_normalized_content(normalized_content, edits, shown)
            # Diff before writing, so diff computation cannot fail after the write.
            edit_diff = generate_edit_diff(shown, applied.base_content, applied.new_content, applied.replacements)
            throw_if_aborted()

            # Splice into the original text, so untouched lines keep their line endings. Without any CR
            # the original is the normalized text, and the normalized result is already final.
            final_content = bom + (
                applied.new_content
                if content == normalized_content
                else apply_replacements_to_original(content, applied.replacements)
            )
            await ops.write_file(absolute_path, final_content)
            throw_if_aborted()

            return AgentToolResult(
                content=[TextContent(text=f"Successfully replaced {len(edits)} block(s) in {shown}.")],
                details=EditToolDetails(
                    diff=edit_diff.diff, patch=edit_diff.patch, first_changed_line=edit_diff.first_changed_line
                ),
            )

        # Queued on every place the path may name: the lookup runs inside, so an edit and a later write of
        # one file never swap, and other files' mutations don't wait for it.
        return with_file_mutation_queues([candidate.absolute_path for candidate in candidates], run)

    return ToolDefinition(
        name="edit",
        label="edit",
        description=(
            "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, "
            "non-overlapping region of the original file. If two changes affect the same block or nearby "
            "lines, merge them into one edit instead of emitting overlapping edits. Do not include large "
            "unchanged regions just to connect distant changes."
        ),
        prompt_snippet=EDIT_TOOL_SYSTEM_PROMPT_CONTRIBUTION["snippet"],
        prompt_guidelines=list(EDIT_TOOL_SYSTEM_PROMPT_CONTRIBUTION["guidelines"]),
        parameters=EDIT_SCHEMA,
        constrained_sampling=JsonSchemaConstrainedSampling(strict="prefer"),
        render_shell="self",
        render_call=edit_renderers.render_call,
        render_result=edit_renderers.render_result,
        prepare_arguments=prepare_edit_arguments,
        execute=execute,
    )


def create_edit_tool(cwd: str, **options) -> WrappedDefinitionTool:
    return wrap_tool_definition(create_edit_tool_definition(cwd, **options))
