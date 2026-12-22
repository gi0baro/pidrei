"""Mirror of pi coding-agent src/core/session-manager.ts.

Session entries are plain camelCase dicts (pi's open JSON objects): unknown
entry types and extension fields survive load/append/save untouched. The
`message` value inside message entries (and the `usage` value on compaction/
branch_summary entries) is decoded into pidrei dataclasses in memory and
serialized back through the pidrei_agent wire codec on write, so files stay
pi-shaped byte for byte.

Locking is two-level, and the split matters:

* `_io_lock` (`tonio.sync.Lock`, async, FIFO) is held across the whole
  append unit — allocate the entry, mutate the index, write the file. pi's
  `appendFileSync` means "durable before the next statement runs", and that
  behaviour is preserved: appends are `await`ed, never queued, so the entry is
  on disk when the call returns and a write error reaches the caller exactly as
  pi's un-caught `_persist` does. FIFO ordering is what keeps `parentId`/
  `_leaf_id` — the transcript's structure — in caller order.
* `_lock` (`threading.RLock`) guards in-memory state only and is **never held
  across an await**. Every getter uses it and stays synchronous; putting them
  behind `_io_lock` would make a read wait on someone else's disk write. It
  stays an *R*Lock because several getters legitimately nest
  (`get_session_name` -> `get_entries`), which `tonio.sync.Lock` cannot do —
  re-acquiring it parks the task on its own event forever.

Construction's I/O (`_start_blocking`, `_set_session_file_blocking`, `new_session`)
runs pool-side in the one `spawn_blocking` of `await SessionManager(...)`,
holds the only reference to the object, and therefore keeps plain synchronous
I/O. The async discovery helpers
(`list`, `list_all`) run their blocking scans via `tonio.spawn_blocking` with
pi's 10-way concurrency bound.
"""

import codecs
import dataclasses
import functools
import json
import math
import os
import re
import threading
import uuid as uuid_module
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import tonio.colored as tonio
from tonio.colored import fs, sync as tonio_sync

from pidrei_ai.types import TextContent
from pidrei_ai.utils.transcript import get_current_system_message
from pidrei_ai.utils.uuid import uuidv7
from pidrei_utils import clock
from pidrei_utils.cancel import CancelToken

from ..config import APP_NAME, get_agent_dir as get_default_agent_dir, get_sessions_dir
from ..utils.paths import normalize_path, paths_equal, resolve_path
from .message_wire import (
    parse_content_block,
    parse_message,
    parse_usage,
    serialize_content,
    serialize_message,
    serialize_usage,
    to_wire_value,
)
from .messages import (
    create_branch_summary_message,
    create_compaction_summary_message,
    create_custom_message,
)


CURRENT_SESSION_VERSION = 3

_SESSION_READ_BUFFER_SIZE = 1024 * 1024
# Bound synchronous header discovery while allowing large cwd and custom metadata fields.
_MAX_SESSION_HEADER_SCAN_BYTES = 1024 * 1024
_SESSION_HEADER_READ_BUFFER_SIZE = 4096

_MAX_CONCURRENT_SESSION_INFO_LOADS = 10
_MAX_CONCURRENT_SESSION_DISCOVERY_LOADS = 64
_CURRENT_SESSION_LIST_PUBLISH_INTERVAL = 10
_ALL_SESSION_LIST_PUBLISH_INTERVAL = 100

# leaf_id sentinel: `...` = "use current leaf / last entry", None = pi's explicit null.
_UNSET = ...


@dataclass(slots=True)
class SessionContextModel:
    provider: str
    model_id: str


@dataclass(slots=True)
class SessionContext:
    messages: list[Any]
    thinking_level: str
    model: SessionContextModel | None


@dataclass(slots=True)
class ProjectedSessionEntry:
    # Raw append-only entry that owns this projected contribution.
    source_entry: dict[str, Any]
    # Model-visible messages after context edits. Empty for state-only entries and omissions.
    messages: list[Any]


@dataclass(slots=True)
class SessionProjection:
    entries: list[ProjectedSessionEntry]
    messages: list[Any]
    thinking_level: str
    model: SessionContextModel | None


@dataclass(slots=True)
class SessionTreeNode:
    """Tree node for get_tree() - defensive copy of session structure."""

    entry: dict[str, Any]
    children: list[SessionTreeNode]
    # Resolved label for this entry, if any.
    label: str | None = None
    # Timestamp of the latest label change for this entry, if any.
    label_timestamp: str | None = None


@dataclass(slots=True)
class SessionInfo:
    path: str
    id: str
    # Working directory where the session was started. Empty string for old sessions.
    cwd: str
    created: datetime
    modified: datetime
    message_count: int
    first_message: str
    all_messages_text: str
    # User-defined display name from session_info entries.
    name: str | None = None
    # Path to the parent session (if this session was forked).
    parent_session_path: str | None = None


class SessionHeaderScanLimitError(Exception):
    def __init__(self, file_path: str):
        super().__init__(f"Session header exceeds {_MAX_SESSION_HEADER_SCAN_BYTES}-byte scan limit: {file_path}")
        self.name = "SessionHeaderScanLimitError"


def _iso_to_epoch_ms(timestamp: Any) -> float:
    if not isinstance(timestamp, str):
        return float("nan")
    try:
        return datetime.fromisoformat(timestamp).timestamp() * 1000
    except ValueError:
        return float("nan")


def _json_fallback(value: Any) -> Any:
    # pi's JSON.stringify serializes any object's own fields; a port-side
    # dataclass that slipped past the wire converters gets the same treatment
    # instead of interrupting the session mid-write. Anything else still
    # raises like plain json.dumps.
    converted = to_wire_value(value)
    if converted is value:
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
    return converted


def _dump_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=_json_fallback)


def _create_session_id() -> str:
    return uuidv7()


def assert_valid_session_id(session_id: str) -> None:

    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", session_id or ""):
        raise Exception(
            "Session id must be non-empty, contain only alphanumeric characters, '-', '_', and '.', "
            "and start and end with an alphanumeric character"
        )


def _generate_id(existing) -> str:
    """Generate a unique short ID (8 hex chars, collision-checked)."""
    for _ in range(100):
        new_id = str(uuid_module.uuid4())[:8]
        if new_id not in existing:
            return new_id
    # Fallback to full UUID if somehow we have collisions
    return str(uuid_module.uuid4())


# ---------------------------------------------------------------------------
# Wire <-> in-memory entry conversion
# ---------------------------------------------------------------------------


def _decode_entry(entry: dict[str, Any]) -> dict[str, Any]:
    if entry.get("type") == "message" and isinstance(entry.get("message"), dict):
        entry["message"] = parse_message(entry["message"])
    elif entry.get("type") in ("compaction", "branch_summary", "usage"):
        if isinstance(entry.get("usage"), dict):
            entry["usage"] = parse_usage(entry["usage"])
        if isinstance(entry.get("systemMessage"), dict):
            entry["systemMessage"] = parse_message(entry["systemMessage"])
    elif entry.get("type") == "context_edit":
        replacement = entry.get("replacement")
        if isinstance(replacement, dict) and isinstance(replacement.get("content"), list):
            entry["replacement"] = {"content": [parse_content_block(block) for block in replacement["content"]]}
    return entry


def _entry_to_wire(entry: dict[str, Any]) -> dict[str, Any]:
    """Wire conversion for the live-append entry dicts.

    Extension-provided fields (`data`, `details`, custom-message `content`)
    are `Any` and may arrive as port-side dataclasses; pi's equivalents are
    plain JS objects that JSON.stringify serializes field-by-field, so they
    get the same treatment here instead of crashing `json.dumps`.
    """
    entry_type = entry.get("type")
    if entry_type == "message" and entry.get("message") is not None and not isinstance(entry["message"], dict):
        wire = dict(entry)
        wire["message"] = serialize_message(entry["message"])
        return wire
    if entry_type in ("compaction", "branch_summary"):
        wire = dict(entry)
        if entry.get("usage") is not None:
            wire["usage"] = serialize_usage(entry["usage"])
        if entry.get("details") is not None:
            wire["details"] = to_wire_value(entry["details"])
        if entry.get("systemMessage") is not None:
            wire["systemMessage"] = serialize_message(entry["systemMessage"])
        return wire
    if entry_type == "usage":
        wire = dict(entry)
        wire["usage"] = serialize_usage(entry["usage"])
        return wire
    if entry_type == "custom" and entry.get("data") is not None:
        wire = dict(entry)
        wire["data"] = to_wire_value(entry["data"])
        return wire
    if entry_type == "custom_message":
        wire = dict(entry)
        if entry.get("content") is not None:
            wire["content"] = serialize_content(entry["content"])
        if entry.get("details") is not None:
            wire["details"] = to_wire_value(entry["details"])
        return wire
    if entry_type == "context_edit" and entry.get("replacement") is not None:
        wire = dict(entry)
        wire["replacement"] = {"content": serialize_content(entry["replacement"]["content"])}
        return wire
    return entry


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------


def _migrate_v1_to_v2(entries: list[dict[str, Any]]) -> None:
    """Migrate v1 -> v2: add id/parentId tree structure. Mutates in place."""
    ids: set[str] = set()
    prev_id: str | None = None

    for entry in entries:
        if entry.get("type") == "session":
            entry["version"] = 2
            continue

        entry["id"] = _generate_id(ids)
        ids.add(entry["id"])
        entry["parentId"] = prev_id
        prev_id = entry["id"]

        # Convert firstKeptEntryIndex to firstKeptEntryId for compaction
        if entry.get("type") == "compaction" and isinstance(entry.get("firstKeptEntryIndex"), int):
            index = entry["firstKeptEntryIndex"]
            target_entry = entries[index] if 0 <= index < len(entries) else None
            if target_entry and target_entry.get("type") != "session":
                entry["firstKeptEntryId"] = target_entry["id"]
            del entry["firstKeptEntryIndex"]


def _migrate_v2_to_v3(entries: list[dict[str, Any]]) -> None:
    """Migrate v2 -> v3: rename hookMessage role to custom. Mutates in place."""
    for entry in entries:
        if entry.get("type") == "session":
            entry["version"] = 3
            continue

        if entry.get("type") == "message":
            message = entry.get("message")
            if isinstance(message, dict) and message.get("role") == "hookMessage":
                message["role"] = "custom"


def _migrate_to_current_version(entries: list[dict[str, Any]]) -> bool:
    """Run all necessary migrations to bring entries to current version.
    Mutates entries in place. Returns True if any migration was applied."""
    header = next((entry for entry in entries if entry.get("type") == "session"), None)
    version = header.get("version") if header and header.get("version") is not None else 1

    if version >= CURRENT_SESSION_VERSION:
        return False

    if version < 2:
        _migrate_v1_to_v2(entries)
    if version < 3:
        _migrate_v2_to_v3(entries)

    return True


def migrate_session_entries(entries: list[dict[str, Any]]) -> None:
    """Exported for testing. Operates on raw wire dicts."""
    _migrate_to_current_version(entries)


def parse_session_entries(content: str) -> list[dict[str, Any]]:
    """Exported for compaction tests. Returns decoded entries."""
    entries: list[dict[str, Any]] = []
    for line in content.strip().split("\n"):
        entry = _parse_session_entry_line(line)
        if entry is not None:
            entries.append(_decode_entry(entry))
    return entries


def _parse_session_entry_line(line: str) -> dict[str, Any] | None:
    if not line.strip():
        return None
    try:
        parsed = json.loads(line)
    except Exception:
        # Skip malformed lines
        return None
    return parsed if isinstance(parsed, dict) else None


# ---------------------------------------------------------------------------
# Context building
# ---------------------------------------------------------------------------


def get_latest_compaction_entry(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    for entry in reversed(entries):
        if entry.get("type") == "compaction":
            return entry
    return None


def _build_entry_index(
    entries: list[dict[str, Any]], by_id: dict[str, dict[str, Any]] | None = None
) -> dict[str, dict[str, Any]]:
    if by_id is not None:
        return by_id
    return {entry["id"]: entry for entry in entries}


def _build_session_path(
    entries: list[dict[str, Any]],
    leaf_id: Any = _UNSET,
    by_id: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    index = _build_entry_index(entries, by_id)
    leaf: dict[str, Any] | None = None
    if leaf_id is None:
        return []
    if leaf_id is not _UNSET:
        leaf = index.get(leaf_id)
    if leaf is None:
        leaf = entries[-1] if entries else None
    if leaf is None:
        return []

    path: list[dict[str, Any]] = []
    current: dict[str, Any] | None = leaf
    while current is not None:
        path.append(current)
        parent_id = current.get("parentId")
        current = index.get(parent_id) if parent_id else None
    path.reverse()
    return path


def _get_session_context_settings(path: list[dict[str, Any]]) -> tuple[str, SessionContextModel | None]:
    thinking_level = "off"
    model: SessionContextModel | None = None

    for entry in path:
        if entry.get("type") == "thinking_level_change":
            thinking_level = entry.get("thinkingLevel")
        elif entry.get("type") == "model_change":
            model = SessionContextModel(provider=entry.get("provider"), model_id=entry.get("modelId"))
        elif entry.get("type") == "message" and getattr(entry.get("message"), "role", None) == "assistant":
            message = entry["message"]
            model = SessionContextModel(provider=message.provider, model_id=message.model)

    return thinking_level, model


def session_entry_to_context_messages(entry: dict[str, Any]) -> list[Any]:
    """Project one selected session entry into LLM/runtime messages.
    Plain custom entries are display/state entries and do not participate in context."""
    entry_type = entry.get("type")
    if entry_type == "message":
        message = entry.get("message")
        # Session files are parsed without validation; old versions, forks, or
        # hand-edited files can contain messages with null/missing content.
        if getattr(message, "role", None) == "system" and message.content is None:
            return [dataclasses.replace(message, content="")]
        if getattr(message, "role", None) in ("user", "assistant", "toolResult") and message.content is None:
            return [dataclasses.replace(message, content=[])]
        return [message]
    if entry_type == "custom_message":
        content = entry.get("content")
        return [
            create_custom_message(
                entry.get("customType"),
                content if content is not None else [],
                entry.get("display"),
                entry.get("details"),
                entry.get("timestamp"),
            )
        ]
    if entry_type == "branch_summary" and entry.get("summary"):
        return [create_branch_summary_message(entry["summary"], entry.get("fromId"), entry.get("timestamp"))]
    if entry_type == "compaction":
        summary = create_compaction_summary_message(
            entry.get("summary"), entry.get("tokensBefore"), entry.get("timestamp")
        )
        system_message = entry.get("systemMessage")
        return [system_message, summary] if system_message else [summary]
    return []


def build_context_entries(
    entries: list[dict[str, Any]],
    leaf_id: Any = _UNSET,
    by_id: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build the active, compaction-aware session entry list.

    This follows the current leaf path. If the path contains compaction entries,
    the latest compaction is represented by the compaction entry itself, followed
    by the kept entries starting at firstKeptEntryId and all entries after the
    compaction entry. Older summarized entries are omitted."""
    path = _build_session_path(entries, leaf_id, by_id)
    compaction: dict[str, Any] | None = None

    for entry in path:
        if entry.get("type") == "compaction":
            compaction = entry

    if compaction is None:
        return path

    compaction_idx = next((i for i, entry in enumerate(path) if entry.get("id") == compaction["id"]), -1)
    if compaction_idx < 0:
        return path

    context_entries: list[dict[str, Any]] = [compaction]
    found_first_kept = False
    for i in range(compaction_idx):
        entry = path[i]
        if entry.get("id") == compaction.get("firstKeptEntryId"):
            found_first_kept = True
        if found_first_kept and not (
            entry.get("type") == "message" and getattr(entry.get("message"), "role", None) == "system"
        ):
            context_entries.append(entry)
    context_entries.extend(path[compaction_idx + 1 :])
    return context_entries


def project_context_entry(entry: dict[str, Any], edit: dict[str, Any] | None) -> list[Any]:
    """Project one entry into model-visible messages, applying its latest context edit if any."""
    messages = session_entry_to_context_messages(entry)
    if edit is None:
        return messages
    replacement = edit.get("replacement")
    if replacement is None:
        return []

    projected: list[Any] = []
    for message in messages:
        role = getattr(message, "role", None)
        if role not in ("user", "assistant", "toolResult", "custom"):
            projected.append(message)
            continue
        content = replacement["content"]
        if role in ("assistant", "toolResult") and isinstance(content, str):
            content = [TextContent(text=content)]
        projected.append(dataclasses.replace(message, content=content))
    return projected


def build_session_projection(
    entries: list[dict[str, Any]],
    leaf_id: Any = _UNSET,
    by_id: dict[str, dict[str, Any]] | None = None,
) -> SessionProjection:
    """Build provenance-preserving, compaction-aware model context."""
    path = _build_session_path(entries, leaf_id, by_id)
    thinking_level, model = _get_session_context_settings(path)
    context_entries = build_context_entries(entries, leaf_id, by_id)
    edits: dict[str, dict[str, Any]] = {}
    for entry in context_entries:
        if entry.get("type") == "context_edit":
            edits[entry["targetId"]] = entry
    projected_entries = [
        ProjectedSessionEntry(
            source_entry=source_entry,
            # build_context_entries() may retain an older compaction entry because its
            # raw ID lies inside the newest retained range. Only the newest compaction
            # at index zero contributes a checkpoint and summary.
            messages=(
                []
                if source_entry.get("type") == "compaction" and index > 0
                else project_context_entry(source_entry, edits.get(source_entry.get("id")))
            ),
        )
        for index, source_entry in enumerate(context_entries)
    ]
    return SessionProjection(
        entries=projected_entries,
        messages=[message for entry in projected_entries for message in entry.messages],
        thinking_level=thinking_level,
        model=model,
    )


def build_session_context(
    entries: list[dict[str, Any]],
    leaf_id: Any = _UNSET,
    by_id: dict[str, dict[str, Any]] | None = None,
) -> SessionContext:
    """Build the finalized model context from the canonical session projection."""
    projection = build_session_projection(entries, leaf_id, by_id)
    return SessionContext(
        messages=projection.messages, thinking_level=projection.thinking_level, model=projection.model
    )


# ---------------------------------------------------------------------------
# Session directory / discovery
# ---------------------------------------------------------------------------


def _get_default_session_dir_path(cwd: str, agent_dir: str | None = None) -> str:
    """Compute the default session directory for a cwd.
    Encodes cwd into a safe directory name under ~/.pidrei/agent/sessions/."""

    resolved_cwd = resolve_path(cwd)
    resolved_agent_dir = resolve_path(agent_dir if agent_dir is not None else get_default_agent_dir())
    safe_path = "--" + re.sub(r"[/\\:]", "-", re.sub(r"^[/\\]", "", resolved_cwd)) + "--"
    return os.path.join(resolved_agent_dir, "sessions", safe_path)


def get_default_session_dir_blocking(cwd: str, agent_dir: str | None = None) -> str:
    session_dir = _get_default_session_dir_path(cwd, agent_dir)
    if not os.path.exists(session_dir):
        os.makedirs(session_dir, exist_ok=True)
    return session_dir


def _write_session_bytes_blocking(path: str, mode: str, payload: str) -> None:
    """One open+write, run on the blocking pool.

    `mode` carries pi's exclusive-create semantics: `"x"` for the first flush
    (EEXIST must surface, it means two writers raced for the same session file),
    `"a"` to append, `"w"` to rewrite. The first write and a rewrite create
    the session directory.
    """
    if mode != "a":
        os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, mode, encoding="utf-8", newline="") as handle:
        handle.write(payload)


def _completes_when_cancelled[**P, T](
    transaction: Callable[P, Coroutine[Any, Any, T]],
) -> Callable[P, Coroutine[Any, Any, T]]:
    """Run an `_io_lock` transaction (an append, a branched-session write) as
    a spawned coroutine, and wait for it.

    A spawned coroutine is not cancelled with its caller, so a cancelled
    caller only stops waiting: the transaction still finishes. Its write
    lands or fails, memory keeps or rolls back the entry to match, and
    `_io_lock` is released only then. Cancelling the write instead would
    leave the outcome unknown: the pool job may already have written the
    entry, or created the file and written nothing.
    """

    @functools.wraps(transaction)
    async def run(*args: P.args, **kwargs: P.kwargs) -> T:
        operation = transaction(*args, **kwargs)

        async def settle() -> tuple[bool, Any]:
            try:
                return False, await operation
            except Exception as error:
                # Returned, not raised: once the caller is cancelled nobody
                # awaits the handle, and a raise would go unretrieved.
                return True, error

        failed, outcome = await tonio.spawn(settle())
        if failed:
            raise outcome
        return outcome

    return run


def _load_wire_entries_from_file_blocking(file_path: str) -> list[dict[str, Any]]:
    resolved_file_path = normalize_path(file_path)
    if not os.path.exists(resolved_file_path):
        return []

    # Chunked read with an incremental decoder: session files can be far larger
    # than what should ever be materialized as a single string (pi streams with
    # a 1 MiB buffer for the same reason).
    entries: list[dict[str, Any]] = []
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    # The unterminated line, in pieces, joined once when its newline arrives.
    line_chunks: list[str] = []
    with open(resolved_file_path, "rb") as handle:
        while True:
            data = handle.read(_SESSION_READ_BUFFER_SIZE)
            if not data:
                break
            chunk = decoder.decode(data)
            # Only the new text is scanned, so a line longer than the read buffer is not rescanned per read.
            line_start = 0
            newline_index = chunk.find("\n", line_start)
            while newline_index != -1:
                line_chunks.append(chunk[line_start:newline_index])
                entry = _parse_session_entry_line("".join(line_chunks))
                if entry is not None:
                    entries.append(entry)
                line_chunks.clear()
                line_start = newline_index + 1
                newline_index = chunk.find("\n", line_start)
            line_chunks.append(chunk[line_start:])

    line_chunks.append(decoder.decode(b"", True))
    pending = "".join(line_chunks)
    final_entry = _parse_session_entry_line(pending)
    if final_entry is not None:
        entries.append(final_entry)

    # Validate session header before repairing the file.
    if not entries:
        return entries
    header = entries[0]
    if header.get("type") != "session" or not isinstance(header.get("id"), str):
        return []

    # Append a newline after loading a valid session so subsequent entries
    # cannot fuse with an unterminated tail.
    if pending:
        with open(resolved_file_path, "a", encoding="utf-8", newline="") as handle:
            handle.write("\n")
    return entries


def _parse_session_header_candidate(line: str) -> Any:
    """Inspect a physical line while searching for the first parsed session entry.
    Blank and malformed lines are skipped to match _load_wire_entries_from_file_blocking().
    Returns _UNSET to keep scanning, None for a parsed non-header entry, or the header."""
    if not line.strip():
        return _UNSET
    entry = _parse_session_entry_line(line)
    if entry is None:
        return _UNSET
    if entry.get("type") != "session" or not isinstance(entry.get("id"), str):
        return None
    return entry


def _read_session_header_blocking(file_path: str) -> dict[str, Any] | None:

    with open(file_path, "rb") as handle:
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        line_chunks: list[str] = []
        scanned_bytes = 0

        while scanned_bytes < _MAX_SESSION_HEADER_SCAN_BYTES:
            read_length = min(_SESSION_HEADER_READ_BUFFER_SIZE, _MAX_SESSION_HEADER_SCAN_BYTES - scanned_bytes)
            data = handle.read(read_length)
            if not data:
                line_chunks.append(decoder.decode(b"", True))
                candidate = _parse_session_header_candidate("".join(line_chunks))
                return candidate if candidate is not _UNSET else None
            scanned_bytes += len(data)

            chunk = decoder.decode(data)
            line_start = 0
            newline_index = chunk.find("\n", line_start)
            while newline_index != -1:
                line_chunks.append(chunk[line_start:newline_index])
                candidate = _parse_session_header_candidate("".join(line_chunks))
                if candidate is not _UNSET:
                    return candidate
                line_chunks.clear()
                line_start = newline_index + 1
                newline_index = chunk.find("\n", line_start)
            line_chunks.append(chunk[line_start:])

        # Probe for EOF so a final header without a newline is allowed when it ends
        # exactly at the scan limit. Any additional byte exceeds the bounded scan.
        if not handle.read(1):
            line_chunks.append(decoder.decode(b"", True))
            candidate = _parse_session_header_candidate("".join(line_chunks))
            return candidate if candidate is not _UNSET else None
        raise SessionHeaderScanLimitError(file_path)


def _read_session_header_for_discovery_blocking(file_path: str) -> dict[str, Any] | None:
    try:
        return _read_session_header_blocking(file_path)
    except Exception:
        # Discovery is best-effort: unreadable or oversized files are not sessions,
        # and one corrupt file must not prevent other sessions from being found.
        return None


def _get_session_header_cwd(header: dict[str, Any]) -> str | None:
    cwd = header.get("cwd")
    return cwd if isinstance(cwd, str) else None


def _session_cwd_matches(cwd: str | None, resolved_cwd: str) -> bool:
    return cwd is not None and cwd != "" and paths_equal(resolve_path(cwd), resolved_cwd)


def find_most_recent_session_blocking(session_dir: str, cwd: str | None = None) -> str | None:
    """Exported for testing."""
    resolved_session_dir = normalize_path(session_dir)
    resolved_cwd = resolve_path(cwd) if cwd else None
    try:
        files = [
            (path, os.stat(path).st_mtime)
            for path in (
                os.path.join(resolved_session_dir, name)
                for name in os.listdir(resolved_session_dir)
                if name.endswith(".jsonl")
            )
        ]
        files.sort(key=lambda item: item[1], reverse=True)

        # Newest first: only read headers until the first match.
        for path, _mtime in files:
            header = _read_session_header_for_discovery_blocking(path)
            if header is not None and (
                not resolved_cwd or _session_cwd_matches(_get_session_header_cwd(header), resolved_cwd)
            ):
                return path
        return None
    except Exception:
        # Directory access and stat races make recent-session discovery unavailable.
        return None


# ---------------------------------------------------------------------------
# Session info scanning (raw wire dicts; used by list()/list_all())
# ---------------------------------------------------------------------------


def _extract_text_content_from_wire(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def _get_message_activity_time(entry: dict[str, Any]) -> float | None:
    message = entry.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("role"), str) or "content" not in message:
        return None
    if message.get("role") not in ("user", "assistant"):
        return None

    msg_timestamp = message.get("timestamp")
    if isinstance(msg_timestamp, (int, float)) and not isinstance(msg_timestamp, bool):
        return float(msg_timestamp)

    parsed = _iso_to_epoch_ms(entry.get("timestamp"))
    return None if math.isnan(parsed) else parsed


def _build_session_info_blocking(
    file_path: str, cancel: CancelToken | None = None, stat_result: os.stat_result | None = None
) -> SessionInfo | None:
    """Blocking; run on the pool. A cancelled `cancel` stops the read at the next
    line and yields None (pi aborts the read stream); the caller raises."""
    try:
        if stat_result is None:
            stat_result = os.stat(file_path)
        header: dict[str, Any] | None = None
        message_count = 0
        first_message = ""
        all_messages: list[str] = []
        name: str | None = None
        last_activity_time: float | None = None

        with open(file_path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if cancel is not None and cancel.cancelled:
                    return None
                entry = _parse_session_entry_line(line.rstrip("\n").rstrip("\r"))
                if entry is None:
                    continue

                if header is None:
                    if entry.get("type") != "session":
                        return None
                    header = entry
                    continue

                # Extract session name (use latest, including explicit clears)
                if entry.get("type") == "session_info":
                    raw_name = entry.get("name")
                    name = (raw_name.strip() if isinstance(raw_name, str) else "") or None

                if entry.get("type") != "message":
                    continue
                message_count += 1

                activity_time = _get_message_activity_time(entry)
                if activity_time is not None:
                    last_activity_time = max(last_activity_time if last_activity_time is not None else 0, activity_time)

                message = entry.get("message")
                if not isinstance(message, dict) or "content" not in message:
                    continue
                if message.get("role") not in ("user", "assistant"):
                    continue

                text_content = _extract_text_content_from_wire(message.get("content"))
                if not text_content:
                    continue

                all_messages.append(text_content)
                if not first_message and message.get("role") == "user":
                    first_message = text_content

        if header is None:
            return None

        cwd = header.get("cwd") if isinstance(header.get("cwd"), str) else ""
        parent_session_path = header.get("parentSession")
        header_time = _iso_to_epoch_ms(header.get("timestamp"))
        if last_activity_time is not None and last_activity_time > 0:
            modified = datetime.fromtimestamp(last_activity_time / 1000, tz=UTC)
        elif not math.isnan(header_time):
            modified = datetime.fromtimestamp(header_time / 1000, tz=UTC)
        else:
            modified = datetime.fromtimestamp(stat_result.st_mtime, tz=UTC)

        created_time = _iso_to_epoch_ms(header.get("timestamp"))
        created = (
            datetime.fromtimestamp(created_time / 1000, tz=UTC)
            if not math.isnan(created_time)
            else datetime.fromtimestamp(0, tz=UTC)
        )

        return SessionInfo(
            path=file_path,
            id=header.get("id"),
            cwd=cwd,
            name=name,
            parent_session_path=parent_session_path,
            created=created,
            modified=modified,
            message_count=message_count,
            first_message=first_message or "(no messages)",
            all_messages_text=" ".join(all_messages),
        )
    except Exception:
        return None


# `(loaded, total, partial_sessions)`: `partial_sessions` holds the sessions
# loaded so far, sorted by activity, on periodic updates and None otherwise.
type SessionListProgress = Callable[[int, int, list[SessionInfo] | None], None]


@dataclass(slots=True)
class _SessionFileCandidate:
    path: str
    stat_result: os.stat_result | None = None


async def _map_with_concurrency[T, R](
    items: list[T], limit: int, fn: Callable[[T, int], Awaitable[R]], cancel: CancelToken | None = None
) -> list[R]:
    """`fn` over `items` with at most `limit` in flight. `fn` must not raise:
    a cancelled `cancel` stops workers from taking new items and raises once
    they have drained (pi's workers throw from `throwIfAborted`)."""
    results: list[Any] = [None] * len(items)
    next_index = 0
    guard = threading.Lock()

    async def worker() -> None:
        nonlocal next_index
        while cancel is None or not cancel.cancelled:
            with guard:
                index = next_index
                next_index += 1
            if index >= len(items):
                return
            results[index] = await fn(items[index], index)

    worker_count = min(limit, len(items))
    if worker_count > 0:
        await tonio.spawn(*(worker() for _ in range(worker_count)))
    if cancel is not None:
        cancel.raise_if_cancelled()
    return results


def _sort_session_infos(sessions: list[SessionInfo]) -> list[SessionInfo]:
    sessions.sort(key=lambda session: session.modified, reverse=True)
    return sessions


def _build_session_infos_with_concurrency(
    files: list[_SessionFileCandidate],
    on_loaded: Callable[[SessionInfo | None, int], None],
    cancel: CancelToken | None = None,
) -> Awaitable[list[SessionInfo | None]]:
    async def load(file: _SessionFileCandidate, index: int) -> SessionInfo | None:
        try:
            info = await tonio.spawn_blocking(_build_session_info_blocking, file.path, cancel, file.stat_result)
        except Exception:
            info = None
        on_loaded(info, index)
        return info

    return _map_with_concurrency(files, _MAX_CONCURRENT_SESSION_INFO_LOADS, load, cancel)


async def _list_sessions_from_dir(
    directory: str,
    on_progress: SessionListProgress | None = None,
    cancel: CancelToken | None = None,
) -> list[SessionInfo]:
    if cancel is not None:
        cancel.raise_if_cancelled()
    if not await fs.Path(directory).exists():
        return []

    try:
        names = sorted(
            (name for name in await tonio.spawn_blocking(os.listdir, directory) if name.endswith(".jsonl")),
            reverse=True,
        )
        files = [_SessionFileCandidate(os.path.join(directory, name)) for name in names]
        total = len(files)
        partial_sessions: list[SessionInfo] = []
        loaded = 0
        guard = threading.Lock()

        def on_loaded(info: SessionInfo | None, _index: int) -> None:
            nonlocal loaded
            # Workers finish on parallel threads; reporting under the guard keeps
            # progress (and each partial snapshot) in load order.
            with guard:
                loaded += 1
                if info is not None:
                    partial_sessions.append(info)
                publish_partial = loaded == 1 or loaded % _CURRENT_SESSION_LIST_PUBLISH_INTERVAL == 0 or loaded == total
                if on_progress is not None:
                    on_progress(loaded, total, _sort_session_infos([*partial_sessions]) if publish_partial else None)

        results = await _build_session_infos_with_concurrency(files, on_loaded, cancel)
        return [info for info in results if info is not None]
    except Exception:
        if cancel is not None:
            cancel.raise_if_cancelled()
        return []


# ---------------------------------------------------------------------------
# SessionManager
# ---------------------------------------------------------------------------


class SessionManager:
    """Manages conversation sessions as append-only trees stored in JSONL files.

    Each session entry has an id and parentId forming a tree structure. The
    "leaf" pointer tracks the current position. Appending creates a child of the
    current leaf. Branching moves the leaf to an earlier entry, allowing new
    branches without modifying history.

    Use build_session_context() to get the resolved message list for the LLM,
    which handles compaction summaries and follows the path from root to leaf.

    `await SessionManager(cwd, session_dir)` starts a new persisted session;
    `await SessionManager(cwd, session_dir, session_file=path)` opens a session
    file (`cwd` defaults to the file header's). `session_dir` is the custom
    session directory for new sessions (`/new`, `/fork`, `/clone`); without one,
    the cwd's default directory under the agent dir, wherever an opened file is.
    The directory is created when the first session file is written. `options`
    applies to a new session. `__init__` does no I/O.
    """

    def __init__(
        self,
        cwd: str | None = None,
        session_dir: str | None = None,
        *,
        session_file: str | None = None,
        options: dict[str, Any] | None = None,
    ):
        if cwd is None and session_file is None:
            raise ValueError("a new session needs a cwd")
        self._start_args = (cwd, session_dir, session_file, options)
        self._lock = threading.RLock()
        self._io_lock = tonio_sync.Lock()
        self._session_id: str = ""
        self._session_file: str | None = None
        self._cwd = resolve_path(cwd) if cwd is not None else ""
        self._session_dir = ""
        self._custom_session_dir: str | None = None
        self._persist = True
        self._flushed = False
        self._file_entries: list[dict[str, Any]] = []
        # Bumped on every change to `_file_entries`; lets per-frame readers
        # (the footer's usage totals) key a cache without copying the list.
        self._entries_revision = 0
        # The last get_session_name() answer and what it covers: (entries list, length, name).
        # Under `_lock`, see get_session_name().
        self._session_name_cache: tuple[list[dict[str, Any]], int, str | None] | None = None
        self._by_id: dict[str, dict[str, Any]] = {}
        self._labels_by_id: dict[str, str] = {}
        self._label_timestamps_by_id: dict[str, str] = {}
        self._leaf_id: str | None = None

    def __await__(self):
        return self._start().__await__()

    async def _start(self) -> SessionManager:
        await tonio.spawn_blocking(self._start_blocking)
        return self

    def _start_blocking(self) -> None:
        """Construction's I/O, in one pool hop. Only this reference exists yet,
        so it keeps plain synchronous I/O and needs no lock."""
        cwd, session_dir, session_file, options = self._start_args
        if session_file is not None:
            session_file = resolve_path(session_file)
            preloaded_file_entries: list[dict[str, Any]] | None = None
            if cwd is None and os.path.exists(session_file):
                header: dict[str, Any] | None
                try:
                    header = _read_session_header_blocking(session_file)
                except SessionHeaderScanLimitError:
                    # The bounded scan is only a discovery optimization. A full load remains
                    # authoritative for legacy files with very large headers or prefixes.
                    preloaded_file_entries = _load_wire_entries_from_file_blocking(session_file)
                    first_entry = preloaded_file_entries[0] if preloaded_file_entries else None
                    header = first_entry if first_entry and first_entry.get("type") == "session" else None
                if header is not None:
                    cwd = _get_session_header_cwd(header)
            if cwd is None:
                cwd = os.getcwd()
            self._cwd = resolve_path(cwd)
        default_session_dir = _get_default_session_dir_path(self._cwd)
        # The cwd's own default directory counts as default storage, as in list() and continue_recent().
        self._custom_session_dir = (
            normalize_path(session_dir) if session_dir and not paths_equal(session_dir, default_session_dir) else None
        )
        # Created when the first session file is written.
        self._session_dir = self._custom_session_dir if self._custom_session_dir is not None else default_session_dir

        if session_file is None:
            self.new_session(options)
        else:
            self._set_session_file_blocking(session_file, preloaded_file_entries)

    # -- session file handling -------------------------------------------------

    def _set_session_file_blocking(
        self, session_file: str, preloaded_file_entries: list[dict[str, Any]] | None = None
    ) -> None:
        self._session_file = resolve_path(session_file)
        if os.path.exists(self._session_file):
            wire_entries = (
                preloaded_file_entries
                if preloaded_file_entries is not None
                else _load_wire_entries_from_file_blocking(self._session_file)
            )

            # If file was empty, initialize it with a valid session header. If it was
            # non-empty but did not parse as a pi session, fail without modifying it.
            if not wire_entries:
                explicit_path = self._session_file
                if os.stat(explicit_path).st_size > 0:
                    raise Exception(f"Session file is not a valid {APP_NAME} session: {explicit_path}")
                self.new_session()
                self._session_file = explicit_path
                self._rewrite_file_blocking()
                self._flushed = True
                return

            if self._load_entries(wire_entries):
                self._rewrite_file_blocking()
            self._flushed = True
        else:
            explicit_path = self._session_file
            self.new_session()
            self._session_file = explicit_path  # preserve explicit path from --session flag

    def _load_entries(self, entries: list[dict[str, Any]], options: dict[str, Any] | None = None) -> bool:
        """Adopt entries held outside this manager (a file, or a store outside the filesystem).

        Wire-shaped entries are decoded on the way in; entries that already
        carry decoded messages pass through. Entries carrying a session header
        keep it (and are migrated against its version); without one, the
        header comes from `options` and the entries become its body,
        adopted as current-version.

        No I/O: returns whether the entries were migrated, so a persisted
        session's caller rewrites its file.
        """
        header = next((entry for entry in entries if entry.get("type") == "session"), None)
        migrated = False

        if header is not None:
            self._session_id = header.get("id") if header.get("id") else _create_session_id()
            migrated = _migrate_to_current_version(entries)
            self._file_entries = [
                entry if entry.get("type") == "session" else _decode_entry(dict(entry)) for entry in entries
            ]
            self._entries_revision += 1
        else:
            self.new_session(options)
            self._file_entries = [*self._file_entries, *(_decode_entry(dict(entry)) for entry in entries)]
            self._entries_revision += 1

        self._build_index()
        return migrated

    def new_session(self, options: dict[str, Any] | None = None) -> str | None:
        with self._lock:
            session_id = (options or {}).get("id")
            if session_id is not None:
                assert_valid_session_id(session_id)
            self._session_id = session_id if session_id is not None else _create_session_id()
            timestamp = clock.now_iso()
            header: dict[str, Any] = {
                "type": "session",
                "version": CURRENT_SESSION_VERSION,
                "id": self._session_id,
                "timestamp": timestamp,
                "cwd": self._cwd,
            }
            parent_session = (options or {}).get("parentSession")
            if parent_session is not None:
                header["parentSession"] = parent_session
            self._file_entries = [header]
            self._entries_revision += 1
            self._by_id.clear()
            self._labels_by_id.clear()
            self._label_timestamps_by_id.clear()
            self._leaf_id = None
            self._flushed = False

            if self._persist:
                file_timestamp = timestamp.replace(":", "-").replace(".", "-")
                self._session_file = os.path.join(self.get_session_dir(), f"{file_timestamp}_{self._session_id}.jsonl")
            return self._session_file

    def _build_index(self) -> None:
        self._by_id.clear()
        self._labels_by_id.clear()
        self._label_timestamps_by_id.clear()
        self._leaf_id = None
        for entry in self._file_entries:
            if entry.get("type") == "session":
                continue
            self._by_id[entry["id"]] = entry
            self._leaf_id = entry["id"]
            if entry.get("type") == "label":
                if entry.get("label"):
                    self._labels_by_id[entry["targetId"]] = entry["label"]
                    self._label_timestamps_by_id[entry["targetId"]] = entry["timestamp"]
                else:
                    self._labels_by_id.pop(entry["targetId"], None)
                    self._label_timestamps_by_id.pop(entry["targetId"], None)

    def _rewrite_file_blocking(self) -> None:
        """Synchronous whole-file rewrite, for construction paths only.

        Its one caller, `_set_session_file_blocking`, runs in construction's
        pool hop. The runtime-side rewrite lives in
        `_create_branched_session_locked`, which awaits its write.
        """
        if not self._persist or not self._session_file:
            return
        os.makedirs(os.path.dirname(self._session_file), exist_ok=True)
        with open(self._session_file, "w", encoding="utf-8", newline="") as handle:
            handle.writelines(_dump_json(_entry_to_wire(entry)) + "\n" for entry in self._file_entries)

    def is_persisted(self) -> bool:
        return self._persist

    def get_cwd(self) -> str:
        return self._cwd

    def get_session_dir(self) -> str:
        """Directory where /new, /fork and /clone create session files: the custom directory or the cwd's default."""
        return self._session_dir

    def get_custom_session_dir(self) -> str | None:
        """The custom session directory (--session-dir, env or setting), or None when using the cwd's default."""
        return self._custom_session_dir

    def uses_default_session_dir(self) -> bool:
        """True when sessions use the cwd's default directory rather than a custom session directory."""
        return self._custom_session_dir is None

    def get_session_id(self) -> str:
        return self._session_id

    def get_session_file(self) -> str | None:
        return self._session_file

    def has_session_file(self) -> bool:
        """Whether the session file exists on disk, from this manager's own
        record: set when an existing file is opened and once the first write
        has landed, cleared for a new or forked session until then.
        pidrei-only: pi checks `fs.existsSync(sessionFile)`, which is
        filesystem I/O its callers here (the UI's session listener) cannot
        do."""
        with self._lock:
            return self._flushed

    def _has_conversation_locked(self) -> bool:
        """A new session file is created only once the session contains a user or
        assistant message. Setup entries alone (model, thinking level, system
        prompt) stay in memory so opening and closing pidrei without chatting
        leaves no file behind. Starting at the user message (not the first
        assistant reply) keeps the prompt on disk if the first turn never
        completes (#10000). Caller holds `_lock`.
        """
        return any(
            e.get("type") == "message" and getattr(e.get("message"), "role", None) in ("user", "assistant")
            for e in self._file_entries
        )

    def _plan_persist(self, entry: dict[str, Any]) -> tuple[str, str, str] | None:
        """Decide what bytes go where, reading in-memory state under `_lock`.

        Returns `(path, mode, payload)`, or None when this entry writes nothing.
        Serializing here rather than inside the pool call keeps the whole
        `_file_entries` read on the caller's side of the await. The caller holds
        `_io_lock` across the plan and its write, so two appends cannot both
        plan the exclusive create.
        """
        with self._lock:
            if not self._persist or not self._session_file:
                return None

            if not self._flushed:
                if not self._has_conversation_locked():
                    return None
                payload = "".join(_dump_json(_entry_to_wire(e)) + "\n" for e in self._file_entries)
                return self._session_file, "x", payload
            return self._session_file, "a", _dump_json(_entry_to_wire(entry)) + "\n"

    async def _persist_entry(self, entry: dict[str, Any]) -> None:
        plan = self._plan_persist(entry)
        if plan is None:
            return
        path, mode, payload = plan
        await tonio.spawn_blocking(_write_session_bytes_blocking, path, mode, payload)
        if mode == "x":
            # Only after the write lands, matching pi: `this.flushed = true`
            # follows the writeFileSync loop, so a failure leaves it false.
            with self._lock:
                self._flushed = True

    def _append_entry_locked(self, entry: dict[str, Any]) -> str | None:
        """In-memory half of an append; returns the leaf it replaced, for
        `_persist_appended`. Caller holds `_lock` and `_io_lock`."""
        previous_leaf_id = self._leaf_id
        self._file_entries.append(entry)
        self._entries_revision += 1
        self._by_id[entry["id"]] = entry
        self._leaf_id = entry["id"]
        return previous_leaf_id

    async def _persist_appended(
        self, entry: dict[str, Any], previous_leaf_id: str | None, restore: Callable[[], None] | None = None
    ) -> None:
        """Write the entry `_append_entry_locked` just added. Caller holds `_io_lock`.

        Keeps memory in line with the file: when the write fails, the entry
        is taken back out and the leaf moved back, in one `_lock` section,
        then the error propagates. The transaction runs to completion even
        when its caller is cancelled (`_completes_when_cancelled`), so a
        failure here is the write's own. An entry that was not written must not
        become the parent of later entries, or the file would hold entries
        pointing to a missing parent (pi #11460). `restore` undoes an
        append's other in-memory effects (a label's). A writer that only
        takes `_lock` (`new_session`, `branch`) may have replaced the entries
        or moved the leaf meanwhile: only what is still this append's is
        undone.
        """
        try:
            await self._persist_entry(entry)
        except BaseException:
            with self._lock:
                if self._file_entries and self._file_entries[-1] is entry and self._by_id.get(entry["id"]) is entry:
                    self._file_entries.pop()
                    self._entries_revision += 1
                    # A later append at the same length would otherwise look covered by the cached session
                    # name, which a reader may have computed over this entry while it was being written.
                    self._session_name_cache = None
                    del self._by_id[entry["id"]]
                    if self._leaf_id == entry["id"]:
                        self._leaf_id = previous_leaf_id
                    if restore is not None:
                        restore()
            raise

    def _new_entry_base(self, entry_type: str) -> dict[str, Any]:
        return {
            "type": entry_type,
            "id": _generate_id(self._by_id),
            "parentId": self._leaf_id,
            "timestamp": clock.now_iso(),
        }

    # -- appends -----------------------------------------------------------------

    @_completes_when_cancelled
    async def append_message(self, message: Any) -> str:
        """Append a message as child of current leaf, then advance leaf. Returns entry id.
        Does not allow writing CompactionSummaryMessage and BranchSummaryMessage directly:
        those are top-level entries appended via append_compaction()/branch_with_summary()."""
        async with self._io_lock:
            with self._lock:
                entry = self._new_entry_base("message")
                entry["message"] = message
                previous_leaf_id = self._append_entry_locked(entry)
            await self._persist_appended(entry, previous_leaf_id)
            return entry["id"]

    @_completes_when_cancelled
    async def append_thinking_level_change(self, thinking_level: str) -> str:
        async with self._io_lock:
            with self._lock:
                entry = self._new_entry_base("thinking_level_change")
                entry["thinkingLevel"] = thinking_level
                previous_leaf_id = self._append_entry_locked(entry)
            await self._persist_appended(entry, previous_leaf_id)
            return entry["id"]

    @_completes_when_cancelled
    async def append_model_change(self, provider: str, model_id: str) -> str:
        async with self._io_lock:
            with self._lock:
                entry = self._new_entry_base("model_change")
                entry["provider"] = provider
                entry["modelId"] = model_id
                previous_leaf_id = self._append_entry_locked(entry)
            await self._persist_appended(entry, previous_leaf_id)
            return entry["id"]

    @_completes_when_cancelled
    async def append_usage(
        self, kind: str, provider: str, model: str, usage: Any, note: str | None = None
    ) -> dict[str, Any]:
        """Append model-attributed usage that does not participate in LLM context
        (`kind` is an arbitrary category such as "cache_warm"). Returns the appended entry."""
        async with self._io_lock:
            with self._lock:
                entry = self._new_entry_base("usage")
                entry["kind"] = kind
                entry["provider"] = provider
                entry["model"] = model
                entry["usage"] = usage
                if note:
                    entry["note"] = note
                previous_leaf_id = self._append_entry_locked(entry)
            await self._persist_appended(entry, previous_leaf_id)
            return entry

    @_completes_when_cancelled
    async def append_compaction(
        self,
        summary: str,
        first_kept_entry_id: str | None,
        tokens_before: int,
        details: Any = None,
        from_hook: bool | None = None,
        usage: Any = None,
    ) -> str:
        """`first_kept_entry_id=None` retains nothing: the boundary points at the
        compaction entry itself."""
        async with self._io_lock:
            with self._lock:
                entry = self._new_entry_base("compaction")
                system_message = get_current_system_message(self.build_session_projection().messages)
                entry["summary"] = summary
                entry["firstKeptEntryId"] = first_kept_entry_id if first_kept_entry_id is not None else entry["id"]
                entry["tokensBefore"] = tokens_before
                if details is not None:
                    entry["details"] = details
                if usage is not None:
                    entry["usage"] = usage
                if from_hook is not None:
                    entry["fromHook"] = from_hook
                if system_message is not None:
                    # Complete prompt and tool state at this compaction boundary.
                    entry["systemMessage"] = dataclasses.replace(
                        system_message, timestamp=int(_iso_to_epoch_ms(entry["timestamp"]))
                    )
                previous_leaf_id = self._append_entry_locked(entry)
            await self._persist_appended(entry, previous_leaf_id)
            return entry["id"]

    @_completes_when_cancelled
    async def append_custom_entry(self, custom_type: str, data: Any = None) -> str:
        """Append a custom entry (for extensions) as child of current leaf."""
        async with self._io_lock:
            with self._lock:
                entry = self._new_entry_base("custom")
                entry["customType"] = custom_type
                if data is not None:
                    entry["data"] = data
                previous_leaf_id = self._append_entry_locked(entry)
            await self._persist_appended(entry, previous_leaf_id)
            return entry["id"]

    @_completes_when_cancelled
    async def append_session_info(self, name: str) -> str:
        """Append a session info entry (e.g., display name). Returns entry id."""
        async with self._io_lock:
            with self._lock:
                sanitized_name = re.sub(r"[\r\n]+", " ", name).strip()
                entry = self._new_entry_base("session_info")
                entry["name"] = sanitized_name
                previous_leaf_id = self._append_entry_locked(entry)
            await self._persist_appended(entry, previous_leaf_id)
            return entry["id"]

    def get_session_name(self) -> str | None:
        """Get the current session name from the latest session_info entry, if any."""
        with self._lock:
            # The footer calls this on every frame, and a session without a name has no session_info entry to
            # stop at, so a full walk ran over every entry. Entries change only by append, by pop after a failed
            # write, or by replacing the list, so the answer is kept with the list and length it covers and only
            # entries appended since are walked.
            entries = self._file_entries
            cached = self._session_name_cache
            start, name = 0, None
            if cached is not None and cached[0] is entries and cached[1] <= len(entries):
                _, start, name = cached
            # Walk in reverse: the latest session_info entry wins. Empty names explicitly clear the session title.
            for i in range(len(entries) - 1, start - 1, -1):
                entry = entries[i]
                if entry.get("type") == "session_info":
                    raw_name = entry.get("name")
                    name = (raw_name.strip() if isinstance(raw_name, str) else "") or None
                    break
            self._session_name_cache = (entries, len(entries), name)
            return name

    @_completes_when_cancelled
    async def append_custom_message_entry(
        self, custom_type: str, content: Any, display: bool, details: Any = None
    ) -> str:
        """Append a custom message entry (for extensions) that participates in LLM context."""
        async with self._io_lock:
            with self._lock:
                entry = self._new_entry_base("custom_message")
                entry["customType"] = custom_type
                entry["content"] = content
                entry["display"] = display
                if details is not None:
                    entry["details"] = details
                previous_leaf_id = self._append_entry_locked(entry)
            await self._persist_appended(entry, previous_leaf_id)
            return entry["id"]

    @_completes_when_cancelled
    async def append_context_edit(self, target_id: str, replacement: dict[str, Any] | None) -> str:
        """Append a branch-local edit to an earlier model-visible entry.

        `replacement` is None (omit the target from model context) or
        `{"content": str | list}` (replace only its content)."""
        if replacement is not None and (
            not isinstance(replacement, dict)
            or "content" not in replacement
            or not isinstance(replacement["content"], str | list)
        ):
            raise Exception("Context edit replacement must be null or contain string/array content")
        async with self._io_lock:
            with self._lock:
                target = self._by_id.get(target_id)
                if target is None:
                    raise Exception(f"Entry {target_id} not found")
                if not any(entry["id"] == target_id for entry in self.get_branch()):
                    raise Exception(f"Entry {target_id} is not on the active branch")
                target_role = (
                    getattr(target.get("message"), "role", None) if target.get("type") == "message" else "custom"
                )
                editable = target.get("type") == "custom_message" or (
                    target.get("type") == "message" and target_role in ("user", "assistant", "toolResult")
                )
                if not editable:
                    raise Exception(f"Entry {target_id} does not contribute editable model content")
                normalized_replacement = (
                    {"content": [TextContent(text=replacement["content"])]}
                    if replacement is not None
                    and target_role in ("assistant", "toolResult")
                    and isinstance(replacement["content"], str)
                    else replacement
                )
                entry = self._new_entry_base("context_edit")
                entry["targetId"] = target_id
                entry["replacement"] = normalized_replacement
                previous_leaf_id = self._append_entry_locked(entry)
            await self._persist_appended(entry, previous_leaf_id)
            return entry["id"]

    # -- tree traversal ----------------------------------------------------------

    def get_leaf_id(self) -> str | None:
        return self._leaf_id

    def get_leaf_entry(self) -> dict[str, Any] | None:
        with self._lock:
            return self._by_id.get(self._leaf_id) if self._leaf_id else None

    def get_entry(self, entry_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._by_id.get(entry_id)

    def get_children(self, parent_id: str) -> list[dict[str, Any]]:
        """Get all direct children of an entry."""
        with self._lock:
            return [entry for entry in self._by_id.values() if entry.get("parentId") == parent_id]

    def get_label(self, entry_id: str) -> str | None:
        """Get the label for an entry, if any."""
        with self._lock:
            return self._labels_by_id.get(entry_id)

    @_completes_when_cancelled
    async def append_label_change(self, target_id: str, label: str | None) -> str:
        """Set or clear a label on an entry. Labels are user-defined markers for
        bookmarking/navigation. Pass None or empty string to clear the label."""
        async with self._io_lock:
            with self._lock:
                if target_id not in self._by_id:
                    raise Exception(f"Entry {target_id} not found")
                entry = self._new_entry_base("label")
                entry["targetId"] = target_id
                if label is not None:
                    entry["label"] = label
                previous_leaf_id = self._append_entry_locked(entry)
                previous_label = self._labels_by_id.get(target_id)
                previous_label_timestamp = self._label_timestamps_by_id.get(target_id)
                if label:
                    self._labels_by_id[target_id] = label
                    self._label_timestamps_by_id[target_id] = entry["timestamp"]
                else:
                    self._labels_by_id.pop(target_id, None)
                    self._label_timestamps_by_id.pop(target_id, None)

            def restore_label() -> None:
                # pi sets the label only after the append succeeds.
                if previous_label is None:
                    self._labels_by_id.pop(target_id, None)
                    self._label_timestamps_by_id.pop(target_id, None)
                else:
                    self._labels_by_id[target_id] = previous_label
                    self._label_timestamps_by_id[target_id] = previous_label_timestamp

            await self._persist_appended(entry, previous_leaf_id, restore_label)
            return entry["id"]

    def get_branch(self, from_id: str | None = None) -> list[dict[str, Any]]:
        """Walk from entry to root, returning all entries in path order.
        Includes all entry types (messages, compaction, model changes, etc.)."""
        with self._lock:
            path: list[dict[str, Any]] = []
            start_id = from_id if from_id is not None else self._leaf_id
            current = self._by_id.get(start_id) if start_id else None
            while current is not None:
                path.append(current)
                parent_id = current.get("parentId")
                current = self._by_id.get(parent_id) if parent_id else None
            path.reverse()
            return path

    def build_context_entries(self) -> list[dict[str, Any]]:
        """Build the active, compaction-aware entry list for context/rendering."""
        with self._lock:
            return build_context_entries(self.get_entries(), self._leaf_id, self._by_id)

    def build_session_projection(self) -> SessionProjection:
        """Build the canonical, provenance-preserving model context from the current leaf."""
        with self._lock:
            return build_session_projection(self.get_entries(), self._leaf_id, self._by_id)

    def build_session_context(self) -> SessionContext:
        """Build the session context (what gets sent to the LLM)."""
        projection = self.build_session_projection()
        return SessionContext(
            messages=projection.messages, thinking_level=projection.thinking_level, model=projection.model
        )

    def get_header(self) -> dict[str, Any] | None:
        with self._lock:
            return next((entry for entry in self._file_entries if entry.get("type") == "session"), None)

    def get_entries(self) -> list[dict[str, Any]]:
        """Get all session entries (excludes header). Returns a shallow copy."""
        with self._lock:
            return [entry for entry in self._file_entries if entry.get("type") != "session"]

    def get_entries_revision(self) -> int:
        """A counter that changes whenever `get_entries()` would return something different.

        Not in pi; for readers that run per frame and want to skip the copy.
        """
        return self._entries_revision

    def get_tree(self) -> list[SessionTreeNode]:
        """Get the session as a tree structure. A well-formed session has exactly one
        root (first entry with parentId null). Orphaned entries are also roots."""
        with self._lock:
            entries = self.get_entries()
            node_map: dict[str, SessionTreeNode] = {}
            roots: list[SessionTreeNode] = []

            for entry in entries:
                node_map[entry["id"]] = SessionTreeNode(
                    entry=entry,
                    children=[],
                    label=self._labels_by_id.get(entry["id"]),
                    label_timestamp=self._label_timestamps_by_id.get(entry["id"]),
                )

            for entry in entries:
                node = node_map[entry["id"]]
                parent_id = entry.get("parentId")
                if parent_id is None or parent_id == entry["id"]:
                    roots.append(node)
                else:
                    parent = node_map.get(parent_id)
                    if parent is not None:
                        parent.children.append(node)
                    else:
                        # Orphan - treat as root
                        roots.append(node)

            # Sort children by timestamp (oldest first, newest at bottom).
            # Iterative to avoid recursion limits on deep trees.
            stack = list(roots)
            while stack:
                node = stack.pop()
                node.children.sort(key=lambda child: _iso_to_epoch_ms(child.entry.get("timestamp")))
                stack.extend(node.children)

            return roots

    # -- branching ---------------------------------------------------------------

    def branch(self, branch_from_id: str) -> None:
        """Start a new branch from an earlier entry. Moves the leaf pointer only."""
        with self._lock:
            if branch_from_id not in self._by_id:
                raise Exception(f"Entry {branch_from_id} not found")
            self._leaf_id = branch_from_id

    def reset_leaf(self) -> None:
        """Reset the leaf pointer to null (before any entries)."""
        with self._lock:
            self._leaf_id = None

    @_completes_when_cancelled
    async def branch_with_summary(
        self,
        branch_from_id: str | None,
        summary: str,
        details: Any = None,
        from_hook: bool | None = None,
        usage: Any = None,
    ) -> str:
        """Start a new branch with a summary of the abandoned path."""
        async with self._io_lock:
            with self._lock:
                if branch_from_id is not None and branch_from_id not in self._by_id:
                    raise Exception(f"Entry {branch_from_id} not found")
                from_id = self._leaf_id if self._leaf_id is not None else "root"
                self._leaf_id = branch_from_id
                entry: dict[str, Any] = {
                    "type": "branch_summary",
                    "id": _generate_id(self._by_id),
                    "parentId": branch_from_id,
                    "timestamp": clock.now_iso(),
                    "fromId": from_id,
                    "summary": summary,
                }
                if details is not None:
                    entry["details"] = details
                if usage is not None:
                    entry["usage"] = usage
                if from_hook is not None:
                    entry["fromHook"] = from_hook
                previous_leaf_id = self._append_entry_locked(entry)
            await self._persist_appended(entry, previous_leaf_id)
            return entry["id"]

    @_completes_when_cancelled
    async def create_branched_session(self, leaf_id: str) -> str | None:
        """Create a new session file containing only the path from root to the given
        leaf. Returns the new session file path, or None if not persisting."""
        async with self._io_lock:
            return await self._create_branched_session_locked(leaf_id)

    async def _create_branched_session_locked(self, leaf_id: str) -> str | None:
        """Caller holds `_io_lock`. Splits at the write: everything up to the
        rewrite happens under `_lock`, which is released before the await."""
        with self._lock:
            previous_session_file = self._session_file
            path = self.get_branch(leaf_id)
            if not path:
                raise Exception(f"Entry {leaf_id} not found")

            # Filter out label entries from the path - recreated from the resolved map.
            # Because labels are real tree entries, later entries can be children of
            # labels; removing labels requires re-chaining the retained path.
            path_without_labels: list[dict[str, Any]] = []
            replacement_by_label_id: dict[str, str] = {}
            pending_label_ids: list[str] = []
            path_parent_id: str | None = None
            for entry in path:
                if entry.get("type") == "label":
                    pending_label_ids.append(entry["id"])
                    continue
                for label_id in pending_label_ids:
                    replacement_by_label_id[label_id] = entry["id"]
                pending_label_ids.clear()
                copied = dict(entry)
                copied["parentId"] = path_parent_id
                if entry.get("type") == "compaction":
                    # findCutPoint() can move a compaction boundary back to a
                    # context-invisible label; keep the boundary on the entry
                    # that replaces it.
                    copied["firstKeptEntryId"] = (
                        entry["id"]
                        if entry["firstKeptEntryId"] == entry["id"]
                        else replacement_by_label_id.get(entry["firstKeptEntryId"], entry["firstKeptEntryId"])
                    )
                path_without_labels.append(copied)
                path_parent_id = entry["id"]

            new_session_id = _create_session_id()
            timestamp = clock.now_iso()
            file_timestamp = timestamp.replace(":", "-").replace(".", "-")
            new_session_file = os.path.join(self.get_session_dir(), f"{file_timestamp}_{new_session_id}.jsonl")

            header: dict[str, Any] = {
                "type": "session",
                "version": CURRENT_SESSION_VERSION,
                "id": new_session_id,
                "timestamp": timestamp,
                "cwd": self._cwd,
            }
            if self._persist and previous_session_file is not None:
                header["parentSession"] = previous_session_file

            # Collect labels for entries in the path
            path_entry_ids = {entry["id"] for entry in path_without_labels}
            labels_to_write = [
                (target_id, label, self._label_timestamps_by_id[target_id])
                for target_id, label in self._labels_by_id.items()
                if target_id in path_entry_ids
            ]

            label_entries: list[dict[str, Any]] = []
            parent_id = path_without_labels[-1]["id"] if path_without_labels else None
            for target_id, label, label_timestamp in labels_to_write:
                label_entry: dict[str, Any] = {
                    "type": "label",
                    "id": _generate_id(path_entry_ids),
                    "parentId": parent_id,
                    "timestamp": label_timestamp,
                    "targetId": target_id,
                    "label": label,
                }
                path_entry_ids.add(label_entry["id"])
                label_entries.append(label_entry)
                parent_id = label_entry["id"]

            self._file_entries = [header, *path_without_labels, *label_entries]
            self._entries_revision += 1
            self._session_id = new_session_id
            if self._persist:
                self._session_file = new_session_file
            self._build_index()

            if not self._persist:
                # In-memory mode: replace current session with the path + labels
                return None

            # Use the same rule as _plan_persist(): write now if the branched path
            # already has a conversation, otherwise let _persist_entry() create the
            # file later.
            self._flushed = False
            if not self._has_conversation_locked():
                return new_session_file
            payload = "".join(_dump_json(_entry_to_wire(entry)) + "\n" for entry in self._file_entries)

        # `_lock` released: the write is awaited outside it, and `_flushed` only
        # goes true once the bytes land.
        await tonio.spawn_blocking(_write_session_bytes_blocking, new_session_file, "w", payload)
        with self._lock:
            self._flushed = True
        return new_session_file

    # -- construction operations -------------------------------------------------

    # A new or opened session is `await SessionManager(...)`; these pick or
    # write the session file first, then construct.

    @staticmethod
    async def continue_recent(cwd: str, session_dir: str | None = None) -> SessionManager:
        """Continue the most recent session, or create new if none."""

        def find_blocking() -> str | None:
            directory = normalize_path(session_dir) if session_dir else get_default_session_dir_blocking(cwd)
            filter_cwd = session_dir is not None and not paths_equal(directory, _get_default_session_dir_path(cwd))
            return find_most_recent_session_blocking(directory, cwd if filter_cwd else None)

        most_recent = await tonio.spawn_blocking(find_blocking)
        return await SessionManager(cwd, session_dir, session_file=most_recent)

    @staticmethod
    def in_memory(
        cwd: str | None = None,
        options: dict[str, Any] | None = None,
        entries: list[dict[str, Any]] | None = None,
    ) -> SessionManager:
        """Create an in-memory session (no file persistence), optionally from entries held outside the filesystem."""
        manager = SessionManager(cwd if cwd is not None else os.getcwd())
        manager._persist = False
        if entries:
            manager._load_entries(entries, options)
        else:
            manager.new_session(options)
        return manager

    @staticmethod
    async def fork_from(
        source_path: str,
        target_cwd: str,
        session_dir: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> SessionManager:
        """Fork a session from another project directory into the current project.
        Creates a new session in the target cwd with the full history from the source."""

        def fork_blocking() -> tuple[str, str]:
            resolved_source_path = resolve_path(source_path)
            resolved_target_cwd = resolve_path(target_cwd)
            source_entries = _load_wire_entries_from_file_blocking(resolved_source_path)
            if not source_entries:
                raise Exception(f"Cannot fork: source session file is empty or invalid: {resolved_source_path}")

            source_header = next((entry for entry in source_entries if entry.get("type") == "session"), None)
            if source_header is None:
                raise Exception(f"Cannot fork: source session has no header: {resolved_source_path}")

            directory = (
                normalize_path(session_dir) if session_dir else get_default_session_dir_blocking(resolved_target_cwd)
            )
            if not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)

            # Create new session file with new ID but forked content
            session_id = (options or {}).get("id")
            if session_id is not None:
                assert_valid_session_id(session_id)
            new_session_id = session_id if session_id is not None else _create_session_id()
            timestamp = clock.now_iso()
            file_timestamp = timestamp.replace(":", "-").replace(".", "-")
            new_session_file = os.path.join(directory, f"{file_timestamp}_{new_session_id}.jsonl")

            # Write new header pointing to source as parent, with updated cwd
            new_header = {
                "type": "session",
                "version": CURRENT_SESSION_VERSION,
                "id": new_session_id,
                "timestamp": timestamp,
                "cwd": resolved_target_cwd,
                "parentSession": resolved_source_path,
            }
            with open(new_session_file, "x", encoding="utf-8", newline="") as handle:
                handle.write(_dump_json(new_header) + "\n")
                # Copy all non-header entries from source
                for entry in source_entries:
                    if entry.get("type") != "session":
                        handle.write(_dump_json(entry) + "\n")
            return resolved_target_cwd, new_session_file

        resolved_target_cwd, new_session_file = await tonio.spawn_blocking(fork_blocking)
        return await SessionManager(resolved_target_cwd, session_dir, session_file=new_session_file)

    @staticmethod
    def find_by_id(cwd: str, session_id: str, session_dir: str | None = None) -> Awaitable[str | None]:
        """Find an exact session ID without loading transcript bodies.

        `session_dir` defaults to the per-cwd directory under the agent dir.
        pi's scan is synchronous; here it runs on the blocking pool, like the
        other static factories.
        """
        return tonio.spawn_blocking(SessionManager._find_by_id_blocking, cwd, session_id, session_dir)

    @staticmethod
    def _find_by_id_blocking(cwd: str, session_id: str, session_dir: str | None = None) -> str | None:
        directory = normalize_path(session_dir) if session_dir else get_default_session_dir_blocking(cwd)
        filter_cwd = session_dir is not None and not paths_equal(directory, _get_default_session_dir_path(cwd))
        resolved_cwd = resolve_path(cwd)

        try:
            for name in os.listdir(directory):
                if not name.endswith(".jsonl"):
                    continue
                path = os.path.join(directory, name)
                header = _read_session_header_for_discovery_blocking(path)
                if header is None or header.get("id") != session_id:
                    continue
                if filter_cwd and not _session_cwd_matches(_get_session_header_cwd(header), resolved_cwd):
                    continue
                return path
        except OSError:
            # Exact session discovery is best-effort, matching list().
            pass
        return None

    @staticmethod
    async def list(
        cwd: str,
        session_dir: str | None = None,
        on_progress: SessionListProgress | None = None,
        cancel: CancelToken | None = None,
    ) -> list[SessionInfo]:
        """List all sessions for a directory."""
        directory = (
            normalize_path(session_dir)
            if session_dir
            else await tonio.spawn_blocking(get_default_session_dir_blocking, cwd)
        )
        filter_cwd = session_dir is not None and not paths_equal(directory, _get_default_session_dir_path(cwd))
        resolved_cwd = resolve_path(cwd)

        def include_session(session: SessionInfo) -> bool:
            return not filter_cwd or _session_cwd_matches(session.cwd, resolved_cwd)

        progress: SessionListProgress | None = None
        if on_progress is not None:
            report = on_progress

            def progress(loaded: int, total: int, partial_sessions: list[SessionInfo] | None) -> None:
                report(
                    loaded,
                    total,
                    None if partial_sessions is None else [s for s in partial_sessions if include_session(s)],
                )

        sessions = [s for s in await _list_sessions_from_dir(directory, progress, cancel) if include_session(s)]
        return _sort_session_infos(sessions)

    @staticmethod
    async def list_all(
        session_dir: str | None = None,
        on_progress: SessionListProgress | None = None,
        cancel: CancelToken | None = None,
    ) -> list[SessionInfo]:
        """List all sessions across all project directories."""
        if cancel is not None:
            cancel.raise_if_cancelled()
        custom_session_dir = normalize_path(session_dir) if session_dir else None
        if custom_session_dir:
            return _sort_session_infos(await _list_sessions_from_dir(custom_session_dir, on_progress, cancel))

        sessions_dir = get_sessions_dir()

        try:
            if not await fs.Path(sessions_dir).exists():
                return []

            # One pool hop for the listing plus the per-entry isdir checks:
            # a directory scan is one blocking unit.
            def project_dirs_blocking() -> list[str]:
                return [
                    os.path.join(sessions_dir, name)
                    for name in os.listdir(sessions_dir)
                    if os.path.isdir(os.path.join(sessions_dir, name))
                ]

            dirs = await tonio.spawn_blocking(project_dirs_blocking)

            # One pool hop per project directory: the listing plus the stat of each
            # session file are one blocking unit.
            def list_candidates_blocking(directory: str) -> list[_SessionFileCandidate]:
                try:
                    names = os.listdir(directory)
                except Exception:
                    return []  # skip unreadable project dirs like pi's
                candidates: list[_SessionFileCandidate] = []
                for name in names:
                    if cancel is not None and cancel.cancelled:
                        break  # `_map_with_concurrency` raises once its workers drain
                    if not name.endswith(".jsonl"):
                        continue
                    path = os.path.join(directory, name)
                    try:
                        candidates.append(_SessionFileCandidate(path, os.stat(path)))
                    except OSError:
                        candidates.append(_SessionFileCandidate(path))
                return candidates

            def list_dir(directory: str, _index: int) -> Awaitable[list[_SessionFileCandidate]]:
                return tonio.spawn_blocking(list_candidates_blocking, directory)

            listings = await _map_with_concurrency(dirs, _MAX_CONCURRENT_SESSION_DISCOVERY_LOADS, list_dir, cancel)
            candidates = [candidate for listing in listings for candidate in listing]
            # Most recently written first, so the first partial update holds the
            # sessions the user most likely wants.
            candidates.sort(
                key=lambda candidate: (
                    candidate.stat_result.st_mtime if candidate.stat_result is not None else -math.inf,
                    os.path.basename(candidate.path),
                ),
                reverse=True,
            )

            total_files = len(candidates)
            loaded = 0
            first_candidate_loaded = False
            partial_sessions: list[SessionInfo] = []
            guard = threading.Lock()

            def on_loaded(info: SessionInfo | None, index: int) -> None:
                nonlocal loaded, first_candidate_loaded
                # Under the guard for the same ordering reason as `_list_sessions_from_dir`.
                with guard:
                    loaded += 1
                    if index == 0:
                        first_candidate_loaded = True
                    if info is not None:
                        partial_sessions.append(info)
                    publish_partial = first_candidate_loaded and (
                        index == 0 or loaded % _ALL_SESSION_LIST_PUBLISH_INTERVAL == 0 or loaded == total_files
                    )
                    if on_progress is not None:
                        on_progress(
                            loaded, total_files, _sort_session_infos([*partial_sessions]) if publish_partial else None
                        )

            results = await _build_session_infos_with_concurrency(candidates, on_loaded, cancel)
            return _sort_session_infos([info for info in results if info is not None])
        except Exception:
            if cancel is not None:
                cancel.raise_if_cancelled()
            return []
