"""Mirror of pi packages/ai/src/api/strict-tool-rejections.ts.

The set of sessions whose strict tools Claude rejected is process-wide and
shared by the Anthropic and Bedrock adapters, whose `stream()` runs on any
worker; it sits behind a thread lock that is never held across an await (pi
relies on its single thread). An insertion-ordered dict stands for pi's `Set`,
so the cap evicts the oldest session.
"""

import threading
from typing import Literal

from pidrei_ai.utils.session_resources import register_session_resource_cleanup


# Why Claude refused a request's strict tools, as recorded in a fallback diagnostic.
type StrictToolRejectionReason = Literal[
    # The strict tools exceed Claude's limits.
    "strict_tool_limits_exceeded",
    # A strict tool schema has a keyword that is not part of JSON Schema, which Claude 5.6 and later reject.
    "strict_tool_schema_unsupported",
    # The reply stopped because Claude could not produce output matching a strict schema.
    "schema_enforcement_failed",
]


# Claude rejects (on the Anthropic API and on Bedrock) a request whose strict tools exceed its limits with one of these
# messages. Observed limits: 20 strict tools, and 16 optional or union-typed parameters across all strict tools.
_STRICT_TOOL_LIMIT_ERROR_MESSAGES = (
    "The compiled grammar is too large",
    "Too many strict tools (",
    "Schemas contains too many parameters with union types (",
)

# Claude 5.6 and later reject keywords outside JSON Schema in strict schemas, such as OpenAPI's `nullable`. Observed:
# "tools.create_ticket.input_schema: property 'x-order' at '#/properties/title' is not supported, because it is not
# a JSON Schema keyword. Remove it."
_STRICT_TOOL_SCHEMA_ERROR_MESSAGE = "is not supported, because it is not a JSON Schema keyword"


def strict_tool_rejection_reason(message: str) -> StrictToolRejectionReason | None:
    """Why a provider error message rejects the request's strict tools, or None for any other error."""
    if any(limit_message in message for limit_message in _STRICT_TOOL_LIMIT_ERROR_MESSAGES):
        return "strict_tool_limits_exceeded"
    if _STRICT_TOOL_SCHEMA_ERROR_MESSAGE in message:
        return "strict_tool_schema_unsupported"
    return None


# Sessions whose strict tools Claude rejected or could not follow. Their later requests send `strict: "prefer"` tools
# non-strict right away: the tool set rarely changes between turns, so trying strict again would only repeat the
# failure, and switching back to strict later would rewrite the tool definitions and miss the prompt cache.
# Shared by the Anthropic and Bedrock providers, which run the same Claude checks.
_sessions_with_rejected_strict_tools: dict[str, None] = {}
_sessions_with_rejected_strict_tools_guard = threading.Lock()
MAX_SESSIONS_WITH_REJECTED_STRICT_TOOLS = 10_000


def mark_strict_tools_rejected(session_id: str | None) -> None:
    """Records that Claude rejected a session's strict tools; does nothing without a session. Keeps at most
    `MAX_SESSIONS_WITH_REJECTED_STRICT_TOOLS` sessions.

    Entries are normally freed by `cleanup_session_resources(session_id)` when a session ends. The cap bounds memory
    for library users that never call it; a dropped session just pays one more rejection.
    """
    if session_id is None:
        return
    with _sessions_with_rejected_strict_tools_guard:
        # `setdefault` keeps a marked session where it is, as pi's `Set.add` does.
        _sessions_with_rejected_strict_tools.setdefault(session_id, None)
        if len(_sessions_with_rejected_strict_tools) > MAX_SESSIONS_WITH_REJECTED_STRICT_TOOLS:
            del _sessions_with_rejected_strict_tools[next(iter(_sessions_with_rejected_strict_tools))]


def have_strict_tools_been_rejected(session_id: str | None) -> bool:
    """True when Claude rejected the strict tools of an earlier request of this session."""
    if session_id is None:
        return False
    with _sessions_with_rejected_strict_tools_guard:
        return session_id in _sessions_with_rejected_strict_tools


def _cleanup_sessions_with_rejected_strict_tools(session_id: str | None) -> None:
    with _sessions_with_rejected_strict_tools_guard:
        # pi's `if (sessionId)`: an empty id clears every session, as no id does.
        if session_id:
            _sessions_with_rejected_strict_tools.pop(session_id, None)
        else:
            _sessions_with_rejected_strict_tools.clear()


register_session_resource_cleanup(_cleanup_sessions_with_rejected_strict_tools)


def reset_sessions_with_rejected_strict_tools() -> bool:
    """Forget every session (tests); returns whether any was marked."""
    with _sessions_with_rejected_strict_tools_guard:
        had_sessions = bool(_sessions_with_rejected_strict_tools)
        _sessions_with_rejected_strict_tools.clear()
    return had_sessions
