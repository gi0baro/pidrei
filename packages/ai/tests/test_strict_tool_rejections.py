"""Mirror of pi ai test/strict-tool-rejections.test.ts.

pi's `afterEach` `cleanupSessionResources()` is the module's autouse fixture.
"""

import pytest

from pidrei_ai.api.strict_tool_rejections import (
    have_strict_tools_been_rejected,
    mark_strict_tools_rejected,
    strict_tool_rejection_reason,
)
from pidrei_ai.utils.session_resources import cleanup_session_resources


@pytest.fixture(autouse=True)
def _cleanup_session_resources():
    yield
    cleanup_session_resources()


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ("The compiled grammar is too large, which would cause performance issues.", "strict_tool_limits_exceeded"),
        (
            "Too many strict tools (32). The maximum number of strict tools supported is 20.",
            "strict_tool_limits_exceeded",
        ),
        (
            "Schemas contains too many parameters with union types (480 parameters with type arrays or anyOf).",
            "strict_tool_limits_exceeded",
        ),
        (
            (
                "tools.create_ticket.input_schema: property 'x-order' at '#/properties/title' is not supported, "
                "because it is not a JSON Schema keyword. Remove it."
            ),
            "strict_tool_schema_unsupported",
        ),
        ("Invalid tool schema", None),
    ],
)
def test_classifies(message, reason):
    assert strict_tool_rejection_reason(message) == reason


def test_remembers_marked_sessions_until_their_cleanup():
    mark_strict_tools_rejected("a")
    mark_strict_tools_rejected("b")
    mark_strict_tools_rejected(None)
    assert have_strict_tools_been_rejected("a") is True
    assert have_strict_tools_been_rejected("c") is False
    assert have_strict_tools_been_rejected(None) is False

    cleanup_session_resources("a")
    assert have_strict_tools_been_rejected("a") is False
    assert have_strict_tools_been_rejected("b") is True

    cleanup_session_resources()
    assert have_strict_tools_been_rejected("b") is False


def test_drops_the_oldest_session_beyond_10_000():
    for index in range(10_001):
        mark_strict_tools_rejected(f"session-{index}")
    assert have_strict_tools_been_rejected("session-0") is False
    assert have_strict_tools_been_rejected("session-1") is True
    assert have_strict_tools_been_rejected("session-10000") is True
