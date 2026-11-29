"""Mirror of pi's openai-completions-reasoning.test.ts.

pi spies on `JSON.parse` to show that signatures which cannot be JSON are never
parsed; here the module's own parse helper is replaced instead, so no stdlib
function is patched for the whole process.
"""

import json

import pytest

from pidrei_ai.api import openai_completions_reasoning as reasoning
from pidrei_ai.api.openai_completions_reasoning import (
    decode_legacy_tool_call_reasoning_detail,
    decode_thinking_signature,
    encode_thinking_signature,
)


ENCRYPTED_DETAIL = {"type": "reasoning.encrypted", "id": "call_1", "data": "encrypted"}


@pytest.mark.parametrize(
    "signature",
    [
        pytest.param({"kind": "field", "field": "reasoning_content"}, id="field"),
        pytest.param({"kind": "details", "details": [ENCRYPTED_DETAIL]}, id="details"),
        pytest.param({"kind": "opaque", "field": "reasoning_text", "opaque": "opaque-1"}, id="opaque with field"),
        pytest.param({"kind": "opaque", "opaque": "opaque-1"}, id="opaque without field"),
    ],
)
def test_round_trips(signature):
    assert decode_thinking_signature(encode_thinking_signature(signature)) == signature


def test_reads_the_stored_formats():
    assert decode_thinking_signature("reasoning") == {"kind": "field", "field": "reasoning"}
    assert decode_thinking_signature(json.dumps([ENCRYPTED_DETAIL])) == {
        "kind": "details",
        "details": [ENCRYPTED_DETAIL],
    }
    assert decode_thinking_signature('{"field":"reasoning_text","reasoning_opaque":"o"}') == {
        "kind": "opaque",
        "field": "reasoning_text",
        "opaque": "o",
    }


@pytest.mark.parametrize(
    "signature",
    [
        None,
        "",
        "anthropic-signature",
        "[]",
        "[not json",
        '[{"type":"unknown"}]',
        '{"reasoning_opaque":""}',
        '{"field":"content","reasoning_opaque":"o"}',
        "{not json",
    ],
)
def test_decodes_as_no_replay_data(signature):
    assert decode_thinking_signature(signature) is None


def test_does_not_parse_signatures_that_cannot_be_json(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(reasoning, "_parse_json", lambda text: calls.append(text))

    decode_thinking_signature("reasoning_content")
    decode_thinking_signature("anthropic-signature")
    decode_legacy_tool_call_reasoning_detail("google-thought-signature")

    assert calls == []


def test_reads_encrypted_details_stored_on_tool_calls_by_older_sessions():
    assert decode_legacy_tool_call_reasoning_detail(json.dumps(ENCRYPTED_DETAIL)) == ENCRYPTED_DETAIL
    assert decode_legacy_tool_call_reasoning_detail(json.dumps({**ENCRYPTED_DETAIL, "id": ""})) is None
