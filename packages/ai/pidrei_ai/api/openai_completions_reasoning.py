"""Port of pi's openai-completions-reasoning.ts (packages/ai/src/api/openai-completions-reasoning.ts).

Reasoning replay data of the openai-completions API: the reasoning fields, OpenRouter's `reasoning_details`,
GitHub Copilot's `reasoning_opaque`, and how they are stored in a thinking block's `thinking_signature`.
"""

import json
from typing import Any, Literal, NotRequired, TypedDict

from pidrei_ai.utils.schema.checks import json_stringify


# Assistant message fields that carry plain reasoning text, in the order the stream prefers them.
OPENAI_COMPLETIONS_REASONING_FIELDS = ("reasoning_content", "reasoning", "reasoning_text")

type OpenAICompletionsReasoningField = Literal["reasoning_content", "reasoning", "reasoning_text"]

# One entry of OpenRouter's `reasoning_details` (a summary, an encrypted payload, or reasoning text): a JSON
# object, kept as the dict it arrived as.
type OpenAIReasoningDetail = dict[str, Any]


class FieldSignature(TypedDict):
    kind: Literal["field"]
    field: OpenAICompletionsReasoningField


class DetailsSignature(TypedDict):
    kind: Literal["details"]
    details: list[OpenAIReasoningDetail]


class OpaqueSignature(TypedDict):
    kind: Literal["opaque"]
    # pi's `field?`: absent (not None) when the opaque value came without text.
    field: NotRequired[OpenAICompletionsReasoningField]
    opaque: str


# Replay data stored in `thinking_signature`. Each kind has its own stored format, and sessions keep them, so
# every format ever written must stay decodable:
# - `field`: the field name itself, e.g. `reasoning_content`; the text is replayed in that field.
# - `details`: a JSON array of OpenRouter `reasoning_details`, replayed as is.
# - `opaque`: a JSON object `{ field?, reasoning_opaque }` with GitHub Copilot's opaque reasoning state, replayed
#   next to the text. No `field` means the opaque value came without text.
type CompletionsThinkingSignature = FieldSignature | DetailsSignature | OpaqueSignature


def decode_thinking_signature(signature: str | None) -> CompletionsThinkingSignature | None:
    """Decodes a stored `thinking_signature`; None when it is empty or not one of the known formats."""
    if not signature:
        return None
    if _is_openai_completions_reasoning_field(signature):
        return {"kind": "field", "field": signature}
    # This runs for every thinking block of every request. Only the JSON formats start with these characters;
    # parsing anything else would throw, which costs far more than this prefix check.
    match signature[0]:
        case "[":
            return _decode_details_signature(signature)
        case "{":
            return _decode_opaque_signature(signature)
        case _:
            return None


def encode_thinking_signature(signature: CompletionsThinkingSignature) -> str:
    """Encodes replay data for `thinking_signature`, in the format `decode_thinking_signature` reads."""
    match signature["kind"]:
        case "field":
            return signature["field"]
        case "details":
            return json_stringify(signature["details"])
        case "opaque":
            # pi's `JSON.stringify({ field: signature.field, ... })` drops an undefined `field`, so the key is
            # only written when there is one.
            encoded: dict[str, Any] = {}
            if "field" in signature:
                encoded["field"] = signature["field"]
            encoded["reasoning_opaque"] = signature["opaque"]
            return json_stringify(encoded)


def _is_openai_completions_reasoning_field(field: str) -> bool:
    return field in OPENAI_COMPLETIONS_REASONING_FIELDS


def _decode_details_signature(signature: str) -> CompletionsThinkingSignature | None:
    parsed = _parse_json(signature)
    if isinstance(parsed, list) and len(parsed) > 0 and all(_is_openai_reasoning_detail(detail) for detail in parsed):
        return {"kind": "details", "details": parsed}
    return None


def _decode_opaque_signature(signature: str) -> CompletionsThinkingSignature | None:
    parsed = _parse_json(signature)
    if not _is_json_object(parsed):
        return None
    opaque = parsed.get("reasoning_opaque")
    if not isinstance(opaque, str) or len(opaque) == 0:
        return None
    # pi's `field === undefined`: an absent key; a `null` field is not a reasoning field and fails below.
    if "field" not in parsed:
        return {"kind": "opaque", "opaque": opaque}
    field = parsed["field"]
    if isinstance(field, str) and _is_openai_completions_reasoning_field(field):
        return {"kind": "opaque", "field": field, "opaque": opaque}
    return None


def _parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None


def _is_json_object(value: Any) -> bool:
    return isinstance(value, dict)


def _is_openai_reasoning_detail(detail: Any) -> bool:
    """Whether a stored value is a well-formed `reasoning_details` entry."""
    if not _is_json_object(detail) or not _has_valid_common_reasoning_detail_fields(detail):
        return False
    match detail.get("type"):
        case "reasoning.summary":
            return isinstance(detail.get("summary"), str)
        case "reasoning.encrypted":
            return isinstance(detail.get("data"), str)
        case "reasoning.text":
            return isinstance(detail.get("text"), str) and (
                detail.get("signature") is None or isinstance(detail["signature"], str)
            )
        case _:
            return False


def parse_openai_reasoning_detail(detail: Any) -> OpenAIReasoningDetail | None:
    """Validates a streamed `reasoning_details` delta, normalizing signature-only `reasoning.text` deltas to `text: ""`."""
    if _is_openai_reasoning_detail(detail):
        return detail
    if (
        _is_json_object(detail)
        and _has_valid_common_reasoning_detail_fields(detail)
        and detail.get("type") == "reasoning.text"
        and detail.get("text") is None
        and isinstance(detail.get("signature"), str)
        and len(detail["signature"]) > 0
    ):
        # pi's `{ ...detail, text: "" }`: a present `text: null` keeps its key position.
        return {**detail, "text": ""}
    return None


def _has_valid_common_reasoning_detail_fields(candidate: dict) -> bool:
    return (
        (candidate.get("id") is None or isinstance(candidate["id"], str))
        and ("format" not in candidate or isinstance(candidate["format"], str))
        and ("index" not in candidate or isinstance(candidate["index"], (int, float)))
    )


def append_openai_reasoning_detail(details: list[OpenAIReasoningDetail], detail: OpenAIReasoningDetail) -> None:
    """Appends a streamed `reasoning_details` delta. OpenRouter streams them as deltas: consecutive text and summary
    deltas for the same entry merge into one logical entry, while entries with a different `index` and encrypted
    entries stay discrete."""
    last_detail = details[-1] if details else None
    same_index = last_detail is not None and (
        detail.get("index") is None or last_detail.get("index") is None or detail["index"] == last_detail["index"]
    )
    if same_index and detail.get("type") == "reasoning.text" and last_detail.get("type") == "reasoning.text":
        last_detail["text"] += detail["text"]
        # pi: `if (detail.signature) lastDetail.signature ||= detail.signature`
        if detail.get("signature") and not last_detail.get("signature"):
            last_detail["signature"] = detail["signature"]
        _fill_missing_common_reasoning_detail_fields(last_detail, detail)
        return
    if same_index and detail.get("type") == "reasoning.summary" and last_detail.get("type") == "reasoning.summary":
        last_detail["summary"] += detail["summary"]
        _fill_missing_common_reasoning_detail_fields(last_detail, detail)
        return
    details.append({**detail})


def _fill_missing_common_reasoning_detail_fields(target: dict, source: dict) -> None:
    # pi: `target.id ??= source.id; target.format ||= source.format; target.index ??= source.index`
    # (an absent JS property is dropped by JSON.stringify, so only real values are copied).
    if target.get("id") is None and source.get("id") is not None:
        target["id"] = source["id"]
    if not target.get("format") and source.get("format") is not None:
        target["format"] = source["format"]
    if target.get("index") is None and source.get("index") is not None:
        target["index"] = source["index"]


def decode_legacy_tool_call_reasoning_detail(thought_signature: str | None) -> OpenAIReasoningDetail | None:
    """Reads the encrypted `reasoning_details` entry that older sessions stored in a tool call's
    `thought_signature` before details moved to the thinking block."""
    if not thought_signature or not thought_signature.startswith("{"):
        return None
    parsed = _parse_json(thought_signature)
    if (
        _is_openai_reasoning_detail(parsed)
        and parsed.get("type") == "reasoning.encrypted"
        and isinstance(parsed.get("id"), str)
        and len(parsed["id"]) > 0
        and len(parsed["data"]) > 0
    ):
        return parsed
    return None
