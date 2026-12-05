"""Port of pi's OpenRouter finish reason helpers (packages/ai/src/utils/openrouter-finish-reason.ts).

OpenRouter's `native_finish_reason`: the upstream provider's own finish reason, which OpenRouter
sends next to the OpenAI-style `finish_reason` it normalizes it into. Recorded for diagnostics, and
used to catch upstream failures that OpenRouter reports as an empty `stop`.

The helpers take the streamed partial, which here is the producer-private `AssistantMessageBuilder`
(recipe `freeze-at-seam`).
"""

from typing import Any

from pidrei_ai.builders import AssistantMessageBuilder


def read_openrouter_native_finish_reason(choice: dict[str, Any]) -> str | None:
    """Returns OpenRouter's `native_finish_reason` from a streamed chat completion choice, when present."""
    # Wire input: an OpenRouter extension that the OpenAI SDK types do not declare.
    native = choice.get("native_finish_reason")
    return native if isinstance(native, str) and len(native) > 0 else None


def apply_openrouter_native_finish_reason(
    message: AssistantMessageBuilder,
    finish_reason: str,
    native_reason: str,
) -> None:
    """Records a native finish reason that differs from `finish_reason` on a message whose stop reason was
    already mapped from `finish_reason`: `raw_stop_reason` becomes e.g. "stop.MALFORMED_RESPONSE" (the
    format of openai-responses' "incomplete.max_output_tokens"), and an error message gets the native
    reason appended. The stop reason itself is unchanged.
    """
    if native_reason == finish_reason:
        return
    message.raw_stop_reason = f"{finish_reason}.{native_reason}"
    if message.stop_reason == "error" and message.error_message:
        # Appended, not replaced: retry matching relies on the finish_reason message prefix.
        message.error_message += f" (native_finish_reason: {native_reason})"


def flag_openrouter_empty_stop(message: AssistantMessageBuilder, native_reason: str) -> None:
    """Turns an OpenRouter `stop` with `native_finish_reason: "MALFORMED_RESPONSE"` and no visible output
    into a retryable error.

    OpenRouter reports Gemini's transient `MALFORMED_RESPONSE` as `finish_reason: "stop"` when
    reasoning has already streamed, which would otherwise end the turn silently with only a thinking
    block. Matching `malformed_response` directly avoids maintaining OpenRouter's unpublished
    clean-stop mapping; other empty stops keep `stop` with `raw_stop_reason` recorded for diagnostics.
    The message matches the retry pattern for OpenRouter's own "Provider returned an empty response".
    """
    if message.stop_reason != "stop" or native_reason.lower() != "malformed_response":
        return
    has_visible_output = any(
        block.type == "toolCall" or (block.type == "text" and len(block.text.strip()) > 0) for block in message.content
    )
    if has_visible_output:
        return
    message.stop_reason = "error"
    message.error_message = f"OpenRouter returned an empty response (native_finish_reason: {native_reason})"
