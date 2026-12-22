"""Google Gemini and Gemma models (pi: catalog/families/google.ts)."""

import re
from typing import Any

from catalog.define import ChatModel
from catalog.reasoning import get_effort_thinking_level_map
from pidrei_ai.api.google_model_id import is_gemini_3_or_later_by_id, uses_thinking_level_by_id


def _is_gemma_4_model(model_id: str) -> bool:
    return re.search(r"gemma-?4", model_id.lower()) is not None


def google_thinking_levels(
    model_id: str, reasoning_options: list[dict[str, Any]] | None = None
) -> dict[str, str | None] | None:
    """Gemini effort levels from models.dev, with a Gemma 4 fallback. A level map also makes the model send
    `thinkingLevel` instead of a token budget (`apply_google_family_rules`): never give one to a Gemini 2.5 model."""
    effort_map = get_effort_thinking_level_map(reasoning_options or [])
    if effort_map:
        return effort_map
    if _is_gemma_4_model(model_id):
        return {"off": None, "minimal": "MINIMAL", "low": None, "medium": None, "high": "HIGH"}
    return None


def apply_google_family_rules(model: ChatModel) -> None:
    """The Gemini API flags on every model of the Gemini and Vertex APIs. Two signals, either one enough: thinking
    levels from models.dev, which catch IDs without a version such as gemini-helium, and the model ID, which catches
    versioned models models.dev lists without levels. A model that takes levels sends `thinkingLevel` (Gemini 3+ and
    Gemma 4; Gemini 2.5 has token budgets); a Gemini model with levels is Gemini 3+, which needs tool call IDs and
    supports strict tools. Flags the provider set win."""
    if model["api"] not in ("google-generative-ai", "google-vertex"):
        return
    has_levels = model.get("thinkingLevelMap") is not None
    gemini_3_or_later = is_gemini_3_or_later_by_id(model["id"]) or (has_levels and "gemini" in model["id"].lower())
    model["compat"] = {
        "thinkingConfig": "level" if has_levels or uses_thinking_level_by_id(model["id"]) else "budget",
        "requiresToolCallId": gemini_3_or_later,
        "supportsStrictMode": gemini_3_or_later,
        **(model.get("compat") or {}),
    }
