"""Google model ID checks (pi: packages/ai/src/api/google-model-id.ts), free of dependencies so the catalog
generator can import them without the adapters.

They miss Gemini IDs without a version, such as gemini-helium, so the built-in catalog combines them with models.dev's
thinking levels to set the compat flags (thinking_config, requires_tool_call_id, supports_strict_mode) on every Google
model. The API code (google_shared.py) falls back to them only for models without the flags, such as models.json
entries. That fallback is temporary: removing it is a breaking change for models.json users of Gemini 3+, who then
set the flags themselves.
"""

import re


_GEMINI_3_THINKING_LEVEL = re.compile(r"gemini-3(?:\.\d+)?-(?:pro|flash)")
_GEMMA_4 = re.compile(r"gemma-?4")
# Unanchored: some hosts prefix the ID, e.g. randomprefix-gemini-4-argon (#12321).
_GEMINI_MAJOR_VERSION = re.compile(r"gemini(?:-live)?-(\d+)")


def uses_thinking_level_by_id(model_id: str) -> bool:
    """Whether the model ID names a model that takes `thinkingLevel`: Gemini 3 Pro or Flash, Gemini 4+, Gemma 4."""
    id = model_id.lower()
    return (
        # Match Gemini 3 Pro/Flash IDs with or without a minor version, such as
        # gemini-3-flash-preview, gemini-3.1-pro-preview, and gemini-3.8-flash.
        _GEMINI_3_THINKING_LEVEL.search(id) is not None
        # Match Gemini 4 and later, such as gemini-4-argon (#10890).
        or (get_gemini_major_version(id) or 0) >= 4
        or id == "gemini-flash-latest"
        or id == "gemini-flash-lite-latest"
        # Match both hosted Gemma 4 naming forms: gemma-4-* and gemma4-*.
        or _GEMMA_4.search(id) is not None
    )


def is_gemini_3_or_later_by_id(model_id: str) -> bool:
    """Whether the model ID names Gemini 3 or later by its version, such as gemini-3.1-pro or vendor-gemini-4-argon."""
    return (get_gemini_major_version(model_id) or 0) >= 3


def get_gemini_major_version(model_id: str) -> int | None:
    """The major version in a Gemini model ID, such as 4 for gemini-4-argon; None without one."""
    match = _GEMINI_MAJOR_VERSION.search(model_id.lower())
    if not match:
        return None
    return int(match.group(1), 10)
