"""Google AI Ultra plan (pi: catalog/providers/google-ai-ultra.ts)."""

import copy

from catalog.define import ChatModel, ProviderContext, ProviderDefinition, with_input_limits


# Google AI Ultra plan models, served by the Interactions API on the user's plan quota. The plan has no
# model list endpoint, so the partner docs require this fixed list. Usage is covered by the plan: no cost.
# Thinking levels per the partner docs: Helium minimal..xhigh, Neon and Hydrogen low..xhigh, Carbon low..high,
# Flash-Lite minimal..high.
_MINIMAL_TO_XHIGH: dict[str, str | None] = {
    "off": None,
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": None,
}
_GEMINI_4_XHIGH: dict[str, str | None] = {
    "off": None,
    "minimal": None,
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": None,
}
_GEMINI_4: dict[str, str | None] = {
    "off": None,
    "minimal": None,
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": None,
    "max": None,
}
_FLASH_LITE: dict[str, str | None] = {
    "off": None,
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": None,
    "max": None,
}

_MODELS: list[tuple[str, str, dict[str, str | None]]] = [
    ("gemini-helium", "Gemini Helium", _MINIMAL_TO_XHIGH),
    ("gemini-4-hydrogen", "Gemini Hydrogen", _GEMINI_4_XHIGH),
    ("gemini-4-neon", "Gemini Neon", _GEMINI_4_XHIGH),
    ("gemini-4-carbon", "Gemini Carbon", _GEMINI_4),
    ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite", _FLASH_LITE),
]


def _models(_ctx: ProviderContext) -> list[ChatModel]:
    return [
        {
            "id": model_id,
            "name": name,
            "api": "google-interactions",
            "provider": "google-ai-ultra",
            "baseUrl": "https://generativelanguage.googleapis.com/v1beta",
            "reasoning": True,
            "thinkingLevelMap": copy.deepcopy(thinking_level_map),
            "input": ["text", "image"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": 1048576,
            "maxTokens": 65536,
        }
        for model_id, name, thinking_level_map in _MODELS
    ]


def _finalize(model: ChatModel, _ctx: ProviderContext) -> None:
    # Interactions API docs: inline data under 100 MB per request (generateContent allows 20 MB), and Gemini models
    # accept at most 3,600 images per request.
    # https://ai.google.dev/gemini-api/docs/interactions/file-input-methods
    # https://ai.google.dev/gemini-api/docs/image-understanding
    with_input_limits(model, {"maxRequestBytes": 100 * 1024 * 1024, "images": {"maxPerRequest": 3600}})


PROVIDER = ProviderDefinition(
    id="google-ai-ultra",
    models=_models,
    finalize=_finalize,
)
