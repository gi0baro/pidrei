"""Together AI (pi: catalog/providers/together.ts)."""

from typing import Any

from catalog.define import ChatModel, ProviderContext, ProviderDefinition, models_dev_models
from catalog.sources.models_dev import ModelsDevModel


_BASE_COMPAT: dict[str, Any] = {
    "supportsStore": False,
    "supportsReasoningEffort": False,
    "maxTokensField": "max_tokens",
    "supportsStrictMode": False,
    "supportsLongCacheRetention": False,
}
_TOGGLE_REASONING_COMPAT: dict[str, Any] = {**_BASE_COMPAT, "thinkingFormat": "together"}

_TOGGLE_REASONING_LEVELS: dict[str, str | None] = {"minimal": None, "low": None, "medium": None}


def _map_model(model: ChatModel, _source: ModelsDevModel) -> ChatModel:
    if not model["reasoning"]:
        return {**model, "compat": dict(_BASE_COMPAT)}
    # Every reasoning model Together lists takes its thinking toggle. (The effort-controlled ones, gpt-oss and
    # DeepSeek V4 Pro 0813, are deprecated upstream and skipped.)
    return {**model, "compat": dict(_TOGGLE_REASONING_COMPAT), "thinkingLevelMap": dict(_TOGGLE_REASONING_LEVELS)}


def _models(ctx: ProviderContext) -> list[ChatModel]:
    return models_dev_models(
        ctx,
        "togetherai",
        api="openai-completions",
        base_url="https://api.together.ai/v1",
        skip_deprecated=True,
        map_model=_map_model,
    )


PROVIDER = ProviderDefinition(
    id="together",
    models=_models,
    compat={
        "openai-completions": {
            "supportsStore": False,
            "supportsReasoningEffort": False,
            "maxTokensField": "max_tokens",
            "thinkingFormat": "together",
            "supportsLongCacheRetention": False,
        },
    },
)
