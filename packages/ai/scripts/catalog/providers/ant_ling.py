"""Ant Ling (pi: catalog/providers/ant-ling.ts)."""

from catalog.define import ChatModel, ProviderContext, ProviderDefinition, models_dev_models
from catalog.sources.models_dev import ModelsDevModel


def _map_model(model: ChatModel, _source: ModelsDevModel) -> ChatModel:
    if not model["reasoning"]:
        return model
    return {
        **model,
        "thinkingLevelMap": {
            "off": "off",
            "minimal": None,
            "low": None,
            "medium": None,
            "high": "high",
            "xhigh": None,
            "max": None,
        },
    }


def _models(ctx: ProviderContext) -> list[ChatModel]:
    """Ant Ling (listed as "bailing" on models.dev). Ling models think by default and
    only `thinking: { type: "disabled" }` turns it off; `reasoning_effort` and
    `reasoning.effort` are ignored. models.dev lists thinking as an on/off toggle,
    so expose only off and high."""
    return models_dev_models(
        ctx,
        "bailing",
        api="openai-completions",
        base_url="https://api.ant-ling.com/v1",
        skip_deprecated=True,
        record_reasoning=False,
        map_model=_map_model,
    )


PROVIDER = ProviderDefinition(
    id="ant-ling",
    models=_models,
    compat={
        "openai-completions": {
            "supportsStore": False,
            "supportsReasoningEffort": False,
            "maxTokensField": "max_tokens",
            "thinkingFormat": "deepseek",
            "supportsStrictMode": True,
            "supportsLongCacheRetention": False,
        },
    },
)
