"""Google (pi: catalog/providers/google.ts)."""

from catalog.define import ChatModel, ProviderContext, ProviderDefinition, models_dev_models, with_input_limits
from catalog.families.google import google_thinking_levels
from catalog.sources.models_dev import ModelsDevModel, models_dev_cost


def _map_model(model: ChatModel, source: ModelsDevModel) -> ChatModel:
    thinking_level_map = google_thinking_levels(model["id"], source.reasoning_options)
    return {
        **model,
        "reasoning": source.reasoning,
        **({"thinkingLevelMap": thinking_level_map} if thinking_level_map is not None else {}),
        "input": ["text", "image"] if source.image_input else ["text"],
        "cost": models_dev_cost(source.cost),
        "contextWindow": source.context_window or 4096,
        "maxTokens": source.max_tokens or 4096,
    }


def _models(ctx: ProviderContext) -> list[ChatModel]:
    return models_dev_models(
        ctx,
        "google",
        api="google-generative-ai",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        record_reasoning=False,
        map_model=_map_model,
    )


def _finalize(model: ChatModel, _ctx: ProviderContext) -> None:
    with_input_limits(model, {"maxRequestBytes": 20 * 1024 * 1024, "images": {"maxPerRequest": 3600}})


PROVIDER = ProviderDefinition(
    id="google",
    models=_models,
    finalize=_finalize,
)
