"""Google Vertex AI (pi: catalog/providers/google-vertex.ts)."""

from catalog.define import ChatModel, ProviderContext, ProviderDefinition, models_dev_models
from catalog.families.google import google_thinking_levels
from catalog.sources.models_dev import ModelsDevModel


def _map_model(model: ChatModel, source: ModelsDevModel) -> ChatModel:
    thinking_level_map = google_thinking_levels(model["id"], source.reasoning_options)
    return {
        **model,
        "reasoning": source.reasoning,
        **({"thinkingLevelMap": thinking_level_map} if thinking_level_map is not None else {}),
        "input": ["text", "image"] if source.image_input else ["text"],
        "cost": {
            "input": source.cost.input or 0,
            "output": source.cost.output or 0,
            # PiDrei only accounts cachedContentTokenCount as cacheRead.
            "cacheRead": source.cost.cache_read or 0,
            "cacheWrite": 0,
        },
        "contextWindow": source.context_window or 4096,
        "maxTokens": source.max_tokens or 4096,
    }


def _models(ctx: ProviderContext) -> list[ChatModel]:
    return models_dev_models(
        ctx,
        "google-vertex",
        api="google-vertex",
        base_url="https://{location}-aiplatform.googleapis.com",
        record_reasoning=False,
        # The models.dev catalog also includes Claude, OpenAI, and other MaaS models
        # that do not use the @google/genai Gemini streaming path.
        include=lambda source: source.id.startswith("gemini-"),
        map_model=_map_model,
    )


PROVIDER = ProviderDefinition(
    id="google-vertex",
    models=_models,
)
