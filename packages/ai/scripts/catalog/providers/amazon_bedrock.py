"""Amazon Bedrock (pi: catalog/providers/amazon-bedrock.ts)."""

from catalog.define import ChatModel, ProviderContext, ProviderDefinition, models_dev_models, with_input_limits
from catalog.reasoning import get_effort_thinking_level_map
from catalog.sources.models_dev import ModelsDevModel


# Opus 5 is only callable through cross-region inference profiles.
_INFERENCE_PROFILE_ONLY_MODEL_IDS = frozenset({"anthropic.claude-opus-5"})

# Families whose AWS model cards document a flat `reasoning_effort` in Converse's
# additionalModelRequestFields. Converse forwards that field without validating it, and
# other families take effort elsewhere or not at all, so only these get models.dev effort levels.
# Do not add Nova 2 (reasoningConfig.maxReasoningEffort) or Grok (no Converse effort field),
# although models.dev lists effort values for both.
_FLAT_REASONING_EFFORT_FAMILIES = ("moonshotai.kimi-k3", "zai.glm-5.3")

# Kimi K3 and K3.1 fail on Converse with InternalServerException when reasoning from earlier
# turns is sent back; their AWS model cards say to drop it.
_NO_REASONING_REPLAY_FAMILIES = ("moonshotai.kimi-k3",)


def _bedrock_base_url(model_id: str) -> str:
    return (
        "https://bedrock-runtime.eu-central-1.amazonaws.com"
        if model_id.startswith("eu.")
        else "https://bedrock-runtime.us-east-1.amazonaws.com"
    )


def _include(source: ModelsDevModel) -> bool:
    return (
        source.id not in _INFERENCE_PROFILE_ONLY_MODEL_IDS
        # Jamba does not support tool use in streaming mode.
        and not source.id.startswith("ai21.jamba")
        # Mistral 7B Instruct does not support system messages.
        and not source.id.startswith("mistral.mistral-7b-instruct-v0")
    )


# Includes models.dev pricing tiers, e.g. the long-context tier for OpenAI models (#10326).
def _map(model: ChatModel, source: ModelsDevModel) -> ChatModel:
    thinking_level_map = (
        get_effort_thinking_level_map(source.reasoning_options or [])
        if any(family in source.id for family in _FLAT_REASONING_EFFORT_FAMILIES)
        else None
    )
    compat = {
        **({"supportsStrictMode": True} if source.structured_output else {}),
        **(
            {"supportsReasoningReplay": False}
            if any(family in source.id for family in _NO_REASONING_REPLAY_FAMILIES)
            else {}
        ),
    }
    return {
        **model,
        "baseUrl": _bedrock_base_url(model["id"]),
        **({"thinkingLevelMap": thinking_level_map} if thinking_level_map is not None else {}),
        "compat": compat,
    }


def _models(ctx: ProviderContext) -> list[ChatModel]:
    return models_dev_models(
        ctx,
        "amazon-bedrock",
        api="bedrock-converse-stream",
        base_url="",
        include=_include,
        map_model=_map,
    )


def _finalize(model: ChatModel, _ctx: ProviderContext) -> None:
    with_input_limits(model, {"images": {"maxPerMessage": 20}})


PROVIDER = ProviderDefinition(id="amazon-bedrock", models=_models, finalize=_finalize)
