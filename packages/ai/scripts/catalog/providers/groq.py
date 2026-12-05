"""Groq (pi: catalog/providers/groq.ts)."""

from catalog.define import ChatModel, ProviderContext, ProviderDefinition, models_dev_models


def _models(ctx: ProviderContext) -> list[ChatModel]:
    return models_dev_models(
        ctx,
        "groq",
        api="openai-completions",
        base_url="https://api.groq.com/openai/v1",
        # models.dev has marked Groq models deprecated only after Groq shut them down, then deletes
        # them weeks later, e.g. llama-3.3-70b-versatile: shut down 2026-08-16, marked 2026-10-21.
        skip_deprecated=True,
    )


PROVIDER = ProviderDefinition(
    id="groq",
    models=_models,
    # Groq enforces strict schemas only for response_format, not for tool calls: it validates generated tool arguments
    # against the schema without constraining them, so strict tools turn omitted optional arguments into 400 errors.
    compat={"openai-completions": {"supportsStrictMode": False}},
)
