"""Cloudflare Workers AI (pi: catalog/providers/cloudflare-workers-ai.ts)."""

import copy
from typing import Any

from catalog.define import ChatModel, ProviderContext, ProviderDefinition, models_dev_classifiers, models_dev_models
from catalog.sources.models_dev import ModelsDevModel
from pidrei_ai.api.cloudflare import CLOUDFLARE_WORKERS_AI_BASE_URL, CLOUDFLARE_WORKERS_AI_REST_BASE_URL


# TypeSafe's Jev models on Workers AI, which models.dev does not list: Workers AI has no unauthenticated
# catalog, so they come from Cloudflare's model pages. They take PNG and JPEG images as System One assets.
# https://developers.cloudflare.com/ai/models/typesafe/jev/ (jev-latest)
# and https://developers.cloudflare.com/ai/models/typesafe/jev-1.14.0/
def _jev(model_id: str, name: str) -> dict[str, Any]:
    return {
        "type": "classifier",
        "id": model_id,
        "name": name,
        "api": "cloudflare-workers-ai-system-one",
        "provider": "cloudflare-workers-ai",
        "baseUrl": CLOUDFLARE_WORKERS_AI_REST_BASE_URL,
        "input": ["text", "image"],
        "cost": {"input": 0.042, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "contextWindow": 32000,
        "compat": {"imageInput": "assets"},
    }


_JEV_MODELS = [
    _jev("typesafe/jev", "Jev"),
    _jev("typesafe/jev-1.14.0", "Jev 1.14"),
]

# Images per request each Clef model accepts, which models.dev does not carry: `images.maxItems` in the
# model pages' input schema. Clef Omni also takes audio and video, which classifier contexts do not carry.
# https://developers.cloudflare.com/workers-ai/models/clef-2/, https://developers.cloudflare.com/workers-ai/models/clef/,
# https://developers.cloudflare.com/workers-ai/models/clef-flash/, https://developers.cloudflare.com/workers-ai/models/clef-omni/
_CLEF_MAX_IMAGES: dict[str, int] = {
    "@cf/cloudflare/clef-2": 32,
    "@cf/cloudflare/clef": 4,
    "@cf/cloudflare/clef-flash": 4,
    "@cf/cloudflare/clef-omni": 4,
}


def _map_clef(model: dict[str, Any], _source: ModelsDevModel) -> dict[str, Any] | None:
    # Other decision models on Workers AI may take images in another form.
    if not model["id"].startswith("@cf/cloudflare/clef"):
        return None
    # models.dev lists 65,536; Cloudflare's page lists 64,000.
    if model["id"] == "@cf/cloudflare/clef-omni":
        model["contextWindow"] = 64000
    max_per_request = _CLEF_MAX_IMAGES.get(model["id"])
    if max_per_request:
        model["inputLimits"] = {"images": {"maxPerRequest": max_per_request}}
    return model


def _clef_models(ctx: ProviderContext) -> list[dict[str, Any]]:
    """Clef models from models.dev. They take PNG, JPEG, or WebP images as an `images` list of data URLs."""
    return models_dev_classifiers(
        ctx,
        "cloudflare-workers-ai",
        api="cloudflare-workers-ai-system-one",
        protocol="workers-ai-run",
        # models.dev lists the full /ai/run URL; the API appends "run" itself.
        base_url=CLOUDFLARE_WORKERS_AI_REST_BASE_URL,
        compat={"imageInput": "images"},
        map_model=_map_clef,
    )


# These models reject null content when an assistant message contains only tool calls.
_NON_NULL_ASSISTANT_CONTENT_MODELS = frozenset(
    {
        "@cf/ibm-granite/granite-4.0-h-micro",
        "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        "@cf/openai/gpt-oss-120b",
        "@cf/openai/gpt-oss-20b",
    }
)


def _map_model(model: ChatModel, _source: ModelsDevModel) -> ChatModel:
    if model["id"] in _NON_NULL_ASSISTANT_CONTENT_MODELS:
        model["compat"] = {**(model.get("compat") or {}), "requiresNonNullAssistantContent": True}
    return model


def _models(ctx: ProviderContext) -> list[ChatModel]:
    return models_dev_models(
        ctx,
        "cloudflare-workers-ai",
        api="openai-completions",
        base_url=CLOUDFLARE_WORKERS_AI_BASE_URL,
        compat={"sendSessionAffinityHeaders": True},
        map_model=_map_model,
    )


def _classifiers(ctx: ProviderContext) -> list[dict[str, Any]]:
    return [*_clef_models(ctx), *copy.deepcopy(_JEV_MODELS)]


PROVIDER = ProviderDefinition(
    id="cloudflare-workers-ai",
    models=_models,
    classifiers=_classifiers,
    compat={
        "openai-completions": {
            "supportsStore": False,
            "supportsStrictMode": True,
            "supportsLongCacheRetention": False,
        },
    },
)
