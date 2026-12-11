"""Port of pi's builtin provider aggregate (packages/ai/src/providers/all.ts).

Provider factories join `builtin_providers()` as their adapters land
(initial port); the catalog reads (`get_builtin_model`/`get_builtin_models`) cover
every provider present in the vendored data regardless.
"""

import json
from collections.abc import Awaitable
from datetime import datetime
from importlib import resources

import tonio.colored as tonio

from pidrei_ai.models_generated import CLASSIFIER_MODELS, IMAGE_MODELS, MODELS
from pidrei_ai.providers.amazon_bedrock import amazon_bedrock_provider
from pidrei_ai.providers.ant_ling import ant_ling_provider
from pidrei_ai.providers.anthropic import anthropic_provider
from pidrei_ai.providers.azure import azure_provider
from pidrei_ai.providers.baseten import baseten_provider
from pidrei_ai.providers.cerebras import cerebras_provider
from pidrei_ai.providers.cloudflare_ai_gateway import cloudflare_ai_gateway_provider
from pidrei_ai.providers.cloudflare_workers_ai import cloudflare_workers_ai_provider
from pidrei_ai.providers.deepseek import deepseek_provider
from pidrei_ai.providers.fireworks import fireworks_provider
from pidrei_ai.providers.github_copilot import github_copilot_provider
from pidrei_ai.providers.google import google_provider
from pidrei_ai.providers.google_ai_ultra import google_ai_ultra_provider  # noqa: F401 - exported, as pi's all.ts
from pidrei_ai.providers.google_vertex import google_vertex_provider
from pidrei_ai.providers.groq import groq_provider
from pidrei_ai.providers.huggingface import huggingface_provider
from pidrei_ai.providers.kimi_coding import kimi_coding_provider
from pidrei_ai.providers.meta import meta_provider
from pidrei_ai.providers.minimax import minimax_provider
from pidrei_ai.providers.minimax_cn import minimax_cn_provider
from pidrei_ai.providers.mistral import mistral_provider
from pidrei_ai.providers.moonshotai import moonshotai_provider
from pidrei_ai.providers.moonshotai_cn import moonshotai_cn_provider
from pidrei_ai.providers.nvidia import nvidia_provider
from pidrei_ai.providers.openai import openai_provider
from pidrei_ai.providers.openai_codex import openai_codex_provider
from pidrei_ai.providers.opencode import opencode_provider
from pidrei_ai.providers.opencode_go import opencode_go_provider
from pidrei_ai.providers.openrouter import openrouter_provider
from pidrei_ai.providers.qwen_token_plan import qwen_token_plan_provider
from pidrei_ai.providers.qwen_token_plan_cn import qwen_token_plan_cn_provider
from pidrei_ai.providers.qwen_token_plan_individual import qwen_token_plan_individual_provider
from pidrei_ai.providers.qwen_token_plan_individual_cn import qwen_token_plan_individual_cn_provider
from pidrei_ai.providers.together import together_provider
from pidrei_ai.providers.typesafe import typesafe_provider
from pidrei_ai.providers.vercel_ai_gateway import vercel_ai_gateway_provider
from pidrei_ai.providers.xai import xai_provider
from pidrei_ai.providers.xiaomi import xiaomi_provider
from pidrei_ai.providers.xiaomi_token_plan_ams import xiaomi_token_plan_ams_provider
from pidrei_ai.providers.xiaomi_token_plan_cn import xiaomi_token_plan_cn_provider
from pidrei_ai.providers.xiaomi_token_plan_sgp import xiaomi_token_plan_sgp_provider
from pidrei_ai.providers.zai import zai_provider
from pidrei_ai.providers.zai_coding_cn import zai_coding_cn_provider
from pidrei_ai.registry import Models, Provider, create_models
from pidrei_ai.types import AnyModel, ClassifierModel, ImageModel, Model


def _find[TModel: Model | ImageModel | ClassifierModel](models: list[TModel], model_id: str) -> TModel | None:
    for model in models:
        if model.id == model_id:
            return model
    return None


def get_builtin_model(provider: str, model_id: str) -> Model | None:
    """Read of one generated built-in chat model."""
    return _find(MODELS.get(provider, []), model_id)


def get_builtin_image_model(provider: str, model_id: str) -> ImageModel | None:
    """Read of one generated built-in image model."""
    return _find(IMAGE_MODELS.get(provider, []), model_id)


def get_builtin_classifier_model(provider: str, model_id: str) -> ClassifierModel | None:
    """Read of one generated built-in classifier model."""
    return _find(CLASSIFIER_MODELS.get(provider, []), model_id)


def get_builtin_models(provider: str) -> list[Model]:
    return list(MODELS.get(provider, []))


def get_builtin_image_models(provider: str) -> list[ImageModel]:
    return list(IMAGE_MODELS.get(provider, []))


def get_builtin_classifier_models(provider: str) -> list[ClassifierModel]:
    return list(CLASSIFIER_MODELS.get(provider, []))


def get_all_builtin_models(provider: str) -> list[AnyModel]:
    return [
        *get_builtin_models(provider),
        *get_builtin_image_models(provider),
        *get_builtin_classifier_models(provider),
    ]


def get_builtin_providers() -> list[str]:
    return list(MODELS.keys())


def _read_generated_at() -> int | None:
    manifest_path = resources.files("pidrei_ai.providers") / "data" / "_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return int(datetime.fromisoformat(manifest["generatedAt"]).timestamp() * 1000)
    except Exception:
        return None


def get_builtin_model_data_generated_at() -> Awaitable[int | None]:
    """Generation timestamp (ms) shared by all built-in provider catalogs.

    A `Traversable` cannot be awaited, so the read is gated with
    `spawn_blocking` rather than routed through `fs`. Unlike the catalog
    modules, which load at import, this runs on every `await ModelRuntime()`.

    Sync, returning the awaitable: `async def ...: return await ...` would add
    a coroutine frame for nothing.
    """
    return tonio.spawn_blocking(_read_generated_at)


def builtin_providers() -> list[Provider]:
    """All built-in providers, freshly constructed, in pi's order, except
    `google-ai-ultra`, which needs the app's own Google client (see
    `google_ai_ultra_provider`).

    Complete except for pi's `radius`, deliberately dropped (initial port):
    it is a pi-specific service that does nothing without pi's own credentials.
    """
    return [
        amazon_bedrock_provider(),
        ant_ling_provider(),
        anthropic_provider(),
        azure_provider(),
        baseten_provider(),
        cerebras_provider(),
        cloudflare_ai_gateway_provider(),
        cloudflare_workers_ai_provider(),
        deepseek_provider(),
        fireworks_provider(),
        github_copilot_provider(),
        google_provider(),
        google_vertex_provider(),
        groq_provider(),
        huggingface_provider(),
        kimi_coding_provider(),
        meta_provider(),
        minimax_provider(),
        minimax_cn_provider(),
        mistral_provider(),
        moonshotai_provider(),
        moonshotai_cn_provider(),
        nvidia_provider(),
        openai_provider(),
        openai_codex_provider(),
        opencode_provider(),
        opencode_go_provider(),
        openrouter_provider(),
        qwen_token_plan_provider(),
        qwen_token_plan_cn_provider(),
        qwen_token_plan_individual_provider(),
        qwen_token_plan_individual_cn_provider(),
        together_provider(),
        typesafe_provider(),
        vercel_ai_gateway_provider(),
        xai_provider(),
        xiaomi_provider(),
        xiaomi_token_plan_ams_provider(),
        xiaomi_token_plan_cn_provider(),
        xiaomi_token_plan_sgp_provider(),
        zai_provider(),
        zai_coding_cn_provider(),
    ]


def builtin_models(**options) -> Models:
    """A `Models` collection with every built-in provider registered."""
    models = create_models(**options)
    for provider in builtin_providers():
        models.set_provider(provider)
    return models
