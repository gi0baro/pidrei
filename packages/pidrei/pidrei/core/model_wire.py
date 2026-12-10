"""pi-shaped camelCase model wire serde and compat merging.

pi passes raw JS objects around (models.json fragments, pi.dev catalog
entries, ModelsStore JSON); pidrei's `Model`/compat are typed dataclasses, so
the conversions pi gets for free live here. Parsing of full catalog objects is
shared with the vendored-data loader (`pidrei_ai.models_generated`).
"""

import re
from dataclasses import fields
from typing import Any

from pidrei_ai.models_generated import (
    COMPAT_FIELD_PARSERS as _COMPAT_FIELD_PARSERS,
    parse_any_model_dict,
    parse_input_limits,
    parse_model_dict,
)
from pidrei_ai.types import (
    AnthropicAllowedFallbackModel,
    AnthropicMessagesCompat,
    AnyModel,
    BedrockCompat,
    GoogleCompat,
    ImageModel,
    MistralConversationsCompat,
    Model,
    ModelCompat,
    ModelCost,
    ModelCostTier,
    ModelInputLimits,
    OpenAICompletionsCompat,
    OpenAIResponsesCompat,
    SystemOneCompat,
)


__all__ = [
    "compat_to_dict",
    "cost_from_dict",
    "input_limits_to_dict",
    "merge_compat",
    "merge_input_limits",
    "model_to_dict",
    "parse_any_model_dict",
    "parse_compat",
    "parse_input_limits",
    "parse_model_dict",
]

_COMPAT_CLASSES: dict[str, type] = {
    "openai-completions": OpenAICompletionsCompat,
    "openai-responses": OpenAIResponsesCompat,
    "azure-openai-responses": OpenAIResponsesCompat,
    "openai-codex-responses": OpenAIResponsesCompat,
    "anthropic-messages": AnthropicMessagesCompat,
    "bedrock-converse-stream": BedrockCompat,
    "mistral-conversations": MistralConversationsCompat,
    "google-generative-ai": GoogleCompat,
    "google-vertex": GoogleCompat,
    "typesafe-system-one": SystemOneCompat,
    "cloudflare-workers-ai-system-one": SystemOneCompat,
}

# Keys whose acronyms defeat generic conversion, in both directions.
_SPECIAL_TO_SNAKE = {"supportsOpenAIGrammarTools": "supports_openai_grammar_tools"}
_SPECIAL_TO_CAMEL = {snake: camel for camel, snake in _SPECIAL_TO_SNAKE.items()}

# Nested compat objects deep-merged one level by pi's mergeCompat.
_NESTED_COMPAT_KEYS = ("openRouterRouting", "vercelGatewayRouting", "chatTemplateKwargs", "chatTemplateArgs")


def _snake(name: str) -> str:
    special = _SPECIAL_TO_SNAKE.get(name)
    if special is not None:
        return special
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def _camel(name: str) -> str:
    special = _SPECIAL_TO_CAMEL.get(name)
    if special is not None:
        return special
    parts = name.split("_")
    return parts[0] + "".join(part.capitalize() for part in parts[1:])


def parse_compat(api: str, raw: dict[str, Any] | None) -> ModelCompat | None:
    """Build the api-specific compat dataclass from a raw camelCase object.

    Unknown keys are dropped: pi's TypeBox schemas allow extra properties and
    its adapters never read keys outside the typed compat surface, so dropping
    them is observably equivalent. An api with no compat class yields None.
    """
    if raw is None:
        return None
    compat_class = _COMPAT_CLASSES.get(api)
    if compat_class is None:
        return None
    known = {field.name for field in fields(compat_class)}
    kwargs = {}
    for key, value in raw.items():
        name = _snake(key)
        if name in known:
            parser = _COMPAT_FIELD_PARSERS.get(name)
            kwargs[name] = parser(value) if parser is not None else value
    return compat_class(**kwargs)


def _fallback_targets_to_list(targets: list[AnthropicAllowedFallbackModel]) -> list[dict[str, Any]]:
    return [
        {"provider": target.provider, "model": target.model, "cost": _cost_to_dict(target.cost)} for target in targets
    ]


# Inverse of `models_generated._COMPAT_FIELD_PARSERS`: compat fields whose value
# is a nested dataclass rather than a scalar, and so cannot ride the wire as-is.
_COMPAT_FIELD_SERIALIZERS = {"allowed_fallback_models": _fallback_targets_to_list}


def compat_to_dict(compat: ModelCompat | None) -> dict[str, Any]:
    if compat is None:
        return {}
    raw: dict[str, Any] = {}
    for field in fields(compat):
        value = getattr(compat, field.name)
        if value is None:
            continue
        serializer = _COMPAT_FIELD_SERIALIZERS.get(field.name)
        raw[_camel(field.name)] = serializer(value) if serializer is not None else value
    return raw


def merge_compat(api: str, base: ModelCompat | None, override: dict[str, Any] | None) -> ModelCompat | None:
    """Mirror of pi's mergeCompat: shallow merge with one-level deep merge of
    the routing/kwargs objects, operating on the raw camelCase shape."""
    if not override:
        return base
    base_raw = compat_to_dict(base)
    merged = {**base_raw, **override}
    for key in _NESTED_COMPAT_KEYS:
        base_value = base_raw.get(key)
        override_value = override.get(key)
        if isinstance(base_value, dict) or isinstance(override_value, dict):
            merged[key] = {
                **(base_value if isinstance(base_value, dict) else {}),
                **(override_value if isinstance(override_value, dict) else {}),
            }
    return parse_compat(api, merged)


def cost_tiers_from_list(raw_tiers: list[dict[str, Any]]) -> list[ModelCostTier]:
    return [
        ModelCostTier(
            input=tier["input"],
            output=tier["output"],
            cache_read=tier["cacheRead"],
            cache_write=tier["cacheWrite"],
            input_tokens_above=tier["inputTokensAbove"],
        )
        for tier in raw_tiers
    ]


def cost_from_dict(raw: dict[str, Any]) -> ModelCost:
    tiers = cost_tiers_from_list(raw["tiers"]) if raw.get("tiers") else None
    return ModelCost(
        input=raw["input"],
        output=raw["output"],
        cache_read=raw["cacheRead"],
        cache_write=raw["cacheWrite"],
        image_output=raw.get("imageOutput"),
        tiers=tiers,
    )


def _cost_to_dict(cost: ModelCost) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "input": cost.input,
        "output": cost.output,
        "cacheRead": cost.cache_read,
        "cacheWrite": cost.cache_write,
    }
    if cost.image_output is not None:
        raw["imageOutput"] = cost.image_output
    if cost.tiers is not None:
        raw["tiers"] = [
            {
                "inputTokensAbove": tier.input_tokens_above,
                "input": tier.input,
                "output": tier.output,
                "cacheRead": tier.cache_read,
                "cacheWrite": tier.cache_write,
            }
            for tier in cost.tiers
        ]
    return raw


def input_limits_to_dict(limits: ModelInputLimits) -> dict[str, Any]:
    """pi's camelCase `inputLimits` object; None fields are omitted (JS undefined)."""
    raw: dict[str, Any] = {}
    if limits.max_request_bytes is not None:
        raw["maxRequestBytes"] = limits.max_request_bytes
    images = limits.images
    if images is not None:
        raw_images: dict[str, Any] = {}
        if images.resize is not None:
            resize = images.resize
            raw_images["resize"] = {
                key: value
                for key, value in (
                    ("maxWidth", resize.max_width),
                    ("maxHeight", resize.max_height),
                    ("maxBytes", resize.max_bytes),
                    ("jpegQuality", resize.jpeg_quality),
                )
                if value is not None
            }
        if images.max_per_message is not None:
            raw_images["maxPerMessage"] = images.max_per_message
        if images.max_per_request is not None:
            raw_images["maxPerRequest"] = images.max_per_request
        raw["images"] = raw_images
    return raw


def merge_input_limits(base: ModelInputLimits | None, override: dict[str, Any] | None) -> ModelInputLimits | None:
    """pi's `mergeInputLimits`: `images` and `images.resize` merge per key; a
    missing override keeps the base."""
    if not override:
        return base
    base_raw = input_limits_to_dict(base) if base is not None else {}
    base_images = base_raw.get("images") or {}
    merged = {**base_raw, **override}
    override_images = override.get("images")
    if override_images:
        override_resize = override_images.get("resize")
        images = {**base_images, **override_images}
        if override_resize:
            images["resize"] = {**(base_images.get("resize") or {}), **override_resize}
        elif "resize" in base_images:
            images["resize"] = base_images["resize"]
        else:
            images.pop("resize", None)
        merged["images"] = images
    elif "images" in base_raw:
        merged["images"] = base_images
    else:
        merged.pop("images", None)
    return parse_input_limits(merged)


def model_to_dict(model: AnyModel) -> dict[str, Any]:
    """Serialize a model of any type to the pi camelCase wire shape (inverse
    of parse_any_model_dict)."""
    raw: dict[str, Any] = {} if model.type is None else {"type": model.type}
    raw.update(
        {
            "id": model.id,
            "name": model.name,
            "api": model.api,
            "provider": model.provider,
            "baseUrl": model.base_url,
            "input": list(model.input),
            "cost": _cost_to_dict(model.cost),
        }
    )
    if isinstance(model, Model):
        raw["reasoning"] = model.reasoning
        raw["contextWindow"] = model.context_window
        raw["maxTokens"] = model.max_tokens
        if model.prompt_cache is not None:
            raw["promptCache"] = dict(model.prompt_cache)
        if model.thinking_level_map is not None:
            raw["thinkingLevelMap"] = dict(model.thinking_level_map)
        if model.sampling_params is not None:
            raw["samplingParams"] = dict(model.sampling_params)
        if model.sampling_params_by_thinking_level is not None:
            raw["samplingParamsByThinkingLevel"] = {
                level: dict(params) for level, params in model.sampling_params_by_thinking_level.items()
            }
        if model.compat is not None:
            raw["compat"] = compat_to_dict(model.compat)
    elif isinstance(model, ImageModel):
        raw["output"] = list(model.output)
    else:
        raw["contextWindow"] = model.context_window
        if model.compat is not None:
            raw["compat"] = compat_to_dict(model.compat)
    if model.input_limits is not None:
        raw["inputLimits"] = input_limits_to_dict(model.input_limits)
    if model.headers is not None:
        raw["headers"] = dict(model.headers)
    if model.rank is not None:
        raw["rank"] = model.rank
    if model.label is not None:
        raw["label"] = model.label
    return raw
