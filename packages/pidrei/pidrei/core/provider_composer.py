"""Mirror of pi coding-agent src/core/provider-composer.ts.

Extension provider configs (`ProviderConfigInput`) are camelCase dicts, like
pi's registerProvider objects: key presence carries the defined-vs-undefined
merge semantics. The extension OAuth hook is the `ExtensionOAuthConfig`
dataclass. A config's `models` entries are chat, image, or classifier model
definitions by their `type` (omitted means "chat"); `images` and
`classifiers` map an api to its implementation (an object with
`generate_images` / `classify`), like `create_provider`'s.

pi's global compat API registry (`getApiProvider`) is unported; the fallback
dispatch looks a chat api up in the fixed table of pidrei-ai's lazy adapter
wrappers instead. Image and classifier apis have pi's registries, which their
`register_builtins` modules fill when this module imports them.

A config's optional ``streamSimple`` handler
(``(model, context, options) -> AssistantMessageEventStream``) carries the same
contract as the built-in providers: it must invoke ``options.on_payload`` before
sending the provider request and use any replacement payload it returns, and it
must invoke ``options.on_response`` after receiving the response and before
consuming its body. It may await ``options.on_provider_stream_event(data,
model)`` with parsed stream events before normalization; the data is
adapter-owned and must be treated as read-only. ``api`` is required alongside
it.
"""

from collections.abc import Awaitable
from dataclasses import dataclass, replace
from typing import Any

from pidrei_ai.api.anthropic_messages_lazy import anthropic_messages_api
from pidrei_ai.api.azure_openai_responses_lazy import azure_openai_responses_api
from pidrei_ai.api.bedrock_converse_stream_lazy import bedrock_converse_stream_api
from pidrei_ai.api.google_generative_ai_lazy import google_generative_ai_api
from pidrei_ai.api.google_interactions_lazy import google_interactions_api
from pidrei_ai.api.google_vertex_lazy import google_vertex_api
from pidrei_ai.api.lazy import LazyApi, _cancel_of, call_stream_into, lazy_stream
from pidrei_ai.api.mistral_conversations_lazy import mistral_conversations_api
from pidrei_ai.api.openai_codex_responses_lazy import openai_codex_responses_api
from pidrei_ai.api.openai_completions_lazy import openai_completions_api
from pidrei_ai.api.openai_responses_lazy import openai_responses_api
from pidrei_ai.auth.types import (
    ApiKeyAuth,
    ApiKeyCredential,
    AuthCheck,
    AuthContext,
    AuthEvent,
    AuthInteraction,
    AuthPrompt,
    AuthResult,
    LoginOptions,
    ModelAuth,
    OAuthAuth,
    OAuthCredential,
    ProviderAuth,
)
from pidrei_ai.classifier_api_registry import get_classifier_api_provider
from pidrei_ai.images_api_registry import get_images_api_provider
from pidrei_ai.providers.classifiers import register_builtins as _classifiers  # noqa: F401 - registers on import
from pidrei_ai.providers.images import register_builtins as _images  # noqa: F401 - registers on import
from pidrei_ai.registry import ModelsPublication, Provider, RefreshModelsContext
from pidrei_ai.types import (
    AnyModel,
    AssistantImages,
    ClassifierContext,
    ClassifierModel,
    ClassifierOptions,
    ClassifierResult,
    ImageModel,
    ImagesContext,
    ImagesOptions,
    Model,
    ModelCost,
    ModelType,
    SamplingParamsByThinkingLevel,
    TranscriptContext,
)
from pidrei_ai.utils.model_operations import (
    classifier_error_result,
    get_model_type,
    image_error_result,
    is_model_type,
)
from pidrei_ai.utils.tasks import gather

from .model_config import ModelConfig
from .model_wire import (
    cost_from_dict,
    cost_tiers_from_list,
    merge_compat,
    merge_input_limits,
    parse_compat,
    parse_input_limits,
)
from .resolve_config_value import (
    clear_config_value_cache,
    get_config_value_env_var_names,
    is_command_config_value,
    is_config_value_configured,
    resolve_config_value_or_throw,
    resolve_headers_or_throw,
)


type ProviderConfigInput = dict[str, Any]


@dataclass(slots=True, kw_only=True)
class ExtensionOAuthConfig:
    """Extension-supplied legacy OAuth hooks (pi's ExtensionOAuthConfig)."""

    name: str
    login: Any
    refresh_token: Any
    get_api_key: Any
    # Whether access through this auth method is backed by a provider subscription.
    is_subscription: bool | None = None
    # Deprecated: retained for extension source compatibility; ignored by canonical auth flows.
    uses_callback_server: bool = False
    modify_models: Any = None


@dataclass(slots=True)
class OAuthLoginCallbacks:
    """Callback surface handed to ExtensionOAuthConfig.login."""

    on_auth: Any
    on_device_code: Any
    on_prompt: Any
    on_progress: Any
    on_manual_code_input: Any
    on_select: Any
    cancel: Any = None


@dataclass(slots=True)
class AuthStatus:
    """Whether and how a provider has auth. `configured: False` with `source: "stored"` is a stored credential that does not resolve."""

    configured: bool
    source: str | None = None
    label: str | None = None


@dataclass(slots=True)
class CompatibilityRequestConfig:
    auth_header: bool
    headers: dict[str, str | None] | None = None


clear_api_key_cache = clear_config_value_cache


def _get_all_provider_models(provider: Provider | None) -> list[AnyModel]:
    """pi: `provider.getAllModels?.() ?? provider.getModels()`, `[]` without a provider."""
    if provider is None:
        return []
    get_all_models = provider.get_all_models
    return get_all_models() if get_all_models is not None else provider.get_models()


def _nn(*values: Any) -> Any:
    """JS `??` chain: first non-None value."""
    for value in values:
        if value is not None:
            return value
    return None


def _to_oauth_credential(value: Any) -> OAuthCredential:
    if isinstance(value, OAuthCredential):
        return value
    extra = {key: item for key, item in value.items() if key not in ("type", "refresh", "access", "expires")}
    return OAuthCredential(refresh=value["refresh"], access=value["access"], expires=value["expires"], extra=extra)


# pi's `BUILTIN_APIS` (compat.ts), without the unported `pi-messages`. The adapters load on first use.
_BUILTIN_CHAT_APIS: dict[str, LazyApi] = {
    "anthropic-messages": anthropic_messages_api(),
    "openai-completions": openai_completions_api(),
    "openai-responses": openai_responses_api(),
    "openai-codex-responses": openai_codex_responses_api(),
    "azure-openai-responses": azure_openai_responses_api(),
    "google-generative-ai": google_generative_ai_api(),
    "google-vertex": google_vertex_api(),
    "google-interactions": google_interactions_api(),
    "mistral-conversations": mistral_conversations_api(),
    "bedrock-converse-stream": bedrock_converse_stream_api(),
}


def _get_api_provider(api: str) -> LazyApi | None:
    return _BUILTIN_CHAT_APIS.get(api)


def _model_cost(value: Any) -> ModelCost:
    if isinstance(value, ModelCost):
        return value
    return cost_from_dict(value)


def _model_compat(api: str, value: Any) -> Any:
    if value is None or not isinstance(value, dict):
        return value
    return parse_compat(api, value)


def _merge_sampling_params_by_thinking_level(
    base: SamplingParamsByThinkingLevel | None, override: SamplingParamsByThinkingLevel | None
) -> SamplingParamsByThinkingLevel | None:
    # pi's `if (!override)` / `if (params)`: an empty object is truthy, so only absence skips.
    if override is None:
        return base
    merged = dict(base or {})
    for level in ("off", "minimal", "low", "medium", "high", "xhigh", "max"):
        params = override.get(level)
        if params is not None:
            merged[level] = {**((base or {}).get(level) or {}), **params}
    return merged


def _apply_model_overrides(model: AnyModel, config: dict[str, Any] | None) -> AnyModel:
    """Applies the override for `model` from the map of its type: `modelOverrides` for chat models,
    `imageModelOverrides` and `classifierModelOverrides` for the others."""
    model_type = get_model_type(model)
    override = _model_overrides_of(config, model_type).get(model.id)
    if override is None:
        return model
    if model_type == "image":
        return _apply_image_model_override(model, override)
    if model_type == "classifier":
        return _apply_classifier_model_override(model, override)
    return apply_model_override(model, override) if model_type == "chat" else model


def _model_overrides_of(config: dict[str, Any] | None, model_type: ModelType) -> dict[str, dict[str, Any]]:
    key = {"image": "imageModelOverrides", "classifier": "classifierModelOverrides"}.get(model_type, "modelOverrides")
    return (config.get(key) if config else None) or {}


def _shared_override(model: AnyModel, override: dict[str, Any]) -> dict[str, Any]:
    """The override fields every model type has. Object fields merge with the model's value field by field."""
    override_cost = override.get("cost")
    if override_cost:
        tiers_raw = override_cost.get("tiers")
        cost = ModelCost(
            input=_nn(override_cost.get("input"), model.cost.input),
            output=_nn(override_cost.get("output"), model.cost.output),
            cache_read=_nn(override_cost.get("cacheRead"), model.cost.cache_read),
            cache_write=_nn(override_cost.get("cacheWrite"), model.cost.cache_write),
            image_output=_nn(override_cost.get("imageOutput"), model.cost.image_output),
            tiers=cost_tiers_from_list(tiers_raw) if tiers_raw is not None else model.cost.tiers,
        )
    else:
        cost = model.cost
    return {
        "name": _nn(override.get("name"), model.name),
        "input": list(_nn(override.get("input"), model.input)),
        "input_limits": merge_input_limits(model.input_limits, override.get("inputLimits")),
        "cost": cost,
    }


def _apply_image_model_override(model: ImageModel, override: dict[str, Any]) -> ImageModel:
    return replace(model, **_shared_override(model, override), output=list(_nn(override.get("output"), model.output)))


def _apply_classifier_model_override(model: ClassifierModel, override: dict[str, Any]) -> ClassifierModel:
    return replace(
        model,
        **_shared_override(model, override),
        context_window=_nn(override.get("contextWindow"), model.context_window),
        compat=merge_compat(model.api, model.compat, override.get("compat")),
    )


def apply_model_override(model: Model, override: dict[str, Any]) -> Model:
    override_map = override.get("thinkingLevelMap")
    return replace(
        model,
        **_shared_override(model, override),
        reasoning=_nn(override.get("reasoning"), model.reasoning),
        thinking_level_map={**(model.thinking_level_map or {}), **override_map}
        if override_map
        else model.thinking_level_map,
        prompt_cache={**(model.prompt_cache or {}), **override["promptCache"]}
        if override.get("promptCache")
        else model.prompt_cache,
        context_window=_nn(override.get("contextWindow"), model.context_window),
        max_tokens=_nn(override.get("maxTokens"), model.max_tokens),
        sampling_params={**(model.sampling_params or {}), **override["samplingParams"]}
        if override.get("samplingParams") is not None
        else model.sampling_params,
        sampling_params_by_thinking_level=_merge_sampling_params_by_thinking_level(
            model.sampling_params_by_thinking_level, override.get("samplingParamsByThinkingLevel")
        ),
        compat=merge_compat(model.api, model.compat, override.get("compat")),
    )


def _model_from_json(
    provider_id: str,
    definition: dict[str, Any],
    provider_config: dict[str, Any],
    models: list[AnyModel],
    extension: ProviderConfigInput | None,
) -> AnyModel:
    """Builds the model a models entry declares. `models` are the provider's models so far, for defaults."""
    if definition.get("type") in ("image", "classifier"):
        return _non_chat_model_from_json(provider_id, definition, provider_config, models, extension)
    defaults = _find_model_defaults(
        models, "chat", definition["id"], _nn(definition.get("api"), provider_config.get("api"))
    )
    api = _nn(definition.get("api"), provider_config.get("api"), defaults.api if defaults else None)
    if not api:
        raise Exception(
            f'Provider {provider_id}, model {definition["id"]}: no "api" specified. Set at provider or model level.'
        )
    _check_api_type(provider_id, definition["id"], "chat", api, extension)
    base_url = _nn(definition.get("baseUrl"), provider_config.get("baseUrl"), defaults.base_url if defaults else None)
    if not base_url:
        raise Exception(f'Provider {provider_id}: "baseUrl" is required when defining custom models.')
    if definition.get("contextWindow") is not None and definition["contextWindow"] <= 0:
        raise Exception(f"Provider {provider_id}, model {definition['id']}: invalid contextWindow")
    if definition.get("maxTokens") is not None and definition["maxTokens"] <= 0:
        raise Exception(f"Provider {provider_id}, model {definition['id']}: invalid maxTokens")
    return Model(
        **_shared_definition_fields(provider_id, definition, base_url),
        api=api,
        reasoning=_nn(definition.get("reasoning"), False),
        thinking_level_map=definition.get("thinkingLevelMap"),
        prompt_cache=definition.get("promptCache"),
        context_window=_nn(definition.get("contextWindow"), 128000),
        max_tokens=_nn(definition.get("maxTokens"), 16384),
        sampling_params=definition.get("samplingParams"),
        sampling_params_by_thinking_level=definition.get("samplingParamsByThinkingLevel"),
        compat=merge_compat(api, parse_compat(api, provider_config.get("compat")), definition.get("compat")),
    )


def _non_chat_model_from_json(
    provider_id: str,
    definition: dict[str, Any],
    provider_config: dict[str, Any],
    models: list[AnyModel],
    extension: ProviderConfigInput | None,
) -> AnyModel:
    """Builds an image or classifier model. Its api and baseUrl come from the entry or provider config, or from
    the model of the same type and ID it replaces; never from another model, which a catalog refresh may drop."""
    model_type: ModelType = definition["type"]
    replaced = next(
        (model for model in models if is_model_type(model, model_type) and model.id == definition["id"]), None
    )
    api = _nn(definition.get("api"), replaced.api if replaced else None)
    if not api:
        raise Exception(
            f'Provider {provider_id}, model {definition["id"]}: no "api" specified. Set it on the {model_type} model.'
        )
    _check_api_type(provider_id, definition["id"], model_type, api, extension)
    base_url = _nn(definition.get("baseUrl"), provider_config.get("baseUrl"), replaced.base_url if replaced else None)
    if not base_url:
        raise Exception(
            f'Provider {provider_id}, model {definition["id"]}: no "baseUrl" specified. '
            "Set it on the model or the provider."
        )
    shared = _shared_definition_fields(provider_id, definition, base_url)
    if model_type == "image":
        return ImageModel(**shared, api=api, output=list(_nn(definition.get("output"), ["image"])))
    return ClassifierModel(
        **shared,
        api=api,
        context_window=definition["contextWindow"],
        compat=merge_compat(
            api, parse_compat(api, _system_one_compat(provider_config.get("compat"))), definition.get("compat")
        ),
    )


def _shared_definition_fields(provider_id: str, definition: dict[str, Any], base_url: str) -> dict[str, Any]:
    return {
        "id": definition["id"],
        "name": _nn(definition.get("name"), definition["id"]),
        "provider": provider_id,
        "base_url": base_url,
        "input": list(_nn(definition.get("input"), ["text"])),
        "input_limits": parse_input_limits(definition["inputLimits"]) if definition.get("inputLimits") else None,
        "cost": _model_cost(definition["cost"]) if definition.get("cost") else ModelCost(0, 0, 0, 0),
        "headers": None,
    }


def _system_one_compat(compat: dict[str, Any] | None) -> dict[str, Any] | None:
    """The System One fields of a provider's compat, the only ones classifier models read; None without any."""
    # The provider compat is the union of every API's compat; these two fields are System One's.
    fields = {key: compat[key] for key in ("imageInput", "sendImageOptInHeader") if key in compat} if compat else {}
    return fields or None


def _check_api_type(
    provider_id: str, model_id: str, model_type: ModelType, api: str, extension: ProviderConfigInput | None
) -> None:
    """Rejects a model whose api is a built-in API of another model type, unless the extension implements it
    for this type: `{ "type": "image", "api": "typesafe-system-one" }` could never generate an image."""
    config = extension or {}

    def implements_for(candidate: ModelType) -> bool:
        if candidate == "chat":
            return _get_api_provider(api) is not None or (
                config.get("streamSimple") is not None and config.get("api") == api
            )
        if candidate == "image":
            return get_images_api_provider(api) is not None or (config.get("images") or {}).get(api) is not None
        return get_classifier_api_provider(api) is not None or (config.get("classifiers") or {}).get(api) is not None

    if implements_for(model_type):
        return
    candidates: tuple[ModelType, ...] = ("chat", "image", "classifier")
    other_type = next(
        (candidate for candidate in candidates if candidate != model_type and implements_for(candidate)), None
    )
    if other_type is None:
        return
    kind = "an image" if other_type == "image" else f"a {other_type}"
    fix = 'Remove "type" or set it to "chat"' if other_type == "chat" else f'Set "type": "{other_type}"'
    raise Exception(f'Provider {provider_id}, model {model_id}: "{api}" is {kind} API. {fix}.')


def apply_models_json(
    provider_id: str,
    base_models: list[AnyModel],
    config: dict[str, Any] | None,
    extension: ProviderConfigInput | None,
) -> list[AnyModel]:
    if not config:
        return list(base_models)
    has_overrides = any(
        config.get(key) for key in ("modelOverrides", "imageModelOverrides", "classifierModelOverrides")
    )
    if (
        not config.get("models")
        and not config.get("baseUrl")
        and not config.get("headers")
        and not config.get("compat")
        and not has_overrides
        and not config.get("apiKey")
        and "authHeader" not in config
    ):
        raise Exception(
            f'Provider {provider_id}: must specify "baseUrl", "headers", "compat", "modelOverrides", '
            '"imageModelOverrides", "classifierModelOverrides", or "models".'
        )

    # Classifier APIs read their own compat fields, such as how a System One service takes images.
    compat_by_type = {"chat": config.get("compat"), "classifier": _system_one_compat(config.get("compat"))}
    models = []
    for model in base_models:
        base_url = _nn(config.get("baseUrl"), model.base_url)
        compat = compat_by_type.get(get_model_type(model))
        if compat:
            models.append(replace(model, base_url=base_url, compat=merge_compat(model.api, model.compat, compat)))
        else:
            models.append(replace(model, base_url=base_url))
    for definition in config.get("models") or []:
        model_type = _nn(definition.get("type"), "chat")
        existing_index = next(
            (i for i, model in enumerate(models) if is_model_type(model, model_type) and model.id == definition["id"]),
            -1,
        )
        model = _model_from_json(provider_id, definition, config, models, extension)
        if existing_index >= 0:
            models[existing_index] = model
        else:
            models.append(model)
    return models


def _find_model_defaults(
    models: list[AnyModel], model_type: ModelType, model_id: str, api: str | None
) -> AnyModel | None:
    """The provider model a new definition takes missing fields from: same type and ID, else same api, else any."""
    candidates = [model for model in models if is_model_type(model, model_type)]
    return (
        next((model for model in candidates if model.id == model_id), None)
        or (next((model for model in candidates if model.api == api), None) if api else None)
        or (
            next((model for model in candidates if model.api == "openai-completions"), None)
            if model_type == "chat"
            else None
        )
        or (candidates[0] if candidates else None)
    )


def _extension_model_from_definition(
    provider_id: str,
    models: list[AnyModel],
    config: ProviderConfigInput,
    definition: dict[str, Any],
) -> AnyModel:
    model_type = _nn(definition.get("type"), "chat")
    defaults = _find_model_defaults(models, model_type, definition["id"], definition.get("api"))
    api = _nn(
        definition.get("api"),
        config.get("api") if model_type == "chat" else None,
        defaults.api if defaults else None,
    )
    if not api:
        level = " or provider level" if model_type == "chat" else ""
        raise Exception(
            f'Provider {provider_id}, model {definition["id"]}: no "api" specified. Set it at model level{level}.'
        )
    _check_api_type(provider_id, definition["id"], model_type, api, config)
    base_url = _nn(definition.get("baseUrl"), config.get("baseUrl"), defaults.base_url if defaults else None)
    if not base_url:
        raise Exception(f'Provider {provider_id}: "baseUrl" is required when defining custom models.')
    name = _nn(definition.get("name"), definition["id"])
    model_input = list(_nn(definition.get("input"), ["text"]))
    input_limits = parse_input_limits(definition["inputLimits"]) if definition.get("inputLimits") else None
    cost = _model_cost(definition["cost"]) if definition.get("cost") else ModelCost(0, 0, 0, 0)
    if definition.get("type") == "image":
        return ImageModel(
            id=definition["id"],
            name=name,
            api=api,
            provider=provider_id,
            base_url=base_url,
            input=model_input,
            output=list(_nn(definition.get("output"), ["image"])),
            cost=cost,
            input_limits=input_limits,
            headers=None,
            rank=definition.get("rank"),
            label=definition.get("label"),
        )
    if definition.get("type") == "classifier":
        return ClassifierModel(
            id=definition["id"],
            name=name,
            api=api,
            provider=provider_id,
            base_url=base_url,
            input=model_input,
            cost=cost,
            context_window=_nn(definition.get("contextWindow"), 128000),
            input_limits=input_limits,
            headers=None,
            rank=definition.get("rank"),
            label=definition.get("label"),
            compat=_model_compat(api, definition.get("compat")),
        )
    return Model(
        id=definition["id"],
        name=name,
        api=api,
        provider=provider_id,
        base_url=base_url,
        reasoning=_nn(definition.get("reasoning"), False),
        thinking_level_map=definition.get("thinkingLevelMap"),
        input=model_input,
        input_limits=input_limits,
        cost=cost,
        prompt_cache=definition.get("promptCache"),
        context_window=_nn(definition.get("contextWindow"), 128000),
        max_tokens=_nn(definition.get("maxTokens"), 16384),
        sampling_params=definition.get("samplingParams"),
        sampling_params_by_thinking_level=definition.get("samplingParamsByThinkingLevel"),
        headers=None,
        rank=definition.get("rank"),
        label=definition.get("label"),
        compat=_model_compat(api, definition.get("compat")),
        type=definition.get("type"),
    )


def apply_extension(
    provider_id: str,
    models: list[AnyModel],
    config: ProviderConfigInput | None,
) -> list[AnyModel]:
    if not config:
        return list(models)
    # pi: `!config.models`. An empty list is a list: the provider then has no models.
    if config.get("models") is None:
        if config.get("baseUrl"):
            return [replace(model, base_url=config["baseUrl"]) for model in models]
        return list(models)
    return [
        _extension_model_from_definition(provider_id, models, config, definition) for definition in config["models"]
    ]


def adapt_oauth(config: ExtensionOAuthConfig) -> OAuthAuth:
    async def login(interaction: AuthInteraction, options: LoginOptions | None = None) -> OAuthCredential:
        def notify_event(type: str, info: dict[str, Any]) -> None:
            interaction.notify(AuthEvent(type=type, **info))

        async def on_prompt(prompt: dict[str, Any]) -> str:
            return await interaction.prompt(AuthPrompt(type="text", **prompt))

        async def on_manual_code_input() -> str:
            return await interaction.prompt(AuthPrompt(type="manual_code", message="Paste the authorization code"))

        async def on_select(prompt: dict[str, Any]) -> str:
            return await interaction.prompt(AuthPrompt(type="select", **prompt))

        callbacks = OAuthLoginCallbacks(
            on_auth=lambda info: notify_event("auth_url", info),
            on_device_code=lambda info: notify_event("device_code", info),
            on_prompt=on_prompt,
            on_progress=lambda message: interaction.notify(AuthEvent(type="progress", message=message)),
            on_manual_code_input=on_manual_code_input,
            on_select=on_select,
            cancel=interaction.cancel,
        )
        return _to_oauth_credential(await config.login(callbacks))

    async def refresh(credential: OAuthCredential, cancel: Any) -> OAuthCredential:
        return _to_oauth_credential(await config.refresh_token(credential, cancel))

    async def to_auth(credential: OAuthCredential) -> ModelAuth:
        return ModelAuth(api_key=config.get_api_key(credential))

    return OAuthAuth(
        name=config.name, is_subscription=config.is_subscription, login=login, refresh=refresh, to_auth=to_auth
    )


def _with_configured_auth(auth: ModelAuth, headers: dict[str, str] | None, auth_header: bool) -> ModelAuth:
    merged: dict[str, str | None] | None = (
        {**(auth.headers or {}), **(headers or {})} if auth.headers or headers else None
    )
    if auth_header:
        if not auth.api_key:
            raise Exception("authHeader requires a resolved API key")
        merged = {**(merged or {}), "Authorization": f"Bearer {auth.api_key}"}
    return replace(auth, headers=merged)


def _configured_api_key(config: dict[str, Any] | None, extension: ProviderConfigInput | None) -> str | None:
    return _nn(extension.get("apiKey") if extension else None, config.get("apiKey") if config else None)


def _configured_headers(config: dict[str, Any] | None, extension: ProviderConfigInput | None) -> dict[str, str] | None:
    config_headers = config.get("headers") if config else None
    extension_headers = extension.get("headers") if extension else None
    if not config_headers and not extension_headers:
        return None
    return {**(config_headers or {}), **(extension_headers or {})}


async def _config_context_env(
    values: list[str],
    ctx: AuthContext,
    explicit: dict[str, str] | None = None,
) -> dict[str, str] | None:
    env = dict(explicit or {})
    names: list[str] = []
    for value in values:
        for name in get_config_value_env_var_names(value):
            if name not in names:
                names.append(name)
    missing = [name for name in names if env.get(name) is None]
    for name, value in zip(missing, await gather(*(ctx.env(name) for name in missing)), strict=True):
        if value is not None:
            env[name] = value
    return env if env else None


def compose_api_key_auth(
    provider_id: str,
    base: Provider | None,
    config: dict[str, Any] | None,
    extension: ProviderConfigInput | None,
) -> ApiKeyAuth | None:
    inherited = base.auth.api_key if base is not None else None
    raw_key = _configured_api_key(config, extension)
    oauth = _nn(extension.get("oauth") if extension else None, base.auth.oauth if base is not None else None)
    # OAuth-only providers get no fabricated API-key login method.
    if inherited is None and raw_key is None and oauth is not None:
        return None
    raw_headers = _configured_headers(config, extension)
    auth_header = _nn(
        extension.get("authHeader") if extension else None,
        config.get("authHeader") if config else None,
        False,
    )

    async def default_login(interaction: AuthInteraction) -> ApiKeyCredential:
        return ApiKeyCredential(key=await interaction.prompt(AuthPrompt(type="secret", message="Enter API key")))

    async def check(ctx: AuthContext, credential: ApiKeyCredential | None, cancel: Any) -> AuthCheck | None:
        if credential is not None:
            if inherited is not None and inherited.check is not None:
                return await inherited.check(ctx, credential, cancel)
            if credential.key:
                return AuthCheck(type="api_key", source="stored credential")
            resolved = await inherited.resolve(ctx, credential, cancel) if inherited is not None else None
            return AuthCheck(type="api_key", source=resolved.source) if resolved is not None else None
        if raw_key is not None:
            if is_command_config_value(raw_key):
                return AuthCheck(type="api_key", source="configured API key")
            for name in get_config_value_env_var_names(raw_key):
                if await ctx.env(name) is None:
                    return None
            return AuthCheck(type="api_key", source="configured API key")
        if inherited is not None and inherited.check is not None:
            return await inherited.check(ctx, None, cancel)
        resolved = await inherited.resolve(ctx, None, cancel) if inherited is not None else None
        return AuthCheck(type="api_key", source=resolved.source) if resolved is not None else None

    async def resolve(ctx: AuthContext, credential: ApiKeyCredential | None, cancel: Any) -> AuthResult | None:
        if credential is not None:
            if inherited is not None:
                result = await inherited.resolve(ctx, credential, cancel)
            elif credential.key:
                result = AuthResult(
                    auth=ModelAuth(api_key=credential.key), env=credential.env, source="stored credential"
                )
            else:
                result = None
        elif raw_key is not None:
            env = await _config_context_env([raw_key], ctx)
            key = await resolve_config_value_or_throw(raw_key, f'API key for provider "{provider_id}"', env)
            if inherited is not None:
                result = await inherited.resolve(ctx, ApiKeyCredential(key=key), cancel)
            else:
                result = AuthResult(auth=ModelAuth(api_key=key), source="configured API key")
        else:
            result = await inherited.resolve(ctx, None, cancel) if inherited is not None else None
        if result is None:
            return None
        explicit_env = {
            **(dict(credential.env) if credential is not None and credential.env else {}),
            **(dict(result.env) if result.env else {}),
        }
        header_env = await _config_context_env(list((raw_headers or {}).values()), ctx, explicit_env)
        headers = await resolve_headers_or_throw(raw_headers, f'provider "{provider_id}"', header_env)
        return replace(result, auth=_with_configured_auth(result.auth, headers, auth_header))

    return ApiKeyAuth(
        name=inherited.name if inherited is not None else "API key",
        login=_nn(inherited.login if inherited is not None else None, default_login),
        check=check,
        resolve=resolve,
    )


def compose_oauth_auth(
    provider_id: str,
    base: Provider | None,
    config: dict[str, Any] | None,
    extension: ProviderConfigInput | None,
) -> OAuthAuth | None:
    extension_oauth = extension.get("oauth") if extension else None
    oauth = adapt_oauth(extension_oauth) if extension_oauth else (base.auth.oauth if base is not None else None)
    if oauth is None:
        return None
    raw_headers = _configured_headers(config, extension)
    auth_header = _nn(
        extension.get("authHeader") if extension else None,
        config.get("authHeader") if config else None,
        False,
    )
    inner_to_auth = oauth.to_auth

    async def to_auth(credential: OAuthCredential) -> ModelAuth:
        auth = await inner_to_auth(credential)
        env = credential.extra.get("env")
        headers = await resolve_headers_or_throw(
            raw_headers,
            f'provider "{provider_id}"',
            env if isinstance(env, dict) else None,
        )
        return _with_configured_auth(auth, headers, auth_header)

    return replace(oauth, to_auth=to_auth)


def _raw_model_headers(
    model: AnyModel,
    config: dict[str, Any] | None,
    extension: ProviderConfigInput | None,
) -> dict[str, str] | None:
    # Definitions are matched by type and id, so a chat and a classifier model with the same id do not
    # share headers; the last definition of a model is the one that builds it. Override headers apply
    # last, as override metadata does.
    model_type = get_model_type(model)

    def last_definition(layer: dict[str, Any] | None) -> dict[str, Any]:
        entries = (layer.get("models") if layer else None) or []
        return next(
            (
                entry
                for entry in reversed(entries)
                if _nn(entry.get("type"), "chat") == model_type and entry["id"] == model.id
            ),
            {},
        )

    headers = {
        **(last_definition(config).get("headers") or {}),
        **(last_definition(extension).get("headers") or {}),
        **(_model_overrides_of(config, model_type).get(model.id, {}).get("headers") or {}),
    }
    return headers if headers else None


def validate_extension_provider(
    provider_id: str,
    base: Provider | None,
    models_config: dict[str, Any] | None,
    extension: ProviderConfigInput,
) -> None:
    if extension.get("streamSimple") and not extension.get("api"):
        raise Exception(f'Provider {provider_id}: "api" is required when registering streamSimple.')
    apply_extension(
        provider_id,
        apply_models_json(provider_id, _get_all_provider_models(base), models_config, extension),
        extension,
    )


class ComposedProvider:
    """The composed provider object pi builds as an object literal."""

    def __init__(
        self,
        *,
        provider_id: str,
        base: Provider | None,
        config: dict[str, Any] | None,
        extension: ProviderConfigInput | None,
        auth: ProviderAuth,
    ):
        self._base = base
        self._config = config
        self._extension = extension
        self._extension_oauth_credential: OAuthCredential | None = None
        self._refreshed_extension_models: list[dict[str, Any]] | None = None

        self.id = provider_id
        extension_oauth = extension.get("oauth") if extension else None
        self.name = _nn(
            extension.get("name") if extension else None,
            config.get("name") if config else None,
            base.name if base is not None else None,
            extension_oauth.name if extension_oauth else None,
            provider_id,
        )
        self.base_url = _nn(
            extension.get("baseUrl") if extension else None,
            config.get("baseUrl") if config else None,
            base.base_url if base is not None else None,
        )
        self.headers = base.headers if base is not None else None
        self.auth = auth
        self.filter_models = base.filter_models if base is not None else None
        self.filter_all_models = base.filter_all_models if base is not None else None
        # Extension hooks read context.credential, so they need the default credential refresh.
        self.refresh_models_auth = (
            None
            if (extension and extension.get("refreshModels")) or (extension_oauth and extension_oauth.modify_models)
            else (base.refresh_models_auth if base is not None else None)
        )
        self._extension_images = (extension.get("images") if extension else None) or {}
        self._extension_classifiers = (extension.get("classifiers") if extension else None) or {}
        self._base_generate_images = base.generate_images if base is not None else None
        self._base_classify = base.classify if base is not None else None
        # pi's composed provider lists no apis: only a base provider's lists are read.
        self.chat_apis = self.image_apis = self.classifier_apis = None
        # The methods exist only when a layer can hold models of that type, so a chat-only provider has none.
        self.generate_images = (
            self._generate_images
            if self._base_generate_images is not None or self._extension_images or self._holds("image")
            else None
        )
        self.classify = (
            self._classify
            if self._base_classify is not None or self._extension_classifiers or self._holds("classifier")
            else None
        )

    def _holds(self, model_type: ModelType) -> bool:
        config = self._config or {}
        extension = self._extension or {}
        return (
            any(entry.get("type") == model_type for entry in config.get("models") or [])
            or any(entry.get("type") == model_type for entry in extension.get("models") or [])
            or extension.get("refreshModels") is not None
        )

    def _current_extension(self) -> ProviderConfigInput | None:
        if self._extension and self._refreshed_extension_models is not None:
            return {**self._extension, "models": self._refreshed_extension_models}
        return self._extension

    def get_all_models(self) -> list[AnyModel]:
        return self._all_models()

    def get_models(self) -> list[Model]:
        return [model for model in self._all_models() if is_model_type(model, "chat")]

    def _all_models(self) -> list[AnyModel]:
        # models.json model overrides are the topmost user-config layer: they apply once,
        # after custom-model upserts, extension model replacement, and legacy OAuth projection.
        models = apply_extension(
            self.id,
            apply_models_json(self.id, _get_all_provider_models(self._base), self._config, self._extension),
            self._current_extension(),
        )
        extension_oauth = self._extension.get("oauth") if self._extension else None
        if self._extension_oauth_credential is not None and extension_oauth and extension_oauth.modify_models:
            # The extension hook is chat-only; other model types pass through untouched.
            models = [
                *extension_oauth.modify_models(
                    [model for model in models if is_model_type(model, "chat")], self._extension_oauth_credential
                ),
                *(model for model in models if not is_model_type(model, "chat")),
            ]
        return [_apply_model_overrides(model, self._config) for model in models]

    @property
    def has_dynamic_models(self) -> bool:
        extension_oauth = self._extension.get("oauth") if self._extension else None
        return bool(
            (self._base is not None and self._base.has_dynamic_models)
            or (self._extension and self._extension.get("refreshModels"))
            or (extension_oauth and extension_oauth.modify_models)
        )

    async def refresh_models(self, context: RefreshModelsContext) -> None:
        if self._base is not None and self._base.has_dynamic_models:
            await self._base.refresh_models(context)
        extension_refresh = self._extension.get("refreshModels") if self._extension else None
        refreshed: list[dict[str, Any]] | None = None
        if extension_refresh is not None:
            refreshed = await extension_refresh(context)
        if context.cancel.cancelled:
            return
        oauth_credential = context.credential if isinstance(context.credential, OAuthCredential) else None

        def _apply() -> None:
            if refreshed is not None:
                # Validate before publishing the new synchronous list.
                apply_extension(
                    self.id,
                    apply_models_json(self.id, _get_all_provider_models(self._base), self._config, self._extension),
                    {**(self._extension or {}), "models": refreshed},
                )
                self._refreshed_extension_models = refreshed
            self._extension_oauth_credential = oauth_credential

        await context.publish(ModelsPublication(update=_apply))

    def _base_implements(self, model: AnyModel) -> bool:
        """The base implements an api it lists for the model's type, or one it has a model of that type on: the
        only signal before providers listed their apis, kept so a provider that lists none routes as before."""
        base = self._base
        if base is None:
            return False
        model_type = get_model_type(model)
        if model_type == "image":
            listed = base.image_apis
        elif model_type == "classifier":
            listed = base.classifier_apis
        else:
            listed = base.chat_apis
        if listed is not None and model.api in listed:
            return True
        return any(
            is_model_type(entry, model_type) and entry.api == model.api for entry in _get_all_provider_models(base)
        )

    def _stream_with(self, model: Model, context: TranscriptContext, options: Any, simple: bool, into: Any) -> Any:
        method = "stream_simple" if simple else "stream"

        async def setup(stream: Any) -> Any:
            extension = self._extension
            if extension and extension.get("streamSimple") and model.api == extension.get("api"):
                return extension["streamSimple"](model, context, options)
            if self._base is not None and self._base_implements(model):
                return call_stream_into(getattr(self._base, method), model, context, options, into=stream)
            api = _get_api_provider(model.api)
            if api is None:
                raise Exception(f"No API provider registered for api: {model.api}")
            return call_stream_into(getattr(api, method), model, context, options, into=stream)

        return lazy_stream(model, setup, _cancel_of(options), into=into)

    def stream(self, model: Model, context: TranscriptContext, options: Any = None, *, into: Any = None) -> Any:
        return self._stream_with(model, context, options, False, into)

    def stream_simple(self, model: Model, context: TranscriptContext, options: Any = None, *, into: Any = None) -> Any:
        return self._stream_with(model, context, options, True, into)

    # Native deferred methods pass straight through to the base provider
    # (pi: `provider.fetchDeferred = base?.fetchDeferred` conditional wiring).

    @property
    def supports_fetch_deferred(self) -> bool:
        return self._base is not None and self._base.supports_fetch_deferred

    @property
    def supports_cancel_deferred(self) -> bool:
        return self._base is not None and self._base.supports_cancel_deferred

    def fetch_deferred(self, model: Model, handle: Any, options: Any = None) -> Any:
        return self._base.fetch_deferred(model, handle, options)

    def cancel_deferred(self, model: Model, handle: Any, options: Any = None) -> Awaitable[None]:
        return self._base.cancel_deferred(model, handle, options)

    # One-shot operations. Order, as for chat: the extension's implementation of the model's api, the base
    # provider's if it implements that api (it may adapt requests, such as Cloudflare's account placeholder),
    # pidrei-ai's built-in one, else an error result.

    async def _generate_images(
        self, model: ImageModel, context: ImagesContext, options: ImagesOptions | None = None
    ) -> AssistantImages:
        implementation = self._extension_images.get(model.api)
        if implementation is not None:
            return await implementation.generate_images(model, context, options)
        if self._base_generate_images is not None and self._base_implements(model):
            return await self._base_generate_images(model, context, options)
        builtin = get_images_api_provider(model.api)
        if builtin is not None:
            return await builtin.generate_images(model, context, options)
        return image_error_result(model, Exception(f'Provider {self.id} has no image implementation for "{model.api}"'))

    async def _classify(
        self, model: ClassifierModel, context: ClassifierContext, options: ClassifierOptions | None = None
    ) -> ClassifierResult:
        implementation = self._extension_classifiers.get(model.api)
        if implementation is not None:
            return await implementation.classify(model, context, options)
        if self._base_classify is not None and self._base_implements(model):
            return await self._base_classify(model, context, options)
        builtin = get_classifier_api_provider(model.api)
        if builtin is not None:
            return await builtin.classify(model, context, options)
        return classifier_error_result(
            model, Exception(f'Provider {self.id} has no classifier implementation for "{model.api}"')
        )


def compose_model_provider(
    provider_id: str,
    base: Provider | None,
    model_config: ModelConfig,
    extension: ProviderConfigInput | None,
) -> ComposedProvider:
    """Compose built-in, models.json, and extension layers without reading credentials."""
    config = model_config.get_provider(provider_id)
    api_key = compose_api_key_auth(provider_id, base, config, extension)
    oauth = compose_oauth_auth(provider_id, base, config, extension)
    if api_key is None and oauth is None:
        raise Exception(f"Provider {provider_id}: no authentication method configured.")
    provider = ComposedProvider(
        provider_id=provider_id,
        base=base,
        config=config,
        extension=extension,
        auth=ProviderAuth(api_key=api_key, oauth=oauth),
    )
    # Validate eagerly so registration/reload reports structural errors immediately.
    provider.get_all_models()
    return provider


def resolve_configured_model_headers(
    model: AnyModel,
    config: dict[str, Any] | None,
    extension: ProviderConfigInput | None,
    env: dict[str, str] | None = None,
) -> Awaitable[dict[str, str] | None]:
    return resolve_headers_or_throw(
        _raw_model_headers(model, config, extension), f'model "{model.provider}/{model.id}"', env
    )


async def resolve_compatibility_request_config(
    model: AnyModel,
    config: dict[str, Any] | None,
    extension: ProviderConfigInput | None,
) -> CompatibilityRequestConfig:
    raw = {**(_configured_headers(config, extension) or {}), **(_raw_model_headers(model, config, extension) or {})}
    configured = await resolve_headers_or_throw(raw if raw else None, f'model "{model.provider}/{model.id}"')
    headers = {**(model.headers or {}), **(configured or {})} if model.headers or configured else None
    return CompatibilityRequestConfig(
        headers=headers,
        auth_header=_nn(
            extension.get("authHeader") if extension else None,
            config.get("authHeader") if config else None,
            False,
        ),
    )


def configured_request_auth_status(
    config: dict[str, Any] | None,
    extension: ProviderConfigInput | None,
) -> AuthStatus | None:
    value = _configured_api_key(config, extension)
    if value is None:
        return None
    if is_command_config_value(value):
        return AuthStatus(configured=True, source="models_json_command")
    names = get_config_value_env_var_names(value)
    if names:
        if is_config_value_configured(value):
            return AuthStatus(configured=True, source="environment", label=", ".join(names))
        return AuthStatus(configured=False)
    source = "fallback" if extension is not None and extension.get("apiKey") is not None else "models_json_key"
    return AuthStatus(configured=True, source=source)
