"""Tests for env-api-keys and the builtin provider wiring.

Partial mirror of pi's providers.test.ts: its `envApiKeyAuth` and
`createProvider` describes live in test_registry.py, and the bedrock / cloudflare
/ vertex auth-flow cases join with those providers (initial port).
"""

import pytest

from pidrei_ai.auth.types import AuthResult, ModelAuth
from pidrei_ai.env_api_keys import AMBIENT_AUTH_MARKER, find_env_keys, get_env_api_key
from pidrei_ai.providers.all import (
    builtin_models,
    builtin_providers,
    get_all_builtin_models,
    get_builtin_classifier_model,
    get_builtin_classifier_models,
    get_builtin_image_model,
    get_builtin_image_models,
    get_builtin_model,
    get_builtin_model_data_generated_at,
    get_builtin_models,
    get_builtin_providers,
)
from pidrei_ai.providers.anthropic import anthropic_provider
from pidrei_ai.registry import create_models, get_supported_thinking_levels
from pidrei_ai.types import ModelCost, ModelImageInputLimits, ModelImageResizeOptions, ModelInputLimits


def test_find_env_keys_uses_provider_env_overrides():
    assert find_env_keys("openai") is None or isinstance(find_env_keys("openai"), list)
    assert find_env_keys("openai", {"OPENAI_API_KEY": "k"}) == ["OPENAI_API_KEY"]
    assert find_env_keys("unknown-provider", {"WHATEVER": "x"}) is None


@pytest.mark.tonio
async def test_reports_anthropic_auth_token_but_preserves_oauth_token_api_key_lookup():
    env = {
        "ANTHROPIC_AUTH_TOKEN": "auth-token",
        "ANTHROPIC_OAUTH_TOKEN": "oauth-token",
        "ANTHROPIC_API_KEY": "api-key",
    }
    assert find_env_keys("anthropic", env) == ["ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_OAUTH_TOKEN", "ANTHROPIC_API_KEY"]
    assert await get_env_api_key("anthropic", env) == "oauth-token"


@pytest.mark.tonio
async def test_does_not_return_anthropic_auth_token_as_an_api_key():
    env = {"ANTHROPIC_AUTH_TOKEN": "auth-token"}
    assert find_env_keys("anthropic", env) == ["ANTHROPIC_AUTH_TOKEN"]
    assert await get_env_api_key("anthropic", env) is None


@pytest.mark.tonio
async def test_preserves_anthropic_oauth_token_as_an_api_key():
    env = {"ANTHROPIC_OAUTH_TOKEN": "oauth-token"}
    assert find_env_keys("anthropic", env) == ["ANTHROPIC_OAUTH_TOKEN"]
    assert await get_env_api_key("anthropic", env) == "oauth-token"


@pytest.mark.tonio
async def test_falls_back_to_anthropic_api_key_for_api_key_lookup():
    assert await get_env_api_key("anthropic", {"ANTHROPIC_API_KEY": "api-key"}) == "api-key"


@pytest.mark.tonio
async def test_bedrock_ambient_credentials_marker():
    env = {"AWS_ACCESS_KEY_ID": "id", "AWS_SECRET_ACCESS_KEY": "secret"}
    assert await get_env_api_key("amazon-bedrock", env) == AMBIENT_AUTH_MARKER
    assert await get_env_api_key("amazon-bedrock", {"AWS_ACCESS_KEY_ID": "id"}) is None


@pytest.mark.tonio
async def test_builtin_catalog_reads():
    assert "anthropic" in get_builtin_providers()
    model = get_builtin_model("anthropic", "claude-haiku-4-5")
    assert model is not None
    assert model.api == "anthropic-messages"
    assert get_builtin_model("anthropic", "nope") is None
    assert get_builtin_models("anthropic")
    assert get_builtin_models("unknown") == []
    assert await get_builtin_model_data_generated_at() is not None


def test_builtin_models_collection_wires_anthropic():
    models = builtin_models()
    provider = models.get_provider("anthropic")
    assert provider is not None
    assert models.get_model("anthropic", "claude-haiku-4-5") is not None


def test_builtin_models_registers_every_builtin_provider_with_models():
    models = builtin_models()
    providers = models.get_providers()

    assert len(providers) == len(builtin_providers())
    assert "anthropic" in [provider.id for provider in providers]
    assert models.get_model("anthropic", "claude-haiku-4-5").api == "anthropic-messages"
    assert len(models.get_models()) > 500

    for provider in providers:
        listed = models.get_all_models(provider.id)
        assert listed, provider.id
        assert all(model.provider == provider.id for model in listed)


def test_returns_empty_results_for_unknown_provider_ids():
    assert get_builtin_model("not-a-provider", "x") is None
    assert get_builtin_image_model("not-a-provider", "x") is None
    assert get_builtin_classifier_model("not-a-provider", "x") is None
    assert get_builtin_models("not-a-provider") == []
    assert get_builtin_image_models("not-a-provider") == []
    assert get_builtin_classifier_models("not-a-provider") == []
    assert get_all_builtin_models("not-a-provider") == []


def test_stores_native_constrained_sampling_capabilities_in_model_metadata():
    gpt4o = get_builtin_model("openai", "gpt-4o")
    assert gpt4o.compat.supports_strict_mode is True
    assert gpt4o.compat.supports_openai_grammar_tools is None

    gpt54 = get_builtin_model("openai", "gpt-5.4")
    assert gpt54.compat.supports_strict_mode is True
    assert gpt54.compat.supports_openai_grammar_tools is True

    assert get_builtin_model("anthropic", "claude-haiku-4-5").compat.supports_strict_tools is True
    copilot_claude = [model for model in get_builtin_models("github-copilot") if model.api == "anthropic-messages"]
    assert len(copilot_claude) > 0
    for model in copilot_claude:
        assert model.compat is not None and model.compat.supports_strict_tools is True, model.id


# #12316
def test_sends_effort_changes_in_the_conversation_and_warms_the_cache_on_github_copilot():
    opus = get_builtin_model("github-copilot", "claude-opus-5.5")
    assert _compat_flag("github-copilot", "claude-opus-5.5", "supports_mid_convo_effort") is True
    assert opus.prompt_cache == {"short": 300, "long": 3600}
    assert _compat_flag("github-copilot", "gpt-6-sol", "supports_mid_convo_effort") is True
    assert _compat_flag("github-copilot", "gpt-5.6-sol", "supports_mid_convo_effort") is None


DEFAULT_IMAGE_RESIZE = ModelImageResizeOptions(
    max_width=2000, max_height=2000, max_bytes=int(4.5 * 1024 * 1024), jpeg_quality=80
)


def test_keeps_the_conservative_resize_profile_on_every_vision_model():
    vision_models = [
        model
        for provider in get_builtin_providers()
        for model in get_builtin_models(provider)
        if "image" in model.input
    ]
    assert vision_models
    for model in vision_models:
        assert model.input_limits is not None and model.input_limits.images is not None, model.id
        assert model.input_limits.images.resize == DEFAULT_IMAGE_RESIZE, model.id


def test_records_known_direct_provider_image_request_limits():
    haiku = get_builtin_model("anthropic", "claude-haiku-4-5").input_limits
    assert haiku.max_request_bytes == 32 * 1024 * 1024
    assert haiku.images.max_per_request == 100
    assert get_builtin_model("anthropic", "claude-opus-5").input_limits.images.max_per_request == 600
    # Deviation: pi 1.11.0 reads `anthropic.claude-haiku-4-5-20251001-v1:0`. models.dev dropped that id
    # for Bedrock after pi's catalog was built and keeps the regional ones (seen 2026-12-22), and pi's
    # main branch has not caught up. Back to pi's id once it does.
    bedrock = get_builtin_model("amazon-bedrock", "us.anthropic.claude-haiku-4-5-20251001-v1:0").input_limits
    assert bedrock.images.max_per_message == 20
    gpt4o = get_builtin_model("openai", "gpt-4o").input_limits
    assert gpt4o.max_request_bytes == 512 * 1024 * 1024
    assert gpt4o.images.max_per_request == 1500
    gemini = get_builtin_model("google", "gemini-2.5-flash").input_limits
    assert gemini.max_request_bytes == 20 * 1024 * 1024
    assert gemini.images.max_per_request == 3600


def test_does_not_infer_image_limits_from_gateway_api_compatibility():
    open_router_model = next(model for model in get_builtin_models("openrouter") if "image" in model.input)
    assert open_router_model.input_limits == ModelInputLimits(images=ModelImageInputLimits(resize=DEFAULT_IMAGE_RESIZE))


def test_uses_models_dev_effort_levels_for_google_thinking_models():
    # Regression test for https://github.com/earendil-works/pi/issues/9455
    for provider in ("google", "google-vertex"):
        assert "minimal" in get_supported_thinking_levels(get_builtin_model(provider, "gemini-3.6-flash"))
        assert get_supported_thinking_levels(get_builtin_model(provider, "gemini-3.8-flash")) == [
            "low",
            "medium",
            "high",
        ]
        assert get_supported_thinking_levels(get_builtin_model(provider, "gemini-3.1-pro-preview")) == [
            "low",
            "medium",
            "high",
        ]
    assert get_supported_thinking_levels(get_builtin_model("opencode", "gemini-3.8-flash")) == ["low", "medium", "high"]
    assert get_supported_thinking_levels(get_builtin_model("google", "gemma-4-31b-it")) == ["minimal", "high"]


def _compat_flag(provider: str, model_id: str, field: str):
    """pi's `toHaveProperty("compat.<field>")`: None when the model, its compat, or the field is absent."""
    model = get_builtin_model(provider, model_id)
    assert model is not None, f"{provider}/{model_id}"
    return getattr(model.compat, field, None) if model.compat is not None else None


def test_enables_mid_conversation_system_messages_only_for_verified_models():
    supported = [
        ("moonshotai", "kimi-k2.6"),
        ("moonshotai", "kimi-k2.7-code"),
        ("moonshotai", "kimi-k2.7-code-highspeed"),
        ("moonshotai", "kimi-k3"),
        ("moonshotai-cn", "kimi-k2.6"),
        ("moonshotai-cn", "kimi-k2.7-code"),
        ("moonshotai-cn", "kimi-k2.7-code-highspeed"),
        ("moonshotai-cn", "kimi-k3"),
        ("fireworks", "accounts/fireworks/models/kimi-k3"),
        ("fireworks", "accounts/fireworks/routers/kimi-k3-fast"),
        ("openai", "gpt-5.4"),
        ("openai", "gpt-5.5"),
        ("openai", "gpt-6-astra"),
        ("openai-codex", "gpt-5.6-sol"),
        ("anthropic", "claude-opus-5"),
        ("opencode", "gpt-5.4"),
        ("opencode", "gpt-5.6-terra"),
        ("opencode-go", "gpt-5.6-luna"),
        ("opencode", "claude-opus-4-8"),
        ("opencode", "claude-opus-5"),
        ("opencode", "kimi-k3"),
        ("opencode-go", "kimi-k3"),
        ("github-copilot", "gpt-6.1-terra"),
        ("github-copilot", "claude-opus-5.5"),
        ("github-copilot", "claude-opus-4.8"),
        # #12316
        ("github-copilot", "gpt-5.3-codex"),
        ("github-copilot", "mai-code-2-flash"),
        # #12658
        ("deepseek", "deepseek-flash"),
        ("openrouter", "openai/gpt-5.6-terra"),
    ]
    unsupported = [
        ("fireworks", "accounts/fireworks/models/deepseek-v4p1-flash"),
        ("openai", "gpt-4.1"),
        ("openai", "gpt-5.2"),
        ("anthropic", "claude-sonnet-4-6"),
        ("google", "gemini-2.5-pro"),
        ("opencode", "gpt-5.2"),
        ("opencode", "claude-sonnet-4-6"),
        ("github-copilot", "claude-sonnet-4.6"),
        ("github-copilot", "grok-4.7"),
        # #12658
        ("deepseek", "deepseek-v4-pro"),
        ("openrouter", "anthropic/claude-opus-5"),
        ("openrouter", "moonshotai/kimi-k3"),
        ("openrouter", "openai/gpt-5.6-terra:batch"),
    ]
    for provider, model_id in supported:
        assert _compat_flag(provider, model_id, "supports_mid_convo_system_messages") is True, f"{provider}/{model_id}"
    for provider, model_id in unsupported:
        assert _compat_flag(provider, model_id, "supports_mid_convo_system_messages") is None, f"{provider}/{model_id}"


def test_routes_proxied_tool_changes_through_verified_transports_only():
    for provider, model_id in (("opencode", "gpt-5.6-terra"), ("github-copilot", "gpt-6.1-terra")):
        # Proxies pass `additional_tools` through to OpenAI but are not verified for tool search.
        assert _compat_flag(provider, model_id, "supports_additional_tools") is True, f"{provider}/{model_id}"
        assert _compat_flag(provider, model_id, "supports_tool_search") is None, f"{provider}/{model_id}"
    # OpenCode rejects `tool_addition`/`tool_removal` blocks; Copilot passes them through (#12316).
    assert _compat_flag("opencode", "claude-opus-5", "supports_mid_convo_tool_changes") is None
    for provider, model_id in (("anthropic", "claude-opus-5"), ("github-copilot", "claude-opus-5.5")):
        assert _compat_flag(provider, model_id, "supports_mid_convo_tool_changes") is True, f"{provider}/{model_id}"
    # Kimi-style tool-bearing system messages survive Moonshot and OpenCode.
    for provider in ("moonshotai", "moonshotai-cn", "opencode", "opencode-go"):
        assert _compat_flag(provider, "kimi-k3", "supports_mid_convo_tool_additions") is True, provider
    for provider in ("moonshotai", "moonshotai-cn"):
        for model_id in ("kimi-k2.6", "kimi-k2.7-code", "kimi-k2.7-code-highspeed"):
            assert _compat_flag(provider, model_id, "supports_mid_convo_tool_additions") is None, (
                f"{provider}/{model_id}"
            )
    assert _compat_flag("openrouter", "openai/gpt-5.6-terra", "supports_mid_convo_tool_additions") is None


@pytest.mark.parametrize("provider", ["moonshotai", "moonshotai-cn"])
def test_uses_official_kimi_k3_pricing_for_moonshot_providers(provider):
    model = get_builtin_model(provider, "kimi-k3")

    assert model is not None
    assert model.cost == ModelCost(input=3, output=15, cache_read=0.3, cache_write=0)


@pytest.mark.parametrize(
    ("model_id", "cost"),
    [
        ("k3", ModelCost(input=3, output=15, cache_read=0.3, cache_write=0)),
        ("kimi-for-coding-highspeed", ModelCost(input=1.9, output=8, cache_read=0.38, cache_write=0)),
    ],
)
def test_uses_api_equivalent_implied_pricing_for_kimi_coding_subscription_models(model_id, cost):
    # models.dev reports zero cost for the subscription-backed catalog; the
    # generator substitutes the equivalent Moonshot API rates.
    model = get_builtin_model("kimi-coding", model_id)

    assert model is not None
    assert model.cost == cost


class _FakeAuthContext:
    def __init__(self, env: dict[str, str]):
        self._env = env

    async def env(self, name: str) -> str | None:
        return self._env.get(name)

    async def file_exists(self, path: str) -> bool:
        return False


@pytest.mark.tonio
async def test_resolves_anthropic_bearer_auth_from_env_with_auth_token_precedence():
    models = create_models(
        auth_context=_FakeAuthContext(
            {
                "ANTHROPIC_AUTH_TOKEN": "auth-token",
                "ANTHROPIC_OAUTH_TOKEN": "oauth-token",
                "ANTHROPIC_API_KEY": "api-key",
            }
        )
    )
    models.set_provider(anthropic_provider())

    assert await models.get_auth("anthropic") == AuthResult(
        auth=ModelAuth(headers={"Authorization": "Bearer auth-token"}),
        source="ANTHROPIC_AUTH_TOKEN",
    )


@pytest.mark.tonio
async def test_preserves_anthropic_oauth_token_precedence_over_the_api_key():
    models = create_models(
        auth_context=_FakeAuthContext({"ANTHROPIC_API_KEY": "key", "ANTHROPIC_OAUTH_TOKEN": "oauth-token"})
    )
    models.set_provider(anthropic_provider())

    result = await models.get_auth("anthropic")
    assert result is not None
    assert result.auth.api_key == "oauth-token"
    assert result.source == "ANTHROPIC_OAUTH_TOKEN"
