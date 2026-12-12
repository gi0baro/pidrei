"""Mirror of pi's qwen-token-plan-models.test.ts.

pi asserts payloads via streamSimple + a mocked OpenAI SDK; here the payload
comes straight from `build_params`, which is the object pi's mock captures.
The #12996 cases pass a `reasoning` level, which `stream_simple` maps, so
they go through it and capture the payload with `on_payload`.
"""

import pytest

from pidrei_ai.api.openai_completions import (
    OpenAICompletionsOptions,
    build_params,
    stream_simple as stream_simple_completions,
)
from pidrei_ai.env_api_keys import find_env_keys, get_env_api_key
from pidrei_ai.providers.all import get_builtin_model, get_builtin_models
from pidrei_ai.providers.qwen_token_plan import qwen_token_plan_provider
from pidrei_ai.providers.qwen_token_plan_cn import qwen_token_plan_cn_provider
from pidrei_ai.providers.qwen_token_plan_individual import qwen_token_plan_individual_provider
from pidrei_ai.providers.qwen_token_plan_individual_cn import qwen_token_plan_individual_cn_provider
from pidrei_ai.registry import clamp_thinking_level, create_models, get_supported_thinking_levels
from pidrei_ai.types import Context, SimpleStreamOptions, UserMessage
from pidrei_ai.utils.transcript import normalize_context


QWEN_PROVIDERS = {
    "qwen-token-plan": qwen_token_plan_provider,
    "qwen-token-plan-cn": qwen_token_plan_cn_provider,
    "qwen-token-plan-individual": qwen_token_plan_individual_provider,
    "qwen-token-plan-individual-cn": qwen_token_plan_individual_cn_provider,
}

TEXT_MODELS = [
    "deepseek-v4-pro",
    "glm-5.1",
    "glm-5.2",
    "kimi-k2.6",
    "kimi-k2.7-code",
    "qwen3.6-flash",
    "qwen3.6-plus",
    "qwen3.7-max",
    "qwen3.7-plus",
    "qwen3.8-flash",
    "qwen3.8-max",
]

INDIVIDUAL_TEXT_MODELS = [
    "deepseek-v4-flash-0731",
    "deepseek-v4-pro",
    "deepseek-v4-pro-0813",
    "deepseek-v4.1-flash",
    "deepseek-v4.1-flash-1017",
    "glm-5.2",
    "glm-5.3",
    "qwen3.6-flash",
    "qwen3.7-max",
    "qwen3.7-plus",
    "qwen3.8-flash",
    "qwen3.8-max",
    "qwen4-max",
]

IMAGE_MODELS = ["qwen-image-2.0", "qwen-image-2.0-pro", "wan2.7-image", "wan2.7-image-pro"]

PROVIDERS = ["qwen-token-plan", "qwen-token-plan-cn"]

ALL_PROVIDERS = [*PROVIDERS, "qwen-token-plan-individual", "qwen-token-plan-individual-cn"]

INDIVIDUAL_PROVIDERS = ["qwen-token-plan-individual", "qwen-token-plan-individual-cn"]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_exposes_all_text_models(provider):
    model_ids = [model.id for model in get_builtin_models(provider)]

    for expected in TEXT_MODELS:
        assert expected in model_ids, f"{provider} should include {expected}"


@pytest.mark.parametrize("provider", ALL_PROVIDERS)
def test_omits_retired_models(provider):
    model_ids = [model.id for model in get_builtin_models(provider)]
    # #11773: deepseek-v3.2 and deepseek-v4-flash left the Token Plan model lists.
    for retired in ["qwen3.8-max-preview", "deepseek-v3.2", "deepseek-v4-flash"]:
        assert retired not in model_ids


def test_exposes_exactly_the_documented_individual_text_models():
    model_ids = sorted(model.id for model in get_builtin_models("qwen-token-plan-individual"))

    assert model_ids == sorted(INDIVIDUAL_TEXT_MODELS)


def test_exposes_exactly_the_documented_individual_text_models_on_the_china_endpoint():
    model_ids = sorted(model.id for model in get_builtin_models("qwen-token-plan-individual-cn"))

    assert model_ids == sorted(INDIVIDUAL_TEXT_MODELS)


class _EnvAuthContext:
    def __init__(self, env: dict[str, str]):
        self._env = env

    async def env(self, name: str) -> str | None:
        return self._env.get(name)

    async def file_exists(self, _path: str) -> bool:
        return False


# #11773
@pytest.mark.tonio
@pytest.mark.parametrize(
    ("provider", "plan_var", "shared_var"),
    [
        ("qwen-token-plan", "QWEN_TOKEN_PLAN_TEAM_API_KEY", "QWEN_TOKEN_PLAN_API_KEY"),
        ("qwen-token-plan-cn", "QWEN_TOKEN_PLAN_TEAM_CN_API_KEY", "QWEN_TOKEN_PLAN_CN_API_KEY"),
        ("qwen-token-plan-individual", "QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY", "QWEN_TOKEN_PLAN_API_KEY"),
        ("qwen-token-plan-individual-cn", "QWEN_TOKEN_PLAN_INDIVIDUAL_CN_API_KEY", "QWEN_TOKEN_PLAN_CN_API_KEY"),
    ],
)
async def test_prefers_the_per_plan_key_and_falls_back_to_the_shared_one(provider, plan_var, shared_var):
    async def resolve(env: dict[str, str]) -> str | None:
        models = create_models(auth_context=_EnvAuthContext(env))
        models.set_provider(QWEN_PROVIDERS[provider]())
        result = await models.get_auth(provider)
        return result.auth.api_key if result is not None else None

    assert await resolve({plan_var: "plan", shared_var: "shared"}) == "plan"
    assert await resolve({shared_var: "shared"}) == "shared"
    assert await get_env_api_key(provider, {plan_var: "plan", shared_var: "shared"}) == "plan"
    assert await get_env_api_key(provider, {shared_var: "shared"}) == "shared"


def test_keeps_a_per_plan_key_away_from_the_other_plan():
    assert find_env_keys("qwen-token-plan", {"QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY": "test"}) is None
    assert find_env_keys("qwen-token-plan-individual-cn", {"QWEN_TOKEN_PLAN_TEAM_CN_API_KEY": "test"}) is None


@pytest.mark.parametrize("provider", PROVIDERS)
def test_omits_image_models(provider):
    model_ids = [model.id for model in get_builtin_models(provider)]

    for excluded in IMAGE_MODELS:
        assert excluded not in model_ids, f"{provider} should not include {excluded}"


THINKING_MODELS = [
    "deepseek-v4-pro",
    "glm-5.1",
    "glm-5.2",
    "kimi-k2.6",
    "kimi-k2.7-code",
    "qwen3.6-flash",
    "qwen3.6-plus",
    "qwen3.7-max",
    "qwen3.7-plus",
    "qwen3.8-flash",
    "qwen3.8-max",
]

REASONING_EFFORT_MODELS = ["deepseek-v4-pro", "glm-5.1", "glm-5.2"]
# Alibaba's DeepSeek API docs list low only for these (models.dev #14664); the undated deepseek-v4-pro stays without it.
LOW_EFFORT_MODEL_IDS = {"deepseek-v4-flash-0731", "deepseek-v4-pro-0813", "glm-5.3"}

INDIVIDUAL_REASONING_EFFORT_MODELS = [
    "deepseek-v4-flash-0731",
    "deepseek-v4-pro",
    "deepseek-v4-pro-0813",
    "glm-5.2",
    "glm-5.3",
]

# pi builds these as explicit {provider, modelId} case lists: the Individual
# catalogs carry a different model set, so they cannot be a second axis.
THINKING_MODEL_CASES = [(provider, model_id) for provider in PROVIDERS for model_id in THINKING_MODELS] + [
    (provider, model_id) for provider in INDIVIDUAL_PROVIDERS for model_id in INDIVIDUAL_TEXT_MODELS
]

REASONING_EFFORT_MODEL_CASES = [
    (provider, model_id) for provider in PROVIDERS for model_id in REASONING_EFFORT_MODELS
] + [(provider, model_id) for provider in INDIVIDUAL_PROVIDERS for model_id in INDIVIDUAL_REASONING_EFFORT_MODELS]

QWEN38_MODELS = ["qwen3.8-flash", "qwen3.8-max"]
QWEN38_MODEL_CASES = [(provider, model_id) for provider in ALL_PROVIDERS for model_id in QWEN38_MODELS]


def _context() -> Context:
    return Context(messages=[UserMessage(content="Hi", timestamp=1)])


def _payload(model, reasoning_effort: str) -> dict:
    return build_params(model, _context(), OpenAICompletionsOptions(api_key="test", reasoning_effort=reasoning_effort))


# docs: https://modelstudio.console.alibabacloud.com/ap-southeast-1?tab=api&commonbuy=1#/api/?type=model&url=3016807
@pytest.mark.parametrize(("provider", "model_id"), THINKING_MODEL_CASES)
def test_sends_qwen_thinking_fields(provider, model_id):
    model = get_builtin_model(provider, model_id)
    assert model is not None, f"Missing model: {provider}/{model_id}"

    payload = _payload(model, "high")

    assert payload["enable_thinking"] is True
    assert "thinking" not in payload


def _assert_matches(actual: dict | None, expected: dict) -> None:
    """pi's `toMatchObject`: every expected entry present and equal. The generated
    map also carries `off` (models.dev effort levels always yield one); pi leaves
    it unasserted, so an exact comparison would be stricter than the spec."""
    assert actual is not None
    for key, value in expected.items():
        assert actual.get(key) == value, key


@pytest.mark.parametrize(("provider", "model_id"), REASONING_EFFORT_MODEL_CASES)
def test_exposes_qwen_reasoning_effort_levels(provider, model_id):
    model = get_builtin_model(provider, model_id)
    assert model is not None, f"Missing model: {provider}/{model_id}"

    _assert_matches(
        model.thinking_level_map,
        {
            "minimal": None,
            "low": "low" if model_id in LOW_EFFORT_MODEL_IDS else None,
            "medium": None,
            "high": "high",
            "xhigh": None,
            "max": "max",
        },
    )


def test_exposes_glm_5_3_reasoning_effort_levels_for_qwen_token_plan_individual():
    model = next(
        (candidate for candidate in get_builtin_models("qwen-token-plan-individual") if candidate.id == "glm-5.3"), None
    )
    assert model is not None, "Missing model: qwen-token-plan-individual/glm-5.3"

    _assert_matches(
        model.thinking_level_map,
        {
            "minimal": None,
            "low": "low",
            "medium": None,
            "high": "high",
            "xhigh": None,
            "max": "max",
        },
    )


@pytest.mark.parametrize(("provider", "model_id"), QWEN38_MODEL_CASES)
def test_exposes_qwen38_reasoning_effort_levels(provider, model_id):
    model = get_builtin_model(provider, model_id)
    assert model is not None, f"Missing model: {provider}/{model_id}"

    _assert_matches(
        model.thinking_level_map,
        {
            "minimal": None,
            "low": "low",
            "medium": "medium",
            "high": None,
            "xhigh": "xhigh",
            "max": None,
        },
    )


@pytest.mark.parametrize(("provider", "model_id"), REASONING_EFFORT_MODEL_CASES)
def test_sends_qwen_reasoning_effort(provider, model_id):
    model = get_builtin_model(provider, model_id)
    assert model is not None, f"Missing model: {provider}/{model_id}"

    payload = _payload(model, "high")

    assert payload["reasoning_effort"] == "high"


def _get_qwen_model(provider: str, model_id: str):
    model = next((candidate for candidate in get_builtin_models(provider) if candidate.id == model_id), None)
    if model is None:
        raise AssertionError(f"Missing model: {provider}/{model_id}")
    return model


async def _capture_payload(provider: str, model_id: str, reasoning: str | None) -> dict:
    """pi's `capturePayload()`: the request `stream_simple` builds, captured by `on_payload`,
    which aborts the request before any transport is touched."""
    captured: dict = {}

    async def on_payload(payload, _model):
        captured["payload"] = payload
        raise RuntimeError("payload captured")

    await stream_simple_completions(
        _get_qwen_model(provider, model_id),
        normalize_context(_context()),
        SimpleStreamOptions(api_key="test", reasoning=reasoning, on_payload=on_payload),
    ).result()
    return captured["payload"]


# #12996
@pytest.mark.tonio
@pytest.mark.parametrize(("provider", "model_id"), QWEN38_MODEL_CASES)
async def test_turns_qwen38_thinking_off(provider, model_id):
    model = _get_qwen_model(provider, model_id)
    assert clamp_thinking_level(model, "off") == "off"

    payload = await _capture_payload(provider, model_id, None)
    assert payload["enable_thinking"] is False
    assert "reasoning_effort" not in payload
    assert "thinking_budget" not in payload


# #12996: models.dev lists no thinking toggle for these, so off stays unavailable.
@pytest.mark.parametrize("model_id", ["glm-5.2", "glm-5.3"])
def test_keeps_thinking_on_for_qwen_token_plan_individual(model_id):
    assert "off" not in get_supported_thinking_levels(_get_qwen_model("qwen-token-plan-individual", model_id))


# #12996
@pytest.mark.tonio
@pytest.mark.parametrize("model_id", ["qwen3.6-flash", "qwen3.7-max", "qwen3.7-plus"])
async def test_caps_toggle_only_thinking_with_thinking_budget_for_qwen_token_plan_individual(model_id):
    payload = await _capture_payload("qwen-token-plan-individual", model_id, "medium")
    assert payload["enable_thinking"] is True
    assert payload["thinking_budget"] == 8192
    assert "reasoning_effort" not in payload


# #12996: the gateway rejects thinking_budget next to reasoning_effort.
@pytest.mark.tonio
@pytest.mark.parametrize(("provider", "model_id"), QWEN38_MODEL_CASES)
async def test_sends_no_thinking_budget_with_reasoning_effort(provider, model_id):
    payload = await _capture_payload(provider, model_id, "medium")
    assert payload["reasoning_effort"] == "medium"
    assert "thinking_budget" not in payload


@pytest.mark.parametrize(("provider", "model_id"), QWEN38_MODEL_CASES)
def test_sends_qwen38_xhigh_reasoning_effort(provider, model_id):
    model = get_builtin_model(provider, model_id)
    assert model is not None, f"Missing model: {provider}/{model_id}"

    payload = _payload(model, "xhigh")

    assert payload["enable_thinking"] is True
    assert payload["reasoning_effort"] == "xhigh"
    assert "thinking" not in payload
