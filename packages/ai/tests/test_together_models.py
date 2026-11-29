"""Mirror of pi's together-models.test.ts.

pi reads the catalog through `compat.ts`'s `getModel`; pidrei's equivalent read is
`providers/all.py`'s `get_builtin_model` (compat.ts is pi's temporary
back-compat entrypoint, deleted with its ModelManager migration).
"""

import pytest

from pidrei_ai.env_api_keys import find_env_keys, get_env_api_key
from pidrei_ai.providers.all import get_builtin_model
from pidrei_ai.types import ModelCost, OpenAICompletionsCompat


def test_registers_default_kimi_k3_via_openai_completions():
    model = get_builtin_model("together", "moonshotai/Kimi-K3")

    assert model is not None
    assert model.api == "openai-completions"
    assert model.provider == "together"
    assert model.base_url == "https://api.together.ai/v1"
    assert model.reasoning is True
    assert model.thinking_level_map == {"minimal": None, "low": None, "medium": None}
    assert model.input == ["text", "image"]
    assert model.context_window == 1048576
    assert model.max_tokens == 1048576
    assert model.cost == ModelCost(input=3, output=15, cache_read=0.3, cache_write=0)
    assert model.compat == OpenAICompletionsCompat(
        supports_store=False,
        supports_reasoning_effort=False,
        max_tokens_field="max_tokens",
        thinking_format="together",
        supports_strict_mode=False,
        supports_long_cache_retention=False,
    )


def test_gives_every_together_reasoning_model_the_together_thinking_toggle():
    for model_id in ("deepseek-ai/DeepSeek-V4.1-Flash", "zai-org/GLM-5.3"):
        model = get_builtin_model("together", model_id)
        assert model is not None, model_id
        assert model.reasoning is True, model_id
        assert model.thinking_level_map == {"minimal": None, "low": None, "medium": None}, model_id
        # pi's `toMatchObject`: a subset check.
        assert model.compat.supports_reasoning_effort is False, model_id
        assert model.compat.thinking_format == "together", model_id


@pytest.mark.tonio
async def test_resolves_together_api_key_from_the_environment():
    env = {"TOGETHER_API_KEY": "test-together-key"}

    assert find_env_keys("together", env) == ["TOGETHER_API_KEY"]
    assert await get_env_api_key("together", env) == "test-together-key"
