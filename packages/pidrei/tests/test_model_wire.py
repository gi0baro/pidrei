"""Wire round-trip for compat fields whose value is a nested object.

pi's compat objects are plain JS values, so `JSON.stringify` and `mergeCompat`
handle them without help; pidrei parses them into dataclasses, which have to be
converted back on the way out. `allowedFallbackModels` is the only such field
today — it reached the vendored catalog with the 0.84.3 regen and RPC's
`get_available_models` could not serialize it.

Also the optional `rank` and `label`, which pi's plain-object models carry
through JSON for free and pidrei's typed models only when the serde names them.
"""

import json
from dataclasses import replace

import pytest

from pidrei.core.model_wire import (
    compat_to_dict,
    merge_compat,
    model_to_dict,
    parse_any_model_dict,
    parse_compat,
)
from pidrei_ai.types import (
    AnthropicAllowedFallbackModel,
    AnthropicMessagesCompat,
    ClassifierModel,
    ImageModel,
    Model,
    ModelCost,
)


FALLBACK_WIRE = {
    "provider": "anthropic",
    "model": "claude-opus-4-8",
    "cost": {"input": 5, "output": 25, "cacheRead": 0.5, "cacheWrite": 6.25},
}


def _model(compat: AnthropicMessagesCompat) -> Model:
    return Model(
        id="claude-fable-5",
        name="Fable 5",
        api="anthropic-messages",
        provider="anthropic",
        base_url="https://api.anthropic.com/v1",
        reasoning=True,
        input=["text"],
        cost=ModelCost(input=1, output=5, cache_read=0.1, cache_write=1.25),
        context_window=200000,
        max_tokens=64000,
        compat=compat,
    )


def test_parses_fallback_targets_into_dataclasses():
    compat = parse_compat("anthropic-messages", {"allowedFallbackModels": [FALLBACK_WIRE]})

    assert compat is not None
    (target,) = compat.allowed_fallback_models
    assert isinstance(target, AnthropicAllowedFallbackModel)
    assert target.model == "claude-opus-4-8"
    assert target.cost.cache_write == 6.25


def test_serializes_fallback_targets_back_to_json():
    compat = parse_compat("anthropic-messages", {"allowedFallbackModels": [FALLBACK_WIRE]})

    assert compat_to_dict(compat) == {"allowedFallbackModels": [FALLBACK_WIRE]}
    # The RPC path is a bare json.dumps over this, so it has to be JSON-native.
    assert json.loads(json.dumps(model_to_dict(_model(compat))))["compat"] == {"allowedFallbackModels": [FALLBACK_WIRE]}


def test_keeps_fallback_targets_typed_across_a_compat_merge():
    base = parse_compat("anthropic-messages", {"allowedFallbackModels": [FALLBACK_WIRE]})

    merged = merge_compat("anthropic-messages", base, {"supportsStrictTools": True})

    assert merged is not None
    assert merged.supports_strict_tools is True
    (target,) = merged.allowed_fallback_models
    assert isinstance(target, AnthropicAllowedFallbackModel)
    assert target.provider == "anthropic"


_IMAGE_MODEL = ImageModel(
    id="image",
    name="Image",
    api="test-images",
    provider="demo",
    base_url="https://images.test/v1",
    input=["text"],
    output=["image"],
    cost=ModelCost(),
)
_CLASSIFIER_MODEL = ClassifierModel(
    id="classifier",
    name="Classifier",
    api="test-classifier",
    provider="demo",
    base_url="https://classifier.test/v1",
    input=["text"],
    cost=ModelCost(),
    context_window=1000,
)


_RANK_AND_LABEL = {"rank": ("rank", 2), "label": ("label", "hf cache")}
# Chat models also carry their sampling parameters.
_SAMPLING = {
    "samplingParams": ("sampling_params", {"temperature": 1, "top_p": 0.95}),
    "samplingParamsByThinkingLevel": (
        "sampling_params_by_thinking_level",
        {"low": {"temperature": 0.6}, "high": {"temperature": 0.8, "top_k": 20}},
    ),
}


@pytest.mark.parametrize(
    ("model", "optional_fields"),
    [
        (_model(None), {**_RANK_AND_LABEL, **_SAMPLING}),
        (_IMAGE_MODEL, _RANK_AND_LABEL),
        (_CLASSIFIER_MODEL, _RANK_AND_LABEL),
    ],
    ids=["chat", "image", "classifier"],
)
def test_round_trips_optional_fields_and_writes_none_when_unset(model, optional_fields):
    unset = model_to_dict(model)
    for key in optional_fields:
        assert key not in unset

    populated = replace(model, **dict(optional_fields.values()))
    raw = json.loads(json.dumps(model_to_dict(populated)))

    for key, (_field, value) in optional_fields.items():
        assert raw[key] == value
    assert parse_any_model_dict(raw) == populated
