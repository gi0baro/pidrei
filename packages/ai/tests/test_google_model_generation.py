"""Mirror of pi's google-model-generation.test.ts.

pi runs the generator script against mocked upstream catalogs; here the
catalog build runs in-process against the same sources, as in
`test_fireworks_model_generation.py`.
"""

import sys
from pathlib import Path

from pidrei_ai.models_generated import parse_model_dict
from pidrei_ai.types import GoogleCompat
from tests.catalog_generation_utils import generate_chat_models


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from catalog.families.google import apply_google_family_rules


def _models_dev_provider(efforts_by_id: dict[str, list[str] | None]) -> dict:
    return {
        "models": {
            model_id: {
                "id": model_id,
                "type": "chat",
                "name": model_id,
                "modalities": {"input": ["text"], "output": ["text"]},
                "capabilities": {
                    "tools": {"supported": True},
                    "reasoning": {"supported": True, **({"effort": effort} if effort else {})},
                },
                "api": {},
            }
            for model_id, effort in efforts_by_id.items()
        }
    }


GEMINI_3_OR_LATER = {"thinkingConfig": "level", "requiresToolCallId": True, "supportsStrictMode": True}
GEMINI_2_5 = {"thinkingConfig": "budget", "requiresToolCallId": False, "supportsStrictMode": False}


def test_sets_the_gemini_api_flags_on_google_and_google_vertex_models_also_for_ids_without_a_version(capsys):
    models_dev = {
        "google": _models_dev_provider(
            {
                "gemini-helium": ["minimal", "low", "medium", "high", "xhigh"],
                "gemini-3.5-flash": ["minimal", "low", "medium", "high"],
                "gemini-flash-latest": ["low", "medium", "high"],
                "gemini-2.5-flash": None,
                "gemma-4-31b-it": None,
            }
        ),
        "google-vertex": _models_dev_provider(
            {"gemini-helium": ["minimal", "low", "medium", "high", "xhigh"], "gemini-2.5-pro": None}
        ),
    }
    google = generate_chat_models(models_dev, "google")
    vertex = generate_chat_models(models_dev, "google-vertex")
    assert capsys.readouterr().err == ""

    assert google["gemini-helium"]["compat"] == GEMINI_3_OR_LATER
    # pidrei-only: the catalog loader drops keys the hand-written `GoogleCompat` lacks.
    assert parse_model_dict(google["gemini-helium"]).compat == GoogleCompat(
        supports_strict_mode=True, thinking_config="level", requires_tool_call_id=True
    )
    # A rolling alias takes its own models.dev entry, not that of a model it once pointed to.
    assert google["gemini-flash-latest"]["compat"] == GEMINI_3_OR_LATER
    assert google["gemini-flash-latest"]["thinkingLevelMap"]["minimal"] is None
    assert google["gemini-2.5-flash"]["compat"] == GEMINI_2_5
    # Gemma 4 takes thinking levels but is no Gemini model.
    assert google["gemma-4-31b-it"]["compat"] == {
        "thinkingConfig": "level",
        "requiresToolCallId": False,
        "supportsStrictMode": False,
    }
    assert vertex["gemini-helium"]["compat"] == GEMINI_3_OR_LATER
    assert vertex["gemini-2.5-pro"]["compat"] == GEMINI_2_5


def _google_model(model_id: str, thinking_level_map: dict | None = None) -> dict:
    return {
        "id": model_id,
        "name": model_id,
        "api": "google-generative-ai",
        "provider": "google",
        "baseUrl": "https://example.invalid/v1beta",
        "reasoning": True,
        **({"thinkingLevelMap": thinking_level_map} if thinking_level_map else {}),
        "input": ["text"],
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "contextWindow": 128000,
        "maxTokens": 4096,
    }


def test_treats_a_versioned_gemini_3_id_as_gemini_3_when_models_dev_lists_no_levels_for_it():
    model = _google_model("gemini-3.9-flash")

    apply_google_family_rules(model)

    assert model["compat"] == GEMINI_3_OR_LATER


def test_keeps_the_flags_the_provider_set():
    model = {**_google_model("gemini-helium", {"minimal": "minimal"}), "compat": {"supportsStrictMode": False}}

    apply_google_family_rules(model)

    assert model["compat"] == {**GEMINI_3_OR_LATER, "supportsStrictMode": False}
