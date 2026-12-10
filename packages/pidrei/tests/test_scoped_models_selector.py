"""Mirror of pi coding-agent test/scoped-models-selector.test.ts."""

import pytest

from pidrei.core.keybindings import KeybindingsManager
from pidrei.modes.interactive.components.scoped_models_selector import ScopedModelsSelectorComponent
from pidrei.modes.interactive.theme import init_theme
from pidrei.utils.ansi import strip_ansi
from pidrei_tui import set_keybindings

from .harness import create_harness


ENTER = "\r"
CTRL_A = "\x01"
CTRL_X = "\x18"
DOWN = "\x1b[B"


@pytest.fixture(autouse=True)
async def _setup():
    await init_theme("dark")
    set_keybindings(KeybindingsManager.in_memory())


@pytest.fixture
def harnesses(request):
    created: list = []
    request.addfinalizer(lambda: [harness.cleanup() for harness in created])
    return created


def render(selector: ScopedModelsSelectorComponent) -> str:
    return strip_ansi("\n".join(selector.render(120)))


def get_marker_states(selector: ScopedModelsSelectorComponent, models: list[dict]) -> list[bool]:
    lines = render(selector).split("\n")
    states = []
    for model in models:
        line = next((candidate for candidate in lines if f"{model['id']} [" in candidate), None)
        if line is None:
            raise AssertionError(f"Expected rendered row for {model['id']}")
        states.append(line[2:].startswith("✓ "))
    return states


async def create_selector(harnesses: list, models: list[dict]) -> ScopedModelsSelectorComponent:
    harness = await create_harness(
        models=[{key: model[key] for key in ("id", "name", "rank", "label") if key in model} for model in models]
    )
    harnesses.append(harness)
    provider = harness.models[0].provider

    def on_change(enabled_model_ids) -> None:
        for model in models:
            model["enabled"] = enabled_model_ids is None or f"{provider}/{model['id']}" in enabled_model_ids

    return ScopedModelsSelectorComponent(
        {
            "allModels": list(harness.models),
            "enabledModelIds": [f"{provider}/{model['id']}" for model in models if model["enabled"]],
        },
        {"onChange": on_change, "onPersist": lambda *args: None, "onCancel": lambda: None},
    )


# #5916
@pytest.mark.tonio
async def test_shows_model_names_that_differ_from_the_id(harnesses):
    selector = await create_selector(
        harnesses,
        [
            {"id": "model-a", "name": "Model A", "enabled": True},
            {"id": "model-b", "name": "Renamed B", "enabled": True},
        ],
    )
    provider = harnesses[0].models[0].provider

    rows = [line[4:].rstrip() for line in render(selector).split("\n")]
    assert f"model-a [{provider}]" in rows
    assert f"model-b (Renamed B) [{provider}]" in rows


@pytest.mark.tonio
async def test_marks_every_model_after_enabling_all(harnesses):
    models = [
        {"id": "model-a", "name": "Model A", "enabled": True},
        {"id": "model-b", "name": "Model B", "enabled": False},
        {"id": "model-c", "name": "Model C", "enabled": False},
    ]
    selector = await create_selector(harnesses, models)

    selector.handle_input(CTRL_A)

    assert [model["enabled"] for model in models] == [True, True, True]
    assert get_marker_states(selector, models) == [True, True, True]
    assert "all enabled" in render(selector)


@pytest.mark.tonio
async def test_disables_only_the_selected_model_after_enabling_all(harnesses):
    models = [
        {"id": "model-a", "name": "Model A", "enabled": True},
        {"id": "model-b", "name": "Model B", "enabled": False},
        {"id": "model-c", "name": "Model C", "enabled": False},
    ]
    selector = await create_selector(harnesses, models)

    selector.handle_input(CTRL_A)
    selector.handle_input(ENTER)

    assert [model["enabled"] for model in models] == [False, True, True]
    assert get_marker_states(selector, models) == [False, True, True]


@pytest.mark.tonio
async def test_enables_only_the_selected_model_after_clearing_all(harnesses):
    models = [
        {"id": "model-a", "name": "Model A", "enabled": True},
        {"id": "model-b", "name": "Model B", "enabled": True},
        {"id": "model-c", "name": "Model C", "enabled": True},
    ]
    selector = await create_selector(harnesses, models)

    selector.handle_input(CTRL_X)
    assert [model["enabled"] for model in models] == [False, False, False]
    assert get_marker_states(selector, models) == [False, False, False]

    selector.handle_input(ENTER)
    assert [model["enabled"] for model in models] == [True, False, False]
    assert get_marker_states(selector, models) == [True, False, False]


@pytest.mark.tonio
async def test_restores_the_all_enabled_state_after_re_enabling_the_last_disabled_model(harnesses):
    models = [
        {"id": "model-a", "name": "Model A", "enabled": True},
        {"id": "model-b", "name": "Model B", "enabled": False},
        {"id": "model-c", "name": "Model C", "enabled": False},
    ]
    selector = await create_selector(harnesses, models)

    selector.handle_input(CTRL_A)  # enable all -> None
    selector.handle_input(ENTER)  # disable model-a; enabled models re-sort first: [b, c, a]
    selector.handle_input(DOWN)
    selector.handle_input(DOWN)  # move selection back to model-a
    selector.handle_input(ENTER)  # re-enable model-a

    assert [model["enabled"] for model in models] == [True, True, True]
    assert get_marker_states(selector, models) == [True, True, True]
    assert "all enabled" in render(selector)


@pytest.mark.tonio
async def test_shows_model_labels_and_orders_search_matches_by_rank(harnesses):
    selector = await create_selector(
        harnesses,
        [
            {"id": "z-lab/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M", "name": "", "enabled": True, "rank": 3, "label": "draft"},
            {"id": "unsloth/Qwen3.8-27B-GGUF:Q4_K_M", "name": "", "enabled": True, "rank": 2, "label": "same repo"},
        ],
    )
    provider = harnesses[0].models[0].provider

    # By score alone, the draft's earlier "qwen" wins.
    for char in "qwen":
        selector.handle_input(char)

    rows = [line[4:].rstrip() for line in render(selector).split("\n") if f"[{provider}]" in line]
    assert rows == [
        f"unsloth/Qwen3.8-27B-GGUF:Q4_K_M · same repo [{provider}]",
        f"z-lab/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M · draft [{provider}]",
    ]


# Regression test for #12245: the /login fix applied to /scoped-models.
@pytest.mark.tonio
async def test_selects_the_best_match_after_typing_a_query_even_after_scrolling(harnesses):
    models = [
        {"id": "gpt-4o", "name": "GPT-4o", "enabled": True},
        {"id": "gpt-4o-mini", "name": "GPT-4o mini", "enabled": True},
        {"id": "claude", "name": "Claude", "enabled": True},
        {"id": "gemini", "name": "Gemini", "enabled": True},
    ]
    selector = await create_selector(harnesses, models)

    for _ in range(3):
        selector.handle_input(DOWN)
    for char in "gpt-4o":
        selector.handle_input(char)
    selector.handle_input(ENTER)

    assert [model["enabled"] for model in models] == [False, True, True, True]


@pytest.mark.tonio
async def test_keeps_the_selection_when_a_cursor_key_leaves_the_query_unchanged(harnesses):
    models = [
        {"id": "gpt-4o", "name": "GPT-4o", "enabled": True},
        {"id": "gpt-4o-mini", "name": "GPT-4o mini", "enabled": True},
        {"id": "claude", "name": "Claude", "enabled": True},
    ]
    selector = await create_selector(harnesses, models)

    for char in "gpt":
        selector.handle_input(char)
    selector.handle_input(DOWN)
    selector.handle_input("\x1b[D")  # Left
    selector.handle_input(ENTER)

    assert [model["enabled"] for model in models] == [True, False, True]
