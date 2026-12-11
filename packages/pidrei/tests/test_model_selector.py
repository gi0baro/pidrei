"""Mirror of pi coding-agent test/model-selector.test.ts.

pi vitest-mocks `modelRuntime.refresh`; here the instance attribute is
replaced with a stub returning the same result.
"""

import re
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import tonio.colored as tonio

from pidrei.core.keybindings import KeybindingsManager
from pidrei.modes.interactive.components.model_selector import ModelSelectorComponent
from pidrei.modes.interactive.theme import init_theme
from pidrei.utils.ansi import strip_ansi
from pidrei_ai.registry import ModelsRefreshResult
from pidrei_tui import set_keybindings

from .harness import create_harness
from .render_request_helpers import RenderRequests


@pytest.fixture(autouse=True)
async def _setup():
    await init_theme("dark")
    # Keybindings are a global singleton; reset per test.
    set_keybindings(KeybindingsManager.in_memory())


def fake_tui():
    return SimpleNamespace(request_render=lambda: None)


def render(selector: ModelSelectorComponent) -> str:
    return strip_ansi("\n".join(selector.render(120)))


_LISTED_ROW_RE = re.compile(r"^(→ | {2})(✓ | {2})\S.* \[")


def listed_rows(selector: ModelSelectorComponent) -> list[str]:
    """The model rows, without the cursor and current-model columns."""
    lines = strip_ansi("\n".join(selector.render(160))).split("\n")
    return [line[4:].rstrip() for line in lines if _LISTED_ROW_RE.match(line)]


@pytest.mark.tonio
async def test_keeps_the_current_model_marked_while_browsing():
    harness = await create_harness(
        models=[
            {"id": "current-model", "name": "Current Model", "reasoning": True},
            {"id": "browsed-model", "name": "Browsed Model", "reasoning": True},
        ]
    )
    refresh_released = tonio.Event()

    # pi's background catalog refresh is still pending when its synchronous
    # test body finishes; here it completes on another thread and would reset
    # the selection to the current model mid-test, so it is held pending.
    async def pending_refresh(_options=None, *, _requested_only=False):
        if _requested_only:
            # The refresh the harness's provider registration requested, on its own coroutine: it can get
            # here when it starts after the replacement below. Not the selector's refresh.
            return ModelsRefreshResult(aborted=False, errors={})
        await refresh_released.wait()
        return ModelsRefreshResult(aborted=False, errors={})

    harness.session.model_runtime.refresh = pending_refresh
    try:
        current_model = harness.get_model("current-model")
        selector = ModelSelectorComponent(
            fake_tui(),
            current_model,
            harness.session.model_runtime,
            [],
            lambda *args: None,
            lambda *args: None,
        )

        def get_model_row(model_id: str) -> str | None:
            row = next((line for line in render(selector).split("\n") if f"{model_id} [" in line), None)
            return row.rstrip() if row is not None else None

        assert get_model_row("current-model") == f"→ ✓ current-model [{current_model.provider}]"
        selector.handle_input("\x1b[B")
        assert get_model_row("current-model") == f"  ✓ current-model [{current_model.provider}]"
        assert get_model_row("browsed-model") == f"→   browsed-model [{current_model.provider}]"
        selector.dispose()
    finally:
        refresh_released.set()
        harness.cleanup()


# #5916
@pytest.mark.tonio
async def test_shows_model_names_that_differ_from_the_id():
    harness = await create_harness(
        models=[
            {"id": "minimax/minimax-m3", "name": "MiniMax M3 [parasail]"},
            {"id": "claude-sonnet-4-5", "name": "Claude Sonnet 4.5"},
        ]
    )
    try:
        provider = harness.get_model("minimax/minimax-m3").provider
        selector = ModelSelectorComponent(
            fake_tui(), None, harness.session.model_runtime, [], lambda *args: None, lambda *args: None
        )

        rows = [line[4:].rstrip() for line in render(selector).split("\n")]
        assert f"minimax/minimax-m3 (MiniMax M3 [parasail]) [{provider}]" in rows
        assert f"claude-sonnet-4-5 [{provider}]" in rows
        selector.dispose()
    finally:
        harness.cleanup()


@pytest.mark.tonio
async def test_shows_model_labels_and_finds_models_by_them():
    harness = await create_harness(
        models=[
            {"id": "qwen3.8-27b", "label": "preset"},
            {"id": "z-lab/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M", "label": "hf cache · draft for qwen3.8-27b", "rank": 3},
        ]
    )
    try:
        provider = harness.get_model("qwen3.8-27b").provider
        selector = ModelSelectorComponent(
            fake_tui(), None, harness.session.model_runtime, [], lambda *args: None, lambda *args: None, "draft"
        )

        assert listed_rows(selector) == [
            f"z-lab/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M · hf cache · draft for qwen3.8-27b [{provider}]",
        ]
        selector.dispose()
    finally:
        harness.cleanup()


# Orders search matches by rank.
# llama.cpp's entries for one preset: the preset, its model file from the cache, its draft.
_RANKED_MODELS = [
    {"id": "z-lab/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M", "rank": 3},
    {"id": "unsloth/Qwen3.8-27B-GGUF:Q4_K_M", "rank": 2},
    {"id": "bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M", "rank": 1},
    {"id": "qwen3.8-27b"},
    {"id": "gemma-3-12b"},
]


async def search_ranked_models(query: str) -> list[str]:
    harness = await create_harness(models=_RANKED_MODELS)
    try:
        selector = ModelSelectorComponent(
            fake_tui(), None, harness.session.model_runtime, [], lambda *args: None, lambda *args: None, query
        )
        ids = [row.split(" ")[0] for row in listed_rows(selector)]
        selector.dispose()
        return ids
    finally:
        harness.cleanup()


@pytest.mark.tonio
async def test_puts_the_lower_rank_first_among_similar_matches():
    # By score alone, the draft comes before the cached model file.
    assert await search_ranked_models("27b") == [
        "qwen3.8-27b",
        "unsloth/Qwen3.8-27B-GGUF:Q4_K_M",
        "z-lab/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M",
    ]


@pytest.mark.tonio
async def test_keeps_a_clearly_better_match_of_a_higher_rank_first():
    # "3B" is a word in the Llama ID; the presets match only through a 3 and a later b.
    assert (await search_ranked_models("3b"))[0] == "bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M"


@pytest.mark.tonio
async def test_moves_by_one_page_with_remapped_selection_page_keys():
    # #7629
    set_keybindings(KeybindingsManager.in_memory({"tui.select.pageUp": "alt+v", "tui.select.pageDown": "ctrl+v"}))
    harness = await create_harness(models=[{"id": f"model-{index:02d}"} for index in range(12)])
    refresh_released = tonio.Event()

    # Held pending, as in the first test: a refresh finishing mid-test resets the selection.
    async def pending_refresh(_options=None, *, _requested_only=False):
        if _requested_only:
            # The refresh the harness's provider registration requested, on its own coroutine: it can get
            # here when it starts after the replacement below. Not the selector's refresh.
            return ModelsRefreshResult(aborted=False, errors={})
        await refresh_released.wait()
        return ModelsRefreshResult(aborted=False, errors={})

    harness.session.model_runtime.refresh = pending_refresh
    try:
        selected: list = []
        selector = ModelSelectorComponent(
            fake_tui(),
            None,
            harness.session.model_runtime,
            [],
            lambda model, *args: selected.append(model),
            lambda: None,
        )

        selector.handle_input("\x16")  # Ctrl+V
        selector.handle_input("\x16")
        selector.handle_input("\x1bv")  # Alt+V
        selector.handle_input("\r")

        assert [model.id for model in selected] == ["model-01"]
        selector.dispose()
    finally:
        refresh_released.set()
        harness.cleanup()


@pytest.mark.tonio
async def test_keeps_the_selection_when_a_cursor_key_leaves_the_query_unchanged():
    harness = await create_harness(models=[{"id": "alpha-1"}, {"id": "alpha-2"}, {"id": "alpha-3"}])
    refresh_released = tonio.Event()

    # Held pending, as in the first test: a refresh finishing mid-test resets the selection.
    async def pending_refresh(_options=None, *, _requested_only=False):
        if _requested_only:
            # The refresh the harness's provider registration requested, on its own coroutine: it can get
            # here when it starts after the replacement below. Not the selector's refresh.
            return ModelsRefreshResult(aborted=False, errors={})
        await refresh_released.wait()
        return ModelsRefreshResult(aborted=False, errors={})

    harness.session.model_runtime.refresh = pending_refresh
    try:
        selector = ModelSelectorComponent(
            fake_tui(), None, harness.session.model_runtime, [], lambda *args: None, lambda *args: None
        )

        for char in "alpha":
            selector.handle_input(char)
        selector.handle_input("\x1b[B")
        selector.handle_input("\x1b[B")
        browsed = selected_model_id(selector)
        selector.handle_input("\x1b[D")  # Left
        selector.handle_input("\x1b[H")  # Home

        assert selected_model_id(selector) == browsed
        assert browsed != "alpha-1"
        selector.dispose()
    finally:
        refresh_released.set()
        harness.cleanup()


# #12676
@pytest.mark.tonio
async def test_continues_the_search_term_from_model_term_when_typing():
    harness = await create_harness(models=[{"id": "alpha-1"}, {"id": "alpha-2"}, {"id": "beta-1"}])
    try:
        selected: list = []
        selector = ModelSelectorComponent(
            fake_tui(),
            None,
            harness.session.model_runtime,
            [],
            lambda model, *args: selected.append(model),
            lambda: None,
            "alpha",
        )

        selector.handle_input("-")
        selector.handle_input("2")
        assert selector.get_search_input().get_value() == "alpha-2"

        selector.handle_input("\r")
        assert [model.id for model in selected] == ["alpha-2"]
        selector.dispose()
    finally:
        harness.cleanup()


@pytest.mark.tonio
async def test_uses_the_configured_save_binding():
    set_keybindings(KeybindingsManager.in_memory({"app.models.save": "ctrl+r"}))
    harness = await create_harness()
    try:
        current_model = harness.get_model()
        save_default_calls = []
        selector = ModelSelectorComponent(
            fake_tui(),
            current_model,
            harness.session.model_runtime,
            [],
            lambda *args: None,
            lambda *args: None,
            None,
            save_default_calls.append,
        )

        assert "Ctrl+R to set as default" in render(selector)
        selector.handle_input("\x13")
        assert save_default_calls == []
        selector.handle_input("\x12")
        assert save_default_calls == [current_model]
    finally:
        harness.cleanup()


@pytest.mark.tonio
async def test_lists_every_catalog_that_failed_to_refresh():
    harness = await create_harness()
    try:

        async def failing_refresh(_options=None, *, _requested_only=False):
            return ModelsRefreshResult(
                aborted=False,
                errors={"openai": Exception("unavailable"), "anthropic": Exception("unavailable")},
            )

        harness.session.model_runtime.refresh = failing_refresh

        tui = RenderRequests()
        selector = ModelSelectorComponent(
            tui,
            harness.get_model(),
            harness.session.model_runtime,
            [],
            lambda *args: None,
            lambda *args: None,
        )

        await tui.until(lambda: "Could not refresh" in render(selector))

        assert "Could not refresh 2 model catalogs (openai, anthropic); showing cached models." in render(selector)
    finally:
        harness.cleanup()


# #9109: when the catalog refresh lands


def selected_model_id(selector: ModelSelectorComponent) -> str | None:
    row = next((line for line in render(selector).split("\n") if line.startswith("→")), None)
    return re.sub(r"^→\s*(✓\s*)?", "", row).split(" ")[0] if row is not None else None


@asynccontextmanager
async def open_with_pending_refresh():
    """Opens the selector with the refresh in flight, so a test can browse first and then let it land."""
    harness = await create_harness(models=[{"id": "alpha-1"}, {"id": "alpha-2"}, {"id": "alpha-3"}, {"id": "beta-1"}])
    refresh_released = tonio.Event()

    async def pending_refresh(_options=None, *, _requested_only=False):
        if _requested_only:
            # The refresh the harness's provider registration requested, on its own coroutine: it can get
            # here when it starts after the replacement below. Not the selector's refresh.
            return ModelsRefreshResult(aborted=False, errors={})
        await refresh_released.wait()
        return ModelsRefreshResult(aborted=False, errors={})

    harness.session.model_runtime.refresh = pending_refresh
    tui = RenderRequests()
    try:
        selector = ModelSelectorComponent(
            tui,
            harness.get_model("alpha-1"),
            harness.session.model_runtime,
            [],
            lambda *args: None,
            lambda *args: None,
        )

        async def finish_refresh() -> None:
            refresh_released.set()
            await tui.until(lambda: "Model catalogs refreshed." in render(selector))

        yield harness, selector, finish_refresh
        selector.dispose()
    finally:
        refresh_released.set()
        harness.cleanup()


@pytest.mark.tonio
async def test_keeps_the_selection_on_the_browsed_model_when_the_refresh_lands():
    async with open_with_pending_refresh() as (_harness, selector, finish_refresh):
        selector.handle_input("\x1b[B")
        selector.handle_input("\x1b[B")

        await finish_refresh()

        assert selected_model_id(selector) == "alpha-3"


@pytest.mark.tonio
async def test_keeps_the_selection_while_a_search_query_is_active_when_the_refresh_lands():
    async with open_with_pending_refresh() as (_harness, selector, finish_refresh):
        for char in "alpha":
            selector.handle_input(char)
        selector.handle_input("\x1b[B")
        browsed = selected_model_id(selector)

        await finish_refresh()

        assert selected_model_id(selector) == browsed
        assert browsed != "alpha-1"


@pytest.mark.tonio
async def test_follows_the_selected_model_when_new_rows_shift_its_position():
    async with open_with_pending_refresh() as (harness, selector, finish_refresh):
        selector.handle_input("\x1b[B")
        model_runtime = harness.session.model_runtime
        snapshot = model_runtime.get_available_snapshot()
        model_runtime.get_available_snapshot = lambda: [replace(snapshot[0], id="added-model"), *snapshot]

        await finish_refresh()

        assert selected_model_id(selector) == "alpha-2"
        selector.handle_input("\x1b[A")
        selector.handle_input("\x1b[A")
        assert selected_model_id(selector) == "alpha-1"


@pytest.mark.tonio
async def test_falls_back_to_the_current_model_when_the_selected_model_disappears():
    async with open_with_pending_refresh() as (harness, selector, finish_refresh):
        selector.handle_input("\x1b[B")
        model_runtime = harness.session.model_runtime
        remaining = [model for model in model_runtime.get_available_snapshot() if model.id != "alpha-2"]
        model_runtime.get_available_snapshot = lambda: remaining

        await finish_refresh()

        assert selected_model_id(selector) == "alpha-1"
