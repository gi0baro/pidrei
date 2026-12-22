"""Mirror of pi tui test/fuzzy.test.ts."""

from pidrei_tui.fuzzy import fuzzy_filter, fuzzy_match


# fuzzyMatch


def test_empty_query_matches_everything_with_score_0():
    result = fuzzy_match("", "anything")
    assert result["matches"] is True
    assert result["score"] == 0


def test_query_longer_than_text_does_not_match():
    result = fuzzy_match("longquery", "short")
    assert result["matches"] is False


def test_exact_match_has_good_score():
    result = fuzzy_match("test", "test")
    assert result["matches"] is True
    assert result["score"] < 0  # Should be negative due to consecutive bonuses


def test_characters_must_appear_in_order():
    match_in_order = fuzzy_match("abc", "aXbXc")
    assert match_in_order["matches"] is True

    match_out_of_order = fuzzy_match("abc", "cba")
    assert match_out_of_order["matches"] is False


def test_case_insensitive_matching():
    result = fuzzy_match("ABC", "abc")
    assert result["matches"] is True

    result2 = fuzzy_match("abc", "ABC")
    assert result2["matches"] is True


def test_consecutive_matches_score_better_than_scattered_matches():
    consecutive = fuzzy_match("foo", "foobar")
    scattered = fuzzy_match("foo", "f_o_o_bar")

    assert consecutive["matches"] is True
    assert scattered["matches"] is True
    assert consecutive["score"] < scattered["score"]


def test_word_boundary_matches_score_better():
    at_boundary = fuzzy_match("fb", "foo-bar")
    not_at_boundary = fuzzy_match("fb", "afbx")

    assert at_boundary["matches"] is True
    assert not_at_boundary["matches"] is True
    assert at_boundary["score"] < not_at_boundary["score"]


# #11220: greedy alignment took o, p, u from "openrouter", so the real "opus" scored worst
def test_scores_a_contiguous_occurrence_instead_of_an_earlier_scattered_alignment():
    opus = fuzzy_match("opus", "openrouter openrouter/anthropic/claude-opus-4.1")
    sonnet = fuzzy_match("opus", "openrouter openrouter/anthropic/claude-sonnet-4.5")
    gpt_oss = fuzzy_match("opus", "openrouter openrouter/openai/gpt-oss-120b")

    assert opus["score"] < sonnet["score"]
    assert opus["score"] < gpt_oss["score"]


def test_uses_the_best_contiguous_occurrence_not_the_first():
    embedded_first = fuzzy_match("opus", "xxopus opus")
    boundary_only = fuzzy_match("opus", "xxxxxx opus")

    assert embedded_first["score"] == boundary_only["score"]


def test_matches_swapped_alpha_numeric_tokens():
    result = fuzzy_match("codex52", "gpt-5.2-codex")
    assert result["matches"] is True


# Greedy alignment took o, p from "anthropic" and u from "claude", so Sonnet ranked above Opus
def test_aligns_a_word_followed_by_a_version_at_that_word():
    opus = "anthropic anthropic/claude-opus-5-5 anthropic claude-opus-5-5 Claude Opus 5.5"
    sonnet = "anthropic anthropic/claude-sonnet-5-5 anthropic claude-sonnet-5-5 Claude Sonnet 5.5"

    for query in ("opus55", "opus5"):
        assert fuzzy_match(query, opus)["score"] < fuzzy_match(query, sonnet)["score"], query


def test_uses_the_swapped_query_when_it_scores_better_not_only_when_the_query_does_not_match():
    opus = "anthropic anthropic/claude-opus-5-5 anthropic claude-opus-5-5 Claude Opus 5.5"
    sonnet = "anthropic anthropic/claude-sonnet-5-5 anthropic claude-sonnet-5-5 Claude Sonnet 5.5"

    assert fuzzy_match("55opus", opus)["score"] < fuzzy_match("55opus", sonnet)["score"]
    assert fuzzy_match("55opus", opus)["score"] == fuzzy_match("opus55", opus)["score"] + 5


# fuzzyFilter


def test_empty_query_returns_all_items_unchanged():
    items = ["apple", "banana", "cherry"]
    result = fuzzy_filter(items, "", lambda x: x)
    assert result == items


def test_filters_out_non_matching_items():
    items = ["apple", "banana", "cherry"]
    result = fuzzy_filter(items, "an", lambda x: x)
    assert "banana" in result
    assert "apple" not in result
    assert "cherry" not in result


def test_sorts_results_by_match_quality():
    items = ["a_p_p", "app", "application"]
    result = fuzzy_filter(items, "app", lambda x: x)

    # "app" should be first (exact consecutive match at start)
    assert result[0] == "app"


def test_prioritizes_exact_matches_over_longer_prefix_matches():
    items = ["clone", "cl"]
    result = fuzzy_filter(items, "cl", lambda x: x)

    assert result == ["cl", "clone"]


def test_works_with_custom_get_text_function():
    items = [
        {"name": "foo", "id": 1},
        {"name": "bar", "id": 2},
        {"name": "foobar", "id": 3},
    ]
    result = fuzzy_filter(items, "foo", lambda item: item["name"])

    assert len(result) == 2
    assert "foo" in [r["name"] for r in result]
    assert "foobar" in [r["name"] for r in result]


# #11220: "radius radius/gpt" contains a, s, t, r, a in order, so every radius model matched there
def test_ranks_a_model_containing_the_query_above_models_matching_a_shared_provider_prefix():
    items = [
        "radius radius/gpt-5.4 radius gpt-5.4 GPT 5.4",
        "radius radius/agentic radius agentic Agentic",
        "radius radius/gpt-6-sol radius gpt-6-sol GPT 6 Sol",
        "radius radius/gpt-6-astra radius gpt-6-astra GPT 6 Astra",
    ]
    result = fuzzy_filter(items, "astra", lambda x: x)

    assert result[0] == items[3]


def test_matches_slash_separated_provider_model_queries_against_reordered_text():
    item = {"id": "gpt-5.5", "provider": "openai-codex"}
    result = fuzzy_filter([item], "openai-codex/gpt-5.5", lambda model: f"{model['id']} {model['provider']}")

    assert result == [item]


def test_adds_the_penalty_to_the_match_score_it_reorders_close_matches_but_not_a_clearly_better_one():
    items = [
        {"text": "qwen3.8-27b-draft", "penalty": 40},
        {"text": "qwen3.8-27b", "penalty": 0},
        {"text": "llama-3b", "penalty": 20},
    ]

    def text(item):
        return item["text"]

    def penalty(item):
        return item["penalty"]

    # Equal scores keep the input order, so the draft comes first without a penalty.
    assert [text(item) for item in fuzzy_filter(items, "qwen", text)] == ["qwen3.8-27b-draft", "qwen3.8-27b"]
    assert [text(item) for item in fuzzy_filter(items, "qwen", text, penalty)] == ["qwen3.8-27b", "qwen3.8-27b-draft"]
    # "3b" matches llama-3b as a word, qwen3.8-27b only through scattered letters.
    assert fuzzy_filter(items, "3b", text, penalty)[0]["text"] == "llama-3b"
