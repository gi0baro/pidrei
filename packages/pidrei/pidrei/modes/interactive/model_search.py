"""Mirror of pi coding-agent src/modes/interactive/model-search.ts.

Items are ``{"id", "provider", "name"?, "label"?}`` records; ``label`` is the
model's own label (`Model.label`).
"""

import re

from pidrei_ai.types import AnyModel


def get_model_search_text(item: dict) -> str:
    model_id = item["id"]
    provider = item["provider"]
    return f"{model_id} {provider} {provider}/{model_id} {provider} {model_id}{_search_suffix(item)}"


def _search_suffix(item: dict) -> str:
    name = f" {item['name']}" if item.get("name") else ""
    label = f" {item['label']}" if item.get("label") else ""
    return f"{name}{label}"


# Half a word-boundary match per rank step: a lower rank wins among near-equal matches, while a
# better match still wins. "3b" must find Llama-3.2-3B (rank 1) before the preset gemma-3-12b,
# which matches only through "3-12b" and scores about 8 worse.
RANK_SEARCH_PENALTY = 5


def get_model_search_penalty(model: AnyModel) -> float:
    """Fuzzy-search score penalty for a model's `rank`, to pass as `fuzzy_filter`'s `get_penalty`."""
    return (model.rank if model.rank is not None else 0) * RANK_SEARCH_PENALTY


def get_model_selector_search_text(item: dict) -> str:
    """Search text for the /model selector.

    Exact provider-prefixed queries should rank before proxy-provider IDs
    like openrouter/openai/gpt-5, so keep the bare model ID out of the
    leading position.
    """
    model_id = item["id"]
    provider = item["provider"]
    return f"{provider} {provider}/{model_id} {provider} {model_id}{_search_suffix(item)}"


# Python's `\w` is letters, numbers and `_`, so this splits on everything but `\p{L}\p{N}`, as pi.
_NON_WORD_RE = re.compile(r"[\W_]+")


def _split_model_label(value: str) -> list[str]:
    return [word for word in _NON_WORD_RE.split(value.lower()) if word]


def get_distinct_model_name(model_id: str, name: str | None) -> str | None:
    """Returns the model name when it has words the ID does not.

    For example a renamed override like "MiniMax M3 [rasmus@openrouter, parasail]" for
    "minimax/minimax-m3". Names that only restate the ID with different casing, separators, or a
    dropped namespace/version suffix ("Claude Sonnet 4.5 (EU)" for
    "eu.anthropic.claude-sonnet-4-5-20250929-v1:0") return None.
    """
    name = name.strip() if name else ""
    if not name:
        return None
    id_words = _split_model_label(model_id)
    id_tokens = set(id_words)
    compact_id = "".join(id_words)

    # Single-character words must match a whole ID token: "4" is not covered by "mistral-small-2603".
    def is_covered(word: str) -> bool:
        return word in id_tokens or (len(word) > 1 and word in compact_id)

    return None if all(is_covered(word) for word in _split_model_label(name)) else name
