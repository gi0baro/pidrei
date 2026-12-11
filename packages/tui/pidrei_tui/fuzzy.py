"""Fuzzy matching utilities (port of pi tui ``fuzzy.ts``).

Matches if all query characters appear in order (not necessarily consecutive).
Lower score = better match.
"""

import re
from collections.abc import Iterable


__all__ = ["fuzzy_filter", "fuzzy_match"]

_WORD_BOUNDARY_RE = re.compile(r"[\s\-_./:]")
_ALPHA_NUMERIC_RE = re.compile(r"^(?P<letters>[a-z]+)(?P<digits>[0-9]+)$")
_NUMERIC_ALPHA_RE = re.compile(r"^(?P<digits>[0-9]+)(?P<letters>[a-z]+)$")
_TOKEN_SPLIT_RE = re.compile(r"[\s/]+")


def _score_positions(text_lower: str, positions: Iterable[int]) -> float:
    score = 0.0
    last_match_index = -1
    consecutive_matches = 0

    for i in positions:
        # Reward consecutive matches
        if last_match_index == i - 1:
            consecutive_matches += 1
            score -= consecutive_matches * 5
        else:
            consecutive_matches = 0
            # Penalize gaps
            if last_match_index >= 0:
                score += (i - last_match_index - 1) * 2

        # Reward word boundary matches
        if i == 0 or _WORD_BOUNDARY_RE.search(text_lower[i - 1]) is not None:
            score -= 10

        # Slight penalty for later matches
        score += i * 0.1

        last_match_index = i

    return score


def _match_query(normalized_query: str, text_lower: str) -> dict:
    if len(normalized_query) == 0:
        return {"matches": True, "score": 0}

    if len(normalized_query) > len(text_lower):
        return {"matches": False, "score": 0}

    # Greedy alignment: each query character at its first occurrence after the previous one.
    positions: list[int] = []
    last_match_index = -1
    for char in normalized_query:
        i = text_lower.find(char, last_match_index + 1)
        if i == -1:
            return {"matches": False, "score": 0}
        positions.append(i)
        last_match_index = i

    score = _score_positions(text_lower, positions)

    # The greedy alignment can scatter the query over an earlier, unrelated part of the text,
    # e.g. "opus" in "openrouter openrouter/anthropic/claude-opus" takes o, p, u from "openrouter".
    # Also score every contiguous occurrence and keep the best alignment.
    start = text_lower.find(normalized_query)
    while start != -1:
        score = min(score, _score_positions(text_lower, range(start, start + len(normalized_query))))
        start = text_lower.find(normalized_query, start + 1)

    if normalized_query == text_lower:
        score -= 100

    return {"matches": True, "score": score}


def fuzzy_match(query: str, text: str) -> dict:
    """Return ``{"matches": bool, "score": float}`` for *query* against *text*."""
    query_lower = query.lower()
    text_lower = text.lower()

    primary_match = _match_query(query_lower, text_lower)
    if primary_match["matches"]:
        return primary_match

    alpha_numeric_match = _ALPHA_NUMERIC_RE.match(query_lower)
    numeric_alpha_match = _NUMERIC_ALPHA_RE.match(query_lower)
    if alpha_numeric_match is not None:
        swapped_query = f"{alpha_numeric_match.group('digits')}{alpha_numeric_match.group('letters')}"
    elif numeric_alpha_match is not None:
        swapped_query = f"{numeric_alpha_match.group('letters')}{numeric_alpha_match.group('digits')}"
    else:
        swapped_query = ""

    if not swapped_query:
        return primary_match

    swapped_match = _match_query(swapped_query, text_lower)
    if not swapped_match["matches"]:
        return primary_match

    return {"matches": True, "score": swapped_match["score"] + 5}


def fuzzy_filter(items: list, query: str, get_text, get_penalty=None) -> list:
    """Filter and sort *items* by fuzzy match quality (best matches first).

    Supports whitespace- and slash-separated tokens: all tokens must match.
    `get_penalty` adds to an item's match score (lower is better), which demotes the item
    among similar matches without hiding it.
    """
    if not query.strip():
        return items

    tokens = [t for t in _TOKEN_SPLIT_RE.split(query.strip()) if t]

    if not tokens:
        return items

    results = []

    for item in items:
        text = get_text(item)
        total_score = 0.0
        all_match = True

        for token in tokens:
            match = fuzzy_match(token, text)
            if match["matches"]:
                total_score += match["score"]
            else:
                all_match = False
                break

        if all_match:
            if get_penalty is not None:
                total_score += get_penalty(item)
            results.append((item, total_score))

    results.sort(key=lambda entry: entry[1])
    return [item for item, _score in results]
