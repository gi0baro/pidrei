"""Mirror of pi codemode src/ranking.ts.

The ranker behind tool discovery: Okapi BM25 over a tool's name, its
description and parameters, and its namespace's text, with Unicode word
segmentation. Internal to pidrei-codemode; hosts search through
`discovery.search_catalog()`.

pi segments words with `Intl.Segmenter`, which gives dictionary words for
Chinese, Japanese and Thai. Python has no word segmenter in the stdlib, so the
tokenizer is hand-rolled and gives one token per character of those scripts
(unigrams). Queries and documents tokenize alike, so non-ASCII queries still
find their tools.
"""

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from .declarations import resolve_schema_ref


@dataclass(frozen=True, slots=True)
class SearchDocument:
    """A tool as the ranker sees it: its name, its text, and the text of its namespace."""

    name: str
    # Description and parameter names and descriptions; not the name, which the ranker reads from `name`.
    text: str
    # Name, description, and instructions of the tool's namespace.
    namespace_text: str = ""


def rank_documents(query: str, documents: list[SearchDocument], limit: int) -> list[str]:
    """Okapi BM25 (k1 1.2, b 0.75) over `text`, with the name and the namespace
    as separate fields: the names of the best matches, best first; ties keep
    document order.

    - A tool that matches more of the query's terms, in any field, ranks above
      one that matches fewer, whatever their scores: for `screenshot window`, a
      tool whose description has both words beats `window` whose name has one.
    - A query term in the name scores more than any number of mentions in the
      text.
    - A tool whose whole local name (after the last `__`) is in the query gets
      a bonus worth one more match of every query term, so among tools
      matching as many terms, `peekaboo app` finds `mcp__peekaboo__app` over
      tools that only mention the words.
    - A query that is exactly a tool's name, or its name after a `__`, ranks
      that tool first, before coverage.

    Only `text` is length-normalized, so a long name or long namespace
    instructions do not lower a tool's score. Leave `namespace_text` out when
    every document shares one namespace: its words would then match every
    document."""
    query_terms = dict.fromkeys(tokenize(query))
    if not query_terms or not documents or limit <= 0:
        return []
    indexed = [_index_document(document) for document in documents]
    average_length = sum(document.text_length for document in indexed) / len(indexed) or 1
    idf = {}
    for term in query_terms:
        frequency = sum(
            1
            for document in indexed
            if term in document.name_terms or term in document.text_counts or term in document.namespace_terms
        )
        idf[term] = math.log(1 + (len(indexed) - frequency + 0.5) / (frequency + 0.5))
    full_name_bonus = sum(idf.values())
    exact_query = _normalize_name(query)
    # (exact, covered, score, name) per matching document.
    matches: list[tuple[bool, int, float, str]] = []
    for document in indexed:
        norm = _K1 * (1 - _B + (_B * document.text_length) / average_length)
        score = 0.0
        covered = 0
        for term in query_terms:
            count = document.text_counts.get(term, 0)
            weight = (
                (_NAME_WEIGHT if term in document.name_terms else 0)
                + (_NAMESPACE_WEIGHT if term in document.namespace_terms else 0)
                + (count * (_K1 + 1)) / (count + norm)
            )
            if weight > 0:
                covered += 1
            score += idf[term] * weight
        if score == 0:
            continue
        local = document.local_name_terms
        if local and all(term in query_terms for term in local):
            score += full_name_bonus
        matches.append((_is_exact_name_query(exact_query, document.name), covered, score, document.name))
    # `sorted` is stable, so ties keep document order.
    ranked = sorted(matches, key=lambda match: (not match[0], -match[1], -match[2]))
    return [name for _exact, _covered, _score, name in ranked[:limit]]


_K1 = 1.2

_B = 0.75

# A query term in the name counts this many times its IDF. The text part of a
# term is at most `K1 + 1` (2.2) times its IDF and about 1 for a single
# mention, so a name match beats any number of mentions in the text.
_NAME_WEIGHT = 3

# A query term in the namespace text counts this many times its IDF. Every
# tool of the namespace shares it, so it helps find the namespace but not the
# tool in it.
_NAMESPACE_WEIGHT = 0.5


@dataclass(frozen=True, slots=True)
class _IndexedDocument:
    """A document split into the fields the ranker weighs differently."""

    name: str
    # Terms of the name: `mcp`, `app`, `thread`, `read` for `mcp__app__thread_read`.
    name_terms: frozenset[str]
    # Terms of the name after its last `__`, the part models say: `thread`, `read`.
    local_name_terms: tuple[str, ...]
    text_counts: dict[str, int]
    text_length: int
    namespace_terms: frozenset[str]


def _index_document(document: SearchDocument) -> _IndexedDocument:
    text_counts: dict[str, int] = {}
    for term in tokenize(document.text):
        text_counts[term] = text_counts.get(term, 0) + 1
    return _IndexedDocument(
        name=document.name,
        name_terms=frozenset(tokenize(document.name)),
        local_name_terms=tuple(dict.fromkeys(tokenize(document.name.split("__")[-1]))),
        text_counts=text_counts,
        text_length=sum(text_counts.values()),
        namespace_terms=frozenset(tokenize(document.namespace_text)),
    )


_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)

_CAMEL_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])")
_ACRONYM_BOUNDARY = re.compile(r"([A-Z]+)([A-Z][a-z])")
_NON_ALPHANUMERIC = re.compile(r"[^a-z0-9]+")
_ASCII_WORD = re.compile(r"[a-z0-9]+")
_SIBILANT_PLURAL = re.compile(r"(ches|shes|sses|xes|zes)$")

# Scripts written without spaces between words: each character is its own
# token (pi's `Intl.Segmenter` gives dictionary words). Blocks are enough:
# only letters, marks and numbers are kept, so symbols in them never reach
# the check. Han, Hiragana, Katakana, Thai, Lao, Tibetan, Myanmar, Khmer.
_UNIGRAM_BLOCKS = (
    (0x0E00, 0x0EFF),  # Thai, Lao
    (0x0F00, 0x0FFF),  # Tibetan
    (0x1000, 0x109F),  # Myanmar
    (0x1780, 0x17FF),  # Khmer
    (0x2E80, 0x2FDF),  # CJK Radicals Supplement, Kangxi Radicals
    (0x3005, 0x3007),  # ideographic iteration and closing marks, ideographic zero
    (0x3021, 0x3029),  # Hangzhou numerals
    (0x3038, 0x303B),
    (0x3040, 0x30FF),  # Hiragana, Katakana
    (0x31F0, 0x31FF),  # Katakana Phonetic Extensions
    (0x3400, 0x4DBF),  # CJK Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xA9E0, 0xA9FF),  # Myanmar Extended-B
    (0xAA60, 0xAA7F),  # Myanmar Extended-A
    (0xF900, 0xFAFF),  # CJK Compatibility Ideographs
    (0xFF66, 0xFF9F),  # halfwidth Katakana
    (0x1AFF0, 0x1B16F),  # Kana Extended-B, Kana Supplement, Kana Extended-A, Small Kana Extension
    (0x20000, 0x3FFFF),  # CJK Extensions B onwards, CJK Compatibility Ideographs Supplement
)


def _is_unigram_script(char: str) -> bool:
    code = ord(char)
    return any(start <= code <= end for start, end in _UNIGRAM_BLOCKS)


def _segment_words(text: str) -> list[str]:
    """Words of non-ASCII text: runs of letters, marks and numbers, with each
    character of a script written without spaces as its own word, its
    combining marks attached. A mark with no letter or number before it is
    dropped, as pi's segmenter leaves it outside any word."""
    words: list[str] = []
    word: list[str] = []
    # Whether `word` is one unigram-script character with its marks.
    unigram = False
    for char in text:
        kind = unicodedata.category(char)[0]
        if kind == "M":
            if word:
                word.append(char)
            continue
        if kind in "LN":
            if _is_unigram_script(char):
                if word:
                    words.append("".join(word))
                word = [char]
                unigram = True
                continue
            if unigram:
                words.append("".join(word))
                word = []
                unigram = False
            word.append(char)
            continue
        if word:
            words.append("".join(word))
            word = []
        unigram = False
    if word:
        words.append("".join(word))
    return words


def tokenize(text: str) -> list[str]:
    """Unicode words with identifier boundaries, without English stop words, in singular form."""
    split = _ACRONYM_BOUNDARY.sub(r"\1 \2", _CAMEL_BOUNDARY.sub(r"\1 \2", unicodedata.normalize("NFC", text))).lower()
    # Plain ASCII splits into the same words at non-alphanumerics, so only other text, such as Chinese
    # written without spaces, goes through the segmentation.
    if split.isascii():
        return [_stem(term) for term in _NON_ALPHANUMERIC.split(split) if term and term not in _STOP_WORDS]
    return [
        _stem(word) if _ASCII_WORD.fullmatch(word) else word
        for word in _segment_words(split)
        if word not in _STOP_WORDS
    ]


def _stem(term: str) -> str:
    """Naive singular form, so `issues` matches `issue` and `searches` matches `search`."""
    if len(term) > 4 and term.endswith("ies"):
        return f"{term[:-3]}y"
    if len(term) > 4 and _SIBILANT_PLURAL.search(term):
        return term[:-2]
    if len(term) > 3 and term.endswith("s") and not term.endswith("ss"):
        return term[:-1]
    return term


_INVALID_NAME_CHARACTER = re.compile(r"[^a-z0-9_$]")


def _normalize_name(name: str) -> str:
    """Lowercase with characters invalid in script identifiers as `_`, so `dev-radius` matches `dev_radius`."""
    return _INVALID_NAME_CHARACTER.sub("_", name.strip().lower())


def _is_exact_name_query(query: str, name: str) -> bool:
    """Whether the whole query is the tool's name: its full name or a suffix
    after a `__` separator, so `thread_read` and `app__thread_read` both name
    `mcp__app__thread_read`."""
    normalized = _normalize_name(name)
    return normalized == query or normalized.endswith(f"__{query}")


def tool_search_text(tool: Any) -> str:
    """Search text of a tool (anything with `description` and `input_schema`):
    its description and its parameters' names and descriptions, following
    local `$ref`s. The ranker reads the name from the document's `name`."""
    parts = [tool.description or ""]
    _schema_text(tool.input_schema, tool.input_schema, parts, {id(tool.input_schema)})
    return " ".join(part for part in parts if part.strip())


def _schema_text(schema: Any, root: Any, parts: list[str], seen: set[int]) -> None:
    """Schema descriptions and property names, recursively, following local
    `$ref`s into `root`. `seen` holds the subschemas already reached through a
    reference, so recursive and shared definitions are read once, and
    definitions no property references are not read. pi's `Set` of schema
    objects is keyed by `id()` here (dicts are unhashable); every subschema
    stays alive in `root` while the walk runs."""
    if not isinstance(schema, dict):
        return
    if isinstance(schema.get("$ref"), str):
        target = resolve_schema_ref(schema["$ref"], root)
        if isinstance(target, dict) and id(target) not in seen:
            seen.add(id(target))
            _schema_text(target, root, parts, seen)
    if isinstance(schema.get("description"), str):
        parts.append(schema["description"])
    if isinstance(schema.get("properties"), dict):
        for name, property_schema in schema["properties"].items():
            parts.append(name)
            _schema_text(property_schema, root, parts, seen)
    _schema_text(schema.get("items"), root, parts, seen)
    for key in ("anyOf", "oneOf", "allOf"):
        variants = schema.get(key)
        if isinstance(variants, list):
            for variant in variants:
                _schema_text(variant, root, parts, seen)
