"""Mirror of pi coding-agent src/core/tools/path-utils.ts.

A path that names nothing is told apart by the exception class: pi's
`isAbsence` (`code === "ENOENT"`) is `isinstance(error, FileNotFoundError)`
here, for the local file system and custom operations alike. A probe is
async-only: `None` says "names nothing", any other answer (`False` too) says
the place names an entry.
"""

import os
import re
import unicodedata
import urllib.parse
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import tonio.colored as tonio

from pidrei_utils.cancel import CancelToken

from ...utils.paths import decode_uri_component, normalize_path, resolve_path


def path_exists_blocking(file_path: str) -> bool:
    return os.path.exists(file_path)


def expand_path(file_path: str) -> str:
    """`file_path` with `~` expanded, otherwise as written."""
    return normalize_path(file_path)


def resolve_to_cwd(file_path: str, cwd: str) -> str:
    """Resolve a path relative to the given cwd, as written: what `write` creates.
    Handles ~ expansion and absolute paths."""
    return resolve_path(file_path, cwd)


@dataclass(slots=True, frozen=True)
class PathCandidate:
    """One spelling of a path a tool was given, and where it places."""

    # The spelling, relative or absolute as given (the path as written, or one varied from it).
    spelling: str
    absolute_path: str


def read_candidates(file_path: str, cwd: str) -> list[PathCandidate]:
    """Where a path given to a tool that needs an existing entry may name one,
    in the order tried: the path as written, then its variants, then the path
    with its Unicode spaces as plain ones and that path's variants. Only the
    given spelling is varied, never the cwd or home folder it is placed in; a
    `file://` URL's decoded path is varied, each spelling written back as a
    URL. Deduplicated by place; the first is the path as written. A name that
    really holds U+3000 or U+00A0 is found as written; a model that typed a
    plain space where the name has U+202F, or the reverse, still finds the
    file."""
    candidates: dict[str, PathCandidate] = {}
    for spelling in _spellings(file_path):
        absolute_path = resolve_to_cwd(spelling, cwd)
        candidates.setdefault(absolute_path, PathCandidate(spelling=spelling, absolute_path=absolute_path))
    return list(candidates.values())


def _spellings(file_path: str) -> list[str]:
    """`file_path`'s spellings in the order tried, the path as written first; a file URL as given, then its forms."""
    return [file_path, *_url_forms(file_path)] if file_path.startswith("file://") else _forms(file_path)


# What JS `encodeURIComponent` leaves as is, besides letters and digits.
_URI_COMPONENT_SAFE = "-_.!~*'()"


def _url_forms(href: str) -> list[str]:
    """The changed spellings of file URL `href`: the forms of its decoded path,
    name by name, each name written back percent-encoded, so its `%`, `\\`,
    `?`, `#`, tab or an encoded `/` stays part of it, and the host and a drive
    (`C:`) stay as they are. None for a malformed URL, which placing reports
    as before."""
    try:
        url = urllib.parse.urlsplit(href)
        names = [_forms(decode_uri_component(name)) for name in url.path.split("/")]
    except ValueError:
        return []
    changed: list[str] = []
    for form in range(1, len(names[0])):
        if all(name[form] == name[0] for name in names):
            continue
        path = "/".join(urllib.parse.quote(name[form], safe=_URI_COMPONENT_SAFE).replace("%3A", ":") for name in names)
        changed.append(urllib.parse.urlunsplit(url._replace(path=path)))
    return changed


_UNICODE_SPACES = re.compile("[\u00a0\u2000-\u200a\u202f\u205f\u3000]")


def _forms(path: str) -> list[str]:
    """`path`'s variants, then those of `path` with its Unicode spaces as plain
    ones: as many for every path, in that order (repeats included), so a file
    URL's names are varied alike, form by form. Callers drop the repeats."""
    return [*_variants(path), *_variants(_UNICODE_SPACES.sub(" ", path))]


_NARROW_NO_BREAK_SPACE = "\u202f"
_AM_PM_RE = re.compile(r" (AM|PM)\.", re.IGNORECASE)


def _variants(file_path: str) -> list[str]:
    """`file_path` and the spellings macOS gives names a model types otherwise:
    a narrow no-break space before AM/PM in screenshot names, decomposed (NFD)
    accents, and a curly apostrophe (`Capture d’écran`). NFD is only looked up,
    never written."""
    decomposed = unicodedata.normalize("NFD", file_path)
    return [
        file_path,
        _AM_PM_RE.sub(rf"{_NARROW_NO_BREAK_SPACE}\1.", file_path),
        decomposed,
        file_path.replace("'", "\u2019"),
        decomposed.replace("'", "\u2019"),
    ]


# Asks whether a place names an entry: its answer if so (any value but `None`);
# `None` or a `FileNotFoundError` if it names nothing. Any other error
# (`NotADirectoryError`, denied, offline) ends the lookup.
type PathProbe[T] = Callable[[str], Awaitable[T | None]]


@dataclass(slots=True, frozen=True)
class PathLookup[T]:
    """What `find_existing` found: `unchecked` for a path with one spelling,
    which nothing was asked about (the tool's own check answers); `found` with
    the probe's answer; `missing` when no spelling names an entry, with the
    path as written and the first absence the probe raised, if it did;
    `failed` with the spelling whose probe failed otherwise."""

    kind: Literal["unchecked", "found", "missing", "failed"]
    candidate: PathCandidate
    answer: T | None = None  # `found`
    absence: FileNotFoundError | None = None  # `missing`
    error: Exception | None = None  # `failed`


async def find_existing[T](
    candidates: Sequence[PathCandidate], probe: PathProbe[T], cancel: CancelToken | None = None
) -> PathLookup[T]:
    """The first of `candidates` (from `read_candidates`) that `probe` says
    names an entry, asked one at a time in order. Raises "Operation aborted"
    once `cancel` fires, before and after every probe."""
    written = candidates[0]
    if len(candidates) == 1:
        return PathLookup(kind="unchecked", candidate=written)
    absence: FileNotFoundError | None = None
    for candidate in candidates:
        _throw_if_aborted(cancel)
        answer: T | None = None
        try:
            answer = await probe(candidate.absolute_path)
        except FileNotFoundError as error:
            if absence is None:
                absence = error
        except Exception as error:
            _throw_if_aborted(cancel)
            return PathLookup(kind="failed", candidate=candidate, error=error)
        _throw_if_aborted(cancel)
        if answer is not None:
            return PathLookup(kind="found", candidate=candidate, answer=answer)
    return PathLookup(kind="missing", candidate=written, absence=absence)


def _throw_if_aborted(cancel: CancelToken | None) -> None:
    if cancel is not None and cancel.cancelled:
        raise Exception("Operation aborted")


async def local_entry(absolute_path: str) -> Literal["entry"]:
    """A probe of the local file system: whether an entry is there by `lstat`,
    so a folder or a dangling link named as written wins over another spelling
    and the tool then reports why it can't use it."""
    await tonio.spawn_blocking(os.lstat, absolute_path)
    return "entry"


def accessible(check: Callable[[str], Awaitable[Any]]) -> PathProbe[Literal["accessible"]]:
    """A probe through a custom operations' `access` check: absence is its
    `FileNotFoundError`. Its answer says the check passed, so the tool need
    not ask again."""

    async def probe(absolute_path: str) -> Literal["accessible"]:
        await check(absolute_path)
        return "accessible"

    return probe


def existing(check: Callable[[str], Awaitable[bool]]) -> PathProbe[Literal["exists"]]:
    """A probe through a custom operations' `exists` check: absence is its
    `False`. Its answer says the check passed, so the tool need not ask again."""

    async def probe(absolute_path: str) -> Literal["exists"] | None:
        return "exists" if await check(absolute_path) else None

    return probe


@dataclass(slots=True, frozen=True)
class FileLookup:
    """The file a tool that opens one works on, or what failed, and on which spelling (see `find_file`)."""

    candidate: PathCandidate
    # None when the file was found and checked.
    error: Exception | None = None


async def find_file(
    candidates: Sequence[PathCandidate],
    access: Callable[[str], Awaitable[Any]],
    where: Literal["local", "custom"],
    cancel: CancelToken | None = None,
) -> FileLookup:
    """The file `read`, `edit` and edit's preview work on: the first of
    `candidates` that names an entry, asked of the local file system by
    `lstat` (`where="local"`) or of custom operations through `access`, then
    checked with `access` unless that was the probe. On a failure, the error
    and the spelling it happened on: the path as written when no spelling
    names an entry."""
    lookup = await find_existing(candidates, local_entry if where == "local" else accessible(access), cancel)
    _throw_if_aborted(cancel)
    if lookup.kind == "failed":
        return FileLookup(candidate=lookup.candidate, error=lookup.error)
    if lookup.kind == "missing":
        return FileLookup(candidate=lookup.candidate, error=lookup.absence)
    if lookup.answer == "accessible":
        return FileLookup(candidate=lookup.candidate)
    try:
        await access(lookup.candidate.absolute_path)
    except Exception as error:
        return FileLookup(candidate=lookup.candidate, error=error)
    return FileLookup(candidate=lookup.candidate)


def lookup_failure(candidate: PathCandidate, error: Exception) -> Exception:
    """The error a tool reports when asking about `candidate` failed for another reason than its absence."""
    failure = Exception(f"Could not check {candidate.absolute_path}: {error}")
    failure.__cause__ = error
    return failure


def resolve_read_path_blocking(file_path: str, cwd: str) -> str:
    """The first place of `file_path` in `cwd` that names a local entry (see
    `read_candidates`), else the path as written. For the CLI's `@file`
    arguments, which then check it themselves."""
    candidates = read_candidates(file_path, cwd)
    for candidate in candidates:
        try:
            os.lstat(candidate.absolute_path)
        except FileNotFoundError:
            continue
        except Exception:
            # Denied or failing: not absent, so the caller's own check reports it.
            pass
        return candidate.absolute_path
    return candidates[0].absolute_path
