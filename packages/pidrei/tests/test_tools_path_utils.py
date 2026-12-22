"""Mirror of pi coding-agent test/path-utils.test.ts."""

import os
import unicodedata

import pytest

from pidrei.core.tools.path_utils import (
    PathCandidate,
    PathLookup,
    expand_path,
    find_existing,
    local_entry,
    read_candidates,
    resolve_read_path_blocking,
    resolve_to_cwd,
)
from pidrei_utils.cancel import CancelToken


async def look_up(name: str, cwd) -> str:
    """Where the read tools find `name` in `cwd` on the local file system."""
    return (await find_existing(read_candidates(name, str(cwd)), local_entry)).candidate.absolute_path


def spelling_forms(path: str) -> list[str]:
    """The spellings of `path` the read tools try, in order, before those of it with plain spaces."""
    decomposed = unicodedata.normalize("NFD", path)
    return [
        path,
        path.replace(" AM.", "\u202fAM.", 1),
        decomposed,
        path.replace("'", "\u2019", 1),
        decomposed.replace("'", "\u2019", 1),
    ]


class TestExpandPath:
    def test_expands_tilde_to_home_directory(self):
        assert "~" not in expand_path("~")

    def test_expands_tilde_path_to_home_directory(self):
        assert "~/" not in expand_path("~/Documents/file.txt")

    def test_keeps_tilde_prefixed_filenames_literal(self):
        assert expand_path("~draft.md") == "~draft.md"

    # https://github.com/earendil-works/pi/issues/12758: a leading @ is part of the path, e.g. a project's
    # @types/ directory
    def test_keeps_a_leading_at(self):
        assert expand_path("@types/global.d.ts") == "@types/global.d.ts"

    # A name may really hold a Unicode space (U+3000 in Japanese and Chinese names)
    def test_keeps_unicode_spaces_as_written(self):
        assert expand_path("会議\u3000メモ.md") == "会議\u3000メモ.md"
        assert expand_path("file name.txt") == "file\u00a0name.txt"


class TestResolveToCwd:
    def test_resolves_absolute_paths_as_is(self, tmp_path):
        absolute_path = str(tmp_path / "absolute" / "path" / "file.txt")
        assert resolve_to_cwd(absolute_path, str(tmp_path / "some" / "cwd")) == absolute_path

    def test_resolves_relative_paths_against_cwd(self):
        assert resolve_to_cwd("relative/file.txt", "/some/cwd") == "/some/cwd/relative/file.txt"

    def test_resolves_tilde_prefixed_filenames_against_cwd(self, tmp_path):
        cwd = str(tmp_path / "pidrei-path-utils-cwd")
        assert resolve_to_cwd("~draft.md", cwd) == os.path.join(cwd, "~draft.md")

    # https://github.com/earendil-works/pi/issues/12758
    def test_resolves_at_prefixed_paths_inside_the_at_named_directory(self):
        assert resolve_to_cwd("@types/global.d.ts", "/some/cwd") == "/some/cwd/@types/global.d.ts"

    # What `write` creates, never rewritten
    def test_resolves_unicode_spaces_as_written(self):
        assert resolve_to_cwd("会議\u3000メモ.md", "/some/cwd") == "/some/cwd/会議\u3000メモ.md"
        assert resolve_to_cwd("my\u00a0notes.md", "/some/cwd") == "/some/cwd/my\u00a0notes.md"


class TestResolveReadPath:
    def test_resolves_existing_file_path(self, tmp_path):
        (tmp_path / "test-file.txt").write_text("content")
        assert resolve_read_path_blocking("test-file.txt", str(tmp_path)) == str(tmp_path / "test-file.txt")

    def test_handles_nfc_vs_nfd_unicode_normalization(self, tmp_path):
        import re

        nfd_file_name = "fileé.txt"  # e + combining acute accent
        nfc_file_name = "file\u00e9.txt"  # precomposed e-acute

        assert nfd_file_name != nfc_file_name

        (tmp_path / nfd_file_name).write_text("content")

        result = resolve_read_path_blocking(nfc_file_name, str(tmp_path))
        assert str(tmp_path) in result
        assert re.search(r"file.+\.txt$", result)

    def test_handles_curly_quotes_vs_straight_quotes(self, tmp_path):
        curly_quote_name = "Capture d\u2019cran.txt"
        straight_quote_name = "Capture d'cran.txt"

        assert curly_quote_name != straight_quote_name

        (tmp_path / curly_quote_name).write_text("content")

        assert resolve_read_path_blocking(straight_quote_name, str(tmp_path)) == str(tmp_path / curly_quote_name)

    def test_handles_combined_nfc_and_curly_quote(self, tmp_path):
        nfc_curly_name = "Capture d\u2019\u00e9cran.txt"
        nfc_straight_name = "Capture d'\u00e9cran.txt"

        assert nfc_curly_name != nfc_straight_name

        (tmp_path / nfc_curly_name).write_text("content")

        assert resolve_read_path_blocking(nfc_straight_name, str(tmp_path)) == str(tmp_path / nfc_curly_name)

    def test_handles_macos_screenshot_am_pm_variant_with_narrow_no_break_space(self, tmp_path):
        macos_name = "Screenshot 2024-01-01 at 10.00.00 AM.png"
        user_name = "Screenshot 2024-01-01 at 10.00.00 AM.png"

        (tmp_path / macos_name).write_text("content")

        assert resolve_read_path_blocking(user_name, str(tmp_path)) == str(tmp_path / macos_name)

    # The path as written comes first, the space-normalized one only as a fallback
    @pytest.mark.parametrize(
        ("name", "plain"),
        [
            ("会議\u3000メモ.md", "会議 メモ.md"),
            ("my\u00a0notes.md", "my notes.md"),
            ("Screenshot 2024-01-01 at 10.00.00\u202fAM.png", "Screenshot 2024-01-01 at 10.00.00 AM.png"),
        ],
    )
    @pytest.mark.tonio
    async def test_finds_a_name_as_written_not_its_plain_space_sibling(self, tmp_path, name, plain):
        (tmp_path / name).write_text("real")
        (tmp_path / plain).write_text("sibling")
        assert resolve_read_path_blocking(name, str(tmp_path)) == str(tmp_path / name)
        assert await look_up(name, tmp_path) == str(tmp_path / name)

    @pytest.mark.tonio
    async def test_finds_a_plain_space_name_from_a_no_break_or_ideographic_space(self, tmp_path):
        (tmp_path / "my notes.md").write_text("notes")
        (tmp_path / "会議 メモ.md").write_text("memo")
        assert resolve_read_path_blocking("my\u00a0notes.md", str(tmp_path)) == str(tmp_path / "my notes.md")
        assert await look_up("会議\u3000メモ.md", tmp_path) == str(tmp_path / "会議 メモ.md")

    def test_finds_a_plain_space_names_variant_from_a_no_break_space(self, tmp_path):
        curly = "Capture d\u2019\u00e9cran 2024-01-01.png"
        (tmp_path / curly).write_text("capture")
        given = "Capture d'\u00e9cran\u00a02024-01-01.png"
        assert resolve_read_path_blocking(given, str(tmp_path)) == str(tmp_path / curly)

    @pytest.mark.tonio
    async def test_returns_the_path_as_written_when_nothing_matches(self, tmp_path):
        name = "会議\u3000メモ.md"
        assert resolve_read_path_blocking(name, str(tmp_path)) == str(tmp_path / name)
        assert await look_up("my\u00a0notes.md", tmp_path) == str(tmp_path / "my\u00a0notes.md")

    @pytest.mark.tonio
    async def test_asks_the_given_check_instead_of_the_local_file_system(self, tmp_path):
        asked: list[str] = []
        plain = str(tmp_path / "my notes.md")

        async def probe(candidate: str) -> bool | None:
            asked.append(candidate)
            return True if candidate == plain else None

        found = await find_existing(read_candidates("my\u00a0notes.md", str(tmp_path)), probe)

        assert found == PathLookup(
            kind="found", candidate=PathCandidate(spelling="my notes.md", absolute_path=plain), answer=True
        )
        assert asked == [str(tmp_path / "my\u00a0notes.md"), plain]

    def test_handles_macos_screenshot_lowercase_am_pm_variant(self, tmp_path):
        macos_name = "Screenshot 2024-01-01 at 10.00.00 am.png"
        user_name = "Screenshot 2024-01-01 at 10.00.00 am.png"

        (tmp_path / macos_name).write_text("content")

        assert resolve_read_path_blocking(user_name, str(tmp_path)) == str(tmp_path / macos_name)


class TestReadCandidatesAndFindExisting:
    """pi's `code` on a rejection is an exception class here: `ENOENT` is
    `FileNotFoundError`, `ENOTDIR` is `NotADirectoryError`."""

    @pytest.mark.tonio
    async def test_tries_every_spelling_in_order_deduplicated_and_stops_at_the_first_that_names_an_entry(
        self, tmp_path
    ):
        path = "d'\u00e9\u3000 AM.txt"
        names = dict.fromkeys([*spelling_forms(path), *spelling_forms("d'\u00e9  AM.txt")])
        expected = [str(tmp_path / name) for name in names]
        for hit in range(len(expected) + 1):
            asked: list[str] = []

            async def probe(candidate: str) -> bool | None:
                asked.append(candidate)  # noqa: B023
                return True if len(asked) == hit + 1 else None  # noqa: B023

            lookup = await find_existing(read_candidates(path, str(tmp_path)), probe)
            found = hit < len(expected)
            assert lookup.candidate.absolute_path == expected[hit if found else 0]
            assert lookup.kind == ("found" if found else "missing")
            assert asked == expected[: hit + 1]

    # On disk, a store that treats NFC and NFD as one name (APFS) removes both forms at once: each step expects the
    # first spelling still there. Distinct forms' order is the fake store's test below.
    @pytest.mark.tonio
    async def test_finds_the_first_spelling_still_on_disk_for_every_unicode_space(self, tmp_path):
        for code in [0xA0, *range(0x2000, 0x200B), 0x202F, 0x205F, 0x3000]:
            space = chr(code)
            path = f"10 AM.d'\u00e9{space}memo"
            names = list(dict.fromkeys([*spelling_forms(path), *spelling_forms(path.replace(space, " "))]))
            for name in names:
                (tmp_path / name).write_text("x")
            while (held := next((name for name in names if (tmp_path / name).exists()), None)) is not None:
                assert await look_up(path, tmp_path) == str(tmp_path / held)
                (tmp_path / held).unlink()
            assert await look_up(path, tmp_path) == str(tmp_path / path)

    @pytest.mark.tonio
    async def test_finds_the_first_spelling_a_normalization_insensitive_store_holds(self, tmp_path):
        def key(name: str) -> str:
            return unicodedata.normalize("NFD", str(tmp_path / name))

        path = "10 AM.d'\u00e9\u2000memo"
        names = list(dict.fromkeys([*spelling_forms(path), *spelling_forms(path.replace("\u2000", " "))]))
        files = {key(name) for name in names}

        async def probe(candidate: str) -> bool | None:
            return True if key(candidate) in files else None

        while (held := next((name for name in names if key(name) in files), None)) is not None:
            lookup = await find_existing(read_candidates(path, str(tmp_path)), probe)
            assert lookup.candidate.absolute_path == str(tmp_path / held)
            files.discard(key(held))

    def test_varies_only_the_given_spelling_never_the_working_folder_or_home(self, tmp_path):
        cwd = str(tmp_path / "O'Brien caf\u00e9 10 AM.d")
        places = [candidate.absolute_path for candidate in read_candidates("plan.md", cwd)]
        assert places == [os.path.join(cwd, "plan.md")]
        home = [candidate.spelling for candidate in read_candidates("~/plan\u00a0b.md", cwd)]
        assert home == ["~/plan\u00a0b.md", "~/plan b.md"]

    @pytest.mark.tonio
    async def test_asks_nothing_about_a_path_with_one_spelling(self, tmp_path):
        async def probe(_candidate: str):
            raise AssertionError("asked")

        lookup = await find_existing(read_candidates("plan.md", str(tmp_path)), probe)

        assert lookup == PathLookup(
            kind="unchecked",
            candidate=PathCandidate(spelling="plan.md", absolute_path=str(tmp_path / "plan.md")),
        )

    @pytest.mark.tonio
    async def test_takes_a_folder_or_a_dangling_link_named_as_written_which_lstat_sees(self, tmp_path):
        (tmp_path / "a\u00a0b").mkdir()
        (tmp_path / "c\u00a0d").symlink_to("missing")
        (tmp_path / "a b").write_text("x")
        (tmp_path / "c d").write_text("x")
        assert await look_up("a\u00a0b", tmp_path) == str(tmp_path / "a\u00a0b")
        assert await look_up("c\u00a0d", tmp_path) == str(tmp_path / "c\u00a0d")
        assert resolve_read_path_blocking("c\u00a0d", str(tmp_path)) == str(tmp_path / "c\u00a0d")

    @pytest.mark.parametrize("error", [OSError("not here"), NotADirectoryError("not here")])
    @pytest.mark.tonio
    async def test_moves_on_only_for_absence_any_other_error_ends_the_lookup_on_its_spelling(self, tmp_path, error):
        asked: list[str] = []

        async def probe(candidate: str):
            asked.append(candidate)
            raise FileNotFoundError("missing") if len(asked) == 1 else error

        lookup = await find_existing(read_candidates("a\u00a0b", str(tmp_path)), probe)

        plain = PathCandidate(spelling="a b", absolute_path=str(tmp_path / "a b"))
        assert lookup == PathLookup(kind="failed", candidate=plain, error=error)
        assert asked == [str(tmp_path / "a\u00a0b"), str(tmp_path / "a b")]

    @pytest.mark.tonio
    async def test_a_false_answer_names_an_entry(self, tmp_path):
        """pidrei-only: pi tells `false` from `undefined`; the check here is against None."""

        async def probe(_candidate: str) -> bool:
            return False

        lookup = await find_existing(read_candidates("a\u00a0b", str(tmp_path)), probe)

        assert (lookup.kind, lookup.candidate.spelling, lookup.answer) == ("found", "a\u00a0b", False)

    def test_keeps_a_file_urls_drive_in_its_forms(self, tmp_path):
        candidates = read_candidates("file:///C:/notes/10%20AM.txt", str(tmp_path))
        assert [candidate.spelling for candidate in candidates][:2] == [
            "file:///C:/notes/10%20AM.txt",
            "file:///C:/notes/10%E2%80%AFAM.txt",
        ]

    def test_varies_a_file_urls_decoded_path_the_url_as_given_first(self, tmp_path):
        url = (tmp_path / "caf\u00e9 10 AM.txt").as_uri()
        places = [candidate.absolute_path for candidate in read_candidates(url, str(tmp_path))]
        assert places[0] == str(tmp_path / "caf\u00e9 10 AM.txt")
        assert str(tmp_path / "caf\u00e9 10\u202fAM.txt") in places
        assert str(tmp_path / "cafe\u0301 10 AM.txt") in places

    @pytest.mark.tonio
    async def test_keeps_the_first_absence_when_every_spelling_misses(self, tmp_path):
        lookup = await find_existing(read_candidates("a\u00a0b", str(tmp_path)), local_entry)
        assert (lookup.kind, lookup.candidate.spelling) == ("missing", "a\u00a0b")
        assert isinstance(lookup.absence, FileNotFoundError)
        assert lookup.absence.filename == str(tmp_path / "a\u00a0b")

    @pytest.mark.tonio
    async def test_stops_once_its_token_is_cancelled_before_and_between_probes(self, tmp_path):
        asked: list[str] = []
        cancel = CancelToken()

        async def probe(candidate: str) -> None:
            asked.append(candidate)
            cancel.cancel()

        candidates = read_candidates("a\u00a0b", str(tmp_path))
        with pytest.raises(Exception, match="Operation aborted"):
            await find_existing(candidates, probe, cancel)
        assert asked == [str(tmp_path / "a\u00a0b")]

        # The token is cancelled already now, so nothing is asked.
        with pytest.raises(Exception, match="Operation aborted"):
            await find_existing(candidates, probe, cancel)
        assert len(asked) == 1
