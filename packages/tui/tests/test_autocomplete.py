"""Mirror of pi tui test/autocomplete.test.ts."""

import json
import os
import shlex
import shutil
import sys

import pytest

from pidrei_tui.autocomplete import CombinedAutocompleteProvider
from pidrei_utils.cancel import CancelToken


def _resolve_fd_path():
    return shutil.which("fd")


def _setup_folder(base_dir, dirs=None, files=None):
    for directory in dirs or []:
        os.makedirs(os.path.join(base_dir, directory), exist_ok=True)
    for file_path, contents in (files or {}).items():
        full_path = os.path.join(base_dir, file_path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w") as handle:
            handle.write(contents)


_FD_PATH = _resolve_fd_path()

requires_fd = pytest.mark.skipif(_FD_PATH is None, reason="fd is not available")


def _require_fd_path():
    if not _FD_PATH:
        raise Exception("fd is not available")
    return _FD_PATH


async def get_suggestions(provider, lines, cursor_line, cursor_col, force=False):
    return await provider.get_suggestions(lines, cursor_line, cursor_col, {"signal": CancelToken(), "force": force})


@pytest.fixture
def fd_dirs(tmp_path):
    """Root/cwd/outside layout used by the fd @ suggestion tests."""
    base_dir = tmp_path / "cwd"
    outside_dir = tmp_path / "outside"
    base_dir.mkdir()
    outside_dir.mkdir()
    return {"root": str(tmp_path), "base": str(base_dir), "outside": str(outside_dir)}


# extractPathPrefix


@pytest.mark.tonio
async def test_extracts_slash_from_hey_slash_when_forced():
    provider = CombinedAutocompleteProvider([], "/tmp")
    lines = ["hey /"]
    cursor_line = 0
    cursor_col = 5  # After the "/"

    result = await get_suggestions(provider, lines, cursor_line, cursor_col, True)

    assert result is not None, "Should return suggestions for root directory"
    assert result["prefix"] == "/", "Prefix should be '/'"


@pytest.mark.tonio
async def test_extracts_slash_a_from_slash_a_when_forced():
    provider = CombinedAutocompleteProvider([], "/tmp")
    lines = ["/A"]
    cursor_line = 0
    cursor_col = 2  # After the "A"

    result = await get_suggestions(provider, lines, cursor_line, cursor_col, True)

    # This might return None if /A doesn't match anything, which is fine
    # We're mainly testing that the prefix extraction works
    if result is not None:
        assert result["prefix"] == "/A", "Prefix should be '/A'"


@pytest.mark.tonio
async def test_does_not_trigger_for_slash_commands():
    provider = CombinedAutocompleteProvider([], "/tmp")
    lines = ["/model"]
    cursor_line = 0
    cursor_col = 6  # After "model"

    result = await get_suggestions(provider, lines, cursor_line, cursor_col, True)

    assert result is None, "Should not trigger for slash commands"


@pytest.mark.tonio
async def test_triggers_for_absolute_paths_after_slash_command_argument():
    provider = CombinedAutocompleteProvider([], "/tmp")
    lines = ["/command /"]
    cursor_line = 0
    cursor_col = 10  # After the second "/"

    result = await get_suggestions(provider, lines, cursor_line, cursor_col, True)

    assert result is not None, "Should trigger for absolute paths in command arguments"
    assert result["prefix"] == "/", "Prefix should be '/'"


# fd @ file suggestions


@requires_fd
@pytest.mark.tonio
async def test_returns_all_files_and_folders_for_empty_at_query(fd_dirs):
    _setup_folder(fd_dirs["base"], dirs=["src"], files={"README.md": "readme"})

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = "@"
    result = await get_suggestions(provider, [line], 0, len(line))

    values = sorted(item["value"] for item in result["items"])
    assert values == sorted(["@README.md", "@src/"])


# #12758: the Editor keeps an item's trigger out of the text, so models never see the `@`
@requires_fd
@pytest.mark.tonio
async def test_marks_the_at_of_file_search_items_as_their_trigger(fd_dirs):
    _setup_folder(fd_dirs["base"], files={"src/main.ts": "x", "@types/global.d.ts": "x"})
    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    for line, value in [("@mai", "@src/main.ts"), ("@sr", "@src/"), ("@ty", "@@types/")]:
        result = await get_suggestions(provider, [line], 0, len(line))
        item = next(entry for entry in result["items"] if entry["value"] == value)
        assert item["trigger"] == "@", line
    tab = await get_suggestions(provider, ["src/ma"], 0, 6, True)
    assert tab["items"] == [{"value": "src/main.ts", "label": "main.ts"}]


# #12758: without its `@`, a completed path must not read as a shell command at the start of a prompt
@requires_fd
@pytest.mark.tonio
async def test_inserts_at_paths_starting_with_an_exclamation_mark_as_dot_slash_paths(fd_dirs):
    _setup_folder(fd_dirs["base"], dirs=["!bin"], files={"!date": "x"})
    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    result = await get_suggestions(provider, ["@!"], 0, 2)
    assert sorted(item["value"] for item in result["items"]) == ["@./!bin/", "@./!date"]
    tab = await get_suggestions(provider, ["!da"], 0, 3, True)
    assert [item["value"] for item in tab["items"]] == ["!date"], "plain path completion is unchanged"


@requires_fd
@pytest.mark.tonio
async def test_recognizes_at_after_cjk_punctuation_without_consuming_the_preceding_text(fd_dirs):
    _setup_folder(fd_dirs["base"], files={"README.md": "readme"})
    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    for before in ["查看，", "　", *"，．：；！？（）［］｛｝“”‘’…—。、「」『』《》【】"]:
        for force in [False, True]:
            line = f"{before}@REA"
            result = await get_suggestions(provider, [line], 0, len(line), force)
            assert result, line
            assert result["prefix"] == "@REA"
            assert [item["value"] for item in result["items"]] == ["@README.md"]
            applied = provider.apply_completion([line], 0, len(line), result["items"][0], result["prefix"])
            assert applied["lines"][0] == f"{before}@README.md "
            assert applied["cursorCol"] == len(applied["lines"][0])


@requires_fd
@pytest.mark.tonio
async def test_recognizes_at_after_opening_wrappers_like_parentheses_and_backticks(fd_dirs):
    _setup_folder(fd_dirs["base"], files={"README.md": "readme"})
    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    for before in ["(", "see (", "[", "`", "<", "{"]:
        line = f"{before}@REA"
        result = await get_suggestions(provider, [line], 0, len(line))
        assert result, line
        assert result["prefix"] == "@REA"
        applied = provider.apply_completion([line], 0, len(line), result["items"][0], result["prefix"])
        assert applied["lines"][0] == f"{before}@README.md "
    embedded = "foo(@REA"
    assert await get_suggestions(provider, [embedded], 0, len(embedded)) is None


@requires_fd
@pytest.mark.tonio
async def test_preserves_cjk_characters_and_embedded_at_in_attachment_paths(fd_dirs):
    _setup_folder(fd_dirs["base"], files={"文档/说明.md": "text", "文档@备份/说明.md": "backup"})
    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    for before in ["", "查看，"]:
        for directory in ["文档", "文档@备份"]:
            prefix = f"@{directory}/说"
            line = before + prefix
            result = await get_suggestions(provider, [line], 0, len(line))
            assert result, line
            assert result["prefix"] == prefix
            assert [item["value"] for item in result["items"]] == [f"@{directory}/说明.md"]


@requires_fd
@pytest.mark.tonio
async def test_completes_quoted_cjk_attachments_after_prose_without_losing_path_segments_or_quotes(fd_dirs):
    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    for separator in [" ", "　", "，", "。"]:
        directory = f"我的{separator}文档"
        _setup_folder(fd_dirs["base"], files={f"{directory}/说明.md": "text", "文档/说明.md": "not the quoted path"})
        line = f'查看：@"{directory}/说"后文'
        cursor_col = line.index('"后文')
        result = await get_suggestions(provider, [line], 0, cursor_col)
        assert result
        assert result["prefix"] == f'@"{directory}/说'
        assert [item["value"] for item in result["items"]] == [f'@"{directory}/说明.md"']
        applied = provider.apply_completion([line], 0, cursor_col, result["items"][0], result["prefix"])
        assert applied["lines"][0] == f'查看：@"{directory}/说明.md" 后文'
        assert applied["cursorCol"] == len(f'查看：@"{directory}/说明.md" ')


@requires_fd
@pytest.mark.tonio
async def test_does_not_interpret_email_addresses_or_at_after_ascii_or_cjk_letters_as_attachment_prefixes(fd_dirs):
    _setup_folder(fd_dirs["base"], files={"README.md": "readme", "example.com": "text"})
    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    for before in ["user", "查看", "あ", "カ", "한", "ㄅ", "𠮷", "が", "禰\U000e0100", "々", "Ａ"]:
        for name in ["REA", "example.com"]:
            line = f"{before}@{name}"
            assert await get_suggestions(provider, [line], 0, len(line)) is None, line


@requires_fd
@pytest.mark.tonio
async def test_matches_file_with_extension_in_query(fd_dirs):
    _setup_folder(fd_dirs["base"], files={"file.txt": "content"})

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = "@file.txt"
    result = await get_suggestions(provider, [line], 0, len(line))

    values = [item["value"] for item in result["items"]]
    assert "@file.txt" in values


# #10972
@requires_fd
@pytest.mark.tonio
async def test_matches_regex_metacharacters_in_queries_literally(fd_dirs):
    _setup_folder(
        fd_dirs["base"],
        files={"pages/[id].tsx": "x", "pages/index.tsx": "x", "pages/(group).ts": "x"},
    )

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    for line, expected in [
        ("@pages/[", "@pages/[id].tsx"),
        ("@pages/(", "@pages/(group).ts"),
        ("@[id", "@pages/[id].tsx"),
    ]:
        result = await get_suggestions(provider, [line], 0, len(line))
        assert [item["value"] for item in result["items"]] == [expected], line


# #12719
@requires_fd
@pytest.mark.tonio
async def test_matches_leading_hyphen_queries_literally_without_treating_them_as_fd_flags(fd_dirs):
    _setup_folder(
        fd_dirs["base"],
        dirs=[".git"],
        files={
            ".gitignore": "ignored-u.txt\nignored--no-ignore.txt\n",
            "ignored-u.txt": "ignored",
            "ignored--no-ignore.txt": "ignored",
            "user-test.ts": "x",
            "src/-config.ts": "x",
            "-top.ts": "x",
            "flag-u.ts": "x",
            "flag--no-ignore.ts": "x",
        },
    )

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    for line, expected in [
        ("@-test", "@user-test.ts"),
        ("@src/-config", "@src/-config.ts"),
        ("@-top", "@-top.ts"),
        ("@-u", "@flag-u.ts"),
        ("@--no-ignore", "@flag--no-ignore.ts"),
    ]:
        result = await get_suggestions(provider, [line], 0, len(line))
        assert [item["value"] for item in result["items"]] == [expected], line


@requires_fd
@pytest.mark.tonio
async def test_filters_are_case_insensitive(fd_dirs):
    _setup_folder(fd_dirs["base"], dirs=["src"], files={"README.md": "readme"})

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = "@re"
    result = await get_suggestions(provider, [line], 0, len(line))

    values = sorted(item["value"] for item in result["items"])
    assert values == ["@README.md"]


@requires_fd
@pytest.mark.tonio
async def test_ranks_directories_before_files(fd_dirs):
    _setup_folder(fd_dirs["base"], dirs=["src"], files={"src.txt": "text"})

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = "@src"
    result = await get_suggestions(provider, [line], 0, len(line))

    first_value = result["items"][0]["value"]
    has_src_file = any(item["value"] == "@src.txt" for item in result["items"])
    assert first_value == "@src/"
    assert has_src_file


@requires_fd
@pytest.mark.tonio
async def test_returns_nested_file_paths(fd_dirs):
    _setup_folder(fd_dirs["base"], files={"src/index.ts": "export {};\n"})

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = "@index"
    result = await get_suggestions(provider, [line], 0, len(line))

    values = [item["value"] for item in result["items"]]
    assert "@src/index.ts" in values


@requires_fd
@pytest.mark.tonio
async def test_matches_deeply_nested_paths(fd_dirs):
    _setup_folder(
        fd_dirs["base"],
        files={
            "packages/tui/src/autocomplete.ts": "export {};",
            "packages/ai/src/autocomplete.ts": "export {};",
        },
    )

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = "@tui/src/auto"
    result = await get_suggestions(provider, [line], 0, len(line))

    values = [item["value"] for item in result["items"]]
    assert "@packages/tui/src/autocomplete.ts" in values
    assert "@packages/ai/src/autocomplete.ts" not in values


@requires_fd
@pytest.mark.tonio
async def test_matches_directory_in_middle_of_path_with_full_path(fd_dirs):
    _setup_folder(
        fd_dirs["base"],
        files={
            "src/components/Button.tsx": "export {};",
            "src/utils/helpers.ts": "export {};",
        },
    )

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = "@components/"
    result = await get_suggestions(provider, [line], 0, len(line))

    values = [item["value"] for item in result["items"]]
    assert "@src/components/Button.tsx" in values
    assert "@src/utils/helpers.ts" not in values


@requires_fd
@pytest.mark.tonio
async def test_scopes_fuzzy_search_to_relative_directories_and_searches_recursively(fd_dirs):
    _setup_folder(
        fd_dirs["outside"],
        files={
            "nested/alpha.ts": "export {};",
            "nested/deeper/also-alpha.ts": "export {};",
            "nested/deeper/zzz.ts": "export {};",
        },
    )

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = "@../outside/a"
    result = await get_suggestions(provider, [line], 0, len(line))

    values = [item["value"] for item in result["items"]]
    assert "@../outside/nested/alpha.ts" in values
    assert "@../outside/nested/deeper/also-alpha.ts" in values
    assert "@../outside/nested/deeper/zzz.ts" not in values


@requires_fd
@pytest.mark.tonio
async def test_ranks_shallower_same_score_at_matches_before_deeper_matches(fd_dirs):
    _setup_folder(
        fd_dirs["base"],
        dirs=["scope/aaa/venv/lib/python3.12/site-packages/pkg/core/profile", "scope/projects"],
    )

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = "@scope/pro"
    result = await get_suggestions(provider, [line], 0, len(line))

    values = [item["value"] for item in result["items"]]
    assert values[0] == "@scope/projects/"
    assert "@scope/aaa/venv/lib/python3.12/site-packages/pkg/core/profile/" in values


@requires_fd
@pytest.mark.tonio
async def test_includes_scoped_direct_children_when_recursive_at_matches_are_flooded(fd_dirs):
    flooded_dirs = [
        f"scope/a{index + 1:03d}/venv/lib/python3.12/site-packages/pkg/core/profile" for index in range(250)
    ]
    _setup_folder(fd_dirs["base"], dirs=["scope/projects", *flooded_dirs])

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = "@scope/pro"
    result = await get_suggestions(provider, [line], 0, len(line))

    values = [item["value"] for item in result["items"]]
    assert values[0] == "@scope/projects/"
    # Should keep deep fuzzy matches after direct children
    assert any("/profile/" in value for value in values)


@requires_fd
@pytest.mark.tonio
async def test_quotes_paths_containing_whitespace_or_cjk_punctuation_for_at_suggestions(fd_dirs):
    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    for separator in [" ", "　", "，", "。"]:
        directory = f"my{separator}folder"
        _setup_folder(fd_dirs["base"], files={f"{directory}/test.txt": "content"})
        line = "@my"
        result = await get_suggestions(provider, [line], 0, len(line))
        assert result
        item = next((entry for entry in result["items"] if entry["value"] == f'@"{directory}/"'), None)
        assert item, directory
        applied = provider.apply_completion([line], 0, len(line), item, result["prefix"])
        continued = await get_suggestions(provider, applied["lines"], 0, applied["cursorCol"])
        assert continued["prefix"] == f'@"{directory}/'
        assert any(entry["value"] == f'@"{directory}/test.txt"' for entry in continued["items"])


@requires_fd
@pytest.mark.tonio
async def test_includes_hidden_paths_but_excludes_dot_git(fd_dirs):
    _setup_folder(
        fd_dirs["base"],
        dirs=[".pi", ".github", ".git"],
        files={
            ".pi/config.json": "{}",
            ".github/workflows/ci.yml": "name: ci",
            ".git/config": "[core]",
        },
    )

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = "@"
    result = await get_suggestions(provider, [line], 0, len(line))

    values = [item["value"] for item in result["items"]] if result else []
    assert "@.pi/" in values
    assert "@.github/" in values
    assert not any(value == "@.git" or value.startswith("@.git/") for value in values)


@requires_fd
@pytest.mark.tonio
async def test_follows_symlinked_directories_for_fuzzy_at_search(fd_dirs):
    _setup_folder(fd_dirs["base"], files={"dir/some_file.txt": "real"})
    _setup_folder(fd_dirs["outside"], files={"some_file.txt": "symlinked"})
    os.symlink("../outside", os.path.join(fd_dirs["base"], "symlinked_dir"))

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = "@some"
    result = await get_suggestions(provider, [line], 0, len(line))

    values = [item["value"] for item in result["items"]] if result else []
    assert "@dir/some_file.txt" in values
    assert "@symlinked_dir/some_file.txt" in values


@requires_fd
@pytest.mark.tonio
async def test_returns_symlinked_directories_when_matching_their_name(fd_dirs):
    _setup_folder(fd_dirs["outside"], files={"nested/file.txt": "symlinked"})
    os.symlink("../outside", os.path.join(fd_dirs["base"], "symlinked_dir"))

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = "@symlinked"
    result = await get_suggestions(provider, [line], 0, len(line))

    values = [item["value"] for item in result["items"]] if result else []
    assert "@symlinked_dir/" in values


@requires_fd
@pytest.mark.tonio
async def test_returns_symlinked_files_without_requiring_type_l(fd_dirs):
    _setup_folder(fd_dirs["base"], files={"original.txt": "content"})
    link_path = os.path.join(fd_dirs["base"], "link.txt")
    os.symlink("original.txt", link_path)

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = "@link"
    result = await get_suggestions(provider, [line], 0, len(line))

    values = [item["value"] for item in result["items"]] if result else []
    assert "@link.txt" in values


@requires_fd
@pytest.mark.tonio
async def test_returns_the_same_at_suggestions_when_the_cwd_path_contains_the_query(fd_dirs):
    normal_base_dir = os.path.join(fd_dirs["root"], "cwd-normal")
    query_in_path_base_dir = os.path.join(fd_dirs["root"], "cwd-plan-repro")
    os.makedirs(normal_base_dir, exist_ok=True)
    os.makedirs(query_in_path_base_dir, exist_ok=True)

    structure = {
        "dirs": ["packages/coding-agent/examples/extensions/plan-mode"],
        "files": {
            "packages/coding-agent/examples/extensions/plan-mode/README.md": "readme",
            "packages/tui/docs/plan.md": "plan",
        },
    }
    _setup_folder(normal_base_dir, **structure)
    _setup_folder(query_in_path_base_dir, **structure)

    query = "@plan"
    normal_provider = CombinedAutocompleteProvider([], normal_base_dir, _require_fd_path())
    query_in_path_provider = CombinedAutocompleteProvider([], query_in_path_base_dir, _require_fd_path())

    normal_result = await get_suggestions(normal_provider, [query], 0, len(query))
    query_in_path_result = await get_suggestions(query_in_path_provider, [query], 0, len(query))

    def normalize(result):
        return sorted(
            f"{item['label']} :: {item.get('description', '')}" for item in (result["items"] if result else [])
        )

    assert normalize(query_in_path_result) == normalize(normal_result)
    assert "plan-mode/ :: packages/coding-agent/examples/extensions/plan-mode" in normalize(normal_result)
    assert "plan.md :: packages/tui/docs/plan.md" in normalize(normal_result)


@requires_fd
@pytest.mark.tonio
async def test_continues_autocomplete_inside_quoted_at_paths(fd_dirs):
    _setup_folder(
        fd_dirs["base"],
        files={
            "my folder/test.txt": "content",
            "my folder/other.txt": "content",
        },
    )

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = '@"my folder/"'
    result = await get_suggestions(provider, [line], 0, len(line) - 1)

    assert result is not None, "Should return suggestions for quoted folder path"
    values = [item["value"] for item in result["items"]]
    assert '@"my folder/test.txt"' in values
    assert '@"my folder/other.txt"' in values


@requires_fd
@pytest.mark.tonio
async def test_applies_quoted_at_completion_without_duplicating_closing_quote(fd_dirs):
    _setup_folder(fd_dirs["base"], files={"my folder/test.txt": "content"})

    provider = CombinedAutocompleteProvider([], fd_dirs["base"], _require_fd_path())
    line = '@"my folder/te"'
    cursor_col = len(line) - 1
    result = await get_suggestions(provider, [line], 0, cursor_col)

    assert result is not None, "Should return suggestions for quoted @ path"
    item = next((entry for entry in result["items"] if entry["value"] == '@"my folder/test.txt"'), None)
    assert item, "Should find test.txt suggestion"

    applied = provider.apply_completion([line], 0, cursor_col, item, result["prefix"])
    assert applied["lines"][0] == '@"my folder/test.txt" '


# fd @ file invocation arguments


@pytest.fixture
def stub_fd(tmp_path):
    """A stub `fd` that logs its argv as one JSON line per invocation and prints nothing."""
    base_dir = tmp_path / "repo"
    base_dir.mkdir()
    argv_log_path = tmp_path / "argv.jsonl"
    script_path = tmp_path / "fake-fd.py"
    script_path.write_text(
        "import json, sys\n"
        f"with open({str(argv_log_path)!r}, 'a') as handle:\n"
        "    handle.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    stub_fd_path = tmp_path / "fake-fd"
    # As pi: a shell wrapper with quoted paths (a shebang cannot quote an interpreter path with spaces).
    stub_fd_path.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script_path))} "$@"\n')
    stub_fd_path.chmod(0o755)

    def read_invocations() -> list[list[str]]:
        return [json.loads(line) for line in argv_log_path.read_text().strip().split("\n") if line]

    return {
        "base": str(base_dir),
        "fd": str(stub_fd_path),
        "log": argv_log_path,
        "read_invocations": read_invocations,
    }


# #12758: without its `@`, a file directly under `/` must not read as a slash command
@pytest.mark.tonio
async def test_quotes_at_paths_of_files_directly_under_the_root(tmp_path):
    listing_path = tmp_path / "fake-fd-listing"
    listing_path.write_text("#!/bin/sh\necho export\n")
    listing_path.chmod(0o755)
    provider = CombinedAutocompleteProvider([], str(tmp_path), str(listing_path))
    result = await get_suggestions(provider, ["@/ex"], 0, 4)
    assert [item["value"] for item in result["items"]] == ['@"/export"']


# #12719
@pytest.mark.tonio
async def test_passes_double_dash_before_the_fd_query_pattern_so_leading_hyphens_are_not_parsed_as_flags(stub_fd):
    _setup_folder(stub_fd["base"], files={"src/-config.ts": "x"})

    provider = CombinedAutocompleteProvider([], stub_fd["base"], stub_fd["fd"])
    for line, expected_pattern in [
        ("@-test", "-test"),
        ("@src/-config", "-config"),
        ("@-u", "-u"),
        ("@--no-ignore", "--no-ignore"),
    ]:
        stub_fd["log"].write_text("")
        await get_suggestions(provider, [line], 0, len(line))
        invocations = stub_fd["read_invocations"]()
        assert len(invocations) > 0, f"expected fd to be invoked for {line}"
        for args in invocations:
            assert args[-2:] == ["--", expected_pattern], f"{line}: {args}"


@pytest.mark.tonio
async def test_omits_double_dash_when_the_at_query_is_empty(stub_fd):
    provider = CombinedAutocompleteProvider([], stub_fd["base"], stub_fd["fd"])
    stub_fd["log"].write_text("")
    await get_suggestions(provider, ["@"], 0, 1)
    invocations = stub_fd["read_invocations"]()
    assert len(invocations) > 0, "expected fd to be invoked for empty @ query"
    for args in invocations:
        assert "--" not in args, f"did not expect -- for empty query: {args}"


# dot-slash path completion


@pytest.mark.tonio
async def test_completes_chinese_path_prefixes_after_whitespace_or_cjk_punctuation_on_tab(tmp_path):
    base_dir = str(tmp_path)
    _setup_folder(base_dir, files={"说明.md": "file", "文档/说明.md": "nested file"})
    provider = CombinedAutocompleteProvider([], base_dir)
    completions = [
        ("说", "说明.md"),
        ("文", "文档/"),
        ("文档/说", "文档/说明.md"),
        ("./文档/说", "./文档/说明.md"),
        (f"{base_dir}/文档/说", f"{base_dir}/文档/说明.md"),
    ]
    for separator in " \t　 ，：；。！？（「《":
        for prefix, value in completions:
            before = f"查看𠮷{separator}"
            line = f"{before}{prefix} 后文"
            cursor_col = len(before) + len(prefix)
            result = await get_suggestions(provider, [line], 0, cursor_col, True)
            assert result, line
            assert result["prefix"] == prefix
            assert [item["value"] for item in result["items"]] == [value]
            applied = provider.apply_completion([line], 0, cursor_col, result["items"][0], result["prefix"])
            assert applied["lines"][0] == f"{before}{value} 后文"
            assert applied["cursorCol"] == len(before) + len(value)


@pytest.mark.tonio
async def test_treats_unquoted_separators_as_boundaries_even_when_a_matching_literal_path_exists(tmp_path):
    base_dir = str(tmp_path)
    _setup_folder(base_dir, files={"归档/说明.md": "other"})
    provider = CombinedAutocompleteProvider([], base_dir)
    for separator in [" ", "　", "，", "。"]:
        directory = f"资料{separator}归档"
        _setup_folder(base_dir, files={f"{directory}/说明.md": "archive"})
        for marker in ["", "@"]:
            line = f"{marker}{directory}/说"
            result = await get_suggestions(provider, [line], 0, len(line), True)
            assert result, line
            assert result["prefix"] == "归档/说"
            assert [item["value"] for item in result["items"]] == ["归档/说明.md"]
        quoted = f'查看，"{directory}/说"后文'
        cursor_col = quoted.index('"后文')
        result = await get_suggestions(provider, [quoted], 0, cursor_col, True)
        assert result
        assert result["prefix"] == f'"{directory}/说'
        assert [item["value"] for item in result["items"]] == [f'"{directory}/说明.md"']
        applied = provider.apply_completion([quoted], 0, cursor_col, result["items"][0], result["prefix"])
        assert applied["lines"][0] == f'查看，"{directory}/说明.md"后文'
        missing = f'查看，"不存在{separator}归档/说'
        assert await get_suggestions(provider, [missing], 0, len(missing), True) is None


@pytest.mark.tonio
async def test_handles_an_empty_prefix_after_whitespace_or_cjk_punctuation_consistently(tmp_path):
    _setup_folder(str(tmp_path), files={"说明.md": "text"})
    provider = CombinedAutocompleteProvider([], str(tmp_path))
    for separator in [" ", "\t", "　", "，", "。"]:
        for force in [False, True]:
            line = f"查看{separator}"
            result = await get_suggestions(provider, [line], 0, len(line), force)
            assert result, line
            assert result["prefix"] == ""
            assert [item["value"] for item in result["items"]] == ["说明.md"]
    assert await get_suggestions(provider, [""], 0, 0) is None


@pytest.mark.tonio
async def test_completes_paths_after_opening_wrappers_like_parens_brackets_braces_angles_and_backticks(tmp_path):
    _setup_folder(str(tmp_path), files={"src/main.ts": "x"})
    provider = CombinedAutocompleteProvider([], str(tmp_path))
    for wrapper in ["(", "[", "{", "<", "`", "((", "(`"]:
        for prefix in ["src/ma", "./src/ma"]:
            before = f"see {wrapper}"
            line = f"{before}{prefix}"
            result = await get_suggestions(provider, [line], 0, len(line), True)
            assert result, line
            assert result["prefix"] == prefix
            value = prefix.replace("src/ma", "src/main.ts")
            assert [item["value"] for item in result["items"]] == [value]
            applied = provider.apply_completion([line], 0, len(line), result["items"][0], result["prefix"])
            assert applied["lines"][0] == f"{before}{value}"


@pytest.mark.tonio
async def test_completes_quoted_paths_after_opening_wrappers(tmp_path):
    _setup_folder(str(tmp_path), files={"my dir/main.ts": "x"})
    provider = CombinedAutocompleteProvider([], str(tmp_path))
    line = 'see ("my dir/ma'
    result = await get_suggestions(provider, [line], 0, len(line), True)
    assert result
    assert result["prefix"] == '"my dir/ma'
    assert [item["value"] for item in result["items"]] == ['"my dir/main.ts"']


@pytest.mark.tonio
async def test_keeps_wrappers_that_are_closed_inside_the_path(tmp_path):
    _setup_folder(str(tmp_path), files={"[slug]/page.tsx": "x", "(group)/layout.tsx": "x"})
    provider = CombinedAutocompleteProvider([], str(tmp_path))
    for prefix, value in [
        ("[slug]/pa", "[slug]/page.tsx"),
        ("(group)/la", "(group)/layout.tsx"),
        ("./[slug]/pa", "./[slug]/page.tsx"),
    ]:
        line = f"see {prefix}"
        result = await get_suggestions(provider, [line], 0, len(line), True)
        assert result, line
        assert result["prefix"] == prefix
        assert [item["value"] for item in result["items"]] == [value]


@pytest.mark.tonio
async def test_preserves_cjk_characters_in_unprefixed_tab_completions(tmp_path):
    _setup_folder(str(tmp_path), files={"文档/说明.md": "text"})
    provider = CombinedAutocompleteProvider([], str(tmp_path))
    line = "文档/说"
    result = await get_suggestions(provider, [line], 0, len(line), True)
    assert result
    assert result["prefix"] == line
    assert [item["value"] for item in result["items"]] == ["文档/说明.md"]


@pytest.mark.tonio
async def test_preserves_dot_slash_prefix_when_completing_paths(tmp_path):
    _setup_folder(str(tmp_path), files={"update.sh": "#!/bin/bash", "utils.ts": "export {};"})

    provider = CombinedAutocompleteProvider([], str(tmp_path))
    line = "./up"
    result = await get_suggestions(provider, [line], 0, len(line), True)

    assert result is not None, "Should return suggestions for ./ path"
    values = [item["value"] for item in result["items"]]
    assert "./update.sh" in values, f"Expected ./update.sh in {values}"


@pytest.mark.tonio
async def test_preserves_dot_slash_prefix_for_directory_completions(tmp_path):
    _setup_folder(str(tmp_path), dirs=["src"], files={"src/index.ts": "export {};"})

    provider = CombinedAutocompleteProvider([], str(tmp_path))
    line = "./sr"
    result = await get_suggestions(provider, [line], 0, len(line), True)

    assert result is not None, "Should return suggestions for ./ directory path"
    values = [item["value"] for item in result["items"]]
    assert "./src/" in values, f"Expected ./src/ in {values}"


# quoted path completion


@pytest.mark.tonio
async def test_quotes_paths_containing_whitespace_or_cjk_punctuation_for_direct_completion(tmp_path):
    provider = CombinedAutocompleteProvider([], str(tmp_path))
    for separator in [" ", "　", "，", "。"]:
        directory = f"my{separator}folder"
        _setup_folder(str(tmp_path), files={f"{directory}/test.txt": "content"})
        line = "my"
        result = await get_suggestions(provider, [line], 0, len(line), True)
        assert result
        item = next((entry for entry in result["items"] if entry["value"] == f'"{directory}/"'), None)
        assert item, directory
        applied = provider.apply_completion([line], 0, len(line), item, result["prefix"])
        continued = await get_suggestions(provider, applied["lines"], 0, applied["cursorCol"], True)
        assert continued["prefix"] == f'"{directory}/'
        assert [entry["value"] for entry in continued["items"]] == [f'"{directory}/test.txt"']


@pytest.mark.tonio
async def test_keeps_quoted_directories_before_files(tmp_path):
    _setup_folder(str(tmp_path), dirs=["z folder", "z，folder"], files={"a.txt": "text"})
    provider = CombinedAutocompleteProvider([], str(tmp_path))
    result = await get_suggestions(provider, [""], 0, 0, True)
    assert result
    assert [item["label"].endswith("/") for item in result["items"]] == [True, True, False]


@pytest.mark.tonio
async def test_continues_completion_inside_quoted_paths(tmp_path):
    _setup_folder(
        str(tmp_path),
        files={
            "my folder/test.txt": "content",
            "my folder/other.txt": "content",
        },
    )

    provider = CombinedAutocompleteProvider([], str(tmp_path))
    line = '"my folder/"'
    result = await get_suggestions(provider, [line], 0, len(line) - 1, True)

    assert result is not None, "Should return suggestions for quoted folder path"
    values = [item["value"] for item in result["items"]]
    assert '"my folder/test.txt"' in values
    assert '"my folder/other.txt"' in values


@pytest.mark.tonio
async def test_applies_quoted_completion_without_duplicating_closing_quote(tmp_path):
    _setup_folder(str(tmp_path), files={"my folder/test.txt": "content"})

    provider = CombinedAutocompleteProvider([], str(tmp_path))
    line = '"my folder/te"'
    cursor_col = len(line) - 1
    result = await get_suggestions(provider, [line], 0, cursor_col, True)

    assert result is not None, "Should return suggestions for quoted path"
    item = next((entry for entry in result["items"] if entry["value"] == '"my folder/test.txt"'), None)
    assert item, "Should find test.txt suggestion"

    applied = provider.apply_completion([line], 0, cursor_col, item, result["prefix"])
    assert applied["lines"][0] == '"my folder/test.txt"'
