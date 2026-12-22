"""Mirror of pi tui test/markdown.test.ts."""

import re

import pytest

from pidrei_tui.components import _marked
from pidrei_tui.components.markdown import Markdown
from pidrei_tui.terminal_image import reset_capabilities_cache, set_capabilities
from pidrei_tui.tui_main_screen import TuiMainScreen

from .chalk_like import chalk
from .themes import default_markdown_theme
from .virtual_terminal import VirtualTerminal


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(line: str) -> str:
    return _ANSI_RE.sub("", line)


# Transforms


def test_caches_transformed_markdown_by_source_and_available_width():
    calls: list[dict] = []

    def transform(source: str, available_width: int) -> str:
        calls.append({"source": source, "availableWidth": available_width})
        return f"{source} {available_width}"

    markdown = Markdown("source", 2, 0, default_markdown_theme, None, {"transform": transform})

    assert [strip_ansi(line).strip() for line in markdown.render(80)] == ["source 76"]
    markdown.render(80)
    assert [strip_ansi(line).strip() for line in markdown.render(60)] == ["source 56"]
    assert calls == [
        {"source": "source", "availableWidth": 76},
        {"source": "source", "availableWidth": 56},
    ]

    markdown.set_text("updated")
    assert [strip_ansi(line).strip() for line in markdown.render(60)] == ["updated 56"]
    assert calls[-1] == {"source": "updated", "availableWidth": 56}

    markdown.invalidate()
    markdown.render(60)
    assert calls[-1] == {"source": "updated", "availableWidth": 56}
    assert len(calls) == 4


# Block reuse
#
# pi's "holds rendered blocks weakly, so a full garbage collection releases
# them" has no counterpart: the blocks are held strongly and dropped on
# `invalidate` (see the comment on `Markdown._blocks`).


def _counting_theme(calls: list[str]) -> dict:
    def highlight_code(code: str, lang: str | None = None) -> list[str]:
        calls.append(f"{lang}:{code}")
        return [chalk.green(line) for line in code.split("\n")]

    return {**default_markdown_theme, "highlightCode": highlight_code}


def test_highlights_a_code_block_once_across_streamed_text_and_resizes_and_again_after_invalidate():
    calls: list[str] = []
    markdown = Markdown("```ts\nx\n```", 0, 0, _counting_theme(calls))
    markdown.render(80)
    markdown.set_text("```ts\nx\n```\n\nafter")
    markdown.render(40)
    assert calls == ["ts:x"]
    markdown.invalidate()
    markdown.render(40)
    assert calls == ["ts:x", "ts:x"]


def test_renders_a_block_again_when_the_block_after_it_changes_its_spacing():
    markdown = Markdown("# Title", 0, 0, default_markdown_theme)
    markdown.render(80)
    markdown.set_text("# Title\nfoo")
    assert [strip_ansi(line).strip() for line in markdown.render(80)] == ["Title", "", "foo"]


def test_follows_changed_reference_link_definitions(capabilities_reset):
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": False})
    markdown = Markdown("[a][x]\n\n[x]: https://one.example", 0, 0, default_markdown_theme)
    markdown.render(80)
    markdown.set_text("[a][x]\n\n[x]: https://two.example")
    assert "https://two.example" in strip_ansi("\n".join(markdown.render(80)))


# Streaming lex
#
# #6665: a streaming message re-lexed its whole text on every frame. pi records
# marked's `Lexer.prototype.inlineTokens`; here the recording is what the
# parser instance hands its inline stage. Relaxation: the streamed component is
# told it is streaming (`set_streaming`, which pi does not have: only a
# streaming text keeps its lexed blocks here).


def _record_inline_parses(monkeypatch) -> list[str]:
    parsed: list[str] = []
    inline = _marked._md.inline
    parse = inline.parse

    def recording_parse(src, md, env, tokens):
        parsed.append(src)
        return parse(src, md, env, tokens)

    monkeypatch.setattr(inline, "parse", recording_parse)
    return parsed


def _streamed(text: str, step: int) -> list[str]:
    markdown = Markdown("", 1, 0, default_markdown_theme)
    markdown.set_streaming(True)
    for end in range(step, len(text), step):
        markdown.set_text(text[:end])
        lines = markdown.render(60)
        fresh = Markdown(text[:end], 1, 0, default_markdown_theme).render(60)
        assert lines == fresh, f"prefix {text[:end]!r}"
    markdown.set_text(text)
    return markdown.render(60)


def test_runs_the_inline_pass_only_for_blocks_that_changed(monkeypatch):
    lexed = _record_inline_parses(monkeypatch)
    markdown = Markdown("First **one**.\n\nSecond", 0, 0, default_markdown_theme)
    markdown.set_streaming(True)
    markdown.render(80)
    lexed.clear()
    markdown.set_text("First **one**.\n\nSecond grows.\n\nThird")
    markdown.render(80)
    assert lexed == ["Second grows.", "Third"]


def test_renders_every_streamed_prefix_as_a_fresh_render_does(capabilities_reset):
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": False})
    texts = [
        "# Title\n\nSee issue\n#6665 for details.\n\n- one\n- two\n  - nested *em*\n\n1. Both\n+++ answers\n",
        "Intro.\n\n```ts\nconst a = 1;\n```\n\n| a | b |\n|---|---|\n| *x* | `y` |\n\n> quote **bold**\n> more\n\nEnd.\n",
        "One.\n\n<!-- c1 -->\n\n- item\n  <!-- c2 -->\n\nTwo $x^2$.\n\n$$\n\\frac{1}{2}\n$$\n\nThree.\n",
        # An unclosed inline tag changes how later blocks lex: no autolinks inside <a>, no emphasis inside <pre>.
        "A <a href=x>open\n\nwww.example.com\n\n</a> www.example.org\n\nB <pre>raw\n\n*not em*\n\n</pre> *em*\n",
        # Reference definitions resolve links in earlier blocks.
        "See [foo].\n\nMore [foo].\n\n[foo]: https://a.example\n\nTail [foo].\n",
        "CRLF **one**\r\n\r\n- a\r\n- b\r\n\r\nTwo\r\n",
    ]
    for text in texts:
        for step in (1, 5):
            assert _streamed(text, step) == Markdown(text, 1, 0, default_markdown_theme).render(60)


# PiDrei's own: only a streaming text keeps its lexed blocks, so every other
# component lexes each block again, as before, and keeps nothing.
def test_lexes_every_block_again_unless_its_text_is_streaming(monkeypatch):
    lexed = _record_inline_parses(monkeypatch)
    markdown = Markdown("First **one**.\n\nSecond", 0, 0, default_markdown_theme)
    markdown.render(80)
    markdown.set_text("First **one**.\n\nSecond grows.\n\nThird")
    markdown.render(80)
    assert lexed == ["First **one**.", "Second", "First **one**.", "Second grows.", "Third"]

    markdown.set_streaming(True)
    markdown.set_text("First **one**.\n\nSecond grows.\n\nThird.")
    markdown.render(80)
    lexed.clear()
    markdown.set_text("First **one**.\n\nSecond grows.\n\nThird.\n\nFourth")
    markdown.render(80)
    assert lexed == ["Third.", "Fourth"]

    assert markdown._lexed_blocks
    markdown.set_streaming(False)
    # Dropped at once: a finished message holds no lexed blocks.
    assert markdown._lexed_blocks is None
    lexed.clear()
    markdown.set_text("First **one**.\n\nSecond grows.\n\nThird.\n\nFourth.")
    markdown.render(80)
    assert lexed == ["First **one**.", "Second grows.", "Third.", "Fourth."]


# Line endings


def test_renders_lone_carriage_returns_as_line_breaks():
    text = "one\r\rtwo\r\r- a\r- b"
    expected = Markdown(text.replace("\r", "\n"), 0, 0, default_markdown_theme).render(80)
    assert Markdown(text, 0, 0, default_markdown_theme).render(80) == expected


# Images


def test_keeps_hard_breaks_after_an_inline_image_as_separate_rows(capabilities_reset):
    set_capabilities({"images": "kitty", "trueColor": False, "hyperlinks": False})
    image = "\x1b_Ga=T,f=100,q=2,c=20,r=3,C=1;AAAA\x1b\\"
    markdown = Markdown(f"`{image}`  \n` `  \n` `\n\n- one", 0, 0, default_markdown_theme)
    lines = markdown.render(80)
    assert all("\n" not in line for line in lines)
    assert image in lines[0]
    assert [strip_ansi(line).strip() for line in lines[1:]] == ["", "", "", "- one"]


# Lists


def test_should_render_simple_nested_list():
    markdown = Markdown(
        "- Item 1\n  - Nested 1.1\n  - Nested 1.2\n- Item 2",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)

    # Check that we have content
    assert len(lines) > 0

    # Strip ANSI codes for checking
    plain_lines = [strip_ansi(line) for line in lines]

    # Check structure
    assert any("- Item 1" in line for line in plain_lines)
    assert any("    - Nested 1.1" in line for line in plain_lines)
    assert any("    - Nested 1.2" in line for line in plain_lines)
    assert any("- Item 2" in line for line in plain_lines)


def test_should_render_deeply_nested_list():
    markdown = Markdown(
        "- Level 1\n  - Level 2\n    - Level 3\n      - Level 4",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)
    plain_lines = [strip_ansi(line) for line in lines]

    # Check proper indentation
    assert any("- Level 1" in line for line in plain_lines)
    assert any("    - Level 2" in line for line in plain_lines)
    assert any("        - Level 3" in line for line in plain_lines)
    assert any("            - Level 4" in line for line in plain_lines)


def test_should_render_ordered_nested_list():
    markdown = Markdown(
        "1. First\n   1. Nested first\n   2. Nested second\n2. Second",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)
    plain_lines = [strip_ansi(line) for line in lines]

    assert any("1. First" in line for line in plain_lines)
    assert any("    1. Nested first" in line for line in plain_lines)
    assert any("    2. Nested second" in line for line in plain_lines)
    assert any("2. Second" in line for line in plain_lines)


def test_should_normalize_ordered_list_markers_by_default():
    markdown = Markdown("1. alpha\n1. beta\n1. gamma", 0, 0, default_markdown_theme)

    lines = [strip_ansi(line).rstrip() for line in markdown.render(80)]

    assert lines == ["1. alpha", "2. beta", "3. gamma"]


def test_should_preserve_source_list_markers_when_configured():
    markdown = Markdown(
        "  4. forth\n  3. third\n\n10) ten\n7) seven\n\n+ plus\n* star\n- minus\n+",
        0,
        0,
        default_markdown_theme,
        None,
        {"preserveOrderedListMarkers": True},
    )

    lines = [strip_ansi(line).rstrip() for line in markdown.render(80)]

    assert lines == [
        "4. forth",
        "3. third",
        "",
        "10) ten",
        "7) seven",
        "",
        "+ plus",
        "* star",
        "- minus",
        "+",
    ]


def test_should_render_mixed_ordered_and_unordered_nested_lists():
    markdown = Markdown(
        "1. Ordered item\n   - Unordered nested\n   - Another nested\n2. Second ordered\n   - More nested",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)
    plain_lines = [strip_ansi(line) for line in lines]

    assert any("1. Ordered item" in line for line in plain_lines)
    assert any("    - Unordered nested" in line for line in plain_lines)
    assert any("2. Second ordered" in line for line in plain_lines)


def test_should_render_blank_lines_between_loose_list_items():
    markdown = Markdown(
        "1. Lorem ipsum dolor sit amet.\n"
        "\n"
        "   Ut enim ad minim veniam.\n"
        "\n"
        "2. Duis aute irure dolor.\n"
        "\n"
        "   Excepteur sint occaecat cupidatat.\n"
        "\n"
        "3. Beep boop",
        0,
        0,
        default_markdown_theme,
    )

    lines = [strip_ansi(line).rstrip() for line in markdown.render(80)]

    assert lines == [
        "1. Lorem ipsum dolor sit amet.",
        "",
        "   Ut enim ad minim veniam.",
        "",
        "2. Duis aute irure dolor.",
        "",
        "   Excepteur sint occaecat cupidatat.",
        "",
        "3. Beep boop",
    ]


def test_should_render_task_list_markers():
    markdown = Markdown("- [ ] beep\n- [x] boop", 0, 0, default_markdown_theme)

    lines = [strip_ansi(line).rstrip() for line in markdown.render(80)]

    assert lines == ["- [ ] beep", "- [x] boop"]


def test_should_maintain_numbering_when_code_blocks_are_not_indented_llm_output():
    # When code blocks aren't indented, marked parses each item as a separate list.
    # We use token.start to preserve the original numbering.
    markdown = Markdown(
        "1. First item\n"
        "\n"
        "```typescript\n"
        "// code block\n"
        "```\n"
        "\n"
        "2. Second item\n"
        "\n"
        "```typescript\n"
        "// another code block\n"
        "```\n"
        "\n"
        "3. Third item",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)
    plain_lines = [strip_ansi(line).strip() for line in lines]

    # Find all lines that start with a number and period
    numbered_lines = [line for line in plain_lines if re.match(r"^\d+\.", line)]

    # Should have 3 numbered items
    assert len(numbered_lines) == 3, f"Expected 3 numbered items, got: {', '.join(numbered_lines)}"

    # Check the actual numbers
    assert numbered_lines[0].startswith("1."), f'First item should be "1.", got: {numbered_lines[0]}'
    assert numbered_lines[1].startswith("2."), f'Second item should be "2.", got: {numbered_lines[1]}'
    assert numbered_lines[2].startswith("3."), f'Third item should be "3.", got: {numbered_lines[2]}'


def test_should_indent_wrapped_unordered_list_lines():
    markdown = Markdown("- alpha beta gamma delta epsilon", 0, 0, default_markdown_theme)

    lines = [strip_ansi(line).rstrip() for line in markdown.render(20)]

    assert lines == ["- alpha beta gamma", "  delta epsilon"]


def test_should_indent_wrapped_ordered_list_lines():
    markdown = Markdown("1. alpha beta gamma delta epsilon", 0, 0, default_markdown_theme)

    lines = [strip_ansi(line).rstrip() for line in markdown.render(20)]

    assert lines == ["1. alpha beta gamma", "   delta epsilon"]


def test_should_indent_wrapped_ordered_list_lines_with_multi_digit_markers():
    markdown = Markdown("10. alpha beta gamma delta epsilon", 0, 0, default_markdown_theme)

    lines = [strip_ansi(line).rstrip() for line in markdown.render(21)]

    assert lines == ["10. alpha beta gamma", "    delta epsilon"]


def test_should_indent_wrapped_nested_list_lines():
    markdown = Markdown("- parent\n  - alpha beta gamma delta epsilon", 0, 0, default_markdown_theme)

    lines = [strip_ansi(line).rstrip() for line in markdown.render(24)]

    assert lines == ["- parent", "    - alpha beta gamma", "      delta epsilon"]


def test_should_indent_wrapped_nested_list_lines_under_ordered_parents():
    markdown = Markdown("1. parent\n   - alpha beta gamma delta epsilon", 0, 0, default_markdown_theme)

    lines = [strip_ansi(line).rstrip() for line in markdown.render(24)]

    assert lines == ["1. parent", "    - alpha beta gamma", "      delta epsilon"]


def test_should_render_and_wrap_blockquotes_inside_list_items():
    markdown = Markdown("- > alpha beta gamma delta epsilon zeta", 0, 0, default_markdown_theme)

    lines = [strip_ansi(line).rstrip() for line in markdown.render(24)]

    assert lines == ["- │ alpha beta gamma", "  │ delta epsilon zeta"]


@pytest.mark.tonio
async def test_should_keep_the_quote_color_after_list_bullets_inside_blockquotes():
    quote_color = "123456"
    theme = {
        **default_markdown_theme,
        # Use basic wrappers that do not automatically reopen the outer color after nested resets.
        "quote": lambda text: f"\x1b[38;2;18;52;86m{text}\x1b[39m",
        "listBullet": lambda text: f"\x1b[38;2;129;162;190m{text}\x1b[39m",
    }

    set_capabilities({"images": None, "trueColor": True, "hyperlinks": False})
    terminal = VirtualTerminal(30, 10)
    tui = TuiMainScreen(terminal)
    tui.add_child(Markdown("> - alpha beta gamma delta epsilon\n> 1. one two", 0, 0, theme))
    await tui.start()

    try:
        await terminal.wait_for_render()
        viewport = terminal.get_viewport()
        for word in ["alpha", "delta", "one"]:
            row = next((i for i, line in enumerate(viewport) if word in line), -1)
            assert row != -1, f"Missing {word}: {viewport}"
            col = viewport[row].index(word)
            assert terminal.get_cell(row, col).fg == quote_color, f"Wrong color for {word}"
    finally:
        await tui.stop()
        reset_capabilities_cache()


def test_should_render_and_wrap_code_blocks_inside_list_items():
    markdown = Markdown(
        "- ```ts\n  alpha beta gamma delta epsilon zeta\n  ```",
        0,
        0,
        default_markdown_theme,
    )

    lines = [strip_ansi(line).rstrip() for line in markdown.render(24)]

    assert lines == ["- ```ts", "    alpha beta gamma", "  delta epsilon zeta", "  ```"]


# Tables


def test_should_render_simple_table():
    markdown = Markdown(
        "| Name | Age |\n| --- | --- |\n| Alice | 30 |\n| Bob | 25 |",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)
    plain_lines = [strip_ansi(line) for line in lines]

    # Check table structure
    assert any("Name" in line for line in plain_lines)
    assert any("Age" in line for line in plain_lines)
    assert any("Alice" in line for line in plain_lines)
    assert any("Bob" in line for line in plain_lines)
    # Check for table borders
    assert any("│" in line for line in plain_lines)
    assert any("─" in line for line in plain_lines)


def test_should_render_row_dividers_between_data_rows():
    markdown = Markdown(
        "| Name | Age |\n| --- | --- |\n| Alice | 30 |\n| Bob | 25 |",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)
    plain_lines = [strip_ansi(line) for line in lines]
    divider_lines = [line for line in plain_lines if "┼" in line]

    assert len(divider_lines) == 2, "Expected header + row divider"


def test_should_keep_column_width_at_least_the_longest_word():
    longest_word = "superlongword"
    markdown = Markdown(
        f"| Column One | Column Two |\n| --- | --- |\n| {longest_word} short | otherword |\n| small | tiny |",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(32)
    plain_lines = [strip_ansi(line) for line in lines]
    data_line = next((line for line in plain_lines if longest_word in line), None)
    assert data_line, "Expected data row containing longest word"

    segments = data_line.split("│")[1:-1]
    first_segment = segments[0]
    assert first_segment, "Expected first column segment"
    first_column_width = len(first_segment) - 2

    assert first_column_width >= len(longest_word), (
        f"Expected first column width >= {len(longest_word)}, got {first_column_width}"
    )


def test_should_render_table_with_alignment():
    markdown = Markdown(
        "| Left | Center | Right |\n| :--- | :---: | ---: |\n| A | B | C |\n| Long text | Middle | End |",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)
    plain_lines = [strip_ansi(line) for line in lines]

    # Check headers
    assert any("Left" in line for line in plain_lines)
    assert any("Center" in line for line in plain_lines)
    assert any("Right" in line for line in plain_lines)
    # Check content
    assert any("Long text" in line for line in plain_lines)


def test_should_handle_tables_with_varying_column_widths():
    markdown = Markdown(
        "| Short | Very long column header |\n| --- | --- |\n| A | This is a much longer cell content |\n| B | Short |",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)

    # Should render without errors
    assert len(lines) > 0

    plain_lines = [strip_ansi(line) for line in lines]
    assert any("Very long column header" in line for line in plain_lines)
    assert any("This is a much longer cell content" in line for line in plain_lines)


def test_should_wrap_table_cells_when_table_exceeds_available_width():
    markdown = Markdown(
        "| Command | Description | Example |\n"
        "| --- | --- | --- |\n"
        "| npm install | Install all dependencies | npm install |\n"
        "| npm run build | Build the project | npm run build |",
        0,
        0,
        default_markdown_theme,
    )

    # Render at narrow width that forces wrapping
    lines = markdown.render(50)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    # All lines should fit within width
    for line in plain_lines:
        assert len(line) <= 50, f'Line exceeds width 50: "{line}" (length: {len(line)})'

    # Content should still be present (possibly wrapped across lines)
    all_text = " ".join(plain_lines)
    assert "Command" in all_text, "Should contain 'Command'"
    assert "Description" in all_text, "Should contain 'Description'"
    assert "npm install" in all_text, "Should contain 'npm install'"
    assert "Install" in all_text, "Should contain 'Install'"


@pytest.mark.tonio
async def test_should_not_leak_wrapped_link_styles_into_table_borders_or_plain_cells():
    source = "| Link | Plain |\n| --- | --- |\n| [**one two three four five six**](https://example.com) | normal text |"

    try:
        for hyperlinks in (True, False):
            set_capabilities({"images": None, "trueColor": False, "hyperlinks": hyperlinks})
            terminal = VirtualTerminal(24, 16)
            tui = TuiMainScreen(terminal)
            tui.add_child(Markdown(source, 0, 0, default_markdown_theme))
            await tui.start()

            try:
                await terminal.wait_for_render()
                viewport = terminal.get_viewport()
                row = next(
                    (i for i, line in enumerate(viewport) if "one" in line and "norm" in line),
                    -1,
                )
                assert row != -1, f"Missing wrapped table row: {viewport}"
                line = viewport[row]
                link_col = line.index("one")
                separator_col = line.index("\u2502", link_col)
                plain_col = line.index("norm")
                assert link_col >= 0 and separator_col > link_col and plain_col > separator_col
                assert terminal.get_cell(row, link_col).fg != "default"
                assert terminal.get_cell(row, separator_col).fg == "default"
                assert terminal.get_cell(row, plain_col).fg == "default"
                assert terminal.get_cell(row, link_col).bold is True
                assert terminal.get_cell(row, separator_col).bold is False
                assert terminal.get_cell(row, plain_col).bold is False

                # pi also checks that the dim URL fallback row (hyperlinks off)
                # does not dim the separator or border. pyte has no faint/dim
                # cell attribute, so only the colour and bold leaks above are
                # mirrored; the fallback row is still rendered by this case.
                if not hyperlinks:
                    assert any("https" in viewport_line for viewport_line in viewport), (
                        f"Missing fallback URL row: {viewport}"
                    )
            finally:
                await tui.stop()
    finally:
        reset_capabilities_cache()


@pytest.mark.tonio
async def test_should_restore_the_enclosing_style_after_a_wrapped_table_link():
    quote_color = "123456"
    theme = {
        **default_markdown_theme,
        # Use a basic wrapper that does not automatically reopen itself after nested resets.
        "quote": lambda text: f"\x1b[38;2;18;52;86m{text}\x1b[39m",
        "link": lambda text: f"\x1b[38;2;129;162;190m{text}\x1b[39m",
    }
    source = (
        "> | Link | Plain |\n> | --- | --- |\n> | [one two three four five six](https://example.com) | normal text |"
    )

    set_capabilities({"images": None, "trueColor": True, "hyperlinks": True})
    terminal = VirtualTerminal(28, 10)
    tui = TuiMainScreen(terminal)
    tui.add_child(Markdown(source, 0, 0, theme))
    await tui.start()

    try:
        await terminal.wait_for_render()
        viewport = terminal.get_viewport()
        row = next((i for i, line in enumerate(viewport) if "one" in line and "normal" in line), -1)
        assert row != -1, f"Missing wrapped blockquote table row: {viewport}"
        line = viewport[row]
        link_col = line.index("one")
        separator_col = line.index("\u2502", link_col)
        plain_col = line.index("normal")
        assert link_col >= 0 and separator_col > link_col and plain_col > separator_col

        assert terminal.get_cell(row, link_col).fg != quote_color
        assert terminal.get_cell(row, separator_col).fg == quote_color
        assert terminal.get_cell(row, plain_col).fg == quote_color

        final_row = next((i for i, line in enumerate(viewport) if "five six" in line), -1)
        assert final_row != -1, f"Missing final wrapped link row: {viewport}"
        final_line = viewport[final_row]
        final_link_col = final_line.index("five six")
        final_separator_col = final_line.index("\u2502", final_link_col)
        final_border_col = final_line.rindex("\u2502")
        assert final_link_col >= 0 and final_separator_col > final_link_col and final_border_col > final_separator_col
        assert terminal.get_cell(final_row, final_separator_col).fg == quote_color
        assert terminal.get_cell(final_row, final_border_col).fg == quote_color
    finally:
        await tui.stop()
        reset_capabilities_cache()


def test_should_wrap_long_cell_content_to_multiple_lines():
    markdown = Markdown(
        "| Header |\n| --- |\n| This is a very long cell content that should wrap |",
        0,
        0,
        default_markdown_theme,
    )

    # Render at width that forces the cell to wrap
    lines = markdown.render(25)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    # Should have multiple data rows due to wrapping
    data_rows = [line for line in plain_lines if line.startswith("│") and "─" not in line]
    assert len(data_rows) > 2, f"Expected wrapped rows, got {len(data_rows)} rows"

    # All content should be preserved (may be split across lines)
    all_text = " ".join(plain_lines)
    assert "very long" in all_text, "Should preserve 'very long'"
    assert "cell content" in all_text, "Should preserve 'cell content'"
    assert "should wrap" in all_text, "Should preserve 'should wrap'"


def test_should_wrap_long_unbroken_tokens_inside_table_cells_not_only_at_line_start():
    # Pin to no-hyperlinks so width checks work on plain text without OSC 8 sequences.
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": False})
    url = "https://example.com/this/is/a/very/long/url/that/should/wrap"
    markdown = Markdown(
        f"| Value |\n| --- |\n| prefix {url} |",
        0,
        0,
        default_markdown_theme,
    )

    width = 30
    lines = markdown.render(width)
    reset_capabilities_cache()
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    for line in plain_lines:
        assert len(line) <= width, f'Line exceeds width {width}: "{line}" (length: {len(line)})'

    # Borders should stay intact (exactly 2 vertical borders for a 1-col table)
    table_lines = [line for line in plain_lines if line.startswith("│")]
    assert len(table_lines) > 0, "Expected table rows to render"
    for line in table_lines:
        border_count = line.count("│")
        assert border_count == 2, f'Expected 2 borders, got {border_count}: "{line}"'

    # Strip box drawing characters + whitespace so we can assert the URL is preserved
    # even if it was split across multiple wrapped lines.
    extracted = re.sub(r"[│├┤─\s]", "", "".join(plain_lines))
    assert "prefix" in extracted, "Should preserve 'prefix'"
    assert url in extracted, "Should preserve URL"


def test_should_wrap_styled_inline_code_inside_table_cells_without_breaking_borders():
    markdown = Markdown(
        "| Code |\n| --- |\n| `averyveryveryverylongidentifier` |",
        0,
        0,
        default_markdown_theme,
    )

    width = 20
    lines = markdown.render(width)
    joined_output = "\n".join(lines)
    assert "\x1b[33m" in joined_output, "Inline code should be styled (yellow)"

    plain_lines = [strip_ansi(line).rstrip() for line in lines]
    for line in plain_lines:
        assert len(line) <= width, f'Line exceeds width {width}: "{line}" (length: {len(line)})'

    table_lines = [line for line in plain_lines if line.startswith("│")]
    for line in table_lines:
        border_count = line.count("│")
        assert border_count == 2, f'Expected 2 borders, got {border_count}: "{line}"'


def test_should_handle_extremely_narrow_width_gracefully():
    markdown = Markdown(
        "| A | B | C |\n| --- | --- | --- |\n| 1 | 2 | 3 |",
        0,
        0,
        default_markdown_theme,
    )

    # Very narrow width
    lines = markdown.render(15)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    # Should not crash and should produce output
    assert len(lines) > 0, "Should produce output"

    # Lines should not exceed width
    for line in plain_lines:
        assert len(line) <= 15, f'Line exceeds width 15: "{line}" (length: {len(line)})'


def test_should_render_table_correctly_when_it_fits_naturally():
    markdown = Markdown(
        "| A | B |\n| --- | --- |\n| 1 | 2 |",
        0,
        0,
        default_markdown_theme,
    )

    # Wide width where table fits naturally
    lines = markdown.render(80)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    # Should have proper table structure
    header_line = next((line for line in plain_lines if "A" in line and "B" in line), None)
    assert header_line, "Should have header row"
    assert "│" in header_line, "Header should have borders"

    separator_line = next((line for line in plain_lines if "├" in line and "┼" in line), None)
    assert separator_line, "Should have separator row"

    data_line = next((line for line in plain_lines if "1" in line and "2" in line), None)
    assert data_line, "Should have data row"


def test_should_respect_padding_x_when_calculating_table_width():
    markdown = Markdown(
        "| Column One | Column Two |\n| --- | --- |\n| Data 1 | Data 2 |",
        2,  # paddingX = 2
        0,
        default_markdown_theme,
    )

    # Width 40 with paddingX=2 means contentWidth=36
    lines = markdown.render(40)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    # All lines should respect width
    for line in plain_lines:
        assert len(line) <= 40, f'Line exceeds width 40: "{line}" (length: {len(line)})'

    # Table rows should have left padding
    table_row = next((line for line in plain_lines if "│" in line), None)
    assert table_row is not None and table_row.startswith("  "), "Table should have left padding"


def test_should_not_add_a_trailing_blank_line_when_table_is_the_last_rendered_block():
    markdown = Markdown(
        "| Name |\n| --- |\n| Alice |",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    assert plain_lines[-1] != "", f"Expected table to end without a blank line: {plain_lines!r}"


# Combined features


def test_should_render_lists_and_tables_together():
    markdown = Markdown(
        "# Test Document\n\n- Item 1\n  - Nested item\n- Item 2\n\n| Col1 | Col2 |\n| --- | --- |\n| A | B |",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)
    plain_lines = [strip_ansi(line) for line in lines]

    # Check heading
    assert any("Test Document" in line for line in plain_lines)
    # Check list
    assert any("- Item 1" in line for line in plain_lines)
    assert any("    - Nested item" in line for line in plain_lines)
    # Check table
    assert any("Col1" in line for line in plain_lines)
    assert any("│" in line for line in plain_lines)


# Backslash escapes


def test_should_normalize_escaped_punctuation_by_default():
    markdown = Markdown('"\\"', 0, 0, default_markdown_theme)

    lines = [strip_ansi(line).rstrip() for line in markdown.render(80)]

    assert lines == ['""']


def test_should_preserve_source_backslash_escapes_when_configured():
    markdown = Markdown('"\\"', 0, 0, default_markdown_theme, None, {"preserveBackslashEscapes": True})

    lines = [strip_ansi(line).rstrip() for line in markdown.render(80)]

    assert lines == ['"\\"']


# Pre-styled text (thinking traces)


def test_should_preserve_gray_italic_styling_after_inline_code():
    # This replicates how thinking content is rendered in assistant-message.ts
    markdown = Markdown(
        "This is thinking with `inline code` and more text after",
        1,
        0,
        default_markdown_theme,
        {
            "color": chalk.gray,
            "italic": True,
        },
    )

    lines = markdown.render(80)
    joined_output = "\n".join(lines)

    # Should contain the inline code block
    assert "inline code" in joined_output

    # The output should have ANSI codes for gray (90) and italic (3)
    assert "\x1b[90m" in joined_output, "Should have gray color code"
    assert "\x1b[3m" in joined_output, "Should have italic code"

    # Verify that inline code is styled (theme uses yellow)
    assert "\x1b[33m" in joined_output, "Should style inline code"


def test_should_preserve_gray_italic_styling_after_bold_text():
    markdown = Markdown(
        "This is thinking with **bold text** and more after",
        1,
        0,
        default_markdown_theme,
        {
            "color": chalk.gray,
            "italic": True,
        },
    )

    lines = markdown.render(80)
    joined_output = "\n".join(lines)

    # Should contain bold text
    assert "bold text" in joined_output

    # The output should have ANSI codes for gray (90) and italic (3)
    assert "\x1b[90m" in joined_output, "Should have gray color code"
    assert "\x1b[3m" in joined_output, "Should have italic code"

    # Should have bold codes (1 or 22 for bold on/off)
    assert "\x1b[1m" in joined_output, "Should have bold code"


@pytest.mark.tonio
async def test_should_not_leak_styles_into_following_lines_when_rendered_in_tui():
    class MarkdownWithInput:
        def __init__(self, markdown: Markdown) -> None:
            self.markdown_line_count = 0
            self._markdown = markdown

        def render(self, width: int) -> list[str]:
            lines = self._markdown.render(width)
            self.markdown_line_count = len(lines)
            return [*lines, "INPUT"]

        def invalidate(self) -> None:
            self._markdown.invalidate()

    markdown = Markdown(
        "This is thinking with `inline code`",
        1,
        0,
        default_markdown_theme,
        {
            "color": chalk.gray,
            "italic": True,
        },
    )

    terminal = VirtualTerminal(80, 6)
    tui = TuiMainScreen(terminal)
    component = MarkdownWithInput(markdown)
    tui.add_child(component)
    await tui.start()
    await terminal.wait_for_render()

    assert component.markdown_line_count > 0
    input_row = component.markdown_line_count
    assert terminal.get_cell(input_row, 0).italics is False
    await tui.stop()


# Spacing after code blocks


def test_should_have_only_one_blank_line_between_code_block_and_following_paragraph():
    markdown = Markdown(
        'hello world\n\n```js\nconst hello = "world";\n```\n\nagain, hello world',
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    closing_backticks_index = plain_lines.index("```") if "```" in plain_lines else -1
    assert closing_backticks_index != -1, "Should have closing backticks"

    after_backticks = plain_lines[closing_backticks_index + 1 :]
    empty_line_count = next((i for i, line in enumerate(after_backticks) if line != ""), -1)

    assert empty_line_count == 1, (
        f"Expected 1 empty line after code block, but found {empty_line_count}. "
        f"Lines after backticks: {after_backticks[:5]!r}"
    )


def test_should_normalize_paragraph_and_code_block_spacing_to_one_blank_line():
    cases = [
        "hello this is text\n```\ncode block\n```\nmore text",
        "hello this is text\n\n```\ncode block\n```\n\nmore text",
    ]
    expected_lines = ["hello this is text", "", "```", "  code block", "```", "", "more text"]

    for text in cases:
        markdown = Markdown(text, 0, 0, default_markdown_theme)
        lines = markdown.render(80)
        plain_lines = [strip_ansi(line).rstrip() for line in lines]

        assert plain_lines == expected_lines, f"Unexpected spacing for markdown: {text!r}"


def test_should_not_add_a_trailing_blank_line_when_code_block_is_the_last_rendered_block():
    cases = ["```js\nconst hello = 'world';\n```", "hello world\n\n```js\nconst hello = 'world';\n```"]

    for text in cases:
        markdown = Markdown(text, 0, 0, default_markdown_theme)
        lines = markdown.render(80)
        plain_lines = [strip_ansi(line).rstrip() for line in lines]

        assert plain_lines[-1] != "", f"Expected code block to end without a blank line: {plain_lines!r}"


# Spacing after dividers


def test_should_have_only_one_blank_line_between_divider_and_following_paragraph():
    markdown = Markdown(
        "hello world\n\n---\n\nagain, hello world",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    divider_index = next((i for i, line in enumerate(plain_lines) if "─" in line), -1)
    assert divider_index != -1, "Should have divider"

    after_divider = plain_lines[divider_index + 1 :]
    empty_line_count = next((i for i, line in enumerate(after_divider) if line != ""), -1)

    assert empty_line_count == 1, (
        f"Expected 1 empty line after divider, but found {empty_line_count}. Lines after divider: {after_divider[:5]!r}"
    )


def test_should_not_add_a_trailing_blank_line_when_divider_is_the_last_rendered_block():
    markdown = Markdown("---", 0, 0, default_markdown_theme)
    lines = markdown.render(80)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    assert plain_lines[-1] != "", f"Expected divider to end without a blank line: {plain_lines!r}"


# Spacing after headings


def test_should_have_only_one_blank_line_between_heading_and_following_paragraph():
    markdown = Markdown(
        "# Hello\n\nThis is a paragraph",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    heading_index = next((i for i, line in enumerate(plain_lines) if "Hello" in line), -1)
    assert heading_index != -1, "Should have heading"

    after_heading = plain_lines[heading_index + 1 :]
    empty_line_count = next((i for i, line in enumerate(after_heading) if line != ""), -1)

    assert empty_line_count == 1, (
        f"Expected 1 empty line after heading, but found {empty_line_count}. Lines after heading: {after_heading[:5]!r}"
    )


def test_should_not_add_a_trailing_blank_line_when_heading_is_the_last_rendered_block():
    markdown = Markdown("# Hello", 0, 0, default_markdown_theme)
    lines = markdown.render(80)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    assert plain_lines[-1] != "", f"Expected heading to end without a blank line: {plain_lines!r}"


# Spacing after blockquotes


def test_should_have_only_one_blank_line_between_blockquote_and_following_paragraph():
    markdown = Markdown(
        "hello world\n\n> This is a quote\n\nagain, hello world",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    quote_index = next((i for i, line in enumerate(plain_lines) if "This is a quote" in line), -1)
    assert quote_index != -1, "Should have blockquote"

    after_quote = plain_lines[quote_index + 1 :]
    empty_line_count = next((i for i, line in enumerate(after_quote) if line != ""), -1)

    assert empty_line_count == 1, (
        f"Expected 1 empty line after blockquote, but found {empty_line_count}. Lines after quote: {after_quote[:5]!r}"
    )


def test_should_not_add_a_trailing_blank_line_when_blockquote_is_the_last_rendered_block():
    markdown = Markdown("> This is a quote", 0, 0, default_markdown_theme)
    lines = markdown.render(80)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    assert plain_lines[-1] != "", f"Expected blockquote to end without a blank line: {plain_lines!r}"


# Deeply nested blockquotes


# Regression test for https://github.com/earendil-works/pi/issues/11272
def test_should_render_quotes_nested_deeper_than_the_width_allows_without_exploding():
    # pi nests 60 quotes at width 80. markdown-it's commonmark preset stops nesting at 20 levels
    # (deeper content is dropped), so the width is narrowed instead: borders fill it after 13
    # levels, and the 6 levels past that would triple the output each without the fix.
    markdown = Markdown(f"{'>' * 19}x", 1, 0, default_markdown_theme)
    lines = markdown.render(30)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    assert len(plain_lines) == 1, f"Expected a single line: {plain_lines!r}"
    assert plain_lines[0].endswith("x"), f"Expected content to be kept: {plain_lines!r}"


# Blockquotes with multiline content


def test_should_apply_consistent_styling_to_all_lines_in_lazy_continuation_blockquote():
    # Markdown "lazy continuation" - second line without > is still part of the quote
    markdown = Markdown(
        ">Foo\nbar",
        0,
        0,
        default_markdown_theme,
        {
            "color": chalk.magenta,  # This should NOT be applied to blockquotes
        },
    )

    lines = markdown.render(80)

    # Both lines should have the quote border
    plain_lines = [strip_ansi(line) for line in lines]
    quoted_lines = [line for line in plain_lines if line.startswith("│ ")]
    assert len(quoted_lines) == 2, f"Expected 2 quoted lines, got: {plain_lines!r}"

    # Both lines should have italic (from theme.quote styling)
    foo_line = next((line for line in lines if "Foo" in line), None)
    bar_line = next((line for line in lines if "bar" in line), None)
    assert foo_line, "Should have Foo line"
    assert bar_line, "Should have bar line"

    # Check that both have italic (\x1b[3m) - blockquotes use theme styling, not default message color
    assert "\x1b[3m" in foo_line, f"Foo line should have italic: {foo_line}"
    assert "\x1b[3m" in bar_line, f"bar line should have italic: {bar_line}"

    # Blockquotes should NOT have the default message color (magenta)
    assert "\x1b[35m" not in foo_line, f"Foo line should NOT have magenta color: {foo_line}"
    assert "\x1b[35m" not in bar_line, f"bar line should NOT have magenta color: {bar_line}"


# Regression test for https://github.com/earendil-works/pi/issues/12663
def test_should_not_apply_the_default_message_color_to_html_and_latex_blocks_inside_blockquotes():
    markdown = Markdown(
        "> <div>html</div>\n\n> $$\n> latex\n> $$",
        0,
        0,
        default_markdown_theme,
        {"color": chalk.magenta},
        {"renderLatex": False},
    )

    lines = markdown.render(80)
    for word in ["html", "latex"]:
        line = next((candidate for candidate in lines if word in candidate), None)
        assert line, f"Missing {word} line: {lines!r}"
        assert "\x1b[3m" in line, f"{word} line should have the quote italic: {line}"
        assert "\x1b[35m" not in line, f"{word} line should NOT have magenta color: {line}"


def test_should_apply_consistent_styling_to_explicit_multiline_blockquote():
    markdown = Markdown(
        ">Foo\n>bar",
        0,
        0,
        default_markdown_theme,
        {
            "color": chalk.cyan,  # This should NOT be applied to blockquotes
        },
    )

    lines = markdown.render(80)

    # Both lines should have the quote border
    plain_lines = [strip_ansi(line) for line in lines]
    quoted_lines = [line for line in plain_lines if line.startswith("│ ")]
    assert len(quoted_lines) == 2, f"Expected 2 quoted lines, got: {plain_lines!r}"

    # Both lines should have italic (from theme.quote styling)
    foo_line = next((line for line in lines if "Foo" in line), None)
    bar_line = next((line for line in lines if "bar" in line), None)
    assert foo_line is not None and "\x1b[3m" in foo_line, f"Foo line should have italic: {foo_line}"
    assert bar_line is not None and "\x1b[3m" in bar_line, f"bar line should have italic: {bar_line}"

    # Blockquotes should NOT have the default message color (cyan)
    assert "\x1b[36m" not in foo_line, f"Foo line should NOT have cyan color: {foo_line}"
    assert "\x1b[36m" not in bar_line, f"bar line should NOT have cyan color: {bar_line}"


def test_should_render_list_content_inside_blockquotes():
    markdown = Markdown(
        "> 1. bla bla\n> - nested bullet",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)
    plain_lines = [strip_ansi(line) for line in lines]
    quoted_lines = [line for line in plain_lines if line.startswith("│ ")]

    assert any("1. bla bla" in line for line in quoted_lines), f"Missing ordered list item: {quoted_lines!r}"
    assert any("- nested bullet" in line for line in quoted_lines), f"Missing unordered list item: {quoted_lines!r}"


def test_should_wrap_long_blockquote_lines_and_add_border_to_each_wrapped_line():
    long_text = "This is a very long blockquote line that should wrap to multiple lines when rendered"
    markdown = Markdown(f"> {long_text}", 0, 0, default_markdown_theme)

    # Render at narrow width to force wrapping
    lines = markdown.render(30)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    # Filter to non-empty lines (exclude trailing blank line after blockquote)
    content_lines = [line for line in plain_lines if line]

    # Should have multiple lines due to wrapping
    assert len(content_lines) > 1, f"Expected multiple wrapped lines, got: {content_lines!r}"

    # Every content line should start with the quote border
    for line in content_lines:
        assert line.startswith("│ "), f'Wrapped line should have quote border: "{line}"'

    # All content should be preserved
    all_text = " ".join(content_lines)
    assert "very long" in all_text, "Should preserve 'very long'"
    assert "blockquote" in all_text, "Should preserve 'blockquote'"
    assert "multiple" in all_text, "Should preserve 'multiple'"


def test_should_properly_indent_wrapped_blockquote_lines_with_styling():
    markdown = Markdown(
        "> This is styled text that is long enough to wrap",
        0,
        0,
        default_markdown_theme,
        {
            "color": chalk.yellow,  # This should NOT be applied to blockquotes
            "italic": True,
        },
    )

    lines = markdown.render(25)
    plain_lines = [strip_ansi(line).rstrip() for line in lines]

    # Filter to non-empty lines
    content_lines = [line for line in plain_lines if line]

    # All lines should have the quote border
    for line in content_lines:
        assert line.startswith("│ "), f'Line should have quote border: "{line}"'

    # Check that italic is applied (from theme.quote)
    all_output = "\n".join(lines)
    assert "\x1b[3m" in all_output, "Should have italic"

    # Blockquotes should NOT have the default message color (yellow)
    assert "\x1b[33m" not in all_output, "Should NOT have yellow color from default style"


def test_should_render_inline_formatting_inside_blockquotes_and_reapply_quote_styling_after():
    markdown = Markdown("> Quote with **bold** and `code`", 0, 0, default_markdown_theme)

    lines = markdown.render(80)
    plain_lines = [strip_ansi(line) for line in lines]

    # Should have the quote border
    assert any(line.startswith("│ ") for line in plain_lines), "Should have quote border"

    # Content should be preserved
    all_plain = " ".join(plain_lines)
    assert "Quote with" in all_plain, "Should preserve 'Quote with'"
    assert "bold" in all_plain, "Should preserve 'bold'"
    assert "code" in all_plain, "Should preserve 'code'"

    all_output = "\n".join(lines)

    # Should have bold styling (\x1b[1m)
    assert "\x1b[1m" in all_output, "Should have bold styling"

    # Should have code styling (yellow = \x1b[33m from default_markdown_theme)
    assert "\x1b[33m" in all_output, "Should have code styling (yellow)"

    # Should have italic from quote styling (\x1b[3m)
    assert "\x1b[3m" in all_output, "Should have italic from quote styling"


# Heading with inline code


def test_should_preserve_heading_styling_after_inline_code():
    markdown = Markdown("### Why `sourceInfo` should not be optional", 0, 0, default_markdown_theme)

    lines = markdown.render(80)
    joined_output = "\n".join(lines)

    # The heading theme is bold+cyan. After the yellow inline code, the heading
    # styling (bold+cyan) must be restored so subsequent text is styled correctly.
    # bold = \x1b[1m, cyan = \x1b[36m, yellow = \x1b[33m
    assert "\x1b[33m" in joined_output, "Should have yellow for inline code"

    # Find the position of "should not be optional" in the raw output.
    # It must be preceded by heading style codes (bold+cyan), not appear unstyled.
    after_code_index = joined_output.find("should not be optional")
    assert after_code_index > 0, "Should contain text after inline code"

    # Look at the ANSI codes between the code span end and "should not be optional".
    # There should be bold (\x1b[1m) and cyan (\x1b[36m) re-applied.
    preceding_chunk = joined_output[max(0, after_code_index - 40) : after_code_index]
    assert "\x1b[1m" in preceding_chunk, f"Should re-apply bold before text after code: {preceding_chunk}"
    assert "\x1b[36m" in preceding_chunk, f"Should re-apply cyan before text after code: {preceding_chunk}"


def test_should_preserve_heading_styling_after_inline_code_for_h1():
    markdown = Markdown("# Title with `code` inside", 0, 0, default_markdown_theme)

    lines = markdown.render(80)
    joined_output = "\n".join(lines)

    after_code_index = joined_output.find("inside")
    assert after_code_index > 0, "Should contain text after inline code"

    preceding_chunk = joined_output[max(0, after_code_index - 40) : after_code_index]
    # H1 uses heading + bold + underline
    assert "\x1b[1m" in preceding_chunk, f"Should re-apply bold for h1: {preceding_chunk}"
    assert "\x1b[36m" in preceding_chunk, f"Should re-apply cyan for h1: {preceding_chunk}"
    assert "\x1b[4m" in preceding_chunk, f"Should re-apply underline for h1: {preceding_chunk}"


@pytest.mark.tonio
async def test_should_not_leak_h1_underline_into_padding_when_inline_code_is_the_last_token():
    markdown = Markdown("# Important distinction from `open()`", 0, 0, default_markdown_theme)
    terminal = VirtualTerminal(80, 4)
    tui = TuiMainScreen(terminal)
    tui.add_child(markdown)
    await tui.start()
    await terminal.wait_for_render()

    rendered_line = markdown.render(80)[0]
    assert rendered_line, "Should render heading line"
    content_width = len(strip_ansi(rendered_line).rstrip())
    assert content_width > 0, "Should have visible heading content"

    for col in range(content_width, 80):
        assert terminal.get_cell(0, col).underscore is False, f"Expected no underline in padding at col {col}"

    await tui.stop()


def test_should_preserve_heading_styling_after_bold_text():
    markdown = Markdown("## Heading with **bold** and more", 0, 0, default_markdown_theme)

    lines = markdown.render(80)
    joined_output = "\n".join(lines)

    after_bold_index = joined_output.find("and more")
    assert after_bold_index > 0, "Should contain text after bold"

    preceding_chunk = joined_output[max(0, after_bold_index - 40) : after_bold_index]
    assert "\x1b[1m" in preceding_chunk, f"Should re-apply bold for h2: {preceding_chunk}"
    assert "\x1b[36m" in preceding_chunk, f"Should re-apply cyan for h2: {preceding_chunk}"


# Strikethrough syntax


def test_should_render_double_tilde_as_strikethrough():
    markdown = Markdown("Use ~~strikethrough~~ here", 0, 0, default_markdown_theme)

    lines = markdown.render(80)
    joined_output = "\n".join(lines)
    joined_plain = " ".join(strip_ansi(line) for line in lines)

    assert "\x1b[9m" in joined_output, "Should apply strikethrough styling"
    assert "strikethrough" in joined_plain, "Should include struck text content"
    assert "~~strikethrough~~" not in joined_plain, "Should not render delimiters as text"


def test_should_keep_single_tilde_as_plain_text():
    markdown = Markdown("Use ~strikethrough~ literally", 0, 0, default_markdown_theme)

    lines = markdown.render(80)
    joined_output = "\n".join(lines)
    joined_plain = " ".join(strip_ansi(line) for line in lines)

    assert "~strikethrough~" in joined_plain, "Single-tilde delimiters should remain visible"
    assert "\x1b[9m" not in joined_output, "Single-tilde text should not use strikethrough styling"


# styled words at the wrap boundary (#10925)


def test_should_not_start_the_next_line_with_a_space_or_carry_styles_into_padding():
    markdown = Markdown(
        "aaaa **bold** next ~~strk~~ more words",
        1,
        0,
        default_markdown_theme,
        {"bgColor": lambda text: f"\x1b[44m{text}\x1b[49m"},
    )

    assert markdown.render(11) == [
        "\x1b[44m aaaa \x1b[1mbold\x1b[22m \x1b[49m",
        "\x1b[44m next \x1b[9mstrk\x1b[29m \x1b[49m",
        "\x1b[44m more      \x1b[49m",
        "\x1b[44m words     \x1b[49m",
    ]


# CJK emphasis (#10154)


def _render_tagged(text: str) -> list[str]:
    tag_theme = {
        **default_markdown_theme,
        "bold": lambda text: f"<b>{text}</b>",
        "italic": lambda text: f"<i>{text}</i>",
    }
    return [line.rstrip() for line in Markdown(text, 0, 0, tag_theme).render(80)]


def test_renders_emphasis_delimited_next_to_cjk_punctuation():
    assert _render_tagged("**这是测试。**后面") == ["<b>这是测试。</b>后面"]
    assert _render_tagged("**一句话说清：**一台机器") == ["<b>一句话说清：</b>一台机器"]
    assert _render_tagged("**要点到此为止。**20 小时") == ["<b>要点到此为止。</b>20 小时"]
    assert _render_tagged("字**「引用」**字") == ["字<b>「引用」</b>字"]
    assert _render_tagged("*斜体。*后面") == ["<i>斜体。</i>后面"]


def test_keeps_commonmark_flanking_rules_for_non_cjk_text():
    assert _render_tagged("**end.**Then next") == ["**end.**Then next"]


# Links


@pytest.fixture
def capabilities_reset():
    yield
    reset_capabilities_cache()


_OSC8_RE = re.compile(r"\x1b\]8;;[^\x1b]*\x1b\\")


def test_should_stop_bare_urls_at_cjk_punctuation_and_preserve_the_following_text(capabilities_reset):
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": True})
    for punctuation in "。，；：！？、“”‘’（）【】《》「」『』…—·・〈〉［］｛｝．｡｢｣､･":
        for url in ["https://example.com", "https://example.com/中文?q=搜索#片段", "www.example.com"]:
            source = f"{url}{punctuation}后面的中文"
            output = "".join(Markdown(source, 0, 0, default_markdown_theme).render(160))
            href = f"http://{url}" if url.startswith("www.") else url
            assert f"\x1b]8;;{href}\x1b\\" in output, source
            assert f"\x1b]8;;\x1b\\{punctuation}后面的中文" in strip_ansi(output), source
            assert strip_ansi(_OSC8_RE.sub("", output)).rstrip() == source


def test_should_link_a_bare_url_that_follows_cjk_punctuation_after_another(capabilities_reset):
    # PiDrei: markdown-it finds the `www.` links of a text in one match; pi's lexer goes on after the shortened URL.
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": True})
    output = "".join(Markdown("www.one.com/foo，www.two.com/bar", 0, 0, default_markdown_theme).render(160))
    assert "\x1b]8;;http://www.one.com/foo\x1b\\" in output
    assert "\x1b]8;;http://www.two.com/bar\x1b\\" in output


def test_should_preserve_chinese_characters_without_punctuation_in_bare_urls(capabilities_reset):
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": True})
    for url in [
        "https://example.com紧接着中文",
        "https://example.com/中文?q=搜索#片段",
        "https://example.com/テストー한글",
    ]:
        output = "".join(Markdown(url, 0, 0, default_markdown_theme).render(160))
        assert f"\x1b]8;;{url}\x1b\\" in output, url


def test_should_preserve_cjk_punctuation_in_explicit_links_and_angle_autolinks(capabilities_reset):
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": True})
    url = "https://example.com/中文，路径·テスト・한글…—。"
    for source in [f"[文档]({url})", f"<{url}>"]:
        output = "".join(Markdown(source, 0, 0, default_markdown_theme).render(160))
        assert f"\x1b]8;;{url}\x1b\\" in output, source


def test_should_preserve_english_punctuation_trimming_before_chinese_punctuation(capabilities_reset):
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": True})
    source = "https://example.com.，后面的中文"
    output = "".join(Markdown(source, 0, 0, default_markdown_theme).render(160))
    assert "\x1b]8;;https://example.com\x1b\\" in output
    assert "\x1b]8;;\x1b\\.，后面的中文" in strip_ansi(output)


def test_should_not_hyperlink_a_bare_url_that_runs_into_a_very_long_line(capabilities_reset):
    # A bare URL ends only at whitespace, so it can swallow a long base64 line. Wrapping re-opens
    # a hyperlink on every line with the full URL, which made the output quadratic in its length.
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": True})
    url = f"https://example.com/path,data:{'x' * 20_000}"
    output = "".join(Markdown(url, 0, 0, default_markdown_theme).render(80))
    assert "\x1b]8;" not in output
    assert len(output) < 3 * len(url)
    assert re.sub(r"\s", "", strip_ansi(output)) == url


def test_should_leave_a_file_name_that_ends_in_a_top_level_domain_as_text(capabilities_reset):
    # PiDrei: linkify-it links bare domains, and `.md`, `.py`, `.rs` are country domains. marked links
    # a bare URL only with a scheme or `www.`.
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": True})
    source = "see foo.md, main.py and lib.rs, or example.com and www.example.com"
    output = "".join(Markdown(source, 0, 0, default_markdown_theme).render(160))
    assert _OSC8_RE.findall(output) == ["\x1b]8;;http://www.example.com\x1b\\", "\x1b]8;;\x1b\\"]
    assert strip_ansi(_OSC8_RE.sub("", output)).rstrip() == source


def test_should_not_duplicate_url_for_autolinked_emails(capabilities_reset):
    # Hyperlinks capability does not affect the mailto: display check.
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": False})
    markdown = Markdown("Contact user@example.com for help", 0, 0, default_markdown_theme)

    lines = markdown.render(80)
    joined_plain = " ".join(strip_ansi(line) for line in lines)

    # Should contain the email once, not duplicated with mailto:
    assert "user@example.com" in joined_plain, "Should contain email"
    assert "mailto:" not in joined_plain, "Should not show mailto: prefix for autolinked emails"


def test_should_not_duplicate_url_for_bare_urls(capabilities_reset):
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": False})
    markdown = Markdown("Visit https://example.com for more", 0, 0, default_markdown_theme)

    lines = markdown.render(80)
    joined_plain = " ".join(strip_ansi(line) for line in lines)

    # URL should appear only once
    url_count = len(re.findall(r"https://example\.com", joined_plain))
    assert url_count == 1, "URL should appear exactly once"


def test_should_show_url_in_parentheses_when_hyperlinks_are_not_supported(capabilities_reset):
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": False})
    markdown = Markdown("[click here](https://example.com)", 0, 0, default_markdown_theme)

    lines = markdown.render(80)
    joined_plain = " ".join(strip_ansi(line) for line in lines)

    assert "click here" in joined_plain, "Should contain link text"
    assert "(https://example.com)" in joined_plain, "Should show URL in parentheses"


def test_should_show_mailto_url_in_parentheses_when_hyperlinks_are_not_supported(capabilities_reset):
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": False})
    markdown = Markdown("[Email me](mailto:test@example.com)", 0, 0, default_markdown_theme)

    lines = markdown.render(80)
    joined_plain = " ".join(strip_ansi(line) for line in lines)

    assert "Email me" in joined_plain, "Should contain link text"
    assert "(mailto:test@example.com)" in joined_plain, "Should show mailto URL in parentheses"


def test_should_emit_osc8_hyperlink_sequence_when_terminal_supports_hyperlinks(capabilities_reset):
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": True})
    markdown = Markdown("[click here](https://example.com)", 0, 0, default_markdown_theme)

    lines = markdown.render(80)
    joined = "".join(lines)

    # OSC 8 open: ESC ] 8 ; ; <url> ESC \
    assert "\x1b]8;;https://example.com\x1b\\" in joined, "Should contain OSC 8 open sequence"
    # OSC 8 close: ESC ] 8 ; ; ESC \
    assert "\x1b]8;;\x1b\\" in joined, "Should contain OSC 8 close sequence"
    # Visible text is present
    plain_lines = [re.sub(r"\x1b[^a-zA-Z]*[a-zA-Z]|\x1b\].*?\x1b\\", "", line) for line in lines]
    assert "click here" in "".join(plain_lines), "Should contain link text"
    # URL is NOT printed inline as plain text
    raw_plain = [strip_ansi(re.sub(r"\x1b\]8;;[^\x1b]*\x1b\\", "", line)) for line in lines]
    assert "(https://example.com)" not in "".join(raw_plain), "URL should not appear inline in parentheses"


def test_should_use_osc8_for_mailto_links_when_terminal_supports_hyperlinks(capabilities_reset):
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": True})
    markdown = Markdown("[Email me](mailto:test@example.com)", 0, 0, default_markdown_theme)

    lines = markdown.render(80)
    joined = "".join(lines)

    assert "\x1b]8;;mailto:test@example.com\x1b\\" in joined, "Should contain OSC 8 open with mailto URL"
    assert "\x1b]8;;\x1b\\" in joined, "Should contain OSC 8 close sequence"


def test_should_render_links_without_an_openable_target_as_plain_text_with_the_target(capabilities_reset):
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": True})
    theme = {**default_markdown_theme, "link": lambda text: f"<{text}>"}
    output = "".join(Markdown("[notes](_trash/notes.md) and [\u2026](\u2026)", 0, 0, theme).render(80))

    assert "\x1b]8;;" not in output, "Should not emit a hyperlink"
    assert "<" not in output, "Should not style as link"
    assert strip_ansi(output).rstrip() == "notes (_trash/notes.md) and \u2026"


def test_should_hyperlink_the_url_returned_by_resolve_link(capabilities_reset):
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": True})
    theme = {**default_markdown_theme, "resolveLink": lambda href: f"file:///repo/{href}"}
    output = "".join(Markdown("[notes](notes.md)", 0, 0, theme).render(80))

    assert "\x1b]8;;file:///repo/notes.md\x1b\\" in output
    assert strip_ansi(_OSC8_RE.sub("", output)).rstrip() == "notes"


def test_should_print_link_targets_next_to_clickable_links_when_show_link_urls_is_set(capabilities_reset):
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": True})
    theme = {**default_markdown_theme, "showLinkUrls": True}
    output = "".join(Markdown("[Pi](https://pi.dev/) https://example.com", 0, 0, theme).render(80))

    assert "\x1b]8;;https://pi.dev/\x1b\\" in output
    assert strip_ansi(_OSC8_RE.sub("", output)).rstrip() == "Pi (https://pi.dev/) https://example.com"


def test_should_use_osc8_for_bare_urls_when_terminal_supports_hyperlinks(capabilities_reset):
    set_capabilities({"images": None, "trueColor": False, "hyperlinks": True})
    markdown = Markdown("Visit https://example.com for more", 0, 0, default_markdown_theme)

    lines = markdown.render(80)
    joined = "".join(lines)

    assert "\x1b]8;;https://example.com\x1b\\" in joined, "Should contain OSC 8 hyperlink"
    # URL should not also appear as raw parenthetical text
    raw_plain = [strip_ansi(re.sub(r"\x1b\]8;;[^\x1b]*\x1b\\", "", line)) for line in lines]
    assert "(https://example.com)" not in "".join(raw_plain), "URL should not appear twice"


# HTML-like tags in text


def test_should_render_content_with_html_like_tags_as_text():
    # When the model emits something like <thinking>content</thinking> in regular text,
    # marked might treat it as HTML and hide the content
    markdown = Markdown(
        "This is text with <thinking>hidden content</thinking> that should be visible",
        0,
        0,
        default_markdown_theme,
    )

    lines = markdown.render(80)
    joined_plain = " ".join(strip_ansi(line) for line in lines)

    # The content inside the tags should be visible
    assert "hidden content" in joined_plain or "<thinking>" in joined_plain, (
        "Should render HTML-like tags or their content as text, not hide them"
    )


def test_should_render_html_tags_in_code_blocks_correctly():
    markdown = Markdown("```html\n<div>Some HTML</div>\n```", 0, 0, default_markdown_theme)

    lines = markdown.render(80)
    joined_plain = "\n".join(strip_ansi(line) for line in lines)

    # HTML in code blocks should be visible
    assert "<div>" in joined_plain and "</div>" in joined_plain, "Should render HTML in code blocks"


# HTML comments
# Regression tests for https://github.com/earendil-works/pi/issues/11710


def _render_plain(text: str) -> list[str]:
    return [strip_ansi(line).rstrip() for line in Markdown(text, 0, 0, default_markdown_theme).render(60)]


def test_hides_block_and_inline_comments_without_extra_spacing():
    assert _render_plain(
        "## [1.0.0]\n\n<!-- release-notes:start -->\nFixed a bug.\n\nSee <!-- todo: link --> the docs."
    ) == _render_plain("## [1.0.0]\n\nFixed a bug.\n\nSee the docs.")


def test_drops_one_blank_line_around_comment_only_blocks():
    assert _render_plain(
        "<!-- start -->\n\n## [1.0.0]\n\n<!-- a -->\n\n- item\n\n<!-- b -->\n\n## [0.9.0]\n\n<!-- end -->"
    ) == _render_plain("## [1.0.0]\n\n- item\n\n## [0.9.0]")


def test_hides_multi_line_and_unclosed_comments():
    assert _render_plain("<!--\nmulti\nline\n-->\ntext") == _render_plain("text")
    assert _render_plain("text\n\n<!-- streaming") == _render_plain("text")


def test_hides_comments_in_blockquotes_and_list_items():
    assert _render_plain("> q\n>\n> <!-- c -->\n>\n> r\n\n- a\n\n  <!-- c -->\n\n  b\n- <!-- c --> item") == (
        _render_plain("> q\n>\n> r\n\n- a\n\n  b\n- item")
    )


def test_keeps_other_html_and_the_text_after_a_comment_in_a_block():
    assert _render_plain("with <tag> markers") == ["with <tag> markers"]
    assert _render_plain("<!-- c --> trailing text") == ["trailing text"]
    assert _render_plain("<div>\n<!-- c -->a</div>") == ["<div>", "a</div>"]


# Streaming code fences


def test_stabilizes_partial_closing_fence_rendering():
    cases = [
        {
            "input": "```ts\nconst x = 1;\n``",
            "expected": ["```ts", "  const x = 1;", "```"],
        },
        {
            "input": "```md\nnot a closing fence:\n``\n```",
            "expected": ["```md", "  not a closing fence:", "  ``", "```"],
        },
        {
            "input": "```ts\n``",
            "expected": ["```ts", "", "```"],
        },
        {
            "input": "````\n```",
            "expected": ["```", "", "```"],
        },
        {
            "input": "~~~~~\n~~~~",
            "expected": ["```", "", "```"],
        },
        {
            "input": "```md\nnot a closing fence:\n``\n```\n\nafter",
            "expected": ["```md", "  not a closing fence:", "  ``", "```", "", "after"],
        },
    ]

    for case in cases:
        markdown = Markdown(case["input"], 0, 0, default_markdown_theme)
        lines = [strip_ansi(line).rstrip() for line in markdown.render(80)]

        assert lines == case["expected"]

    partial = Markdown("```ts\nconst x = 1;\n``", 0, 0, default_markdown_theme)
    complete = Markdown("```ts\nconst x = 1;\n```", 0, 0, default_markdown_theme)

    assert len(partial.render(80)) == len(complete.render(80))


# LaTeX math


def test_renders_inline_dollar_and_parenthesis_delimiters():
    markdown = Markdown(
        r"A map $\mathbb{C}^3 \to \mathbb{C}^3$, $xy$, $x-y$, $-x$, $\frac{1}{2}$, $\rightarrow$, and \(s \to \infty\).",
        0,
        0,
        default_markdown_theme,
    )

    lines = [strip_ansi(line).rstrip() for line in markdown.render(80)]

    assert lines == ["A map ℂ³ → ℂ³, xy, x-y, -x, 1/2, →, and s → ∞."]


def test_renders_display_dollar_delimiters_without_markdown_escape_corruption():
    markdown = Markdown(
        "Before\n\n$$\\{3x+2y,\\; x \\in \\{0, \\pm 1\\}\\}$$\n\nafter",
        0,
        0,
        default_markdown_theme,
    )

    lines = [strip_ansi(line).rstrip() for line in markdown.render(80)]

    assert lines == ["Before", "", "{3x+2y, x ∈ {0, ± 1}}", "", "after"]


def test_renders_display_bracket_delimiters():
    markdown = Markdown(
        "Before\n\n\\[\nE \\approx \\frac{0.1\\ \\text{lux}}{100\\ \\text{lm/W}}\n\\]\n\nafter",
        0,
        0,
        default_markdown_theme,
    )

    lines = [strip_ansi(line).rstrip() for line in markdown.render(80)]

    assert lines == ["Before", "", "    0.1 lux", "E ≈ ────────", "    100 lm/W", "", "after"]


def test_aligns_matrix_rows_with_the_opening_delimiter():
    markdown = Markdown(
        "Consider the matrix\n\n\\[\nA=\n\\begin{pmatrix}\n\\pi & 0\\\\\n0 & \\frac{1}{\\pi}\n\\end{pmatrix}.\n\\]",
        0,
        0,
        default_markdown_theme,
    )

    lines = [strip_ansi(line).rstrip() for line in markdown.render(80)]

    assert lines == ["Consider the matrix", "", "A = ⎛ π │ 0   ⎞", "    ⎝ 0 │ 1/π ⎠."]


def test_renders_lower_limits_beneath_display_operators():
    markdown = Markdown(
        "\\[\n\\lim_{x\\to 0}\\frac{\\frac{\\sin x}{x}-1}{\\frac{e^x-1}{x}-1}=0\n\\]",
        0,
        0,
        default_markdown_theme,
    )

    lines = [strip_ansi(line).rstrip() for line in markdown.render(80)]

    assert lines == ["     (sin x)/x-1", "lim  ─────────── = 0", "x→0  (eˣ-1)/x-1"]


def test_renders_math_inside_lists_and_tables():
    markdown = Markdown(
        "- Formula: $F_1 = u^2$\n\n| Value |\n| --- |\n| $\\mathbb{C}^3$ |",
        0,
        0,
        default_markdown_theme,
    )

    output = "\n".join(strip_ansi(line).rstrip() for line in markdown.render(80))

    assert "- Formula: F₁ = u²" in output
    assert "│ ℂ³" in output


def test_does_not_treat_currency_shell_variables_or_code_spans_as_math():
    source = "Costs $5 and $10 or $8k–$12k; use `$x$`, $HOME, and $" + "{PATH}."
    markdown = Markdown(source, 0, 0, default_markdown_theme)

    lines = [strip_ansi(line).rstrip() for line in markdown.render(80)]

    assert lines == ["Costs $5 and $10 or $8k–$12k; use $x$, $HOME, and $" + "{PATH}."]

    shell_variables = "Paths: $HOME/$USER and $XDG_CONFIG_HOME/$APP_CONFIG"
    shell_lines = [
        strip_ansi(line).rstrip() for line in Markdown(shell_variables, 0, 0, default_markdown_theme).render(80)
    ]
    assert shell_lines == [shell_variables]


def test_keeps_markdown_after_an_unclosed_currency_dollar_sign():
    cases = [
        ("Costs +$50 for **this** option.", ["Costs +$50 for this option."]),
        ("**A:** costs +$50 (once).\n**B:** next.", ["A: costs +$50 (once).", "B: next."]),
        ("**A:** costs $x + y\n**B:** next.", ["A: costs $x + y", "B: next."]),
    ]

    for source, expected in cases:
        lines = [strip_ansi(line).rstrip() for line in Markdown(source, 0, 0, default_markdown_theme).render(80)]
        assert lines == expected


@pytest.mark.parametrize("source", [r"Unknown $x + \unknown{y}$ after", r"Streaming $\mathbb{C}^3"])
def test_preserves_unsupported_and_incomplete_latex_exactly(source):
    markdown = Markdown(source, 0, 0, default_markdown_theme)
    lines = [strip_ansi(line).rstrip() for line in markdown.render(80)]
    assert lines == [source]


def test_preserves_incomplete_backslash_delimiters_while_streaming():
    inline = Markdown(r"Map \(\mathbb{C}^3", 0, 0, default_markdown_theme)
    assert [strip_ansi(line).rstrip() for line in inline.render(80)] == [r"Map \(\mathbb{C}^3"]

    display = Markdown("\\[\nx^2", 0, 0, default_markdown_theme)
    assert [strip_ansi(line).rstrip() for line in display.render(80)] == ["\\[", "x^2"]


def test_does_not_render_latex_inside_escaped_delimiters_or_code_fences():
    source = "Escaped \\$x-y\\$.\n\n```text\n$\\mathbb{C}^3$\n```"
    markdown = Markdown(source, 0, 0, default_markdown_theme)
    lines = [strip_ansi(line).rstrip() for line in markdown.render(80)]

    assert lines == ["Escaped $x-y$.", "", "```text", r"  $\mathbb{C}^3$", "```"]


def test_allows_latex_rendering_to_be_disabled():
    markdown = Markdown(
        "$$\n\\widetilde Y_{sf}\n=\n(1-w_{sf})\\mu_{sf}^{\\mathrm{MAR}}\n$$\n\nInline \\(A_{sf}\\)",
        0,
        0,
        default_markdown_theme,
        None,
        {"renderLatex": False},
    )

    assert [strip_ansi(line).rstrip() for line in markdown.render(80)] == [
        "$$",
        r"\widetilde Y_{sf}",
        "=",
        r"(1-w_{sf})\mu_{sf}^{\mathrm{MAR}}",
        "$$",
        "",
        r"Inline \(A_{sf}\)",
    ]


# Regression test for https://github.com/earendil-works/pi/issues/11483
def test_falls_back_to_raw_source_when_display_math_is_wider_than_the_content_width():
    equation = (
        r"\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} = \sum_{i=1}^{n} \frac{1}{i^2}"
        r" + \int_0^1 f(x)\,dx"
    )
    source = f"\\[\n{equation}\n\\]"

    def render(width: int) -> list[str]:
        return [strip_ansi(line).rstrip() for line in Markdown(source, 0, 0, default_markdown_theme).render(width)]

    assert render(40) == [
        "∂² u   ∂² u   n   1   1",
        "──── + ──── = ∑   ── +∫ f(x) dx",
        "∂ x²   ∂ y²  i=1  i²  0",
    ]

    narrow = render(30)
    assert narrow[0] == "\\["
    assert narrow[-1] == "\\]"
    assert not any("─" in line for line in narrow)
    assert all(len(line) <= 30 for line in narrow)


# Unclosed display math before tables (#11159)

_TABLE = ["| A | B |", "|---|---|", "| 1 | 2 |"]
_RENDERED_TABLE = ["┌───┬───┐", "│ A │ B │", "├───┼───┤", "│ 1 │ 2 │", "└───┴───┘"]


def _render_plain(source: str) -> list[str]:
    return [strip_ansi(line).rstrip() for line in Markdown(source, 0, 0, default_markdown_theme).render(80)]


def test_renders_a_table_after_an_orphan_dollar_opener():
    source = "\n".join(["Intro", "", "$$", "", *_TABLE, "", "After"])
    assert _render_plain(source) == ["Intro", "", "$$", "", *_RENDERED_TABLE, "", "After"]


def test_renders_a_table_after_an_orphan_dollar_opener_with_math_like_content():
    source = "\n".join(["$$", "x = 1", "", *_TABLE])
    assert _render_plain(source) == ["$$", "x = 1", "", *_RENDERED_TABLE]


def test_does_not_pair_an_unclosed_dollar_with_a_later_dollar_across_a_table():
    source = "\n".join(["Intro", "", "$$", "x = 1", "", *_TABLE, "", "$$", "y^2", "$$"])
    assert _render_plain(source) == ["Intro", "", "$$", "x = 1", "", *_RENDERED_TABLE, "", "y²"]


def test_renders_a_single_column_table_with_a_pipe_free_aligned_delimiter_after_an_orphan_dollar():
    source = "$$\n\n| A |\n:---:\n| 1 |"
    assert _render_plain(source) == ["$$", "", "┌───┐", "│ A │", "├───┤", "│ 1 │", "└───┘"]


# Expected output deliberately differs from pi in the next two tests. marked looks for display math from a
# paragraph's second character, so it splits a line starting with an escaped "\\[" after the first
# backslash: pi shows a stray blank line, and turns the second test's escaped opener into display math.
# Here "\\[" stays an escaped bracket.


def test_renders_a_table_after_an_orphan_bracket_opener():
    source = "\n".join(["\\\\[", "x^2", "", *_TABLE])
    assert _render_plain(source) == ["\\[", "x^2", "", *_RENDERED_TABLE]


def test_does_not_pair_an_unclosed_bracket_with_a_later_bracket_across_a_table():
    source = "\n".join(["\\\\[", "x = 1", "", *_TABLE, "", "\\\\[", "y^2", "\\\\]"])
    assert _render_plain(source) == ["\\[", "x = 1", "", *_RENDERED_TABLE, "", "\\[", "y^2", "\\]"]


# pi's "renders a table with a pipe-free header after an orphan $$" is not mirrored: markdown-it needs a
# "|" in a table's header row (see `_marked.py`), so there is no table, and the output is the same raw
# text whether or not the orphan "$$" is held back.


def test_still_renders_closed_multi_line_display_math_followed_by_a_table():
    source = "\n".join(["$$", "a", "+ b", "$$", "", *_TABLE])
    assert _render_plain(source) == ["a + b", "", *_RENDERED_TABLE]


# marked ends a paragraph where a line opens display math.
def test_renders_display_math_that_directly_follows_a_paragraph_line():
    assert _render_plain("Intro\n$$\nx^2\n$$\nAfter") == ["Intro", "", "x²", "", "After"]
    assert _render_plain("Intro\n\\[\nx^2\n\\]") == ["Intro", "", "x²"]
    assert _render_plain("Intro\n$$ not math") == ["Intro", "$$ not math"]


def test_switches_from_raw_to_rendered_math_when_a_streamed_delimiter_closes():
    markdown = Markdown(r"Map $\mathbb{C}^3", 0, 0, default_markdown_theme)
    assert [strip_ansi(line).rstrip() for line in markdown.render(80)] == [r"Map $\mathbb{C}^3"]

    markdown.set_text(r"Map $\mathbb{C}^3$")

    assert [strip_ansi(line).rstrip() for line in markdown.render(80)] == ["Map ℂ³"]
