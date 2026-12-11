"""Mirror of pi tui test/visible-width.test.ts."""

from pidrei_tui import utils
from pidrei_tui.utils import visible_width


def test_measures_styled_ascii_without_counting_escape_sequences():
    assert visible_width("\x1b[38;5;4mhello\x1b[39m world") == 11
    assert visible_width("\x1b]8;;https://example.com\x07link\x1b]8;;\x07") == 4
    assert visible_width("\x1b]133;A\x1b\\prompt") == 6
    assert visible_width("\x1b_pi:c\x07cursor") == 6


def test_counts_tabs_as_three_columns_in_styled_text():
    assert visible_width("\x1b[1ma\tb\x1b[22m") == 5


def test_measures_styled_non_ascii_text():
    assert visible_width("\x1b[31m日本\x1b[39m ok") == 7
    assert visible_width("\x1b[31m─→\x1b[39m") == 2


def test_treats_unterminated_escape_sequences_as_zero_width_control_characters():
    assert visible_width("\x1b[31") == 3
    assert visible_width("a\x1b") == 1


# visibleWidth of framed lines


def _count_segmenter_calls(monkeypatch) -> list[str]:
    """pi mocks `Intl.Segmenter.segment`; here the grapheme segmenter `pidrei_tui.utils` calls."""
    calls: list[str] = []
    segment = utils.grapheme_lib.graphemes

    def counting(text, *args, **kwargs):
        calls.append(text)
        return segment(text, *args, **kwargs)

    monkeypatch.setattr(utils.grapheme_lib, "graphemes", counting)
    return calls


def test_measures_distinct_framed_rows_without_grapheme_segmentation(monkeypatch):
    # Regression for #12869: framed transcripts exceed the whole-line width cache.
    calls = _count_segmenter_calls(monkeypatch)
    for i in range(1024):
        assert visible_width(f"\x1b[31m│ row {i:04d} │\x1b[0m") == 12
    assert calls == []


def test_measures_distinct_rows_with_standalone_non_ascii_text_without_grapheme_segmentation(monkeypatch):
    # #12869: one non-box character (é, →, CJK) must not send the whole line to the segmenter.
    calls = _count_segmenter_calls(monkeypatch)
    for i in range(1024):
        assert visible_width(f"\x1b[31m│ café → 日本 {i:04d} │\x1b[0m") == 20
    assert calls == []


def test_counts_every_box_drawing_and_block_element_as_one_column():
    blocks = "".join(chr(code) for code in range(0x2500, 0x25A0))
    assert visible_width(blocks) == 160
    assert visible_width("╭─╮\t█░") == 8
    assert visible_width("\x1b]8;;https://example.com\x07│link│\x1b]8;;\x07") == 6


def test_keeps_complex_graphemes_on_the_unicode_width_path():
    assert visible_width("│\N{COMBINING ACUTE ACCENT}│") == 2
    assert visible_width("─\N{DEVANAGARI VOWEL SIGN AA}") == 2
    assert visible_width("│日本│") == 6
    assert visible_width("│👩\N{ZERO WIDTH JOINER}💻│") == 4
    assert visible_width("│❤\N{VARIATION SELECTOR-16}│") == 4
    assert visible_width("café e\N{COMBINING ACUTE ACCENT} →") == 8
