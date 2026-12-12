"""Mirror of pi tui test/slice-graphemes.test.ts."""

from pidrei_tui.utils import (
    extract_segments,
    get_grapheme_cell_range,
    slice_with_width,
    truncate_to_width,
    wrap_text_with_ansi,
)


# #9549: slicing splits standalone characters without the grapheme segmenter; clusters must stay intact.


def test_slices_box_drawing_arrows_and_cjk_by_cell():
    line = "│ a → 中文 ✓ │"
    assert slice_with_width(line, 0, 6, True) == ("│ a → ", 6)
    assert slice_with_width(line, 6, 4, True) == ("中文", 4)
    assert slice_with_width(line, 7, 3, True) == ("文", 2)
    assert get_grapheme_cell_range(line, 7) == (6, 8)


def test_keeps_clusters_that_join_standalone_characters():
    # A ZWJ joins the heart to the preceding emoji; the combining accent joins its base letter.
    family = "x👨‍❤y"
    assert slice_with_width(family, 1, 2, True)[0] == "👨‍❤"
    accented = "→é→"
    assert slice_with_width(accented, 1, 1, True) == ("é", 1)
    assert get_grapheme_cell_range(accented, 2) == (2, 3)


# #6665: Greek and Cyrillic are standalone, except the Cyrillic combining marks U+0483..U+0489.
def test_slices_greek_and_cyrillic_by_cell_and_keeps_cyrillic_combining_marks_on_their_base():
    assert slice_with_width("привет αβγ", 2, 6, True) == ("ивет α", 6)
    titlo = "→ж҃→"
    assert slice_with_width(titlo, 1, 1, True) == ("ж҃", 1)
    assert get_grapheme_cell_range(titlo, 2) == (2, 3)


# #6665: wrapping, truncation and overlay compositing use the same split as slicing.
def test_wraps_truncates_and_composites_without_splitting_clusters():
    assert wrap_text_with_ansi("привет мир", 6) == ["привет", "мир"]
    assert wrap_text_with_ansi("ае́бвгд", 3) == ["ае́б", "вгд"]
    assert truncate_to_width("Ελληνικά κείμενο", 8, "…") == "Ελληνικ\x1b[0m…\x1b[0m"
    assert truncate_to_width("ж҃ж҃ж҃", 2, "") == "ж҃ж҃\x1b[0m"
    segments = extract_segments("абв́гдежз", 2, 5, 3, True)
    assert segments == {"before": "аб", "beforeWidth": 2, "after": "ежз", "afterWidth": 3}
    assert extract_segments("абв́гд", 3, 4, 2, True)["before"] == "абв́"
