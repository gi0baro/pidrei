"""Mirror of pi tui test/layout.test.ts."""

import re
from typing import ClassVar

import pytest

import pidrei_tui.components.scroll_view as scroll_view_module
from pidrei_tui.components.h_stack import HStack
from pidrei_tui.components.scroll_view import ScrollView
from pidrei_tui.components.spacer import Spacer
from pidrei_tui.components.text import Text
from pidrei_tui.components.v_stack import VStack
from pidrei_tui.layout import render_layout_frame
from pidrei_tui.terminal_image import encode_kitty, register_kitty_image_metadata
from pidrei_tui.tui import Container
from pidrei_tui.utils import strip_terminal_sequences
from pidrei_utils import clock as clock_module


class RenderComponent:
    """Component that renders a fixed list of lines."""

    def __init__(self, lines: list[str]) -> None:
        self.lines = lines

    def render(self, width: int) -> list[str]:
        return self.lines

    def invalidate(self) -> None:
        pass


def visible_lines(lines: list[str]) -> list[str]:
    return [strip_terminal_sequences(line).rstrip() for line in lines]


def _noop() -> None:
    pass


def test_allocates_vertical_grow_space_deterministically():
    frame = render_layout_frame(
        VStack(
            [
                {"component": Text("top", 0, 0), "basis": 1, "shrink": 0},
                {"component": Text("body", 0, 0), "basis": 0, "grow": 1},
            ]
        ),
        10,
        4,
        _noop,
    )

    assert [child.rect.height for child in frame.root.children] == [1, 3]
    assert visible_lines(frame.lines) == ["top", "body", "", ""]


# #9549: scroll frames reuse earlier output, but only the widths the previous frame used.
def test_reuses_earlier_frame_output_without_accumulating_widths():
    widths: list[int] = []

    class Component:
        def render(self, width: int) -> list[str]:
            widths.append(width)
            return ["line"]

        def invalidate(self) -> None:
            pass

    component = Component()
    first = render_layout_frame(component, 10, 2, _noop)
    reused = render_layout_frame(component, 10, 2, _noop, first.render_cache)
    assert widths == [10]

    narrower = render_layout_frame(component, 8, 2, _noop, reused.render_cache)
    assert widths == [10, 8]
    assert list(narrower.render_cache[id(component)][1].keys()) == [8]

    render_layout_frame(component, 10, 2, _noop, narrower.render_cache)
    assert widths == [10, 8, 10]


def test_does_not_render_fixed_basis_scroll_content_during_stack_measurement():
    render_count = 0

    class CountingContent:
        def render(self, width: int) -> list[str]:
            nonlocal render_count
            render_count += 1
            return ["one", "two", "three"]

        def invalidate(self) -> None:
            pass

    transcript = ScrollView(CountingContent())
    root = VStack(
        [
            {"component": transcript, "basis": 0, "grow": 1},
            {"component": Text("dock", 0, 0), "basis": "auto"},
        ]
    )
    render_layout_frame(root, 10, 3, _noop)
    assert render_count == 1


def test_paints_only_clipped_rows_from_very_large_scroll_content():
    line_count = 1_000_000_000

    class HugeLines:
        """pi builds a sparse 1e9-entry array; Python cannot, so the content is
        a lazy sequence — scanning it row by row would hang the test."""

        def __len__(self) -> int:
            return line_count

        def __getitem__(self, index: int) -> str:
            offset = line_count - index
            return f"visible {4 - offset}" if 1 <= offset <= 3 else "before" if offset == 4 else ""

    lines = HugeLines()

    class HugeContent:
        def render(self, width: int):
            return lines

        def invalidate(self) -> None:
            pass

    transcript = ScrollView(HugeContent(), {"follow": "end"})

    frame = render_layout_frame(transcript, 10, 3, _noop)
    assert visible_lines(frame.lines) == ["visible 1", "visible 2", "visible 3"]


def test_shrinks_entries_to_their_minimum_sizes():
    frame = render_layout_frame(
        VStack(
            [
                {"component": Text("a1\na2\na3", 0, 0), "shrink": 1, "minSize": 1},
                {"component": Text("b1\nb2\nb3", 0, 0), "shrink": 0},
            ]
        ),
        10,
        4,
        _noop,
    )

    assert [child.rect.height for child in frame.root.children] == [1, 3]
    assert visible_lines(frame.lines) == ["a1", "b1", "b2", "b3"]


def test_includes_nested_minimum_sizes_in_intrinsic_stack_measurement():
    dock = VStack(
        [
            Text("top1\ntop2\ntop3", 0, 0),
            {"component": Text("selector", 0, 0), "minSize": 3},
            Text("below", 0, 0),
            {"component": Text("footer", 0, 0), "minSize": 1},
        ]
    )
    frame = render_layout_frame(
        VStack(
            [
                {"component": Text("body", 0, 0), "basis": 0, "grow": 1, "minSize": 1},
                {"component": dock, "basis": "auto", "minSize": 1},
            ]
        ),
        10,
        9,
        _noop,
    )

    assert visible_lines(frame.lines) == [
        "body",
        "top1",
        "top2",
        "top3",
        "selector",
        "",
        "",
        "below",
        "footer",
    ]


def test_omits_gaps_around_invisible_entries():
    stack = VStack(
        [
            Text("one", 0, 0),
            {"component": Text("hidden", 0, 0), "visible": lambda _viewport: False},
            Text("two", 0, 0),
        ],
        {"gap": 1},
    )
    assert [line.rstrip() for line in stack.render(10)] == ["one", "", "two"]


def test_crops_kitty_images_at_a_scroll_views_lower_boundary():
    image_id = 124
    image_line = encode_kitty("AAAA", columns=2, rows=3, image_id=image_id, move_cursor=False)
    register_kitty_image_metadata({"imageId": image_id, "columns": 2, "rows": 3, "widthPx": 100, "heightPx": 100})
    transcript = ScrollView(RenderComponent(["one", "two", image_line, "", ""]))
    frame = render_layout_frame(
        VStack([{"component": transcript, "basis": 0, "grow": 1}, Text("dock", 0, 0)]),
        20,
        4,
        _noop,
    )

    assert "y=0,h=34,r=1" in frame.lines[2]


def test_composes_horizontal_children_at_allocated_widths():
    frame = render_layout_frame(
        HStack(
            [
                {"component": Text("left", 0, 0), "basis": 6, "shrink": 0},
                {"component": Text("right", 0, 0), "basis": 6, "shrink": 0},
            ]
        ),
        12,
        1,
        _noop,
    )
    assert visible_lines(frame.lines) == ["left  right"]


def test_does_not_paint_zero_width_horizontal_children():
    frame = render_layout_frame(
        HStack(
            [
                {"component": Text("hidden", 0, 0), "basis": 0, "shrink": 0},
                {"component": Text("shown", 0, 0), "basis": 0, "grow": 1},
            ]
        ),
        5,
        1,
        _noop,
    )
    assert visible_lines(frame.lines) == ["shown"]


def test_tracks_follow_end_state_and_returns_unused_scroll_delta():
    scroll_view = ScrollView(Text("1\n2\n3\n4\n5\n6", 0, 0), {"follow": "end", "primary": True})
    render_layout_frame(scroll_view, 10, 3, _noop)
    assert scroll_view.scroll_top == 3
    assert scroll_view.is_following_end is True

    assert scroll_view.scroll_by(-2) == 0
    assert scroll_view.scroll_top == 1
    assert scroll_view.is_following_end is False
    assert scroll_view.scroll_by(-3) == -2
    assert scroll_view.scroll_top == 0
    assert scroll_view.scroll_by(10) == 7
    assert scroll_view.scroll_top == 3
    assert scroll_view.is_following_end is True


_WORDS = "one two three four five six seven eight nine ten"


def _top_lines(scroll_view: ScrollView, width: int) -> list[str]:
    """Visible lines of a 4-row frame of `scroll_view` at `width`."""
    return visible_lines(render_layout_frame(scroll_view, width, 4, _noop).lines)


def _top_line(scroll_view: ScrollView, width: int) -> str:
    return _top_lines(scroll_view, width)[0]


def _row_of(components: list, width: int, index: int) -> int:
    """First row of `components[index]` when the components are stacked at `width`."""
    return sum(len(component.render(width)) for component in components[:index])


def _messages(count: int, first: int = 1) -> list:
    return [Text(f"message {number} {_WORDS}", 0, 0) for number in range(first, first + count)]


def _document_view(components: list) -> tuple[Container, ScrollView]:
    document = Container()
    for component in components:
        document.add_child(component)
    return document, ScrollView(document, {"follow": "end", "primary": True})


# #13255: a width change rewraps the transcript; the text at the top stays at the top.
def test_keeps_the_top_message_in_view_when_the_width_changes():
    messages = _messages(10)
    nested = Container()
    for message in messages[2:]:
        nested.add_child(message)
    _document, scroll_view = _document_view([messages[0], messages[1], nested])

    _top_line(scroll_view, 30)
    scroll_view.scroll_to(_row_of(messages, 30, 3))
    assert _top_line(scroll_view, 30) == "message 4 one two three four"
    assert _top_line(scroll_view, 15) == "message 4 one"
    assert _top_line(scroll_view, 60) == "message 4 one two three four five six seven eight nine ten"
    assert scroll_view.is_following_end is False

    _top_line(scroll_view, 15)
    scroll_view.scroll_to(_row_of(messages, 15, 2) + 2)
    assert _top_line(scroll_view, 15) == "five six seven"
    assert _top_line(scroll_view, 30) == "five six seven eight nine ten"
    assert _top_line(scroll_view, 15) == "five six seven"


# #13255: rows of a message rewrap unevenly, so the row is found by the text above it, not by a fraction of rows.
def test_finds_the_top_row_inside_a_message_by_the_text_above_it():
    long = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike"
    _document, scroll_view = _document_view([Text(f"a\nb\nc\n{long}", 0, 0), *_messages(6, first=2)])

    _top_line(scroll_view, 30)
    scroll_view.scroll_to(4)
    assert _top_line(scroll_view, 30) == "foxtrot golf hotel india"
    # A fraction of the message's rows (row 4 of 6 at width 30, of 9 at width 15) would show row 6: "golf hotel".
    assert _top_line(scroll_view, 15) == "echo foxtrot"
    # Resizing back returns to the same row, not to the row holding "echo".
    assert _top_line(scroll_view, 30) == "foxtrot golf hotel india"

    # Scrolling between resizes takes a new anchor, also when it comes back to the same row.
    assert _top_line(scroll_view, 15) == "echo foxtrot"
    scroll_view.scroll_by(1)
    scroll_view.scroll_by(-1)
    assert _top_line(scroll_view, 30) == "alpha bravo charlie delta echo"
    assert _top_line(scroll_view, 15) == "echo foxtrot"
    scroll_view.scroll_by(3)
    assert _top_line(scroll_view, 15) == "kilo lima mike"
    assert _top_line(scroll_view, 30) == "juliet kilo lima mike"


# #13255: a rule's length follows the width, so its characters are not counted as text.
def test_does_not_count_box_drawing_decorations_as_text():
    body = Text(_WORDS, 0, 0)

    class Ruled:
        def render(self, width: int) -> list[str]:
            return ["─" * width, *body.render(width)]

        def invalidate(self) -> None:
            pass

    _document, scroll_view = _document_view([Ruled(), *_messages(6, first=2)])

    _top_line(scroll_view, 15)
    scroll_view.scroll_to(2)
    assert _top_line(scroll_view, 15) == "four five six"
    assert _top_line(scroll_view, 30) == "one two three four five six"


# #13255: each of several blank rows keeps its place.
def test_keeps_the_place_among_blank_rows():
    messages = _messages(8)
    messages.insert(3, Spacer(3))
    _document, scroll_view = _document_view(messages)

    _top_line(scroll_view, 30)
    scroll_view.scroll_to(_row_of(messages, 30, 3) + 1)
    _top_line(scroll_view, 30)
    _top_line(scroll_view, 15)
    assert scroll_view.scroll_top == _row_of(messages, 15, 3) + 1


# #13255: a resize that reaches the end does not start following it, and resizing back returns to the anchor.
def test_does_not_follow_the_end_after_a_resize_reaches_it():
    messages = _messages(4)
    document, scroll_view = _document_view(messages)

    _top_line(scroll_view, 15)
    scroll_view.scroll_to(_row_of(messages, 15, 2))
    assert _top_line(scroll_view, 15) == "message 3 one"
    _top_line(scroll_view, 60)
    assert scroll_view.is_following_end is False
    assert _top_line(scroll_view, 15) == "message 3 one"

    # New content at the end does not scroll a view that reached the end by resizing.
    _top_line(scroll_view, 60)
    document.add_child(Text("message 5", 0, 0))
    assert _top_line(scroll_view, 60) == "message 1 one two three four five six seven eight nine ten"
    assert scroll_view.is_following_end is False


# #13255: the same component instance shown more than once is told apart by its place in the tree.
def test_anchors_a_repeated_component_instance_at_its_own_place():
    separator = Text("---", 0, 0)
    components = [component for message in _messages(8) for component in (separator, message)]
    _document, scroll_view = _document_view(components)

    _top_line(scroll_view, 30)
    scroll_view.scroll_to(_row_of(components, 30, 6))
    assert _top_lines(scroll_view, 30)[:2] == ["---", "message 4 one two three four"]
    assert _top_lines(scroll_view, 15)[:2] == ["---", "message 4 one"]


# #13255: wrappers around the content's render() and the view's update_layout() that keep the rows keep the anchoring.
def test_anchors_through_wrappers_of_render_and_update_layout():
    messages = _messages(10)
    document, scroll_view = _document_view(messages)
    render = document.render
    document.render = lambda width: [f"\x1b[1m{line}\x1b[22m" for line in render(width)]
    update_layout = scroll_view.update_layout
    scroll_view.update_layout = lambda content_height, viewport_height, request_render: update_layout(
        content_height, viewport_height, request_render
    )

    _top_line(scroll_view, 30)
    scroll_view.scroll_to(_row_of(messages, 30, 3))
    assert _top_line(scroll_view, 30) == "message 4 one two three four"
    assert _top_line(scroll_view, 15) == "message 4 one"


# #13255: a container whose render() adds or removes rows has no child lines matching them to anchor in.
def test_keeps_the_row_index_when_the_contents_rows_differ_from_its_child_lines():
    document, scroll_view = _document_view(_messages(10))
    render = document.render
    document.render = lambda width: ["header", *render(width)]

    _top_line(scroll_view, 30)
    scroll_view.scroll_to(5)
    _top_line(scroll_view, 30)
    _top_line(scroll_view, 15)
    assert scroll_view.scroll_top == 5


# #13255: when the component at the top was replaced in the same frame, the row index is kept as before.
def test_keeps_the_row_index_when_the_top_component_is_gone():
    messages = _messages(8)
    document, scroll_view = _document_view(messages)

    _top_line(scroll_view, 30)
    row = _row_of(messages, 30, 3)
    scroll_view.scroll_to(row)
    document.children[3] = Text(f"replaced {_WORDS}", 0, 0)
    _top_line(scroll_view, 15)
    assert scroll_view.scroll_top == row


class _ManualClock:
    """Stands in for `clock.monotonic`: it holds still until a fake timer's
    fire advances it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


class FakeTimeout:
    """Hand-fired stand-in for `_timers.Timeout` (see `test_footer_data_provider.py`).
    Firing first moves `clock` to the timer's deadline, as pi's mocked timers
    advance time."""

    instances: ClassVar[list] = []
    clock: ClassVar[_ManualClock | None] = None

    def __init__(self, delay_ms: float, fn) -> None:
        self.delay_ms = delay_ms
        self.fn = fn
        self.cancelled = False
        self.due = FakeTimeout.clock.now + delay_ms / 1000 if FakeTimeout.clock is not None else None
        FakeTimeout.instances.append(self)

    def cancel(self) -> None:
        self.cancelled = True

    def fire(self) -> None:
        if self.due is not None:
            FakeTimeout.clock.now = max(FakeTimeout.clock.now, self.due)
        self.fn()


@pytest.fixture
def fake_scrollbar_hide_timers():
    """Rebind the ScrollView's hide timer to `FakeTimeout` and its clock to a
    manual one, and yield the timer instances.

    pi's test lets the real 10 ms hide timer run and sleeps 30 ms for it; here
    the timer is fired by hand, which moves the clock to its deadline, so the
    test depends on neither the wall clock nor the timer's task.
    """
    original_timeout, original_monotonic = scroll_view_module.Timeout, clock_module.monotonic
    scroll_view_module.Timeout = FakeTimeout
    FakeTimeout.clock = _ManualClock()
    clock_module.monotonic = FakeTimeout.clock.monotonic
    FakeTimeout.instances = []
    try:
        yield FakeTimeout.instances
    finally:
        scroll_view_module.Timeout, clock_module.monotonic = original_timeout, original_monotonic
        FakeTimeout.clock = None


@pytest.mark.tonio
async def test_renders_a_proportional_glyph_scrollbar_with_an_expanded_active_thumb(fake_scrollbar_hide_timers):
    source_lines = ["abcd界", "abcde2", "abcde3", "abcde4", "abcde5", "abcde6", "abcde7", "abcde8"]
    content_background = "\x1b[42m"
    track_color = "\x1b[38;5;2m"
    thumb_color = "\x1b[38;5;1m"

    def scrollbar_track_style(text: str) -> str:
        return f"{track_color}{text}\x1b[39m"

    def scrollbar_thumb_style(text: str) -> str:
        return f"{thumb_color}{text}\x1b[39m"

    content = Text("\n".join(source_lines), 0, 0, lambda text: f"{content_background}{text}\x1b[49m")
    scroll_view = ScrollView(
        content,
        {
            "scrollbar": "auto",
            "scrollbarTrackStyle": scrollbar_track_style,
            "scrollbarThumbStyle": scrollbar_thumb_style,
            "scrollbarHideDelayMs": 10,
        },
    )

    def render() -> list[str]:
        return render_layout_frame(scroll_view, 6, 4, _noop).lines

    def visible(lines: list[str]) -> list[str]:
        return [strip_terminal_sequences(line) for line in lines]

    lines = render()
    assert visible(lines) == source_lines[:4]

    scroll_view.scroll_by(2)
    lines = render()
    assert visible(lines) == ["abcde│", "abcde┃", "abcde┃", "abcde│"]
    assert [track_color in line for line in lines] == [True, False, False, True]
    assert [thumb_color in line for line in lines] == [False, True, True, False]

    scroll_view.set_scrollbar_active(True)
    lines = render()
    assert visible(lines) == ["abcde│", "abcde█", "abcde█", "abcde│"]
    assert [thumb_color in line for line in lines] == [False, True, True, False]
    assert lines[1].rfind(content_background) < lines[1].rfind(thumb_color)

    scroll_view.set_scrollbar_active(False)
    hide_timer = fake_scrollbar_hide_timers[-1]
    assert hide_timer.delay_ms == 10 and not hide_timer.cancelled
    hide_timer.fire()
    lines = render()
    assert visible(lines) == source_lines[2:6]

    scroll_view.scroll_to_end()
    lines = render()
    assert visible(lines) == ["abcde│", "abcde│", "abcde┃", "abcde┃"]

    scroll_view.scroll_to_start()
    lines = render()
    assert visible(lines)[0] == "abcd ┃"

    followed_content = Text("\n".join(source_lines), 0, 0)
    followed = ScrollView(
        followed_content,
        {
            "follow": "end",
            "scrollbar": "auto",
            "scrollbarTrackStyle": scrollbar_track_style,
            "scrollbarThumbStyle": scrollbar_thumb_style,
        },
    )
    render_layout_frame(followed, 6, 4, _noop)
    assert followed.scroll_top == 4
    followed_content.set_text("\n".join([*source_lines, "abcde9"]))
    growth_frame = render_layout_frame(followed, 6, 4, _noop)
    assert followed.scroll_top == 5
    assert all(not re.search(r"[│┃]", strip_terminal_sequences(line)) for line in growth_frame.lines)

    fitting_content = Text("1\n2", 0, 0)
    automatic = ScrollView(fitting_content, {"scrollbar": "auto", "scrollbarThumbStyle": scrollbar_thumb_style})
    render_layout_frame(automatic, 6, 4, _noop)
    automatic.scroll_by(1)
    assert all(
        not re.search(r"[│┃]", strip_terminal_sequences(line))
        for line in render_layout_frame(automatic, 6, 4, _noop).lines
    )

    always_fitting = ScrollView(fitting_content, {"scrollbar": "always", "scrollbarThumbStyle": scrollbar_thumb_style})
    always_fitting_frame = render_layout_frame(always_fitting, 6, 4, _noop)
    assert always_fitting_frame.root.children[0].rect.width == 5
    assert all(line.endswith("┃") for line in visible(always_fitting_frame.lines))

    always_overflowing = ScrollView(
        content,
        {
            "scrollbar": "always",
            "scrollbarTrackStyle": scrollbar_track_style,
            "scrollbarThumbStyle": scrollbar_thumb_style,
        },
    )
    always_overflowing_frame = render_layout_frame(always_overflowing, 6, 4, _noop)
    assert always_overflowing_frame.root.children[0].rect.width == 5
    assert len([line for line in visible(always_overflowing_frame.lines) if line.endswith("┃")]) == 2
    assert len([line for line in visible(always_overflowing_frame.lines) if line.endswith("│")]) == 2
    for line in always_overflowing_frame.lines:
        scrollbar_style_index = max(line.rfind(track_color), line.rfind(thumb_color))
        reserved_column_reset_index = line.rfind("\x1b[0m\x1b]8;;\x07", 0, scrollbar_style_index + 1)
        assert reserved_column_reset_index > line.rfind(content_background)

    def thumb_height_for(content_height: int) -> int:
        sized = ScrollView(
            Text("\n".join(["x"] * content_height), 0, 0),
            {"scrollbar": "auto", "scrollbarThumbStyle": scrollbar_thumb_style},
        )
        render_layout_frame(sized, 6, 20, _noop)
        sized.scroll_by(1)
        return len(
            [
                line
                for line in render_layout_frame(sized, 6, 20, _noop).lines
                if strip_terminal_sequences(line).endswith("┃")
            ]
        )

    assert thumb_height_for(21) == 19
    assert thumb_height_for(40) == 10
    assert thumb_height_for(100) == 4
    assert thumb_height_for(400) == 2


def test_preserves_only_the_underlying_background_beneath_overlay_scrollbar_glyphs():
    background = "\x1b[42m"
    border_foreground = "\x1b[31m"

    class _Content:
        def render(self, width: int) -> list[str]:
            return [f"{background}{'x' * (width - 1)}{border_foreground}│\x1b[39m\x1b[49m" for _ in range(8)]

        def invalidate(self) -> None:
            pass

    scroll_view = ScrollView(
        _Content(),
        {"scrollbar": "auto", "scrollbarTrackStyle": lambda text: text, "scrollbarThumbStyle": lambda text: text},
    )
    render_layout_frame(scroll_view, 6, 4, _noop)
    scroll_view.scroll_by(1)
    frame = render_layout_frame(scroll_view, 6, 4, _noop)

    assert [strip_terminal_sequences(line) for line in frame.lines] == ["xxxxx│", "xxxxx┃", "xxxxx┃", "xxxxx│"]
    for line in frame.lines:
        assert background in line
        assert border_foreground not in line
        assert f"\x1b[0m\x1b]8;;\x07{background}" in line


def test_updates_reserved_scrollbar_layout_at_runtime():
    scroll_view = ScrollView(Text("123456", 0, 0), {"scrollbar": "always"})

    def render():
        return render_layout_frame(HStack([scroll_view], {"align": "start"}), 6, 2, _noop)

    always = render()
    assert visible_lines(always.lines) == ["12345┃", "6    ┃"]
    assert always.root.children[0].rect.width == 6
    assert always.root.children[0].children[0].rect.width == 5

    scroll_view.set_scrollbar("hidden")
    assert render().root.children[0].children[0].rect.width == 6
    assert scroll_view.is_scrollbar_visible is False


def test_renders_an_always_visible_scrollbar_over_empty_content():
    scroll_view = ScrollView(RenderComponent([]), {"scrollbar": "always"})

    frame = render_layout_frame(scroll_view, 6, 2, _noop)

    assert visible_lines(frame.lines) == ["     ┃", "     ┃"]


def test_scrollbar_glyph_drops_zero_width_text_before_the_last_cell(fake_scrollbar_hide_timers):
    scroll_view = ScrollView(
        RenderComponent(["ab\u200bc", "ab\u200bc"]),
        {"scrollbar": "auto", "scrollbarTrackStyle": lambda text: text, "scrollbarThumbStyle": lambda text: text},
    )
    render_layout_frame(scroll_view, 3, 1, _noop)
    scroll_view.scroll_by(1)

    frame = render_layout_frame(scroll_view, 3, 1, _noop)

    assert visible_lines(frame.lines) == ["ab┃"]


def test_measures_nested_scroll_content_from_constrained_child_geometry():
    inner = ScrollView(Text("1\n2\n3\n4\n5\n6", 0, 0))
    outer = ScrollView(VStack([{"component": inner, "basis": 2}, Text("tail", 0, 0)]))
    render_layout_frame(outer, 10, 2, _noop)

    assert inner.viewport_height == 2
    assert outer.scroll_by(10) == 9
    assert outer.scroll_top == 1


def test_rebuilds_geometry_after_content_changes():
    text = Text("one", 0, 0)
    root = VStack([text])
    first = render_layout_frame(root, 10, 4, _noop)
    text.set_text("one\ntwo\nthree")
    second = render_layout_frame(root, 10, 4, _noop)

    assert len(first.root.children[0].lines) == 1
    assert len(second.root.children[0].lines) == 3


@pytest.mark.tonio
async def test_a_stale_hide_timer_does_not_hide_a_scrollbar_shown_again(fake_scrollbar_hide_timers):
    """pidrei-only: the hide timer runs on its own task and can fire after new
    activity cancelled it. It only asks for a frame; the scrollbar shows until
    the latest activity's deadline."""
    scroll_view = ScrollView(
        Text("\n".join(f"line{i}" for i in range(8)), 0, 0), {"scrollbar": "auto", "scrollbarHideDelayMs": 10}
    )

    def scrollbar_shown() -> bool:
        lines = render_layout_frame(scroll_view, 6, 4, _noop).lines
        return any("│" in strip_terminal_sequences(line) for line in lines)

    render_layout_frame(scroll_view, 6, 4, _noop)
    scroll_view.scroll_by(1)
    first_timer = fake_scrollbar_hide_timers[-1]
    FakeTimeout.clock.now += 0.008
    scroll_view.scroll_by(1)  # shown again: the first timer is cancelled
    assert first_timer.cancelled
    # ...but its fire was already due, and runs anyway.
    first_timer.fn()
    assert scrollbar_shown()

    fake_scrollbar_hide_timers[-1].fire()
    assert not scrollbar_shown()
