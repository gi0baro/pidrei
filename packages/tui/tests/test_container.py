"""Mirror of pi tui test/container.test.ts."""

import math

from pidrei_tui.components.box import Box
from pidrei_tui.components.spacer import Spacer
from pidrei_tui.components.text import Text
from pidrei_tui.tui import ChildLines, Container, TuiMouseEvent, TuiMouseEventResult


def _trimmed(lines) -> list[str]:
    return [line.rstrip() for line in lines]


def wheel_at(y: int, width: int, height: int) -> TuiMouseEvent:
    return TuiMouseEvent(
        type="wheel",
        button="none",
        x=0,
        y=y,
        screen_x=0,
        screen_y=y,
        width=width,
        height=height,
        shift=False,
        alt=False,
        ctrl=False,
        wheel_delta=1,
    )


# #9549: copying every transcript line on every frame made long fullscreen transcripts expensive.


def test_returns_the_same_lines_while_children_are_unchanged():
    text = Text("hello", 0, 0)
    inner = Container()
    inner.add_child(text)
    inner.add_child(Spacer(1))
    outer = Container()
    outer.add_child(inner)

    first = outer.render(20)
    assert outer.render(20) is first

    text.set_text("changed")
    changed = outer.render(20)
    assert changed is not first
    assert [line.rstrip() for line in changed] == ["changed", ""]
    assert [line.rstrip() for line in first] == ["hello", ""]


def test_re_renders_when_children_are_added_or_the_width_changes():
    container = Container()
    container.add_child(Text("a", 0, 0))
    first = container.render(20)
    container.add_child(Text("b", 0, 0))
    assert [line.rstrip() for line in container.render(20)] == ["a", "b"]
    assert container.render(10) is not first


def test_reuses_box_output_while_its_children_are_unchanged():
    text = Text("boxed", 0, 0)
    box = Box(1, 0)
    box.add_child(text)
    first = box.render(20)
    assert box.render(20) is first
    text.set_text("next")
    assert box.render(20) is not first


class _CountingLines(list):
    """Lines that count their comparisons (pi counts element reads through a property getter)."""

    __hash__ = None

    def __init__(self, lines) -> None:
        super().__init__(lines)
        self.comparisons = 0

    def __eq__(self, other) -> bool:
        self.comparisons += 1
        return super().__eq__(other)


def test_compares_a_child_by_identity_again_after_it_returned_new_equal_lines():
    class Child:
        lines: list[str] = ["same"]  # noqa: RUF012

        def render(self, width: int) -> list[str]:
            return self.lines

        def invalidate(self) -> None:
            pass

    child = Child()
    container = Container()
    container.add_child(child)
    container.add_child(Text("tail", 0, 0))
    first = container.render(20)

    # A new list with equal lines, e.g. after invalidate(): the output stays, and the entry takes the new list.
    child.lines = current = _CountingLines(["same"])
    assert container.render(20) is first
    assert current.comparisons == 1
    assert container.render(20) is first
    assert current.comparisons == 1


def test_builds_changed_output_from_this_frames_child_lines():
    head = Text("head", 0, 0)
    tail = Text("tail", 0, 0)
    container = Container()
    container.add_child(head)
    container.add_child(tail)
    container.render(20)

    tail.set_text("changed")
    assert _trimmed(container.render(20)) == ["head", "changed"]
    head.set_text("first\nsecond")
    assert _trimmed(container.render(20)) == ["first", "second", "changed"]


def test_renders_a_spacers_row_count_like_before_and_keeps_its_list():
    assert [len(Spacer(lines).render(10)) for lines in (0, -1, math.nan, 1.5, 2)] == [0, 0, 0, 2, 2]
    spacer = Spacer(2)
    assert spacer.render(10) is spacer.render(20)
    spacer.set_lines(3)
    assert len(spacer.render(10)) == 3


def test_does_not_call_the_background_function_while_box_output_is_reused():
    calls: list[str] = []

    def bg(text: str) -> str:
        calls.append(text)
        return f"[{text}]"

    box = Box(1, 0, bg)
    box.add_child(Text("boxed", 0, 0))
    first = box.render(20)
    calls_after_first = len(calls)
    assert box.render(20) is first
    assert len(calls) == calls_after_first


def test_renders_a_box_again_for_a_new_background_function_or_after_invalidate():
    color = "red"

    def bg(text: str) -> str:
        return f"<{color}>{text}"

    box = Box(0, 0, bg)
    box.add_child(Text("x", 0, 0))
    assert box.render(10)[0].startswith("<red>")

    # Without a call, a change in what the function reads keeps the output: a theme change invalidates.
    color = "blue"
    assert box.render(10)[0].startswith("<red>")
    box.invalidate()
    assert box.render(10)[0].startswith("<blue>")

    # Setting the same function again paints again, like Text.set_custom_bg_fn().
    color = "yellow"
    box.set_bg_fn(bg)
    assert box.render(10)[0].startswith("<yellow>")

    box.set_bg_fn(lambda text: f"<green>{text}")
    assert box.render(10)[0].startswith("<green>")


def test_joins_nested_plain_containers_once_at_the_outermost_container(monkeypatch):
    message = Text("message", 0, 0)
    chat = Container()
    chat.add_child(message)
    document = Container()
    document.add_child(Text("header", 0, 0))
    document.add_child(chat)

    joins: list[ChildLines] = []
    join_lines = ChildLines.join_lines

    def counted(self: ChildLines):
        joins.append(self)
        return join_lines(self)

    with monkeypatch.context() as patch:
        patch.setattr(ChildLines, "join_lines", counted)
        first = document.render(20)
        message.set_text("changed")
        changed = document.render(20)
    assert _trimmed(first) == ["header", "message"]
    assert _trimmed(changed) == ["header", "changed"]
    # One join per frame, by the outer container; the inner one never builds its own list.
    assert len(joins) == 2
    # Rendering the inner container directly still works.
    assert _trimmed(chat.render(20)) == ["changed"]


def test_reads_a_nested_container_through_a_render_patched_onto_the_class(monkeypatch):
    inner = Container()
    inner.add_child(Text("x", 0, 0))
    outer = Container()
    outer.add_child(inner)
    render = Container.render
    with monkeypatch.context() as patch:
        patch.setattr(Container, "render", lambda self, width: [f"*{line}" for line in render(self, width)])
        assert _trimmed(outer.render(10)) == ["**x"]


def test_keeps_the_outer_lines_while_a_nested_container_is_unchanged():
    chat = Container()
    chat.add_child(Text("message", 0, 0))
    document = Container()
    document.add_child(chat)
    document.add_child(Spacer(1))
    first = document.render(20)
    assert document.render(20) is first
    chat.add_child(Text("next", 0, 0))
    assert _trimmed(document.render(20)) == ["message", "next", ""]


def test_does_not_take_apart_a_container_subclass_with_its_own_render():
    class Prefixed(Container):
        def render(self, width: int) -> list[str]:
            return [f"> {line}" for line in super().render(width)]

    quoted = Prefixed()
    quoted.add_child(Text("quoted", 0, 0))
    outer = Container()
    outer.add_child(quoted)
    assert _trimmed(outer.render(20)) == ["> quoted"]


def test_dispatches_mouse_events_into_nested_plain_containers():
    hits: list[str] = []

    class Target:
        def __init__(self, name: str) -> None:
            self._name = name

        def render(self, width: int) -> list[str]:
            return [self._name]

        def invalidate(self) -> None:
            pass

        def handle_mouse(self, event: TuiMouseEvent) -> TuiMouseEventResult:
            hits.append(self._name)
            return TuiMouseEventResult(handled=True)

    inner = Container()
    inner.add_child(Target("a"))
    inner.add_child(Target("b"))
    outer = Container()
    outer.add_child(Target("top"))
    outer.add_child(inner)
    outer.render(20)
    outer.handle_mouse(wheel_at(2, 20, 3))
    outer.handle_mouse(wheel_at(0, 20, 3))
    assert hits == ["b", "top"]


def test_dispatches_mouse_events_by_the_rendered_child_heights():
    hits: list[str] = []

    class Target:
        def __init__(self, name: str, lines: int) -> None:
            self._name = name
            self._lines = lines

        def render(self, width: int) -> list[str]:
            return [self._name for _ in range(self._lines)]

        def invalidate(self) -> None:
            pass

        def handle_mouse(self, event: TuiMouseEvent) -> TuiMouseEventResult:
            hits.append(self._name)
            return TuiMouseEventResult(handled=True)

    container = Container()
    container.add_child(Target("first", 2))
    container.add_child(Target("second", 1))
    container.render(20)
    container.handle_mouse(wheel_at(2, 20, 3))
    container.handle_mouse(wheel_at(1, 20, 3))
    assert hits == ["second", "first"]
