"""Mirror of pi tui src/tui.ts.

Shared TUI machinery: the component/overlay model and ``TuiBase``, the
renderer-independent half of the TUI. The two renderers live next door —
``tui_main_screen.TuiMainScreen`` (differential rendering into the terminal's
main screen and scrollback) and ``tui_alt_screen.TuiAltScreen`` (an
application-owned viewport on the alternate screen).

Concurrency contract (spec/ui-island.md): the UI is passive state plus
one guard, and independent loops work on it in parallel.

- **The UI state lock** (``state_lock``, a reentrant thread lock with the
  terminal's lifetime, shared by every TUI on it) guards all component and
  TUI state. Every mutation or read of it is a short synchronous section
  under the lock, from whatever task it runs on: input handling, a frame's
  tree walk, an agent event, a flow's stretch, a timer callback, a
  component's spawned work. **Nothing awaits while holding it.** A helper
  that mutates takes it itself (it is reentrant).
- **Input**: the terminal's reader reads ahead into a channel, and one
  consumer hands each item to ``_handle_input``, which routes it under the
  lock. Handlers are synchronous; work whose effect the next key must see
  is spawned and registered with ``finish_before_next_input``.
- **Rendering**: ``request_render()`` is sync, lock-free and callable from
  anywhere (a component's render included); the render loop draws one frame
  per request, holding the per-TUI render lock for the frame and the state
  lock for the tree walk only.
- **Timers** (``_timers``) know nothing about the UI: their callbacks guard
  what they touch.
- **Errors** nothing up the stack can take (the input consumer's, the
  output pump's, a terminal event's, a component's spawned work) go to
  ``report_error`` and the installed handler.

- **Grouping**: ``apply(fn)`` runs a synchronous ``fn`` under the lock and
  refuses coroutines, so nothing can be awaited inside; it is the primitive
  component code (and extensions, through their guarded wrapper) uses to
  change state from a timer or spawned work.

Publication idioms that remain (``set_children``, atomic cache tuples) are
hygiene and efficiency, not correctness. A container's kept ``ChildLines`` has
none: a frame replaces its entries in place, which only the lock makes safe.

Port deviations (documented once here):

- pi's ``TUI`` is a structural interface implemented by both renderers; the
  Python stand-in for that annotation is ``TuiBase`` itself, re-exported under
  the name ``TUI``. Construct a renderer, never ``TUI``.

- Render scheduling (spec/ui-island.md, "Rendering"): pi chains ``process.nextTick``
  + a 16ms ``setTimeout`` throttle; here a render loop (one task per start)
  receives requests from a one-slot channel and draws one frame per
  request. ``request_render()`` stays sync and touches no lock: it sends
  with ``send_nowait``, and a full channel means a request is already
  pending, so the new one is covered and dropped. The loop receives before
  it walks the tree, so a change made after the receive queues exactly one
  more frame. There is no throttle: while a frame runs, requests collapse
  into the pending one, and the frame writer paces a slow terminal. pi's
  keyboard fast path (skip the throttle) goes with it. ``force=True``
  (drop the differential state: repaint everything) is a field of the
  request object every requester sends until the loop receives it: a
  forced request sets it before its send, so a dropped send still lands in
  the pending request. The loop installs a fresh object, then reads the
  flags of the received object and of the pending one it replaced.
  pi's ``contentChanged`` rides the same way: ``request_render()`` sets
  ``content`` before its send, and ``_request_view_render()`` (scroll-only
  changes) sets nothing, so a frame whose requests were all view requests
  may reuse the previous frame's component output.
- A frame is two halves: ``_compose_frame`` walks the tree and publishes
  what input reads back (layout, overlay bounds) under the UI state lock;
  ``_write_frame`` diffs and emits under the render lock only.
- Frame output is a two-stage pipeline: ``_write_frame`` hands its bytes to
  a writer task over a one-slot channel (``_emit``), so the next frame's
  compute overlaps the previous frame's
  trip to the terminal while a slow link (SSH) still paces rendering — at
  most one frame ahead of the wire. pi writes synchronously from the
  same thread; the ordering that gives it is kept by routing every write
  the renderers make through ``_emit`` and by ``render_now``/``stop``
  draining the pipeline (``_flush_frames``) before anything else goes out.
- ``start``/``stop`` are async (they drive the async terminal driver and the
  render/writer lifecycle). ``stop()`` closes the request channel, waits for
  the render loop to finish its frame, and drains the writer — no task
  abort involved.
- ``query_terminal_colors`` does not resolve with the colors: every report
  (the query completing, a timeout's partial result, a late reply) is a
  message on the terminal-event loop, whose one consumer hands it to the
  ``on_terminal_colors`` listeners in arrival order (pi's promise resolve and
  ``onLateReply`` callback, which apply the colors from three places at once).
  The call registers the query and returns an event the loop sets once the
  listeners handled the query's first report; the burst write and the
  timeout run on their own coroutine. Pending-query transitions and report
  sends take a sync lock because the terminal's input reader and that
  coroutine may run on different tonio workers.
- Input (spec/ui-island.md, "Input"): the terminal hands terminal replies to
  ``_consume_terminal_reply`` from its reader, ahead of the input order, so
  a query is answered even while input handling waits on the work that
  asked; colour reports and colour-scheme reports go to their own loop (a
  theme load stays off the key path). Every other item reaches
  ``_handle_input`` from the terminal's one input consumer (or, for a
  terminal without one, from its caller), one at a time.
- Suspend signal: pi's TUI listens for SIGTSTP itself from ``start()`` until
  ``stop()``. Here the process's signals have one receiver, the host's
  (pidrei's interactive mode), which forwards SIGTSTP to
  ``suspend_signal()``: while the TUI owns the terminal and has a handler,
  the suspend is queued with the terminal as an input item and the handler
  runs in input order, under the lock; otherwise the host applies the
  signal's default action. A SIGTSTP while ``start()`` runs, before the
  terminal's input handler is installed, is dropped (pi suspends once
  ``start()`` returns).
- ``CURSOR_MARKER`` is an APC sequence pi brands "pi:c" — renamed to
  "pidrei:c" (pi naming itself).
- Env renames: PI_TUI_DEBUG_REDRAW → PIDREI_TUI_DEBUG_REDRAW, PI_TUI_DEBUG →
  PIDREI_TUI_DEBUG; log files pidrei-tui-debug.log / pidrei-tui-crash.log.
  The renderer reads no coding-agent configuration: the hardware cursor,
  clear-on-shrink and the log directory are constructor/setter inputs (pi
  maps PI_HARDWARE_CURSOR through its settings manager before creating it).
"""

import inspect
import math
import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

import tonio.colored as tonio
from tonio.colored import sync
from tonio.colored.sync import channel

from .keys import is_key_release, matches_key
from .terminal import SUSPEND_SIGNAL, ProcessTerminal
from .terminal_colors import parse_osc_color_response, parse_terminal_color_scheme_report
from .terminal_image import (
    get_capabilities,
    get_image_line_extent,
    get_max_kitty_image_rows,
    is_image_line,
    set_cell_dimensions,
    strip_image_sequences,
)
from .utils import (
    extract_segments,
    normalize_terminal_output,
    slice_by_column,
    slice_with_width,
    strip_terminal_sequences,
    visible_width,
)


_CELL_SIZE_RESPONSE_RE = re.compile(r"^\x1b\[6;(\d+);(\d+)t$")
_PERCENT_RE = re.compile(r"^(\d+(?:\.\d+)?)%$")
# Control characters and spaces, then box-drawing and block characters: see `_count_text`.
_WIDTH_DEPENDENT_RE = re.compile("[\x00-\x20\xa0\u2500-\u259f]+")


type TuiMouseEventType = Literal["press", "release", "move", "drag", "click", "wheel"]
type TuiMouseButton = Literal["left", "middle", "right", "none"]


@dataclass(slots=True, frozen=True)
class TuiMouseEvent:
    """Normalized cell-based mouse event. Coordinates are zero-based."""

    type: TuiMouseEventType
    button: TuiMouseButton
    # Coordinates local to the receiving component.
    x: int
    y: int
    # Absolute terminal coordinates.
    screen_x: int
    screen_y: int
    # Current component bounds.
    width: int
    height: int
    shift: bool = False
    alt: bool = False
    ctrl: bool = False
    # Logical lines. Negative values scroll up.
    wheel_delta: int | None = None
    # Consecutive click count when type is click.
    click_count: int | None = None


@dataclass(slots=True, frozen=True)
class TuiMouseEventResult:
    # Stop propagation and suppress renderer-level fallback behavior.
    handled: bool = False
    # Route subsequent drag/release events to this component. Implies handled.
    capture: bool = False
    # Give keyboard focus to this component. Implies handled.
    focus: bool = False
    # Explicitly request or suppress a render. Move and release default to
    # False; press, click, drag, and wheel default to True.
    render: bool | None = None


@dataclass(slots=True, frozen=True)
class TuiMouseDispatchTarget:
    """Internal target metadata used by containers and alternate-screen dispatch."""

    component: Any
    origin_x: int
    origin_y: int
    width: int
    height: int


@dataclass(slots=True, frozen=True)
class TuiMouseDispatchResult:
    """Result of dispatching to a concrete component."""

    target: TuiMouseDispatchTarget
    handled: bool = True
    capture: bool = False
    focus: bool = False
    render: bool | None = None
    # Keyboard focus target, which may be a delegating parent container.
    focus_target: Any = None


def dispatch_mouse_event(component, event: TuiMouseEvent) -> TuiMouseDispatchResult | None:
    """Dispatch an event to a component and retain the exact target and coordinate
    transform. Containers use this when forwarding events to nested children.
    """
    handle_mouse = getattr(component, "handle_mouse", None)
    if handle_mouse is None:
        return None
    result = handle_mouse(event)
    if result is None:
        return None
    if isinstance(result, TuiMouseDispatchResult):
        # The component forwarded the event to a child it hosts. Like a
        # delegating container, it routes keys to that child itself, so it
        # keeps keyboard focus. Focusing the child directly would leave focus
        # on a detached component once the host removes it, e.g. a closed
        # settings submenu.
        if result.focus and getattr(component, "handle_input", None) is not None:
            return replace(result, focus_target=component)
        return result
    if not result.handled and not result.capture and not result.focus:
        return None
    return TuiMouseDispatchResult(
        handled=True,
        capture=result.capture,
        focus=result.focus,
        render=result.render,
        focus_target=component if result.focus else None,
        target=TuiMouseDispatchTarget(
            component=component,
            origin_x=event.screen_x - event.x,
            origin_y=event.screen_y - event.y,
            width=event.width,
            height=event.height,
        ),
    )


def retarget_mouse_event(event: TuiMouseEvent, target: TuiMouseDispatchTarget) -> TuiMouseEvent:
    """Recreate local coordinates for a previously dispatched mouse target."""
    return replace(
        event,
        x=event.screen_x - target.origin_x,
        y=event.screen_y - target.origin_y,
        width=target.width,
        height=target.height,
    )


class Component(Protocol):
    """Component interface - all components must implement this."""

    def render(self, width: int) -> Sequence[str]:
        """Render the component to lines for the given viewport width.

        Returns the lines to draw. Components may return a cached list: callers
        must not modify it.
        """
        ...

    def invalidate(self) -> None:
        """Invalidate any cached rendering state.

        Called when theme changes or when component needs to re-render from
        scratch.
        """
        ...

    # Optional: handle_input(data) for keyboard input when focused;
    # handle_mouse(event) -> TuiMouseEventResult | None for normalized
    # pointer input in fullscreen mode; wants_key_release = True to receive
    # Kitty key release events; captures_viewport_input = True while focused
    # to receive fullscreen viewport keys (`tui.altScreen.*` scrolling and
    # prompt jumps) instead of scrolling the transcript, as a focused overlay
    # does (default False).


class Focusable(Protocol):
    """Interface for components that can receive focus and display a hardware cursor.

    When focused, the component should emit CURSOR_MARKER at the cursor
    position in its render output. TUI will find this marker and position the
    hardware cursor there for proper IME candidate window positioning.
    """

    focused: bool


def is_focusable(component) -> bool:
    """Check if a component implements Focusable (pi: `"focused" in component`)."""
    return component is not None and hasattr(component, "focused")


# Cursor position marker - APC (Application Program Command) sequence.
# This is a zero-width escape sequence that terminals ignore.
# Components emit this at the cursor position when focused.
# TUI finds and strips this marker, then positions the hardware cursor there.
CURSOR_MARKER = "\x1b_pidrei:c\x07"

# Fake cursor markers - zero-width APC sequences around the text drawn as the cursor. See _resolve_fake_cursors().
FAKE_CURSOR_START = "\x1b_pidrei:fc\x07"
FAKE_CURSOR_END = "\x1b_pidrei:/fc\x07"
# CURSOR_MARKER + FAKE_CURSOR_START + text + FAKE_CURSOR_END. Truncating the line right after the cursor cell drops the end.
_FOCUSED_FAKE_CURSOR = re.compile(
    f"({re.escape(CURSOR_MARKER)}){re.escape(FAKE_CURSOR_START)}(.*?)(?:{re.escape(FAKE_CURSOR_END)}|\\Z)", re.DOTALL
)


def render_fake_cursor(text: str) -> str:
    """Wrap text in fake cursor markers."""
    return f"{FAKE_CURSOR_START}{text}{FAKE_CURSOR_END}"


# OverlayAnchor: "center" | "top-left" | "top-right" | "bottom-left" |
# "bottom-right" | "top-center" | "bottom-center" | "left-center" | "right-center"


def _parse_size_value(value, reference_size: int) -> int | None:
    """Parse a SizeValue (int or "50%" string) into an absolute value."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    match = _PERCENT_RE.match(value) if isinstance(value, str) else None
    if match:
        return math.floor(reference_size * float(match.group(1)) / 100)
    return None


class _OverlayStackEntry:
    __slots__ = ("bounds", "component", "focus_order", "hidden", "options", "pre_focus")

    def __init__(self, component, options, pre_focus, focus_order) -> None:
        self.component = component
        self.options: dict = options or {}
        self.pre_focus = pre_focus
        self.hidden = False
        self.focus_order = focus_order
        # Last rendered terminal-relative rectangle (pi's OverlayBounds):
        # {"row", "col", "width", "height"}, None until rendered.
        self.bounds: dict | None = None


class OverlayHandle:
    """Handle returned by show_overlay for controlling the overlay."""

    __slots__ = ("focus", "get_bounds", "hide", "is_focused", "is_hidden", "set_hidden", "unfocus")

    def __init__(self, *, hide, set_hidden, is_hidden, focus, unfocus, is_focused, get_bounds) -> None:
        self.hide = hide
        self.set_hidden = set_hidden
        self.is_hidden = is_hidden
        self.focus = focus
        self.unfocus = unfocus
        self.is_focused = is_focused
        # The most recent rendered bounds for a visible overlay, or None.
        self.get_bounds = get_bounds


_TERMINAL_PALETTE_SIZE = 16
# OSC 10 and 11 plus OSC 4 for every palette color.
_TERMINAL_COLOR_REPLY_COUNT = 2 + _TERMINAL_PALETTE_SIZE
# Default colors, palette colors 0-15, and a trailing primary device
# attributes (DA1) request. Every terminal answers DA1 and terminals answer in
# order, so the DA1 reply marks the end of the color replies, including for
# terminals that ignore the color queries.
_TERMINAL_COLOR_QUERY = (
    "\x1b]10;?\x07\x1b]11;?\x07"
    + "".join(f"\x1b]4;{index};?\x07" for index in range(_TERMINAL_PALETTE_SIZE))
    + "\x1b[c"
)
_DEVICE_ATTRIBUTES_RESPONSE_RE = re.compile(r"^\x1b\[\?[\d;]*c$")


class _PendingTerminalColorQuery:
    """pi's PendingTerminalColorQuery; its ``deliver`` callback becomes the
    two flags. Fields change under the TUI's ``_query_lock``."""

    __slots__ = ("applied", "background", "complete", "foreground", "palette", "replied", "settled", "timed_out")

    def __init__(self) -> None:
        self.foreground = None
        self.background = None
        self.palette: list = [None] * _TERMINAL_PALETTE_SIZE
        # Targets that already replied, so duplicates do not count twice.
        self.replied: set = set()
        # Completed (on the DA1 reply or once every color replied): later
        # replies are ignored.
        self.complete = False
        # The timeout sent the first report; completing sends a late one.
        self.timed_out = False
        # Set when the first report is sent: the awaiter's timeout wait.
        self.settled = tonio.Event()
        # Set once the listeners handled the first report.
        self.applied = tonio.Event()

    def result(self) -> dict:
        palette = list(self.palette) if all(color is not None for color in self.palette) else None
        return {"foreground": self.foreground, "background": self.background, "palette": palette}


class ChildLines:
    """Child output of a container, kept across frames.

    The lines are joined only when asked for (`join_lines()`): a plain container nested in another is
    read through its parent, so only the outermost one joins, once, instead of every level copying
    all lines.

    Mutable, and read and written under the UI state lock only (a frame's tree walk, input handling).
    """

    __slots__ = ("_joined", "children", "entries", "height", "width")

    def __init__(self, width: int, children: tuple, entries: list[ChildEntry]) -> None:
        self.width = width
        self.children = children
        # Each child's output. An unchanged child's entry takes the list it returned last, see
        # `render_child_lines`.
        self.entries = entries
        # Number of lines.
        self.height = sum(_entry_height(entry) for entry in entries)
        self._joined: list[str] | None = None

    def join_lines(self) -> Sequence[str]:
        """The children's lines as one list. The first call copies every line, through nested
        containers; later calls return the same list."""
        if self._joined is None:
            lines: list[str] = []
            _append_entries(self.entries, lines)
            self._joined = lines
        return self._joined

    def anchor_at(self, row: int) -> ChildLinesAnchor | None:
        """The place `row` shows, kept in a form that finds it again in these children's lines at
        another width."""
        path: list[int] = []
        current = self
        offset = row
        while True:
            index = 0
            for entry in current.entries:
                height = _entry_height(entry)
                if offset < height:
                    break
                offset -= height
                index += 1
            else:
                return None
            path.append(index)
            if isinstance(entry, ChildLines):
                current = entry
                continue
            text_before = sum(_count_text(line) for line in entry[:offset])
            blank_rows_above: int | None = None
            if _count_text(entry[offset]) == 0:
                blank_rows_above = 0
                while blank_rows_above < offset and _count_text(entry[offset - blank_rows_above - 1]) == 0:
                    blank_rows_above += 1
            return ChildLinesAnchor(tuple(path), current.children[index], text_before, blank_rows_above)

    def row_of(self, anchor: ChildLinesAnchor) -> int | None:
        """The row that shows `anchor` in these lines. None when another component is at the anchor's
        path."""
        found = _follow_path(self, anchor.path, anchor.component)
        if found is None:
            return None
        row, lines = found
        index = 0
        count = 0
        if anchor.blank_rows_above is None:
            # The row holding the first character after the text above.
            while index < len(lines):
                count += _count_text(lines[index])
                if count > anchor.text_before:
                    break
                index += 1
        else:
            # The first row after the text above, then as many blank rows on as were above the anchor.
            while index < len(lines) and count < anchor.text_before:
                count += _count_text(lines[index])
                index += 1
            for _ in range(anchor.blank_rows_above):
                if index + 1 >= len(lines) or _count_text(lines[index + 1]) > 0:
                    break
                index += 1
        # Text cut off at this width (code blocks, tool output) can leave less text than was above the anchor.
        return row + min(index, max(0, len(lines) - 1))


# One child's output in a container's `ChildLines`: the lines a component rendered, or the child lines
# of a nested plain container, which are not joined on their own.
type ChildEntry = Sequence[str] | ChildLines


@dataclass(slots=True, frozen=True)
class ChildLinesAnchor:
    """A place in a container's output that survives rewrapping.

    The leaf child is found by its index path, so repeated instances of one component stay apart.
    Inside it the place is the visible text above it, which rewrapping does not change.
    """

    path: tuple[int, ...]
    component: Any
    # Visible characters of the leaf child above the place, see `_count_text`.
    text_before: int
    # None for a row with text, which is found as the row holding the next character. A row without
    # text, such as a blank line between paragraphs, is found as the first row after the text above it,
    # plus the blank rows that were above it.
    blank_rows_above: int | None


def _follow_path(child_lines: ChildLines, path: tuple[int, ...], component) -> tuple[int, Sequence[str]] | None:
    """The first row and lines of the leaf child at `path`, when it is `component`."""
    entry: ChildEntry = child_lines
    leaf = None
    row = 0
    for index in path:
        if not isinstance(entry, ChildLines) or index >= len(entry.entries):
            return None
        row += sum(_entry_height(previous) for previous in entry.entries[:index])
        leaf = entry.children[index]
        entry = entry.entries[index]
    if isinstance(entry, ChildLines) or leaf is not component:
        return None
    return row, entry


def _count_text(line: str) -> int:
    """Number of visible characters in a rendered line that keep their count at any width: escape
    sequences, spaces and box-drawing and block characters (rules, borders, quote bars, whose length or
    number follows the width) are skipped."""
    return len(_WIDTH_DEPENDENT_RE.sub("", strip_terminal_sequences(line)))


def _entry_height(entry: ChildEntry) -> int:
    return entry.height if isinstance(entry, ChildLines) else len(entry)


def _append_entries(entries: list[ChildEntry], into: list[str]) -> None:
    """Append the lines of `entries` to `into`, through nested containers."""
    for entry in entries:
        if isinstance(entry, ChildLines):
            _append_entries(entry.entries, into)
        else:
            into.extend(entry)


def get_rendered_child_lines(component) -> ChildLines | None:
    """The child lines a container kept from its last render, None for any other component. They
    describe what `render()` returned only when nothing changed its output; callers check that the
    height matches what they laid out."""
    return component._child_lines if isinstance(component, Container) else None


def _render_container_unjoined(container: Container, width: int) -> ChildLines:
    """Render a container's children and keep their output without joining it.

    A parent container calls this instead of `render()` on a nested plain container, so the lines are
    joined once, by the outermost container. A module function, so no subclass method can take its place.
    """
    child_lines = container._child_lines = render_child_lines(container.children, width, container._child_lines)
    return child_lines


def _render_entry(child, width: int) -> ChildEntry:
    """Render one child into an entry.

    A plain container is one whose `render()` is Container's own. Its output is exactly its children's
    lines, so a parent can take them without joining them at this level. A subclass or instance with its
    own `render()`, or a `render()` patched onto `Container` later (instrumentation), is read through
    `render()`.
    """
    if isinstance(child, Container) and type(child).render is _container_render and "render" not in child.__dict__:
        return _render_container_unjoined(child, width)
    return child.render(width)


def render_child_lines(children: Sequence, width: int, previous: ChildLines | None) -> ChildLines:
    """Render children and keep their output.

    Returns `previous` unchanged when the children and their lines are unchanged. Unchanged subtrees
    then keep list identity, so every ancestor container skips its copy too. Without this, each
    frame of a long fullscreen transcript copied every rendered line once per nesting level.
    Callers must treat the returned lines as read-only, like any component's cached render output.

    Every child is rendered once per call, in order. An unchanged container keeps no new objects: most
    containers of a long transcript are unchanged in a frame. A child that returns a new list with the
    same lines replaces its entry in `previous.entries`, so the next frame compares it by identity
    instead of line by line. A nested plain container is kept as its own child lines, unchanged while
    it returns the same ones.
    """
    # A copy of the children: `add_child` appends to the container's list in place.
    if previous is None or previous.width != width or len(previous.children) != len(children):
        return ChildLines(width, tuple(children), [_render_entry(child, width) for child in children])
    # Collected from the first changed child on; before it, `previous.entries` holds this frame's output.
    entries: list[ChildEntry] | None = None
    for index, (child, previous_child) in enumerate(zip(children, previous.children, strict=True)):
        entry = _render_entry(child, width)
        if entries is not None:
            entries.append(entry)
            continue
        if child is previous_child:
            previous_entry = previous.entries[index]
            if entry is previous_entry:
                continue
            # List equality compares lengths, then items (identity first). A `ChildLines` equals only
            # itself, so a nested container with new child lines is a change.
            if entry == previous_entry:
                previous.entries[index] = entry
                continue
        entries = previous.entries[:index]
        entries.append(entry)
    if entries is None:
        return previous
    return ChildLines(width, tuple(children), entries)


def dispatch_mouse_to_child_lines(layout: ChildLines, event: TuiMouseEvent) -> TuiMouseDispatchResult | None:
    """Dispatch a mouse event to the child of a vertical child layout that covers its row."""
    child_y = 0
    for child, entry in zip(layout.children, layout.entries, strict=True):
        child_height = _entry_height(entry)
        if child_y <= event.y < child_y + child_height:
            return dispatch_mouse_event(child, replace(event, y=event.y - child_y, height=child_height))
        child_y += child_height
    return None


class Container:
    """A component that contains other components."""

    def __init__(self) -> None:
        self.children: list = []
        self._child_lines: ChildLines | None = None

    def add_child(self, component) -> None:
        self.children.append(component)

    def remove_child(self, component) -> None:
        try:
            self.children.remove(component)
        except ValueError:
            pass

    def clear(self) -> None:
        self.children = []

    def set_children(self, children: list) -> None:
        """Replace the children in one step.

        Correctness comes from the UI state lock (mutation and the frame's
        tree walk both hold it, so a rebuild can never overlap a frame).
        The single assignment remains as hygiene: a rebuild is one
        publication instead of a clear-then-append window, which keeps any
        off-contract reader (a test, a debug probe) from seeing a
        half-populated container.
        """
        self.children = list(children)

    def invalidate(self) -> None:
        for child in self.children:
            invalidate = getattr(child, "invalidate", None)
            if invalidate is not None:
                invalidate()

    def handle_mouse(self, event: TuiMouseEvent) -> TuiMouseDispatchResult | None:
        if event.y < 0 or event.y >= event.height:
            return None
        child_lines = self._child_lines
        layout = (
            child_lines
            if child_lines is not None and child_lines.width == event.width
            else render_child_lines(self.children, event.width, None)
        )
        result = dispatch_mouse_to_child_lines(layout, event)
        if result is not None and result.focus and getattr(self, "handle_input", None) is not None:
            return replace(result, focus_target=self)
        return result

    def render(self, width: int) -> Sequence[str]:
        return _render_container_unjoined(self, width).join_lines()


# The `render()` plain containers have; compared by identity, so a later patch of `Container.render`
# counts as a `render()` of their own.
_container_render = Container.render


# Ends every text line written to the terminal, so styles and hyperlinks never carry into the next line.
SEGMENT_RESET = "\x1b[0m\x1b]8;;\x07"


def composite_tui_line(base_line: str, overlay_line: str, start_col: int, overlay_width: int, total_width: int) -> str:
    """Composite overlay content into a terminal line at a fixed column."""
    if is_image_line(base_line):
        return base_line

    # Single pass through base_line extracts both before and after segments
    after_start = start_col + overlay_width
    base = extract_segments(base_line, start_col, after_start, total_width - after_start, True)

    # Extract overlay with width tracking (strict=True to exclude wide chars at boundary)
    overlay_text, overlay_actual_width = slice_with_width(overlay_line, 0, overlay_width, True)

    # Pad segments to target widths
    before_pad = max(0, start_col - base["beforeWidth"])
    overlay_pad = max(0, overlay_width - overlay_actual_width)
    actual_before_width = max(start_col, base["beforeWidth"])
    actual_overlay_width = max(overlay_width, overlay_actual_width)
    after_target = max(0, total_width - actual_before_width - actual_overlay_width)
    after_pad = max(0, after_target - base["afterWidth"])

    # Compose result
    r = SEGMENT_RESET
    result = (
        base["before"] + " " * before_pad + r + overlay_text + " " * overlay_pad + r + base["after"] + " " * after_pad
    )

    # CRITICAL: Always verify and truncate to terminal width.
    # This is the final safeguard against width overflow which would crash the TUI.
    # Width tracking can drift from actual visible width due to:
    # - Complex ANSI/OSC sequences (hyperlinks, colors)
    # - Wide characters at segment boundaries
    # - Edge cases in segment extraction
    result_width = visible_width(result)
    if result_width <= total_width:
        return result
    # Truncate with strict=True to ensure we don't exceed total_width
    return slice_by_column(result, 0, total_width, True)


def _hide_images_under_overlay(lines: list[str], overlay: dict, viewport_start: int) -> None:
    """Drop image placements that intersect an overlay rectangle (`row` is viewport-relative).

    Terminals draw images above text, so an overlay cannot paint over them. The renderers delete a
    placement once its line changes and draw it again when the overlay no longer covers it.
    Images beside the overlay stay; on the row holding such an image's sequence the overlay is not
    drawn, because `composite_tui_line` passes image lines through.

    `overlay` is pi's OverlayBounds, {"row", "col", "width", "height"}; `lines` is the frame's own copy.
    """
    if overlay["height"] == 0:
        return
    # Kitty images extend downward, so an image line above the viewport can still reach into it.
    for index in range(max(0, viewport_start - get_max_kitty_image_rows()), len(lines)):
        line = lines[index]
        extent = get_image_line_extent(line)
        if not extent:
            continue
        first_row = index + extent["firstRow"] - viewport_start
        last_row = index + extent["lastRow"] - viewport_start
        if (
            first_row < overlay["row"] + overlay["height"]
            and last_row >= overlay["row"]
            and extent["startCol"] < overlay["col"] + overlay["width"]
            and extent["endCol"] > overlay["col"]
        ):
            lines[index] = strip_image_sequences(line)


# pi brands the viewport renderer with `Symbol.for(...)`; the Python stand-in
# is an attribute name nothing else would define. A ViewportTUI also has
# `set_layout_root(component | None)`.
VIEWPORT_TUI = "__pidrei_tui_viewport__"


def call_sync(fn):
    """Call ``fn`` and return its result, refusing an awaitable one with
    ``TypeError`` (the coroutine is closed, not left unawaited).

    What runs under the UI state lock must not await (spec/ui-island.md,
    "`ctx.ui`"): ``apply`` and the extension UI contexts call through here. This
    enforces synchronous-only; it is not a ``T | Awaitable[T]`` union.
    """
    # An `async def` only builds its coroutine here: nothing runs.
    result = fn()
    if inspect.isawaitable(result):
        close = getattr(result, "close", None)
        if close is not None:
            close()
        raise TypeError("expected a synchronous function: nothing can be awaited under the UI state lock")
    return result


def is_viewport_tui(tui) -> bool:
    return getattr(tui, VIEWPORT_TUI, False) is True


def _without(listeners: tuple, listener) -> tuple:
    return tuple(registered for registered in listeners if registered != listener)


# TuiMode: "regular" (main screen) | "fullscreen" (alternate screen).

# pi streams renders through a BoundedTerminalWriter so a full render never
# forms one string large enough to exceed V8's limit; the island's frame
# pipeline still assembles whole frames (Python strings have no such cap),
# and the observable contract — no single terminal write above this size —
# is enforced at the write seam instead. pi also avoids splitting UTF-16
# surrogate pairs; Python slices on codepoints, so no guard is needed.
MAX_RENDER_WRITE_CHARS = 1024 * 1024


#: An `ImageConversions` entry whose conversion is still running.
IMAGE_CONVERSION_PENDING: Any = object()


class ImageConversions:
    """How `Image` converts non-PNG data for Kitty-protocol terminals, which
    accept PNG only: the converter and the converted images, owned by a TUI.

    pidrei-only: pi has one module-level transcoder and cache
    (`setImageTranscoder`). The converter is async, `await convert(base64_data,
    mime_type)` returning base64 PNG data or None, since images are converted
    off the render path. The cache holds `MAX_ENTRIES` results keyed by source
    data, least recently used first: PNG data, None for a failed conversion,
    or `IMAGE_CONVERSION_PENDING`. Read and written under the UI state lock
    only; it takes no lock of its own."""

    MAX_ENTRIES = 32

    __slots__ = ("_cache", "converter")

    def __init__(self) -> None:
        self.converter: Any = None
        self._cache: dict[str, Any] = {}

    def set_converter(self, convert: Any) -> None:
        """Replace the converter. Results of the previous one are dropped."""
        self.converter = convert
        self._cache.clear()

    def lookup(self, source: str, default: Any = None) -> Any:
        """The entry for `source`, marked as most recently used, or `default`."""
        if source not in self._cache:
            return default
        value = self._cache.pop(source)
        self._cache[source] = value
        return value

    def store(self, source: str, value: Any) -> None:
        self._cache.pop(source, None)
        self._cache[source] = value
        if len(self._cache) > self.MAX_ENTRIES:
            del self._cache[next(iter(self._cache))]


class _RenderRequest:
    """The render loop's request message (see the module docstring)."""

    __slots__ = ("content", "force")

    def __init__(self) -> None:
        self.force = False
        # pi's `contentChanged`: whether a request since the last frame may
        # have changed component output. Only `_request_view_render()` leaves
        # it False, so a renderer may reuse the previous frame's output.
        self.content = False


class TuiBase(Container, ABC):
    """Renderer-independent half of the TUI: focus, overlays, input, queries.

    Subclasses own the frame: they implement ``_compose_frame`` and
    ``_write_frame`` and may hook the
    terminal lifecycle through ``_before_terminal_start`` / ``_after_terminal_start``
    / ``_before_terminal_stop`` / ``_after_terminal_stop`` and reset their
    differential state in ``_reset_render_state``.
    """

    def __init__(self, terminal, show_hardware_cursor: bool | None = None, log_directory: str | None = None) -> None:
        super().__init__()
        self.terminal = terminal
        # Directory for debug/crash logs. When None, debug logging is disabled
        # and crash dumps fall back to the OS temp directory.
        self._log_directory = log_directory
        self._focused_component = None
        # Listener registries: (un)registered from any task (extensions, the
        # theme controller), iterated by input routing and the terminal-event
        # loop. Copy-on-write tuples under
        # the guard, so a reader's reference never changes under it.
        self._listeners_guard = threading.Lock()
        self._input_listeners: tuple = ()

        # Global callback for debug key (Shift+Ctrl+D). Called before input is
        # forwarded to the focused component.
        self.on_debug = None
        # The handler an external SIGTSTP runs while this TUI owns the
        # terminal (`suspend_signal`), and whether it does: from start() until
        # stop(). Unlike `_stopped`, False before the first start(). Both
        # under the state lock.
        self._suspend_signal_handler = None
        self._owns_terminal = False
        # Spawned work the current input item must finish before the next
        # item is handled (`finish_before_next_input`). Only the input
        # consumer touches it. `_routing` is True while an item is routed
        # (read and written under the state lock only): registering from
        # anywhere else is refused.
        self._input_completions: list = []
        self._routing = False

        # Render scheduling (see the module docstring). `_render_active` is a
        # plain flag set by `start()`/`stop()` and read anywhere to drop
        # requests early; the request channel's sender and the render loop
        # exist while started. `_render_request` is the object requesters
        # send; the render loop replaces it on each receive.
        self._render_active = False
        self._render_requests = None
        self._render_loop_task = None
        self._render_request = _RenderRequest()
        self._line_reset_memo: dict[str, str] = {}
        # Frame pipeline (see the module docstring): the sender side of the
        # one-slot channel while the writer task runs, else None.
        self._frame_writer_task = None
        self._frames: Any = None
        self._frame_parts: list[str] = []
        # I/O a frame needs (debug and crash logs), run once the UI state
        # lock is released: see `_defer_frame_io`.
        self._frame_io: list = []
        self._frame_writer_error: BaseException | None = None
        # Async callback invoked when a frame raises; see `_render_loop`.
        self._render_error_handler = None
        # The UI state lock (spec/ui-island.md, "The guards"): a reentrant thread
        # lock with the terminal's lifetime, shared by every TUI on that
        # terminal; a terminal without one (tests) gets the TUI's own. It is
        # held for synchronous sections only — nothing awaits under it.
        terminal_state_lock = getattr(terminal, "state_lock", None)
        self.state_lock: threading.RLock = terminal_state_lock if terminal_state_lock is not None else threading.RLock()
        # One frame at a time: guards the render-private state (previous
        # frame, diff bookkeeping, hardware cursor, the frame writer).
        self._render_lock = sync.Lock()
        self._show_hardware_cursor = False
        # Clear empty rows when content shrinks (default: off)
        self._clear_on_shrink = False
        # How `Image` converts non-PNG images for Kitty; carried to the next
        # renderer on a mode switch.
        self.image_conversions = ImageConversions()
        self._full_redraw_count = 0
        self._stopped = False
        self._query_lock = threading.Lock()
        # Color queries waiting for their DA1 reply, oldest first. Terminals
        # answer in order, so color replies belong to the oldest one. Queries
        # stay here after a timeout to collect late replies.
        self._pending_terminal_color_queries: list[_PendingTerminalColorQuery] = []
        self._color_scheme_listeners: tuple = ()  # under `_listeners_guard`
        self._terminal_colors_listeners: tuple = ()  # under `_listeners_guard`
        self._color_scheme_notifications_enabled = False
        # Terminal events (colour and colour-scheme reports) from the input
        # reader and the colour queries to their own loop, off the key path
        # (spec/ui-island.md, "Input"): the sender while the TUI is started
        # (swapped under `_query_lock`), and the loop's task.
        self._terminal_events = None
        self._terminal_event_task = None

        # Overlay stack for modal components rendered on top of base content
        self._focus_order_counter = 0
        self._overlay_stack: list[_OverlayStackEntry] = []
        self._overlay_focus_restore: dict = {"status": "inactive"}
        # Where the last frame composited each visible overlay:
        # {"entry", "row", "col", "width", "height"} records.
        self._rendered_overlay_layouts: list[dict] = []

        if show_hardware_cursor is not None:
            self._show_hardware_cursor = show_hardware_cursor

    # ------------------------------------------------------------------
    # Renderer hooks
    # ------------------------------------------------------------------

    @abstractmethod
    def _compose_frame(self, content_changed: bool) -> Any:
        """The frame's first half, under the UI state lock (and the render
        lock): walk the tree, which reads live component state, and publish
        what input reads back from render. Returns what `_write_frame` needs,
        or None when there is nothing to draw. Never awaits: I/O the frame
        needs goes through `_defer_frame_io`. `content_changed` is False only
        for a frame every request of which was a view request: a renderer may
        then reuse the previous frame's component output."""

    @abstractmethod
    def _write_frame(self, frame) -> None:
        """The frame's second half, under the render lock only: diff against
        the previous frame and `_emit` the output. Reads no live component
        state (`_compose_frame` captured it)."""

    def _reset_render_state(self) -> None:
        """Drop the differential state so the next frame repaints everything.
        Called under both locks: a renderer may also drop state input reads."""

    async def _before_terminal_start(self) -> None: ...

    async def _after_terminal_start(self) -> None: ...

    async def _before_terminal_stop(self, options: dict) -> None: ...

    async def _after_terminal_stop(self, options: dict) -> None: ...

    @property
    def has_overlay_entries(self) -> bool:
        return bool(self._overlay_stack)

    @property
    def full_redraws(self) -> int:
        return self._full_redraw_count

    def get_show_hardware_cursor(self) -> bool:
        return self._show_hardware_cursor

    def set_show_hardware_cursor(self, enabled: bool) -> None:
        with self.state_lock:
            if self._show_hardware_cursor == enabled:
                return
            self._show_hardware_cursor = enabled
        # pi hides the cursor right here. Every frame ends by emitting the
        # cursor state (`_position_hardware_cursor` / the alt-screen frame
        # tail), so rendering stays the only path writing terminal
        # bytes; the requested render applies the change.
        self.request_render()

    def get_clear_on_shrink(self) -> bool:
        return self._clear_on_shrink

    def set_render_error_handler(self, handler) -> None:
        """Install the async callback that receives the UI's uncaught errors:
        a frame that raises, and whatever `report_error` is handed.

        Without one, a frame's exception ends the render loop and resurfaces
        from `stop()`, and `report_error` re-raises, so owners should install
        one.
        """
        self._render_error_handler = handler

    def apply(self, fn):
        """Run the synchronous ``fn`` under the UI state lock, as one whole
        change, and return its result: the way to change UI state from a
        timer or spawned work. Callable from anywhere, input handling
        included (the lock is reentrant).

        Nothing may be awaited under the lock, so a coroutine function, or
        a callable returning an awaitable, is refused with ``TypeError``.
        """
        with self.state_lock:
            return call_sync(fn)

    def report_error(self, error: BaseException) -> None:
        """Hand an error that nothing up the stack can take to the installed
        handler (interactive mode's crash handler), on a task of its own:
        the input consumer's item, the output pump's write, a terminal event,
        a component's spawned work (spec/ui-island.md, "Errors"). With no handler
        installed it is re-raised to the caller."""
        handler = self._render_error_handler
        if handler is None:
            raise error
        tonio.spawn.without_tracking(handler(error))

    def set_clear_on_shrink(self, enabled: bool) -> None:
        """Set whether to trigger full re-render when content shrinks.

        When enabled, empty rows are cleared when content shrinks. When
        disabled, empty rows remain (reduces redraws on slower terminals).
        """
        with self.state_lock:
            self._clear_on_shrink = enabled

    def set_image_converter(self, convert: Any) -> None:
        """Set the async converter `Image` uses for non-PNG images on Kitty-protocol
        terminals (`await convert(base64_data, mime_type)` -> base64 PNG data or
        None). Without one, such images render as text fallbacks."""
        with self.state_lock:
            self.image_conversions.set_converter(convert)

    def set_image_conversions(self, conversions: ImageConversions) -> None:
        """Take over another TUI's converter and converted images (a renderer switch)."""
        with self.state_lock:
            self.image_conversions = conversions

    # ------------------------------------------------------------------
    # Focus and overlay focus-restore machinery
    # ------------------------------------------------------------------

    def get_focused_component(self):
        return self._focused_component

    def set_focus(self, component) -> None:
        self._set_focus_internal(component, overlay_focus_restore="clear")

    def _set_focus_internal(self, component, *, overlay_focus_restore: str) -> None:
        previous_focus = self._focused_component
        next_focus = component
        previous_focused_overlay = None
        if previous_focus is not None:
            previous_focused_overlay = next(
                (
                    entry
                    for entry in self._overlay_stack
                    if entry.component is previous_focus and self._is_overlay_visible(entry)
                ),
                None,
            )
        next_focus_is_overlay = (
            any(entry.component is next_focus for entry in self._overlay_stack) if next_focus is not None else False
        )
        restore_state = self._get_visible_overlay_focus_restore()
        if next_focus is not None and not next_focus_is_overlay:
            if restore_state["status"] == "blocked" and restore_state["blockedBy"] is previous_focus:
                if restore_state["resume"]["status"] == "focus-target" or not self._is_component_mounted(
                    restore_state["blockedBy"]
                ):
                    next_focus = self._resolve_blocked_overlay_focus_resume(restore_state)
                else:
                    self._overlay_focus_restore = {
                        "status": "blocked",
                        "overlay": restore_state["overlay"],
                        "blockedBy": next_focus,
                        "resume": restore_state["resume"],
                    }
            elif (
                previous_focused_overlay is not None
                and restore_state["status"] != "inactive"
                and restore_state["overlay"] is previous_focused_overlay
                and not self._is_overlay_focus_ancestor(previous_focused_overlay, next_focus)
            ):
                self._overlay_focus_restore = {
                    "status": "blocked",
                    "overlay": previous_focused_overlay,
                    "blockedBy": next_focus,
                    "resume": {"status": "restore-overlay"},
                }
        elif next_focus is None:
            if restore_state["status"] == "blocked" and restore_state["blockedBy"] is previous_focus:
                next_focus = self._resolve_blocked_overlay_focus_resume(restore_state)
            elif overlay_focus_restore == "clear":
                self._clear_overlay_focus_restore()

        if is_focusable(self._focused_component):
            self._focused_component.focused = False

        self._focused_component = next_focus

        if is_focusable(next_focus):
            next_focus.focused = True

        focused_overlay = None
        if next_focus is not None:
            focused_overlay = next(
                (
                    entry
                    for entry in self._overlay_stack
                    if entry.component is next_focus and self._is_overlay_visible(entry)
                ),
                None,
            )
        if focused_overlay is not None:
            self._overlay_focus_restore = {"status": "eligible", "overlay": focused_overlay}

        # Focused components draw a cursor, so a focus change must not reuse earlier output.
        # pi only marks content changed (first thing in the method); a bare mark could be lost
        # at the render loop's request swap, since nothing would deliver it, so this requests a
        # frame, after the change as every request is.
        self.request_render()

    def _clear_overlay_focus_restore(self) -> None:
        self._overlay_focus_restore = {"status": "inactive"}

    def _clear_overlay_focus_restore_for(self, overlay: _OverlayStackEntry) -> None:
        if self._overlay_focus_restore["status"] != "inactive" and self._overlay_focus_restore["overlay"] is overlay:
            self._clear_overlay_focus_restore()

    def _resolve_blocked_overlay_focus_resume(self, restore_state: dict):
        if restore_state["resume"]["status"] == "restore-overlay":
            return restore_state["overlay"].component
        self._clear_overlay_focus_restore()
        return restore_state["resume"]["target"]

    def _get_visible_overlay_focus_restore(self) -> dict:
        restore_state = self._overlay_focus_restore
        if restore_state["status"] == "inactive":
            return restore_state
        if restore_state["overlay"] not in self._overlay_stack or not self._is_overlay_visible(
            restore_state["overlay"]
        ):
            return {"status": "inactive"}
        return restore_state

    def _is_overlay_focus_ancestor(self, entry: _OverlayStackEntry, component) -> bool:
        visited: list = []
        current = entry.pre_focus
        while current is not None and all(current is not seen for seen in visited):
            visited.append(current)
            if current is component:
                return True
            owner = next((overlay for overlay in self._overlay_stack if overlay.component is current), None)
            current = owner.pre_focus if owner is not None else None
        return False

    def _retarget_overlay_pre_focus(self, removed: _OverlayStackEntry) -> None:
        for overlay in self._overlay_stack:
            if overlay is not removed and overlay.pre_focus is removed.component:
                overlay.pre_focus = removed.pre_focus

    def _get_mounted_roots(self) -> list:
        return self.children

    def _is_component_mounted(self, component) -> bool:
        return any(self._contains_component(child, component) for child in self._get_mounted_roots())

    def _contains_component(self, root, target) -> bool:
        if root is target:
            return True
        if not isinstance(root, Container):
            return False
        return any(self._contains_component(child, target) for child in root.children)

    # ------------------------------------------------------------------
    # Overlays
    # ------------------------------------------------------------------

    def show_overlay(self, component, options: dict | None = None) -> OverlayHandle:
        """Show an overlay component with configurable positioning and sizing.

        Options record (camelCase like pi's OverlayOptions): width, minWidth,
        maxHeight, anchor, offsetX, offsetY, row, col, margin, visible,
        nonCapturing.
        """
        self._focus_order_counter += 1
        entry = _OverlayStackEntry(component, options, self._focused_component, self._focus_order_counter)
        self._overlay_stack.append(entry)
        # Only focus if overlay is actually visible
        if not entry.options.get("nonCapturing") and self._is_overlay_visible(entry):
            self.set_focus(component)
        # No direct `hide_cursor()` here or in the hide paths below:
        # rendering emits the cursor state with every frame (see
        # `set_show_hardware_cursor`).
        self.request_render()

        def hide() -> None:
            if entry in self._overlay_stack:
                self._clear_overlay_focus_restore_for(entry)
                self._retarget_overlay_pre_focus(entry)
                self._overlay_stack.remove(entry)
                # Restore focus if this overlay had focus
                if self._focused_component is component:
                    top_visible = self._get_topmost_visible_overlay()
                    self.set_focus(top_visible.component if top_visible is not None else entry.pre_focus)
                self.request_render()

        def set_hidden(hidden: bool) -> None:
            if entry.hidden == hidden:
                return
            entry.hidden = hidden
            # Update focus when hiding/showing
            if hidden:
                self._clear_overlay_focus_restore_for(entry)
                # If this overlay had focus, move focus to next visible or pre_focus
                if self._focused_component is component:
                    top_visible = self._get_topmost_visible_overlay()
                    self.set_focus(top_visible.component if top_visible is not None else entry.pre_focus)
            else:
                # Restore focus to this overlay when showing (if it's actually visible)
                if not entry.options.get("nonCapturing") and self._is_overlay_visible(entry):
                    self._focus_order_counter += 1
                    entry.focus_order = self._focus_order_counter
                    self.set_focus(component)
            self.request_render()

        def is_hidden() -> bool:
            return entry.hidden

        def focus() -> None:
            if entry not in self._overlay_stack or not self._is_overlay_visible(entry):
                return
            self._focus_order_counter += 1
            entry.focus_order = self._focus_order_counter
            self.set_focus(component)
            self.request_render()

        def unfocus(unfocus_options: dict | None = None) -> None:
            is_focused_now = self._focused_component is component
            restore_state = self._overlay_focus_restore
            has_pending_restore = restore_state["status"] != "inactive" and restore_state["overlay"] is entry
            if not is_focused_now and not has_pending_restore:
                return
            if (
                restore_state["status"] == "blocked"
                and restore_state["overlay"] is entry
                and self._focused_component is restore_state["blockedBy"]
            ):
                if unfocus_options is not None:
                    self._overlay_focus_restore = {
                        "status": "blocked",
                        "overlay": entry,
                        "blockedBy": restore_state["blockedBy"],
                        "resume": {"status": "focus-target", "target": unfocus_options["target"]},
                    }
                else:
                    self._clear_overlay_focus_restore()
                self.request_render()
                return
            self._clear_overlay_focus_restore_for(entry)
            if is_focused_now or unfocus_options is not None:
                top_visible = self._get_topmost_visible_overlay()
                fallback_target = (
                    top_visible.component if top_visible is not None and top_visible is not entry else entry.pre_focus
                )
                self.set_focus(unfocus_options["target"] if unfocus_options is not None else fallback_target)
            self.request_render()

        def is_focused() -> bool:
            return self._focused_component is component

        def get_bounds() -> dict | None:
            if entry not in self._overlay_stack or not self._is_overlay_visible(entry) or entry.bounds is None:
                return None
            return dict(entry.bounds)

        return OverlayHandle(
            hide=hide,
            set_hidden=set_hidden,
            is_hidden=is_hidden,
            focus=focus,
            unfocus=unfocus,
            is_focused=is_focused,
            get_bounds=get_bounds,
        )

    def hide_overlay(self) -> None:
        """Hide the topmost overlay and restore previous focus."""
        if not self._overlay_stack:
            return
        overlay = self._overlay_stack[-1]
        self._clear_overlay_focus_restore_for(overlay)
        self._retarget_overlay_pre_focus(overlay)
        self._overlay_stack.pop()
        if self._focused_component is overlay.component:
            # Find topmost visible overlay, or fall back to pre_focus
            top_visible = self._get_topmost_visible_overlay()
            self.set_focus(top_visible.component if top_visible is not None else overlay.pre_focus)
        self.request_render()

    def has_overlay(self) -> bool:
        """Check if there are any visible overlays."""
        return any(self._is_overlay_visible(entry) for entry in self._overlay_stack)

    def _is_overlay_focused(self) -> bool:
        """Check if the focused component is a visible overlay."""
        return any(
            entry.component is self._focused_component and self._is_overlay_visible(entry)
            for entry in self._overlay_stack
        )

    def _is_overlay_visible(self, entry: _OverlayStackEntry) -> bool:
        if entry.hidden:
            return False
        visible = entry.options.get("visible")
        if visible is not None:
            return visible(self.terminal.columns, self.terminal.rows)
        return True

    def _get_topmost_visible_overlay(self) -> _OverlayStackEntry | None:
        """Find the visual-frontmost visible capturing overlay, if any."""
        topmost: _OverlayStackEntry | None = None
        for overlay in self._overlay_stack:
            if overlay.options.get("nonCapturing") or not self._is_overlay_visible(overlay):
                continue
            if topmost is None or overlay.focus_order > topmost.focus_order:
                topmost = overlay
        return topmost

    def _resolve_mouse_focus_target(self, component):
        """Keep overlay containers as keyboard focus owners when a nested control is clicked."""
        for overlay in reversed(self._overlay_stack):
            if self._is_overlay_visible(overlay) and self._contains_component(overlay.component, component):
                return overlay.component
        return component

    def _dispatch_mouse_to_overlay(self, event: TuiMouseEvent) -> tuple[bool, TuiMouseDispatchResult | None]:
        """Dispatch to the visually topmost overlay under the pointer: (hit, result)."""
        for layout in reversed(self._rendered_overlay_layouts):
            if (
                event.screen_x < layout["col"]
                or event.screen_x >= layout["col"] + layout["width"]
                or event.screen_y < layout["row"]
                or event.screen_y >= layout["row"] + layout["height"]
            ):
                continue
            result = dispatch_mouse_event(
                layout["entry"].component,
                replace(
                    event,
                    x=event.screen_x - layout["col"],
                    y=event.screen_y - layout["row"],
                    width=layout["width"],
                    height=layout["height"],
                ),
            )
            if result is None:
                return True, None
            return True, replace(result, focus_target=layout["entry"].component) if result.focus else result
        return False, None

    def _handle_pointer_input(self, data: str) -> bool:
        """Renderer hook for pointer input, run before the input listeners.

        pi handles the mouse inside the alternate screen's viewport input
        listener; here the pointer path is this hook instead. Returns True
        when the input was consumed.
        """
        return False

    def invalidate(self) -> None:
        for root in self._get_mounted_roots():
            root.invalidate()
        for overlay in self._overlay_stack:
            invalidate = getattr(overlay.component, "invalidate", None)
            if invalidate is not None:
                invalidate()

    # ------------------------------------------------------------------
    # Lifecycle and render scheduling
    # ------------------------------------------------------------------

    async def start(self) -> None:
        with self.state_lock:
            self._owns_terminal = True
        self._stopped = False
        # Armed before anything this session writes: the alternate-screen
        # entry comes before `terminal.start()`.
        self.terminal.arm()
        await self._before_terminal_start()
        on_input = self._handle_input
        if not isinstance(self.terminal, ProcessTerminal):
            # Only a ProcessTerminal runs an input consumer. Any other
            # terminal's caller awaits each item, so the error routing a
            # consumer does happens here.

            async def on_input(data: str) -> None:
                try:
                    await self._handle_input(data)
                except Exception as error:
                    self.report_error(error)

        sender, events = channel.unbounded()
        with self._query_lock:
            self._terminal_events = sender
        self._terminal_event_task = tonio.spawn(self._run_terminal_events(events))
        # Requests are dropped (`_render_active`) until the end of start.
        self._render_request = _RenderRequest()
        self._render_requests, requests = channel.channel(1)
        self._render_loop_task = tonio.spawn(self._render_loop(requests))
        try:
            await self.terminal.start(on_input, self.request_render, self._consume_terminal_reply, self.report_error)
            await self._after_terminal_start()
            self.terminal.hide_cursor()
            if self._color_scheme_notifications_enabled:
                await self.terminal.write("\x1b[?2031h")
            await self._query_cell_size()
            self._frames, receiver = channel.channel(1)
            self._frame_writer_error = None
            # Ended by the `None` sentinel `stop()` sends, and joined there.
            self._frame_writer_task = tonio.spawn(self._frame_writer(receiver))
        except BaseException:
            # A failed start leaves no terminal events or rendering running:
            # the loops end on their closed channels.
            self._close_terminal_events()
            self._terminal_event_task = None
            self._render_requests = self._render_loop_task = None
            requests.close()
            raise
        # Requests made earlier in start() were dropped by the
        # `_render_active` gate; this final request supersedes them all with
        # the first frame.
        self._render_active = True
        self.request_render()

    def close(self) -> Awaitable[None]:
        """App shutdown, once: ends what outlives stop/start, the terminal's
        output queue (putting out what it still holds) and input consumer."""
        return self.terminal.close()

    def finish_before_next_input(self, task) -> None:
        """Hold the next input item until ``task`` (a ``tonio.spawn()``
        handle) finishes.

        Input handlers are synchronous; a handler whose effect needs I/O
        (pi does that I/O synchronously) spawns it and registers the handle
        here, so the next key sees the effect. Awaiting the handle re-raises
        the task's error, which then takes the input error path.

        Only from input handling (``handle_input``/``handle_mouse`` and the
        callbacks they run): from anywhere else the handle would be awaited
        by an unrelated item, or never, so that raises ``RuntimeError``.
        """
        # Routing holds the (reentrant) lock, so a call from inside it
        # re-enters and sees the flag; any other caller waits for the item
        # to be routed and sees it cleared.
        with self.state_lock:
            if not self._routing:
                raise RuntimeError("finish_before_next_input() called outside input handling")
            self._input_completions.append(task)

    async def _finish_input_completions(self) -> None:
        completions, self._input_completions = self._input_completions, []
        error = None
        for completion in completions:
            try:
                await completion
            except Exception as exc:
                if error is None:
                    error = exc
        if error is None:
            return
        # A spawn handle raises the task's error inside a
        # `SpawnExceptionGroup`; the error handler gets the task's own error,
        # with the group as its cause.
        leaf = error
        while isinstance(leaf, BaseExceptionGroup) and leaf.exceptions:
            leaf = leaf.exceptions[0]
        if leaf is error:
            raise error
        raise leaf from error

    def add_input_listener(self, listener):
        with self._listeners_guard:
            if listener not in self._input_listeners:
                self._input_listeners = (*self._input_listeners, listener)

        def unsubscribe() -> None:
            self.remove_input_listener(listener)

        return unsubscribe

    def remove_input_listener(self, listener) -> None:
        with self._listeners_guard:
            self._input_listeners = _without(self._input_listeners, listener)

    def on_terminal_colors(self, listener):
        """Register an async ``listener(colors)`` for the TerminalColors
        reports of `query_terminal_colors`, in arrival order. Returns the
        unsubscribe function."""
        with self._listeners_guard:
            if listener not in self._terminal_colors_listeners:
                self._terminal_colors_listeners = (*self._terminal_colors_listeners, listener)

        def unsubscribe() -> None:
            with self._listeners_guard:
                self._terminal_colors_listeners = _without(self._terminal_colors_listeners, listener)

        return unsubscribe

    def on_terminal_color_scheme_change(self, listener):
        with self._listeners_guard:
            if listener not in self._color_scheme_listeners:
                self._color_scheme_listeners = (*self._color_scheme_listeners, listener)

        def unsubscribe() -> None:
            with self._listeners_guard:
                self._color_scheme_listeners = _without(self._color_scheme_listeners, listener)

        return unsubscribe

    async def set_terminal_color_scheme_notifications(self, enabled: bool) -> None:
        if self._color_scheme_notifications_enabled == enabled:
            return
        self._color_scheme_notifications_enabled = enabled
        if not self._stopped:
            await self.terminal.write("\x1b[?2031h" if enabled else "\x1b[?2031l")

    async def _query_cell_size(self) -> None:
        # Only query if terminal supports images (cell size is only used for image rendering)
        if not get_capabilities()["images"]:
            return
        # Query terminal for cell size in pixels: CSI 16 t
        # Response format: CSI 6 ; height ; width t
        await self.terminal.write("\x1b[16t")

    async def stop(self, options: dict | None = None) -> None:
        """``options`` mirrors pi's ``TuiStopOptions`` (``{"preserveScreen"?}``).

        ``preserveScreen`` leaves the renderer's output on the terminal for
        another TUI taking the same terminal over (the runtime UI-mode switch).

        Never waits on input handling (spec/ui-island.md, "Stopping the UI
        from inside a key"), so a key's
        completion may stop the UI, as pi's key handlers do in place.
        """
        options = options or {}
        self._stopped = True
        self._render_active = False

        # Later requests are dropped; the render loop finishes the frame it
        # is on, if any, and ends, so nothing sends into a drained pipeline.
        requests, self._render_requests = self._render_requests, None
        if requests is not None:
            requests.close()
        if self._render_loop_task is not None:
            task, self._render_loop_task = self._render_loop_task, None
            await task
        # The render lock: the writer and the diff state the exit sequence
        # reads are render-private.
        async with self._render_lock:
            if self._frame_writer_task is not None:
                # After the barrier: what rendering handed over still goes out,
                # then the writer stops and everything below writes in order
                # behind it.
                frames, self._frames = self._frames, None
                await frames.send(None)
                await self._frame_writer_task
                self._frame_writer_task = None
            if self._color_scheme_notifications_enabled:
                await self.terminal.write("\x1b[?2031l")
            await self._before_terminal_stop(options)
        self.terminal.show_cursor()
        await self.terminal.stop()
        # The reader is gone: no more terminal events. The loop hands out
        # what is queued, and a listener being notified finishes first.
        self._close_terminal_events()
        if self._terminal_event_task is not None:
            task, self._terminal_event_task = self._terminal_event_task, None
            await task
        async with self._render_lock:
            await self._after_terminal_stop(options)
        # Released after the last thing this session writes: the
        # alternate-screen exit comes after `terminal.stop()`.
        await self.terminal.release()
        # Last, so a SIGTSTP during the restore above is dropped by
        # `suspend_signal()` instead of stopping the process with the
        # terminal half restored.
        with self.state_lock:
            self._owns_terminal = False

    def set_suspend_signal_handler(self, handler) -> None:
        """Sets the handler called on SIGTSTP while this TUI owns the terminal
        (from start() until stop()), or clears it with None. After stop(), a
        child that owns the terminal is suspended normally.

        The handler is synchronous and runs as an input item, under the UI
        state lock (see `suspend_signal`)."""
        with self.state_lock:
            self._suspend_signal_handler = handler

    def suspend_signal(self) -> bool:
        """An external SIGTSTP reached the process (pidrei-only: pi's TUI
        listens for the signal itself; here the host's signal handler calls
        this). While this TUI owns the terminal and has a handler, the
        suspend is queued as an input item, in order with the keys around
        it, and this returns True; otherwise it returns False, and the
        caller applies the signal's default action.

        A signal that arrives while `start()` or `stop()` runs is dropped
        (it returns True and queues nothing): its `stop()` would overlap
        the rest of that start or stop."""
        with self.state_lock:
            if not self._owns_terminal or self._suspend_signal_handler is None:
                return False
            # True from the end of `start()` to the beginning of `stop()`.
            if self._render_active:
                self.terminal.queue_suspend()
            return True

    async def render_now(self, force: bool = False) -> None:
        """Render one frame on the caller, bypassing the render loop, and
        wait until it is on the wire. The render lock orders it
        with the loop's frames (the UI-mode switch renders a stopped regular
        screen this way)."""
        async with self._render_lock:
            if force:
                self._reset_for_full_redraw()
            # Composed directly, so always rendered in full.
            await self._render_frame(True)
            await self._flush_frames()

    def _reset_for_full_redraw(self) -> None:
        with self.state_lock:
            self._reset_render_state()

    async def _render_frame(self, content_changed: bool) -> None:
        """One frame, under the render lock: walk the tree under the UI state
        lock, then — released — diff it, run its I/O and hand the bytes over.
        `content_changed` goes to `_compose_frame`."""
        try:
            with self.state_lock:
                frame = self._compose_frame(content_changed)
            if frame is not None:
                self._write_frame(frame)
        except Exception:
            self._frame_parts = []  # a torn frame is never written
            await self._run_frame_io()  # the crash log lands before the error propagates
            raise
        await self._run_frame_io()
        await self._send_frame()

    def _defer_frame_io(self, io) -> None:
        """Queue I/O the frame being computed needs (`io` returns an
        awaitable). It runs after the UI state lock is released, in order,
        before the frame goes out — or before the frame's error propagates."""
        self._frame_io.append(io)

    async def _run_frame_io(self) -> None:
        pending, self._frame_io = self._frame_io, []
        for io in pending:
            await io()

    def _emit(self, data: str) -> None:
        """Add to the frame being rendered; it goes out as one write when `_write_frame` returns."""
        self._frame_parts.append(data)

    async def _send_frame(self) -> None:
        """Hand the finished frame to the writer; wait only while it is a frame behind."""
        parts = self._frame_parts
        if not parts:
            return
        self._frame_parts = []
        data = "".join(parts)
        frames = self._frames
        if frames is None:
            await self._write_bounded(data)
            return
        await frames.send(data)
        if self._frame_writer_error is not None:
            raise self._frame_writer_error

    async def _write_bounded(self, data: str) -> None:
        """Write frame data in chunks no larger than MAX_RENDER_WRITE_CHARS."""
        for offset in range(0, len(data), MAX_RENDER_WRITE_CHARS):
            await self.terminal.write(data[offset : offset + MAX_RENDER_WRITE_CHARS])

    async def _flush_frames(self) -> None:
        """Return once every frame handed over so far is on the wire."""
        frames = self._frames
        if frames is None:
            return
        done = tonio.Event()
        await frames.send(done)
        await done.wait(None)
        if self._frame_writer_error is not None:
            raise self._frame_writer_error

    async def _frame_writer(self, receiver) -> None:
        while True:
            try:
                item = await receiver.receive()
            except BrokenPipeError:
                return  # sender closed: nothing more will be handed over
            if item is None:
                return
            if isinstance(item, tonio.Event):
                item.set()
                continue
            if self._frame_writer_error is not None:
                continue  # the terminal is gone; the loop learns on its next _emit
            try:
                await self._write_bounded(item)
            except Exception as error:
                # A dead writer would wedge the next render job on its send;
                # the stored error resurfaces there instead.
                self._frame_writer_error = error

    def request_render(self, force: bool = False) -> None:
        # Sync, callable from any task (a component's render included), and
        # touches no lock. pi calls resetRenderState() right here; the diff
        # state is the render loop's, so `force` travels in the request, and
        # so does pi's `contentChanged`.
        if not self._render_active:
            return
        request = self._render_request
        # Before the send, as `force`: if the channel is full, the pending
        # request is this same object, so both still land.
        request.content = True
        if force:
            request.force = True
        requests = self._render_requests
        if requests is not None:
            # Full: a pending request covers this one. Closed: stopping.
            requests.send_nowait(request)

    def _request_view_render(self) -> None:
        """Request a frame for a change that leaves component output unchanged,
        such as a scroll position. Sets nothing on the request: a frame whose
        requests were all view requests may reuse the previous frame's output."""
        if not self._render_active:
            return
        requests = self._render_requests
        if requests is not None:
            # Full: a pending request covers this one. Closed: stopping.
            requests.send_nowait(self._render_request)

    async def _render_loop(self, requests) -> None:
        """One frame per received request. Ends when `stop()` closes the
        channel, or after a frame raises (rendering is over; the error goes
        to the installed handler)."""
        while True:
            try:
                received = await requests.receive()
            except BrokenPipeError:
                return  # `stop()`
            # Later requests go in a fresh object; `force` and `content` are
            # read once, after. A requester that took this object just before
            # the swap either set its flag before this read, or sends the
            # object again and the next frame reads it. A request resending
            # an old object can only repeat a frame.
            # The flags come from the received object and from the pending
            # one being replaced. They are the same object, except when a
            # requester sent the received one again between the receive
            # above and the swap below: that resend then fills the channel,
            # a later requester's send of the pending object is dropped, and
            # its flag is only on the pending object.
            # Known limit: if a third requester sends the fresh object
            # between this swap and that resend, the resend is dropped (the
            # channel is full) and the flag is lost: a forced repaint is
            # drawn as a plain frame, a content change waits for the next
            # `request_render()`. It needs the requester preempted between
            # reading the pending object and setting its flag.
            pending, self._render_request = self._render_request, _RenderRequest()
            force = received.force or pending.force
            content = received.content or pending.content
            try:
                async with self._render_lock:
                    if force:
                        self._reset_for_full_redraw()
                    await self._render_frame(content)
            except Exception as error:
                # pi crashes the process on a render throw. Here rendering
                # stops and the error goes to the installed handler
                # (interactive mode's crash handler).
                self._render_active = False
                handler = self._render_error_handler
                if handler is None:
                    raise
                # Detached: the handler typically calls `stop()`, which
                # waits for this loop to end.
                tonio.spawn.without_tracking(handler(error))
                return

    # ------------------------------------------------------------------
    # Input handling
    # ------------------------------------------------------------------

    async def _handle_input(self, data: str) -> None:
        try:
            with self.state_lock:
                self._routing = True
                try:
                    self._route_input(data)
                finally:
                    self._routing = False
        finally:
            await self._finish_input_completions()

    def _consume_terminal_reply(self, data: str) -> bool:
        """The terminal's ``on_reply``: runs in its input reader, ahead of the
        input order (pi checks these first in `handleInput`). A query's
        answer settles the query even while input handling waits on the
        work that asked; colour and colour-scheme reports go to the
        terminal-event loop, since reacting to them can mean loading a
        theme."""
        if self._consume_terminal_color_response(data):
            return True
        scheme = parse_terminal_color_scheme_report(data)
        if not scheme:
            return False
        with self._query_lock:
            events = self._terminal_events
            if events is not None:
                events.send(("scheme", scheme, None))
        return True

    async def _run_terminal_events(self, receiver) -> None:
        while True:
            try:
                kind, payload, applied = await receiver.receive()
            except BrokenPipeError:
                return  # `stop()`
            try:
                if kind == "colors":
                    await self._notify_terminal_colors(payload)
                else:
                    await self._notify_terminal_color_scheme(payload)
            except Exception as error:
                self.report_error(error)
            if applied is not None:
                applied.set()

    def _close_terminal_events(self) -> None:
        """End the terminal-event loop: it hands out what is queued, then
        stops. A report sent later only settles its query's `applied`."""
        with self._query_lock:
            events, self._terminal_events = self._terminal_events, None
        if events is not None:
            events.close()

    def _send_terminal_colors(self, query: _PendingTerminalColorQuery, first: bool) -> None:
        """Send one report of ``query`` to the loop. Under `_query_lock`, so
        reports go out in the order the query transitions happened."""
        applied = query.applied if first else None
        events = self._terminal_events
        if events is None:
            # Stopped: nothing handles the report, but waiters must not hang.
            if applied is not None:
                applied.set()
            return
        events.send(("colors", query.result(), applied))

    def _route_input(self, data: str) -> None:
        """The input item's synchronous handling, under the UI state lock."""
        # Queued by `suspend_signal`: no focus is involved.
        if data is SUSPEND_SIGNAL:
            handler = self._suspend_signal_handler
            if handler is not None:
                handler()
            return

        if self._handle_pointer_input(data):
            return

        input_listeners = self._input_listeners
        if input_listeners:
            current = data
            for listener in input_listeners:
                result = listener(current)
                if result and result.get("consume"):
                    return
                if result and result.get("data") is not None:
                    current = result["data"]
            if len(current) == 0:
                return
            data = current

        # Consume terminal cell size responses without blocking unrelated input.
        if self._consume_cell_size_response(data):
            return

        # Global debug key handler (Shift+Ctrl+D)
        if matches_key(data, "shift+ctrl+d") and self.on_debug is not None:
            self.on_debug()
            return

        # If focused component is an overlay, verify it's still visible
        # (visibility can change due to terminal resize or visible() callback)
        focused_overlay = next(
            (entry for entry in self._overlay_stack if entry.component is self._focused_component), None
        )
        if focused_overlay is not None and not self._is_overlay_visible(focused_overlay):
            # Focused overlay is no longer visible, redirect to topmost visible overlay
            top_visible = self._get_topmost_visible_overlay()
            if top_visible is not None:
                self.set_focus(top_visible.component)
            else:
                self._set_focus_internal(focused_overlay.pre_focus, overlay_focus_restore="preserve")

        focus_is_overlay = any(entry.component is self._focused_component for entry in self._overlay_stack)
        if not focus_is_overlay:
            restore_state = self._get_visible_overlay_focus_restore()
            if restore_state["status"] == "eligible":
                self.set_focus(restore_state["overlay"].component)
            elif restore_state["status"] == "blocked" and restore_state["blockedBy"] is not self._focused_component:
                if restore_state["resume"]["status"] == "restore-overlay":
                    self.set_focus(restore_state["overlay"].component)
                else:
                    self._clear_overlay_focus_restore()
                    self.set_focus(restore_state["resume"]["target"])

        # Pass input to focused component (including Ctrl+C)
        # The focused component can decide how to handle Ctrl+C
        focused = self._focused_component
        handle = getattr(focused, "handle_input", None) if focused is not None else None
        if handle is not None:
            # Filter out key release events unless component opts in
            if is_key_release(data) and not getattr(focused, "wants_key_release", False):
                return
            handle(data)
            self.request_render()

    def _consume_terminal_color_response(self, data: str) -> bool:
        is_device_attributes = _DEVICE_ATTRIBUTES_RESPONSE_RE.match(data) is not None
        response = None if is_device_attributes else parse_osc_color_response(data)
        if not is_device_attributes and response is None:
            return False
        with self._query_lock:
            if not self._pending_terminal_color_queries:
                return False
            query = self._pending_terminal_color_queries[0]
            if is_device_attributes:
                self._pending_terminal_color_queries.pop(0)
                self._complete_terminal_color_query(query)
                return True

            target = response["target"]
            key = str(target)
            if query.complete or key in query.replied:
                return True
            query.replied.add(key)
            if target == "foreground":
                query.foreground = response["rgb"]
            elif target == "background":
                query.background = response["rgb"]
            elif target < _TERMINAL_PALETTE_SIZE:
                query.palette[target] = response["rgb"]
            if len(query.replied) == _TERMINAL_COLOR_REPLY_COUNT:
                self._complete_terminal_color_query(query)
        return True

    def _complete_terminal_color_query(self, query: _PendingTerminalColorQuery) -> None:
        """Under `_query_lock`: the first report, or a late one after the
        timeout; once only."""
        if query.complete:
            return
        query.complete = True
        self._send_terminal_colors(query, first=not query.timed_out)
        query.settled.set()

    async def _notify_terminal_colors(self, colors: dict) -> None:
        for listener in self._terminal_colors_listeners:
            await listener(colors)

    async def _notify_terminal_color_scheme(self, scheme: str) -> None:
        for listener in self._color_scheme_listeners:
            # Listeners are awaitable-returning (async-only policy): reacting
            # to a scheme change can mean loading a theme from disk.
            await listener(scheme)

    def _consume_cell_size_response(self, data: str) -> bool:
        # Response format: ESC [ 6 ; height ; width t
        match = _CELL_SIZE_RESPONSE_RE.match(data)
        if not match:
            return False

        height_px = int(match.group(1))
        width_px = int(match.group(2))
        if height_px <= 0 or width_px <= 0:
            return True

        set_cell_dimensions({"widthPx": width_px, "heightPx": height_px})
        # Invalidate all components so images re-render with correct dimensions.
        self.invalidate()
        self.request_render()
        return True

    # ------------------------------------------------------------------
    # Overlay layout and compositing
    # ------------------------------------------------------------------

    def _resolve_overlay_layout(self, options: dict, overlay_height: int, term_width: int, term_height: int) -> dict:
        """Resolve overlay layout from options: {"width", "row", "col", "maxHeight"}."""
        opt = options or {}

        # Parse margin (clamp to non-negative)
        raw_margin = opt.get("margin")
        if isinstance(raw_margin, (int, float)) and not isinstance(raw_margin, bool):
            margin = {"top": raw_margin, "right": raw_margin, "bottom": raw_margin, "left": raw_margin}
        else:
            margin = raw_margin or {}
        margin_top = max(0, margin.get("top") or 0)
        margin_right = max(0, margin.get("right") or 0)
        margin_bottom = max(0, margin.get("bottom") or 0)
        margin_left = max(0, margin.get("left") or 0)

        # Available space after margins
        avail_width = max(1, term_width - margin_left - margin_right)
        avail_height = max(1, term_height - margin_top - margin_bottom)

        # === Resolve width ===
        width = _parse_size_value(opt.get("width"), term_width)
        if width is None:
            width = min(80, avail_width)
        # Apply minWidth
        if opt.get("minWidth") is not None:
            width = max(width, opt["minWidth"])
        # Clamp to available space
        width = max(1, min(width, avail_width))

        # === Resolve maxHeight ===
        max_height = _parse_size_value(opt.get("maxHeight"), term_height)
        # Clamp to available space
        if max_height is not None:
            max_height = max(1, min(max_height, avail_height))

        # Effective overlay height (may be clamped by maxHeight)
        effective_height = min(overlay_height, max_height) if max_height is not None else overlay_height

        # === Resolve position ===
        if opt.get("row") is not None:
            if isinstance(opt["row"], str):
                # Percentage: 0% = top, 100% = bottom (overlay stays within bounds)
                match = _PERCENT_RE.match(opt["row"])
                if match:
                    max_row = max(0, avail_height - effective_height)
                    percent = float(match.group(1)) / 100
                    row = margin_top + int(max_row * percent)
                else:
                    # Invalid format, fall back to center
                    row = self._resolve_anchor_row("center", effective_height, avail_height, margin_top)
            else:
                # Absolute row position
                row = opt["row"]
        else:
            # Anchor-based (default: center)
            anchor = opt.get("anchor") or "center"
            row = self._resolve_anchor_row(anchor, effective_height, avail_height, margin_top)

        if opt.get("col") is not None:
            if isinstance(opt["col"], str):
                # Percentage: 0% = left, 100% = right (overlay stays within bounds)
                match = _PERCENT_RE.match(opt["col"])
                if match:
                    max_col = max(0, avail_width - width)
                    percent = float(match.group(1)) / 100
                    col = margin_left + int(max_col * percent)
                else:
                    # Invalid format, fall back to center
                    col = self._resolve_anchor_col("center", width, avail_width, margin_left)
            else:
                # Absolute column position
                col = opt["col"]
        else:
            # Anchor-based (default: center)
            anchor = opt.get("anchor") or "center"
            col = self._resolve_anchor_col(anchor, width, avail_width, margin_left)

        # Apply offsets
        if opt.get("offsetY") is not None:
            row += opt["offsetY"]
        if opt.get("offsetX") is not None:
            col += opt["offsetX"]

        # Clamp to terminal bounds (respecting margins)
        row = max(margin_top, min(row, term_height - margin_bottom - effective_height))
        col = max(margin_left, min(col, term_width - margin_right - width))

        return {"width": width, "row": row, "col": col, "maxHeight": max_height}

    def _resolve_anchor_row(self, anchor: str, height: int, avail_height: int, margin_top: int) -> int:
        if anchor in ("top-left", "top-center", "top-right"):
            return margin_top
        if anchor in ("bottom-left", "bottom-center", "bottom-right"):
            return margin_top + avail_height - height
        # left-center | center | right-center
        return margin_top + (avail_height - height) // 2

    def _resolve_anchor_col(self, anchor: str, width: int, avail_width: int, margin_left: int) -> int:
        if anchor in ("top-left", "left-center", "bottom-left"):
            return margin_left
        if anchor in ("top-right", "right-center", "bottom-right"):
            return margin_left + avail_width - width
        # top-center | center | bottom-center
        return margin_left + (avail_width - width) // 2

    def _composite_overlays(self, lines: list[str], term_width: int, term_height: int) -> list[str]:
        """Composite all overlays into content lines (sorted by focus_order, higher = on top)."""
        if not self._overlay_stack:
            self._rendered_overlay_layouts = []
            return lines
        result = list(lines)

        for entry in self._overlay_stack:
            entry.bounds = None

        # Pre-render all visible overlays and calculate positions
        rendered: list[dict] = []
        min_lines_needed = len(result)

        visible_entries = [entry for entry in self._overlay_stack if self._is_overlay_visible(entry)]
        visible_entries.sort(key=lambda entry: entry.focus_order)
        for entry in visible_entries:
            component = entry.component
            options = entry.options

            # Get layout with height=0 first to determine width and maxHeight
            # (width and maxHeight don't depend on overlay height)
            first_layout = self._resolve_overlay_layout(options, 0, term_width, term_height)
            width = first_layout["width"]
            max_height = first_layout["maxHeight"]

            # Render component at calculated width
            overlay_lines = self._resolve_fake_cursors(component.render(width))

            # Apply maxHeight if specified
            if max_height is not None and len(overlay_lines) > max_height:
                overlay_lines = overlay_lines[:max_height]

            # Get final row/col with actual overlay height
            layout = self._resolve_overlay_layout(options, len(overlay_lines), term_width, term_height)
            entry.bounds = {"row": layout["row"], "col": layout["col"], "width": width, "height": len(overlay_lines)}

            rendered.append(
                {"entry": entry, "overlayLines": overlay_lines, "row": layout["row"], "col": layout["col"], "w": width}
            )
            min_lines_needed = max(min_lines_needed, layout["row"] + len(overlay_lines))
        self._rendered_overlay_layouts = [
            {
                "entry": item["entry"],
                "row": item["row"],
                "col": item["col"],
                "width": item["w"],
                "height": len(item["overlayLines"]),
            }
            for item in rendered
        ]

        # Pad to at least terminal height so overlays have screen-relative positions.
        # Excludes max_lines_rendered: the historical high-water mark caused
        # self-reinforcing inflation that pushed content into scrollback on
        # terminal widen.
        working_height = max(len(result), term_height, min_lines_needed)

        # Extend result with empty lines if content is too short for overlay placement or working area
        while len(result) < working_height:
            result.append("")

        viewport_start = max(0, working_height - term_height)

        # Composite each overlay, back to front. Hiding images per overlay also hides images drawn by overlays below it.
        for item in rendered:
            overlay_lines = item["overlayLines"]
            row = item["row"]
            col = item["col"]
            w = item["w"]
            _hide_images_under_overlay(
                result, {"row": row, "col": col, "width": w, "height": len(overlay_lines)}, viewport_start
            )
            for i, overlay_line in enumerate(overlay_lines):
                idx = viewport_start + row + i
                if 0 <= idx < len(result):
                    # Defensive: truncate overlay line to declared width before compositing
                    # (components should already respect width, but this ensures it)
                    truncated_overlay_line = (
                        slice_by_column(overlay_line, 0, w, True) if visible_width(overlay_line) > w else overlay_line
                    )
                    result[idx] = self._composite_line_at(result[idx], truncated_overlay_line, col, w, term_width)

        return result

    def _apply_line_resets(self, lines: list[str]) -> list[str]:
        # Memoized across frames: a line the previous frame already
        # normalized (almost all of them — components cache their output)
        # is a dict hit on its cached hash instead of a regex pass. The memo
        # is rebuilt from this frame's lines, so it holds exactly one frame.
        reset = SEGMENT_RESET
        previous = self._line_reset_memo
        memo: dict[str, str] = {}
        for i, line in enumerate(lines):
            finished = previous.get(line)
            if finished is None:
                finished = line if is_image_line(line) else self._prepare_text_line(line) + reset
            memo[line] = finished
            lines[i] = finished
        self._line_reset_memo = memo
        return lines

    def _prepare_text_line(self, line: str) -> str:
        """Make a text line ready for the terminal, except for the SEGMENT_RESET that ends it: drop cursor
        markers and normalize it. Returns the same string when there is nothing to change."""
        # Cursor markers are internal render metadata and must never reach terminal output.
        return normalize_terminal_output(line.replace(CURSOR_MARKER, "") if CURSOR_MARKER in line else line)

    def _composite_line_at(
        self, base_line: str, overlay_line: str, start_col: int, overlay_width: int, total_width: int
    ) -> str:
        return composite_tui_line(base_line, overlay_line, start_col, overlay_width, total_width)

    def _extract_cursor_position(self, lines: list[str], height: int) -> dict | None:
        """Find and extract cursor position from rendered lines.

        Searches for CURSOR_MARKER, calculates its position, and strips it
        from the output. Only scans the bottom terminal-height lines (visible
        viewport). Returns ``{"row": int, "col": int}`` or None.
        """
        viewport_top = max(0, len(lines) - height)
        for row in range(len(lines) - 1, viewport_top - 1, -1):
            line = lines[row]
            marker_index = line.find(CURSOR_MARKER)
            if marker_index != -1:
                # Calculate visual column (width of text before marker)
                before_marker = line[:marker_index]
                col = visible_width(before_marker)

                # Strip all markers from the selected line. The first marker determines the
                # hardware cursor position; any others are stale internal sentinels.
                lines[row] = line.replace(CURSOR_MARKER, "")

                return {"row": row, "col": col}
        return None

    # ------------------------------------------------------------------
    # Terminal queries
    # ------------------------------------------------------------------

    def _resolve_fake_cursors(self, lines: Sequence[str]) -> list[str]:
        """Resolve fake cursor markers to reverse video. When the hardware cursor is shown, a fake cursor
        directly after CURSOR_MARKER is dropped because the terminal cursor is drawn there. Fake cursors
        of components without focus have no CURSOR_MARKER and stay visible.

        Reads `_show_hardware_cursor`: call it where the frame's state is pinned (under the state lock).
        """
        return [self._resolve_fake_cursor(line) for line in lines]

    def _resolve_fake_cursor(self, line: str) -> str:
        """Resolve the fake cursor markers of one line; see `_resolve_fake_cursors`."""
        if FAKE_CURSOR_START not in line:
            return line
        resolved = _FOCUSED_FAKE_CURSOR.sub(r"\1\2", line, count=1) if self._show_hardware_cursor else line
        return resolved.replace(FAKE_CURSOR_START, "\x1b[7m").replace(FAKE_CURSOR_END, "\x1b[27m")

    def query_terminal_colors(self, *, timeout_ms: float) -> tonio.Event:
        """Query the terminal's theme colors: the default foreground (OSC 10),
        the default background (OSC 11), and ANSI colors 0-15 (OSC 4),
        followed by a DA1 request that marks the end of the replies.

        The query reports a TerminalColors record to the `on_terminal_colors`
        listeners when the DA1 reply or all color replies arrive, or when the
        timeout (for terminals that do not answer DA1 either) expires; colors
        the terminal did not report are None, and the palette is only set when
        all 16 arrived. Replies completing the query after the timeout, e.g.
        over slow links, are reported once more. A query whose write fails
        reports no colors.

        Returns an event set once the listeners handled the first report.
        """
        query = _PendingTerminalColorQuery()
        with self._query_lock:
            self._pending_terminal_color_queries.append(query)
        tonio.spawn.without_tracking(self._run_terminal_color_query(query, timeout_ms))
        return query.applied

    async def _run_terminal_color_query(self, query: _PendingTerminalColorQuery, timeout_ms: float) -> None:
        """The burst write, then the timeout; the reader completes the query."""
        try:
            await self.terminal.write(_TERMINAL_COLOR_QUERY)
        except Exception:
            # pi treats a failed query like a terminal that does not report
            # colors: one empty report.
            with self._query_lock:
                if query in self._pending_terminal_color_queries:
                    self._pending_terminal_color_queries.remove(query)
                query.foreground = query.background = None
                query.palette = [None] * _TERMINAL_PALETTE_SIZE
                self._complete_terminal_color_query(query)
            return
        await query.settled.wait(timeout_ms / 1000)
        with self._query_lock:
            if query.complete or query.timed_out:
                return
            # Report the replies so far, and keep collecting late replies.
            query.timed_out = True
            self._send_terminal_colors(query, first=True)
            query.settled.set()


# pi's `TUI` is a structural interface both renderers implement; annotations
# that say `TUI` there say `TuiBase` here. Kept as a name so call sites read
# the same — it is not constructible (the renderers are).
TUI = TuiBase


__all__ = [  # noqa: RUF022
    "CURSOR_MARKER",
    "Component",
    "Container",
    "Focusable",
    "OverlayHandle",
    "TUI",
    "TuiBase",
    "composite_tui_line",
    "is_focusable",
    "visible_width",
]
