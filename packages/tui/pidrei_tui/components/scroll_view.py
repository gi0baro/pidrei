"""Mirror of pi tui src/components/scroll-view.ts.

A single-child viewport the layout engine sizes and the alternate-screen
renderer scrolls. The scroll state lives here, not in the renderer, so nested
regions can each own their position.

Options (camelCase like pi's ``ScrollViewOptions``): ``axis`` ("vertical"),
``follow`` ("none" | "end"), ``primary``, ``overscroll`` ("chain" |
"contain"), ``scrollbar`` ("hidden" | "auto" | "always"), ``scrollbarStyle``
(a ``str -> str`` styler) and ``scrollbarHideDelayMs``.

Port deviation: pi's hide timer flips the auto scrollbar off. Here activity
records until when the scrollbar shows (``_scrollbar_visible_until``, on the
monotonic clock) and render compares it with the clock; the timer only asks
for the frame at that deadline. The timer runs on its own task and mutates
nothing, so a fire that races new activity is one extra frame, never a
scrollbar hidden too early.
"""

import math
from collections.abc import Sequence

from pidrei_utils import clock
from pidrei_utils.timers import Timeout

from ..layout_node import LAYOUT_NODE
from ..tui import ChildLines, ChildLinesAnchor, Container, get_rendered_child_lines


class ScrollView(Container):
    """Scrollable viewport around exactly one child component."""

    def __init__(self, component, options: dict | None = None) -> None:
        super().__init__()
        options = options or {}
        axis = options.get("axis")
        if axis is not None and axis != "vertical":
            raise Exception(f"Unsupported ScrollView axis: {axis}")
        self._child = component
        self.children.append(component)
        self._follow_end = (options.get("follow") or "none") == "end"
        self._following_end = self._follow_end
        self._follow_suppressed_at_end = False
        self.primary = options.get("primary") or False
        self.overscroll = options.get("overscroll") or "chain"
        self._current_scrollbar = options.get("scrollbar") or "hidden"
        self.scrollbar_track_style = options.get("scrollbarTrackStyle") or (lambda text: f"\x1b[90m{text}\x1b[39m")
        self.scrollbar_thumb_style = options.get("scrollbarThumbStyle") or (lambda text: f"\x1b[37m{text}\x1b[39m")
        self._scrollbar_hide_delay_ms = max(
            0, math.floor(options["scrollbarHideDelayMs"] if options.get("scrollbarHideDelayMs") is not None else 1000)
        )
        self._current_scroll_top = 0
        self._content_height = 0
        self._current_viewport_height = 0
        # The child's lines at the last layout, to map the top row onto rewrapped content: the child replaces
        # its own when it renders at a new width, before this view's layout. Usually the same object the child
        # holds. Kept only while it can be used: the child is a container whose lines match the laid-out rows,
        # and the view is not following the end (which needs no anchor), so a following view holds no reference
        # to old output. Like the anchor below, under the UI state lock (layout and input handling).
        self._content_lines: ChildLines | None = None
        # The anchor the last width change scrolled to. Used again on the next width change until a scroll or a
        # content change, so resizing back and forth returns to the same row: anchoring afresh at each width
        # would move to the start of the row holding the anchor, one row further up each time.
        self._resize_anchor: ChildLinesAnchor | None = None
        self._request_render_callback = None
        # Until when (monotonic seconds) the auto scrollbar shows: `inf` while
        # the scrollbar is active, 0 once hidden.
        self._scrollbar_visible_until = 0.0
        self._scrollbar_active = False
        self._scrollbar_hide_timer: Timeout | None = None

    @property
    def scroll_top(self) -> int:
        return self._current_scroll_top

    @property
    def is_following_end(self) -> bool:
        return self._following_end

    @property
    def viewport_height(self) -> int:
        return self._current_viewport_height

    @property
    def follow_end(self) -> bool:
        return self._follow_end

    @property
    def scrollbar(self) -> str:
        return self._current_scrollbar

    @property
    def is_scrollbar_active(self) -> bool:
        return self._scrollbar_active

    @property
    def is_scrollbar_visible(self) -> bool:
        if self.scrollbar == "always":
            return self._current_viewport_height > 0
        return (
            self.scrollbar == "auto"
            and self._content_height > self._current_viewport_height
            and clock.monotonic() < self._scrollbar_visible_until
        )

    def set_scrollbar(self, scrollbar: str) -> None:
        if scrollbar == self._current_scrollbar:
            return
        self._current_scrollbar = scrollbar
        if scrollbar != "auto":
            self._hide_transient_scrollbar()
        elif self._scrollbar_active:
            self._mark_scrollbar_activity()
        if self._request_render_callback is not None:
            self._request_render_callback()

    def get_content_width(self, width: int) -> int:
        return width - 1 if self.scrollbar == "always" and width > 1 else width

    def _mark_scrollbar_activity(self) -> None:
        if self.scrollbar != "auto" or self._content_height <= self._current_viewport_height:
            return
        if self._scrollbar_hide_timer is not None:
            self._scrollbar_hide_timer.cancel()
            self._scrollbar_hide_timer = None
        if self._scrollbar_active:
            self._scrollbar_visible_until = math.inf
            return
        self._scrollbar_visible_until = clock.monotonic() + self._scrollbar_hide_delay_ms / 1000

        def hidden() -> None:
            # Past the deadline, the next frame draws no scrollbar. A fire
            # ahead of the clock asks again for the remainder (that timer,
            # too, only asks for a frame); later activity has its own timer.
            remaining = self._scrollbar_visible_until - clock.monotonic()
            if 0 < remaining < math.inf:
                Timeout(remaining * 1000, hidden)
                return
            request_render = self._request_render_callback
            if request_render is not None:
                request_render()

        self._scrollbar_hide_timer = Timeout(self._scrollbar_hide_delay_ms, hidden)

    def _hide_transient_scrollbar(self) -> None:
        self._scrollbar_visible_until = 0.0
        if self._scrollbar_hide_timer is None:
            return
        self._scrollbar_hide_timer.cancel()
        self._scrollbar_hide_timer = None

    def set_scrollbar_active(self, active: bool) -> None:
        if active == self._scrollbar_active:
            return
        self._scrollbar_active = active
        self._mark_scrollbar_activity()
        if self._request_render_callback is not None:
            self._request_render_callback()

    def scroll_to(self, scroll_top: int, options: dict | None = None) -> None:
        """``options`` mirrors pi's ``ScrollViewScrollToOptions`` (``{"disableFollow"?}``).

        ``disableFollow`` keeps follow-end disabled even when the target is the
        current content end.
        """
        options = options or {}
        requested = math.trunc(scroll_top) if math.isfinite(scroll_top) else self._current_scroll_top
        max_scroll_top = max(0, self._content_height - self._current_viewport_height)
        nxt = max(0, min(max_scroll_top, requested))
        next_follow_suppressed_at_end = options.get("disableFollow") is True and nxt == max_scroll_top
        next_following_end = not next_follow_suppressed_at_end and self._follow_end and nxt == max_scroll_top
        if (
            nxt == self._current_scroll_top
            and next_following_end == self._following_end
            and next_follow_suppressed_at_end == self._follow_suppressed_at_end
        ):
            return
        moved = nxt != self._current_scroll_top
        if moved:
            self._resize_anchor = None
        self._current_scroll_top = nxt
        self._following_end = next_following_end
        self._follow_suppressed_at_end = next_follow_suppressed_at_end
        if moved:
            self._mark_scrollbar_activity()
        if self._request_render_callback is not None:
            self._request_render_callback()

    def scroll_by(self, lines: int) -> int:
        """Scroll by `lines` and return the leftover the caller may chain on."""
        requested = math.trunc(lines) if math.isfinite(lines) else 0
        if requested == 0:
            return 0
        max_scroll_top = max(0, self._content_height - self._current_viewport_height)
        start = max_scroll_top if self._following_end else self._current_scroll_top
        nxt = max(0, min(max_scroll_top, start + requested))
        moved = nxt - start
        was_following_end = self._following_end
        if moved != 0:
            self._resize_anchor = None
        self._current_scroll_top = nxt
        self._following_end = self._follow_end and nxt == max_scroll_top
        self._follow_suppressed_at_end = False
        if moved != 0:
            self._mark_scrollbar_activity()
        if (moved != 0 or self._following_end != was_following_end) and self._request_render_callback is not None:
            self._request_render_callback()
        return requested - moved

    def scroll_to_start(self) -> None:
        changed = self._current_scroll_top != 0 or self._following_end != (
            self._follow_end and self._content_height <= self._current_viewport_height
        )
        self._current_scroll_top = 0
        self._following_end = self._follow_end and self._content_height <= self._current_viewport_height
        self._follow_suppressed_at_end = False
        if changed:
            self._resize_anchor = None
            self._mark_scrollbar_activity()
            if self._request_render_callback is not None:
                self._request_render_callback()

    def scroll_to_end(self) -> None:
        nxt = max(0, self._content_height - self._current_viewport_height)
        changed = self._current_scroll_top != nxt or self._following_end != self._follow_end
        self._current_scroll_top = nxt
        self._following_end = self._follow_end
        self._follow_suppressed_at_end = False
        if changed:
            self._resize_anchor = None
            self._mark_scrollbar_activity()
            if self._request_render_callback is not None:
                self._request_render_callback()

    def update_layout(self, content_height: int, viewport_height: int, request_render) -> None:
        self._content_height = max(0, math.floor(content_height))
        self._current_viewport_height = max(0, math.floor(viewport_height))
        self._request_render_callback = request_render
        previous_content = self._content_lines
        # Read from the child rather than passed in, so wrappers of update_layout() cannot drop it. The child
        # lines describe the rows just laid out only when they have the same height: a wrapper around the
        # child's render() that adds or removes rows makes them unusable, one that only restyles rows keeps them.
        content = get_rendered_child_lines(self._child)
        if content is not None and content.height != self._content_height:
            content = None
        max_scroll_top = max(0, self._content_height - self._current_viewport_height)
        anchor: ChildLinesAnchor | None = None
        if self._following_end:
            self._current_scroll_top = max_scroll_top
        else:
            scroll_top = self._current_scroll_top
            # A new width rewraps the content, so the old row index points at other content (#13255): keep the
            # text that was at the top in view instead.
            if content is not None and previous_content is not None and content.width != previous_content.width:
                anchor = self._resize_anchor
                if anchor is None:
                    anchor = previous_content.anchor_at(scroll_top)
                row = content.row_of(anchor) if anchor is not None else None
                if row is None:
                    anchor = None
                else:
                    scroll_top = row
            self._current_scroll_top = max(0, min(scroll_top, max_scroll_top))
            # A resize that brings the end into view does not start following it: the reader is still at the
            # anchor, and narrowing back returns there.
            if anchor is not None and self._current_scroll_top == max_scroll_top:
                self._follow_suppressed_at_end = True
        if self._current_scroll_top < max_scroll_top:
            self._follow_suppressed_at_end = False
        if self._follow_end and self._current_scroll_top == max_scroll_top and not self._follow_suppressed_at_end:
            self._following_end = True
        # Old output is dropped once it cannot be used: when following the end, and when the content changed
        # without a width change (the kept anchor's place may have moved).
        if self._following_end:
            self._content_lines = None
            self._resize_anchor = None
        else:
            self._content_lines = content
            if anchor is not None:
                self._resize_anchor = anchor
            elif content is not previous_content:
                self._resize_anchor = None
        if self._content_height <= self._current_viewport_height:
            self._hide_transient_scrollbar()

    def add_child(self, component) -> None:
        raise Exception("ScrollView has exactly one child")

    def remove_child(self, component) -> None:
        raise Exception("ScrollView child cannot be removed")

    def clear(self) -> None:
        raise Exception("ScrollView child cannot be cleared")

    def render(self, width: int) -> Sequence[str]:
        content_width = self.get_content_width(width)
        lines = self._child.render(content_width)
        return lines if content_width == width else [f"{line} " for line in lines]

    def _layout_node(self) -> dict:
        return {"type": "scroll", "component": self._child, "state": self}


setattr(ScrollView, LAYOUT_NODE, ScrollView._layout_node)
