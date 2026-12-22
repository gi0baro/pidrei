"""Spacer component that renders empty lines (port of pi tui ``components/spacer.ts``)."""

import math
from collections.abc import Sequence


__all__ = ["Spacer"]


class Spacer:
    __slots__ = ("_cached", "_lines")

    def __init__(self, lines: float = 1) -> None:
        self._lines = lines
        self._cached: list[str] = []

    def set_lines(self, lines: float) -> None:
        self._lines = lines

    def invalidate(self) -> None:
        # No cached state to invalidate currently
        pass

    def render(self, _width: int) -> Sequence[str]:
        # None for zero, negative or NaN, rounded up otherwise.
        count = math.ceil(self._lines) if self._lines > 0 else 0
        # One list across frames, so the parent sees an unchanged child by identity.
        if len(self._cached) != count:
            self._cached = [""] * count
        return self._cached
