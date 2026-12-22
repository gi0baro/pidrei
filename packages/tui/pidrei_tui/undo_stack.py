"""Generic undo stack with clone-on-push semantics (port of pi tui ``undo-stack.ts``).

Stores deep copies of state snapshots. Popped snapshots are returned
directly (no re-cloning) since they are already detached.

Holds at most ``UNDO_STACK_LIMIT`` snapshots; pushing more drops the oldest.
Each snapshot is a full copy of the editor text, so an unbounded stack grew
with every word typed into a large prompt.
"""

import copy
from collections import deque


__all__ = ["UNDO_STACK_LIMIT", "UndoStack"]

# Most undo steps kept: far more than an editing session reaches, but a bound on memory.
UNDO_STACK_LIMIT = 1000


class UndoStack:
    __slots__ = ("_stack",)

    def __init__(self) -> None:
        self._stack: deque = deque(maxlen=UNDO_STACK_LIMIT)

    def push(self, state) -> None:
        """Push a deep copy of the given state onto the stack, dropping the oldest snapshot when full."""
        self._stack.append(copy.deepcopy(state))

    def pop(self):
        """Pop and return the most recent snapshot, or None if empty."""
        return self._stack.pop() if self._stack else None

    def clear(self) -> None:
        """Remove all snapshots."""
        self._stack.clear()

    @property
    def length(self) -> int:
        return len(self._stack)
