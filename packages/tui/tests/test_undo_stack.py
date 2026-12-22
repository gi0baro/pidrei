"""Mirror of pi tui test/undo-stack.test.ts."""

from pidrei_tui.undo_stack import UNDO_STACK_LIMIT, UndoStack


def test_returns_detached_snapshots_most_recent_first():
    stack = UndoStack()
    state = {"lines": ["a"]}
    stack.push(state)
    state["lines"].append("b")
    stack.push(state)

    assert stack.pop() == {"lines": ["a", "b"]}
    assert stack.pop() == {"lines": ["a"]}
    assert stack.pop() is None


def test_keeps_at_most_the_limit_dropping_the_oldest_snapshots():
    stack = UndoStack()
    for step in range(UNDO_STACK_LIMIT + 5):
        stack.push(step)

    assert stack.length == UNDO_STACK_LIMIT
    assert stack.pop() == UNDO_STACK_LIMIT + 4
    oldest = None
    while (snapshot := stack.pop()) is not None:
        oldest = snapshot
    assert oldest == 5
