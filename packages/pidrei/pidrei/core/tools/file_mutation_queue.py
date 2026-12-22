"""Mirror of pi coding-agent src/core/tools/file-mutation-queue.ts.

pi keys its queue by real path and orders calls through one global
registration chain, where each lookup waits for the one before it. Here a
call passes two levels of lines, each a tonio Event tail per key:

1. by the paths as written (made absolute, no disk access), joined at call
   time: calls that share a written path run in call order.
2. by real path, joined inside the level-1 turn, once a pool job has resolved
   the paths: calls that reach one file by different names never overlap.

Lookups of different calls run in parallel, so two different names of one
file (a symlink) are not ordered against each other, only kept apart.

This cannot deadlock. A level-1 holder waits only on level 2, a level-2
holder waits on nothing, and within a level a call joins all its keys in one
`_guard` section, so it waits only for calls that joined earlier. Every call
goes through level 2, also when its real path is the path as written.
"""

import os
import threading
from collections.abc import Awaitable, Callable, Sequence

import tonio.colored as tonio

from ...utils.paths import get_path_comparison_key


# The last call in line per key. Two key spaces: a written path and a real
# path with the same text are different lines.
_written_tails: dict[str, tonio.Event] = {}
_real_tails: dict[str, tonio.Event] = {}
_guard = threading.Lock()


def _join_lines(tails: dict[str, tonio.Event], keys: list[str], turn: tonio.Event) -> list[tonio.Event]:
    """Put `turn` last in line on every key; returns the Events to wait for."""
    with _guard:
        previous = [tails[key] for key in keys if key in tails]
        for key in keys:
            tails[key] = turn
    return previous


def _leave_lines(tails: dict[str, tonio.Event], keys: list[str], turn: tonio.Event) -> None:
    with _guard:
        for key in keys:
            if tails.get(key) is turn:
                del tails[key]
    turn.set()


def _real_paths_blocking(paths: list[str]) -> list[str]:
    """The distinct real paths of `paths`. A missing file has none and keeps
    its lexical path. Any other failure raises for the first path, the one as
    written; the others keep their lexical path."""
    keys: list[str] = []
    for index, path in enumerate(paths):
        try:
            keys.append(os.path.realpath(path, strict=True))
        except FileNotFoundError, NotADirectoryError:
            keys.append(path)
        except OSError:
            if index == 0:
                raise
            keys.append(path)
    return list(dict.fromkeys(keys))


def with_file_mutation_queue[T](file_path: str, fn: Callable[[], Awaitable[T]]) -> Awaitable[T]:
    """Serialize file mutation operations targeting the same file.
    Operations for different files still run in parallel.

    A plain function: the call takes its place in line, so two calls for one
    path run in the order they were made. See `with_file_mutation_queues`.
    """
    return with_file_mutation_queues([file_path], fn)


def with_file_mutation_queues[T](file_paths: Sequence[str], fn: Callable[[], Awaitable[T]]) -> Awaitable[T]:
    """Serialize a mutation with every mutation of any of `file_paths`
    requested before it: for a tool that picks its file among a path's
    spellings inside `fn`. The first is the path as written; the others are
    places the lookup may pick, and one that doesn't resolve (a link loop, a
    name too long) is queued by its lexical place, so it never fails the
    mutation. Operations whose files share none of these run in parallel.

    The place in line by written path is taken synchronously, at call time, so
    this must not become a coroutine: that is what keeps the call order.

    The mutation starts at call time too, detached: as in pi, once it is in
    line it waits its turn and runs to the end whatever happens to the caller,
    so a place in line is never left behind and a cancelled caller cannot tear
    a write. The returned awaitable only waits for its outcome.
    """
    written = list(dict.fromkeys(get_path_comparison_key(file_path) for file_path in file_paths))
    done = tonio.Event()
    outcome = tonio.Result()  # (failed, value or error), stored by `run`
    previous = _join_lines(_written_tails, written, done)

    async def mutate() -> T:
        real = await tonio.spawn_blocking(_real_paths_blocking, written)
        released = tonio.Event()
        previous_real = _join_lines(_real_tails, real, released)
        try:
            for turn in previous_real:
                await turn.wait()
            return await fn()
        finally:
            _leave_lines(_real_tails, real, released)

    async def run() -> None:
        for turn in previous:
            await turn.wait()
        try:
            outcome.store((False, await mutate()))
        except Exception as error:
            outcome.store((True, error))
        finally:
            _leave_lines(_written_tails, written, done)

    async def join():
        await done.wait()
        failed, value = outcome.fetch()
        if failed:
            raise value
        return value

    tonio.spawn.without_tracking(run())
    return join()
