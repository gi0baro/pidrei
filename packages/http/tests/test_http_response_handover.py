"""pidrei-only: a response fetched under a cancellable wait is never left
without an owner (`http.ResponseHandover`).

`run_cancellable` ends the wait when its token fires, but a fetch already past
its last suspension still returns. The interleaving is forced here: the fetch
is resumed and then held in synchronous code, by a `threading.Event` the test
controls, while the token is cancelled.
"""

import threading

import pytest
import tonio.colored as tonio

from pidrei_http import http
from pidrei_utils.cancel import AbortError, CancelToken, run_cancellable


class _Response:
    def __init__(self) -> None:
        self.closed = tonio.Event()

    async def close(self) -> None:
        self.closed.set()


@pytest.mark.tonio
async def test_a_response_arriving_after_the_wait_was_cancelled_is_closed():
    response = _Response()
    cancel = CancelToken()
    parked = tonio.Event()
    head = tonio.Event()
    resumed = threading.Event()
    release = threading.Event()

    async def fetch() -> _Response:
        parked.set()
        await head.wait()
        # Past the last suspension: nothing can cancel the fetch from here on.
        resumed.set()
        release.wait(5)
        return response

    handover = http.ResponseHandover()
    aborted = tonio.Event()

    async def waiter() -> None:
        try:
            await run_cancellable(handover.take(fetch), cancel)
        except AbortError:
            handover.abandon()
            aborted.set()

    async with tonio.scope(cancel_on_exc=True) as scope:
        scope.spawn(waiter())
        await parked.wait(5)
        head.set()
        assert await tonio.spawn_blocking(resumed.wait, 5)
        cancel.cancel()
        await aborted.wait(5)
        assert aborted.is_set()

        release.set()
        await response.closed.wait(5)
        assert response.closed.is_set()
    assert handover.claim() is None


@pytest.mark.tonio
async def test_a_response_delivered_before_the_waiter_gave_up_is_closed_by_the_waiter():
    response = _Response()
    handover = http.ResponseHandover()

    async def fetch() -> _Response:
        return response

    await handover.take(fetch)
    handover.abandon()

    await response.closed.wait(5)
    assert response.closed.is_set()
