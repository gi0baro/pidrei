"""Mirror of pi coding-agent src/core/runtime-credentials.ts."""

import threading
from collections.abc import Awaitable, Callable

import tonio.colored as tonio

from pidrei_ai.auth.types import ApiKeyCredential, AuthOperationOptions, Credential, CredentialInfo, CredentialStore


class RuntimeCredentials(CredentialStore):
    """Async credential store overlay for non-persistent runtime API keys."""

    def __init__(self, store: CredentialStore):
        self._store = store
        # Immutable snapshot swapped on write (never mutated in place):
        # readers pin one attribute read and take no lock; the guard
        # serializes writers only (spec/concurrency.md, configuration epochs).
        self._overrides: dict[str, str] = {}
        # Modifications not yet written or failed, for example an OAuth refresh: one Event
        # each, set when it ends. Also an immutable value swapped under the guard, so a
        # modification starting while `settled()` takes its snapshot is either in it or
        # started after it.
        self._pending_modifications: tuple[tonio.Event, ...] = ()
        self._guard = threading.Lock()

    def set_runtime_api_key(self, provider_id: str, api_key: str) -> None:
        with self._guard:
            self._overrides = {**self._overrides, provider_id: api_key}

    def remove_runtime_api_key(self, provider_id: str) -> None:
        with self._guard:
            overrides = dict(self._overrides)
            overrides.pop(provider_id, None)
            self._overrides = overrides

    def has_runtime_api_key(self, provider_id: str) -> bool:
        return provider_id in self._overrides

    async def read(self, provider_id: str, options: AuthOperationOptions | None = None) -> Credential | None:
        if options is not None and options.cancel is not None:
            options.cancel.raise_if_cancelled()
        override = self._overrides.get(provider_id)
        if override is not None:
            return ApiKeyCredential(key=override)
        return await self._store.read(provider_id, options)

    async def list(self, options: AuthOperationOptions | None = None) -> list[CredentialInfo]:
        entries = {entry.provider_id: entry for entry in await self._store.list(options)}
        if options is not None and options.cancel is not None:
            options.cancel.raise_if_cancelled()
        for provider_id in self._overrides:
            entries[provider_id] = CredentialInfo(provider_id=provider_id, type="api_key")
        return list(entries.values())

    async def modify(
        self,
        provider_id: str,
        fn: Callable[[Credential | None], Awaitable[Credential | None]],
        options: AuthOperationOptions | None = None,
    ) -> Credential | None:
        # Tracked from when it starts until it is written or failed (`settled()`).
        pending = tonio.Event()
        with self._guard:
            self._pending_modifications = (*self._pending_modifications, pending)
        try:
            return await self._store.modify(provider_id, fn, options)
        finally:
            # Synchronous: also runs on a cancelled chain.
            with self._guard:
                self._pending_modifications = tuple(
                    modification for modification in self._pending_modifications if modification is not pending
                )
            pending.set()

    def pending_modifications(self) -> tuple[tonio.Event, ...]:
        """The modifications in progress right now, one Event each, set when it ends. For a
        caller that cannot wait where it takes them (`settled()` takes them when awaited)."""
        with self._guard:
            return self._pending_modifications

    async def settled(self) -> None:
        """Returns when every modification started so far is written or failed. An OAuth
        refresh may already have spent the single-use refresh token, so exiting before its
        result is written would leave only the spent token in auth.json."""
        with self._guard:
            pending = self._pending_modifications
        for modification in pending:
            await modification.wait()

    async def delete(self, provider_id: str, options: AuthOperationOptions | None = None) -> None:
        if options is not None and options.cancel is not None:
            options.cancel.raise_if_cancelled()
        await self._store.delete(provider_id, options)
        with self._guard:
            overrides = dict(self._overrides)
            overrides.pop(provider_id, None)
            self._overrides = overrides
