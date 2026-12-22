"""Mirror of pi coding-agent src/core/remote-catalog-provider.ts.

Adds a persisted pi.dev catalog overlay to a static built-in provider. The
HTTP transport is injectable for tests; the default uses the shared punkreq
client (pidrei-ai's HTTP seam).
"""

import json
import urllib.parse
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from email.utils import parsedate_to_datetime
from typing import Any, Literal

from pidrei_ai.api.lazy import call_stream_into
from pidrei_ai.models_store import ModelsStoreEntry
from pidrei_ai.registry import ModelsPublication, Provider, RefreshModelsContext
from pidrei_ai.types import AnyModel, Model, ModelType
from pidrei_ai.utils.model_operations import get_model_type, is_model_type
from pidrei_http.http import abandon_response
from pidrei_utils import clock
from pidrei_utils.cancel import run_cancellable

from ..config import VERSION
from ..upstream import UPSTREAM_VERSION
from ..utils.management_http import fetch_with_retry
from ..utils.user_agent import get_pidrei_user_agent
from .model_wire import parse_any_model_dict


DEFAULT_CATALOG_BASE_URL = "https://pi.dev"
REMOTE_CATALOG_ATTEMPT_TIMEOUT_MS = 4_000
REMOTE_CATALOG_REFRESH_INTERVAL_MS = 4 * 60 * 60 * 1000
# Model types this client can consume. Sent as `?types=` so the catalog server
# returns the full-type shard instead of the chat-only one served to clients
# that predate model types. A server that ignores the parameter still returns
# the chat-only shard, which this client handles unchanged.
REMOTE_CATALOG_MODEL_TYPES: tuple[ModelType, ...] = ("chat", "image", "classifier")


@dataclass(slots=True)
class CatalogResponse:
    status: int
    headers: dict[str, str]
    body: str


async def _default_fetch(url: str, headers: dict[str, str], cancel: Any) -> CatalogResponse:
    async def _request() -> Any:
        response = await fetch_with_retry(url, headers=headers, attempt_timeout_ms=REMOTE_CATALOG_ATTEMPT_TIMEOUT_MS)
        try:
            body = await response.read()
        except BaseException:
            abandon_response(response)
            raise
        return response, body

    # The refresh watchdog (`model_runtime`) cancels this token; the request
    # is unwound wherever it is parked instead of running to completion.
    response, body = await run_cancellable(_request(), cancel)
    return CatalogResponse(
        status=response.status_code,
        headers={name.lower(): value for name, value in response.headers.items()},
        body=body.decode("utf-8", "replace") if isinstance(body, bytes) else body,
    )


def _merge_models(baseline: list[AnyModel], dynamic: list[AnyModel]) -> list[AnyModel]:
    merged: dict[tuple[str, str], AnyModel] = {}
    for model in [*baseline, *dynamic]:
        merged[(get_model_type(model), model.id)] = model
    return list(merged.values())


def _parse_catalog(provider_id: str, value: Any) -> list[AnyModel]:
    if isinstance(value, list):
        entries = value
    elif isinstance(value, dict) and isinstance(value.get("models"), list):
        entries = value["models"]
    elif isinstance(value, dict):
        entries = list(value.values())
    else:
        raise Exception(f'Invalid model catalog for provider "{provider_id}"')  # noqa: TRY004
    # Entries of model types this client does not know are ignored.
    models = (
        parse_any_model_dict({**entry, "provider": provider_id})
        for entry in entries
        if isinstance(entry, dict) and "id" in entry
    )
    return [model for model in models if model is not None]


def _parse_last_modified(value: str | None) -> int:
    if not value:
        return 0
    try:
        return int(parsedate_to_datetime(value).timestamp() * 1000)
    except TypeError, ValueError:
        return 0


def _read_catalog(provider_id: str, response: CatalogResponse) -> tuple[list[AnyModel], int, str | None]:
    """Read a successful pi.dev catalog response as `(models, last_modified, etag)`. A missing or
    invalid Last-Modified header is 0."""
    return (
        _parse_catalog(provider_id, json.loads(response.body)),
        _parse_last_modified(response.headers.get("last-modified")),
        response.headers.get("etag"),
    )


def _is_newer(last_modified: int | None, local_generated_at: int | None) -> bool:
    """Whether a pi.dev catalog is newer than the model data shipped with pidrei."""
    return local_generated_at is None or (last_modified is not None and last_modified > local_generated_at)


def _remote_models(entry: ModelsStoreEntry | None, local_generated_at: int | None) -> list[AnyModel]:
    return list(entry.models) if entry is not None and _is_newer(entry.last_modified, local_generated_at) else []


def _request_catalog(
    fetch: Any, provider_id: str, catalog_base_url: str, cancel: Any, validator: str | None = None
) -> Awaitable[CatalogResponse]:
    """Request one provider's catalog from pi.dev. The query names the Pi version this build ports
    (`pi-version`), and pi.dev serves the newest catalog published for a minimum version at or below
    it (see Pi's `scripts/model-catalog-minimum-version.mjs` and `selectModelCatalog()` in
    `scripts/model-catalog-protocol.ts`). pi.dev reads Pi's own version from a `pi/<version>`
    User-Agent, which pidrei does not send; the parameter takes precedence over the User-Agent. So a
    client receives catalogs published after its release, and those catalogs must work with this
    client's code."""
    url = urllib.parse.urljoin(catalog_base_url, f"/api/models/providers/{urllib.parse.quote(provider_id, safe='')}")
    query = {"types": ",".join(REMOTE_CATALOG_MODEL_TYPES), "pi-version": UPSTREAM_VERSION}
    url = f"{url}?{urllib.parse.urlencode(query)}"
    headers = {"accept": "application/json", "User-Agent": get_pidrei_user_agent(VERSION)}
    if validator is not None:
        headers["if-none-match"] = validator
    return fetch(url, headers, cancel)


# Replaces the catalog with a credential-specific model list.
type PersonalizeCatalog = Callable[[Sequence[AnyModel], RefreshModelsContext], Awaitable[Sequence[AnyModel]]]


class RemoteCatalogProvider:
    """Provider wrapper: static base catalog plus the persisted remote overlay."""

    def __init__(self, provider: Provider, catalog_base_url: str, local_generated_at: int | None, fetch: Any):
        self._provider = provider
        self._catalog_base_url = catalog_base_url
        self._local_generated_at = local_generated_at
        self._fetch = fetch
        self._dynamic_models: list[AnyModel] = []

        self.id = provider.id
        self.name = provider.name
        self.base_url = provider.base_url
        self.headers = provider.headers
        self.auth = provider.auth
        # pi spreads the wrapped provider, so its optional members pass through.
        self.filter_models = provider.filter_models
        self.filter_all_models = provider.filter_all_models
        self.chat_apis = provider.chat_apis
        self.image_apis = provider.image_apis
        self.generate_images = provider.generate_images
        self.classifier_apis = provider.classifier_apis
        self.classify = provider.classify
        # pi.dev serves the catalog, so a stale provider login must not block or fail its refresh.
        self.refresh_models_auth: Literal["credential", "configured"] | None = "configured"

    @property
    def has_dynamic_models(self) -> bool:
        return True

    def get_models(self) -> list[Model]:
        return _merge_models(
            self._provider.get_models(), [model for model in self._dynamic_models if is_model_type(model, "chat")]
        )

    def get_all_models(self) -> list[AnyModel]:
        get_all_models = self._provider.get_all_models
        baseline = get_all_models() if get_all_models is not None else self._provider.get_models()
        return _merge_models(baseline, self._dynamic_models)

    def stream(self, model: Model, context: Any, options: Any = None, *, into: Any = None) -> Any:
        if into is None:
            return self._provider.stream(model, context, options)
        return call_stream_into(self._provider.stream, model, context, options, into=into)

    def stream_simple(self, model: Model, context: Any, options: Any = None, *, into: Any = None) -> Any:
        if into is None:
            return self._provider.stream_simple(model, context, options)
        return call_stream_into(self._provider.stream_simple, model, context, options, into=into)

    async def refresh_models(self, context: RefreshModelsContext) -> None:
        stored = context.stored
        restored = [
            model for model in _remote_models(stored, self._local_generated_at) if model.provider == self._provider.id
        ]

        def _apply_restored() -> None:
            self._dynamic_models = restored

        if not await context.publish(ModelsPublication(update=_apply_restored)):
            return
        if not context.allow_network or context.cancel.cancelled:
            return
        # Skip the request if pi.dev was checked less than REMOTE_CATALOG_REFRESH_INTERVAL_MS ago.
        # An entry without last_modified (saved by an older pidrei, or after a failed first request) is
        # always refetched: _remote_models() ignores it, so waiting would leave the overlay empty.
        if (
            not context.force
            and stored is not None
            and stored.checked_at is not None
            and stored.last_modified is not None
            and clock.now_ms() - stored.checked_at < REMOTE_CATALOG_REFRESH_INTERVAL_MS
        ):
            return

        # Only revalidate when a cached body backs the validator, so a 304 can
        # never leave the overlay empty.
        validator = stored.etag if stored is not None and stored.models else None
        response = await _request_catalog(
            self._fetch, self._provider.id, self._catalog_base_url, context.cancel, validator
        )
        if context.cancel.cancelled:
            return
        checked_at = clock.now_ms()
        stored_models = list(stored.models) if stored is not None else []
        # Unchanged: dynamic_models already holds the stored overlay, so only
        # the freshness window moves.
        if response.status == 304 and stored is not None:
            await context.publish(
                ModelsPublication(
                    persist=ModelsStoreEntry(
                        models=stored_models,
                        checked_at=checked_at,
                        last_modified=stored.last_modified,
                        etag=stored.etag,
                    )
                )
            )
            return
        if response.status in (404, 501):
            await context.publish(
                ModelsPublication(
                    persist=ModelsStoreEntry(models=stored_models, checked_at=checked_at, last_modified=0)
                )
            )
            return
        if not (200 <= response.status < 300):
            # Transient failure: the cached body and its validator stay valid,
            # so keep the etag and let the next refresh revalidate instead of
            # downloading the catalog.
            await context.publish(
                ModelsPublication(
                    persist=ModelsStoreEntry(
                        models=stored_models,
                        checked_at=checked_at,
                        last_modified=stored.last_modified if stored is not None else None,
                        etag=stored.etag if stored is not None else None,
                    )
                )
            )
            raise Exception(f"Model catalog request failed for {self._provider.id}: {response.status}")
        refreshed, last_modified, etag = _read_catalog(self._provider.id, response)
        if context.cancel.cancelled:
            return
        entry = ModelsStoreEntry(models=refreshed, checked_at=checked_at, last_modified=last_modified, etag=etag)
        published = _remote_models(entry, self._local_generated_at)

        def _apply_refreshed() -> None:
            self._dynamic_models = published

        await context.publish(ModelsPublication(persist=entry, update=_apply_refreshed))


def with_remote_catalog(
    provider: Provider,
    catalog_base_url: str | None = None,
    local_generated_at: int | None = None,
    *,
    fetch: Any = None,
) -> RemoteCatalogProvider:
    return RemoteCatalogProvider(
        provider,
        catalog_base_url if catalog_base_url is not None else DEFAULT_CATALOG_BASE_URL,
        local_generated_at,
        fetch if fetch is not None else _default_fetch,
    )


def _migrate_openrouter_chat_image_api(models: list[AnyModel]) -> list[AnyModel]:
    """Rewrite a saved OpenRouter list from pidrei 1.7.0.x or older, where `openrouter-images` meant the chat
    completions image API, to `openrouter-chat-images`. `openrouter-images` now means `POST /images`,
    so a stale list would send chat-only image models there until the next network refresh, which
    print mode never runs. A list saved after the rename always holds `openrouter-chat-images` models,
    so a list with image models but none of those is old. pi removes it once its catalog's minimum
    version passes 1.7.x; remove it with pi's."""
    if not any(model.api == "openrouter-images" for model in models):
        return models
    if any(model.api == "openrouter-chat-images" for model in models):
        return models
    return [
        replace(model, api="openrouter-chat-images") if model.api == "openrouter-images" else model for model in models
    ]


class PersonalizedCatalogProvider(RemoteCatalogProvider):
    """Like `RemoteCatalogProvider`, but on each network refresh the catalog (built-in models plus a
    newer pi.dev catalog) is passed through `personalize` and the result is saved. The saved entry
    holds the personalized list, not the pi.dev catalog, and replaces the catalog, including offline.
    The refresh interval and etag revalidation are skipped. An empty list (nothing saved yet, or an
    empty catalog saved by an older pidrei after a failed or missing pi.dev catalog) falls back to
    the built-in models."""

    def __init__(
        self,
        provider: Provider,
        personalize: PersonalizeCatalog,
        catalog_base_url: str,
        local_generated_at: int | None,
        fetch: Any,
    ):
        super().__init__(provider, catalog_base_url, local_generated_at, fetch)
        # pi's `withPersonalizedCatalog` spreads the wrapped provider, not `withRemoteCatalog`'s
        # result, so it keeps the provider's own value: `personalize` reads `context.credential`.
        self.refresh_models_auth = provider.refresh_models_auth
        self._personalize = personalize
        # Rebound whole by the publish updates; readers pin one read.
        self._personal_models: Sequence[AnyModel] = []

    def _builtin_models(self) -> list[AnyModel]:
        get_all_models = self._provider.get_all_models
        return get_all_models() if get_all_models is not None else self._provider.get_models()

    def get_models(self) -> list[Model]:
        return [model for model in self.get_all_models() if is_model_type(model, "chat")]

    def get_all_models(self) -> list[AnyModel]:
        personal_models = self._personal_models
        return list(personal_models) if personal_models else self._builtin_models()

    async def refresh_models(self, context: RefreshModelsContext) -> None:
        restored = _migrate_openrouter_chat_image_api(
            [
                model
                for model in (context.stored.models if context.stored is not None else [])
                if model.provider == self.id
            ]
        )

        def _apply_restored() -> None:
            self._personal_models = restored

        if not await context.publish(ModelsPublication(update=_apply_restored)):
            return
        if not context.allow_network or context.cancel.cancelled:
            return

        response = await _request_catalog(self._fetch, self.id, self._catalog_base_url, context.cancel)
        if context.cancel.cancelled:
            return
        remote: list[AnyModel] = []
        if response.status not in (404, 501):
            if not (200 <= response.status < 300):
                raise Exception(f"Model catalog request failed for {self.id}: {response.status}")
            models, last_modified, _etag = _read_catalog(self.id, response)
            if _is_newer(last_modified, self._local_generated_at):
                remote = _migrate_openrouter_chat_image_api(models)
        personalized = list(await self._personalize(_merge_models(self._builtin_models(), remote), context))
        if context.cancel.cancelled:
            return

        def _apply_personalized() -> None:
            self._personal_models = personalized

        await context.publish(
            ModelsPublication(
                persist=ModelsStoreEntry(models=personalized, checked_at=clock.now_ms()),
                update=_apply_personalized,
            )
        )


def with_personalized_catalog(
    provider: Provider,
    personalize: PersonalizeCatalog,
    catalog_base_url: str | None = None,
    local_generated_at: int | None = None,
    *,
    fetch: Any = None,
) -> PersonalizedCatalogProvider:
    return PersonalizedCatalogProvider(
        provider,
        personalize,
        catalog_base_url if catalog_base_url is not None else DEFAULT_CATALOG_BASE_URL,
        local_generated_at,
        fetch if fetch is not None else _default_fetch,
    )
