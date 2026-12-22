"""Mirror of pi coding-agent test/remote-catalog-provider.test.ts.

fetch is injected through with_remote_catalog's `fetch` seam instead of
vitest-spying on global fetch.
"""

import json
import urllib.parse
from dataclasses import replace
from datetime import UTC, datetime
from email.utils import format_datetime

import pytest

import pidrei_http.http as http_module
from pidrei.config import VERSION
from pidrei.core.model_runtime import ModelRuntime
from pidrei.core.model_wire import model_to_dict
from pidrei.core.remote_catalog import (
    REMOTE_CATALOG_MODEL_TYPES,
    CatalogResponse,
    with_personalized_catalog,
    with_remote_catalog,
)
from pidrei.upstream import UPSTREAM_VERSION
from pidrei_ai.auth.credential_store import InMemoryCredentialStore
from pidrei_ai.auth.types import (
    ApiKeyAuth,
    ApiKeyCredential,
    AuthResult,
    ModelAuth,
    OAuthAuth,
    OAuthCredential,
    ProviderAuth,
)
from pidrei_ai.models_store import InMemoryModelsStore, ModelsStoreEntry
from pidrei_ai.registry import ModelsRefreshOptions, RefreshModelsContext, create_models, create_provider
from pidrei_ai.types import ImageModel, ModelCost
from pidrei_utils.cancel import CancelToken
from tests.model_runtime_helpers import UnusedStreams, make_model


def model_dict(id: str) -> dict:
    return model_to_dict(make_model("test-provider", id))


def builtin_provider():
    async def resolve(_ctx, _credential, _cancel):
        return AuthResult(auth=ModelAuth())

    return create_provider(
        id="test-provider",
        auth=ProviderAuth(api_key=ApiKeyAuth(name="Test", resolve=resolve)),
        models=[make_model("test-provider", "static")],
        api=UnusedStreams(),
    )


def make_provider(local_generated_at=None, *, fetch):
    return with_remote_catalog(builtin_provider(), "https://pi.dev", local_generated_at, fetch=fetch)


async def refresh_provider(provider, store: InMemoryModelsStore, **overrides) -> None:
    """pi's `refreshProvider` helper: an always-current publication backed by
    the store, with the stored snapshot read up-front."""

    async def publish(publication) -> bool:
        if publication.persist is None:
            await store.delete(provider.id)
        elif publication.persist is not ...:
            await store.write(provider.id, publication.persist)
        if publication.update is not None:
            publication.update()
        return True

    await provider.refresh_models(
        RefreshModelsContext(
            credential=ApiKeyCredential(key="key"),
            stored=await store.read(provider.id),
            publish=publish,
            allow_network=overrides.get("allow_network", True),
            force=overrides.get("force"),
            cancel=overrides.get("cancel") or CancelToken(),
        )
    )


@pytest.mark.tonio
async def test_parses_keyed_catalogs_sends_version_headers_observes_ttl_and_supports_forced_refreshes():
    calls = []

    async def fetch(url, headers, _cancel):
        calls.append((url, headers))
        return CatalogResponse(status=200, headers={}, body=json.dumps({"dynamic": model_dict("dynamic")}))

    provider = make_provider(fetch=fetch)
    store = InMemoryModelsStore()
    await refresh_provider(provider, store)
    await refresh_provider(provider, store)
    await refresh_provider(provider, store, force=True)

    assert [entry.id for entry in provider.get_models()] == ["static", "dynamic"]
    stored = await store.read(provider.id)
    assert [entry.id for entry in stored.models] == ["dynamic"]
    assert len(calls) == 2
    assert f"pidrei/{VERSION}" in calls[0][1]["User-Agent"]
    requested = urllib.parse.urlsplit(calls[0][0])
    assert requested.path == "/api/models/providers/test-provider"
    assert urllib.parse.parse_qs(requested.query)["types"] == [",".join(REMOTE_CATALOG_MODEL_TYPES)]


# pidrei-only: pi.dev selects the catalog by Pi version, which pidrei's User-Agent does not carry,
# so the request names the Pi version this build ports (spec recipe `catalog-pi-version`).
@pytest.mark.tonio
async def test_names_the_ported_pi_version_in_the_catalog_request():
    urls = []

    async def fetch(url, _headers, _cancel):
        urls.append(url)
        return CatalogResponse(status=200, headers={}, body=json.dumps({"dynamic": model_dict("dynamic")}))

    await refresh_provider(make_provider(fetch=fetch), InMemoryModelsStore())

    assert len(urls) == 1
    assert urllib.parse.parse_qs(urllib.parse.urlsplit(urls[0]).query)["pi-version"] == [UPSTREAM_VERSION]


@pytest.mark.tonio
async def test_overlays_image_and_classifier_models_and_drops_unknown_model_types():
    catalog = {
        "chat": {**model_dict("chat"), "type": "chat"},
        "flux": {
            "type": "image",
            "id": "flux",
            "name": "FLUX",
            "api": "openrouter-chat-images",
            "provider": "test-provider",
            "baseUrl": "https://example.test/v1",
            "input": ["text"],
            "output": ["image"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        },
        "jev": {
            "type": "classifier",
            "id": "jev",
            "name": "Jev",
            "api": "typesafe-system-one",
            "provider": "test-provider",
            "baseUrl": "https://example.test/v1",
            "input": ["text"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": 64000,
        },
        "clip": {**model_dict("clip"), "type": "video"},
    }

    async def fetch(_url, _headers, _cancel):
        return CatalogResponse(status=200, headers={"content-type": "application/json"}, body=json.dumps(catalog))

    provider = make_provider(fetch=fetch)
    store = InMemoryModelsStore()
    await refresh_provider(provider, store)

    models = create_models(models_store=store)
    models.set_provider(provider)
    assert [entry.id for entry in models.get_all_models("test-provider")] == ["static", "chat", "flux", "jev"]
    assert models.get_model_of_type("image", "test-provider", "flux").type == "image"
    assert models.get_model_of_type("classifier", "test-provider", "jev").type == "classifier"
    assert models.get_model("test-provider", "flux") is None
    stored = await store.read(provider.id)
    assert [entry.id for entry in stored.models] == ["chat", "flux", "jev"]


@pytest.mark.tonio
async def test_prefers_the_newer_of_the_generated_and_remote_catalogs():
    local_generated_at = int(datetime(2026, 7, 23, 10, 0, 0, tzinfo=UTC).timestamp() * 1000)
    newer_header = format_datetime(datetime.fromtimestamp((local_generated_at + 60_000) / 1000, tz=UTC), usegmt=True)
    older_header = format_datetime(datetime.fromtimestamp((local_generated_at - 60_000) / 1000, tz=UTC), usegmt=True)
    responses = [
        CatalogResponse(
            status=200, headers={"last-modified": older_header}, body=json.dumps({"old": model_dict("old")})
        ),
        CatalogResponse(
            status=200, headers={"last-modified": newer_header}, body=json.dumps({"newer": model_dict("newer")})
        ),
    ]

    async def fetch(_url, _headers, _cancel):
        return responses.pop(0)

    provider = make_provider(local_generated_at, fetch=fetch)
    store = InMemoryModelsStore()

    await refresh_provider(provider, store)
    assert [entry.id for entry in provider.get_models()] == ["static"]

    await refresh_provider(provider, store, force=True)
    assert [entry.id for entry in provider.get_models()] == ["static", "newer"]
    stored = await store.read(provider.id)
    assert stored.last_modified == local_generated_at + 60_000


@pytest.mark.tonio
async def test_revalidates_a_stored_catalog_with_its_etag_and_keeps_the_overlay_on_304():
    responses = [
        CatalogResponse(
            status=200, headers={"etag": '"catalog-1"'}, body=json.dumps({"dynamic": model_dict("dynamic")})
        ),
        CatalogResponse(status=304, headers={"etag": '"catalog-1"'}, body=""),
    ]
    calls = []

    async def fetch(url, headers, _cancel):
        calls.append((url, headers))
        return responses.pop(0)

    provider = make_provider(fetch=fetch)
    store = InMemoryModelsStore()

    await refresh_provider(provider, store)
    assert "if-none-match" not in calls[0][1]
    assert (await store.read(provider.id)).etag == '"catalog-1"'

    checked_at = (await store.read(provider.id)).checked_at
    await refresh_provider(provider, store, force=True)

    assert calls[1][1]["if-none-match"] == '"catalog-1"'
    assert [entry.id for entry in provider.get_models()] == ["static", "dynamic"]
    stored = await store.read(provider.id)
    assert [entry.id for entry in stored.models] == ["dynamic"]
    assert stored.etag == '"catalog-1"'
    assert stored.checked_at >= (checked_at or 0)


@pytest.mark.tonio
async def test_drops_a_stale_etag_when_the_overlay_becomes_unavailable():
    responses = [
        CatalogResponse(
            status=200, headers={"etag": '"catalog-1"'}, body=json.dumps({"dynamic": model_dict("dynamic")})
        ),
        CatalogResponse(status=501, headers={}, body="not implemented"),
    ]

    async def fetch(_url, _headers, _cancel):
        return responses.pop(0)

    provider = make_provider(fetch=fetch)
    store = InMemoryModelsStore()

    await refresh_provider(provider, store)
    await refresh_provider(provider, store, force=True)

    assert (await store.read(provider.id)).etag is None


@pytest.mark.tonio
async def test_keeps_the_etag_and_overlay_after_a_transient_failure():
    responses = [
        CatalogResponse(
            status=200, headers={"etag": '"catalog-1"'}, body=json.dumps({"dynamic": model_dict("dynamic")})
        ),
        CatalogResponse(status=429, headers={}, body="rate limited"),
        CatalogResponse(status=304, headers={"etag": '"catalog-1"'}, body=""),
    ]
    calls = []

    async def fetch(url, headers, _cancel):
        calls.append((url, headers))
        return responses.pop(0)

    provider = make_provider(fetch=fetch)
    store = InMemoryModelsStore()

    await refresh_provider(provider, store)
    with pytest.raises(Exception, match="429"):
        await refresh_provider(provider, store, force=True)

    stored = await store.read(provider.id)
    assert stored.etag == '"catalog-1"'
    assert [entry.id for entry in stored.models] == ["dynamic"]

    await refresh_provider(provider, store, force=True)
    assert calls[2][1]["if-none-match"] == '"catalog-1"'
    assert [entry.id for entry in provider.get_models()] == ["static", "dynamic"]


@pytest.mark.tonio
async def test_treats_unimplemented_catalog_routes_as_an_unavailable_overlay():
    async def fetch(_url, _headers, _cancel):
        return CatalogResponse(status=501, headers={}, body="not implemented")

    provider = make_provider(fetch=fetch)
    store = InMemoryModelsStore()

    await refresh_provider(provider, store)
    assert [entry.id for entry in provider.get_models()] == ["static"]
    stored = await store.read(provider.id)
    assert stored.models == []
    assert isinstance(stored.checked_at, int)


class _HttpResponse:
    def __init__(self, body: str, headers: dict[str, str]):
        self.status_code = 200
        self.headers = headers
        self._body = body

    async def read(self) -> bytes:
        return self._body.encode()


# A whole ModelRuntime builds its catalog providers with the default fetch, so this case swaps the
# HTTP seam's shared client under it (as test_management_http.py does).
@pytest.mark.tonio
async def test_keeps_a_discovered_model_available_when_the_next_scoped_catalog_request_times_out(monkeypatch):
    runtime = await ModelRuntime(
        credentials=InMemoryCredentialStore(), models_store=InMemoryModelsStore(), models_path=None
    )
    await runtime.set_runtime_api_key("openai", "test-key")
    discovered = make_model("openai", "remote-only")
    options = ModelsRefreshOptions(providers=["openai"], allow_network=True, force=True)
    controller = CancelToken()
    requested: list[str] = []

    class Client:
        async def get(self, url, *, headers=None, timeout=None):
            requested.append(url)
            if len(requested) == 1:
                return _HttpResponse(
                    json.dumps([model_to_dict(discovered)]),
                    {"last-modified": format_datetime(datetime(2100, 1, 1, tzinfo=UTC), usegmt=True)},
                )
            controller.cancel(TimeoutError("Catalog timeout"))
            raise controller.reason

    client = Client()
    monkeypatch.setattr(http_module, "shared_client", lambda: client)

    assert runtime.get_model("openai", discovered.id) is None
    assert (await runtime.refresh(options)).errors == {}
    assert discovered in runtime.get_available_snapshot()

    result = await runtime.refresh(replace(options, cancel=controller))
    assert result.aborted is True
    assert len(requested) > 1
    assert runtime.get_model("openai", discovered.id) == discovered
    assert discovered in runtime.get_available_snapshot()


async def _seed_stale_oauth_login(credentials: InMemoryCredentialStore, provider_id: str) -> None:
    async def seed(_current):
        return OAuthCredential(access="expired", refresh="revoked", expires=0)

    await credentials.modify(provider_id, seed)


@pytest.mark.tonio
async def test_fetches_the_pi_dev_catalog_without_refreshing_a_stale_oauth_login():
    calls = []

    async def fetch(url, _headers, _cancel):
        calls.append(url)
        return CatalogResponse(
            status=200,
            headers={"content-type": "application/json"},
            body=json.dumps({"dynamic": model_dict("dynamic")}),
        )

    oauth_refreshes: list = []

    async def oauth_refresh(credential, _cancel):
        oauth_refreshes.append(credential)
        raise Exception("invalid_grant")

    async def login(_interaction, _options=None):
        raise Exception("not used")

    async def to_auth(credential):
        return ModelAuth(api_key=credential.access)

    # pi spreads builtinProvider() and replaces its auth with an OAuth one.
    base = create_provider(
        id="test-provider",
        auth=ProviderAuth(oauth=OAuthAuth(name="Test OAuth", login=login, refresh=oauth_refresh, to_auth=to_auth)),
        models=[make_model("test-provider", "static")],
        api=UnusedStreams(),
    )
    provider = with_remote_catalog(base, fetch=fetch)
    credentials = InMemoryCredentialStore()
    await _seed_stale_oauth_login(credentials, provider.id)
    models = create_models(credentials=credentials, models_store=InMemoryModelsStore())
    models.set_provider(provider)

    assert (await models.refresh(ModelsRefreshOptions(force=True))).errors == {}
    assert oauth_refreshes == []
    assert len(calls) == 1
    assert [entry.id for entry in provider.get_models()] == ["static", "dynamic"]


@pytest.mark.tonio
async def test_personalized_catalogs_keep_the_credential_refresh_of_the_wrapped_provider():
    """PiDrei-only: `PersonalizedCatalogProvider` subclasses `RemoteCatalogProvider`
    here, while pi's `withPersonalizedCatalog` spreads the wrapped provider. It
    must not inherit "configured": `personalize` reads `context.credential`."""

    async def fetch(_url, _headers, _cancel):
        return CatalogResponse(status=404, headers={}, body="not found")

    credentials_seen: list = []

    async def personalize(catalog, context):
        credentials_seen.append(context.credential)
        return catalog

    async def resolve(_ctx, credential, _cancel):
        return AuthResult(auth=ModelAuth(api_key=credential.key if credential is not None else None))

    base = create_provider(
        id="test-provider",
        auth=ProviderAuth(api_key=ApiKeyAuth(name="Test", resolve=resolve)),
        models=[make_model("test-provider", "static")],
        api=UnusedStreams(),
    )
    provider = with_personalized_catalog(base, personalize, fetch=fetch)
    credentials = InMemoryCredentialStore()

    async def seed(_current):
        return ApiKeyCredential(key="user-key")

    await credentials.modify(provider.id, seed)
    models = create_models(credentials=credentials, models_store=InMemoryModelsStore())
    models.set_provider(provider)

    assert (await models.refresh(ModelsRefreshOptions(force=True))).errors == {}
    assert [credential.key for credential in credentials_seen] == ["user-key"]


# personalized catalog provider

IMAGE_MODEL = ImageModel(
    id="image",
    name="image",
    api="openrouter-chat-images",
    provider="test-provider",
    base_url="https://example.test/v1",
    input=["text"],
    output=["image"],
    cost=ModelCost(input=0, output=0, cache_read=0, cache_write=0),
)


@pytest.mark.tonio
async def test_keeps_the_saved_list_and_saves_nothing_when_personalization_fails():
    # Saving the catalog without personalization would replace the key's list with every model.
    async def fetch(_url, _headers, _cancel):
        return CatalogResponse(status=404, headers={}, body="not found")

    store = InMemoryModelsStore()
    saved = ModelsStoreEntry(models=[make_model("test-provider", "allowed")], checked_at=1)
    await store.write("test-provider", saved)

    async def personalize(_catalog, _context):
        raise RuntimeError("user models request failed")

    provider = with_personalized_catalog(builtin_provider(), personalize, fetch=fetch)

    with pytest.raises(RuntimeError, match="user models request failed"):
        await refresh_provider(provider, store)
    assert [entry.id for entry in provider.get_models()] == ["allowed"]
    assert await store.read(provider.id) == saved


@pytest.mark.tonio
async def test_restores_a_saved_list_as_is_and_falls_back_to_the_builtin_models_only_when_it_is_empty():
    async def fetch(_url, _headers, _cancel):
        raise AssertionError("not used offline")

    async def personalize(_catalog, _context):
        raise AssertionError("not used offline")

    store = InMemoryModelsStore()
    provider = with_personalized_catalog(builtin_provider(), personalize, fetch=fetch)

    # pidrei versions before per-key lists stored the plain pi.dev catalog here, and saved an empty
    # list after a missing pi.dev catalog or a failed first request. Only such an entry can be empty.
    await store.write(provider.id, ModelsStoreEntry(models=[], checked_at=1))
    await refresh_provider(provider, store, allow_network=False)
    assert [entry.id for entry in provider.get_models()] == ["static"]

    # A key that may use no chat models keeps its image models and shows no chat models.
    await store.write(provider.id, ModelsStoreEntry(models=[IMAGE_MODEL], checked_at=1))
    await refresh_provider(provider, store, allow_network=False)
    assert provider.get_models() == []
    assert [entry.id for entry in provider.get_all_models()] == ["image"]


async def _unused_personalize(_catalog, _context):
    raise AssertionError("not used offline")


async def _unused_fetch(_url, _headers, _cancel):
    raise AssertionError("not used offline")


# pidrei-only: pi's wrappers spread the wrapped provider; these copy its members one by one, and a
# list left out would send a models.json model to the generic implementation of its api.
@pytest.mark.parametrize(
    "wrap",
    [
        lambda provider: with_remote_catalog(provider, fetch=_unused_fetch),
        lambda provider: with_personalized_catalog(provider, _unused_personalize, fetch=_unused_fetch),
    ],
    ids=["remote", "personalized"],
)
def test_passes_the_wrapped_providers_api_lists_through(wrap):
    provider = create_provider(
        id="test-provider",
        auth=ProviderAuth(),
        models=[],
        api={"test-chat": UnusedStreams()},
        images={"test-images": object()},
        classifiers={"test-classifier": object()},
    )
    wrapped = wrap(provider)
    assert (wrapped.chat_apis, wrapped.image_apis, wrapped.classifier_apis) == (
        ("test-chat",),
        ("test-images",),
        ("test-classifier",),
    )


@pytest.mark.tonio
async def test_restores_image_models_saved_by_pidrei_1_7_0_with_the_chat_completions_image_api():
    # pidrei 1.7.0.x saved chat completions image models as openrouter-images, which now means POST /images.
    store = InMemoryModelsStore()
    provider = with_personalized_catalog(builtin_provider(), _unused_personalize, fetch=_unused_fetch)
    old_image_model = replace(IMAGE_MODEL, api="openrouter-images")

    await store.write(
        provider.id, ModelsStoreEntry(models=[make_model("test-provider", "allowed"), old_image_model], checked_at=1)
    )
    await refresh_provider(provider, store, allow_network=False)
    assert provider.get_all_models() == [make_model("test-provider", "allowed"), IMAGE_MODEL]


@pytest.mark.tonio
async def test_restores_a_list_saved_after_the_rename_unchanged_keeping_openrouter_images_for_post_images():
    store = InMemoryModelsStore()
    provider = with_personalized_catalog(builtin_provider(), _unused_personalize, fetch=_unused_fetch)
    images_endpoint_model = replace(IMAGE_MODEL, id="images-endpoint", api="openrouter-images")

    await store.write(provider.id, ModelsStoreEntry(models=[IMAGE_MODEL, images_endpoint_model], checked_at=1))
    await refresh_provider(provider, store, allow_network=False)
    assert provider.get_all_models() == [IMAGE_MODEL, images_endpoint_model]


@pytest.mark.tonio
async def test_migrates_a_pre_rename_remote_catalog_so_it_does_not_overwrite_chat_image_models_with_openrouter_images():
    old_image_model = replace(IMAGE_MODEL, api="openrouter-images")

    async def fetch(_url, _headers, _cancel):
        return CatalogResponse(
            status=200,
            headers={"last-modified": "Tue, 01 Dec 2026 12:00:00 GMT"},
            body=json.dumps([model_dict("remote"), model_to_dict(old_image_model)]),
        )

    async def personalize(catalog, _context):
        return catalog

    store = InMemoryModelsStore()
    provider = with_personalized_catalog(builtin_provider(), personalize, fetch=fetch)

    await refresh_provider(provider, store, allow_network=True)
    expected = [make_model("test-provider", "static"), make_model("test-provider", "remote"), IMAGE_MODEL]
    assert provider.get_all_models() == expected
    assert (await store.read(provider.id)).models == expected
