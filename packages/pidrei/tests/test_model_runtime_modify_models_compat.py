"""Partial mirror of pi coding-agent test/model-runtime-modify-models-compat.test.ts.

Holds the 1.0.0 case (#9962) and the 1.11.0 scoped-refresh case; the rest of
the suite is a PARITY GAP.
"""

import json

import pytest
import tonio.colored as tonio

from pidrei.core.auth_storage import AuthStorage
from pidrei.core.model_runtime import ModelRuntime
from pidrei_ai.auth.types import ModelAuth, OAuthAuth, OAuthCredential, ProviderAuth
from pidrei_ai.models_store import InMemoryModelsStore
from pidrei_ai.registry import ModelsRefreshOptions
from pidrei_utils import clock
from pidrei_utils.cancel import CancelToken

from .model_runtime_helpers import UnusedStreams, make_model


class GatedCredentials:
    """The in-memory store, with `list()` held while `gate` is set. The
    availability refresh that registration requests reads `list()`, so the
    test sees the snapshot registration published before that refresh lands."""

    def __init__(self, store: AuthStorage) -> None:
        self._store = store
        self.gate: tonio.Event | None = None

    def read(self, provider_id, options=None):
        return self._store.read(provider_id, options)

    async def list(self, options=None):
        if self.gate is not None:
            await self.gate.wait(5)
        return await self._store.list(options)

    def modify(self, provider_id, fn, options=None):
        return self._store.modify(provider_id, fn, options)

    def delete(self, provider_id, options=None):
        return self._store.delete(provider_id, options)


class NativeProvider(UnusedStreams):
    def __init__(self) -> None:
        self.id = "extension-native"
        self.name = "Extension Native"
        self.base_url = None
        self.headers = None
        self.filter_models = None
        self.chat_apis = self.image_apis = self.classifier_apis = None
        self.refresh_models_auth = None
        self.has_dynamic_models = False
        self._model = make_model("extension-native", "native")

        async def unused(*_args):
            raise RuntimeError("unused")

        async def refresh(credential, _cancel):
            return credential

        async def to_auth(credential):
            return ModelAuth(api_key=credential.access)

        self.auth = ProviderAuth(oauth=OAuthAuth(name="Native OAuth", login=unused, refresh=refresh, to_auth=to_auth))

    def get_models(self):
        return [self._model]


@pytest.mark.tonio
async def test_keeps_only_previously_available_ids_with_current_definitions_after_a_cancelled_scoped_refresh(tmp_path):
    models_path = tmp_path / "models.json"

    def write_catalog(base_url: str, ids: list[str]) -> None:
        gateway = {
            "baseUrl": base_url,
            "api": "openai-completions",
            "apiKey": "test-key",
            "models": [{"id": id} for id in ids],
        }
        models_path.write_text(json.dumps({"providers": {"gateway": gateway}}))

    write_catalog("https://old.example/v1", ["removed", "kept"])
    runtime = await ModelRuntime(
        credentials=AuthStorage.in_memory(), models_store=InMemoryModelsStore(), models_path=str(models_path)
    )

    def available() -> list[tuple[str, str]]:
        return [(m.id, m.base_url) for m in runtime.get_available_snapshot() if m.provider == "gateway"]

    assert [id for id, _ in available()] == ["removed", "kept"]

    write_catalog("https://new.example/v1", ["kept", "added"])
    # pi aborts right after calling refresh(), before its first await settles; here the token is
    # cancelled before the call, which reaches the same state.
    controller = CancelToken()
    controller.cancel()
    result = await runtime.refresh(ModelsRefreshOptions(providers=["gateway"], allow_network=False, cancel=controller))
    assert result.aborted is True
    assert [m.id for m in runtime.get_models("gateway")] == ["kept", "added"]
    assert available() == [("kept", "https://new.example/v1")]

    await runtime.refresh(ModelsRefreshOptions(providers=["gateway"], allow_network=False))
    assert [id for id, _ in available()] == ["kept", "added"]


# Regression for #9962: initial model selection reads the snapshot before the async refresh finishes.
@pytest.mark.tonio
async def test_marks_a_native_provider_with_a_stored_credential_as_configured_when_it_registers():
    credentials = GatedCredentials(
        AuthStorage.in_memory(
            {
                "extension-native": OAuthCredential(
                    access="access", refresh="refresh", expires=clock.now_ms() + 3_600_000
                )
            }
        )
    )
    runtime = await ModelRuntime(credentials=credentials, models_path=None, allow_model_network=False)
    gate = credentials.gate = tonio.Event()
    try:
        runtime.register_native_provider(NativeProvider())

        assert runtime.has_configured_auth("extension-native") is True
        assert runtime.is_using_oauth("extension-native") is True
        assert "extension-native/native" in [f"{m.provider}/{m.id}" for m in runtime.get_available_snapshot()]
    finally:
        credentials.gate = None
        gate.set()
    await runtime.refresh(ModelsRefreshOptions(allow_network=False))
    assert runtime.has_configured_auth("extension-native") is True
