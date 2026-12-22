"""Mirror of pi coding-agent test/provider-composer-routing.test.ts.

pi lets its built-in openai-completions implementation fail against a closed
loopback port; here `options.fetch` fails the request, which also shows that
the request got there.
"""

import importlib
import json

import pytest

from pidrei.core.auth_storage import AuthStorage
from pidrei.core.model_runtime import ModelRuntime
from pidrei_ai.auth.types import ApiKeyAuth, AuthResult, ModelAuth, ProviderAuth
from pidrei_ai.models_store import InMemoryModelsStore
from pidrei_ai.registry import ModelsRefreshOptions, create_provider
from pidrei_ai.types import AssistantMessage, Context, DoneEvent, SimpleStreamOptions, TextContent, Usage
from pidrei_ai.utils.event_stream import AssistantMessageEventStream


class _RecordingStreams:
    """A chat implementation that records the models it streams and answers at once."""

    def __init__(self):
        self.calls: list[str] = []

    def stream_simple(self, model, _context, _options=None):
        self.calls.append(model.id)
        stream = AssistantMessageEventStream()
        message = AssistantMessage(
            content=[TextContent(text="from base")],
            api=model.api,
            provider=model.provider,
            model=model.id,
            usage=Usage(),
            stop_reason="stop",
            timestamp=0,
        )
        stream.push(DoneEvent(reason="stop", message=message))
        stream.end(message)
        return stream

    stream = stream_simple


class _UnlistedProvider(_RecordingStreams):
    """pi's provider object literal: no models and no api lists."""

    has_dynamic_models = False

    def __init__(self):
        super().__init__()
        self.id = "native"
        self.name = "native"
        self.base_url = None
        self.headers = None
        self.auth = _auth()
        self.get_all_models = None
        self.filter_models = None
        self.filter_all_models = None
        self.refresh_models_auth = None
        self.chat_apis = self.image_apis = self.classifier_apis = None
        self.generate_images = None
        self.classify = None

    def get_models(self):
        return []


def _auth() -> ProviderAuth:
    async def resolve(_ctx, _credential, _cancel):
        return AuthResult(auth=ModelAuth(), source="test")

    return ProviderAuth(api_key=ApiKeyAuth(name="Key", resolve=resolve))


async def _create_runtime(tmp_path, providers: dict) -> ModelRuntime:
    models_path = tmp_path / "models.json"
    models_path.write_text(json.dumps({"providers": providers}), encoding="utf-8")
    return await ModelRuntime(
        credentials=AuthStorage.in_memory(),
        models_store=InMemoryModelsStore(),
        models_path=str(models_path),
        allow_model_network=False,
    )


async def _create_native_runtime(tmp_path, provider) -> ModelRuntime:
    """A runtime whose models.json adds the chat model `local` on openai-completions to provider `native`."""
    runtime = await _create_runtime(
        tmp_path,
        {"native": {"baseUrl": "http://127.0.0.1:9/v1", "models": [{"id": "local", "api": "openai-completions"}]}},
    )
    runtime.register_native_provider(provider)
    # Drain the detached full refresh the registration requested.
    await runtime.refresh(ModelsRefreshOptions(allow_network=False))
    return runtime


@pytest.mark.tonio
async def test_uses_the_base_provider_for_a_chat_api_it_lists_also_before_it_has_a_model_on_it(tmp_path):
    # A provider that starts with no models: its own client must still serve a models.json model on its api.
    streams = _RecordingStreams()
    runtime = await _create_native_runtime(
        tmp_path, create_provider(id="native", auth=_auth(), models=[], api={"openai-completions": streams})
    )

    result = await runtime.complete_simple(runtime.get_model("native", "local"), Context(messages=[]))

    assert result.error_message is None
    assert streams.calls == ["local"]


@pytest.mark.tonio
async def test_routes_as_before_for_a_base_provider_that_lists_no_chat_apis(tmp_path):
    # Without a list or a model on the api, the model goes to pidrei-ai's openai-completions implementation.
    provider = _UnlistedProvider()
    runtime = await _create_native_runtime(tmp_path, provider)
    urls: list[str] = []

    async def fetch(request, *, env=None):
        urls.append(str(request.url))
        raise RuntimeError("connection refused")

    result = await runtime.complete_simple(
        runtime.get_model("native", "local"),
        Context(messages=[]),
        SimpleStreamOptions(api_key="test", fetch=fetch),
    )

    assert provider.calls == []
    assert urls == ["http://127.0.0.1:9/v1/chat/completions"]
    assert result.stop_reason == "error"


# PiDrei-only: pi's chat registry is filled in compat.ts, which is not ported; a missing entry in
# the composer's table made every request on that api fail with "No API provider registered".
@pytest.mark.tonio
@pytest.mark.parametrize(
    "api",
    [
        "anthropic-messages",
        "openai-completions",
        "openai-responses",
        "openai-codex-responses",
        "azure-openai-responses",
        "google-generative-ai",
        "google-vertex",
        "google-interactions",
        "mistral-conversations",
        "bedrock-converse-stream",
    ],
)
async def test_streams_a_custom_provider_through_the_built_in_adapter_of_its_api(tmp_path, monkeypatch, api):
    streams = _RecordingStreams()
    adapter = importlib.import_module(f"pidrei_ai.api.{api.replace('-', '_')}")
    monkeypatch.setattr(adapter, "stream_simple", lambda *args, into=None: streams.stream_simple(*args))
    runtime = await _create_runtime(
        tmp_path,
        {"proxy": {"baseUrl": "https://proxy.test/v1", "apiKey": "key", "api": api, "models": [{"id": "model"}]}},
    )
    assert runtime.get_error() is None

    result = await runtime.complete_simple(runtime.get_model("proxy", "model"), Context(messages=[]))

    assert result.error_message is None
    assert streams.calls == ["model"]
