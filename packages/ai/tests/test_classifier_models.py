"""Mirror of pi's classifier-models.test.ts.

pi injects `options.fetch`; here the one POST is stubbed at
`json_request._JsonRequestClient` (tests/system_one_helpers.py).
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from pidrei_ai.auth.credential_store import InMemoryCredentialStore
from pidrei_ai.auth.types import (
    ApiKeyAuth,
    ApiKeyCredential,
    AuthResult,
    ModelAuth,
    OAuthCredential,
    ProviderAuth,
)
from pidrei_ai.classifier_api_registry import get_classifier_api_provider
from pidrei_ai.images_api_registry import get_images_api_provider
from pidrei_ai.providers.all import (
    builtin_models,
    get_all_builtin_models,
    get_builtin_classifier_model,
    get_builtin_classifier_models,
)
from pidrei_ai.registry import RefreshModelsContext, create_models, create_provider, get_model_type
from pidrei_ai.types import (
    ClassifierBoolAnswer,
    ClassifierBoolQuestion,
    ClassifierContext,
    ClassifierModel,
    ClassifierOptions,
    ClassifierResult,
    ImageContent,
    Model,
    ModelCost,
    SystemOneCompat,
)
from pidrei_ai.utils.event_stream import AssistantMessageEventStream
from pidrei_utils import clock
from pidrei_utils.cancel import CancelToken
from tests.system_one_helpers import respond_json, stub_system_one


def classifier_model(provider: str, id: str) -> ClassifierModel:
    return ClassifierModel(
        id=id,
        name=id,
        api="test-classifier",
        provider=provider,
        base_url="https://example.test/v1",
        input=["text"],
        cost=ModelCost(),
        context_window=1000,
    )


def chat_model(provider: str, id: str) -> Model:
    return Model(
        id=id,
        name=id,
        api="test-chat",
        provider=provider,
        base_url="https://example.test/v1",
        reasoning=False,
        input=["text"],
        cost=ModelCost(),
        context_window=1000,
        max_tokens=100,
    )


def _no_auth() -> ProviderAuth:
    async def resolve(_ctx, _credential, _cancel):
        return AuthResult(auth=ModelAuth())

    return ProviderAuth(api_key=ApiKeyAuth(name="Test", resolve=resolve))


def _chat_streams() -> SimpleNamespace:
    return SimpleNamespace(
        stream=lambda *_args: AssistantMessageEventStream(),
        stream_simple=lambda *_args: AssistantMessageEventStream(),
    )


CONTEXT = ClassifierContext(
    state={"text": "yes"},
    questions={
        "approved": ClassifierBoolQuestion(
            instructions="Does this express approval?", criteria={"true": "Approval", "false": "No approval"}
        )
    },
)


def test_lists_the_classifier_and_image_apis_a_created_provider_implements():
    async def unused(_model, _context, _options=None):
        raise RuntimeError("not used")

    provider = create_provider(
        id="lister",
        auth=ProviderAuth(),
        models=[],
        classifiers={"test-classifier": SimpleNamespace(classify=unused), "unset-classifier": None},
    )
    assert provider.classifier_apis == ("test-classifier",)
    assert provider.image_apis is None

    painter = create_provider(
        id="painter",
        auth=ProviderAuth(),
        models=[],
        images={"test-images": SimpleNamespace(generate_images=unused), "unset-images": None},
    )
    assert painter.image_apis == ("test-images",)
    assert painter.classifier_apis is None
    assert painter.chat_apis is None


@pytest.mark.tonio
async def test_lists_the_chat_apis_of_a_created_provider_map_keys_or_a_single_implementations_creation_time_models():
    mapped = create_provider(
        id="mapped", auth=ProviderAuth(), models=[], api={"test-chat": _chat_streams(), "unset-chat": None}
    )
    assert mapped.chat_apis == ("test-chat",)

    async def fetch_models(_context):
        return [replace(chat_model("single", "d"), api="other-chat")]

    single = create_provider(
        id="single",
        auth=ProviderAuth(),
        models=[chat_model("single", "a"), chat_model("single", "b"), classifier_model("single", "c")],
        api=_chat_streams(),
        fetch_models=fetch_models,
    )
    assert single.chat_apis == ("test-chat",)

    async def publish(publication):
        if publication.update is not None:
            publication.update()
        return True

    # A catalog refresh adds models but not apis: the list says what the code was built for.
    await single.refresh_models(RefreshModelsContext(publish=publish, allow_network=True, cancel=CancelToken()))
    assert "d" in [model.id for model in single.get_models()]
    assert single.chat_apis == ("test-chat",)


def test_registers_every_built_in_classifier_and_image_api_in_the_registries():
    """pi's list also has `llama-cpp-classify`, `pi-decision` and `pi-image`, which are not ported."""
    for api in ("typesafe-system-one", "cloudflare-workers-ai-system-one", "openai-decisions"):
        provider = get_classifier_api_provider(api)
        assert provider is not None, api
        assert provider.api == api
    for api in ("openrouter-chat-images", "openrouter-images"):
        provider = get_images_api_provider(api)
        assert provider is not None, api
        assert provider.api == api


@pytest.mark.tonio
async def test_keeps_chat_and_classifier_entries_with_the_same_provider_and_id_separate():
    chat = chat_model("test", "shared")
    classifier = classifier_model("test", "shared")

    async def classify(model, _context, _options=None):
        return ClassifierResult(
            api=model.api,
            provider=model.provider,
            model=model.id,
            answers={"approved": ClassifierBoolAnswer(probability=0.9)},
            stop_reason="stop",
            timestamp=0,
        )

    provider = create_provider(
        id="test",
        auth=_no_auth(),
        models=[chat, classifier],
        api={"test-chat": _chat_streams()},
        classifiers={"test-classifier": SimpleNamespace(classify=classify)},
    )
    models = create_models()
    models.set_provider(provider)

    listed_chat = models.get_model("test", "shared")
    assert get_model_type(listed_chat) == "chat"
    assert models.get_model_of_type("classifier", "test", "shared").type == "classifier"
    assert models.get_models_of_type("classifier") == [classifier]
    assert len(models.get_all_models()) == 2
    assert await models.get_available_of_type("classifier") == [classifier]
    assert (await models.classify(classifier, CONTEXT)).answers["approved"] == ClassifierBoolAnswer(probability=0.9)


@pytest.mark.tonio
async def test_rejects_chat_models_at_the_classifier_entry_point_at_runtime():
    chat = chat_model("test", "chat")
    models = create_models()
    models.set_provider(create_provider(id="test", auth=_no_auth(), models=[chat], api=_chat_streams()))

    result = await models.classify(chat, CONTEXT)
    assert result.stop_reason == "error"
    assert "is not a classifier model" in result.error_message


def test_exposes_jev_only_through_classifier_catalog_accessors():
    jev = get_builtin_classifier_model("typesafe", "jev-latest")
    assert jev is not None
    assert (jev.type, jev.api, jev.provider, jev.context_window) == (
        "classifier",
        "typesafe-system-one",
        "typesafe",
        64000,
    )
    assert get_builtin_classifier_models("typesafe") == [jev]
    assert get_all_builtin_models("typesafe") == [jev]

    models = builtin_models()
    assert models.get_model("typesafe", "jev-latest") is None
    assert models.get_model_of_type("classifier", "typesafe", "jev-latest") == jev


@pytest.mark.tonio
@pytest.mark.parametrize(
    ("provider", "id", "url"),
    [
        ("vercel-ai-gateway", "typesafe-ai/jev", "https://ai-gateway.vercel.sh/typesafe/v1/systemone"),
        ("opencode", "jev-1.13", "https://opencode.ai/inference/systemone/v1/systemone"),
        ("opencode-go", "jev-1.14", "https://opencode.ai/inference/go/systemone/v1/systemone"),
        # #12712
        ("baseten", "decision-models/baseten-elephant-9b-latest", "https://inference.baseten.co/v1/systemone"),
    ],
)
async def test_routes_to_its_typesafe_compatible_endpoint(provider, id, url):
    models = builtin_models()
    jev = models.get_model_of_type("classifier", provider, id)
    assert jev is not None, f"missing {provider} classifier {id}"
    assert jev.api == "typesafe-system-one"
    assert models.get_model(provider, id) is None

    with stub_system_one(
        respond_json({"model": id, "answers": {"approved": {"type": "noul", "noul": 0.8}}})
    ) as requests:
        result = await models.classify(jev, CONTEXT, ClassifierOptions(api_key="secret"))

    assert [(request.url, request.headers["authorization"]) for request in requests] == [(url, "Bearer secret")]
    assert requests[0].payload["model"] == id
    assert requests[0].payload["state"] == CONTEXT.state
    assert result.stop_reason == "stop"
    assert result.answers["approved"] == ClassifierBoolAnswer(probability=0.8)


@pytest.mark.tonio
async def test_rejects_images_for_classifier_models_without_image_input_before_calling_the_provider():
    classifier = classifier_model("test", "text-only")
    calls: list[ClassifierContext] = []

    async def classify(model, context, _options=None):
        calls.append(context)
        return ClassifierResult(
            api=model.api, provider=model.provider, model=model.id, answers={}, stop_reason="stop", timestamp=0
        )

    models = create_models()
    models.set_provider(
        create_provider(
            id="test",
            auth=_no_auth(),
            models=[classifier],
            classifiers={"test-classifier": SimpleNamespace(classify=classify)},
        )
    )

    image = ImageContent(data="aW1hZ2U=", mime_type="image/png")
    result = await models.classify(classifier, replace(CONTEXT, images=[image]))
    without_images = await models.classify(classifier, replace(CONTEXT, images=[]))

    assert result.stop_reason == "error"
    assert result.error_message == "Model test/text-only does not accept image input"
    assert without_images.stop_reason == "stop"
    assert len(calls) == 1


@pytest.mark.tonio
async def test_routes_openai_gpt_6_luna_through_the_decisions_api_with_images():
    models = builtin_models()
    luna = models.get_model_of_type("classifier", "openai", "gpt-6-luna")
    assert luna is not None, "missing OpenAI Decisions model"
    assert (luna.api, luna.input, luna.context_window) == ("openai-decisions", ["text", "image"], 922000)
    # The chat entry with the same id stays separate.
    assert models.get_model("openai", "gpt-6-luna").api == "openai-responses"

    image = ImageContent(data="aW1hZ2U=", mime_type="image/png")
    with stub_system_one(
        respond_json({"answers": [{"type": "predicate", "name": "approved", "probability": 0.8}]})
    ) as requests:
        result = await models.classify(luna, replace(CONTEXT, images=[image]), ClassifierOptions(api_key="secret"))

    assert [request.url for request in requests] == ["https://api.openai.com/v1/decisions"]
    assert result.stop_reason == "stop"
    assert result.answers["approved"] == ClassifierBoolAnswer(probability=0.8)


@pytest.mark.tonio
async def test_lists_openai_decisions_models_only_for_api_key_credentials():
    async def api_key(_current):
        return ApiKeyCredential(key="secret")

    async def oauth(_current):
        return OAuthCredential(access="access", refresh="refresh", expires=clock.now_ms() + 3_600_000)

    api_key_store = InMemoryCredentialStore()
    await api_key_store.modify("openai", api_key)
    oauth_store = InMemoryCredentialStore()
    await oauth_store.modify("openai", oauth)

    with_api_key = builtin_models(credentials=api_key_store)
    with_oauth = builtin_models(credentials=oauth_store)

    assert [model.id for model in await with_api_key.get_available_of_type("classifier", "openai")] == ["gpt-6-luna"]
    assert await with_oauth.get_available_of_type("classifier", "openai") == []
    # Chat models stay available with ChatGPT OAuth.
    assert any(model.id == "gpt-6-luna" for model in await with_oauth.get_available("openai"))


def _lower_headers(headers: dict[str, str]) -> dict[str, str]:
    # pi reads them back through `Headers`, which ignores case.
    return {key.lower(): value for key, value in headers.items()}


@pytest.mark.tonio
async def test_routes_github_copilot_microsoft_decision_1_to_the_accounts_v1_systemone_endpoint():
    async def oauth(_current):
        return OAuthCredential(
            access="tid=test;exp=9999999999;proxy-ep=proxy.enterprise.githubcopilot.com;",
            refresh="refresh",
            expires=clock.now_ms() + 3_600_000,
            extra={"availableModelIds": ["gpt-6-luna"], "availableClassifierModelIds": ["microsoft-decision-1"]},
        )

    credentials = InMemoryCredentialStore()
    await credentials.modify("github-copilot", oauth)
    models = builtin_models(credentials=credentials)
    decision = models.get_model_of_type("classifier", "github-copilot", "microsoft-decision-1")
    assert decision is not None, "missing GitHub Copilot decision model"
    assert (decision.api, decision.base_url, decision.input, decision.context_window) == (
        "typesafe-system-one",
        "https://api.individual.githubcopilot.com",
        ["text"],
        32768,
    )
    assert models.get_model("github-copilot", "microsoft-decision-1") is None
    assert await models.get_available_of_type("classifier", "github-copilot") == [decision]

    with stub_system_one(respond_json({"answers": {"approved": {"type": "noul", "noul": 0.8}}})) as requests:
        result = await models.classify(decision, CONTEXT)

    assert [request.url for request in requests] == ["https://api.enterprise.githubcopilot.com/v1/systemone"]
    headers = _lower_headers(requests[0].headers)
    assert headers["authorization"] == "Bearer tid=test;exp=9999999999;proxy-ep=proxy.enterprise.githubcopilot.com;"
    # Copilot rejects requests without an editor version.
    assert headers.get("editor-version")
    assert headers["copilot-integration-id"] == "vscode-chat"
    assert result.stop_reason == "stop"
    assert result.answers["approved"] == ClassifierBoolAnswer(probability=0.8)


# #12395
@pytest.mark.tonio
async def test_routes_github_copilot_gpt_6_luna_decisions_to_the_accounts_v1_decisions_endpoint_with_images():
    async def oauth(_current):
        return OAuthCredential(
            access="tid=test;exp=9999999999;proxy-ep=proxy.business.githubcopilot.com;",
            refresh="refresh",
            expires=clock.now_ms() + 3_600_000,
            extra={"availableModelIds": ["gpt-6-luna"], "availableClassifierModelIds": ["gpt-6-luna-decisions"]},
        )

    credentials = InMemoryCredentialStore()
    await credentials.modify("github-copilot", oauth)
    models = builtin_models(credentials=credentials)
    luna = models.get_model_of_type("classifier", "github-copilot", "gpt-6-luna-decisions")
    assert luna is not None, "missing GitHub Copilot GPT-6 Luna Decisions model"
    assert (luna.api, luna.input, luna.context_window) == ("openai-decisions", ["text", "image"], 872000)
    # Microsoft-Decision-1 is not in this account's catalog.
    assert await models.get_available_of_type("classifier", "github-copilot") == [luna]
    assert [model.id for model in await models.get_available("github-copilot")] == ["gpt-6-luna"]

    image = ImageContent(data="aW1hZ2U=", mime_type="image/png")
    with stub_system_one(
        respond_json({"answers": [{"type": "predicate", "name": "approved", "probability": 0.8}]})
    ) as requests:
        result = await models.classify(luna, replace(CONTEXT, images=[image]))

    assert [request.url for request in requests] == ["https://api.business.githubcopilot.com/v1/decisions"]
    headers = _lower_headers(requests[0].headers)
    assert headers["authorization"] == "Bearer tid=test;exp=9999999999;proxy-ep=proxy.business.githubcopilot.com;"
    assert headers["copilot-integration-id"] == "vscode-chat"
    assert result.stop_reason == "stop"
    assert result.answers["approved"] == ClassifierBoolAnswer(probability=0.8)


@pytest.mark.tonio
async def test_lists_every_github_copilot_classifier_for_credentials_without_a_recorded_classifier_catalog():
    async def oauth(_current):
        return OAuthCredential(
            access="tid=test;exp=9999999999;proxy-ep=proxy.individual.githubcopilot.com;",
            refresh="refresh",
            expires=clock.now_ms() + 3_600_000,
            extra={"availableModelIds": ["gpt-6-luna"]},
        )

    credentials = InMemoryCredentialStore()
    await credentials.modify("github-copilot", oauth)
    models = builtin_models(credentials=credentials)
    assert sorted(model.id for model in await models.get_available_of_type("classifier", "github-copilot")) == [
        "gpt-6-luna-decisions",
        "microsoft-decision-1",
    ]
    assert [model.id for model in await models.get_available("github-copilot")] == ["gpt-6-luna"]


@pytest.mark.tonio
async def test_adds_the_system_one_version_prefix_to_the_github_copilot_catalog_base_url():
    models = builtin_models()
    decision = models.get_model_of_type("classifier", "github-copilot", "microsoft-decision-1")
    assert decision is not None, "missing GitHub Copilot decision model"
    with stub_system_one(respond_json({"answers": {"approved": {"type": "noul", "noul": 0.8}}})) as requests:
        await models.classify(decision, CONTEXT, ClassifierOptions(api_key="secret"))
    assert [request.url for request in requests] == ["https://api.individual.githubcopilot.com/v1/systemone"]


def test_routes_openrouter_classifier_models_through_the_system_one_api():
    models = builtin_models()
    for model in get_builtin_classifier_models("openrouter"):
        assert (model.api, model.base_url) == ("typesafe-system-one", "https://openrouter.ai/api/v1")
        # Explicit, so images keep OpenRouter's form when the base URL is overridden.
        assert model.compat == SystemOneCompat(image_input="state-image-urls", send_image_opt_in_header=False)
        assert models.get_model("openrouter", model.id) is None
        assert models.get_model_of_type("classifier", "openrouter", model.id) == model
