"""Mirror of pi coding-agent test/model-runtime-classifiers.test.ts.

pi passes `options.fetch`; here the System One POST is stubbed at
`json_request._JsonRequestClient`.
"""

import contextlib
import json
from dataclasses import dataclass, replace

import pytest

from pidrei.core.auth_storage import AuthStorage
from pidrei.core.model_runtime import ModelRuntime
from pidrei_ai.api import json_request
from pidrei_ai.models_store import InMemoryModelsStore
from pidrei_ai.types import (
    ClassifierBoolAnswer,
    ClassifierBoolQuestion,
    ClassifierContext,
    ClassifierOptions,
    ImageContent,
    ProviderResponse,
    SystemOneCompat,
)


CONTEXT = ClassifierContext(
    state={"text": "Looks good"},
    questions={
        "approved": ClassifierBoolQuestion(
            instructions="Does this express approval?", criteria={"true": "Approval", "false": "No approval"}
        )
    },
)

IMAGE = ImageContent(data="cG5n", mime_type="image/png")


@dataclass(slots=True)
class _Request:
    url: str
    body: dict
    # Names lower-cased: pi reads them through `new Headers(...)`, which folds case.
    headers: dict[str, str]


@contextlib.contextmanager
def _stub_system_one(body):
    requests: list[_Request] = []

    class _StubClient:
        def __init__(self, env=None, fetch=None):
            pass

        async def post(self, url, payload, headers, _cancel, on_response):
            requests.append(
                _Request(
                    url=url,
                    body=json.loads(json.dumps(payload)),
                    headers={name.lower(): value for name, value in headers.items()},
                )
            )
            # The real client reports the head before it reads the body.
            await on_response(ProviderResponse(status=200, headers={}))
            return 200, {}, json.dumps(body)

    original = json_request._JsonRequestClient
    json_request._JsonRequestClient = _StubClient
    try:
        yield requests
    finally:
        json_request._JsonRequestClient = original


async def _create_runtime(tmp_path=None, models_json: dict | None = None) -> ModelRuntime:
    models_path = None
    if models_json is not None:
        models_path = str(tmp_path / "models.json")
        (tmp_path / "models.json").write_text(json.dumps(models_json))
    return await ModelRuntime(
        credentials=AuthStorage.in_memory(),
        models_store=InMemoryModelsStore(),
        models_path=models_path,
        allow_model_network=False,
    )


async def _capture_image_request(runtime: ModelRuntime, provider: str, id: str) -> _Request:
    """Classifies one image and returns the request the service received."""
    await runtime.set_runtime_api_key(provider, "secret")
    model = runtime.get_model_of_type("classifier", provider, id)
    with _stub_system_one({"answers": {"approved": {"type": "noul", "noul": 0.8}}}) as requests:
        result = await runtime.classify(model, replace(CONTEXT, images=[IMAGE]))
    assert result.stop_reason == "stop"
    assert len(requests) == 1
    return requests[0]


@pytest.mark.tonio
async def test_lists_jev_separately_and_classifies_with_runtime_resolved_auth():
    runtime = await _create_runtime()
    jev = runtime.get_model_of_type("classifier", "typesafe", "jev-latest")
    assert jev is not None
    assert jev.type == "classifier"
    assert runtime.get_model("typesafe", "jev-latest") is None

    unconfigured = await runtime.classify(jev, CONTEXT)
    assert unconfigured.stop_reason == "error"
    assert "not configured" in unconfigured.error_message

    await runtime.set_runtime_api_key("typesafe", "sk-typesafe")
    assert await runtime.get_available_of_type("classifier", "typesafe") == [jev]
    with _stub_system_one({"answers": {"approved": {"type": "noul", "noul": 0.8}}}) as requests:
        result = await runtime.classify(jev, CONTEXT)

    assert requests[0].headers["authorization"] == "Bearer sk-typesafe"
    assert result.answers["approved"] == ClassifierBoolAnswer(probability=0.8)


OPEN_ROUTER_IMAGE_STATE = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,cG5n"}}, CONTEXT.state]


@pytest.mark.tonio
async def test_keeps_openrouters_image_form_when_models_json_routes_openrouter_through_a_proxy(tmp_path):
    runtime = await _create_runtime(
        tmp_path, {"providers": {"openrouter": {"baseUrl": "https://proxy.example.com/v1"}}}
    )

    request = await _capture_image_request(runtime, "openrouter", "typesafe/jev-1.14")

    # OpenRouter answers TypeSafe `assets` with 200 but drops the images.
    assert request.url == "https://proxy.example.com/v1/systemone"
    assert request.body["state"] == OPEN_ROUTER_IMAGE_STATE
    assert "assets" not in request.body
    assert "typesafe-danger-zone-images" not in request.headers


@pytest.mark.tonio
async def test_applies_provider_compat_from_models_json_to_classifier_models(tmp_path):
    runtime = await _create_runtime(
        tmp_path,
        {
            "providers": {
                "typesafe": {
                    "baseUrl": "https://proxy.example.com/v1",
                    "compat": {"imageInput": "state-image-urls", "sendImageOptInHeader": False},
                }
            }
        },
    )

    request = await _capture_image_request(runtime, "typesafe", "jev-latest")

    assert request.url == "https://proxy.example.com/v1/systemone"
    assert request.body["state"] == OPEN_ROUTER_IMAGE_STATE
    assert "typesafe-danger-zone-images" not in request.headers


NOUL_ANSWER = {"answers": {"approved": {"type": "noul", "noul": 0.8}}}


def _home(*models: dict, **provider) -> dict:
    return {
        "providers": {
            "home": {"baseUrl": "http://grace:4000/v1", "apiKey": "home-key", **provider, "models": list(models)}
        }
    }


# pi #12140
@pytest.mark.tonio
async def test_declares_a_classifier_on_a_custom_provider_next_to_a_chat_model_with_the_same_id(tmp_path):
    runtime = await _create_runtime(
        tmp_path,
        _home(
            {"id": "gemma4"},
            {"type": "classifier", "id": "gemma4", "api": "typesafe-system-one", "contextWindow": 32768},
            api="openai-completions",
        ),
    )
    assert runtime.get_error() is None
    assert runtime.get_model("home", "gemma4").api == "openai-completions"
    classifier = runtime.get_model_of_type("classifier", "home", "gemma4")
    assert (classifier.type, classifier.api, classifier.context_window) == ("classifier", "typesafe-system-one", 32768)

    # pidrei-ai's built-in typesafe-system-one implementation serves a provider that has none.
    with _stub_system_one(NOUL_ANSWER) as requests:
        result = await runtime.classify(classifier, CONTEXT)
    assert result.error_message is None
    assert result.answers["approved"] == ClassifierBoolAnswer(probability=0.8)
    assert [(request.url, request.headers["authorization"]) for request in requests] == [
        ("http://grace:4000/v1/systemone", "Bearer home-key")
    ]


# pi #12140
@pytest.mark.tonio
async def test_rejects_an_entry_without_type_on_a_classifier_api(tmp_path):
    runtime = await _create_runtime(tmp_path, _home({"id": "my-jev", "api": "typesafe-system-one"}))
    assert '"typesafe-system-one" is a classifier API. Set "type": "classifier".' in runtime.get_error()


@pytest.mark.tonio
async def test_replaces_a_built_in_classifier_with_an_entry_of_the_same_type_and_id(tmp_path):
    built_in = (await _create_runtime()).get_model_of_type("classifier", "typesafe", "jev-latest")
    runtime = await _create_runtime(
        tmp_path,
        {
            "providers": {
                "typesafe": {
                    "models": [{"type": "classifier", "id": "jev-latest", "name": "Jev (local)", "contextWindow": 1000}]
                }
            }
        },
    )
    replaced = [model for model in runtime.get_models_of_type("classifier", "typesafe") if model.id == "jev-latest"]
    assert len(replaced) == 1
    # api and base_url come from the built-in model it replaces.
    assert (replaced[0].name, replaced[0].api, replaced[0].base_url, replaced[0].context_window) == (
        "Jev (local)",
        built_in.api,
        built_in.base_url,
        1000,
    )


# pi #11223
@pytest.mark.tonio
async def test_applies_classifier_model_overrides_including_headers(tmp_path):
    runtime = await _create_runtime(
        tmp_path,
        {
            "providers": {
                "typesafe": {
                    "classifierModelOverrides": {
                        "jev-latest": {
                            "name": "Jev (renamed)",
                            "contextWindow": 2000,
                            "inputLimits": {"images": {"maxPerRequest": 2}},
                            "headers": {"X-Classifier": "yes"},
                        }
                    }
                }
            }
        },
    )
    jev = runtime.get_model_of_type("classifier", "typesafe", "jev-latest")
    assert (jev.name, jev.context_window) == ("Jev (renamed)", 2000)
    assert jev.input_limits.images.max_per_request == 2

    request = await _capture_image_request(runtime, "typesafe", "jev-latest")
    assert request.headers["x-classifier"] == "yes"


@pytest.mark.tonio
async def test_applies_model_overrides_to_chat_models_only(tmp_path):
    runtime = await _create_runtime(
        tmp_path,
        {
            "providers": {
                "typesafe": {"modelOverrides": {"jev-latest": {"name": "Chat name", "headers": {"X-Chat": "yes"}}}}
            }
        },
    )
    assert runtime.get_error() is None
    assert runtime.get_model_of_type("classifier", "typesafe", "jev-latest").name != "Chat name"

    request = await _capture_image_request(runtime, "typesafe", "jev-latest")
    assert "x-chat" not in request.headers


@pytest.mark.tonio
async def test_requires_api_on_a_new_classifier_entry_and_keeps_it_on_a_replacing_one(tmp_path):
    runtime = await _create_runtime(
        tmp_path,
        {"providers": {"typesafe": {"models": [{"type": "classifier", "id": "jev-next", "contextWindow": 1000}]}}},
    )
    assert 'no "api" specified. Set it on the classifier model.' in runtime.get_error()


@pytest.mark.tonio
async def test_rejects_a_built_in_api_of_another_model_type(tmp_path):
    runtime = await _create_runtime(
        tmp_path, _home({"type": "classifier", "id": "chatty", "api": "openai-completions", "contextWindow": 1000})
    )
    assert '"openai-completions" is a chat API. Remove "type" or set it to "chat".' in runtime.get_error()


@pytest.mark.tonio
async def test_leaves_built_in_classifier_compat_alone_for_provider_compat_without_system_one_fields(tmp_path):
    before = await _create_runtime()
    runtime = await _create_runtime(
        tmp_path,
        {
            "providers": {
                "openai": {"compat": {"supportsStore": False}},
                "typesafe": {"compat": {"supportsStore": False}},
            }
        },
    )
    # pi checks only `openai`, whose api has no compat class here; `typesafe` covers one that has.
    for provider, id in (("openai", "gpt-6-luna"), ("typesafe", "jev-latest")):
        expected = before.get_model_of_type("classifier", provider, id)
        assert runtime.get_model_of_type("classifier", provider, id).compat == expected.compat


@pytest.mark.tonio
async def test_rejects_an_extension_chat_model_on_a_classifier_api_without_its_own_stream_simple():
    runtime = await _create_runtime()
    with pytest.raises(Exception, match=r'"typesafe-system-one" is a classifier API\. Set "type": "classifier"\.'):
        runtime.register_provider(
            "ext-chat",
            {
                "baseUrl": "https://ext.test/v1",
                "apiKey": "ext-key",
                "api": "typesafe-system-one",
                "models": [
                    {
                        "id": "jev",
                        "name": "Jev",
                        "reasoning": False,
                        "input": ["text"],
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        "contextWindow": 1000,
                        "maxTokens": 100,
                    }
                ],
            },
        )


@pytest.mark.tonio
async def test_gives_classifier_models_only_the_system_one_fields_of_the_provider_compat(tmp_path):
    runtime = await _create_runtime(
        tmp_path,
        _home(
            {"type": "classifier", "id": "jev", "api": "typesafe-system-one", "contextWindow": 1000},
            compat={"supportsStore": False, "imageInput": "state-image-urls"},
        ),
    )
    compat = runtime.get_model_of_type("classifier", "home", "jev").compat
    assert compat == SystemOneCompat(image_input="state-image-urls")


@pytest.mark.tonio
async def test_uses_the_base_providers_classifier_implementation_only_for_the_apis_it_lists(tmp_path):
    # Cloudflare's own implementation fills in the account ID; pidrei-ai's generic one would not.
    runtime = await _create_runtime(
        tmp_path,
        {
            "providers": {
                "cloudflare-workers-ai": {
                    "models": [
                        {
                            "type": "classifier",
                            "id": "@cf/acme/clef-tuned",
                            "api": "cloudflare-workers-ai-system-one",
                            "baseUrl": "https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai",
                            "contextWindow": 1000,
                        },
                        {
                            "type": "classifier",
                            "id": "jev-direct",
                            "api": "typesafe-system-one",
                            "baseUrl": "https://jev.test/v1",
                            "contextWindow": 1000,
                        },
                    ]
                }
            }
        },
    )
    await runtime.set_runtime_api_key("cloudflare-workers-ai", "cf-key")
    options = ClassifierOptions(env={"CLOUDFLARE_ACCOUNT_ID": "acct"})
    with _stub_system_one({**NOUL_ANSWER, "result": NOUL_ANSWER, "success": True}) as requests:
        for id in ("@cf/acme/clef-tuned", "jev-direct"):
            model = runtime.get_model_of_type("classifier", "cloudflare-workers-ai", id)
            result = await runtime.classify(model, CONTEXT, options)
            assert result.error_message is None
    assert [request.url for request in requests] == [
        "https://api.cloudflare.com/client/v4/accounts/acct/ai/run",
        "https://jev.test/v1/systemone",
    ]


@pytest.mark.tonio
async def test_reports_an_unknown_classifier_api_instead_of_sending_it_to_the_base_provider(tmp_path):
    runtime = await _create_runtime(
        tmp_path,
        {
            "providers": {
                "typesafe": {
                    "models": [
                        {
                            "type": "classifier",
                            "id": "typo",
                            "api": "openai-decision",
                            "baseUrl": "https://x.test",
                            "contextWindow": 1000,
                        }
                    ]
                }
            }
        },
    )
    await runtime.set_runtime_api_key("typesafe", "secret")
    with _stub_system_one({}) as requests:
        result = await runtime.classify(runtime.get_model_of_type("classifier", "typesafe", "typo"), CONTEXT)
    assert requests == []
    assert 'has no classifier implementation for "openai-decision"' in result.error_message


@pytest.mark.tonio
async def test_lets_override_headers_win_over_extension_model_headers(tmp_path):
    runtime = await _create_runtime(
        tmp_path,
        {"providers": {"ext-jev": {"classifierModelOverrides": {"jev": {"headers": {"X-Route": "replacement"}}}}}},
    )
    # The extension brings no classifiers map: pidrei-ai's built-in typesafe-system-one serves the model.
    runtime.register_provider(
        "ext-jev",
        {
            "baseUrl": "https://ext.test/v1",
            "apiKey": "ext-key",
            "models": [
                {
                    "type": "classifier",
                    "id": "jev",
                    "name": "Jev",
                    "api": "typesafe-system-one",
                    "input": ["text", "image"],
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                    "contextWindow": 1000,
                    "headers": {"X-Route": "original"},
                }
            ],
        },
    )

    request = await _capture_image_request(runtime, "ext-jev", "jev")
    assert request.url == "https://ext.test/v1/systemone"
    assert request.headers["x-route"] == "replacement"
