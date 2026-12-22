"""Port of pi's providers/classifiers/register-builtins.ts.

Registers the built-in classifier APIs at import time. pi's
`llama-cpp-classify` and `pi-decision` are not ported (llama.cpp, Radius).
"""

from pidrei_ai.api.cloudflare_workers_ai_system_one_lazy import cloudflare_workers_ai_system_one_api
from pidrei_ai.api.openai_decisions_lazy import openai_decisions_api
from pidrei_ai.api.typesafe_system_one_lazy import typesafe_system_one_api
from pidrei_ai.classifier_api_registry import ClassifierApiProvider, register_classifier_api_provider
from pidrei_ai.types import ProviderClassifier


# Every built-in classifier API. The implementations load their code on first use.
_BUILTIN_CLASSIFIER_APIS: dict[str, ProviderClassifier] = {
    "typesafe-system-one": typesafe_system_one_api(),
    "cloudflare-workers-ai-system-one": cloudflare_workers_ai_system_one_api(),
    "openai-decisions": openai_decisions_api(),
}


def register_built_in_classifier_api_providers() -> None:
    for api, implementation in _BUILTIN_CLASSIFIER_APIS.items():
        register_classifier_api_provider(ClassifierApiProvider(api=api, classify=implementation.classify))


register_built_in_classifier_api_providers()
