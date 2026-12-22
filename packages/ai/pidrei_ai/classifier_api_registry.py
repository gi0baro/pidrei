"""Port of pi's classifier-api-registry.ts."""

import threading
from dataclasses import dataclass
from typing import Any

from pidrei_ai.types import ClassifierApi, ClassifierContext, ClassifierModel, ClassifierOptions


@dataclass(slots=True)
class ClassifierApiProvider:
    api: ClassifierApi
    classify: Any


@dataclass(slots=True)
class _Registered:
    provider: ClassifierApiProvider
    source_id: str | None = None


_registry: dict[str, _Registered] = {}
# pi relies on JavaScript's single thread here; registration can race with a
# lookup from another turn, so the map is guarded.
_registry_guard = threading.Lock()


def _wrap_classify(api: ClassifierApi, classify):
    async def wrapped(model: ClassifierModel, context: ClassifierContext, options: ClassifierOptions | None = None):
        if model.api != api:
            raise ValueError(f"Mismatched api: {model.api} expected {api}")
        return await classify(model, context, options)

    return wrapped


def register_classifier_api_provider(provider: ClassifierApiProvider, source_id: str | None = None) -> None:
    entry = _Registered(
        provider=ClassifierApiProvider(api=provider.api, classify=_wrap_classify(provider.api, provider.classify)),
        source_id=source_id,
    )
    with _registry_guard:
        _registry[provider.api] = entry


def get_classifier_api_provider(api: ClassifierApi) -> ClassifierApiProvider | None:
    with _registry_guard:
        entry = _registry.get(api)
    return entry.provider if entry is not None else None


def snapshot_classifier_api_registry() -> dict[str, _Registered]:
    """The registered providers, for `reset_classifier_api_registry`."""
    with _registry_guard:
        return dict(_registry)


def reset_classifier_api_registry(snapshot: dict[str, _Registered]) -> bool:
    """Put the registry back to `snapshot`; whether it had changed."""
    with _registry_guard:
        if _registry == snapshot:
            return False
        _registry.clear()
        _registry.update(snapshot)
        return True
