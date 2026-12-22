"""When the built-in model data was generated, read from its manifest alone
(pi: packages/ai/src/providers/model-data-generated-at.ts): a host that loads
providers one at a time (or none) can compare a remote catalog with the shipped
data without importing `providers/all`, which loads every provider and all of
their models.
"""

import json
from collections.abc import Awaitable
from datetime import datetime
from importlib import resources

import tonio.colored as tonio


def _read_generated_at_blocking() -> int | None:
    manifest_path = resources.files("pidrei_ai.providers") / "data" / "_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return int(datetime.fromisoformat(manifest["generatedAt"]).timestamp() * 1000)
    except Exception:
        return None


def get_builtin_model_data_generated_at() -> Awaitable[int | None]:
    """Generation timestamp (ms) shared by all built-in provider catalogs.

    A `Traversable` cannot be awaited, so the read is gated with
    `spawn_blocking` rather than routed through `fs`. Unlike the catalog
    modules, which load at import, this runs on every `await ModelRuntime()`.

    Sync, returning the awaitable: `async def ...: return await ...` would add
    a coroutine frame for nothing.
    """
    return tonio.spawn_blocking(_read_generated_at_blocking)
