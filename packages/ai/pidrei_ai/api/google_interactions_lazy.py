"""Port of pi's google-interactions.lazy.ts."""

from pidrei_ai.api.lazy import LazyApi, lazy_api


def google_interactions_api() -> LazyApi:
    async def load():
        from pidrei_ai.api import google_interactions

        return google_interactions

    return lazy_api(load)
