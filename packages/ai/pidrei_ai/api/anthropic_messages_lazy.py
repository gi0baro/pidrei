"""Port of pi's anthropic-messages.lazy.ts."""

from typing import TYPE_CHECKING

from pidrei_ai.api.lazy import LazyApi, lazy_api


if TYPE_CHECKING:
    from pidrei_ai.api.anthropic_messages import AnthropicMessagesSettings


def anthropic_messages_api(settings: AnthropicMessagesSettings | None = None) -> LazyApi:
    """The Anthropic Messages API, loaded on its first request; `settings` apply to every request."""
    if settings is None:

        async def load():
            from pidrei_ai.api import anthropic_messages

            return anthropic_messages

        return lazy_api(load)

    # pi caches the settings-bound streams after the first load (`streams ??= ...`). `lazy_api`
    # calls the loader on every request, and two requests can load at once here, so the
    # streams are built per load instead: a stateless wrapper, the module itself is imported once.
    async def load_with_settings():
        from pidrei_ai.api import anthropic_messages

        return anthropic_messages.anthropic_messages_streams(settings)

    return lazy_api(load_with_settings)
