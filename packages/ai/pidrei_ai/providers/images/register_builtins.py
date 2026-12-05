"""Port of pi's providers/images/register-builtins.ts.

Registers the built-in images APIs at import time. Each adapter module loads
lazily on first use, and a load failure becomes an error `AssistantImages`
rather than an exception, mirroring `api/lazy.py` for the streaming side. pi
caches each module's import promise; the function-local import here is cached
by the import system.
"""

from pidrei_ai.images_api_registry import ImagesApiProvider, register_images_api_provider
from pidrei_ai.types import AssistantImages, ImageModel, ImagesContext, ImagesOptions
from pidrei_utils import clock


def _create_lazy_load_error_images(model: ImageModel, error: Exception) -> AssistantImages:
    return AssistantImages(
        api=model.api,
        provider=model.provider,
        model=model.id,
        output=[],
        stop_reason="error",
        error_message=str(error),
        timestamp=clock.now_ms(),
    )


async def generate_chat_images_openrouter(
    model: ImageModel, context: ImagesContext, options: ImagesOptions | None = None
) -> AssistantImages:
    try:
        # lazy: api adapters load on demand (see api/*_lazy.py)
        from pidrei_ai.api import openrouter_chat_images

        return await openrouter_chat_images.generate_images(model, context, options)
    except Exception as error:
        return _create_lazy_load_error_images(model, error)


async def generate_images_openrouter(
    model: ImageModel, context: ImagesContext, options: ImagesOptions | None = None
) -> AssistantImages:
    try:
        # lazy: api adapters load on demand (see api/*_lazy.py)
        from pidrei_ai.api import openrouter_images

        return await openrouter_images.generate_images(model, context, options)
    except Exception as error:
        return _create_lazy_load_error_images(model, error)


def register_built_in_images_api_providers() -> None:
    register_images_api_provider(
        ImagesApiProvider(api="openrouter-chat-images", generate_images=generate_chat_images_openrouter)
    )
    register_images_api_provider(ImagesApiProvider(api="openrouter-images", generate_images=generate_images_openrouter))


register_built_in_images_api_providers()
