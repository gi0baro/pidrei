"""Port of pi's openrouter-chat-images.lazy.ts."""

from pidrei_ai.providers.images.register_builtins import generate_chat_images_openrouter
from pidrei_ai.types import ProviderImages


class LazyOpenRouterChatImagesApi(ProviderImages):
    def generate_images(self, model, context, options=None):
        return generate_chat_images_openrouter(model, context, options)


def openrouter_chat_images_api() -> LazyOpenRouterChatImagesApi:
    return LazyOpenRouterChatImagesApi()
