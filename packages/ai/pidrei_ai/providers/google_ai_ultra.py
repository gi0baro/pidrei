"""Port of pi's google-ai-ultra provider factory (packages/ai/src/providers/google-ai-ultra.ts)."""

from pidrei_ai.api.google_interactions_lazy import google_interactions_api
from pidrei_ai.auth.helpers import lazy_oauth
from pidrei_ai.auth.oauth.load import load_google_ai_ultra_oauth
from pidrei_ai.auth.types import GoogleAiUltraClient, ProviderAuth
from pidrei_ai.models_generated import MODELS
from pidrei_ai.registry import Provider, create_provider


__all__ = ["GoogleAiUltraClient", "google_ai_ultra_provider"]


def google_ai_ultra_provider(client: GoogleAiUltraClient) -> Provider:
    """Google AI Ultra plan provider, signing in with the app's own Google client. Not part of
    `builtin_providers()`: Google approves each app's client separately, so an app must register its own and add
    this provider itself."""
    return create_provider(
        id="google-ai-ultra",
        name="Google AI Ultra plan",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        auth=ProviderAuth(
            oauth=lazy_oauth(
                name="Google AI Ultra plan",
                is_subscription=True,
                login_label="Sign in with Google (AI Ultra)",
                signed_in_label="Google AI Ultra plan connected",
                load=lambda: load_google_ai_ultra_oauth(client),
            )
        ),
        models=list(MODELS.get("google-ai-ultra", [])),
        api=google_interactions_api(),
    )
