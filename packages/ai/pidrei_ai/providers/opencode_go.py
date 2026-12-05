"""Port of pi's opencode-go provider factory (packages/ai/src/providers/opencode-go.ts).

`api` dispatches on `model.api`: anthropic-messages, google-generative-ai,
openai-completions, openai-responses.
"""

from pidrei_ai.api.anthropic_messages_lazy import anthropic_messages_api
from pidrei_ai.api.google_generative_ai_lazy import google_generative_ai_api
from pidrei_ai.api.openai_completions_lazy import openai_completions_api
from pidrei_ai.api.openai_responses_lazy import openai_responses_api
from pidrei_ai.api.typesafe_system_one_lazy import typesafe_system_one_api
from pidrei_ai.auth.helpers import env_api_key_auth
from pidrei_ai.auth.types import ProviderAuth
from pidrei_ai.models_generated import CLASSIFIER_MODELS, MODELS
from pidrei_ai.providers.opencode_headers import with_opencode_session_header
from pidrei_ai.registry import Provider, create_provider


def opencode_go_provider() -> Provider:
    return create_provider(
        id="opencode-go",
        name="OpenCode Go",
        auth=ProviderAuth(api_key=env_api_key_auth("OpenCode API key", ["OPENCODE_API_KEY"])),
        models=[*MODELS.get("opencode-go", []), *CLASSIFIER_MODELS.get("opencode-go", [])],
        api={
            "anthropic-messages": with_opencode_session_header(anthropic_messages_api()),
            "google-generative-ai": with_opencode_session_header(google_generative_ai_api()),
            "openai-completions": with_opencode_session_header(openai_completions_api()),
            "openai-responses": with_opencode_session_header(openai_responses_api()),
        },
        # OpenCode Go serves TypeSafe's System One protocol at /inference/go/systemone/v1/systemone.
        classifiers={"typesafe-system-one": typesafe_system_one_api()},
    )
