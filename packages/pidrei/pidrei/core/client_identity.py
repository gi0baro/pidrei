"""How pidrei's requests identify it to providers (port of pi `core/client-identity.ts`).

A detailed `User-Agent` with pidrei's version, and attribution to pidrei as a
CLI agent.
"""

from pidrei_ai.auth.types import GoogleAiUltraClient
from pidrei_ai.types import ClientIdentity
from pidrei_ai.utils.identity import PIDREI_ATTRIBUTION

from ..config import VERSION


# PiDrei's own Google `Desktop app` OAuth client for the Google AI Ultra plan (pi's is pi's alone and is never
# used here). The secret is public by design: an installed app's secret cannot be kept secret (RFC 8252 8.5), and
# Google treats it as non-confidential. Loopback redirect, PKCE and DPoP protect the user's sign-in.
PIDREI_GOOGLE_AI_ULTRA_CLIENT = GoogleAiUltraClient(
    client_id="462197934276-ghchfv8n2ue250e3qfp4jgspgj3g6hi0.apps.googleusercontent.com",
    client_secret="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",  # noqa: S106 - public by design (see above)
)


def get_client_identity() -> ClientIdentity:
    return {
        "user_agent": "detailed",
        "version": VERSION,
        "attribution": PIDREI_ATTRIBUTION,
    }
