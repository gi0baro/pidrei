"""How pidrei's requests identify it to providers (port of pi `core/client-identity.ts`).

A detailed `User-Agent` with pidrei's version, and attribution to pidrei as a
CLI agent.
"""

from pidrei_ai.types import ClientIdentity
from pidrei_ai.utils.identity import PIDREI_ATTRIBUTION

from ..config import VERSION


def get_client_identity() -> ClientIdentity:
    return {
        "user_agent": "detailed",
        "version": VERSION,
        "attribution": PIDREI_ATTRIBUTION,
    }
