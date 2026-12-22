"""Mirror of pi coding-agent src/core/billing.ts."""

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from .agent_session import AgentSession


def get_billing_label(session: AgentSession) -> str | None:
    """The selected model's billing label, not a breakdown of the session total."""
    model = session.state.model
    if model is None:
        return None

    # Kimi Coding is subscription-backed despite using API-key authentication.
    if model.provider == "kimi-coding" or session.model_runtime.is_using_subscription(model.provider):
        return "(sub)"
    return None
