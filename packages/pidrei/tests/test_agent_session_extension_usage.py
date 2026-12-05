"""Mirror of pi coding-agent test/suite/agent-session-extension-usage.test.ts.

Usage an extension records with `pi.append_usage()` must count in the session's totals. `append_usage` only
writes the entry; the counting happens in the stats and breakdown code, which must not filter by `kind`.
"""

import pytest

from pidrei.core.extensions import UsageRecord
from pidrei.core.usage_totals import UsageCostBreakdownEntry, get_usage_cost_breakdown
from pidrei_ai.types import Usage, UsageCost

from .harness import create_harness


SUBAGENT_USAGE = Usage(
    input=10,
    output=20,
    cache_read=30,
    cache_write=40,
    total_tokens=100,
    cost=UsageCost(input=0.1, output=0.2, cache_read=0.3, cache_write=0.4, total=1),
)


@pytest.fixture
def harnesses(request):
    created: list = []
    request.addfinalizer(lambda: [harness.cleanup() for harness in created])
    return created


@pytest.mark.tonio
async def test_counts_extension_usage_of_any_kind_in_session_stats_and_the_per_model_breakdown(harnesses):
    api = None

    async def capture_api(pi) -> None:
        nonlocal api
        api = pi

    harness = await create_harness(extension_factories=[capture_api])
    harnesses.append(harness)

    await harness.session.prompt("one")
    before = harness.session.get_session_stats()
    await api.append_usage(
        UsageRecord(kind="subagent", provider="subagent-provider", model="subagent-model", usage=SUBAGENT_USAGE)
    )
    after = harness.session.get_session_stats()

    assert after.tokens.input == before.tokens.input + SUBAGENT_USAGE.input
    assert after.tokens.output == before.tokens.output + SUBAGENT_USAGE.output
    assert after.cost == pytest.approx(before.cost + SUBAGENT_USAGE.cost.total)
    assert UsageCostBreakdownEntry(key="subagent-provider/subagent-model", cost=1, tokens=100) in (
        get_usage_cost_breakdown(harness.session_manager.get_entries())
    )
