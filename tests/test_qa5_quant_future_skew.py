"""QA5 minor: the freshness guard tolerates clock skew (5 minutes), not an hour of "future" observations."""

from __future__ import annotations

from datetime import timedelta

import pytest

from metaculus_bot.quant import guards

LIMIT = timedelta(hours=26)


@pytest.mark.parametrize(
    ("ahead", "verdict"),
    [
        (timedelta(minutes=4), None),
        (timedelta(minutes=6), "guard_future_observation"),
        (timedelta(minutes=50), "guard_future_observation"),
    ],
)
def test_future_observations(ahead: timedelta, verdict: str | None) -> None:
    assert guards.staleness_guard("cb", -ahead, LIMIT) == verdict
