"""QA1-02 residual: the loop's preflight checks each slug against the API's tournament metadata over real HTTP
(a loopback fake Metaculus): it must exist, be open now, and have a forecasting end date."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from tests.fake_metaculus import FakeMetaculus, poll
from tests.fake_metaculus import fake_metaculus as fake_metaculus  # fixture re-export

NOW = datetime.now(UTC)


def _iso(delta: timedelta) -> str:
    return (NOW + delta).isoformat()


@pytest.mark.parametrize(
    ("project", "expected"),
    [
        ({"start_date": _iso(-timedelta(days=10)), "forecasting_end_date": _iso(timedelta(days=60))}, []),
        ({"start_date": _iso(-timedelta(days=10))}, ["tournament-slug-no-end-date-tournament"]),
        ({"forecasting_end_date": _iso(-timedelta(days=1))}, ["tournament-slug-ended-tournament"]),
        (
            {"start_date": _iso(timedelta(days=5)), "forecasting_end_date": _iso(timedelta(days=90))},
            ["tournament-slug-not-open-tournament"],
        ),
        (
            {"is_ongoing": False, "forecasting_end_date": _iso(timedelta(days=90))},
            ["tournament-slug-not-open-tournament"],
        ),
    ],
    ids=["open", "no-end-date", "ended", "upcoming", "not-ongoing"],
)
def test_the_slug_is_checked_against_tournament_metadata(
    fake_metaculus: FakeMetaculus, project: dict[str, Any], expected: list[str]
) -> None:
    fake_metaculus.tournaments["spring-x"] = {"id": 1, **project}
    alerts = poll.preflight_alerts(["tournament=spring-x"], "t", None)
    assert [a[0] for a in alerts] == expected


def test_a_missing_tournament_still_alerts_404(fake_metaculus: FakeMetaculus) -> None:
    alerts = poll.preflight_alerts(["tournament=nope"], "t", None)
    assert [a[0] for a in alerts] == ["tournament-slug-404-tournament"]
