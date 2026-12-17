"""QA3 failing tests (independent review, Dec 15 2026). Each pins a MAJOR finding in 08_qa3_report.md."""

from __future__ import annotations

from datetime import UTC, date, datetime

from metaculus_bot.cost_governor import CostGovernor, GovernorConfig, Tier


def test_qa3_m2_stale_season_end_does_not_unlock_full_tier() -> None:
    """QA3-M2. SEASON_END_DATE / GOV_SEASON_END defaults to the fall end (2027-01-06). If the owner
    does not move it before the spring season, days_left is 0, expected_remaining_questions collapses
    to known_open_questions (<= 50), and the whole balance is paced over one run: every question goes
    FULL. Simulated: $36 of a $100 key in the 14 days before the hard stop (104 questions, 3.2x pace).
    A season end in the past must not be read as 'the season is over, spend it all'.
    """
    now = datetime(2027, 1, 8, 12, 0, tzinfo=UTC)
    gov = CostGovernor(
        GovernorConfig(season_end=date(2027, 1, 6)),
        api_key="k",
        fetcher=lambda _k, _t: {"limit": 100.0, "limit_remaining": 95.0, "usage": 5.0},
        clock=lambda: now,
    )
    gov.refresh_balance()
    gov.known_open_questions = 5
    tier, allowance, _reason = gov.choose_tier("binary")
    assert tier is not Tier.FULL, f"stale season end paced ${allowance:.2f}/question and chose FULL"
