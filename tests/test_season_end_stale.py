"""Stale season end (chair decisions 14 and 16; QA1-02, QA1-03, QA3-M2), one implementation.

The governor fails safe when the season end is missing, already past, or does not match the slug: it
paces over an assumed 120-day season and caps the tier at LEAN; the CLI makes the run alertable; the
forecast loop opens an alert issue. QA1's and QA3's own failing tests live in test_qa1_findings.py and
test_qa3_governor_findings.py; these pin the merged behaviour.
"""

from __future__ import annotations

import importlib.util
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
import yaml

from metaculus_bot import cli
from metaculus_bot import cost_governor as cg
from metaculus_bot.cost_governor import CostGovernor, GovernorConfig, Tier
from metaculus_bot.season_check import season_end_status, slug_matches_end

REPO = Path(__file__).resolve().parents[1]
NOW = datetime(2027, 1, 10, 12, tzinfo=UTC)


def _gov(end: date, status: str = "ok", remaining: float = 95.0) -> CostGovernor:
    gov = CostGovernor(
        GovernorConfig(season_end=end, season_status=status),
        api_key="k",
        fetcher=lambda _k, _t: {"limit": 100.0, "limit_remaining": remaining, "usage": 5.0},
        clock=lambda: NOW,
    )
    gov.refresh_balance()
    return gov


@pytest.mark.parametrize(
    ("slug", "end", "expected"),
    [
        ("fall-futureeval-2026", "2027-01-06", "ok"),
        ("spring-futureeval-2027", "2027-05-01", "ok"),
        ("spring-futureeval-2027", "2027-01-06", "mismatch"),  # slug moved, date left at the fall end
        ("fall-futureeval-2026", "2027-05-01", "mismatch"),  # date moved, slug left at fall
        ("spring-futureeval-2027", "", "missing"),
        ("spring-futureeval-2027", "next week", "missing"),
        ("fall-futureeval-2026", "2026-12-01", "passed"),
        ("minibench", "2027-03-01", "ok"),  # no season or year in the slug: nothing to compare
    ],
)
def test_season_end_status(slug: str, end: str, expected: str) -> None:
    assert season_end_status(slug, end, today=date(2026, 12, 15)) == expected


def test_a_bare_year_slug_allows_that_year_and_the_next() -> None:
    assert slug_matches_end("futureeval-2027", date(2028, 1, 5))
    assert not slug_matches_end("futureeval-2027", date(2029, 1, 5))


@pytest.mark.parametrize("status", ["missing", "mismatch", "passed"])
def test_a_stale_season_end_paces_a_full_season_and_caps_at_lean(status: str) -> None:
    # The date itself is far ahead for "missing"/"mismatch" so only the status makes it stale.
    end = date(2027, 1, 6) if status == "passed" else date(2027, 1, 12)
    gov = _gov(end, status="ok" if status == "passed" else status, remaining=400.0)
    gov.known_open_questions = 5
    assert gov.season_end_stale
    assert gov.season_status == status
    assert gov.expected_remaining_questions() == pytest.approx(120.0 * gov.config.questions_per_day)
    tier, _allowance, reason = gov.choose_tier("binary")
    assert tier is not Tier.FULL
    assert reason == "season_end_stale"


def test_the_cap_is_lean_not_lower_when_money_allows() -> None:
    gov = _gov(date(2026, 12, 1), remaining=10_000.0)
    tier, _allowance, _reason = gov.choose_tier("binary")
    assert tier is Tier.LEAN


def test_a_valid_season_end_is_not_stale() -> None:
    gov = _gov(date(2027, 5, 1))
    assert not gov.season_end_stale
    assert gov.season_status == "ok"


def test_from_env_validates_the_slug_against_the_end_date(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cg, "TOURNAMENT_ID", "spring-futureeval-2027")
    monkeypatch.setenv("GOV_SEASON_END", "2027-01-06")
    assert GovernorConfig.from_env().season_status == "mismatch"
    monkeypatch.setenv("GOV_SEASON_END", "garbage")
    config = GovernorConfig.from_env()
    assert config.season_status == "missing"
    assert config.season_end == date.min


def test_the_stale_end_is_logged_on_the_console_allowlist(caplog: pytest.LogCaptureFixture) -> None:
    spec = importlib.util.spec_from_file_location("safe_log_filter_t", REPO / ".github/scripts/safe_log_filter.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with caplog.at_level("ERROR"):
        _gov(date(2027, 1, 6))
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("GOV_STALE_SEASON_END"))
    assert list(module.safe_lines([line])) == [line]


def test_a_stale_season_end_makes_the_run_alertable(monkeypatch: pytest.MonkeyPatch) -> None:
    gov = _gov(date(2027, 1, 6))
    monkeypatch.setattr(cli, "active_governor", lambda: gov)
    assert cli._fork_alertable_count() >= 1


def test_the_loop_alerts_on_every_stale_state() -> None:
    loop = yaml.safe_load((REPO / ".github/workflows/forecast-loop.yml").read_text())
    steps = loop["jobs"]["loop"]["steps"]
    slugs = next(s for s in steps if s.get("id") == "slugs")["run"]
    assert "metaculus_bot.season_check" in slugs
    assert "season_status=" in slugs
    run = next(s for s in steps if s.get("id") == "loop")["run"]
    assert 'if [ "${SEASON_STATUS}" != "ok" ]' in run
    assert 'alert "season-end-unset"' in run
    assert 'alert "seasonal-slug-unset"' in run
    assert "bot-user-id-unverified" in run  # QA5 N-21: derived from /users/me, fail closed
