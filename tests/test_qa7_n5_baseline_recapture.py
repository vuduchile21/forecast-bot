"""QA7 n5: a season baseline captured again (lost cache, rotated key) or a stale override is loud, never silent.

The real governor reads a fabricated ``/key`` payload and records its baseline in a real temp cache file; the loop's
real alert scanner reads the governor's log lines. The season starts at ``SEASON_END - season_days``.
"""

from __future__ import annotations

import logging
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from metaculus_bot.constants import SEASON_BASELINE_FIRST_RUN_GRACE_DAYS
from metaculus_bot.cost_governor import CostGovernor, GovernorConfig, key_fingerprint
from tests.loop_bash_harness import REPO

sys.path.insert(0, str(REPO / ".github" / "scripts"))

from loop_alerts import scan_run

SEASON_END = date(2027, 5, 1)
SEASON_DAYS = 120.0
START = datetime.combine(SEASON_END - timedelta(days=SEASON_DAYS), datetime.min.time(), tzinfo=UTC)
KEY, NEW_KEY = "sk-donated-old", "sk-donated-new"
NOW = datetime(2027, 3, 1, tzinfo=UTC)


def _gov(
    path: Path, usage: float, *, at: datetime, key: str = KEY, override: float | None = None, cap: float | None = 100.0
) -> CostGovernor:
    config = GovernorConfig(
        season_end=SEASON_END,
        season_days=SEASON_DAYS,
        season_max_spend_usd=cap,
        season_usage_baseline_usd=override,
        season_slug="spring-test",
    )

    def fetcher(_k: str, _t: float) -> dict[str, Any]:
        return {"limit": None, "limit_remaining": None, "usage": usage}

    gov = CostGovernor(config, api_key=key, fetcher=fetcher, clock=lambda: at, baseline_path=path)
    gov.refresh_balance()
    return gov


def _alerts(caplog: pytest.LogCaptureFixture) -> list[tuple[str, str, str]]:
    lines = [f"2027-01-10 10:00:00 - metaculus_bot.cost_governor - ERROR - {r.getMessage()}" for r in caplog.records]
    return scan_run(lines, "tournament", floor_threshold=2, now=NOW)


def _conds(alerts: list[tuple[str, str, str]]) -> list[str]:
    return [a[0] for a in alerts if a[0].startswith("gov-season-baseline")]


def test_the_seasons_first_run_records_quietly(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    gov = _gov(tmp_path / "b.json", 150.0, at=START + timedelta(days=2))
    assert gov.baseline_source == "first_read"
    assert _conds(_alerts(caplog)) == []


def test_a_lost_store_mid_season_is_alerted_with_the_fingerprint(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "b.json"
    _gov(path, 150.0, at=START + timedelta(days=1))
    path.unlink()  # cache evicted or FORECAST_CACHE_RESET
    caplog.clear()
    with caplog.at_level(logging.INFO):
        gov = _gov(path, 205.0, at=START + timedelta(days=SEASON_BASELINE_FIRST_RUN_GRACE_DAYS + 30))
    assert gov.season_baseline_usd == 205.0, "the only number available; the alert says it under-counts"
    alerts = _alerts(caplog)
    assert _conds(alerts) == ["gov-season-baseline-recaptured"]
    msg = next(a[2] for a in alerts if a[0] == "gov-season-baseline-recaptured")
    assert "reason=store_lost" in msg
    assert key_fingerprint(KEY) in msg
    assert KEY not in msg, "a fingerprint, never the key"


def test_a_rotated_key_is_alerted_with_old_and_new_fingerprints(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "b.json"
    _gov(path, 150.0, at=START + timedelta(days=1))
    caplog.clear()
    gov = _gov(path, 0.0, at=START + timedelta(days=3), key=NEW_KEY)  # inside the grace: still loud
    assert gov.season_baseline_usd == 0.0
    msg = next(a[2] for a in _alerts(caplog) if a[0] == "gov-season-baseline-recaptured")
    assert "reason=key_rotated" in msg
    assert key_fingerprint(KEY) in msg
    assert key_fingerprint(NEW_KEY) in msg


def test_an_override_above_usage_is_alerted_and_ignored(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "b.json"
    _gov(path, 10.0, at=START + timedelta(days=1), key=NEW_KEY)  # the new key's season start: usage 10
    caplog.clear()
    # The old key's season-start usage (205) left set after the rotation; the new key has used 70 since.
    gov = _gov(path, 80.0, at=NOW, key=NEW_KEY, override=205.0, cap=50.0)
    assert gov.baseline_source == "recorded"
    assert gov.season_spent_usd() == pytest.approx(70.0)
    assert gov.season_cap_reached(), "the 70 spent counts against the 50 ceiling; the stale override read it as 0"
    alerts = _alerts(caplog)
    assert "gov-season-baseline-override-ignored" in _conds(alerts)
    assert any(key_fingerprint(NEW_KEY) in a[2] for a in alerts)


def test_a_valid_override_is_used(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    gov = _gov(tmp_path / "b.json", 80.0, at=NOW, override=60.0)
    assert (gov.baseline_source, gov.season_spent_usd()) == ("env", pytest.approx(20.0))
    assert _conds(_alerts(caplog)) == []
