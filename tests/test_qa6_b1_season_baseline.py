"""QA6 B1: season ceilings are measured from a season-start usage baseline, never from the key's lifetime usage.

The governor reads its balance through a fabricated ``/key`` payload, records the baseline in a real temp cache dir,
and model calls go through the real guarded litellm seam to a loopback endpoint that bills each call. A refused call
never reaches the endpoint, so the request count is the behaviour.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from forecasting_tools.ai_models import general_llm as ft_general_llm

from metaculus_bot import llm_transport
from metaculus_bot.cost_governor import CostGovernor, GovernorConfig, key_fingerprint, set_active_governor
from metaculus_bot.llm_transport import SpendCapError
from tests.fake_openrouter import FakeOpenRouter
from tests.fake_openrouter import fake_openrouter as fake_openrouter  # fixture re-export
from tests.loop_bash_harness import LOOP, REPO

sys.path.insert(0, str(REPO / ".github" / "scripts"))

from loop_alerts import scan_run

MODEL = "openrouter/openai/gpt-test"
KEY = "sk-donated-test"


@pytest.fixture
def guarded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    for module, name in llm_transport._SEAMS:
        monkeypatch.setattr(module, name, getattr(module, name))
    monkeypatch.setenv("OAI_ANTH_OPENROUTER_KEY", KEY)
    monkeypatch.setenv("GOV_SEASON_BUDGET_USD", "100")
    monkeypatch.setenv("FORECAST_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("SEASON_MAX_SPEND", "SEASON_USAGE_BASELINE"):
        monkeypatch.delenv(name, raising=False)
    llm_transport.install_transport_guard()
    llm_transport.reset_transport_ledger()
    yield tmp_path / "cache"
    set_active_governor(None)
    llm_transport.reset_transport_ledger()


def _run_governor(reading: dict[str, Any] | Exception) -> CostGovernor:
    def fetcher(_key: str, _timeout: float) -> dict[str, Any]:
        if isinstance(reading, Exception):
            raise reading
        return reading

    gov = CostGovernor.from_env(fetcher=fetcher)
    gov.refresh_balance()
    set_active_governor(gov)
    return gov


async def _call(fake: FakeOpenRouter) -> Any:
    return await ft_general_llm.acompletion(
        model=MODEL, api_base=fake.base, api_key=KEY, messages=[{"role": "user", "content": "q"}]
    )


async def test_a_key_with_500_lifetime_usage_and_no_limit_still_forecasts(
    guarded: Path, fake_openrouter: FakeOpenRouter
) -> None:
    gov = _run_governor({"limit": None, "limit_remaining": None, "usage": 500.0})
    assert not gov.season_cap_reached()
    for _ in range(3):
        await _call(fake_openrouter)
    assert len(fake_openrouter.requests) == 3, "every call reached the endpoint: nothing was refused"
    assert gov.remaining_usd() > 99.0, "the season's budget paces from the season start, not from lifetime usage"


async def test_a_set_ceiling_counts_only_this_seasons_spend(
    guarded: Path, fake_openrouter: FakeOpenRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEASON_MAX_SPEND", "100")
    _run_governor({"limit": None, "limit_remaining": None, "usage": 500.0})  # season's first run: baseline 500
    await _call(fake_openrouter)
    assert len(fake_openrouter.requests) == 1, "lifetime usage above the ceiling refuses nothing"
    # a later run: $99.95 spent this season, so $0.05 is left under the ceiling
    _run_governor({"limit": None, "limit_remaining": None, "usage": 599.95})
    await _call(fake_openrouter)
    await _call(fake_openrouter)
    with pytest.raises(SpendCapError):
        await _call(fake_openrouter)
    assert len(fake_openrouter.requests) == 3


def test_the_baseline_is_keyed_by_season_and_key_and_never_stores_the_key(guarded: Path) -> None:
    reading = {"limit": None, "limit_remaining": None, "usage": 500.0}
    _run_governor(reading)
    _run_governor({**reading, "usage": 650.0})  # same season, same key: the recorded 500 stays
    store = json.loads((guarded / "season_usage_baseline.json").read_text())
    assert [v["usage"] for v in store.values()] == [500.0]
    os.environ["OAI_ANTH_OPENROUTER_KEY"] = "sk-rotated"  # restored by monkeypatch at teardown
    gov = _run_governor({**reading, "usage": 7.0})
    assert gov.season_baseline_usd == 7.0, "a rotated key starts its own baseline"
    gov2 = CostGovernor(
        GovernorConfig(season_end=gov.config.season_end, season_slug="spring-next"),
        api_key=KEY,
        fetcher=lambda _k, _t: {**reading, "usage": 800.0},
        baseline_path=guarded / "season_usage_baseline.json",
    )
    gov2.refresh_balance()
    assert gov2.season_baseline_usd == 800.0, "a new season slug starts its own baseline"
    raw = (guarded / "season_usage_baseline.json").read_text()
    assert KEY not in raw
    assert "sk-rotated" not in raw
    assert key_fingerprint(KEY) in raw


def test_the_env_override_wins(guarded: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEASON_USAGE_BASELINE", "450")
    monkeypatch.setenv("SEASON_MAX_SPEND", "100")
    gov = _run_governor({"limit": None, "limit_remaining": None, "usage": 500.0})
    assert gov.hard_remaining_usd() == pytest.approx(50.0)


async def test_an_unknown_baseline_falls_back_to_the_keys_own_limit_and_alerts(
    guarded: Path, fake_openrouter: FakeOpenRouter, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("FORECAST_CACHE_DIR")  # nowhere to record a baseline
    monkeypatch.setenv("SEASON_MAX_SPEND", "5")
    with caplog.at_level(logging.ERROR):
        gov = _run_governor({"limit": 600.0, "limit_remaining": 20.0, "usage": 580.0})
    assert gov.hard_remaining_usd() == pytest.approx(20.0), "the key's limit_remaining is the hard leg"
    await _call(fake_openrouter)
    assert len(fake_openrouter.requests) == 1
    lines = [r.getMessage() for r in caplog.records]
    assert any("GOV_SEASON_BASELINE_UNKNOWN" in line for line in lines)
    alerts = scan_run(lines, "tournament", floor_threshold=2, now=gov._clock())
    assert [a[0] for a in alerts] == ["gov-season-baseline-unknown"]


async def test_an_unknown_baseline_on_an_uncapped_key_allows_calls(
    guarded: Path, fake_openrouter: FakeOpenRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FORECAST_CACHE_DIR")
    monkeypatch.setenv("SEASON_MAX_SPEND", "100")
    _run_governor({"limit": None, "limit_remaining": None, "usage": 500.0})
    await _call(fake_openrouter)
    assert len(fake_openrouter.requests) == 1


async def test_a_failed_balance_read_never_refuses_calls(guarded: Path, fake_openrouter: FakeOpenRouter) -> None:
    """QA6 m6: with no reading, the pro-rated budget paces; it is not a hard ceiling."""
    gov = _run_governor(ConnectionError("refused"))
    gov.actual_since_read_usd = 1000.0  # far past any pro-rated share
    assert not gov.season_cap_reached()
    await _call(fake_openrouter)
    assert len(fake_openrouter.requests) == 1


def test_an_unreadable_store_is_not_overwritten(guarded: Path) -> None:
    guarded.mkdir(parents=True)
    path = guarded / "season_usage_baseline.json"
    path.write_text("{not json")
    gov = _run_governor({"limit": None, "limit_remaining": None, "usage": 500.0})
    assert gov.season_baseline_usd is None
    assert path.read_text() == "{not json"


def test_age_never_prunes_the_baseline(tmp_path: Path) -> None:
    steps = yaml.safe_load(LOOP.read_text())["jobs"]["loop"]["steps"]
    script = next(s for s in steps if s.get("name") == "Prune old private files")["run"]
    cache = tmp_path / ".forecast_cache"
    cache.mkdir()
    baseline, other = cache / "season_usage_baseline.json", cache / "old.json"
    for f in (baseline, other):
        f.write_text("{}")
        old = time.time() - 90 * 86400
        os.utime(f, (old, old))
    env = {**os.environ, "CACHE_DIR": ".forecast_cache", "CACHE_KEEP_DAYS": "21", "SHADOW_KEEP_DAYS": "400"}
    subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env, check=True, timeout=30)
    assert baseline.exists()
    assert not other.exists()
