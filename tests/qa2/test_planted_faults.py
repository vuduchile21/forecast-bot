"""QA2 planted-fault (mutation) tests: one test per fault the original suite let through.

Each test names the mutant it kills (see 07_qa2_report.md). Every test passes on tony-bot and fails on
its mutant.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from forecasting_tools import BinaryQuestion
from forecasting_tools.data_models.numeric_report import NumericReport

from metaculus_bot.cost_governor import Tier
from metaculus_bot.final_validation import validate_and_repair
from metaculus_bot.numeric.grid_distribution import distribution_from_grid_cdf
from metaculus_bot.numeric.pmf_cdf import validate_grid_cdf
from metaculus_bot.quant import core
from metaculus_bot.quant.classifier import classify
from metaculus_bot.quant.forecaster import QuantDefer, QuantForecaster
from metaculus_bot.quant.routing import QuantMode
from metaculus_bot.tier_profiles import est_cost_usd
from tests.pipeline_test_helpers import make_real_mc_question, make_real_numeric_question
from tests.quant.test_quant_e2e import NOW, FakeHttp, _bot, _btc_binary, _common, _day
from tests.quant.test_quant_e2e import wire as wire  # fixture re-export
from tests.test_cost_governor import _governor

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / ".github" / "scripts"))
import poll_open_questions as poll  # noqa: E402

EXPLANATION = "# SUMMARY\nx\n\n# RESEARCH\nr\n\n# FORECASTS\nf\n"


def _legal_cdf() -> list[float]:
    return [float(v) for v in core.legalize_cdf(np.linspace(0.0, 1.0, 201), open_lower=False, open_upper=True)]


# --------------------------------------------------------------------------------- C1a: monotonicity


def test_c1a_server_rules_reject_a_decreasing_cdf() -> None:
    cdf = _legal_cdf()
    cdf[100] = cdf[99] - 0.01
    with pytest.raises(RuntimeError):
        validate_grid_cdf(cdf, cdf_size=201, open_lower=False, open_upper=True)


def test_c1a_final_validator_repairs_a_decreasing_cdf_before_it_posts() -> None:
    q = make_real_numeric_question()
    q.cdf_size = 201
    cdf = _legal_cdf()
    cdf[100] = cdf[99] - 0.01
    report = NumericReport(question=q, prediction=distribution_from_grid_cdf(q, cdf), explanation=EXPLANATION)
    assert validate_and_repair(report).status == "repaired"
    posted = np.array([p.percentile for p in report.prediction.get_cdf()])
    assert np.all(np.diff(posted) > 0)


# ------------------------------------------------------------------------------------ C2a: pdf floor


def test_c2a_pdf_floor_puts_alpha_share_of_mass_uniformly_in_every_bin() -> None:
    raw = np.where(np.arange(201) < 100, 0.0, 1.0)  # all mass in one bin
    out = core.legalize_cdf(raw, open_lower=True, open_upper=True)
    lo, hi = out[0], out[-1]
    floor = 0.015 * (hi - lo) / 200  # 03b step 5: alpha >= 0.015 uniform ramp
    assert np.diff(out).min() >= floor * (1 - 1e-6)


# --------------------------------------------------------------------------------------- QM3: EWMA


def test_qm3_default_fit_uses_the_riskmetrics_094_decay() -> None:
    rng = np.random.default_rng(3)
    vol = np.r_[np.full(300, 0.01), np.full(40, 0.04)]  # a vol regime change near the end
    y = np.exp(np.cumsum(vol * rng.standard_normal(340)))
    d = np.diff(np.log(y))
    var = np.mean(d[:30] ** 2)
    for x in d:
        var = 0.94 * var + 0.06 * x * x
    dist = core.fit_change_distribution(y, 1.0)
    assert dist.sigma_h == pytest.approx(max(np.sqrt(var), 0.5 * np.std(d, ddof=1)), rel=1e-9)


# ----------------------------------------------------------------------------- T3: Treasury close ET


def test_t3_treasury_target_is_1800_new_york_time() -> None:
    q = BinaryQuestion(
        question_text="Will the 10-year Treasury par yield be greater than or equal to 4.25% on December 22, 2026?",
        id_of_question=1,
        id_of_post=1,
        page_url="u",
        open_time=datetime(2026, 12, 15, 14, tzinfo=UTC),
        api_json={},
    )
    parsed = classify(q)
    assert parsed is not None
    assert parsed.target_utc == datetime(2026, 12, 22, 23, 0, tzinfo=UTC)  # 18:00 EST


# ---------------------------------------------------------------------------- N5: validator net


def test_n5_validator_floors_an_unparseable_mc_forecast_instead_of_raising() -> None:
    q = make_real_mc_question()
    pred = SimpleNamespace(predicted_options=[SimpleNamespace(option_name=o, probability="n/a") for o in q.options])
    report = SimpleNamespace(question=q, prediction=pred)
    result = validate_and_repair(report)  # must not raise
    assert result.status == "floored"
    assert [o.probability for o in report.prediction.predicted_options] == pytest.approx([1 / 3] * 3)


# ------------------------------------------------------------------------ CM1c: repair-comments


def test_cm1c_repair_comments_reposts_a_queued_comment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "501.md").write_text("saved comment")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"modes": {"tournament": {"forecast_present": [501]}}}))
    posted: list[Any] = []
    monkeypatch.setenv("METACULUS_TOKEN", "t")
    monkeypatch.setattr(poll, "fetch_own_comments", lambda token, uid: {})  # QA1-11: texts per post now
    monkeypatch.setattr(poll, "_request", lambda method, path, token, params=None, body=None: posted.append(body))
    monkeypatch.setattr(poll.time, "sleep", lambda s: None)
    args = argparse.Namespace(
        token_env="METACULUS_TOKEN", explanations_dir=str(tmp_path), plan=str(plan), bot_user_id=1
    )
    assert poll.cmd_repair_comments(args) == 0
    assert [b["on_post"] for b in posted] == [501]
    assert posted[0]["is_private"] is True
    assert (tmp_path / "501.repaired").exists()


# ----------------------------------------------------------------------------- G2a/G2b: tier edges


def test_g2a_allowance_exactly_at_a_tiers_cost_buys_that_tier(monkeypatch: pytest.MonkeyPatch) -> None:
    gov = _governor(100.0)
    cost = est_cost_usd(Tier.LEAN, "binary")
    monkeypatch.setattr(gov, "allowance", lambda: cost)
    tier, _, _ = gov.choose_tier("binary")
    assert tier is Tier.LEAN


def test_g2b_staying_on_the_same_tier_needs_no_hysteresis(monkeypatch: pytest.MonkeyPatch) -> None:
    gov = _governor(100.0)
    cost = est_cost_usd(Tier.LEAN, "binary")
    gov._last_tier_by_qtype["binary"] = Tier.LEAN
    monkeypatch.setattr(gov, "allowance", lambda: cost * 1.05)  # fits LEAN, under the 1.15x step-up bar
    tier, _, _ = gov.choose_tier("binary")
    assert tier is Tier.LEAN


# -------------------------------------------------------------------------- X4/X5: quant freshness


def test_x4_stale_series_defers_to_the_llm() -> None:
    later = NOW + timedelta(days=3)  # the last candle is now 3 days old; the cb limit is 2 h
    qf = QuantForecaster(FakeHttp(), class_modes={"cb": QuantMode.OVERRIDE}, clock=lambda: later)
    q = _btc_binary(7301)
    elig = qf.classify(q)
    assert elig.route == "override"
    with pytest.raises(QuantDefer, match="stale"):
        qf.forecast_sync(q, elig)


def test_x5_override_beyond_30_days_is_downgraded_to_blend() -> None:
    fresh = NOW.replace(hour=0, minute=30)  # yesterday's candle closed 30 min ago: inside the 2 h freshness limit
    qf = QuantForecaster(FakeHttp(), class_modes={"cb": QuantMode.OVERRIDE}, clock=lambda: fresh)

    def question(qid: int, days: int) -> BinaryQuestion:
        target = fresh + timedelta(days=days)
        title = f"Will Bitcoin's daily close on Coinbase be above $100,000 on {_day(target)}?"
        fields: dict[str, Any] = {**_common(qid, title), "scheduled_resolution_time": target + timedelta(days=2)}
        return BinaryQuestion(**fields)

    near, far = question(7302, 9), question(7304, 45)
    near_elig, far_elig = qf.classify(near), qf.classify(far)
    assert near_elig.route == far_elig.route == "override"
    assert qf.forecast_sync(near, near_elig).route == "override"  # fresh data, 9 days: stays override
    result = qf.forecast_sync(far, far_elig)
    assert result.route == "blend"
    assert "horizon_outside_override_range" in result.diagnostics["fallbacks"]


# ----------------------------------------------------------------------------- P2: aliased leak


PUBLISH_LOGGERS = (
    "metaculus_bot.publish_hardening",
    "metaculus_bot.publish_gate",
    "metaculus_bot.final_validation",
    "metaculus_bot.comment_queue",
    "metaculus_bot.floor_prior",
    "metaculus_bot.quant.shadow",
    "metaculus_bot.cost_governor",
)


async def test_p2_publish_path_log_records_carry_no_posted_value(wire, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    bot = _bot({"cb": QuantMode.OVERRIDE}, FakeHttp())
    await bot._run_individual_question(_btc_binary(7303))
    posted = wire.forecasts[0][0]["probability_yes"]
    renders = {repr(posted), f"{posted:.2f}", f"{posted:.3f}", f"{posted:.4f}"}
    for rec in caplog.records:
        if rec.name in PUBLISH_LOGGERS:
            msg = rec.getMessage()
            numbers = set(re.findall(r"\d+\.\d+", msg))
            assert not (numbers & renders), f"{rec.name} logged the posted value: {msg}"


# ------------------------------------------------------------------- S3: workflow attempt ledger


def test_s3_loop_marks_every_bot_run_attempted_before_it_starts() -> None:
    yml = (REPO / ".github/workflows/forecast-loop.yml").read_text()
    body = yml[yml.index("run_bot() {") :]
    body = body[: body.index("python main.py")]
    assert "poll_open_questions.py mark-attempted" in body
