"""QA1-18: the guards a quant forecast must pass before any class may go to override or blend.

Unit tests drive each guard in ``metaculus_bot/quant/guards.py``; the end-to-end tests drive
``_run_individual_question`` with the real publish path (``wire``) and check what would be POSTED:
a guard that fails on a routed class defers to the LLM, a SHADOW class still posts the LLM and records
the verdict, and the override route issues one governor plan and runs the full M3 pass first.
"""

from __future__ import annotations

import dataclasses
import json
import math
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from forecasting_tools import NumericQuestion

import metaculus_bot.forecaster as forecaster_module
from metaculus_bot import final_validation
from metaculus_bot.m3.checker import QuestionView, ResolutionSpec, check_question
from metaculus_bot.numeric.grid_distribution import distribution_from_grid_cdf
from metaculus_bot.quant import guards
from metaculus_bot.quant.routing import QuantMode, mode_for, parse_class_modes
from tests.quant.test_quant_e2e import TARGET_DAY, FakeHttp, FakePost, _bot, _btc_binary, _common, _day
from tests.quant.test_quant_e2e import wire as wire  # fixture re-export

HOUR = timedelta(hours=1)


# ------------------------------------------------------------------------------------------- unit


class TestStaleness:
    def test_fresh_passes(self) -> None:
        assert guards.staleness_guard("cb", HOUR, timedelta(hours=26)) is None

    def test_no_freshness_limit_defers(self) -> None:
        assert guards.staleness_guard("newsource", HOUR, None) == "guard_no_freshness_limit"

    def test_unknown_observation_time_defers(self) -> None:
        assert guards.staleness_guard("cb", None, timedelta(hours=26)) == "guard_staleness_unknown"

    def test_an_observation_in_the_future_defers(self) -> None:
        assert guards.staleness_guard("cb", -3 * HOUR, timedelta(hours=26)) == "guard_future_observation"

    def test_a_live_count_query_carries_no_observation_time(self) -> None:
        assert guards.staleness_guard("usgs", None, HOUR) is None


class TestM3Scale:
    def _spec(self, **kw: Any) -> ResolutionSpec:
        return ResolutionSpec(**kw)

    def test_no_spec_is_doubt(self) -> None:
        assert guards.m3_scale_guard(None) == "guard_m3_unavailable"

    @pytest.mark.parametrize(
        "line",
        [
            "a number in the criteria (95000) sits outside the question range by a factor of ~0.001; check units/scale",
            "source reports in x1000 but the question unit is 'USD' (x1); convert before forecasting",
            "threshold is in basis points: 25 bps = 0.25 percentage points",
        ],
    )
    def test_a_units_warning_defers(self, line: str) -> None:
        assert guards.m3_scale_guard(self._spec(warnings=[line])) == "guard_m3_scale_warning"

    def test_a_reported_multiple_defers(self) -> None:
        assert guards.m3_scale_guard(self._spec(reported_scale=1e6)) == "guard_m3_reported_scale"
        assert guards.m3_scale_guard(self._spec(question_unit_scale=1e9)) == "guard_m3_reported_scale"

    def test_a_clean_spec_passes(self) -> None:
        assert guards.m3_scale_guard(self._spec(warnings=["no timezone stated for the target date"])) is None


class TestThresholdScale:
    def test_a_thousands_slip_defers(self) -> None:
        assert guards.threshold_scale_guard(100.0, 95_000.0, level_series=True) == "guard_threshold_scale"
        assert guards.threshold_scale_guard(100_000.0, 95.0, level_series=True) == "guard_threshold_scale"

    def test_a_plausible_threshold_passes(self) -> None:
        assert guards.threshold_scale_guard(100_000.0, 95_000.0, level_series=True) is None
        assert guards.threshold_scale_guard(-0.5, 1.2, level_series=True) is None, "a sign change is not a units slip"

    def test_count_and_window_classes_are_not_ratio_tested(self) -> None:
        assert guards.threshold_scale_guard(7.0, 0.1, level_series=False) is None

    def test_not_finite_defers(self) -> None:
        assert guards.threshold_scale_guard(math.nan, 95_000.0, level_series=True) == "guard_not_finite"


class TestBounds:
    @pytest.mark.parametrize(("p", "why"), [(math.nan, "guard_not_finite"), (1.2, "guard_probability_out_of_bounds")])
    def test_binary(self, p: float, why: str) -> None:
        assert guards.binary_bounds_guard(p) == why
        assert guards.binary_bounds_guard(0.4) is None

    def _q(self, *vals: float) -> dict[float, float]:
        return dict(zip((0.05, 0.25, 0.5, 0.75, 0.95), vals, strict=True))

    def test_numeric(self) -> None:
        cdf = [i / 10 for i in range(11)]
        ok = self._q(80, 90, 95, 100, 110)
        assert guards.numeric_bounds_guard(ok, cdf, lower=50, upper=150, spec=None) is None
        assert (
            guards.numeric_bounds_guard(self._q(80, 99, 95, 100, 110), cdf, lower=50, upper=150, spec=None)
            == "guard_quantiles_not_monotone"
        )
        assert (
            guards.numeric_bounds_guard(self._q(95, 95, 95, 95, 95), cdf, lower=50, upper=150, spec=None)
            == "guard_degenerate_spread"
        )
        assert (
            guards.numeric_bounds_guard(self._q(800, 900, 950, 1000, 1100), cdf, lower=50, upper=150, spec=None)
            == "guard_median_off_range"
        )
        assert (
            guards.numeric_bounds_guard(ok, [0.0, 0.6, 0.5, 1.0], lower=50, upper=150, spec=None)
            == "guard_cdf_not_monotone"
        )
        assert (
            guards.numeric_bounds_guard(ok, [0.0, math.nan, 1.0], lower=50, upper=150, spec=None)
            == "guard_cdf_out_of_bounds"
        )

    def test_numeric_median_fails_m3s_own_check(self) -> None:
        spec = ResolutionSpec(lower_bound=100.0, upper_bound=150.0, open_lower_bound=False, open_upper_bound=True)
        quantiles = self._q(60, 70, 80, 120, 140)  # median 80, below a CLOSED lower bound of 100
        assert (
            guards.numeric_bounds_guard(quantiles, [0.0, 1.0], lower=100, upper=150, spec=spec)
            == "guard_m3_median_check"
        )


def test_every_class_is_shadow_by_default() -> None:
    for series_class in ("price_rw", "fx_rw", "yield_rw", "count_nb", "space_weather", "econ_release", "equity_rw"):
        assert mode_for("cb:BTC-USD", series_class, parse_class_modes("")) is QuantMode.SHADOW
    assert mode_for("cb:BTC-USD", "price_rw", parse_class_modes(None)) is QuantMode.SHADOW


# ------------------------------------------------------------------------------------- end to end


def _with_spec(bot: Any, **changes: Any) -> None:
    """Hand the quant path a classify-time M3 spec carrying ``changes`` (a units warning, a scale)."""
    real = bot._quant.classify

    def classify(question: Any) -> Any:
        elig = real(question)
        spec = elig.spec if elig.spec is not None else ResolutionSpec()
        return dataclasses.replace(elig, spec=dataclasses.replace(spec, **changes))

    bot._quant.classify = classify


class TestRoutedClassesDeferOnDoubt:
    @pytest.mark.parametrize("mode", [QuantMode.OVERRIDE, QuantMode.BLEND])
    async def test_an_m3_units_warning_posts_the_llm_alone(self, wire: FakePost, mode: QuantMode) -> None:
        bot = _bot({"cb": mode}, FakeHttp(), llm_value=0.42)
        _with_spec(bot, warnings=["source reports in x1000; convert before forecasting"])
        await bot._run_individual_question(_btc_binary(7501))
        assert "research" in bot.llm_calls
        assert wire.forecasts[0][0]["probability_yes"] == pytest.approx(0.42), "the LLM alone, no quant half"
        assert "## Blend" not in wire.comments[0]["text"]

    async def test_a_missing_m3_spec_is_doubt(self, wire: FakePost) -> None:
        bot = _bot({"cb": QuantMode.OVERRIDE}, FakeHttp(), llm_value=0.42)
        real = bot._quant.classify
        bot._quant.classify = lambda q: dataclasses.replace(real(q), spec=None)
        await bot._run_individual_question(_btc_binary(7502))
        assert wire.forecasts[0][0]["probability_yes"] == pytest.approx(0.42)

    async def test_a_numeric_median_off_a_closed_bound_defers(self, wire: FakePost) -> None:
        title = f"What will the closing price of BTC-USD on Coinbase be on {_day(TARGET_DAY)}?"
        q = NumericQuestion(
            **_common(7503, title),
            lower_bound=50_000.0,
            upper_bound=150_000.0,
            open_lower_bound=True,
            open_upper_bound=True,
            cdf_size=201,
        )
        llm_cdf = distribution_from_grid_cdf(q, [0.001 + 0.998 * i / 200 for i in range(201)])
        bot = _bot({"price_rw": QuantMode.OVERRIDE}, FakeHttp(), llm_value=llm_cdf)
        # M3 reads a closed lower bound far above the series level: the quant median fails its check
        _with_spec(bot, lower_bound=120_000.0, upper_bound=150_000.0, open_lower_bound=False)
        await bot._run_individual_question(q)
        assert "research" in bot.llm_calls


class TestShadowKeepsScoringData:
    async def test_a_shadow_forecast_failing_a_guard_is_saved_with_its_verdict(
        self, wire: FakePost, tmp_path: Path
    ) -> None:
        bot = _bot({}, FakeHttp(), llm_value=0.61)
        _with_spec(bot, reported_scale=1e3)
        await bot._run_individual_question(_btc_binary(7511))
        assert wire.forecasts[0][0]["probability_yes"] == pytest.approx(0.61)
        await bot.drain_shadow_tasks()  # QA5 N-20: saved in the background, after the post
        saved = json.loads((tmp_path / "cache" / "quant_shadow" / "107511.json").read_text())
        assert saved["diagnostics"]["guard"] == "guard_m3_reported_scale"

    async def test_a_clean_shadow_forecast_records_a_pass(self, wire: FakePost, tmp_path: Path) -> None:
        bot = _bot({}, FakeHttp(), llm_value=0.61)
        await bot._run_individual_question(_btc_binary(7512))
        await bot.drain_shadow_tasks()  # QA5 N-20: saved in the background, after the post
        saved = json.loads((tmp_path / "cache" / "quant_shadow" / "107512.json").read_text())
        assert saved["diagnostics"]["guard"] == "pass"


class TestOverrideRoute:
    def _count_plans(self, bot: Any) -> list[str | None]:
        calls: list[str | None] = []
        real = bot._plan_question

        def spy(question: Any, *, quant_route: str | None = None) -> Any:
            calls.append(quant_route)
            return real(question, quant_route=quant_route)

        bot._plan_question = spy
        return calls

    async def test_a_quant_only_post_issues_one_plan(self, wire: FakePost) -> None:
        bot = _bot({"cb": QuantMode.OVERRIDE}, FakeHttp())
        plans = self._count_plans(bot)
        await bot._run_individual_question(_btc_binary(7521))
        assert plans == ["replace"]

    async def test_a_deferred_override_issues_one_plan(self, wire: FakePost) -> None:
        bot = _bot({"cb": QuantMode.OVERRIDE}, FakeHttp(), llm_value=0.42)
        _with_spec(bot, reported_scale=1e3)
        plans = self._count_plans(bot)
        await bot._run_individual_question(_btc_binary(7522))
        assert plans == [None], "one LLM-tier plan; no quant-only plan committed first"

    async def test_the_full_m3_pass_runs_before_a_quant_only_post(self, wire: FakePost, monkeypatch) -> None:
        monkeypatch.setenv("M3_CHECKER_ENABLED", "true")
        seen: list[bool] = []

        async def full_m3(view: QuestionView, _llm: Any, *, allow_llm: bool, timeout_s: float) -> ResolutionSpec:
            seen.append(allow_llm)
            spec = check_question(view)
            spec.conflicts.append("threshold value: checker read 100000, LLM read 100 x1000")
            return spec

        monkeypatch.setattr(forecaster_module, "run_checker", full_m3)
        bot = _bot({"cb": QuantMode.OVERRIDE}, FakeHttp(), llm_value=0.42)
        await bot._run_individual_question(_btc_binary(7523))
        assert seen, "the M3 pass ran on the quant-only route"
        assert "research" in bot.llm_calls, "its threshold conflict deferred to the LLM"
        assert wire.forecasts[0][0]["probability_yes"] == pytest.approx(0.42)

    async def test_a_clean_full_m3_pass_lets_the_quant_post(self, wire: FakePost, monkeypatch) -> None:
        monkeypatch.setenv("M3_CHECKER_ENABLED", "true")

        async def full_m3(view: QuestionView, _llm: Any, *, allow_llm: bool, timeout_s: float) -> ResolutionSpec:
            spec = check_question(view)
            spec.llm_status = "ok"  # QA5 N-11: only a complete pass lets the quant post
            return spec

        monkeypatch.setattr(forecaster_module, "run_checker", full_m3)
        bot = _bot({"cb": QuantMode.OVERRIDE}, FakeHttp())
        await bot._run_individual_question(_btc_binary(7524))
        assert bot.llm_calls == []
        assert len(wire.forecasts) == 1

    async def test_m3_enabled_but_failing_is_doubt(self, wire: FakePost, monkeypatch) -> None:
        monkeypatch.setenv("M3_CHECKER_ENABLED", "true")

        async def broken(*_a: Any, **_k: Any) -> ResolutionSpec:
            raise RuntimeError("m3 down")

        monkeypatch.setattr(forecaster_module, "run_checker", broken)
        bot = _bot({"cb": QuantMode.OVERRIDE}, FakeHttp(), llm_value=0.42)
        await bot._run_individual_question(_btc_binary(7525))
        assert "research" in bot.llm_calls

    async def test_a_numeric_quant_only_post_registers_the_final_m3_scale_check(self, wire: FakePost) -> None:
        title = f"What will the closing price of BTC-USD on Coinbase be on {_day(TARGET_DAY)}?"
        q = NumericQuestion(
            **_common(7526, title),
            lower_bound=50_000.0,
            upper_bound=150_000.0,
            open_lower_bound=True,
            open_upper_bound=True,
            cdf_size=201,
        )
        bot = _bot({"price_rw": QuantMode.OVERRIDE}, FakeHttp())
        await bot._run_individual_question(q)
        assert bot.llm_calls == []
        check = final_validation._NUMERIC_CHECKS.get(7526)
        assert check is not None, "the publish-time validator now checks the quant median's scale too"
        assert check(95_000.0) == []
        assert any("units/scale" in p for p in check(95.0))
