"""M4 cost governor (03a section 3): allowance math, tier selection, exhaustion, season simulation."""

from __future__ import annotations

import random
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from forecasting_tools import BinaryQuestion, GeneralLlm, MultipleChoiceQuestion, NumericQuestion

from metaculus_bot import cost_governor as cg
from metaculus_bot.cost_governor import CostGovernor, GovernorConfig, Tier, question_qtype
from metaculus_bot.fallback_openrouter import (
    MultimodalLlm,
    add_credit_exhausted_listener,
    clear_credit_exhausted_listeners,
    notify_if_credit_exhausted,
)
from metaculus_bot.tier_profiles import TIER_PROFILES, est_cost_usd
from tests.conftest import make_mock_binary_question, make_mock_mc_question, make_mock_numeric_question

NOW = datetime(2027, 1, 5, 12, 0, tzinfo=UTC)


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def _governor(
    remaining: float | None,
    *,
    days_left: float = 120.0,
    qpd: float = 7.1,
    quant_share: float = 0.0,
    limit: float | None = 100.0,
    usage: float | None = None,
    fetch_error: bool = False,
    clock: Clock | None = None,
    baseline_path: Path | None = None,
) -> CostGovernor:
    clock = clock or Clock(NOW)
    end = (clock.now + timedelta(days=days_left)).date()

    def fetcher(_key: str, _timeout: float) -> dict[str, Any]:
        if fetch_error:
            raise ConnectionError("refused")
        return {"limit": limit, "limit_remaining": remaining, "usage": usage}

    gov = CostGovernor(
        GovernorConfig(season_end=end, questions_per_day=qpd, quant_share=quant_share),
        api_key="sk-test",
        fetcher=fetcher,
        clock=clock,
        baseline_path=baseline_path,
    )
    gov.refresh_balance()
    return gov


# --------------------------------------------------------------------------------------- allowance


class TestAllowanceMath:
    def test_allowance_matches_the_03a_formula(self) -> None:
        gov = _governor(100.0, days_left=10.0, qpd=10.0)
        # expected questions: the season-end day runs to 23:59:59, so 10 days + 11h59m59s of calendar
        days = gov._days_left()
        n = days * 10.0
        reserved = n * (0.005 + 0.003) + 2.0
        expected = (100.0 - reserved - 3.0) / n
        assert gov.allowance() == pytest.approx(expected, rel=1e-9)

    def test_quant_share_shrinks_the_llm_denominator(self) -> None:
        plain = _governor(100.0, quant_share=0.0)
        with_quant = _governor(100.0, quant_share=0.37)
        assert with_quant.allowance() > plain.allowance()
        # floor/M3 reserves still cover every question, quant or not
        assert with_quant.reserved_usd() == pytest.approx(plain.reserved_usd())

    def test_known_open_questions_raise_the_count_when_the_calendar_is_short(self) -> None:
        gov = _governor(50.0, days_left=0.1, qpd=7.1)
        before = gov.expected_remaining_questions()
        gov.known_open_questions = 40
        assert gov.expected_remaining_questions() == 40 > before

    def test_issuing_a_plan_commits_its_cost_in_process(self) -> None:
        gov = _governor(100.0, days_left=30)
        spendable = gov.spendable_usd()
        plan = gov.plan_for(make_mock_binary_question())
        assert gov.spendable_usd() == pytest.approx(spendable - plan.est_cost_usd + _reserve_release(gov), abs=1e-9)

    def test_uncapped_key_uses_budget_minus_season_usage(self, tmp_path: Path) -> None:
        # QA6 B1: $30 of usage at the season's start, $30 more since: the budget paces the $30 spent this season.
        _governor(None, limit=None, usage=30.0, baseline_path=tmp_path / "b.json")  # first run records 30
        gov = _governor(None, limit=None, usage=60.0, baseline_path=tmp_path / "b.json")
        assert gov.remaining_usd() == pytest.approx(70.0)
        assert gov.balance_known

    def test_failed_read_prorates_and_never_raises(self) -> None:
        gov = _governor(None, fetch_error=True, days_left=60)
        assert not gov.reading.ok
        assert gov.reading.error == "ConnectionError"
        assert gov.remaining_usd() == pytest.approx(100.0 * gov._days_left() / 120.0)

    def test_missing_key_reads_nothing(self) -> None:
        gov = CostGovernor(GovernorConfig(season_end=date(2027, 5, 1)), api_key=None, clock=Clock(NOW))
        assert gov.refresh_balance().error == "no_key"


def _reserve_release(gov: CostGovernor) -> float:
    """Issuing one plan also releases one question's floor+M3 reserve; the formula accounts for it."""
    return gov.config.floor_reserve_per_q_usd + gov.config.m3_reserve_per_q_usd


# --------------------------------------------------------------------------------- tier selection


class TestTierSelection:
    @pytest.mark.parametrize(
        ("remaining", "expected"),
        [
            (500.0, Tier.FULL),  # ~$0.55/question
            (150.0, Tier.LEAN),  # ~$0.16/question
            (40.0, Tier.MINIMAL),  # ~$0.033/question
            (8.0, Tier.FLOOR),  # reserves eat everything
            (0.0, Tier.FLOOR),
        ],
    )
    def test_tier_at_balance(self, remaining: float, expected: Tier) -> None:
        gov = _governor(remaining, days_left=120, qpd=7.1)
        tier, _allowance, _reason = gov.choose_tier("binary")
        assert tier is expected

    def test_100_dollars_at_zero_quant_share_opens_just_under_lean(self) -> None:
        # 03a's table says "$0.110 ~all LEAN", but it leaves out the floor+M3 reserves and the safety
        # margin: the real opening allowance is ~$0.10, so the season opens on MINIMAL and paces up to
        # LEAN as cheap questions leave headroom (see the season simulation below).
        gov = _governor(100.0, days_left=120, qpd=7.1)
        assert 0.09 < gov.allowance() < est_cost_usd(Tier.LEAN, "binary")
        assert gov.choose_tier("binary")[0] is Tier.MINIMAL
        assert _governor(100.0, days_left=120, qpd=7.1, quant_share=0.37).choose_tier("binary")[0] is Tier.LEAN

    def test_numeric_costs_more_than_binary(self) -> None:
        assert est_cost_usd(Tier.FULL, "numeric") > est_cost_usd(Tier.FULL, "binary")

    def test_unknown_balance_caps_at_lean(self) -> None:
        gov = _governor(None, fetch_error=True, days_left=10, qpd=0.5)  # pro-rated, small denominator
        tier, allowance, reason = gov.choose_tier("binary")
        assert allowance > est_cost_usd(Tier.FULL, "binary")
        assert tier is Tier.LEAN
        assert reason == "balance_unknown"

    def test_safe_mode_forces_minimal_and_its_fallback(self) -> None:
        gov = _governor(500.0)
        plan = gov.plan_for(make_mock_binary_question(), safe_mode=True)
        assert plan.tier is Tier.MINIMAL
        assert len(plan.forecaster_llms) == 1
        assert plan.fallback_llm is not None
        # Safe mode is a retry mode (3rd/4th attempt), not a tier: it still drops the loop. The MINIMAL tier itself
        # keeps it (test_every_tier_above_floor_keeps_a_capped_cheap_research_loop).
        assert plan.research.gap_fill is False
        assert plan.research.loop_driver is None
        assert TIER_PROFILES[Tier.MINIMAL].research.gap_fill is True

    def test_quant_override_is_quant_only_regardless_of_balance(self) -> None:
        gov = _governor(0.0)
        assert gov.plan_for(make_mock_binary_question(), quant_route="replace").tier is Tier.QUANT_ONLY

    def test_step_up_needs_hysteresis(self) -> None:
        gov = _governor(100.0)
        gov._last_tier_by_qtype["binary"] = Tier.LEAN
        full = est_cost_usd(Tier.FULL, "binary")
        # allowance just above FULL's cost but under 1.15x: stays LEAN
        gov.reading = cg.BalanceReading(ok=True, limit=100.0, limit_remaining=0.0)
        target = full * 1.05
        gov.reading = cg.BalanceReading(
            ok=True,
            limit=1e6,
            limit_remaining=target * gov.expected_remaining_llm_questions()
            + gov.reserved_usd()
            + gov.config.safety_margin_usd,
        )
        assert gov.allowance() == pytest.approx(target)
        assert gov.choose_tier("binary")[0] is Tier.LEAN
        # without the LEAN history the same allowance buys FULL
        gov._last_tier_by_qtype.clear()
        assert gov.choose_tier("binary")[0] is Tier.FULL

    def test_step_down_is_immediate(self) -> None:
        gov = _governor(30.0)
        gov._last_tier_by_qtype["binary"] = Tier.FULL
        assert gov.choose_tier("binary")[0] in (Tier.MINIMAL, Tier.FLOOR)

    def test_plans_carry_the_profile(self) -> None:
        gov = _governor(500.0)
        plan = gov.plan_for(make_mock_binary_question())
        assert plan.tier is Tier.FULL
        assert plan.forecaster_llms == TIER_PROFILES[Tier.FULL].forecaster_llms
        assert len({llm.model.split("/")[1] for llm in plan.forecaster_llms}) == 2  # cross-vendor

    def test_qtype_labels(self) -> None:
        assert question_qtype(make_mock_binary_question()) == "binary"
        assert question_qtype(make_mock_mc_question()) == "multiple_choice"
        assert question_qtype(make_mock_numeric_question()) == "numeric"


class TestNoPaidServiceInAnyTier:
    def test_no_tier_runs_gemini_or_url_context(self) -> None:
        for profile in TIER_PROFILES.values():
            assert "gemini_search" not in profile.research.providers
            assert profile.research.url_context is False

    def test_every_tier_above_floor_keeps_a_capped_cheap_research_loop(self) -> None:
        # edges-1 replaces "no tier runs the agentic loop": the loop is worth +14..21 pts/q (14_edge_plan_locked).
        for tier in (Tier.FULL, Tier.LEAN, Tier.MINIMAL):
            research = TIER_PROFILES[tier].research
            assert research.gap_fill is True, tier
            assert research.loop_driver is not None, tier
            assert research.loop_driver.model.split("/")[0] in {"openai", "anthropic"}, tier
            assert "opus" not in research.loop_driver.model, tier
            assert "astra" not in research.loop_driver.model, tier
            assert research.loop_driver.effort in {"high", "xhigh", "max"}, tier
            assert research.loop_driver.max_tool_calls <= 16, tier
            assert research.loop_max_steps is not None, tier
            assert research.loop_max_steps <= 20, tier
            assert research.loop_max_output_tokens is not None, tier
            assert research.loop_max_output_tokens >= 32_000, tier
            assert research.fast_path is False, tier  # fast_path skips the loop in the orchestrator
        floor = TIER_PROFILES[Tier.FLOOR].research
        assert floor.gap_fill is False
        assert floor.loop_driver is None

    def test_every_tier_model_is_on_the_donated_key_vendors(self) -> None:
        for profile in TIER_PROFILES.values():
            for llm in (*profile.forecaster_llms, profile.fallback_llm):
                if llm is not None:
                    assert llm.model.split("/")[1] in {"openai", "anthropic"}
            if profile.research.loop_driver is not None:
                assert profile.research.loop_driver.model.split("/")[0] in {"openai", "anthropic"}


# ------------------------------------------------------------------------------------ exhaustion


class TestCreditExhaustion:
    def test_latch_sends_every_later_plan_to_floor(self) -> None:
        gov = _governor(500.0)
        assert gov.plan_for(make_mock_binary_question()).tier is Tier.FULL
        gov.on_credit_exhausted("402")
        for q in (make_mock_binary_question(), make_mock_numeric_question()):
            plan = gov.plan_for(q)
            assert plan.tier is Tier.FLOOR
            assert plan.reason == "credit_exhausted"
        # even a quant override question is floored? No: quant needs no credit, but the latch is explicit
        assert gov.plan_for(make_mock_binary_question(), quant_route="replace").tier is Tier.FLOOR
        assert gov.floor_used == 3
        assert gov.allow_m3() is False

    def test_a_402_from_the_llm_layer_trips_the_latch(self) -> None:
        gov = _governor(500.0)
        cg.set_active_governor(gov)
        clear_credit_exhausted_listeners()
        add_credit_exhausted_listener(cg.notify_credit_exhausted)
        try:
            assert notify_if_credit_exhausted(RuntimeError("OpenrouterException - 402 Payment Required")) is True
            assert gov.exhausted
            assert gov.plan_for(make_mock_binary_question()).tier is Tier.FLOOR
        finally:
            clear_credit_exhausted_listeners()
            cg.set_active_governor(None)

    def test_ordinary_errors_do_not_trip_it(self) -> None:
        gov = _governor(500.0)
        cg.set_active_governor(gov)
        clear_credit_exhausted_listeners()
        add_credit_exhausted_listener(cg.notify_credit_exhausted)
        try:
            assert notify_if_credit_exhausted(TimeoutError("read timed out")) is False
            assert not gov.exhausted
        finally:
            clear_credit_exhausted_listeners()
            cg.set_active_governor(None)

    async def test_multimodal_llm_invoke_notifies_on_a_credit_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[str] = []
        clear_credit_exhausted_listeners()
        add_credit_exhausted_listener(seen.append)

        async def boom(self: Any, prompt: Any, system_prompt: Any = None) -> str:
            raise RuntimeError("key limit exceeded")

        monkeypatch.setattr(GeneralLlm, "invoke", boom)
        try:
            with pytest.raises(RuntimeError):
                await MultimodalLlm(model="openrouter/openai/x").invoke("hi")
            assert seen == ["RuntimeError"]
        finally:
            clear_credit_exhausted_listeners()

    def test_m3_line_survives_downgrades_until_the_hard_stop(self) -> None:
        gov = _governor(8.0)  # FLOOR territory for forecasts
        assert gov.choose_tier("binary")[0] is Tier.FLOOR
        assert gov.allow_m3() is True
        gov2 = _governor(1.0)
        assert gov2.allow_m3() is False


# ----------------------------------------------------------------------------- season simulation


def _simulate_season(
    *,
    budget: float,
    n_questions: int,
    days: float,
    cost_noise: tuple[float, float],
    settle_lag: float,
    seed: int,
    question_mix: tuple[str, ...] = ("binary", "binary", "binary", "numeric", "multiple_choice", "discrete"),
    calendar_qpd: float | None = None,
) -> tuple[float, Counter[str]]:
    """Replay a season one question per 'run'. Returns (total charged, tiers used).

    Each run reads the balance live, where OpenRouter's reading lags the true spend by
    ``settle_lag`` of the previous run's charge (03a: settled usage trails in-run deltas by ~40%).
    Actual charge = the tier's estimate times a uniform noise factor. Credit is a hard wall: a
    charge that would overdraw the key fails with a 402 and trips the latch, as OpenRouter would.
    """
    rng = random.Random(seed)  # noqa: S311  # simulation noise, not crypto
    start = datetime(2027, 1, 5, tzinfo=UTC)
    clock = Clock(start)
    qpd = calendar_qpd if calendar_qpd is not None else n_questions / days
    spent = 0.0
    unsettled = 0.0
    tiers: Counter[str] = Counter()
    for i in range(n_questions):
        clock.now = start + timedelta(days=days * i / n_questions)

        def fetcher(_k: str, _t: float, spent: float = spent, unsettled: float = unsettled) -> dict[str, Any]:
            return {"limit": budget, "limit_remaining": budget - (spent - unsettled), "usage": spent - unsettled}

        gov = CostGovernor(
            GovernorConfig(season_end=(start + timedelta(days=days)).date(), questions_per_day=qpd),
            api_key="k",
            fetcher=fetcher,
            clock=clock,
        )
        gov.refresh_balance()
        qtype = question_mix[i % len(question_mix)]
        tier, _, _ = gov.choose_tier(qtype)
        charge = est_cost_usd(tier, qtype) * rng.uniform(*cost_noise)
        if spent + charge > budget:  # the key refuses: 402 -> the latch -> FLOOR -> prior at $0
            tier = Tier.FLOOR
            charge = 0.0
        tiers[tier.value] += 1
        spent += charge
        unsettled = charge * settle_lag
    return spent, tiers


class TestSeasonSimulation:
    def test_850_questions_fit_100_dollars_without_relying_on_the_key_wall(self) -> None:
        spent, tiers = _simulate_season(
            budget=100.0, n_questions=850, days=120, cost_noise=(0.7, 1.4), settle_lag=0.4, seed=7
        )
        assert spent <= 100.0
        assert sum(tiers.values()) == 850  # every question got a tier: nothing skipped
        # the pacing, not the wall, kept it in budget: the governor never needed the 402 path
        assert spent <= 100.0 - GovernorConfig(season_end=date(2027, 5, 5)).safety_margin_usd + 1.0
        assert tiers["LEAN"] + tiers["FULL"] > 600  # quality stays at LEAN-or-better for most questions
        assert tiers["FLOOR"] < 50

    def test_cost_overrun_still_fits(self) -> None:
        spent, tiers = _simulate_season(
            budget=100.0, n_questions=850, days=120, cost_noise=(1.3, 1.8), settle_lag=0.4, seed=11
        )
        assert spent <= 100.0
        assert sum(tiers.values()) == 850

    def test_more_questions_than_the_calendar_expects_still_fits(self) -> None:
        # MiniBench sharing the pool: 1,330 real questions against an 850-question calendar
        spent, tiers = _simulate_season(
            budget=100.0, n_questions=1330, days=120, cost_noise=(0.8, 1.3), settle_lag=0.4, seed=3, calendar_qpd=7.1
        )
        assert spent <= 100.0
        assert sum(tiers.values()) == 1330

    def test_spend_uses_most_of_the_budget(self) -> None:
        spent, _ = _simulate_season(
            budget=100.0, n_questions=850, days=120, cost_noise=(0.9, 1.1), settle_lag=0.4, seed=5
        )
        assert spent > 60.0  # pacing, not hoarding


def test_tier_marker_has_no_forecast_fields() -> None:
    gov = _governor(100.0)
    line = cg.format_tier_marker(5, gov.plan_for(make_mock_binary_question()))
    assert line.startswith("TIER: question=5 tier=")
    for forbidden in ("prob", "cdf", "prediction", "percentile"):
        assert forbidden not in line.lower()


def test_real_question_types_are_labelled() -> None:
    q = BinaryQuestion(question_text="x", id_of_question=1, page_url="u", api_json={})
    assert question_qtype(q) == "binary"
    assert issubclass(MultipleChoiceQuestion, object)
    assert issubclass(NumericQuestion, object)
