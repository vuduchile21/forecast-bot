"""edges-1 item 1: research-first tiers, E7's operational gates, the startup model probe, and the season simulation.

14_edge_plan_locked.md "Critical defect": every tier above FLOOR keeps a cheap agentic research loop, and spend goes
to research first, then final-forecast effort, then samples. These tests pin the composition rule, the loop plumbing
from the governor's plan down to the agentic transport, the gates (max effort without verbosity, max_tokens >= 32k,
the donated key serving each model), and the budget under the redesigned tiers.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from forecasting_tools import GeneralLlm

from metaculus_bot import cli, model_probe
from metaculus_bot import tier_profiles as tp
from metaculus_bot.cost_governor import CostGovernor, GovernorConfig
from metaculus_bot.llm_configs import (
    MAX_EFFORT_MIN_OUTPUT_TOKENS,
    PROBE_FALLBACK_MODEL,
    TIER_HAIKU_MAX_FORECASTER,
    TIER_LUNA_MAX_FORECASTER,
    llm_effort,
    max_effort_slot_problems,
)
from metaculus_bot.research import agentic_gap_fill
from metaculus_bot.research.agentic import llm as agentic_llm
from metaculus_bot.research.agentic.types import LoopConfig
from metaculus_bot.research.tier_plan import research_plan_scope
from metaculus_bot.tier_profiles import TIER_PROFILES, Tier, est_cost_usd
from tests.test_cost_governor import Clock

LLM_TIERS = (Tier.FULL, Tier.LEAN, Tier.MINIMAL)


@pytest.fixture(autouse=True)
def _fresh_profiles():
    tp.rebuild_tier_profiles([])
    yield
    tp.rebuild_tier_profiles([])


# ------------------------------------------------------------------------------- composition


class TestResearchFirstComposition:
    def test_every_llm_tier_funds_the_loop(self) -> None:
        for tier in LLM_TIERS:
            comp = TIER_PROFILES[tier].composition
            assert comp is not None
            assert comp.loop is not None
            assert comp.priority_log[0].startswith("research:"), comp.priority_log

    def test_priority_order_is_research_then_effort_then_samples(self) -> None:
        for tier in LLM_TIERS:
            comp = TIER_PROFILES[tier].composition
            assert comp is not None
            log = comp.priority_log
            kinds = [entry.split(":")[0] for entry in log]
            assert kinds[0] == "research"
            assert kinds[1] == "effort"
            assert all(k == "sample" for k in kinds[2:])

    @pytest.mark.parametrize("budget", [0.02, 0.025, 0.03, 0.04, 0.06, 0.08, 0.11, 0.15, 0.2, 0.25, 0.3, 0.5])
    def test_no_sample_is_bought_while_research_or_effort_could_still_be_upgraded(self, budget: float) -> None:
        tb = tp.TierBudget(Tier.LEAN, budget, 0.0, frozenset(), None, None)
        comp = tp.compose(tb)
        assert comp.loop is not None
        samples = len(comp.members) - 1
        if samples > 0:
            # a sample was bought, so the next richer loop could not have fit with the cheapest member...
            richer = [lo for lo in tp.LOOP_LADDER if lo.est_cost_usd > comp.loop.est_cost_usd]
            for lo in richer:
                assert lo.est_cost_usd + min(m.est_cost_usd for m in tp.EFFORT_LADDER) > budget
            # ...and the first member is at the top of the effort ladder
            assert comp.members[0].effort_rank == max(m.effort_rank for m in tp.EFFORT_LADDER)

    def test_research_level_is_monotone_in_budget(self) -> None:
        ranks = []
        for cents in range(2, 60):
            comp = tp.compose(tp.TierBudget(Tier.LEAN, cents / 100, 0.0, frozenset(), None, None))
            ranks.append(tp.LOOP_LADDER.index(comp.loop))  # type: ignore[arg-type]
        assert ranks == sorted(ranks)

    def test_the_loop_is_never_dropped_even_below_its_cost(self) -> None:
        comp = tp.compose(tp.TierBudget(Tier.MINIMAL, 0.001, 0.0, frozenset(), None, None))
        assert comp.loop is tp.LOOP_LADDER[0]
        assert "research:min_forced" in comp.priority_log

    def test_member_count_is_capped_and_costs_add_up(self) -> None:
        comp = tp.compose(tp.TierBudget(Tier.FULL, 5.0, 0.01, frozenset(), None, None))
        assert len(comp.members) == tp.MAX_MEMBERS
        assert comp.loop is not None
        total = 0.01 + comp.loop.est_cost_usd + sum(m.est_cost_usd for m in comp.members)
        assert comp.est_cost_usd == pytest.approx(total, abs=1e-4)

    def test_tier_costs_are_ordered_and_within_budget(self) -> None:
        costs = [TIER_PROFILES[t].est_cost_usd for t in LLM_TIERS]
        assert costs == sorted(costs, reverse=True)
        for tier in LLM_TIERS:
            assert TIER_PROFILES[tier].est_cost_usd <= tp.TIER_BUDGETS[tier].budget_usd + 1e-9
        assert est_cost_usd(Tier.FLOOR, "binary") < est_cost_usd(Tier.MINIMAL, "binary")

    def test_e7_members_are_used(self) -> None:
        full = {llm.model for llm in TIER_PROFILES[Tier.FULL].forecaster_llms}
        assert full == {TIER_HAIKU_MAX_FORECASTER.model, TIER_LUNA_MAX_FORECASTER.model}
        assert all(llm_effort(llm) == "max" for llm in TIER_PROFILES[Tier.FULL].forecaster_llms)
        assert all(llm_effort(llm) == "max" for llm in TIER_PROFILES[Tier.LEAN].forecaster_llms)
        assert llm_effort(TIER_PROFILES[Tier.MINIMAL].forecaster_llms[0]) in {"xhigh", "max"}

    def test_loop_driver_override_selects_a_named_driver(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(tp.TIER_LOOP_DRIVER_OVERRIDE_ENV, "LEAN=haiku_max, MINIMAL=nonsense")
        profiles = tp.build_tier_profiles()
        driver = profiles[Tier.LEAN].research.loop_driver
        assert driver is not None
        assert driver.model == "anthropic/claude-haiku-5.5"
        assert profiles[Tier.MINIMAL].research.loop_driver == TIER_PROFILES[Tier.MINIMAL].research.loop_driver


# ------------------------------------------------------------------------------------- E7 gates


class TestE7Gates:
    def test_every_high_effort_tier_slot_passes_the_gates(self) -> None:
        llms = [
            llm
            for profile in TIER_PROFILES.values()
            for llm in (*profile.forecaster_llms, profile.fallback_llm)
            if llm is not None
        ]
        assert max_effort_slot_problems(llms) == []

    def test_anthropic_max_is_real_max_without_verbosity(self) -> None:
        kwargs = TIER_HAIKU_MAX_FORECASTER.litellm_kwargs
        assert kwargs["reasoning"] == {"effort": "max"}
        assert "verbosity" not in kwargs
        assert int(kwargs["max_tokens"]) >= MAX_EFFORT_MIN_OUTPUT_TOKENS

    def test_the_gate_catches_verbosity_and_a_small_cap(self) -> None:
        fake = SimpleNamespace(
            model="openrouter/anthropic/claude-x",
            litellm_kwargs={"reasoning": {"effort": "max"}, "verbosity": "low", "max_tokens": 16_000},
        )
        problems = max_effort_slot_problems([cast(GeneralLlm, fake)])
        assert len(problems) == 2

    def test_loop_calls_carry_max_tokens_at_least_32k(self) -> None:
        for tier in LLM_TIERS:
            cap = TIER_PROFILES[tier].research.loop_max_output_tokens
            assert cap is not None
            assert cap >= MAX_EFFORT_MIN_OUTPUT_TOKENS

    async def test_the_agentic_transport_sends_the_plan_max_tokens(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[dict[str, Any]] = []

        async def acompletion(**kwargs: Any) -> Any:
            seen.append(kwargs)
            return {"ok": True}

        monkeypatch.setattr(agentic_llm, "acompletion", acompletion)
        call = agentic_llm.build_default_llm_call(
            LoopConfig(model="openai/gpt-6-luna", reasoning_effort="high", max_output_tokens=64_000)
        )
        await cast(Any, call).single_attempt([{"role": "user", "content": "hi"}], None)
        assert seen[0]["max_tokens"] == 64_000
        assert seen[0]["reasoning_effort"] == "high"
        assert "verbosity" not in seen[0]

    async def test_without_a_plan_the_transport_leaves_max_tokens_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[dict[str, Any]] = []

        async def acompletion(**kwargs: Any) -> Any:
            seen.append(kwargs)
            return {"ok": True}

        monkeypatch.setattr(agentic_llm, "acompletion", acompletion)
        call = agentic_llm.build_default_llm_call(LoopConfig(model="openai/gpt-x"))
        await cast(Any, call).single_attempt([{"role": "user", "content": "hi"}], None)
        assert "max_tokens" not in seen[0]


# ------------------------------------------------------------------------------- loop plumbing


class TestLoopPlumbing:
    def test_plan_driver_wins_over_the_opus_default(self) -> None:
        plan = TIER_PROFILES[Tier.LEAN].research
        with research_plan_scope(plan):
            assert agentic_gap_fill.selected_loop_config() == plan.loop_driver
            caps = agentic_gap_fill._plan_loop_caps()
        assert caps == {"max_steps": plan.loop_max_steps, "max_output_tokens": plan.loop_max_output_tokens}
        assert agentic_gap_fill.selected_loop_config() != plan.loop_driver  # outside the scope: nostream's driver
        assert agentic_gap_fill._plan_loop_caps() == {}

    async def test_run_with_fallback_builds_the_tier_loop_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: list[LoopConfig] = []

        async def fake_loop(system: str, brief: str, tools: Any, config: LoopConfig, **_: Any) -> Any:
            captured.append(config)

            class R:
                telemetry = type("T", (), {"concluded_early": True, "tool_calls": 3, "deadline_hit": False})()
                continuation_context = None

            return R()

        monkeypatch.setattr(agentic_gap_fill, "run_agentic_loop", fake_loop)
        plan = TIER_PROFILES[Tier.MINIMAL].research
        with research_plan_scope(plan):
            _result, config, driver = await agentic_gap_fill._run_with_fallback(
                "s",
                "b",
                [],
                "q1",
                is_mantic=False,
                remaining_research_s=None,
                on_error=None,
                initial_images=[],
                resolution_source_urls=[],
                bin_labels=None,
            )
        assert plan.loop_driver is not None
        assert driver == plan.loop_driver
        assert config.model == plan.loop_driver.model
        assert config.reasoning_effort == "high"
        assert config.max_tool_calls == plan.loop_driver.max_tool_calls
        assert config.max_steps == plan.loop_max_steps
        assert config.max_output_tokens == plan.loop_max_output_tokens


# ------------------------------------------------------------------------------------- probe


def _poster(responses: dict[str, tuple[int, str]], calls: list[str]):
    def poster(url: str, body: Any, headers: Any, timeout: float) -> tuple[int, str]:
        calls.append(body["model"])
        assert body["provider"] == {"only": [body["model"].split("/")[0]], "allow_fallbacks": False}
        assert body["max_tokens"] <= 16
        assert headers["Authorization"] == "Bearer sk-donated"
        return responses.get(body["model"], (200, "{}"))

    return poster


class TestModelProbe:
    def test_classification(self) -> None:
        assert model_probe.classify_response(200, "") == "served"
        assert model_probe.classify_response(404, "") == "not_served"
        assert model_probe.classify_response(400, '{"error":"x is not a valid model ID"}') == "not_served"
        assert model_probe.classify_response(403, "model not allowed for this key") == "not_served"
        assert model_probe.classify_response(400, "bad request: messages") == "unknown"
        assert model_probe.classify_response(402, "insufficient credits") == "unknown"
        assert model_probe.classify_response(503, "no endpoints") == "unknown"

    def test_an_unserved_haiku_falls_back_to_luna_everywhere_with_an_alert(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setenv("OAI_ANTH_OPENROUTER_KEY", "sk-donated")
        calls: list[str] = []
        poster = _poster({"anthropic/claude-haiku-5.5": (404, "No endpoints found")}, calls)
        with caplog.at_level("INFO"):
            outcome = model_probe.run_startup_probe(poster=poster, cache_path=tmp_path / "probe.json")
        assert outcome.unserved == ["anthropic/claude-haiku-5.5"]
        assert model_probe.last_probe_fallbacks() == 1
        for profile in TIER_PROFILES.values():
            for llm in (*profile.forecaster_llms, profile.fallback_llm):
                if llm is not None:
                    assert "haiku" not in llm.model
        # every tier above FLOOR still has members and a loop
        for tier in LLM_TIERS:
            assert TIER_PROFILES[tier].forecaster_llms
            assert TIER_PROFILES[tier].research.gap_fill
        assert "MODEL_PROBE_FALLBACK: model=anthropic/claude-haiku-5.5 fallback=openai/gpt-6-luna" in caplog.text
        assert PROBE_FALLBACK_MODEL["anthropic/claude-haiku-5.5"] == "openai/gpt-6-luna"

    def test_an_unserved_terra_loop_driver_falls_back(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("OAI_ANTH_OPENROUTER_KEY", "sk-donated")
        poster = _poster({"openai/gpt-6.1-terra": (403, "model is not enabled for this key")}, [])
        model_probe.run_startup_probe(poster=poster, cache_path=tmp_path / "p.json")
        driver = TIER_PROFILES[Tier.FULL].research.loop_driver
        assert driver is not None
        assert driver.model == "openai/gpt-6-luna"

    def test_unknown_never_swaps(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("OAI_ANTH_OPENROUTER_KEY", "sk-donated")

        def boom(*_a: Any) -> tuple[int, str]:
            raise ConnectionError("refused")

        before = [llm.model for llm in TIER_PROFILES[Tier.FULL].forecaster_llms]
        outcome = model_probe.run_startup_probe(poster=boom, cache_path=tmp_path / "p.json")
        assert {r.status for r in outcome.results} == {"unknown"}
        assert outcome.unserved == []
        assert [llm.model for llm in TIER_PROFILES[Tier.FULL].forecaster_llms] == before

    def test_probe_checks_every_tier_model_and_caches_for_a_day(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("OAI_ANTH_OPENROUTER_KEY", "sk-donated")
        calls: list[str] = []
        cache = tmp_path / "probe.json"
        model_probe.run_startup_probe(poster=_poster({}, calls), cache_path=cache)
        assert set(calls) == set(tp.tier_models())
        assert {"anthropic/claude-haiku-5.5", "openai/gpt-6-luna", "openai/gpt-6.1-terra"} <= set(calls)
        calls.clear()
        model_probe.run_startup_probe(poster=_poster({}, calls), cache_path=cache)
        assert calls == []  # fresh cache: no second probe
        data = json.loads(cache.read_text())
        data["checked_at"] -= model_probe.MODEL_PROBE_TTL_S + 1
        cache.write_text(json.dumps(data))
        model_probe.run_startup_probe(poster=_poster({}, calls), cache_path=cache)
        assert calls  # stale: probed again

    def test_no_key_means_unknown_and_no_network(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.delenv("OAI_ANTH_OPENROUTER_KEY", raising=False)
        calls: list[str] = []
        outcome = model_probe.run_startup_probe(poster=_poster({}, calls), cache_path=tmp_path / "p.json")
        assert calls == []
        assert outcome.unserved == []

    def test_switch_off(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv(model_probe.MODEL_PROBE_ENABLED_ENV, "false")
        calls: list[str] = []
        assert model_probe.run_startup_probe(poster=_poster({}, calls), cache_path=tmp_path / "p").results == []
        assert calls == []

    def test_fallback_count_is_alertable_in_the_cli(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("OAI_ANTH_OPENROUTER_KEY", "sk-donated")
        model_probe.run_startup_probe(
            poster=_poster({"anthropic/claude-haiku-5.5": (404, "")}, []), cache_path=tmp_path / "p.json"
        )
        assert cli._fork_alertable_count() >= 1


# --------------------------------------------------------------------------- season simulation


def simulate_season(
    *,
    budget: float,
    n_questions: int = 850,
    days: float = 120,
    quant_share: float = 0.0,
    cost_noise: tuple[float, float] = (0.7, 1.4),
    settle_lag: float = 0.4,
    seed: int = 7,
    question_mix: tuple[str, ...] = ("binary", "binary", "binary", "numeric", "multiple_choice", "discrete"),
) -> tuple[float, Counter[str], int]:
    """test_cost_governor's season replay plus a quant share: returns (spent, tiers, questions with a research loop).

    A quant-share question is routed to QUANT_ONLY (quant override), which is what GOV_QUANT_SHARE paces for.
    """
    rng = random.Random(seed)  # noqa: S311  # simulation noise, not crypto
    start = datetime(2027, 1, 5, tzinfo=UTC)
    clock = Clock(start)
    qpd = n_questions / days
    spent = 0.0
    unsettled = 0.0
    tiers: Counter[str] = Counter()
    with_loop = 0
    for i in range(n_questions):
        clock.now = start + timedelta(days=days * i / n_questions)

        def fetcher(_k: str, _t: float, spent: float = spent, unsettled: float = unsettled) -> dict[str, Any]:
            return {"limit": budget, "limit_remaining": budget - (spent - unsettled), "usage": spent - unsettled}

        gov = CostGovernor(
            GovernorConfig(
                season_end=(start + timedelta(days=days)).date(), questions_per_day=qpd, quant_share=quant_share
            ),
            api_key="k",
            fetcher=fetcher,
            clock=clock,
        )
        gov.refresh_balance()
        qtype = question_mix[i % len(question_mix)]
        is_quant = rng.random() < quant_share
        tier, _, _ = gov.choose_tier(qtype, quant_route="replace" if is_quant else None)
        charge = est_cost_usd(tier, qtype) * rng.uniform(*cost_noise)
        if spent + charge > budget:
            tier, charge = Tier.FLOOR, 0.0
        tiers[tier.value] += 1
        if TIER_PROFILES[tier].research.gap_fill:
            with_loop += 1
        spent += charge
        unsettled = charge * settle_lag
    return spent, tiers, with_loop


SIM_GRID = [(b, q) for b in (100.0, 200.0) for q in (0.0, 0.2, 0.4)]


class TestSeasonSimulationEdges1:
    @pytest.mark.parametrize(("budget", "quant_share"), SIM_GRID)
    def test_budget_holds_and_nothing_is_skipped(self, budget: float, quant_share: float) -> None:
        spent, tiers, with_loop = simulate_season(budget=budget, quant_share=quant_share)
        assert sum(tiers.values()) == 850  # every question got a tier: none skipped
        assert spent <= budget - GovernorConfig(season_end=datetime(2027, 5, 5).date()).safety_margin_usd + 1.0
        assert tiers["FLOOR"] <= 10  # pacing, not the floor, carries the season
        llm_questions = sum(tiers[t.value] for t in LLM_TIERS)
        assert with_loop == llm_questions  # every LLM-tier question ran the research loop
        assert spent >= 0.55 * budget * (1 - quant_share) or quant_share > 0  # pacing, not hoarding

    @pytest.mark.parametrize(("budget", "quant_share"), SIM_GRID)
    def test_cost_overrun_still_fits(self, budget: float, quant_share: float) -> None:
        spent, tiers, _ = simulate_season(budget=budget, quant_share=quant_share, cost_noise=(1.3, 1.8), seed=11)
        assert spent <= budget
        assert sum(tiers.values()) == 850

    def test_200_dollars_buys_richer_tiers_than_100(self) -> None:
        _, t100, _ = simulate_season(budget=100.0)
        _, t200, _ = simulate_season(budget=200.0)
        assert t200["FULL"] + t200["LEAN"] >= t100["FULL"] + t100["LEAN"]
        assert t200["FULL"] > t100["FULL"]
