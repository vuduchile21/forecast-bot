"""edges-1 item 5: the shadow-arm framework, critic arm B, MC log-pool arm D and ``score-shadow``.

The invariants pinned here: arms are off by default; a sampled arm computes and saves to the private cache only;
it never changes, delays or posts the production forecast; it never logs a forecast value; its spend is gated by
the governor and capped per arm; and ``score-shadow`` gives the paired mean difference with a bootstrap CI and the
locked switch-rule verdict.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from forecasting_tools import GeneralLlm, ReasonedPrediction
from forecasting_tools.data_models.multiple_choice_report import PredictedOption, PredictedOptionList
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.cost_governor import CostGovernor, GovernorConfig
from metaculus_bot.shadow_arms import core, critic, runner, score
from metaculus_bot.shadow_arms.core import arms_from_env, mean_forecast, sampled
from metaculus_bot.shadow_arms.runner import ShadowArmRunner
from tests.conftest import make_mock_binary_question, make_mock_mc_question
from tests.pipeline_test_helpers import make_e2e_bot, make_real_binary_question
from tests.test_no_forecast_values_in_logs import _load_filter


@pytest.fixture(autouse=True)
def _no_publish(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Every Metaculus publish entry point is a spy: a shadow arm must never call one (checked at teardown)."""
    calls: list[str] = []
    for cls in (MetaculusClient,):
        for name in (
            "post_binary_question_prediction",
            "post_numeric_question_prediction",
            "post_multiple_choice_question_prediction",
            "post_question_comment",
        ):
            if hasattr(cls, name):
                monkeypatch.setattr(cls, name, lambda *a, _n=name, **k: calls.append(_n))
    yield calls
    assert calls == [], f"a shadow arm published: {calls}"


LLM_A = GeneralLlm(model="openrouter/anthropic/claude-haiku-5.5")
LLM_B = GeneralLlm(model="openrouter/openai/gpt-6-luna")


def _binary_preds(*ps: float) -> list[ReasonedPrediction[float]]:
    return [ReasonedPrediction(prediction_value=p, reasoning=f"Model: x/y/m{i}\n\nwhy {i}") for i, p in enumerate(ps)]


def _mc_value(probs: dict[str, float]) -> PredictedOptionList:
    return PredictedOptionList(
        predicted_options=[PredictedOption(option_name=k, probability=v) for k, v in probs.items()]
    )


class FakeGovernor:
    def __init__(self, allowance: float = 1.0, exhausted: bool = False) -> None:
        self._allowance = allowance
        self.exhausted = exhausted
        self.extra = 0.0

    def allowance(self) -> float:
        return self._allowance

    def commit_extra(self, usd: float) -> None:
        self.extra += usd


def _runner(tmp_path: Path, arms: str, predictor: Any = None, **kw: Any) -> ShadowArmRunner:
    async def default_predictor(question: Any, research: str, llm: GeneralLlm) -> Any:
        return ReasonedPrediction(prediction_value=0.4, reasoning="Model: x\n\nalt")

    return ShadowArmRunner(
        arms_from_env(arms),
        predictor=predictor or default_predictor,
        governor=kw.pop("governor", FakeGovernor()),
        root=tmp_path / "shadow_arms",
        rosters=kw.pop("rosters", {"current_mix": (LLM_A, LLM_B), "upstream_parity": (LLM_A, LLM_B, LLM_A)}),
        **kw,
    )


def _bq(post_id: int = 70001) -> Any:
    q = make_mock_binary_question()
    q.id_of_post = post_id
    return q


def _shadow_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "SHADOW" in r.getMessage()]


# ------------------------------------------------------------------------------------------- config


class TestConfig:
    def test_off_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(core.SHADOW_ARMS_ENV, raising=False)
        assert arms_from_env() == []
        assert ShadowArmRunner.from_env(predictor=AsyncMock(), governor=None) is None

    def test_parse_and_clamp(self) -> None:
        arms = arms_from_env("critic_b:0.25:5, mc_logpool:1:0,bogus:1:1,upstream_parity:2:-3,current_mix:x:1")
        assert [(a.name, a.rate, a.budget_usd) for a in arms] == [
            ("critic_b", 0.25, 5.0),
            ("mc_logpool", 1.0, 0.0),
            ("upstream_parity", 1.0, 0.0),
        ]

    def test_sampling_is_deterministic_and_close_to_the_rate(self) -> None:
        picks = [sampled("critic_b", pid, 0.25) for pid in range(4000)]
        assert picks == [sampled("critic_b", pid, 0.25) for pid in range(4000)]
        assert 0.22 < sum(picks) / len(picks) < 0.28
        other = [sampled("current_mix", pid, 0.25) for pid in range(4000)]
        assert picks != other  # independent across arms
        assert not sampled("critic_b", None, 1.0)
        assert not sampled("critic_b", 5, 0.0)

    def test_workflow_passes_the_repo_variable_default_off(self) -> None:
        text = (Path(__file__).resolve().parents[1] / ".github/workflows/forecast-loop.yml").read_text()
        assert "SHADOW_ARMS: ${{ vars.SHADOW_ARMS || '' }}" in text


# ------------------------------------------------------------------------------------------- pooling


class TestPooling:
    def test_mean_matches_production_and_clips_binary(self) -> None:
        assert mean_forecast("binary", [{"p": 0.999}, {"p": 0.99}]) == {"p": 0.98}
        mc = mean_forecast("multiple_choice", [{"options": {"a": 0.6, "b": 0.4}}, {"options": {"a": 0.2, "b": 0.8}}])
        assert mc["options"]["a"] == pytest.approx(0.4)

    def test_logpool_is_geometric(self) -> None:
        members = [{"options": {"a": 0.7, "b": 0.2, "c": 0.1}}, {"options": {"a": 0.1, "b": 0.2, "c": 0.7}}]
        pooled = core.logpool_mc(members)["options"]
        expected = {k: math.sqrt(members[0]["options"][k] * members[1]["options"][k]) for k in "abc"}
        total = sum(expected.values())
        for k in "abc":
            assert pooled[k] == pytest.approx(expected[k] / total, rel=1e-6)
        assert pooled["b"] > mean_forecast("multiple_choice", members)["options"]["b"]

    def test_disagreement(self) -> None:
        assert core.disagreement("binary", [{"p": 0.3}, {"p": 0.42}]) == pytest.approx(12.0)
        same = {"options": {"a": 0.5, "b": 0.5}}
        assert core.disagreement("multiple_choice", [same, same]) == pytest.approx(0.0)


# ------------------------------------------------------------------------------------------- critic B


class TestCriticArm:
    async def test_skipped_when_members_agree(self) -> None:
        crit = AsyncMock(return_value="x")
        out = await critic.run_critic_arm(
            "binary", "q", "r", [{"p": 0.30}, {"p": 0.34}], rationales=["a", "b"], critic=crit, revise=AsyncMock()
        )
        assert out.status == "skipped_members_agree"
        assert out.rounds == 0
        crit.assert_not_awaited()
        assert out.forecast == {"p": pytest.approx(0.32)}

    async def test_stops_when_revisions_converge(self) -> None:
        crit = AsyncMock(return_value="the base rate is lower")
        revised = iter([{"p": 0.30}, {"p": 0.33}])
        out = await critic.run_critic_arm(
            "binary",
            "q",
            "r",
            [{"p": 0.2}, {"p": 0.6}],
            rationales=["a", "b"],
            critic=crit,
            revise=AsyncMock(side_effect=lambda i, t: next(revised)),
        )
        assert (out.status, out.rounds) == ("converged", 1)
        assert crit.await_count == 1
        assert out.forecast["p"] == pytest.approx(0.315)

    async def test_at_most_two_rounds_and_the_critique_reaches_the_members(self) -> None:
        crit = AsyncMock(side_effect=["c1", "c2", "c3"])
        seen: list[str] = []

        async def revise(i: int, text: str) -> dict[str, Any]:
            seen.append(text)
            return {"p": 0.1 if i == 0 else 0.9}

        out = await critic.run_critic_arm(
            "binary", "q", "research", [{"p": 0.2}, {"p": 0.6}], rationales=["a", "b"], critic=crit, revise=revise
        )
        assert (out.status, out.rounds) == ("max_rounds", 2)
        assert crit.await_count == 2
        assert "## Critic review (round 1)\nc1" in seen[0]
        assert "## Critic review (round 2)\nc2" in seen[-1]

    async def test_mc_uses_kl_and_a_failed_revision_keeps_the_member(self) -> None:
        a = {"options": {"x": 0.9, "y": 0.1}}
        b = {"options": {"x": 0.2, "y": 0.8}}

        async def revise(i: int, text: str) -> dict[str, Any]:
            if i == 1:
                raise RuntimeError("down")
            return b

        out = await critic.run_critic_arm(
            "multiple_choice", "q", "r", [a, b], rationales=["", ""], critic=AsyncMock(return_value="c"), revise=revise
        )
        assert out.status == "converged"
        assert out.forecast["options"]["x"] == pytest.approx(0.2)


# ------------------------------------------------------------------------------------------- runner


class TestRunner:
    async def test_saves_to_the_private_cache_never_posts_never_logs_values(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        q = make_mock_binary_question()
        q.id_of_post, q.id_of_question = 11001, 1001
        preds = _binary_preds(0.613, 0.687)
        before = [(p.prediction_value, p.reasoning) for p in preds]
        r = _runner(tmp_path, "current_mix:1:10")
        with caplog.at_level(logging.INFO):
            assert r.schedule(q, "research", preds, [LLM_A, LLM_B], tier="LEAN", tier_est_usd=0.1) == 1
            assert await r.drain(5) == 1
        rec = json.loads((tmp_path / "shadow_arms/current_mix/11001.json").read_text())
        assert rec["forecast"] == {"p": pytest.approx(0.4)}
        assert rec["baseline"] == {"p": pytest.approx(0.65)}
        assert rec["type"] == "binary"
        assert rec["arm"] == "current_mix"
        assert [(p.prediction_value, p.reasoning) for p in preds] == before  # the post's own objects untouched
        lines = _shadow_lines(caplog)
        assert lines
        f = _load_filter()
        for line in lines:
            assert list(f.safe_lines([line])) == [line], line  # every line is the allowlisted, value-free shape
            for value in ("0.613", "0.687", "0.65", "0.4 ", "0.400"):
                assert value not in line

    async def test_mc_logpool_arm_d(self, tmp_path: Path) -> None:
        q = make_mock_mc_question()
        q.id_of_post, q.id_of_question = 22002, 2002
        opts = list(q.options)
        preds = [
            ReasonedPrediction(prediction_value=_mc_value(dict(zip(opts, v, strict=False))), reasoning="Model: m\n\nr")
            for v in ([0.7, 0.2, 0.1], [0.1, 0.2, 0.7])
        ]
        r = _runner(tmp_path, "mc_logpool:1:0")
        assert r.schedule(q, "research", preds, [LLM_A], tier="MINIMAL") == 1
        await r.drain(5)
        rec = json.loads((tmp_path / "shadow_arms/mc_logpool/22002.json").read_text())
        assert rec["status"] == "pooled"
        assert rec["forecast"]["options"][opts[1]] > rec["baseline"]["options"][opts[1]]
        assert rec["options"] == opts

    async def test_mc_logpool_skips_binary(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.INFO):
            assert _runner(tmp_path, "mc_logpool:1:0").schedule(_bq(), "r", _binary_preds(0.5), [LLM_A]) == 0
        assert any("reason=qtype" in line for line in _shadow_lines(caplog))

    async def test_critic_arm_through_the_runner(self, tmp_path: Path) -> None:
        q = make_mock_binary_question()
        q.id_of_post = 33003
        calls: list[str] = []

        async def predictor(question: Any, research: str, llm: GeneralLlm) -> Any:
            calls.append(llm.model)
            return ReasonedPrediction(prediction_value=0.42, reasoning="Model: m\n\nrevised")

        r = _runner(tmp_path, "critic_b:1:5", predictor=predictor, critic_factory=lambda: AsyncMock(return_value="c"))
        r.schedule(q, "research", _binary_preds(0.2, 0.6), [LLM_A, LLM_B], tier="FULL", tier_est_usd=0.28)
        await r.drain(5)
        rec = json.loads((tmp_path / "shadow_arms/critic_b/33003.json").read_text())
        assert rec["status"] == "converged"
        assert rec["detail"]["rounds"] == 1
        assert calls == [LLM_A.model, LLM_B.model]

    @pytest.mark.parametrize(
        ("gov", "tier", "reason"),
        [
            (FakeGovernor(exhausted=True), "LEAN", "credit_exhausted"),
            (FakeGovernor(), "FLOOR", "tier"),
            (FakeGovernor(), "QUANT_ONLY", "tier"),
            (FakeGovernor(allowance=0.15), "LEAN", "allowance"),
        ],
    )
    async def test_spend_gates(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, gov: FakeGovernor, tier: str, reason: str
    ) -> None:
        r = _runner(tmp_path, "current_mix:1:10", governor=gov)
        with caplog.at_level(logging.INFO):
            assert r.schedule(_bq(), "r", _binary_preds(0.3, 0.5), [LLM_A], tier=tier, tier_est_usd=0.1) == 0
        assert any(f"reason={reason}" in line for line in _shadow_lines(caplog))
        assert gov.extra == 0.0

    async def test_budget_cap_and_governor_commit(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        gov = FakeGovernor()
        r = _runner(tmp_path, "current_mix:1:0.5", governor=gov)
        started = 0
        with caplog.at_level(logging.INFO):
            for pid in range(5):
                q = make_mock_binary_question()
                q.id_of_post = 50000 + pid
                started += r.schedule(q, "r", _binary_preds(0.3, 0.5), [LLM_A], tier="FULL")
            await r.drain(5)
        assert started == 2  # 2 x 0.23 <= 0.5 < 3 x 0.23
        assert gov.extra == pytest.approx(0.46)
        assert any("reason=budget" in line for line in _shadow_lines(caplog))
        ledger = json.loads((tmp_path / "shadow_arms/ledger.json").read_text())
        assert ledger == {"current_mix": pytest.approx(0.46)}

    async def test_a_failing_arm_saves_nothing_and_logs_the_type_only(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def boom(*_a: Any) -> Any:
            raise ValueError("p=0.77 leaked?")

        r = _runner(tmp_path, "current_mix:1:10", predictor=boom)
        with caplog.at_level(logging.INFO):
            r.schedule(_bq(), "r", _binary_preds(0.3, 0.5), [LLM_A], tier="FULL")
            await r.drain(5)
        assert not (tmp_path / "shadow_arms/current_mix").exists() or not list(
            (tmp_path / "shadow_arms/current_mix").iterdir()
        )
        assert all("0.77" not in line for line in _shadow_lines(caplog))

    async def test_drain_cancels_stragglers(self, tmp_path: Path) -> None:
        async def slow(*_a: Any) -> Any:
            await asyncio.sleep(30)

        r = _runner(tmp_path, "current_mix:1:10", predictor=slow)
        r.schedule(_bq(), "r", _binary_preds(0.3, 0.5), [LLM_A], tier="FULL")
        assert await r.drain(0.05) == 0
        assert r.saved == []


class TestForecasterIntegration:
    async def test_the_posted_forecast_is_unchanged_and_the_arm_saves(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(core.SHADOW_ARMS_ENV, "current_mix:1:10")
        monkeypatch.setenv("FORECAST_CACHE_DIR", str(tmp_path))
        now = datetime.now(UTC)
        gov = CostGovernor(
            GovernorConfig(season_end=(now + timedelta(days=100)).date()),
            api_key="k",
            fetcher=lambda *_: {"limit": 1000.0, "limit_remaining": 900.0, "usage": 100.0},
        )
        gov.refresh_balance()
        bot = make_e2e_bot(
            AggregationStrategy.CONDITIONAL_STACKING, n_forecasters=2, min_forecasters_to_publish=1, cost_governor=gov
        )
        bot.publish_reports_to_metaculus = True
        bot._get_notepad = AsyncMock(
            return_value=SimpleNamespace(total_research_reports_attempted=0, total_predictions_attempted=0)
        )
        assert bot._shadow_arms is not None
        alt_calls: list[str] = []

        async def alt(question: Any, research: str, llm: GeneralLlm) -> Any:
            alt_calls.append(llm.model)
            return ReasonedPrediction(prediction_value=0.9, reasoning="Model: alt\n\nalt")

        bot._shadow_arms._predictor = alt
        member = ReasonedPrediction(
            prediction_value=0.3, reasoning="Model: openrouter/anthropic/claude-haiku-5.5\n\nok"
        )
        q = make_real_binary_question(qid=4242, close_time=now + timedelta(days=2))
        with (
            patch.object(bot, "run_research_with_loop", AsyncMock(return_value=("research", None))),
            patch.object(bot, "_make_prediction", AsyncMock(return_value=member)),
        ):
            result = await bot._research_and_make_predictions(q)
        assert result.predictions
        assert all(p.prediction_value == 0.3 for p in result.predictions)  # every member as produced, none replaced
        assert await runner.drain_active(5) == 1
        saved = list((tmp_path / "shadow_arms/current_mix").glob("*.json"))
        assert len(saved) == 1
        rec = json.loads(saved[0].read_text())
        assert rec["forecast"]["p"] == pytest.approx(0.9)
        assert rec["baseline"]["p"] == pytest.approx(0.3)
        assert len(alt_calls) == 2
        assert gov._committed_usd > 0.23  # the arm's estimate is booked with the governor
        runner.set_active_runner(None)


# ------------------------------------------------------------------------------------------- score-shadow


def _write_records(root: Path, arm: str, rows: list[tuple[int, float, float]]) -> None:
    d = root / "shadow_arms" / arm
    d.mkdir(parents=True, exist_ok=True)
    for pid, arm_p, base_p in rows:
        rec = {"post_id": pid, "type": "binary", "arm": arm, "forecast": {"p": arm_p}, "baseline": {"p": base_p}}
        (d / f"{pid}.json").write_text(json.dumps(rec))


class TestScoreShadow:
    def test_paired_difference_and_ci(self, tmp_path: Path) -> None:
        _write_records(tmp_path, "critic_b", [(1, 0.8, 0.6), (2, 0.3, 0.5), (3, 0.5, 0.5), (99, 0.5, 0.5)])
        resolved = tmp_path / "resolved.json"
        resolved.write_text(
            json.dumps(
                [
                    {"post_id": 1, "resolution": True},
                    {"post_id": 2, "resolution": "no"},
                    {"post_id": 3, "resolution": True},
                ]
            )
        )
        out = tmp_path / "report.md"
        (s,) = score.run(resolved, tmp_path, out)
        d1 = 100 * (math.log2(0.8) - math.log2(0.6)) * math.log(2)
        d2 = 100 * (math.log2(0.7) - math.log2(0.5)) * math.log(2)
        assert s.n == 3
        assert s.mean == pytest.approx((d1 + d2 + 0) / 3)
        assert s.ci_low <= s.mean <= s.ci_high
        assert s.verdict.startswith("KEEP SHADOW (n=3 < 40")
        text = out.read_text()
        assert "| critic_b | 3 |" in text
        assert json.loads(out.with_suffix(".json").read_text())[0]["arm"] == "critic_b"

    def test_switch_rule(self, tmp_path: Path) -> None:
        rows = [(i, 0.75, 0.7) for i in range(45)]
        _write_records(tmp_path, "mc_logpool", rows)
        resolved = tmp_path / "r.json"
        resolved.write_text(json.dumps([{"post_id": i, "resolution": i % 4 != 0} for i in range(45)]))
        (s,) = score.run(resolved, tmp_path, None)
        assert s.n == 45
        assert s.verdict.startswith("SWITCH-ELIGIBLE") == (s.mean >= 0 and s.ci_low > -1)
        assert score.verdict(45, 0.5, -0.5).startswith("SWITCH-ELIGIBLE")
        assert score.verdict(45, 0.5, -1.5).startswith("KEEP SHADOW (switch rule")
        assert score.verdict(45, -0.1, -0.5).startswith("KEEP SHADOW (switch rule")
        assert score.verdict(39, 3.0, 2.0).startswith("KEEP SHADOW (n=39")

    def test_mc_and_numeric_scoring(self) -> None:
        mc_rec = {"type": "multiple_choice", "options": ["a", "b"]}
        assert score.score_forecast(mc_rec, {"options": {"a": 0.5, "b": 0.5}}, "a") == pytest.approx(0.0)
        assert score.score_forecast(mc_rec, {"options": {"a": 0.5, "b": 0.5}}, "zzz") is None
        n = 201
        uniform = [i / (n - 1) for i in range(n)]
        num_rec = {
            "type": "numeric",
            "lower_bound": 0.0,
            "upper_bound": 100.0,
            "open_lower_bound": False,
            "open_upper_bound": False,
        }
        assert score.score_forecast(num_rec, {"cdf": uniform}, 50.0) == pytest.approx(0.0, abs=1e-6)

    def test_our_forecast_overrides_the_record_baseline(self, tmp_path: Path) -> None:
        _write_records(tmp_path, "critic_b", [(1, 0.8, 0.6)])
        resolved = tmp_path / "r.json"
        resolved.write_text(json.dumps([{"post_id": 1, "resolution": True, "our_forecast": {"p": 0.8}}]))
        (s,) = score.run(resolved, tmp_path, None)
        assert s.mean == pytest.approx(0.0)

    def test_cli_entry_point(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        _write_records(tmp_path, "critic_b", [(1, 0.8, 0.6)])
        resolved = tmp_path / "r.json"
        resolved.write_text(json.dumps([{"post_id": 1, "resolution": True}]))
        assert score.main(["--resolved", str(resolved), "--cache-dir", str(tmp_path)]) == 0
        assert "critic_b" in capsys.readouterr().out
        makefile = (Path(__file__).resolve().parents[1] / "Makefile").read_text()
        assert re.search(r"^score_shadow:", makefile, re.MULTILINE)
