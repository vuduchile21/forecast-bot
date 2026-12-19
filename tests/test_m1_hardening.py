"""tony-bot M1 hardening (03a 4.2, 03c C6/C8/C9, chair decisions 4/5).

One class per item: the final validate-and-repair, the never-skip floor, the comment-retry queue,
parse-drop alerting, the raised cap, the generalized single-model fallback, RUN_DEADLINE_EPOCH,
FORECAST_SAFE_MODE, --force-posts and the binary clip.
"""

from __future__ import annotations

import asyncio
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import requests
from forecasting_tools import (
    NumericDistribution,
    Percentile,
    PredictedOption,
    PredictedOptionList,
    ReasonedPrediction,
)
from forecasting_tools.data_models.binary_report import BinaryReport
from forecasting_tools.data_models.multiple_choice_report import MultipleChoiceReport
from forecasting_tools.data_models.numeric_report import NumericReport
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from metaculus_bot import cli, fetch_hardening, final_validation, publish_hardening
from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.constants import FLOOR_BINARY_PRIOR, MAX_QUESTIONS_PER_RUN
from metaculus_bot.cost_governor import CostGovernor, GovernorConfig
from metaculus_bot.final_validation import register_numeric_check, validate_and_repair
from metaculus_bot.llm_configs import FLOOR_LUNA_FORECASTER
from metaculus_bot.numeric.grid_distribution import distribution_from_grid_cdf
from metaculus_bot.numeric.pmf_cdf import validate_grid_cdf
from metaculus_bot.quant.core import legalize_cdf
from metaculus_bot.tier_profiles import TIER_PROFILES, Tier
from metaculus_bot.time_budget import build_question_time_budget
from tests.cli_test_helpers import _cli_main_test_mode
from tests.pipeline_test_helpers import (
    make_e2e_bot,
    make_real_binary_question,
    make_real_mc_question,
    make_real_numeric_question,
)

EXPLANATION = "# SUMMARY\nfixture\n\n# RESEARCH\nr\n\n# FORECASTS\nf\n"


def _binary_report(value: float, qid: int = 1001) -> BinaryReport:
    question = make_real_binary_question(qid=qid, close_time=datetime.now(UTC) + timedelta(days=1))
    return BinaryReport(question=question, prediction=value, explanation=EXPLANATION)


def _numeric_question(**kw: Any):
    q = make_real_numeric_question(**kw)
    q.cdf_size = 201
    return q


def _legal_numeric_cdf(question: Any) -> list[float]:
    return [float(v) for v in legalize_cdf(np.linspace(0.0, 1.0, 201), open_lower=False, open_upper=True)]


# =============================================================================== final validation


class TestBinaryClip:
    @pytest.mark.parametrize(
        ("raw", "posted", "status"),
        [(0.999, 0.98, "clipped"), (0.001, 0.02, "clipped"), (0.5, 0.5, "ok"), (0.98, 0.98, "ok")],
    )
    def test_single_clip_at_publish(self, raw: float, posted: float, status: str) -> None:
        report = _binary_report(raw)
        assert validate_and_repair(report).status == status  # QA1-04 residual: a clip is reported (for the note)
        assert report.prediction == pytest.approx(posted)

    def test_nan_is_floored_to_the_prior(self) -> None:
        report = _binary_report(0.5)
        report.prediction = float("nan")
        result = validate_and_repair(report)
        assert result.status == "floored"
        assert report.prediction == FLOOR_BINARY_PRIOR

    def test_nostream_01_clip_is_not_what_publishes(self) -> None:
        report = _binary_report(0.012)  # nostream's old 0.01 floor would let this through
        validate_and_repair(report)
        assert report.prediction == 0.02


class TestMultipleChoiceValidation:
    def _report(self, probs: dict[str, float]) -> MultipleChoiceReport:
        q = make_real_mc_question()
        pred = PredictedOptionList(
            predicted_options=[PredictedOption(option_name=k, probability=v) for k, v in probs.items()]
        )
        return MultipleChoiceReport(question=q, prediction=pred, explanation=EXPLANATION)

    def test_tiny_option_is_lifted_and_renormalised(self) -> None:
        report = self._report({"Option A": 0.995, "Option B": 0.004, "Option C": 0.001})
        result = validate_and_repair(report)
        assert result.status == "repaired"
        probs = {o.option_name: o.probability for o in report.prediction.predicted_options}
        assert min(probs.values()) >= 0.0099
        assert sum(probs.values()) == pytest.approx(1.0)

    def test_option_name_mismatch_floors_to_uniform(self) -> None:
        report = self._report({"Option A": 0.5, "Option B": 0.3, "Wrong": 0.2})
        assert validate_and_repair(report).status == "floored"
        assert [o.probability for o in report.prediction.predicted_options] == pytest.approx([1 / 3] * 3)


class TestNumericValidation:
    def _report(self, question: Any, cdf: list[float]) -> NumericReport:
        return NumericReport(
            question=question, prediction=distribution_from_grid_cdf(question, cdf), explanation=EXPLANATION
        )

    def test_legal_cdf_is_untouched(self) -> None:
        q = _numeric_question()
        cdf = _legal_numeric_cdf(q)
        report = self._report(q, cdf)
        assert validate_and_repair(report).status == "ok"
        assert [p.percentile for p in report.prediction.get_cdf()] == cdf

    def test_step_over_the_server_max_is_repaired_to_a_legal_cdf(self) -> None:
        q = _numeric_question()
        cdf = _legal_numeric_cdf(q)
        bad = list(cdf)
        for i in range(100, 201):
            bad[i] = min(0.999, bad[i] + 0.3)  # a 0.3 jump in one bin: over the 0.2 cap
        report = self._report(q, bad)
        result = validate_and_repair(report)
        assert result.status == "repaired"
        repaired = [p.percentile for p in report.prediction.get_cdf()]
        validate_grid_cdf(repaired, cdf_size=201, open_lower=False, open_upper=True)

    def test_wrong_length_is_floored(self) -> None:
        q = _numeric_question()
        report = self._report(q, _legal_numeric_cdf(q))
        q2 = _numeric_question()
        q2.cdf_size = 101  # the question says 101 points; the forecast has 201
        report.question = q2
        assert validate_and_repair(report).status == "floored"
        validate_grid_cdf(
            [p.percentile for p in report.prediction.get_cdf()], cdf_size=101, open_lower=False, open_upper=True
        )

    def test_declared_median_far_off_range_is_a_units_error(self) -> None:
        q = _numeric_question()
        report = self._report(q, _legal_numeric_cdf(q))
        report.prediction.declared_percentiles[6] = Percentile(percentile=0.5, value=5000.0)  # range is 0..20
        assert validate_and_repair(report).status == "floored"

    def test_m3_scale_mismatch_floors(self) -> None:
        q = _numeric_question(qid=2777)
        report = self._report(q, _legal_numeric_cdf(q))
        register_numeric_check(
            2777, lambda median: ["median 10 is off the question range by ~x1000: likely a units/scale error"]
        )
        assert validate_and_repair(report).status == "floored"

    def test_validator_never_raises(self) -> None:
        q = _numeric_question()
        report = self._report(q, _legal_numeric_cdf(q))
        broken = MagicMock(spec=NumericDistribution)
        broken.get_cdf.side_effect = RuntimeError("boom")
        report.prediction = broken
        assert validate_and_repair(report).status == "floored"

    def test_prior_off_reports_unrepairable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FLOOR_POST_PRIOR", "false")
        report = _binary_report(0.5)
        report.prediction = float("inf")
        assert validate_and_repair(report).status == "unrepairable"


# ============================================================================ publish + comment queue


@pytest.fixture
def hardened_publish(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Fresh hardening on the real class, ft's real report bodies, request spacing off."""
    for name in publish_hardening._PATCHED_METHODS:
        monkeypatch.setattr(MetaculusClient, name, MetaculusClient.__dict__[name])
    # setattr (not delattr): teardown must also undo the sentinel apply_publish_hardening sets below,
    # or later tests in the worker see 'applied' over the restored, unhardened methods.
    monkeypatch.setattr(MetaculusClient, publish_hardening._SENTINEL, False, raising=False)
    for report_type in publish_hardening._PATCHED_REPORT_TYPES:
        raw = report_type.__dict__[publish_hardening._PUBLISH_METHOD]
        monkeypatch.setattr(report_type, publish_hardening._PUBLISH_METHOD, getattr(raw, "__wrapped__", raw))
    monkeypatch.setattr(MetaculusClient, "_sleep_between_requests", lambda self: None)
    monkeypatch.setattr(publish_hardening, "PUBLISH_POST_RETRIES", 0)
    monkeypatch.setenv("FORECAST_EXPLANATIONS_DIR", str(tmp_path))
    publish_hardening.reset_comments_queued()
    publish_hardening.apply_publish_hardening()
    yield tmp_path
    publish_hardening.reset_comments_queued()


class _FakePost:
    """Stands in for requests.post beneath every hardening layer; records each POST in order."""

    def __init__(self, *, comment_fails: bool, saved_dir: Path) -> None:
        self.comment_fails = comment_fails
        self.saved_dir = saved_dir
        self.events: list[str] = []
        self.forecast_payloads: list[Any] = []

    def __call__(self, url: str, *args: Any, json: Any = None, **kwargs: Any) -> Any:
        if url.endswith("/questions/forecast/"):
            saved = any(self.saved_dir.glob("*.md"))
            self.events.append("forecast" if saved else "forecast_BEFORE_SAVE")
            self.forecast_payloads.append(json)
        else:
            self.events.append("comment")
            if self.comment_fails:
                raise requests.ConnectionError("comment endpoint down")
        response = MagicMock()
        response.raise_for_status.return_value = None
        return response


class TestCommentRetryQueue:
    async def test_comment_failure_is_queued_not_raised(
        self, hardened_publish: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _FakePost(comment_fails=True, saved_dir=hardened_publish)
        monkeypatch.setattr(requests, "post", fake)
        report = _binary_report(0.999)
        await report.publish_report_to_metaculus(MetaculusClient(token="t"))  # must not raise
        assert fake.events[0] == "forecast", "the comment text is on disk before the prediction POST"
        assert fake.forecast_payloads[0][0]["probability_yes"] == 0.98, "validated and clipped before the POST"
        # QA1-15: a failure that may have stored the comment is not retried in-run; repair-comments sends it once more.
        assert fake.events.count("comment") == 1
        assert publish_hardening.comments_queued() == 1
        # QA1-11: keyed per question, the text ending in its value-free question marker
        assert (hardened_publish / "11001_1001.md").read_text().startswith(EXPLANATION), (
            "left in the queue for repair-comments"
        )

    async def test_comment_success_confirms_the_saved_text(
        self, hardened_publish: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _FakePost(comment_fails=False, saved_dir=hardened_publish)
        monkeypatch.setattr(requests, "post", fake)
        await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
        assert fake.events == ["forecast", "comment"]
        assert not (hardened_publish / "11001_1001.md").exists()
        assert (hardened_publish / "11001_1001.confirmed").read_text().startswith(EXPLANATION)
        assert publish_hardening.comments_queued() == 0

    async def test_a_failed_prediction_still_raises(
        self, hardened_publish: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def down(*_a: Any, **_k: Any) -> Any:
            raise requests.ConnectionError("forecast endpoint down")

        monkeypatch.setattr(requests, "post", down)
        with pytest.raises(requests.ConnectionError):
            await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
        assert publish_hardening.comments_queued() == 0

    def test_outside_a_publish_the_comment_method_still_raises(self) -> None:
        def boom(*_a: Any, **_k: Any) -> None:
            raise TimeoutError("x")

        with pytest.raises(TimeoutError):
            publish_hardening._wrap_comment_with_queue(boom)(None, 1, "t")

    def test_reapplying_hardening_unwraps_to_fts_original(
        self, hardened_publish: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # the nested-executor deadlock: a re-apply must wrap ft's original again, never our own layers
        first = MetaculusClient.__dict__["post_question_comment"].__wrapped__
        # setattr (not delattr): teardown must also undo the sentinel apply_publish_hardening sets below,
        # or later tests in the worker see 'applied' over the restored, unhardened methods.
        monkeypatch.setattr(MetaculusClient, publish_hardening._SENTINEL, False, raising=False)
        publish_hardening.apply_publish_hardening()
        second = MetaculusClient.__dict__["post_question_comment"].__wrapped__
        assert first is second
        assert not hasattr(second, "__wrapped__"), "the innermost layer is ft's undecorated function"


# ========================================================================== never skip / floor


def _floor_bot(**overrides: Any):
    bot = make_e2e_bot(
        AggregationStrategy.CONDITIONAL_STACKING, n_forecasters=2, min_forecasters_to_publish=1, **overrides
    )
    bot.publish_reports_to_metaculus = True  # close-aware budgets
    # ft keeps a per-question notepad that _run_individual_question creates; these tests enter one level below it
    notepad = SimpleNamespace(total_research_reports_attempted=0, total_predictions_attempted=0)
    setattr(bot, "_get_notepad", AsyncMock(return_value=notepad))  # noqa: B010
    return bot


class TestNeverSkip:
    async def test_thin_window_runs_the_floor_not_a_skip(self) -> None:
        bot = _floor_bot()
        q = make_real_binary_question(close_time=datetime.now(UTC) + timedelta(seconds=60 + 200))  # 200 s budget
        floor = ReasonedPrediction(prediction_value=0.25, reasoning="Model: luna\n\nx")
        with patch.object(bot, "_make_prediction", AsyncMock(return_value=floor)) as call:
            result = await bot._research_and_make_predictions(q)
        assert [p.prediction_value for p in result.predictions] == [0.25]
        assert call.await_args is not None
        assert call.await_args.args[2] is FLOOR_LUNA_FORECASTER
        assert bot._floor_forecasts_used == 1

    async def test_below_floor_min_still_raises_because_no_post_can_land(self) -> None:
        bot = _floor_bot()
        q = make_real_binary_question(close_time=datetime.now(UTC) + timedelta(seconds=60 + 20))
        with pytest.raises(RuntimeError, match="no viable time budget"):
            await bot._research_and_make_predictions(q)

    async def test_research_crash_runs_the_floor(self) -> None:
        bot = _floor_bot()
        floor = ReasonedPrediction(prediction_value=0.33, reasoning="Model: luna\n\nx")
        with (
            patch.object(bot, "run_research_with_loop", AsyncMock(side_effect=KeyError("provider exploded"))),
            patch.object(bot, "_make_prediction", AsyncMock(return_value=floor)),
        ):
            result = await bot._research_and_make_predictions(make_real_binary_question())
        assert result.predictions[0].prediction_value == 0.33
        assert "floor:pipeline_error:KeyError" in result.errors

    async def test_floor_llm_failure_posts_the_prior(self) -> None:
        bot = _floor_bot()
        with (
            patch.object(bot, "run_research_with_loop", AsyncMock(side_effect=RuntimeError("x"))),
            patch.object(bot, "_make_prediction", AsyncMock(side_effect=RuntimeError("402"))),
        ):
            result = await bot._research_and_make_predictions(make_real_binary_question())
        assert result.predictions[0].prediction_value == FLOOR_BINARY_PRIOR
        assert result.predictions[0].reasoning.startswith("Model: floor/prior")

    async def test_prior_disabled_means_the_question_is_lost_loudly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FLOOR_POST_PRIOR", "false")
        bot = _floor_bot()
        with (
            patch.object(bot, "run_research_with_loop", AsyncMock(side_effect=RuntimeError("x"))),
            patch.object(bot, "_make_prediction", AsyncMock(side_effect=RuntimeError("402"))),
            pytest.raises(RuntimeError, match="FLOOR_POST_PRIOR is off"),
        ):
            await bot._research_and_make_predictions(make_real_binary_question())

    async def test_exhausted_credit_skips_the_llm_and_posts_the_prior(self) -> None:
        gov = CostGovernor(GovernorConfig(season_end=(datetime.now(UTC) + timedelta(days=30)).date()), api_key=None)
        gov.on_credit_exhausted()
        bot = _floor_bot(cost_governor=gov)
        with patch.object(bot, "_make_prediction", AsyncMock()) as call:
            result = await bot._research_and_make_predictions(make_real_binary_question())
        call.assert_not_awaited()
        assert result.predictions[0].prediction_value == FLOOR_BINARY_PRIOR
        assert gov.tier_counts[Tier.FLOOR.value] == 1

    async def test_floor_numeric_prior_is_server_legal(self) -> None:
        bot = _floor_bot()
        q = _numeric_question()
        with (
            patch.object(bot, "run_research_with_loop", AsyncMock(side_effect=RuntimeError("x"))),
            patch.object(bot, "_make_prediction", AsyncMock(side_effect=RuntimeError("down"))),
        ):
            result = await bot._research_and_make_predictions(q)
        distribution = result.predictions[0].prediction_value
        assert isinstance(distribution, NumericDistribution)
        cdf = [p.percentile for p in distribution.get_cdf()]
        validate_grid_cdf(cdf, cdf_size=201, open_lower=False, open_upper=True)


# ============================================================================= deadline + safe mode


class TestRunDeadlineEpoch:
    def test_the_loop_deadline_caps_the_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        now = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)
        q = make_real_binary_question(close_time=now + timedelta(hours=3))
        monkeypatch.setenv("RUN_DEADLINE_EPOCH", str(now.timestamp() + 900))
        budget = build_question_time_budget(q, close_aware=True, static_deadline_s=3510, now=now)
        assert budget.total_s == pytest.approx(900 - 60)
        assert budget.close_limited
        assert budget.fast_path

    def test_unset_or_garbage_leaves_the_close_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        now = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)
        q = make_real_binary_question(close_time=now + timedelta(hours=3))
        monkeypatch.setenv("RUN_DEADLINE_EPOCH", "soon")
        assert build_question_time_budget(q, close_aware=True, static_deadline_s=3510, now=now).total_s == 3510

    def test_close_still_wins_when_earlier(self, monkeypatch: pytest.MonkeyPatch) -> None:
        now = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)
        q = make_real_binary_question(close_time=now + timedelta(seconds=700))
        monkeypatch.setenv("RUN_DEADLINE_EPOCH", str(now.timestamp() + 3000))
        assert build_question_time_budget(q, close_aware=True, static_deadline_s=3510, now=now).total_s == 640


class TestSafeModeAndSoloFallback:
    async def test_safe_mode_runs_one_member_then_its_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FORECAST_SAFE_MODE", "1")
        bot = _floor_bot()
        calls: list[str] = []

        async def make_prediction(_q: Any, _research: str, llm: Any, *_a: Any, **_k: Any) -> ReasonedPrediction:
            calls.append(llm.model)
            if llm is TIER_PROFILES[Tier.MINIMAL].forecaster_llms[0]:
                raise RuntimeError("primary down")
            return ReasonedPrediction(prediction_value=0.4, reasoning=f"Model: {llm.model}\n\nok")

        with (
            patch.object(bot, "run_research_with_loop", AsyncMock(return_value=("research", None))),
            patch.object(bot, "_make_prediction", make_prediction),
        ):
            result = await bot._research_and_make_predictions(make_real_binary_question())
        minimal = TIER_PROFILES[Tier.MINIMAL]
        assert minimal.fallback_llm is not None
        assert calls == [minimal.forecaster_llms[0].model, minimal.fallback_llm.model]
        assert [p.prediction_value for p in result.predictions] == [0.4]
        assert bot._floor_forecasts_used == 0

    async def test_safe_mode_research_plan_drops_the_loop_and_search(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FORECAST_SAFE_MODE", "true")
        bot = _floor_bot()
        plan = bot._plan_question(make_real_binary_question())
        assert plan is not None
        assert plan.tier is Tier.MINIMAL
        assert plan.research.fast_path
        assert not plan.research.gap_fill
        assert "native_search" not in plan.research.providers


# ============================================================================ intake: force + cap


class TestForcePostsAndCap:
    @pytest.mark.parametrize("mode", sorted(cli.TOURNAMENT_RUN_MODES))
    def test_cli_refuses_force_posts_in_every_tournament_mode(self, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
        # Final-QA fix 4: a second forecast on an already-forecast question breaks one-forecast-per-question.
        monkeypatch.setattr(sys, "argv", ["cli", "--mode", mode, "--force-posts", "11001,11002"])
        with pytest.raises(SystemExit):
            cli._parse_cli_args()

    async def test_forced_post_bypasses_the_skip_guard_only_for_itself(self) -> None:
        bot = _floor_bot(force_post_ids=frozenset({11001}))
        bot.skip_previously_forecasted_questions = True
        forced = make_real_binary_question(qid=1001)
        other = make_real_binary_question(qid=1002)
        for q in (forced, other):
            q.api_json = {"question": {"my_forecasts": {"latest": {"x": 1}}}}
            q.already_forecasted = True
        seen: list[Any] = []

        async def capture(_self: Any, questions: Any, return_exceptions: bool = False) -> list[Any]:
            seen.extend(questions)
            return []

        with patch("metaculus_bot.utils.logging_utils.CompactLoggingForecastBot.forecast_questions", capture):
            await bot.forecast_questions([forced, other], return_exceptions=True)
        assert [q.id_of_post for q in seen] == [11001]

    def test_cli_raises_the_per_run_cap(self) -> None:
        forecaster_class = MagicMock()
        forecaster_class.return_value.alertable_count = 0
        with _cli_main_test_mode(0, forecaster_class=forecaster_class):
            cli.main()
        kwargs = forecaster_class.call_args.kwargs
        assert kwargs["max_questions_per_run"] == MAX_QUESTIONS_PER_RUN >= 50


# ============================================================================== parse-drop alert


class TestParseDropAlert:
    def test_a_malformed_post_is_counted_and_alerted(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(
            MetaculusClient, fetch_hardening._PARSE_METHOD, MetaculusClient.__dict__[fetch_hardening._PARSE_METHOD]
        )
        fetch_hardening.reset_parse_drops()
        fetch_hardening._install_parse_drop_alert()
        client = MetaculusClient(token="t")
        with pytest.raises(Exception):  # noqa: B017, PT011  # ft's handler catches it; we only count and re-raise
            client._post_json_to_questions_while_handling_groups(
                {"id": 777, "question": {"type": "nonsense"}}, "unpack_subquestions"
            )
        assert fetch_hardening.parse_drop_count() == 1
        assert any("FETCH_PARSE_DROP: post_id=777" in r.getMessage() for r in caplog.records)
        fetch_hardening.reset_parse_drops()

    def test_parse_drops_make_the_cli_red(self) -> None:
        fetch_hardening.reset_parse_drops()
        try:
            fetch_hardening._PARSE_DROPS.append(5)
            assert cli._fork_alertable_count() == 1
        finally:
            fetch_hardening.reset_parse_drops()


def test_final_validation_counts_reset_between_runs() -> None:
    final_validation.reset_final_validation_counts()
    report = _binary_report(0.5)
    report.prediction = float("nan")
    validate_and_repair(report)
    assert final_validation.final_validation_counts()["floored"] == 1
    final_validation.reset_final_validation_counts()
    assert final_validation.final_validation_counts()["floored"] == 0


def test_floor_is_never_slower_than_its_window() -> None:
    # the floor's one call is bounded by the remaining budget minus the POST reserve, never open-ended
    bot = _floor_bot()

    async def slow(*_a: Any, **_k: Any) -> Any:
        await asyncio.sleep(10)

    budget: Any = SimpleNamespace(remaining_s=lambda: 36.0)
    started = time.monotonic()
    with patch.object(bot, "_make_prediction", slow):
        result = asyncio.run(bot._floor_forecast(make_real_binary_question(), None, "t", budget))
    assert time.monotonic() - started < 9
    assert result.predictions[0].prediction_value == FLOOR_BINARY_PRIOR
