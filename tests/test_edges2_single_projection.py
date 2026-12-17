"""edges-2 item 2: the single-projection rule's deterministic half, offline.

Lake Mead (46573, -220): the median rested on one USBR projection and two of three members put the
outcome above their p99. Pins: the member line parser (positive, negative, absent), the half-or-more
widening vote, the widen-only stretch at the publish seam (and that it is the ONLY thing that moved),
the comment note, and the prompt wiring.
"""

from __future__ import annotations

import logging
from typing import cast

import numpy as np
import pytest
from forecasting_tools import ForecastBot, NumericDistribution, ReasonedPrediction
from forecasting_tools.data_models.data_organizer import PredictionTypes
from forecasting_tools.data_models.forecast_report import ResearchWithPredictions
from forecasting_tools.data_models.numeric_report import Percentile
from scipy.stats import norm

from metaculus_bot import prompts
from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.numeric.cdf_repair import logistic_equivalent_scale, stretch_cdf
from metaculus_bot.numeric.config import STANDARD_PERCENTILES
from metaculus_bot.numeric.pipeline import build_numeric_distribution, sanitize_percentiles
from metaculus_bot.numeric.publish_repairs import (
    ACTION_PLATFORM_FLOOR,
    ACTION_SINGLE_PROJECTION,
    format_numeric_repair_marker,
    repair_cdf,
)
from metaculus_bot.numeric.single_projection import (
    SINGLE_PROJECTION_STRETCH_ENV,
    SingleProjectionVerdict,
    assess_single_projection,
    single_projection_source,
    single_projection_stretch,
)
from tests.conftest import make_mock_binary_question, make_mock_numeric_question
from tests.pipeline_test_helpers import (
    cdf_heights,
    make_e2e_bot,
    make_real_binary_question,
    make_real_numeric_question,
)


def logistic_cdf(n: int, m: float, s: float) -> np.ndarray:
    x = np.linspace(0.0, 1.0, n)
    return 1.0 / (1.0 + np.exp(-(x - m) / s))


FLAGGED = "Reasoning...\nSingle-projection: USBR 24-Month Study - widened\nAnchor: 1,055 ft as of 2026-11-30 (USBR)"
UNFLAGGED = "Reasoning with three independent sources."
NEGATIVE = "Single-projection: none"


class TestParser:
    def test_reads_the_source(self) -> None:
        assert single_projection_source(FLAGGED) == "USBR 24-Month Study"

    @pytest.mark.parametrize("text", [UNFLAGGED, NEGATIVE, "single-projection: N/A", "", "Single projection: no"])
    def test_absent_or_negative_is_none(self, text: str) -> None:
        assert single_projection_source(text) is None

    def test_bulleted_and_case_insensitive(self) -> None:
        assert single_projection_source("- SINGLE PROJECTION: EIA STEO — widened to its error") == "EIA STEO"

    def test_vote_needs_half(self) -> None:
        assert assess_single_projection([FLAGGED, FLAGGED, UNFLAGGED]).widen
        assert assess_single_projection([FLAGGED, UNFLAGGED]).widen
        assert not assess_single_projection([FLAGGED, UNFLAGGED, UNFLAGGED]).widen
        assert not assess_single_projection([UNFLAGGED, NEGATIVE]).widen
        assert not assess_single_projection([]).widen

    def test_sources_are_deduplicated(self) -> None:
        verdict = assess_single_projection([FLAGGED, FLAGGED])
        assert verdict.sources == ("USBR 24-Month Study",)
        assert verdict.n_flagged == 2

    def test_comment_note(self) -> None:
        assert SingleProjectionVerdict(0, 3, ()).comment_note() == ""
        note = assess_single_projection([FLAGGED, FLAGGED, UNFLAGGED]).comment_note()
        assert "USBR 24-Month Study" in note
        assert "widened" in note
        assert "2 of 3" in note

    def test_stretch_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(SINGLE_PROJECTION_STRETCH_ENV, raising=False)
        assert single_projection_stretch() == pytest.approx(1.25)
        monkeypatch.setenv(SINGLE_PROJECTION_STRETCH_ENV, "0.5")
        assert single_projection_stretch() == 1.0  # never narrows
        monkeypatch.setenv(SINGLE_PROJECTION_STRETCH_ENV, "50")
        assert single_projection_stretch() == 3.0
        monkeypatch.setenv(SINGLE_PROJECTION_STRETCH_ENV, "abc")
        assert single_projection_stretch() == pytest.approx(1.25)


class TestStretch:
    @pytest.mark.parametrize(("open_lower", "open_upper"), [(True, True), (False, True), (True, False), (False, False)])
    def test_stretch_only_widens(self, open_lower: bool, open_upper: bool) -> None:
        cdf = logistic_cdf(201, 0.45, 0.05)
        if not open_lower:
            cdf = cdf - cdf[0]
        if not open_upper:
            cdf = cdf / cdf[-1]
        out = stretch_cdf(cdf, 1.5, open_lower=open_lower, open_upper=open_upper)
        before, after = logistic_equivalent_scale(cdf), logistic_equivalent_scale(out)
        assert before is not None
        assert after is not None
        assert after > before * 1.3
        if open_lower:
            assert out[0] >= cdf[0]
        else:
            assert out[0] == 0.0
        if open_upper:
            assert 1 - out[-1] >= 1 - cdf[-1]
        else:
            assert out[-1] == 1.0
        assert np.all(np.diff(out) >= -1e-12)

    def test_k_at_most_one_is_identity(self) -> None:
        cdf = logistic_cdf(201, 0.5, 0.05)
        assert np.array_equal(stretch_cdf(cdf, 1.0, open_lower=True, open_upper=True), cdf)
        assert np.array_equal(stretch_cdf(cdf, 0.5, open_lower=True, open_upper=True), cdf)


class TestSeam:
    def _question(self):
        return make_mock_numeric_question(open_lower_bound=True, open_upper_bound=True)

    def test_widen_vote_stretches_at_the_seam(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(SINGLE_PROJECTION_STRETCH_ENV, raising=False)
        cdf = logistic_cdf(201, 0.5, 0.04)
        verdict = assess_single_projection([FLAGGED, FLAGGED, UNFLAGGED])
        out, _, actions = repair_cdf(cdf, self._question(), open_lower=True, open_upper=True, single_projection=verdict)
        assert ACTION_SINGLE_PROJECTION in actions
        floored_only, _, _ = repair_cdf(cdf, self._question(), open_lower=True, open_upper=True)
        before, after = logistic_equivalent_scale(floored_only), logistic_equivalent_scale(out)
        assert before is not None
        assert after is not None
        assert after == pytest.approx(before * 1.25, rel=0.03)

    def test_test_of_the_test_no_vote_no_stretch(self) -> None:
        """The same CDF without the vote moves only by the platform floor: the stretch above is the vote's."""
        cdf = logistic_cdf(201, 0.5, 0.04)
        verdict = assess_single_projection([FLAGGED, UNFLAGGED, UNFLAGGED])
        out, _, actions = repair_cdf(cdf, self._question(), open_lower=True, open_upper=True, single_projection=verdict)
        assert ACTION_SINGLE_PROJECTION not in actions
        assert actions == (ACTION_PLATFORM_FLOOR,)
        before, after = logistic_equivalent_scale(cdf), logistic_equivalent_scale(out)
        assert before is not None
        assert after is not None
        assert after == pytest.approx(before, rel=0.08)  # the 2% floor's rescale only

    def test_disabled_by_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(SINGLE_PROJECTION_STRETCH_ENV, "1")
        cdf = logistic_cdf(201, 0.5, 0.04)
        verdict = assess_single_projection([FLAGGED])
        _, _, actions = repair_cdf(cdf, self._question(), open_lower=True, open_upper=True, single_projection=verdict)
        assert ACTION_SINGLE_PROJECTION not in actions

    def test_marker_is_value_free(self) -> None:
        line = format_numeric_repair_marker(7, (ACTION_PLATFORM_FLOOR, ACTION_SINGLE_PROJECTION))
        assert line == "NUMERIC_REPAIR: question=7 actions=platform_floor,single_projection"


class TestPromptWiring:
    def test_numeric_prompt_carries_the_rule_and_binary_does_not(self) -> None:
        def collapse(t: str) -> str:
            return " ".join(t.split())

        rule = collapse(prompts._SINGLE_PROJECTION_RULE)
        q = make_mock_numeric_question(with_open_resolve_times=True)
        assert rule in collapse(prompts.numeric_prompt(q, "r", "lower msg", "upper msg"))
        assert rule not in collapse(prompts.binary_prompt(make_mock_binary_question(), "r"))


def _member(question, centre: float) -> NumericDistribution:
    declared = [Percentile(percentile=p, value=float(norm.ppf(p, loc=centre, scale=1.0))) for p in STANDARD_PERCENTILES]
    sanitized, zero_point = sanitize_percentiles(declared, question, model_name="m")
    return build_numeric_distribution(sanitized, question, zero_point, model_name="m")


class TestForecasterSeam:
    """``TemplateForecaster._aggregate_predictions`` reads the vote, widens, logs and leaves the comment note."""

    @pytest.mark.asyncio
    async def test_vote_widens_the_published_aggregate_and_notes_the_comment(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO, logger="metaculus_bot")
        question = make_real_numeric_question(open_lower_bound=True, open_upper_bound=True)
        qid = question.id_of_question
        assert qid is not None
        members = [_member(question, c) for c in (10.0, 10.3, 9.8)]
        bot = make_e2e_bot(AggregationStrategy.MEDIAN)
        plain = await bot._aggregate_predictions(cast(list[PredictionTypes], members), question)
        bot._single_projection[qid] = assess_single_projection([FLAGGED, FLAGGED, UNFLAGGED])
        widened = await bot._aggregate_predictions(cast(list[PredictionTypes], members), question)
        assert isinstance(plain, NumericDistribution)
        assert isinstance(widened, NumericDistribution)
        s_plain = logistic_equivalent_scale(np.array(cdf_heights(plain)))
        s_wide = logistic_equivalent_scale(np.array(cdf_heights(widened)))
        assert s_plain is not None
        assert s_wide is not None
        assert s_wide == pytest.approx(1.25 * s_plain, rel=0.05)
        assert qid not in bot._single_projection  # consumed once
        assert any("USBR" in note for note in bot._comment_notes[qid])
        markers = [r.getMessage() for r in caplog.records if r.getMessage().startswith("NUMERIC_REPAIR:")]
        assert markers[-1] == f"NUMERIC_REPAIR: question={qid} actions=platform_floor,single_projection"

    def test_note_is_appended_to_the_comment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        bot = make_e2e_bot(AggregationStrategy.MEDIAN)
        question = make_real_numeric_question()
        qid = question.id_of_question
        assert qid is not None
        monkeypatch.setattr(ForecastBot, "_create_unified_explanation", lambda *_a, **_k: "BASE")
        bot._comment_notes[qid] = ["Single-projection note: test"]
        text = bot._create_unified_explanation(question, [], cast(PredictionTypes, None), 0.0, 0.0)
        assert "BASE" in text
        assert "Single-projection note: test" in text
        assert qid not in bot._comment_notes


class TestMemberFlagsAreRecorded:
    """The fan-out's member rationales reach the seam: ``_note_member_flags`` records the vote (X25)."""

    def _collection(self, reasonings: list[str]) -> ResearchWithPredictions:
        return ResearchWithPredictions(
            research_report="r",
            summary_report="s",
            errors=[],
            predictions=[ReasonedPrediction(prediction_value=0.5, reasoning=r) for r in reasonings],
        )

    def test_numeric_question_records_the_vote_and_passes_the_collection_through(self) -> None:
        bot = make_e2e_bot(AggregationStrategy.MEDIAN)
        question = make_real_numeric_question()
        collection = self._collection([FLAGGED, FLAGGED, UNFLAGGED])
        assert bot._note_member_flags(question, collection) is collection
        verdict = bot._single_projection[cast(int, question.id_of_question)]
        assert verdict.widen
        assert verdict.sources == ("USBR 24-Month Study",)

    def test_binary_question_records_nothing(self) -> None:
        bot = make_e2e_bot(AggregationStrategy.MEDIAN)
        question = make_real_binary_question()
        bot._note_member_flags(question, self._collection([FLAGGED]))
        assert bot._single_projection == {}
