"""edges-2 item 3: per-tournament numeric width and tail floors, offline.

Pins the tournament detection (seasonal vs MiniBench vs other, MiniBench wins a tie, the configured
slug matches exactly, Mantic and dates never get the floor), the growing-count classifier, the
per-side tail floors, that the floors only ever widen and stay server-legal, and that a MiniBench
question gets NOTHING beyond the existing 2% floor while the same CDF on a seasonal question is
widened (the test of that test).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from metaculus_bot.constants import MINIBENCH_SLUG_ENV, TOURNAMENT_SLUG_ENV
from metaculus_bot.numeric.cdf_repair import legalize, logistic_equivalent_scale
from metaculus_bot.numeric.config import (
    SEASONAL_GROWING_UPPER_TAIL_FLOOR,
    SEASONAL_SINGLE_OPEN_TAIL_FLOOR,
    SEASONAL_SPREAD_FLOOR,
)
from metaculus_bot.numeric.publish_repairs import ACTION_PLATFORM_FLOOR, repair_cdf
from metaculus_bot.numeric.seasonal_floor import (
    ACTION_SEASONAL_SPREAD,
    NUMERIC_FLOOR_PROFILE_ENV,
    PROFILE_MINIBENCH,
    PROFILE_NONE,
    PROFILE_SEASONAL,
    SEASONAL_FLOOR_ENABLED_ENV,
    SeasonalFloorParams,
    apply_seasonal_floors,
    classify_tournament,
    is_growing_count,
    numeric_floor_profile,
)
from scripts import seasonal_floor_replay
from tests.pipeline_test_helpers import assert_server_accepts_cdf, make_real_numeric_question, on_mantic


def logistic_cdf(n: int, m: float, s: float, *, open_lower: bool = True, open_upper: bool = True) -> np.ndarray:
    x = np.linspace(0.0, 1.0, n)
    cdf = 1.0 / (1.0 + np.exp(-(x - m) / s))
    if not open_lower:
        cdf = cdf - cdf[0]
    if not open_upper:
        cdf = cdf / cdf[-1]
    return legalize(cdf, open_lower=open_lower, open_upper=open_upper)


def seasonal_question(**kw):
    return make_real_numeric_question(**kw).model_copy(update={"tournament_slugs": ["fall-futureeval-2026"]})


def minibench_question(**kw):
    return make_real_numeric_question(**kw).model_copy(update={"tournament_slugs": ["minibench"]})


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (NUMERIC_FLOOR_PROFILE_ENV, SEASONAL_FLOOR_ENABLED_ENV, TOURNAMENT_SLUG_ENV, MINIBENCH_SLUG_ENV):
        monkeypatch.delenv(name, raising=False)


class TestTournamentDetection:
    @pytest.mark.parametrize(
        "slugs",
        [["fall-futureeval-2026"], ["summer-futureeval-2026"], ["spring-futureeval-2027"], ["aib-2025-q4"]],
    )
    def test_seasonal(self, slugs: list[str]) -> None:
        assert classify_tournament(slugs) == PROFILE_SEASONAL

    @pytest.mark.parametrize("slugs", [["minibench"], ["minibench-2026-12-15"], ["fall-futureeval-2026", "minibench"]])
    def test_minibench_wins_a_tie(self, slugs: list[str]) -> None:
        assert classify_tournament(slugs) == PROFILE_MINIBENCH

    @pytest.mark.parametrize("slugs", [[], ["metaculus-cup-fall-2026"], ["bot-testing-area"], ["series-2"]])
    def test_other(self, slugs: list[str]) -> None:
        assert classify_tournament(slugs) == PROFILE_NONE

    def test_configured_slugs_match_exactly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert classify_tournament(["winter-thing-2027"]) == PROFILE_NONE
        monkeypatch.setenv(TOURNAMENT_SLUG_ENV, "winter-thing-2027")
        assert classify_tournament(["winter-thing-2027"]) == PROFILE_SEASONAL
        monkeypatch.setenv(MINIBENCH_SLUG_ENV, "mb-renamed")
        assert classify_tournament(["mb-renamed"]) == PROFILE_MINIBENCH

    def test_question_profile(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert numeric_floor_profile(seasonal_question()) == PROFILE_SEASONAL
        assert numeric_floor_profile(minibench_question()) == PROFILE_MINIBENCH
        assert numeric_floor_profile(make_real_numeric_question()) == PROFILE_NONE
        assert numeric_floor_profile(on_mantic(seasonal_question())) == PROFILE_NONE
        monkeypatch.setenv(NUMERIC_FLOOR_PROFILE_ENV, "seasonal")
        assert numeric_floor_profile(make_real_numeric_question()) == PROFILE_SEASONAL
        monkeypatch.setenv(NUMERIC_FLOOR_PROFILE_ENV, "bogus")
        assert numeric_floor_profile(make_real_numeric_question()) == PROFILE_NONE


class TestGrowingCount:
    @pytest.mark.parametrize(
        "title",
        [
            "How many cumulative cyclosporiasis cases will the CDC report by September 1?",
            "How many confirmed Ebola cases will WHO report in the DRC outbreak by August 31?",
            "What will Superman gross at the domestic box office by August 15?",
            "How many measles cases will the CDC report in 2026?",
            "What will the total reported mpox hospitalizations be by year end?",
        ],
    )
    def test_growing(self, title: str) -> None:
        assert is_growing_count(title)

    @pytest.mark.parametrize(
        "title",
        ["What will the US unemployment rate be in December 2026?", "What will Brent crude close at on Dec 31?", ""],
    )
    def test_not_growing(self, title: str) -> None:
        assert not is_growing_count(title)

    def test_non_string_is_not_growing(self) -> None:
        assert not is_growing_count(None)


class TestTailFloors:
    def test_both_open_upper_skewed(self) -> None:
        low, high = SeasonalFloorParams().tail_floors(open_lower=True, open_upper=True, growing=False)
        assert high > low
        assert low + high == pytest.approx(SEASONAL_SINGLE_OPEN_TAIL_FLOOR)

    def test_one_open_side_takes_the_total(self) -> None:
        p = SeasonalFloorParams()
        total = SEASONAL_SINGLE_OPEN_TAIL_FLOOR
        assert p.tail_floors(open_lower=False, open_upper=True, growing=False) == (0.0, pytest.approx(total))
        assert p.tail_floors(open_lower=True, open_upper=False, growing=False) == (pytest.approx(total), 0.0)
        assert p.tail_floors(open_lower=False, open_upper=False, growing=True) == (0.0, 0.0)

    def test_growing_count_lifts_the_open_upper_tail(self) -> None:
        p = SeasonalFloorParams()
        growing = SEASONAL_GROWING_UPPER_TAIL_FLOOR
        assert growing > p.upper_tail
        assert p.tail_floors(open_lower=True, open_upper=True, growing=True)[1] == pytest.approx(growing)
        assert p.tail_floors(open_lower=True, open_upper=False, growing=True)[1] == 0.0


class TestApply:
    @pytest.mark.parametrize(("open_lower", "open_upper"), [(True, True), (False, True), (True, False), (False, False)])
    @pytest.mark.parametrize("growing", [False, True])
    def test_narrow_cdf_is_raised_to_the_floors_and_stays_legal(
        self, open_lower: bool, open_upper: bool, growing: bool
    ) -> None:
        cdf = logistic_cdf(201, 0.45, 0.03, open_lower=open_lower, open_upper=open_upper)
        out, actions = apply_seasonal_floors(cdf, open_lower=open_lower, open_upper=open_upper, growing=growing)
        assert ACTION_SEASONAL_SPREAD in actions
        scale = logistic_equivalent_scale(out)
        assert scale is not None
        assert scale >= SEASONAL_SPREAD_FLOOR * 0.98
        low, high = SeasonalFloorParams().tail_floors(open_lower=open_lower, open_upper=open_upper, growing=growing)
        assert out[0] >= low - 1e-9
        assert 1 - out[-1] >= high - 1e-9
        assert_server_accepts_cdf(out, cdf_size=201, open_lower=open_lower, open_upper=open_upper)

    def test_already_wide_cdf_is_untouched(self) -> None:
        cdf = logistic_cdf(201, 0.5, 0.2)  # wide, and its tails already exceed the floors
        out, actions = apply_seasonal_floors(cdf, open_lower=True, open_upper=True, growing=False)
        assert actions == ()
        assert np.array_equal(out, cdf)

    @pytest.mark.parametrize("seed", range(25))
    def test_only_widens(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        n = int(rng.choice([21, 51, 201]))
        open_lower, open_upper = bool(rng.integers(2)), bool(rng.integers(2))
        cdf = logistic_cdf(
            n, float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.01, 0.3)), open_lower=open_lower, open_upper=open_upper
        )
        out, _ = apply_seasonal_floors(cdf, open_lower=open_lower, open_upper=open_upper, growing=bool(rng.integers(2)))
        before, after = logistic_equivalent_scale(cdf), logistic_equivalent_scale(out)
        if before is not None and after is not None:
            assert after >= before * (1 - 1e-6)
        if open_lower:
            assert out[0] >= cdf[0] - 1e-9
        if open_upper:
            assert out[-1] <= cdf[-1] + 1e-9
        assert_server_accepts_cdf(out, cdf_size=n, open_lower=open_lower, open_upper=open_upper)


class TestSeam:
    def test_minibench_gets_only_the_platform_floor(self) -> None:
        cdf = logistic_cdf(201, 0.5, 0.03)
        _, _, actions = repair_cdf(cdf, minibench_question(open_lower_bound=True), open_lower=True, open_upper=True)
        assert actions == (ACTION_PLATFORM_FLOOR,)

    def test_test_of_the_test_the_same_cdf_on_a_seasonal_question_is_widened(self) -> None:
        cdf = logistic_cdf(201, 0.5, 0.03)
        _, _, actions = repair_cdf(cdf, seasonal_question(open_lower_bound=True), open_lower=True, open_upper=True)
        assert ACTION_SEASONAL_SPREAD in actions
        assert ACTION_PLATFORM_FLOOR in actions

    def test_disabled_by_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(SEASONAL_FLOOR_ENABLED_ENV, "false")
        cdf = logistic_cdf(201, 0.5, 0.03)
        _, _, actions = repair_cdf(cdf, seasonal_question(open_lower_bound=True), open_lower=True, open_upper=True)
        assert ACTION_PLATFORM_FLOOR in actions
        assert not any(a.startswith("seasonal_") for a in actions)

    def test_growing_count_from_the_question_text(self) -> None:
        q = seasonal_question(open_lower_bound=False, open_upper_bound=True).model_copy(
            update={"question_text": "How many cumulative Ebola cases will WHO report by August 31?"}
        )
        cdf = logistic_cdf(201, 0.5, 0.2, open_lower=False)
        out, _, _ = repair_cdf(cdf, q, open_lower=False, open_upper=True)
        assert 1 - out[-1] >= SEASONAL_GROWING_UPPER_TAIL_FLOOR - 1e-9


class TestReplayScorer:
    """The validation replay's scorer (scripts/seasonal_floor_replay.py) scores the right bin."""

    def _row(self, **kw: Any) -> seasonal_floor_replay.Row:
        base = seasonal_floor_replay.Row(
            season="t", qid="1", title="x", open_lower=True, open_upper=True, u_cp=0.5, u_out=0.5, oob=""
        )
        return dataclasses.replace(base, **kw)

    def test_escape_scores_the_tail_mass_and_in_range_scores_the_bin(self) -> None:
        cdf = np.linspace(0.05, 0.9, 201)
        assert seasonal_floor_replay.log_score(cdf, self._row(oob="high", u_out=1.0)) == pytest.approx(np.log(0.1))
        assert seasonal_floor_replay.log_score(cdf, self._row(oob="low", u_out=0.0)) == pytest.approx(np.log(0.05))
        assert seasonal_floor_replay.log_score(cdf, self._row(u_out=0.5)) == pytest.approx(np.log(0.85 / 200))

    def test_escape_past_a_closed_bound_scores_the_edge_bin(self) -> None:
        cdf = np.linspace(0.0, 1.0, 201)
        row = self._row(open_upper=False, oob="high", u_out=1.02)
        assert seasonal_floor_replay.log_score(cdf, row) == pytest.approx(np.log(1 / 200))

    def test_floor_gains_on_an_escape_and_costs_little_at_the_median(self) -> None:
        params = SeasonalFloorParams()
        escape = self._row(oob="high", u_out=1.0, u_cp=0.4)
        centre = self._row(u_out=0.4, u_cp=0.4)
        assert seasonal_floor_replay.gains([escape], params, "logistic", 0.05)[0] > 0.0
        assert seasonal_floor_replay.gains([centre], params, "logistic", 0.05)[0] < 0.0
