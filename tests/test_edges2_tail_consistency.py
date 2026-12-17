"""edges-2 item 4: the tail-consistency repair before publish (backlog task-18), offline.

The starved outer band (terminal in-range bins at the server's min step) scored a flat -219 on q44182 and
q45218. Pins: the band detector, the minimal uniform mix that lifts the band, its cap, the floors re-applied
after it, the mode gate (seasonal by default, never MiniBench unless ``all``), and server legality.
"""

from __future__ import annotations

import numpy as np
import pytest

from metaculus_bot.numeric.cdf_repair import legalize
from metaculus_bot.numeric.config import (
    TAIL_CONSISTENCY_MIN_BAND_BINS,
    TAIL_CONSISTENCY_STARVED_MULTIPLE,
    TAIL_CONSISTENCY_TARGET_MULTIPLE,
    grid_step_constraints,
)
from metaculus_bot.numeric.publish_repairs import repair_cdf
from metaculus_bot.numeric.seasonal_floor import SEASONAL_FLOOR_ENABLED_ENV, SeasonalFloorParams
from metaculus_bot.numeric.tail_consistency import (
    ACTION_TAIL_CONSISTENCY_LOWER,
    ACTION_TAIL_CONSISTENCY_UPPER,
    TAIL_CONSISTENCY_ENV,
    repair_tail_consistency,
    starved_band,
    tail_consistency_mode,
)
from tests.pipeline_test_helpers import assert_server_accepts_cdf, make_real_numeric_question

N = 201
MIN_STEP, _ = grid_step_constraints(N)


def starved_cdf(band_low: int, band_high: int, *, low_tail: float = 0.02, high_tail: float = 0.02) -> np.ndarray:
    """Terminal bands of exactly ``band_*`` bins at the min step, the interior carrying the rest evenly."""
    pmf = np.full(N - 1, MIN_STEP)
    interior = slice(band_low, N - 1 - band_high)
    rest = 1.0 - low_tail - high_tail - MIN_STEP * (band_low + band_high)
    pmf[interior] = rest / (N - 1 - band_low - band_high)
    return np.concatenate([[low_tail], low_tail + np.cumsum(pmf)])


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(TAIL_CONSISTENCY_ENV, raising=False)
    monkeypatch.delenv(SEASONAL_FLOOR_ENABLED_ENV, raising=False)


class TestDetector:
    def test_counts_the_terminal_run(self) -> None:
        cdf = starved_cdf(7, 27)
        assert starved_band(cdf, upper=False) == 7
        assert starved_band(cdf, upper=True) == 27

    def test_bins_just_above_the_trigger_are_not_starved(self) -> None:
        """Test of the test: the same band at the trigger multiple reads healthy, so the count above is the trigger's."""
        pmf = np.full(N - 1, TAIL_CONSISTENCY_STARVED_MULTIPLE * MIN_STEP * 1.01)
        pmf[10:-10] = (0.96 - pmf[:10].sum() * 2) / (N - 21)
        cdf = np.concatenate([[0.02], 0.02 + np.cumsum(pmf)])
        assert starved_band(cdf, upper=False) == 0
        assert starved_band(cdf, upper=True) == 0


class TestRepair:
    def test_lifts_every_band_bin_to_the_target_by_the_smallest_mix(self) -> None:
        cdf = starved_cdf(10, 30)
        out, w, actions = repair_tail_consistency(cdf, open_lower=True, open_upper=True)
        assert set(actions) == {ACTION_TAIL_CONSISTENCY_LOWER, ACTION_TAIL_CONSISTENCY_UPPER}
        pmf = np.diff(out)
        assert pmf.min() >= TAIL_CONSISTENCY_TARGET_MULTIPLE * MIN_STEP * (1 - 1e-9)
        # smallest: a slightly smaller mix leaves the band short of the target
        smaller = np.diff((1 - 0.98 * w) * cdf + 0.98 * w * np.linspace(0, 1, N))
        assert smaller.min() < TAIL_CONSISTENCY_TARGET_MULTIPLE * MIN_STEP
        assert 0 < w <= 0.01 * TAIL_CONSISTENCY_TARGET_MULTIPLE

    def test_short_band_is_a_shoulder(self) -> None:
        cdf = starved_cdf(TAIL_CONSISTENCY_MIN_BAND_BINS - 1, TAIL_CONSISTENCY_MIN_BAND_BINS - 1)
        out, w, actions = repair_tail_consistency(cdf, open_lower=True, open_upper=True)
        assert actions == ()
        assert w == 0.0
        assert out is cdf

    def test_closed_side_is_not_repaired_and_keeps_its_endpoint(self) -> None:
        cdf = starved_cdf(20, 20, low_tail=0.0)
        out, _, actions = repair_tail_consistency(cdf, open_lower=False, open_upper=True)
        assert actions == (ACTION_TAIL_CONSISTENCY_UPPER,)
        assert out[0] == 0.0

    def test_mix_is_bounded_by_construction(self) -> None:
        """Even a band of empty bins needs at most 0.01 x the target multiple."""
        pmf = np.zeros(N - 1)
        pmf[90:110] = 0.96 / 20
        cdf = np.concatenate([[0.02], 0.02 + np.cumsum(pmf)])
        _, w, actions = repair_tail_consistency(cdf, open_lower=True, open_upper=True)
        assert actions
        assert w == pytest.approx(0.01 * TAIL_CONSISTENCY_TARGET_MULTIPLE, rel=1e-6)


def seasonal_q():
    return make_real_numeric_question(open_lower_bound=True).model_copy(
        update={"tournament_slugs": ["fall-futureeval-2026"]}
    )


def minibench_q():
    return make_real_numeric_question(open_lower_bound=True).model_copy(update={"tournament_slugs": ["minibench"]})


def narrow_cdf() -> np.ndarray:
    x = np.linspace(0, 1, N)
    return legalize(1 / (1 + np.exp(-(x - 0.5) / 0.03)), open_lower=True, open_upper=True)


class TestSeam:
    def test_seasonal_question_gets_the_repair_and_keeps_its_tail_floors(self) -> None:
        out, _, actions = repair_cdf(narrow_cdf(), seasonal_q(), open_lower=True, open_upper=True)
        assert ACTION_TAIL_CONSISTENCY_UPPER in actions or ACTION_TAIL_CONSISTENCY_LOWER in actions
        low, high = SeasonalFloorParams().tail_floors(open_lower=True, open_upper=True, growing=False)
        assert out[0] >= max(low, 0.02) - 1e-9
        assert 1 - out[-1] >= max(high, 0.02) - 1e-9
        assert starved_band(out, upper=True) < TAIL_CONSISTENCY_MIN_BAND_BINS
        assert_server_accepts_cdf(out, cdf_size=N, open_lower=True, open_upper=True)

    def test_minibench_is_not_repaired_by_default(self) -> None:
        _, _, actions = repair_cdf(narrow_cdf(), minibench_q(), open_lower=True, open_upper=True)
        assert not any(a.startswith("tail_consistency") for a in actions)

    def test_all_mode_repairs_minibench_and_off_mode_repairs_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(TAIL_CONSISTENCY_ENV, "all")
        _, _, actions = repair_cdf(narrow_cdf(), minibench_q(), open_lower=True, open_upper=True)
        assert any(a.startswith("tail_consistency") for a in actions)
        monkeypatch.setenv(TAIL_CONSISTENCY_ENV, "off")
        _, _, actions = repair_cdf(narrow_cdf(), seasonal_q(), open_lower=True, open_upper=True)
        assert not any(a.startswith("tail_consistency") for a in actions)

    def test_mode_parsing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert tail_consistency_mode() == "seasonal"
        monkeypatch.setenv(TAIL_CONSISTENCY_ENV, "ALL")
        assert tail_consistency_mode() == "all"
        monkeypatch.setenv(TAIL_CONSISTENCY_ENV, "bogus")
        assert tail_consistency_mode() == "seasonal"
