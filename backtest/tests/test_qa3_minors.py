"""QA3 minor findings in the G2 harness (08_qa3_report.md) and chair decision 13 for long count windows."""

from __future__ import annotations

import numpy as np
import pytest

from backtest import models, scoring
from backtest._core import core


def test_qa3_m7_zero_point_at_range_min_is_linear_not_a_crash():
    assert models.grid_zero_point(5.0, 5.0) is None
    # The scorer gets the same shape whichever way it is reached.
    b = scoring.resolution_to_bucket_index(7.0, 5.0, 15.0, n_inbound=200, zero_point=5.0)
    assert b == scoring.resolution_to_bucket_index(7.0, 5.0, 15.0, n_inbound=200, zero_point=None)
    score = scoring.numeric_log_score(
        list(np.linspace(0.01, 0.99, 201)), 7.0, 5.0, 15.0, open_lower_bound=True, open_upper_bound=True, zero_point=5.0
    )
    assert np.isfinite(score)


@pytest.mark.parametrize("resolution", [10.0, 12.0, 1e6])
def test_qa3_m8_at_or_beyond_a_zero_point_above_the_range_is_above_upper(resolution):
    assert scoring.resolution_to_bucket_index(resolution, 1.0, 5.0, n_inbound=200, zero_point=10.0) == 201


def test_qa3_m8_below_the_range_with_zero_point_below_is_still_bucket_zero():
    assert scoring.resolution_to_bucket_index(-5.0, 1.0, 100.0, n_inbound=200, zero_point=0.0) == 0
    assert scoring.resolution_to_bucket_index(0.5, 1.0, 100.0, n_inbound=200, zero_point=0.0) == 0


def test_decision_13_long_window_uses_window_sums_or_defers():
    assert models.count_history_days(10) == 365
    assert models.count_history_days(60) == core.MIN_WINDOW_BLOCKS * 60
    rng = np.random.default_rng(1)
    daily = rng.poisson(0.5, size=12 * 60).astype(float)
    dist = models.count_dist(daily, 60.0, observed=0, recent_days=30, recent_mode="max")
    assert dist.mean > 0
    with pytest.raises(models.Defer) as info:
        models.count_dist(daily[-365:], 60.0, observed=0, recent_days=30, recent_mode="max")
    assert info.value.reason == "count_dispersion_blocks"
