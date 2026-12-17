"""Chair decision 13 (QA3-M1): count windows longer than 365/8 days.

Dispersion comes from non-overlapping window-length sums, at least 12 of them; with fewer the class
defers to the LLM. The forecaster stretches its history to 12 x L days to get them.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pytest
from forecasting_tools.data_models.questions import DiscreteQuestion

from metaculus_bot.quant import registry
from metaculus_bot.quant.core import (
    MIN_WINDOW_BLOCKS,
    InsufficientCountBlocks,
    fit_negbin_counts,
    fit_negbin_window_sums,
)
from metaculus_bot.quant.forecaster import QuantDefer, QuantForecaster
from metaculus_bot.quant.routing import QuantMode
from tests.quant.test_quant_e2e import NOW, FakeHttp, _common, _day


def test_window_sums_measure_dispersion_at_the_window_length() -> None:
    # 15-day persistent episodes: the day is barely over-dispersed, the 60-day sum hugely so.
    rng = np.random.default_rng(3)
    days = MIN_WINDOW_BLOCKS * 60 * 4
    x = rng.poisson(np.repeat(rng.gamma(1.0, 2.0, days // 15 + 1), 15)[:days])
    daily_vmr = x.var(ddof=1) / x.mean()
    dist = fit_negbin_window_sums(x, 60.0)
    assert dist.mean == pytest.approx(60.0 * x.mean())
    assert dist.var / dist.mean > 3 * daily_vmr


def test_window_sums_use_the_newest_blocks_and_the_rate_override() -> None:
    x = np.concatenate([np.full(5, 100.0), np.ones(12 * 10)])  # 5 oldest leftover days are dropped
    dist = fit_negbin_window_sums(x, 10.0, rate_per_unit=2.0, observed_so_far=4)
    assert dist.mean == pytest.approx(20.0)
    assert dist.var / dist.mean == pytest.approx(1.1)  # constant sums: VMR floor
    assert float(dist.cdf(3)[0]) == 0.0


def test_fewer_than_12_window_blocks_is_refused() -> None:
    with pytest.raises(InsufficientCountBlocks):
        fit_negbin_window_sums(np.ones(11 * 50 + 49), 50.0)
    fit_negbin_window_sums(np.ones(12 * 50), 50.0)


def test_unit_blocks_scaled_to_a_long_window_are_refused() -> None:
    with pytest.raises(ValueError, match="decision 13"):
        fit_negbin_counts(np.ones(365), scale=60.0)


def _count_question(qid: int, days: int) -> DiscreteQuestion:
    d1, d2 = NOW - timedelta(days=1), NOW + timedelta(days=days)
    title = (
        "How many earthquakes of magnitude 2.0 or greater will USGS record within 100 km of San Francisco "
        f"between {_day(d1)} and {_day(d2)}?"
    )
    common = _common(qid, title)
    common["scheduled_resolution_time"] = d2 + timedelta(days=2)
    return DiscreteQuestion(
        **common,
        lower_bound=-0.5,
        upper_bound=400.5,
        open_lower_bound=False,
        open_upper_bound=True,
        cdf_size=402,
    )


class _RecordingHttp(FakeHttp):
    def __init__(self) -> None:
        super().__init__()
        self.query_starts: list[datetime] = []

    def get_bytes(self, url: str, params: Any = None) -> bytes:
        if url == registry.USGS_QUERY:
            self.query_starts.append(datetime.fromisoformat(dict(params)["starttime"].replace("Z", "+00:00")))
        return super().get_bytes(url, params)


def test_a_60_day_window_fetches_12_windows_of_history_and_fits_on_sums() -> None:
    http = _RecordingHttp()
    quant = QuantForecaster(http, class_modes={"count_nb": QuantMode.OVERRIDE}, clock=lambda: NOW)
    q = _count_question(7801, 60)
    elig = quant.classify(q)
    assert elig.parsed is not None, elig.reason
    result = quant.forecast_sync(q, elig)
    span = (NOW - min(http.query_starts)).total_seconds() / 86400.0
    assert span >= MIN_WINDOW_BLOCKS * 60 - 1
    assert "window-length sums" in result.comment_md
    assert "window_sum_blocks" in result.diagnostics["fallbacks"]


def test_a_window_beyond_the_history_cap_defers() -> None:
    quant = QuantForecaster(_RecordingHttp(), class_modes={"count_nb": QuantMode.OVERRIDE}, clock=lambda: NOW)
    q = _count_question(7802, 330)
    elig = quant.classify(q)
    assert elig.parsed is not None, elig.reason
    with pytest.raises(QuantDefer, match="count_window_too_long"):
        quant.forecast_sync(q, elig)
