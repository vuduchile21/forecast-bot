"""QA3 minor findings in the quant core and forecaster (08_qa3_report.md)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from metaculus_bot.quant import forecaster as fmod
from metaculus_bot.quant.core import (
    VMR_CAP,
    EmpiricalDist,
    binary_threshold_prob,
    fit_change_distribution,
    fit_negbin_counts,
)
from metaculus_bot.quant.forecaster import QuantDefer, QuantForecaster
from metaculus_bot.quant.routing import QuantMode
from tests.quant.test_count_long_windows import _count_question, _RecordingHttp
from tests.quant.test_quant_e2e import NOW


def test_qa3_m3_a_capped_vmr_is_flagged() -> None:
    assert fit_negbin_counts(np.array([0, 20, 0, 18, 1, 15]), rate_override=10.0).vmr_capped
    assert not fit_negbin_counts(np.array([5, 5, 6, 4, 5, 5])).vmr_capped
    assert VMR_CAP == 5.0  # the cap itself is kept for robustness


def test_qa3_m5_a_missing_observation_does_not_inflate_the_vol() -> None:
    # Level series with +-1 steps; the step pair hidden by the missing value is +1, +1, so dropping the
    # NaN (the old code) merges them into one change of 2 right where sigma_now is read.
    steps = np.where(np.arange(300) % 2 == 0, 1.0, -1.0)
    steps[-3:] = [1.0, 1.0, -1.0]
    y = np.concatenate([[1000.0], 1000.0 + np.cumsum(steps)])
    y_gappy = y.copy()
    y_gappy[-3] = np.nan
    merged = fit_change_distribution(y[np.isfinite(y_gappy)], 1.0, transform="level")
    gappy = fit_change_distribution(y_gappy, 1.0, transform="level")
    assert gappy.sigma_h < merged.sigma_h
    assert gappy.sigma_h == pytest.approx(1.0, rel=0.05)


def test_qa3_m5_no_missing_values_is_bit_identical() -> None:
    rng = np.random.default_rng(6)
    y = 100.0 * np.exp(np.cumsum(0.02 * rng.standard_t(4, 300)))
    a = fit_change_distribution(y, 2.0)
    b = fit_change_distribution(y.copy(), 2.0)
    assert a.sigma_h == b.sigma_h


def test_qa3_m9_a_kp_third_written_to_two_decimals_snaps_to_its_support_value() -> None:
    support = np.arange(0, 28) / 3.0
    probs = np.zeros(28)
    probs[14] = 0.5  # 14/3 = 4.667 ("5-")
    probs[15] = 0.5  # 5.0
    dist = EmpiricalDist(support=support, probs=probs)
    p = binary_threshold_prob(dist, 4.67, direction="above", inclusive=True)
    assert p == pytest.approx(0.98)  # both 4.667 and 5.0 satisfy Kp >= 5- (clipped)
    p_strict = binary_threshold_prob(dist, 4.67, direction="above", inclusive=False)
    assert p_strict == pytest.approx(0.5)


def test_qa3_m4_no_event_in_the_history_defers() -> None:

    http = _RecordingHttp()
    http.quakes = []
    quant = QuantForecaster(http, class_modes={"count_nb": QuantMode.OVERRIDE}, clock=lambda: NOW)
    q = _count_question(7811, 10)
    elig = quant.classify(q)
    with pytest.raises(QuantDefer, match="no_history_events"):
        quant.forecast_sync(q, elig)


def test_qa3_m3_a_capped_count_override_is_downgraded_to_blend(monkeypatch: pytest.MonkeyPatch) -> None:

    real = fmod.fit_negbin_counts

    def capped(*a, **k):
        return replace(real(*a, **k), vmr_capped=True)

    monkeypatch.setattr(fmod, "fit_negbin_counts", capped)
    quant = QuantForecaster(_RecordingHttp(), class_modes={"count_nb": QuantMode.OVERRIDE}, clock=lambda: NOW)
    q = _count_question(7812, 10)
    elig = quant.classify(q)
    assert elig.route == "override"
    result = quant.forecast_sync(q, elig)
    assert result.route == "blend"
    assert "vmr_capped_blend" in result.diagnostics["fallbacks"]
