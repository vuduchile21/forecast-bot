"""QA3 failing tests (independent review, Dec 15 2026). Each pins a MAJOR finding in 08_qa3_report.md."""

from __future__ import annotations

import numpy as np
import pytest

from metaculus_bot.quant.core import (
    MIN_WINDOW_BLOCKS,
    InsufficientCountBlocks,
    fit_negbin_counts,
    fit_negbin_window_sums,
)


def _randomized_pit(dist, x: int, rng: np.random.Generator) -> float:
    lo = float(dist.cdf(x - 1)[0])
    hi = float(dist.cdf(x)[0])
    return lo + rng.random() * (hi - lo)


def test_qa3_m1_daily_block_fallback_keeps_90pct_coverage_on_clustered_counts() -> None:
    """QA3-M1. A count window longer than 365/8 = 45.6 days falls back to daily blocks with scale=L
    (03b 3.2, core.fit_negbin_counts, forecaster._fit_counts). The VMR of one DAY is used as the VMR of
    the L-day SUM. Earthquake and launch counts cluster across days, so the L-day sum is far more
    dispersed than the day: measured 90% coverage 0.36-0.62. A calibrated count model should keep the
    central 90% interval at >= 0.80 here.

    Fixer note (chair decision 13, which resolves this finding): dispersion is now measured on
    non-overlapping L-day sums, and needs at least 12 of them; with fewer the class defers to the LLM.
    QA3's original call (365 daily counts, scale=L, i.e. 6 sums) is therefore REFUSED rather than fitted,
    which is asserted first. The same clustered generator and the same >= 0.80 bar are then applied to
    the decision's model on 12 x L days of history.
    """
    rng = np.random.default_rng(20261215)
    L = 60
    x0 = rng.poisson(np.repeat(rng.gamma(1.0, 2.0, (365 + L) // 15 + 1), 15)[: 365 + L])
    with pytest.raises(ValueError, match="decision 13"):
        fit_negbin_counts(x0[:365], scale=float(L))  # the daily-VMR fallback no longer exists
    with pytest.raises(InsufficientCountBlocks):
        fit_negbin_window_sums(x0[:365], float(L))  # 6 window-length sums < 12: defer

    hist = MIN_WINDOW_BLOCKS * L
    u = []
    for _ in range(600):
        ndays = hist + L
        episode_rate = np.repeat(rng.gamma(1.0, 2.0, ndays // 15 + 1), 15)[:ndays]  # rate persists 15 days
        x = rng.poisson(episode_rate)
        dist = fit_negbin_window_sums(x[:hist], float(L))
        u.append(_randomized_pit(dist, int(x[hist:].sum()), rng))
    u_arr = np.asarray(u)
    cov90 = float(np.mean((u_arr >= 0.05) & (u_arr <= 0.95)))
    assert cov90 >= 0.80, f"90% interval covers only {cov90:.3f} of clustered L={L}-day counts"
