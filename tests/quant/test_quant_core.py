# pyright: reportOptionalMemberAccess=false, reportArgumentType=false, reportMissingImports=false, reportAttributeAccessIssue=false
# (the panel's test file, moved unchanged: it exercises Optional returns and list-for-array arguments on purpose)
"""Unit tests for metaculus_bot/quant/core.py (moved from the panel's quant/test_core.py, unchanged otherwise)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from metaculus_bot.quant import core
from metaculus_bot.quant.core import (
    ChangeDist,
    CountDist,
    binary_threshold_prob,
    build_value_grid,
    cdf_on_grid,
    coverage_passes,
    empirical_window_max,
    ewma_sigma_path,
    fit_change_distribution,
    fit_negbin_counts,
    grid_step_constraints,
    interval_coverage,
    legalize_cdf,
    pit_values,
    validate_cdf,
)


def _walk(rng, n, df=3, scale=0.01, start=100.0, drift=0.0):
    steps = stats.t.rvs(df, size=n, random_state=rng) * scale + drift
    return start * np.exp(np.cumsum(steps))


# ---------------------------------------------------------------- EWMA
def test_ewma_matches_reference_loop():
    rng = np.random.default_rng(1)
    d = rng.normal(0, 0.02, 400)
    lam = 0.94
    var = np.mean(d[:30] ** 2)
    ref = []
    for x in d:
        var = lam * var + (1 - lam) * x**2
        ref.append(math.sqrt(var))
    np.testing.assert_allclose(ewma_sigma_path(d, lam), ref, rtol=1e-10)


# ---------------------------------------------------------------- distribution from history
def test_centered_on_last_value_no_drift():
    rng = np.random.default_rng(2)
    hist = _walk(rng, 800, drift=0.004)  # strong uptrend; model must NOT extrapolate it
    d = fit_change_distribution(hist, 10)
    med = float(d.ppf(0.5)[0])
    assert abs(math.log(med / hist[-1])) < 0.1 * d.sigma_h


def test_level_transform_and_anchor_window():
    rng = np.random.default_rng(3)
    y = 4.0 + np.cumsum(rng.normal(0, 0.05, 500))
    d = fit_change_distribution(y, 5, transform="level")
    assert d.center == pytest.approx(y[-1])
    d27 = fit_change_distribution(np.abs(y) * 20, 7, transform="sqrt", anchor_window=27)
    assert d27.center == pytest.approx(np.mean(np.sqrt(np.abs(y[-27:]) * 20)))


def test_sqrt_transform_point_mass_at_zero():
    rng = np.random.default_rng(4)
    sn = np.clip(rng.normal(5, 6, 600), 0, None)  # sunspot-like with many zeros
    d = fit_change_distribution(sn, 10, transform="sqrt", anchor_window=27)
    assert float(d.cdf(-1.0)[0]) == 0.0
    assert float(d.cdf(0.0)[0]) > 0.0


def test_short_history_falls_back_to_t_only():
    d = fit_change_distribution(np.linspace(100, 101, 20) + np.sin(np.arange(20)), 5)
    assert d.w_emp == 0.0
    assert d.emp.size == 0
    q = d.ppf([0.05, 0.5, 0.95])
    assert q[0] < q[1] < q[2]


def test_empirical_weight_schedule():
    assert core._empirical_weight(10) == 0.0
    assert core._empirical_weight(125) == pytest.approx(0.3)
    assert core._empirical_weight(5000) == pytest.approx(0.6)


def test_widen_never_narrows_and_is_capped():
    rng = np.random.default_rng(5)
    d = fit_change_distribution(_walk(rng, 600), 10)
    w0 = np.diff(d.ppf([0.05, 0.95]))[0]
    assert np.diff(d.adjusted(widen=0.5).ppf([0.05, 0.95]))[0] == pytest.approx(w0)
    assert np.diff(d.adjusted(widen=1.5).ppf([0.05, 0.95]))[0] > 1.3 * w0
    assert d.adjusted(widen=9.0).widen == pytest.approx(2.0)
    assert d.adjusted(shift_sigmas=3.0).shift_sigmas == pytest.approx(0.5)


def test_ppf_inverts_cdf():
    rng = np.random.default_rng(6)
    d = fit_change_distribution(_walk(rng, 700), 7)
    qs = np.array([0.01, 0.1, 0.5, 0.9, 0.99])
    np.testing.assert_allclose(d.cdf(d.ppf(qs)), qs, atol=1e-6)


# ---------------------------------------------------------------- CDF on the grid
@pytest.fixture(scope="module")
def btc_like():
    rng = np.random.default_rng(7)
    return fit_change_distribution(_walk(rng, 900, scale=0.025, start=90_000), 9.5)


@pytest.mark.parametrize("ol,ou", [(True, True), (False, False), (True, False), (False, True)])
def test_grid_cdf_is_server_legal(btc_like, ol, ou):
    lo, hi = float(btc_like.ppf(0.02)[0]), float(btc_like.ppf(0.98)[0])
    c = np.array(cdf_on_grid(btc_like, lower=lo, upper=hi, open_lower=ol, open_upper=ou))
    assert c.size == 201
    validate_cdf(c, open_lower=ol, open_upper=ou)
    if ol:
        assert c[0] >= 0.02 - 1e-12
    else:
        assert c[0] == 0.0
    if ou:
        assert c[-1] <= 0.98 + 1e-12
    else:
        assert c[-1] == 1.0


def test_grid_cdf_geometric_zero_point(btc_like):
    c = cdf_on_grid(btc_like, lower=50_000, upper=150_000, open_lower=True, open_upper=True, zero_point=0.0)
    validate_cdf(np.array(c), open_lower=True, open_upper=True)
    edges = build_value_grid(50_000, 150_000, 201, 0.0)
    assert np.all(np.diff(edges) > 0)
    assert np.diff(edges)[-1] > np.diff(edges)[0]


def test_max_step_cap_on_concentrated_distribution():
    d = ChangeDist(center=math.log(100.0), sigma_h=1e-5, transform="log", emp=np.array([]))
    c = np.array(cdf_on_grid(d, lower=50, upper=150, open_lower=True, open_upper=True))
    validate_cdf(c, open_lower=True, open_upper=True)
    _, max_step = grid_step_constraints(201)
    assert np.diff(c).max() <= max_step + 1e-12
    # mass still centred where the model put it
    edges = build_value_grid(50, 150, 201)
    assert abs(edges[np.argmax(np.diff(c))] - 100) <= 2.0


def test_all_mass_beyond_open_bound_stays_legal(btc_like):
    hi_val = float(btc_like.ppf(0.0001)[0])
    c = np.array(cdf_on_grid(btc_like, lower=hi_val * 0.5, upper=hi_val, open_lower=True, open_upper=True))
    validate_cdf(c, open_lower=True, open_upper=True)
    assert 1 - c[-1] > 0.9


def test_legalize_rejects_nothing_on_degenerate_input():
    for raw in (np.zeros(201), np.ones(201), np.linspace(0, 1, 201), np.full(201, 0.5)):
        for ol in (True, False):
            for ou in (True, False):
                validate_cdf(legalize_cdf(raw, open_lower=ol, open_upper=ou), open_lower=ol, open_upper=ou)


# ---------------------------------------------------------------- binary thresholds
def test_binary_inclusivity_and_tick():
    d = ChangeDist(center=4.25, sigma_h=0.05, transform="level", emp=np.array([]))
    # value reported to 0.01; centre exactly on the threshold
    p_ge = binary_threshold_prob(d, 4.25, direction="above", inclusive=True, tick=0.01)
    p_gt = binary_threshold_prob(d, 4.25, direction="above", inclusive=False, tick=0.01)
    p_le = binary_threshold_prob(d, 4.25, direction="below", inclusive=True, tick=0.01)
    p_lt = binary_threshold_prob(d, 4.25, direction="below", inclusive=False, tick=0.01)
    assert p_ge > 0.5 > p_gt
    assert p_ge + p_lt == pytest.approx(1.0)
    assert p_gt + p_le == pytest.approx(1.0)


def test_binary_clip_and_monotone(btc_like):
    ps = [binary_threshold_prob(btc_like, k, direction="above", inclusive=True) for k in (1e3, 8e4, 9e4, 1e5, 1e7)]
    assert ps[0] == 0.98
    assert ps[-1] == 0.02
    assert all(a >= b for a, b in zip(ps, ps[1:], strict=False))


def test_binary_counts_exact():
    cd = CountDist(mean=4.0, var=4.0)  # Poisson(4)
    assert binary_threshold_prob(cd, 5, direction="above", inclusive=True) == pytest.approx(1 - stats.poisson(4).cdf(4))
    assert binary_threshold_prob(cd, 5, direction="above", inclusive=False) == pytest.approx(
        1 - stats.poisson(4).cdf(5)
    )
    assert binary_threshold_prob(cd, 5, direction="below", inclusive=False) == pytest.approx(stats.poisson(4).cdf(4))


# ---------------------------------------------------------------- negative binomial counts
def test_negbin_mom_recovers_parameters():
    rng = np.random.default_rng(8)
    r, mean = 3.0, 12.0
    x = stats.nbinom(r, r / (r + mean)).rvs(size=4000, random_state=rng)
    cd = fit_negbin_counts(x)
    assert cd.mean == pytest.approx(mean, rel=0.05)
    assert cd.var == pytest.approx(mean + mean**2 / r, rel=0.12)


def test_negbin_vmr_floor_scale_offset_and_override():
    x = np.array([5, 5, 5, 5, 6, 4, 5, 5])  # under-dispersed
    cd = fit_negbin_counts(x, scale=2.0, observed_so_far=3)
    assert cd.mean == pytest.approx(10.0)
    assert cd.var == pytest.approx(11.0)
    assert float(cd.cdf(2)[0]) == 0.0  # 3 already happened
    cd2 = fit_negbin_counts(np.array([0, 20, 0, 18, 1, 15]), rate_override=10.0)
    assert cd2.mean == pytest.approx(10.0) and cd2.var / cd2.mean == pytest.approx(5.0)  # VMR capped at 5


def test_counts_on_discrete_grid_exact():
    cd = CountDist(mean=6.0, var=12.0)
    # discrete question for 0..20: range_min=-0.5, range_max=20.5, cdf_size=22 (21 bins + 1)
    c = np.array(cdf_on_grid(cd, lower=-0.5, upper=20.5, open_lower=False, open_upper=True, cdf_size=22))
    validate_cdf(c, open_lower=False, open_upper=True)
    pmf = np.diff(c)
    r = 6.0**2 / 6.0
    true = stats.nbinom(r, r / (r + 6.0)).pmf(np.arange(21))
    assert c[0] == 0.0
    assert pmf.sum() == pytest.approx(c[-1])
    assert np.abs(pmf - true).max() < 0.03


# ---------------------------------------------------------------- the test of the test (G2 coverage rule)
N_SIMS = 2000
H = 10
L = 750


def _coverage_run(model: str, seed: int = 20261215):
    rng = np.random.default_rng(seed)
    lo, hi, y, pits = [], [], [], []
    for _ in range(N_SIMS):
        path = _walk(rng, L + H, df=3, scale=0.01)
        hist, outcome = path[:L], path[L + H - 1]
        if model == "quant":
            d = fit_change_distribution(hist, H)
            q = d.ppf([0.05, 0.95])
            pits.append(float(d.cdf(outcome)[0]))
        else:  # deliberately narrow normal: 0.6 x the realized 1-step sd, sqrt-time
            sd = 0.6 * np.std(np.diff(np.log(hist)), ddof=1) * math.sqrt(H)
            q = hist[-1] * np.exp(np.array([-1.6449, 1.6449]) * sd)
        lo.append(q[0])
        hi.append(q[1])
        y.append(outcome)
    return interval_coverage(lo, hi, y), np.array(pits)


@pytest.fixture(scope="module")
def quant_run():
    return _coverage_run("quant")


def test_quant_90pct_interval_covers_87_to_93(quant_run):
    cov, _ = quant_run
    print(f"\nquant 90% coverage over {N_SIMS} fat-tailed walks: {cov:.4f}")
    assert 0.87 <= cov <= 0.93
    assert coverage_passes(cov)


def test_quant_pit_is_roughly_uniform(quant_run):
    _, pits = quant_run
    hist, _ = np.histogram(pits, bins=10, range=(0, 1))
    frac = hist / pits.size
    print(f"PIT decile fractions: {np.round(frac, 3).tolist()}")
    assert frac.min() >= 0.07
    assert frac.max() <= 0.13


def test_narrow_normal_fails_the_same_rule():
    cov, _ = _coverage_run("narrow_normal")
    print(f"\nnarrow-normal 90% coverage: {cov:.4f}")
    assert not coverage_passes(cov)
    assert not (0.87 <= cov <= 0.93)


def test_pit_values_randomizes_counts():
    u = pit_values([CountDist(mean=3, var=3)] * 500, np.full(500, 3))
    a, b = stats.poisson(3).cdf(2), stats.poisson(3).cdf(3)
    assert u.min() >= a - 1e-12
    assert u.max() <= b + 1e-12


# ---------------------------------------------------------------- Kp window max
def test_kp_window_max_respects_observed_and_is_legal():
    rng = np.random.default_rng(9)
    kp = np.round(np.clip(rng.gamma(2.0, 1.0, 3 * 365 * 8), 0, 9) * 3) / 3
    d = empirical_window_max(kp, 7 * 8, observed_max=4.0)
    assert float(d.cdf(3.67)[0]) == 0.0
    assert d.probs.sum() == pytest.approx(1.0)
    p5 = binary_threshold_prob(d, 5.0, direction="above", inclusive=True)
    exact = 1.0 - float(d.cdf(4.67)[0])
    assert p5 == pytest.approx(min(0.98, max(0.02, exact)))
    assert binary_threshold_prob(d, 5.0, direction="above", inclusive=False) <= p5
    assert 0.02 <= p5 <= 0.98
    longer = empirical_window_max(kp, 14 * 8)
    assert binary_threshold_prob(longer, 5.0, direction="above", inclusive=True) >= binary_threshold_prob(
        empirical_window_max(kp, 7 * 8), 5.0, direction="above", inclusive=True
    )
    # discrete question on Kp thirds 0..9: 28 bins, range -1/6 .. 9 + 1/6
    c = np.array(cdf_on_grid(d, lower=-1 / 6, upper=9 + 1 / 6, open_lower=False, open_upper=False, cdf_size=29))
    validate_cdf(c, open_lower=False, open_upper=False)
    shifted = d.adjusted(shift_steps=2)
    assert shifted.probs.sum() == pytest.approx(1.0)
    assert float(shifted.ppf(0.5)[0]) >= float(d.ppf(0.5)[0])
