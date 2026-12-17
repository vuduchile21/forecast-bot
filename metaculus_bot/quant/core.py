"""M2 quant module: pure-math core (no network, no I/O).

Spec: ../03b_quant_spec.md. Everything here is deterministic numpy/scipy.

Four entry points the rest of M2 calls:

* ``fit_change_distribution(history, h, ...)``  -> ``ChangeDist``
    Anchored empirical h-step change distribution, EWMA-vol scaled, blended with a Student-t(df=4).
    No drift, no Monte Carlo.
* ``cdf_on_grid(dist, grid)``                     -> legal Metaculus ``continuous_cdf`` (list of floats)
* ``binary_threshold_prob(dist, threshold, ...)`` -> P(event), clipped to [0.02, 0.98]
* ``fit_negbin_counts(block_counts)`` / ``CountDist`` -> integer pmf/cdf for count questions
* ``fit_negbin_window_sums(daily, L)`` -> the same for windows longer than 365/8 days (chair decision 13)

Grid conventions are copied from nostream (metaculus_bot/numeric/config.py, pchip_cdf.py, pmf_cdf.py):
  - edges: linear, or geometric when ``zero_point`` is set: x(t) = lo + (hi-lo)*(r**t - 1)/(r - 1),
    r = (hi - zp)/(lo - zp), t = linspace(0, 1, cdf_size)
  - server rules: CDF rounded to 10 dp, PMF to 9 dp; each in-range step in
    [round(0.01/N, 9), floor(0.2*200/N * 1e9)/1e9 capped at 1]; closed bound exactly 0.0 / 1.0;
    open bound at least 0.001 inside.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from scipy import stats
from scipy.signal import lfilter

Transform = Literal["log", "level", "sqrt"]

# --- Locked constants (spec section 3) -------------------------------------------------------
EWMA_LAMBDA: float = 0.94  # RiskMetrics daily decay
EWMA_SEED_N: int = 30  # first EWMA variance = mean of squared changes over the first 30 changes
VOL_FLOOR_FRAC: float = 0.5  # sigma_now >= 0.5 * full-sample std of 1-step changes
T_DF: float = 4.0
T_Q75: float = float(stats.t.ppf(0.75, T_DF))  # 0.7407
NORMAL_IQR: float = float(stats.norm.ppf(0.75) - stats.norm.ppf(0.25))  # 1.3490
W_EMP_MAX: float = 0.6  # empirical weight at full sample; Student-t gets the rest
N_WINDOWS_FULL: int = 250  # overlapping h-windows needed for the full empirical weight
MIN_WINDOWS: int = 30  # below this the empirical part is dropped (t only)
BINARY_MIN, BINARY_MAX = 0.02, 0.98
OPEN_TAIL_MIN_MASS: float = 0.001  # server rule
METACULUS_TAIL_FLOOR: float = 0.02  # nostream METACULUS_OUT_OF_RANGE_TAIL_FLOOR (applied at its seam too)
PDF_FLOOR_ALPHA: float = 0.015  # uniform blend weight inside the range (>= server min-step with margin)
STEP_MARGIN: float = 2e-9
MAX_WIDEN: float = 2.0
MAX_SHIFT_SIGMAS: float = 0.5


# =============================================================================================
# Transforms
# =============================================================================================


def _fwd(x: np.ndarray, transform: Transform) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if transform == "log":
        if np.any(x <= 0):
            raise ValueError("log transform needs a strictly positive series")
        return np.log(x)
    if transform == "sqrt":
        return np.sqrt(np.clip(x, 0.0, None))
    return x


def _inv(z: np.ndarray, transform: Transform) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    if transform == "log":
        return np.exp(z)
    if transform == "sqrt":
        return np.square(np.clip(z, 0.0, None))
    return z


# =============================================================================================
# EWMA volatility
# =============================================================================================


def ewma_sigma_path(
    changes: np.ndarray, lam: float = EWMA_LAMBDA, seed_n: int = EWMA_SEED_N, skip: np.ndarray | None = None
) -> np.ndarray:
    """sigma[t] = sqrt(EWMA variance using changes[0..t]); i.e. the 1-step vol forecast made AFTER change t.

    var[t] = lam * var[t-1] + (1 - lam) * changes[t]**2, var[-1] = mean(changes[:seed_n]**2).
    ``skip`` (QA3-m5): changes that bridge a missing observation; there var[t] = var[t-1] and they are
    left out of the seed, so a two-step change at a gap does not inflate the vol.
    """
    c = np.asarray(changes, dtype=float)
    if c.size == 0:
        raise ValueError("need at least one change")
    if skip is None or not np.any(skip):
        seed = float(np.mean(c[: max(1, min(seed_n, c.size))] ** 2))
        # lfilter: y[t] = lam*y[t-1] + (1-lam)*x[t], with initial condition y[-1] = seed
        y, _ = lfilter([1.0 - lam], [1.0, -lam], c**2, zi=[lam * seed])
        return np.sqrt(np.maximum(y, 1e-300))
    keep = ~np.asarray(skip, dtype=bool)
    kept = c[keep]
    seed = float(np.mean(kept[: max(1, min(seed_n, kept.size))] ** 2)) if kept.size else 0.0
    out = np.empty(c.size)
    var = seed
    for t in range(c.size):
        if keep[t]:
            var = lam * var + (1.0 - lam) * c[t] ** 2
        out[t] = var
    return np.sqrt(np.maximum(out, 1e-300))


# =============================================================================================
# The change distribution
# =============================================================================================


@dataclass(frozen=True)
class ChangeDist:
    """Distribution of the target in transformed space: Z = center + shift + widen * sigma_h * S.

    S is a mixture: w_emp * smoothed-empirical(standardized h-step changes, median-centred)
    + (1 - w_emp) * t_scale * Student-t(df=4).
    """

    center: float  # transformed anchor (last value, or trailing mean for space weather)
    sigma_h: float  # horizon scale in transformed units
    transform: Transform
    emp: np.ndarray = field(repr=False)  # sorted standardized samples (may be empty)
    w_emp: float = 0.0
    t_scale: float = NORMAL_IQR / (2 * T_Q75)
    bandwidth: float = 0.0
    widen: float = 1.0
    shift_sigmas: float = 0.0
    n_windows: int = 0

    # -- S (standardized) -------------------------------------------------------------------
    def _s_cdf(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=float)
        out = (1.0 - self.w_emp) * stats.t.cdf(s / self.t_scale, T_DF)
        if self.w_emp > 0 and self.emp.size:
            # Gaussian-kernel smoothed ECDF, chunked to bound memory
            acc = np.empty_like(s)
            flat = s.ravel()
            res = np.empty_like(flat)
            step = max(1, 2_000_000 // max(1, self.emp.size))
            for i in range(0, flat.size, step):
                blk = flat[i : i + step, None]
                res[i : i + step] = stats.norm.cdf((blk - self.emp[None, :]) / self.bandwidth).mean(axis=1)
            acc = res.reshape(s.shape)
            out = out + self.w_emp * acc
        return out

    def _to_s(self, x: np.ndarray) -> np.ndarray:
        z = _fwd(np.asarray(x, dtype=float), self.transform)
        return (z - self.center - self.shift_sigmas * self.sigma_h) / (self.widen * self.sigma_h)

    # -- public ------------------------------------------------------------------------------
    def cdf(self, x: np.ndarray | float) -> np.ndarray:
        """P(X <= x) in the original units."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        if self.transform == "log":
            out = np.zeros_like(x)
            pos = x > 0
            out[pos] = self._s_cdf(self._to_s(x[pos]))
            return out
        if self.transform == "sqrt":
            out = np.zeros_like(x)
            nn = x >= 0
            out[nn] = self._s_cdf(self._to_s(x[nn]))  # includes the point mass at 0 (z <= 0 maps to 0)
            return out
        return self._s_cdf(self._to_s(x))

    def ppf(self, q: np.ndarray | float) -> np.ndarray:
        """Quantiles by bisection on S (monotone), mapped back to original units."""
        q = np.atleast_1d(np.asarray(q, dtype=float))
        lo = np.full(q.shape, -60.0)
        hi = np.full(q.shape, 60.0)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            below = self._s_cdf(mid) < q
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        s = 0.5 * (lo + hi)
        z = self.center + self.shift_sigmas * self.sigma_h + self.widen * self.sigma_h * s
        return _inv(z, self.transform)

    def adjusted(self, widen: float = 1.0, shift_sigmas: float = 0.0) -> ChangeDist:
        """The LLM adjustment (spec section 4). Never narrows: widen is clamped to [1, 2]."""
        w = float(min(MAX_WIDEN, max(1.0, widen)))
        sh = float(max(-MAX_SHIFT_SIGMAS, min(MAX_SHIFT_SIGMAS, shift_sigmas)))
        return replace(self, widen=self.widen * w, shift_sigmas=self.shift_sigmas + sh)


def _empirical_weight(n_windows: int) -> float:
    if n_windows < MIN_WINDOWS:
        return 0.0
    return W_EMP_MAX * min(1.0, n_windows / N_WINDOWS_FULL)


def fit_change_distribution(
    history: np.ndarray,
    h: float,
    *,
    transform: Transform = "log",
    anchor_window: int = 1,
    lam: float = EWMA_LAMBDA,
) -> ChangeDist:
    """Fit the anchored h-step change distribution from a history array (oldest first, one value per native step).

    h: horizon in native steps from the LAST observation to the target timestamp (may be fractional, >0).
    anchor_window: 1 = last value (prices, FX, yields); k>1 = trailing k-step mean (space weather, e.g. 27).

    Math (transformed series y_t):
      d_t = y_t - y_{t-1}; sigma_t = EWMA(d; lam) vol known after step t
      sigma_now = max(sigma_T, VOL_FLOOR_FRAC * std(d))
      anchor A_t = mean(y_{t-k+1..t}); target change D_t = y_{t+H} - A_t, H = max(1, round(h))
      standardized s_t = D_t / (max(sigma_t, VOL_FLOOR_FRAC*std(d)) * sqrt(H)), median-centred (no drift)
      S = w_emp * KDE-ECDF(s) + (1 - w_emp) * t4(scale = IQR(s) / (2 * 0.7407))
      Z = A_T + sigma_now * sqrt(h) * S
    """
    if h <= 0:
        raise ValueError("horizon must be positive")
    y_raw = _fwd(np.asarray(history, dtype=float), transform)
    finite = np.isfinite(y_raw)
    y = y_raw[finite]
    if y.size < 3:
        raise ValueError("need at least 3 observations")
    d = np.diff(y)
    # QA3-m5: a change across a missing (non-finite) observation spans two steps; keep it out of the vol.
    gap = np.diff(np.flatnonzero(finite)) > 1
    sig_path = ewma_sigma_path(d, lam=lam, skip=gap)
    d_vol = d[~gap] if np.any(gap) and np.any(~gap) else d
    sd_all = float(np.std(d_vol, ddof=1)) if d_vol.size > 1 else float(abs(d_vol[0]))
    vol_floor = VOL_FLOOR_FRAC * sd_all
    sigma_now = max(float(sig_path[-1]), vol_floor, 1e-12)

    k = max(1, int(anchor_window))
    if k == 1:
        anchors = y
    else:
        cs = np.concatenate([[0.0], np.cumsum(y)])
        anchors = np.full(y.size, np.nan)
        anchors[k - 1 :] = (cs[k:] - cs[:-k]) / k
    center = float(anchors[-1]) if np.isfinite(anchors[-1]) else float(y[-1])

    H = max(1, int(round(h)))
    # windows t = index of the anchor observation in y (y index), need sigma known at t: sig_path[t-1]
    t_idx = np.arange(max(1, k - 1), y.size - H)
    emp = np.array([])
    if t_idx.size:
        D = y[t_idx + H] - anchors[t_idx]
        sig_t = np.maximum(sig_path[t_idx - 1], max(vol_floor, 1e-12))
        s = D / (sig_t * math.sqrt(H))
        s = s[np.isfinite(s)]
        emp = np.sort(s - np.median(s)) if s.size else s
    n_windows = int(emp.size)
    w_emp = _empirical_weight(n_windows)

    if n_windows >= MIN_WINDOWS:
        q25, q75 = np.quantile(emp, [0.25, 0.75])
        iqr = float(q75 - q25)
        t_scale = max(iqr, 1e-6) / (2.0 * T_Q75)
        sd = float(np.std(emp, ddof=1))
        bw = 0.9 * min(sd, iqr / 1.34) * n_windows ** (-0.2)
        bw = max(bw, 1e-3)
    else:
        t_scale = NORMAL_IQR / (2.0 * T_Q75)
        bw = 1.0
    return ChangeDist(
        center=center,
        sigma_h=sigma_now * math.sqrt(h),
        transform=transform,
        emp=emp if w_emp > 0 else np.array([]),
        w_emp=w_emp,
        t_scale=t_scale,
        bandwidth=bw,
        n_windows=n_windows,
    )


# =============================================================================================
# Grid + server-legal CDF
# =============================================================================================


def grid_step_constraints(cdf_size: int) -> tuple[float, float]:
    """(min_step, max_step) exactly as nostream metaculus_bot/numeric/config.py computes them."""
    inbound = max(1, cdf_size - 1)
    min_step = round(0.01 / inbound, 9)
    max_step = min(1.0, math.floor(0.2 * 200.0 / inbound * 1e9) / 1e9)
    return min_step, max_step


def build_value_grid(lower: float, upper: float, cdf_size: int = 201, zero_point: float | None = None) -> np.ndarray:
    """Edge values of the CDF grid; mirrors nostream build_cdf_value_grid (incl. zero_point == lower -> linear)."""
    t = np.linspace(0.0, 1.0, cdf_size)
    if zero_point is None or zero_point == lower:
        return lower + (upper - lower) * t
    ratio = (upper - zero_point) / (lower - zero_point)
    if abs(ratio - 1.0) < 1e-10:
        return lower + (upper - lower) * t
    return lower + (upper - lower) * ((ratio**t - 1.0) / (ratio - 1.0))


def _cap_max_steps(steps: np.ndarray, cap: float) -> np.ndarray:
    """Move mass from over-cap bins to the nearest bins with room, nearest first, alternating sides."""
    steps = steps.copy()
    n = steps.size
    if cap * n < steps.sum() - 1e-12:
        raise ValueError("interior mass cannot fit under the max-step cap")
    for i in np.argsort(-steps):
        excess = steps[i] - cap
        if excess <= 0:
            break
        steps[i] = cap
        for dist in range(1, n):
            for j in (i - dist, i + dist):
                if 0 <= j < n and excess > 0:
                    room = cap - steps[j]
                    if room > 0:
                        mv = min(room, excess)
                        steps[j] += mv
                        excess -= mv
            if excess <= 1e-15:
                break
    return steps


def legalize_cdf(
    raw: np.ndarray,
    *,
    open_lower: bool,
    open_upper: bool,
    tail_floor: float = METACULUS_TAIL_FLOOR,
    alpha: float = PDF_FLOOR_ALPHA,
) -> np.ndarray:
    """Turn model CDF heights at the grid edges into a CDF the Metaculus validator accepts.

    1. clip to [0,1], cumulative max.
    2. endpoints: closed bound -> exactly 0 / 1 (model mass past a closed bound is removed by conditioning on
       the range, i.e. the affine rescale in step 3; a closed bound is a hard limit);
       open bound -> max(model tail, tail_floor), tail_floor >= 0.001.
    3. interior rescaled affinely onto [lo, hi] (keeps shape).
    4. pdf floor: blend the interior with the uniform ramp lo..hi at weight
       a = max(alpha, 1.05 * (min_step + margin) * N / (hi - lo)).
    5. max-step cap by nearest-first redistribution.
    """
    c = np.maximum.accumulate(np.clip(np.asarray(raw, dtype=float), 0.0, 1.0))
    n_pts = c.size
    N = n_pts - 1
    min_step, max_step = grid_step_constraints(n_pts)
    tf = max(tail_floor, OPEN_TAIL_MIN_MASS + 1e-6)
    need = (min_step + STEP_MARGIN) * N * 1.05  # least interior mass that clears the min step everywhere
    t_lo = max(float(c[0]), tf) if open_lower else 0.0
    t_hi = max(1.0 - float(c[-1]), tf) if open_upper else 0.0
    excess = t_lo + t_hi + need - 1.0
    if excess > 0:  # model puts (almost) everything beyond an open bound: trim the bigger tail first, never below tf
        order = ("lo", "hi") if t_lo >= t_hi else ("hi", "lo")
        for side in order:
            if side == "lo" and open_lower:
                cut = min(excess, t_lo - tf)
                t_lo, excess = t_lo - cut, excess - cut
            elif side == "hi" and open_upper:
                cut = min(excess, t_hi - tf)
                t_hi, excess = t_hi - cut, excess - cut
    lo, hi = t_lo, 1.0 - t_hi
    span = c[-1] - c[0]
    if span > 1e-12:
        interior = lo + (c - c[0]) * ((hi - lo) / span)
    else:
        interior = np.linspace(lo, hi, n_pts)
    ramp = np.linspace(lo, hi, n_pts)
    a = max(alpha, need / (hi - lo))
    a = min(a, 1.0)
    out = (1.0 - a) * interior + a * ramp
    out[0], out[-1] = lo, hi
    steps = np.diff(out)
    if steps.max() > max_step:
        steps = _cap_max_steps(steps, max_step - 1e-9)
        out = lo + np.concatenate([[0.0], np.cumsum(steps)])
        out[-1] = hi
    if not open_lower:
        out[0] = 0.0
    if not open_upper:
        out[-1] = 1.0
    validate_cdf(out, open_lower=open_lower, open_upper=open_upper)
    return out


def validate_cdf(cdf: np.ndarray, *, open_lower: bool, open_upper: bool) -> None:
    """Fail-shut replica of the server rules (nostream pmf_cdf.validate_grid_cdf)."""
    c = np.asarray(cdf, dtype=float)
    if np.any(~np.isfinite(c)):
        raise ValueError("CDF has non-finite values")
    min_step, max_step = grid_step_constraints(c.size)
    pmf = np.round(np.diff(np.round(c, 10)), 9)
    if np.any(pmf < min_step):
        raise ValueError(f"step {pmf.min()} < min step {min_step}")
    if np.any(pmf > max_step):
        raise ValueError(f"step {pmf.max()} > max step {max_step}")
    r0, r1 = round(float(c[0]), 10), round(float(c[-1]), 10)
    if open_lower and r0 < OPEN_TAIL_MIN_MASS:
        raise ValueError("open lower tail below 0.001")
    if not open_lower and r0 != 0.0:
        raise ValueError("closed lower bound must be exactly 0")
    if open_upper and r1 > 1.0 - OPEN_TAIL_MIN_MASS:
        raise ValueError("open upper tail below 0.001")
    if not open_upper and r1 != 1.0:
        raise ValueError("closed upper bound must be exactly 1")


def cdf_on_grid(
    dist: ChangeDist | CountDist | EmpiricalDist,
    *,
    lower: float,
    upper: float,
    open_lower: bool,
    open_upper: bool,
    cdf_size: int = 201,
    zero_point: float | None = None,
    tail_floor: float = METACULUS_TAIL_FLOOR,
) -> list[float]:
    """Metaculus ``continuous_cdf`` for a numeric (201-pt) or discrete (cdf_size = bins + 1) question.

    For a discrete question ``lower``/``upper`` are the API's range_min/range_max (nominal +- half step),
    so the edges sit at half-integers and P(X <= edge) of an integer CountDist is exact.
    """
    edges = build_value_grid(lower, upper, cdf_size, zero_point)
    raw = dist.cdf(edges)
    return [float(v) for v in legalize_cdf(raw, open_lower=open_lower, open_upper=open_upper, tail_floor=tail_floor)]


# =============================================================================================
# Binary thresholds
# =============================================================================================


def binary_threshold_prob(
    dist: ChangeDist | CountDist | EmpiricalDist,
    threshold: float,
    *,
    direction: Literal["above", "below"],
    inclusive: bool,
    tick: float = 0.0,
) -> float:
    """P(resolution value satisfies the threshold), clipped to [0.02, 0.98].

    ``tick`` is the resolution source's reporting precision (0.01 for a par yield in %, 1 for an
    integer count, 0 for a continuous price). The resolved value is the true value rounded to the
    tick, so with tick > 0 the event boundary moves by half a tick:
      above & inclusive  (V >= k):  P(X >= k - tick/2)      above & strict (V > k):  P(X >= k + tick/2)
      below & inclusive  (V <= k):  P(X <  k + tick/2)      below & strict (V < k):  P(X <  k - tick/2)
    An integer CountDist is exact with tick=1: V >= k is 1 - F(k - 1) etc.
    """
    half = tick / 2.0
    if isinstance(dist, CountDist):
        k = threshold
        if direction == "above":
            m = math.ceil(k) if inclusive else math.floor(k) + 1  # smallest integer satisfying
            p = 1.0 - float(dist.cdf(m - 1)[0]) if m - 1 >= 0 else 1.0
        else:
            m = math.floor(k) if inclusive else math.ceil(k) - 1  # largest integer satisfying
            p = float(dist.cdf(m)[0]) if m >= 0 else 0.0
    elif isinstance(dist, EmpiricalDist):  # discrete support: exact, ties at the threshold matter
        eps = 1e-6
        # QA3-m9: a threshold written to 2 dp (Kp "4.67" for 5-) snaps to the support value it names
        # (14/3); otherwise eps would put that value on the wrong side.
        if dist.support.size:
            nearest = float(dist.support[np.argmin(np.abs(dist.support - threshold))])
            if abs(nearest - threshold) <= SUPPORT_SNAP_TOL:
                threshold = nearest
        if direction == "above":
            p = 1.0 - float(dist.cdf(threshold - eps if inclusive else threshold)[0])
        else:
            p = float(dist.cdf(threshold if inclusive else threshold - eps)[0])
    else:
        if direction == "above":
            cut = threshold - half if inclusive else threshold + half
            p = 1.0 - float(dist.cdf(cut)[0])
        else:
            cut = threshold + half if inclusive else threshold - half
            p = float(dist.cdf(cut)[0])
    return float(min(BINARY_MAX, max(BINARY_MIN, p)))


# =============================================================================================
# Counts: negative binomial (method of moments)
# =============================================================================================

VMR_FLOOR: float = 1.1  # minimum variance/mean (clustering never fully absent)
VMR_CAP: float = 5.0
# Chair decision 13 (QA3-M1): windows longer than 365/8 = 45.6 days.
MAX_BLOCK_SCALE: float = 2.0  # fit_negbin_counts: blocks at least half the window long
MIN_WINDOW_BLOCKS: int = 12  # non-overlapping window-length sums needed to estimate their dispersion


@dataclass(frozen=True)
class CountDist:
    """Integer count = already_observed + NB(mean, var) (Poisson when var <= mean)."""

    mean: float
    var: float
    offset: int = 0  # events already observed inside the resolution window
    vmr_capped: bool = False  # QA3-m3: the measured VMR exceeded the cap, so the tails are too thin

    @property
    def is_poisson(self) -> bool:
        return self.var <= self.mean * (1 + 1e-9)

    def _frozen(self):
        if self.mean <= 0:
            return None
        if self.is_poisson:
            return stats.poisson(self.mean)
        r = self.mean**2 / (self.var - self.mean)
        p = r / (r + self.mean)
        return stats.nbinom(r, p)

    def cdf(self, x: np.ndarray | float) -> np.ndarray:
        x = np.atleast_1d(np.asarray(x, dtype=float))
        k = np.floor(x + 1e-9) - self.offset
        fz = self._frozen()
        if fz is None:
            return (k >= 0).astype(float)
        return np.where(k < 0, 0.0, fz.cdf(np.maximum(k, 0)))

    def pmf(self, k: np.ndarray | int) -> np.ndarray:
        k = np.atleast_1d(np.asarray(k)) - self.offset
        fz = self._frozen()
        if fz is None:
            return (k == 0).astype(float)
        return np.where(k < 0, 0.0, fz.pmf(np.maximum(k, 0)))

    def ppf(self, q: np.ndarray | float) -> np.ndarray:
        fz = self._frozen()
        q = np.atleast_1d(np.asarray(q, dtype=float))
        if fz is None:
            return np.full(q.shape, float(self.offset))
        return fz.ppf(q) + self.offset


def fit_negbin_counts(
    block_counts: np.ndarray,
    *,
    scale: float = 1.0,
    observed_so_far: int = 0,
    rate_override: float | None = None,
) -> CountDist:
    """Method-of-moments NB on historical counts per block.

    block_counts: counts in consecutive non-overlapping blocks, each the length of the REMAINING
      resolution window (scale=1), or unit blocks (e.g. per day) with scale = remaining-window length.
    rate_override: mean per unit block from a shorter recent window (launches: last 90 days), keeping
      the dispersion from the long window.
    mean = scale * m;  VMR = clip(v / m, 1.1, 5.0);  var = mean * VMR   (VMR measured on the blocks)
    r = mean^2 / (var - mean), p = r / (r + mean).
    """
    x = np.asarray(block_counts, dtype=float)
    if x.size < 2:
        raise ValueError("need at least 2 blocks")
    if scale > MAX_BLOCK_SCALE:
        # Chair decision 13 (QA3-M1): the VMR of a short block is NOT the VMR of a much longer sum
        # (clustered counts: 90% coverage fell to 0.36-0.62). Long windows go through
        # fit_negbin_window_sums, which measures dispersion on window-length sums or refuses.
        raise ValueError(
            f"blocks are {scale:.1f}x shorter than the window; use fit_negbin_window_sums (chair decision 13)"
        )
    m = float(np.mean(x)) if rate_override is None else float(rate_override)
    v = float(np.var(x, ddof=1))
    m_hist = float(np.mean(x))
    vmr_raw = v / m_hist if m_hist > 0 else VMR_FLOOR
    vmr = min(VMR_CAP, max(VMR_FLOOR, vmr_raw))
    mean = scale * m
    # The blocks are (about) window-length, so their VMR is the window's VMR (03b 3.2). Unit blocks scaled
    # up to a long window are refused above (chair decision 13).
    return CountDist(mean=mean, var=mean * vmr, offset=int(observed_so_far), vmr_capped=vmr_raw > VMR_CAP)


class InsufficientCountBlocks(ValueError):
    """Fewer than MIN_WINDOW_BLOCKS window-length sums: the class defers to the LLM (chair decision 13)."""


def fit_negbin_window_sums(
    unit_counts: np.ndarray,
    window_units: float,
    *,
    observed_so_far: int = 0,
    rate_per_unit: float | None = None,
    min_blocks: int = MIN_WINDOW_BLOCKS,
) -> CountDist:
    """NB for a count window much longer than the history's unit (day): dispersion from block sums.

    unit_counts: counts per unit (day), oldest first. They are cut into non-overlapping sums of
      round(window_units) units, newest sum ending at the last unit; any leftover oldest units are dropped.
    With fewer than ``min_blocks`` sums, raises InsufficientCountBlocks (the caller defers).
    mean = window_units * (rate_per_unit or the mean unit count); VMR = var/mean of the sums, floored at
    VMR_FLOOR and capped at the full-persistence bound 1 + (VMR_CAP - 1) * window_units, which a VMR
    measured at the window's own length may legitimately approach.
    """
    x = np.asarray(unit_counts, dtype=float)
    if window_units <= 0:
        raise ValueError("window must be positive")
    b = max(1, int(round(window_units)))
    n = x.size // b
    if n < min_blocks:
        raise InsufficientCountBlocks(f"{n} window-length blocks < {min_blocks}")
    sums = x[x.size - n * b :].reshape(n, b).sum(axis=1)
    m_sum = float(np.mean(sums))
    v = float(np.var(sums, ddof=1))
    vmr_raw = v / m_sum if m_sum > 0 else VMR_FLOOR
    cap = 1.0 + (VMR_CAP - 1.0) * b
    vmr = min(cap, max(VMR_FLOOR, vmr_raw))
    per_unit = float(np.mean(x)) if rate_per_unit is None else float(rate_per_unit)
    mean = window_units * per_unit
    return CountDist(mean=mean, var=mean * vmr, offset=int(observed_so_far), vmr_capped=vmr_raw > cap)


# =============================================================================================
# Space weather: empirical window-max (Kp) on a discrete support
# =============================================================================================

SUPPORT_SNAP_TOL: float = 0.01  # QA3-m9
KP_RECENT_SLOTS: int = 81 * 8  # three solar rotations of 3-hour slots
KP_RECENT_WEIGHT: float = 0.3


@dataclass(frozen=True)
class EmpiricalDist:
    """A discrete distribution on sorted support values (Kp thirds, etc.)."""

    support: np.ndarray
    probs: np.ndarray

    def cdf(self, x: np.ndarray | float) -> np.ndarray:
        x = np.atleast_1d(np.asarray(x, dtype=float))
        cum = np.cumsum(self.probs)
        idx = np.searchsorted(self.support, x + 1e-9, side="right") - 1
        return np.where(idx < 0, 0.0, cum[np.clip(idx, 0, None)])

    def ppf(self, q: np.ndarray | float) -> np.ndarray:
        q = np.atleast_1d(np.asarray(q, dtype=float))
        cum = np.cumsum(self.probs)
        return self.support[np.minimum(np.searchsorted(cum, q - 1e-12), self.support.size - 1)]

    def adjusted(self, widen: float = 1.0, shift_steps: int = 0, climatology: EmpiricalDist | None = None):
        """LLM ops for empirical classes: widen = mix toward climatology at weight (widen-1) in [0,1];
        shift = translate up by 0..3 support steps (named event only; never down)."""
        w = min(MAX_WIDEN, max(1.0, widen)) - 1.0
        probs = self.probs.copy()
        if climatology is not None and w > 0:
            probs = (1 - w) * probs + w * np.interp(
                self.support, climatology.support, climatology.probs, left=0, right=0
            )
            probs = probs / probs.sum()
        k = int(min(3, max(0, shift_steps)))
        if k:
            probs = np.concatenate([np.zeros(k), probs[: -k - 1], [probs[-k - 1 :].sum()]])
        return EmpiricalDist(self.support, probs)


def _window_max_probs(values: np.ndarray, L: int, support: np.ndarray) -> np.ndarray:
    win = np.lib.stride_tricks.sliding_window_view(values, L).max(axis=1)
    idx = np.searchsorted(support, win - 1e-9)
    counts = np.bincount(np.clip(idx, 0, support.size - 1), minlength=support.size).astype(float)
    return counts / counts.sum()


def empirical_window_max(
    values: np.ndarray,
    slots_remaining: int,
    *,
    observed_max: float | None = None,
    support: np.ndarray | None = None,
) -> EmpiricalDist:
    """Distribution of max(observed_max, max of the next `slots_remaining` values).

    0.7 x long-history window maxima (all of `values`, spec: 3 years of 3-hour Kp)
    + 0.3 x the last 81 days (three 27-day rotations), so recurrent coronal-hole streams count.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if support is None:
        support = np.round(np.arange(0, 28) / 3.0, 3)  # Kp 0, 0o+, 1-, ..., 9o
    L = max(1, int(slots_remaining))
    if v.size < L + 1:
        raise ValueError("history shorter than the window")
    p = (1 - KP_RECENT_WEIGHT) * _window_max_probs(v, L, support)
    recent = v[-KP_RECENT_SLOTS:]
    p += KP_RECENT_WEIGHT * (
        _window_max_probs(recent, L, support) if recent.size > L else _window_max_probs(v, L, support)
    )
    if observed_max is not None:
        floor_idx = int(np.searchsorted(support, observed_max - 1e-9))
        p = np.concatenate([np.zeros(floor_idx), [p[: floor_idx + 1].sum()], p[floor_idx + 1 :]])[: support.size]
    return EmpiricalDist(support, p / p.sum())


# =============================================================================================
# Small helpers used by the harness and tests
# =============================================================================================


def interval_coverage(lo: np.ndarray, hi: np.ndarray, outcome: np.ndarray) -> float:
    lo, hi, outcome = (np.asarray(a, dtype=float) for a in (lo, hi, outcome))
    return float(np.mean((outcome >= lo) & (outcome <= hi)))


def coverage_passes(cov: float, nominal: float = 0.90, tol: float = 0.03) -> bool:
    """The G2 / unit-test coverage rule: |coverage - nominal| <= tol (0.87..0.93 for 90%)."""
    return abs(cov - nominal) <= tol + 1e-12


def pit_values(dists: list[ChangeDist | CountDist], outcomes: np.ndarray) -> np.ndarray:
    """PIT u = F(outcome); randomized for integer CountDists: u ~ U(F(y-1), F(y))."""
    rng = np.random.default_rng(0)
    out = []
    for d, y in zip(dists, np.asarray(outcomes, dtype=float), strict=True):
        if isinstance(d, CountDist):
            a, b = float(d.cdf(y - 1)[0]), float(d.cdf(y)[0])
            out.append(a + (b - a) * rng.random())
        else:
            out.append(float(d.cdf(y)[0]))
    return np.array(out)
