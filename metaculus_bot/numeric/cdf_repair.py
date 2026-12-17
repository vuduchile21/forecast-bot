"""Widen-only repairs of a published CDF, on the grid the server receives (edges-2 items 2-4).

Every function here takes the CDF heights the server would receive (``cdf_size`` points, monotone,
``cdf[0]`` the mass below the lower bound and ``1 - cdf[-1]`` the mass above the upper bound) and
works in GRID units: position ``i / (n - 1)`` along the axis. That is the scoring axis (the server
scores per bin, and a log-scaled question's bins are equal in log space), so "0.12 x width" means 0.12
of the displayed range on every question type.

Two primitives:

* ``stretch_cdf``: the quantile stretch ``Q'(p) = m + k (Q(p) - m)`` around the median ``m`` with
  ``k >= 1``. Every quantile moves away from the median and the mass beyond each open bound can only
  grow, so it never narrows anything. A closed side cannot carry mass beyond its bound, so on a closed
  side the stretched CDF is truncated and renormalized there (the server requires ``cdf[0] == 0`` /
  ``cdf[-1] == 1`` on closed bounds).
* ``mix_uniform``: ``(1 - w) F + w U`` with ``U`` uniform over the displayed range; it raises the
  thinnest in-range bins (a starved outer band) at a cost of ``w`` of every other bin's mass.

``legalize`` re-runs the server's min-step sweep with the endpoints as caps, the same sweep
``out_of_range_floor`` uses after its rescale.
"""

from __future__ import annotations

import math

import numpy as np

from metaculus_bot.numeric.config import grid_step_constraints
from metaculus_bot.numeric.pchip_cdf import enforce_min_steps

# Bisection tolerance on the stretch factor and its iteration cap.
_STRETCH_TOL: float = 1e-4
_STRETCH_ITERATIONS: int = 60
# The logistic IQR is 2 ln 3 times its scale.
LOGISTIC_IQR_PER_SCALE: float = 2.0 * math.log(3.0)


def _grid(n: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, n)


def grid_quantile(cdf: np.ndarray, p: float) -> float | None:
    """The grid position where the CDF crosses ``p``; ``None`` when that quantile lies beyond a bound."""
    if p <= float(cdf[0]) or p >= float(cdf[-1]):
        return None
    x = _grid(cdf.size)
    idx = int(np.searchsorted(cdf, p, side="left"))
    idx = min(max(idx, 1), cdf.size - 1)
    lo_c, hi_c = float(cdf[idx - 1]), float(cdf[idx])
    if hi_c <= lo_c:
        return float(x[idx])
    return float(x[idx - 1] + (p - lo_c) / (hi_c - lo_c) * (x[idx] - x[idx - 1]))


def logistic_equivalent_scale(cdf: np.ndarray) -> float | None:
    """The central spread as a logistic scale in grid units, ``IQR / (2 ln 3)``.

    ``None`` when the 25th or 75th percentile lies beyond a bound: the central half then already spans
    the displayed range or more, which no spread floor needs to widen.
    """
    q25, q75 = grid_quantile(cdf, 0.25), grid_quantile(cdf, 0.75)
    if q25 is None or q75 is None:
        return None
    return (q75 - q25) / LOGISTIC_IQR_PER_SCALE


def stretch_cdf(cdf: np.ndarray, k: float, *, open_lower: bool, open_upper: bool) -> np.ndarray:
    """``F'(x) = F(m + (x - m) / k)`` around the grid median ``m``; closed sides truncated and renormalized.

    ``k <= 1`` and a median beyond a bound hand back a copy of the input: there is nothing to widen
    around. The evaluation points stay inside the grid (``m`` is inside and ``k >= 1``), so the
    original CDF is only ever interpolated, never extrapolated.
    """
    m = grid_quantile(cdf, 0.5)
    if k <= 1.0 or m is None:
        return cdf.copy()
    x = _grid(cdf.size)
    stretched = np.interp(m + (x - m) / k, x, cdf)
    low = 0.0 if open_lower else float(stretched[0])
    high = 1.0 if open_upper else float(stretched[-1])
    if high - low <= 0.0:
        return cdf.copy()
    out = (stretched - low) / (high - low)
    if not open_lower:
        out[0] = 0.0
    if not open_upper:
        out[-1] = 1.0
    return out


def widen_to_scale(
    cdf: np.ndarray, target_scale: float, *, open_lower: bool, open_upper: bool, k_max: float
) -> tuple[np.ndarray, float]:
    """The smallest stretch (``k`` in ``[1, k_max]``) whose logistic-equivalent scale reaches ``target_scale``.

    Returns the input (``k = 1``) when the scale is already at or above the target, or unmeasurable
    (central half beyond a bound). If even ``k_max`` falls short, ``k_max`` is applied.
    """
    current = logistic_equivalent_scale(cdf)
    if current is None or current >= target_scale:
        return cdf, 1.0

    def reaches(k: float) -> bool:
        scale = logistic_equivalent_scale(stretch_cdf(cdf, k, open_lower=open_lower, open_upper=open_upper))
        return scale is None or scale >= target_scale

    if not reaches(k_max):
        return stretch_cdf(cdf, k_max, open_lower=open_lower, open_upper=open_upper), k_max
    lo, hi = 1.0, k_max
    for _ in range(_STRETCH_ITERATIONS):
        if hi - lo <= _STRETCH_TOL:
            break
        mid = 0.5 * (lo + hi)
        if reaches(mid):
            hi = mid
        else:
            lo = mid
    return stretch_cdf(cdf, hi, open_lower=open_lower, open_upper=open_upper), hi


def mix_uniform(cdf: np.ndarray, w: float) -> np.ndarray:
    """``(1 - w) F + w U``, ``U`` uniform over the displayed range: the endpoints keep ``(1 - w)`` of their mass."""
    if w <= 0.0:
        return cdf.copy()
    return (1.0 - w) * cdf + w * _grid(cdf.size)


def legalize(cdf: np.ndarray, *, open_lower: bool, open_upper: bool) -> np.ndarray:
    """Pin closed endpoints and re-run the server's min-step sweep with the endpoints as caps."""
    out = np.clip(np.maximum.accumulate(cdf.astype(float)), 0.0, 1.0)
    if not open_lower:
        out[0] = 0.0
    if not open_upper:
        out[-1] = 1.0
    min_step, _ = grid_step_constraints(out.size)
    return enforce_min_steps(out, min_step, upper_cap=float(out[-1]), lower_cap=float(out[0]))


__all__ = [
    "LOGISTIC_IQR_PER_SCALE",
    "grid_quantile",
    "legalize",
    "logistic_equivalent_scale",
    "mix_uniform",
    "stretch_cdf",
    "widen_to_scale",
]
