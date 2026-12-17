"""Wrap a finished grid CDF (the exact ``continuous_cdf`` to post) as a forecasting-tools distribution.

Used by every path that computes the CDF itself rather than through the percentile -> PCHIP
pipeline: the M2 quant forecaster, the final pre-publish repair and the floor prior. The CDF goes
out byte-for-byte through ``create_pchip_numeric_distribution``'s ``get_cdf`` override; the declared
percentiles (read back off the grid at ``STANDARD_PERCENTILES``) only feed the comment and
diagnostics.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from forecasting_tools import NumericDistribution, NumericQuestion, Percentile

from metaculus_bot.numeric.config import STANDARD_PERCENTILES
from metaculus_bot.numeric.pchip_cdf import build_cdf_value_grid
from metaculus_bot.numeric.pchip_processing import create_pchip_numeric_distribution
from metaculus_bot.numeric.validation import resolve_zero_point


def grid_values(question: NumericQuestion, cdf_size: int | None = None) -> np.ndarray:
    size = cdf_size if cdf_size is not None else int(question.cdf_size)
    return build_cdf_value_grid(
        float(question.lower_bound), float(question.upper_bound), resolve_zero_point(question), size
    )


def percentiles_from_grid_cdf(question: NumericQuestion, cdf: Sequence[float] | np.ndarray) -> list[Percentile]:
    """The value at each standard percentile, by linear interpolation along the grid (monotone input)."""
    heights = np.asarray(cdf, dtype=float)
    values = grid_values(question, heights.size)
    # strictly increasing x for np.interp: a legal CDF already is; tiny jitter guards a flat run
    xs = heights + np.arange(heights.size) * 1e-15
    out: list[Percentile] = []
    for p in STANDARD_PERCENTILES:
        value = float(np.interp(p, xs, values))
        out.append(Percentile(percentile=p, value=value))
    return out


def distribution_from_grid_cdf(question: NumericQuestion, cdf: Sequence[float] | np.ndarray) -> NumericDistribution:
    heights = [float(v) for v in cdf]
    return create_pchip_numeric_distribution(
        heights, percentiles_from_grid_cdf(question, heights), question, resolve_zero_point(question)
    )


def median_from_grid_cdf(question: NumericQuestion, cdf: Sequence[float] | np.ndarray) -> float | None:
    """The 0.5 crossing on the grid, or None when more than half the mass sits beyond a bound."""
    heights = np.asarray(cdf, dtype=float)
    if heights.size == 0 or heights[0] > 0.5 or heights[-1] < 0.5:
        return None
    values = grid_values(question, heights.size)
    xs = heights + np.arange(heights.size) * 1e-15
    return float(np.interp(0.5, xs, values))
