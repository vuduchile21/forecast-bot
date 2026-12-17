"""Linear pool of the quant forecast with the LLM ensemble (03a 5.2): ``w * quant + (1 - w) * llm``.

A linear pool can only widen relative to the sharper input, which is the plan's "the LLM may widen
or shift, never narrow" rule. Quantiles are never blended (that can narrow).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from forecasting_tools import NumericDistribution, NumericQuestion

from metaculus_bot.numeric.grid_distribution import distribution_from_grid_cdf
from metaculus_bot.quant.core import legalize_cdf


def blend_binary(p_quant: float, llm_values: Sequence[float], w: float) -> float:
    p_llm = float(np.mean([float(v) for v in llm_values]))
    return w * float(p_quant) + (1.0 - w) * p_llm


def _grid(dist: NumericDistribution) -> np.ndarray:
    return np.array([float(p.percentile) for p in dist.get_cdf()])


def blend_numeric(
    question: NumericQuestion, quant: NumericDistribution, llm_values: Sequence[NumericDistribution], w: float
) -> NumericDistribution:
    """Pointwise pool on the shared grid; the LLM side is the MEAN of its members (nostream's pool)."""
    cdf_q = _grid(quant)
    cdf_llm = np.mean([_grid(d) for d in llm_values], axis=0)
    pooled = w * cdf_q + (1.0 - w) * cdf_llm
    legal = legalize_cdf(
        pooled,
        open_lower=bool(question.open_lower_bound),
        open_upper=bool(question.open_upper_bound),
        tail_floor=0.0,
    )
    return distribution_from_grid_cdf(question, legal)
