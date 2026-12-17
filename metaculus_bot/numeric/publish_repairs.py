"""Every repair the published numeric aggregate receives, in order, with one rebuild (edges-2).

Applied at ``forecaster._aggregate_predictions`` (the one seam every aggregation path returns through)
and by the offline backtest ensemble, so a replay publishes what production would. Each step is
widen-only: it may move mass outward or into a starved band, never pull it in.

1. The platform's out-of-range tail floor (``out_of_range_floor``): 2% beyond each open bound on
   Metaculus, 5% on Mantic. Unchanged.
2. The single-projection backstop (``single_projection``): a stretch around the median when at least
   half the members say their median rests on one projection.
3. The seasonal width and tail floors (``seasonal_floor``), on seasonal-tournament questions only.
4. The tail-consistency repair (``tail_consistency``): a starved band of terminal bins on an open side is
   lifted by a small uniform mix; the tail floors of steps 1 and 3 are then re-applied, since the mix scales
   the mass beyond each bound by ``1 - w``.

The marker fields keep ``out_of_range_floor``'s meaning: ``raw`` is the aggregate as combined, ``floor``
the level step 1 raised a tail to (``0.0`` when it moved none), ``published`` the tails after every
step. ``actions`` names the steps that moved something; it is value-free, so it may reach the public
log (chair decision 3) through the ``NUMERIC_REPAIR`` line.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from forecasting_tools import MetaculusQuestion, NumericDistribution

from metaculus_bot.numeric.cdf_repair import legalize, stretch_cdf
from metaculus_bot.numeric.out_of_range_floor import (
    floor_out_of_range_tails,
    rebuild_with_cdf,
    tail_floor_for_platform,
)
from metaculus_bot.numeric.seasonal_floor import (
    PROFILE_SEASONAL,
    SeasonalFloorParams,
    apply_seasonal_floors,
    is_growing_count,
    numeric_floor_profile,
    seasonal_floor_enabled,
)
from metaculus_bot.numeric.single_projection import SingleProjectionVerdict, single_projection_stretch
from metaculus_bot.numeric.tail_consistency import (
    MODE_ALL,
    MODE_SEASONAL,
    repair_tail_consistency,
    tail_consistency_mode,
)

ACTION_PLATFORM_FLOOR = "platform_floor"
ACTION_SINGLE_PROJECTION = "single_projection"


@dataclass(frozen=True)
class NumericRepairOutcome:
    """The distribution to publish, the marker's tail fields and the names of the repairs that moved it."""

    distribution: NumericDistribution
    cdf_size: int
    raw: tuple[float, float]
    published: tuple[float, float]
    floor: float
    actions: tuple[str, ...]


def _tails(cdf: np.ndarray) -> tuple[float, float]:
    return float(cdf[0]), 1.0 - float(cdf[-1])


def repair_cdf(
    cdf: np.ndarray,
    question: MetaculusQuestion,
    *,
    open_lower: bool,
    open_upper: bool,
    single_projection: SingleProjectionVerdict | None = None,
) -> tuple[np.ndarray, float, tuple[str, ...]]:
    """The repaired heights, the platform floor level applied and the action names; pure on ``cdf``."""
    actions: list[str] = []
    floored = floor_out_of_range_tails(
        cdf, open_lower=open_lower, open_upper=open_upper, floor=tail_floor_for_platform(question)
    )
    out = floored.cdf
    if floored.floor > 0.0:
        actions.append(ACTION_PLATFORM_FLOOR)

    if single_projection is not None and single_projection.widen:
        k = single_projection_stretch()
        if k > 1.0:
            stretched = stretch_cdf(out, k, open_lower=open_lower, open_upper=open_upper)
            if not np.allclose(stretched, out):
                out = legalize(stretched, open_lower=open_lower, open_upper=open_upper)
                actions.append(ACTION_SINGLE_PROJECTION)

    seasonal = numeric_floor_profile(question) == PROFILE_SEASONAL
    growing = is_growing_count(getattr(question, "question_text", None))
    if seasonal and seasonal_floor_enabled():
        out, seasonal_actions = apply_seasonal_floors(
            out, open_lower=open_lower, open_upper=open_upper, growing=growing
        )
        actions.extend(seasonal_actions)

    mode = tail_consistency_mode()
    if mode == MODE_ALL or (mode == MODE_SEASONAL and seasonal):
        mixed, _, consistency_actions = repair_tail_consistency(out, open_lower=open_lower, open_upper=open_upper)
        if consistency_actions:
            out = _refloor(
                mixed, question, open_lower=open_lower, open_upper=open_upper, seasonal=seasonal, growing=growing
            )
            actions.extend(consistency_actions)
    return out, floored.floor, tuple(actions)


def _refloor(
    cdf: np.ndarray, question: MetaculusQuestion, *, open_lower: bool, open_upper: bool, seasonal: bool, growing: bool
) -> np.ndarray:
    """Re-apply the tail floors (platform, then seasonal tails) after a mix scaled the tails by ``1 - w``."""
    out = floor_out_of_range_tails(
        cdf, open_lower=open_lower, open_upper=open_upper, floor=tail_floor_for_platform(question)
    ).cdf
    if seasonal and seasonal_floor_enabled():
        params = replace(SeasonalFloorParams(), spread=0.0)
        out, _ = apply_seasonal_floors(
            out, open_lower=open_lower, open_upper=open_upper, growing=growing, params=params
        )
    return legalize(out, open_lower=open_lower, open_upper=open_upper)


def repair_published_numeric(
    aggregated: NumericDistribution,
    question: MetaculusQuestion,
    *,
    single_projection: SingleProjectionVerdict | None = None,
) -> NumericRepairOutcome:
    """Apply every publish-time repair to ``aggregated``; the input object itself when none moved anything."""
    heights = aggregated.get_cdf()
    cdf = np.fromiter((point.percentile for point in heights), dtype=float, count=len(heights))
    raw = _tails(cdf)
    repaired, floor, actions = repair_cdf(
        cdf,
        question,
        open_lower=aggregated.open_lower_bound,
        open_upper=aggregated.open_upper_bound,
        single_projection=single_projection,
    )
    if not actions:
        return NumericRepairOutcome(
            distribution=aggregated, cdf_size=cdf.size, raw=raw, published=raw, floor=0.0, actions=()
        )
    return NumericRepairOutcome(
        distribution=rebuild_with_cdf(aggregated, question, repaired),
        cdf_size=cdf.size,
        raw=raw,
        published=_tails(repaired),
        floor=floor,
        actions=actions,
    )


def format_numeric_repair_marker(question_id: int | None, actions: tuple[str, ...]) -> str:
    """``NUMERIC_REPAIR: question=<id> actions=<a,b>``: ids and step names only (chair decision 3)."""
    return f"NUMERIC_REPAIR: question={question_id} actions={','.join(actions) or 'none'}"


__all__ = [
    "ACTION_PLATFORM_FLOOR",
    "ACTION_SINGLE_PROJECTION",
    "NumericRepairOutcome",
    "format_numeric_repair_marker",
    "repair_cdf",
    "repair_published_numeric",
]
