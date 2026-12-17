"""Tail-consistency repair before publish (edges-2 item 4, backlog task-18).

``performance_analysis.outer_tail`` found that 16% of measurable open-bound sides in the archive (68 of 417,
49 questions) published a STARVED outer band: the terminal in-range bins sit at the server's per-bin minimum
step, so every resolution there scores the same floor (about -219 on any grid; q44182 and q45218). It only
reported. This repair runs at publish time on the aggregate, with the declaration-free trigger that module's
comment describes (the terminal run of bins at the min step), so it needs no member plumbing:

* on each OPEN side, count the terminal bins whose mass is below ``TAIL_CONSISTENCY_STARVED_MULTIPLE`` x the
  min step; a run of at least ``TAIL_CONSISTENCY_MIN_BAND_BINS`` is a starved band;
* lift it by the smallest uniform mix ``w`` that raises every band bin to ``TAIL_CONSISTENCY_TARGET_MULTIPLE``
  x the min step. The min step is ``0.01 / bins`` and a uniform bin ``1 / bins``, so ``w`` is at most
  ``0.01 x TAIL_CONSISTENCY_TARGET_MULTIPLE`` (3%) on any grid: the repair is bounded by construction. The mass beyond the bound is the floors' job (the
  platform floor and, on seasonal questions, the seasonal tail floors, which run first); this makes the
  in-range tail consistent with it, so there is no cliff between the two.

Widen-only in the sense that matters: band bins only gain mass and no tail beyond a bound shrinks below the
floor already applied (the mix scales the endpoints by ``1 - w``, so the floors run again after it).

Where: ``TAIL_CONSISTENCY_REPAIR`` = ``seasonal`` (default: seasonal-tournament questions, where the replay
measured it), ``all`` (every Metaculus question), or ``off``.
"""

from __future__ import annotations

import os

import numpy as np

from metaculus_bot.numeric.cdf_repair import mix_uniform
from metaculus_bot.numeric.config import (
    TAIL_CONSISTENCY_MIN_BAND_BINS,
    TAIL_CONSISTENCY_STARVED_MULTIPLE,
    TAIL_CONSISTENCY_TARGET_MULTIPLE,
    grid_step_constraints,
)

TAIL_CONSISTENCY_ENV = "TAIL_CONSISTENCY_REPAIR"
MODE_OFF = "off"
MODE_SEASONAL = "seasonal"
MODE_ALL = "all"
_MODES = frozenset({MODE_OFF, MODE_SEASONAL, MODE_ALL})

ACTION_TAIL_CONSISTENCY_LOWER = "tail_consistency_lower"
ACTION_TAIL_CONSISTENCY_UPPER = "tail_consistency_upper"


def tail_consistency_mode() -> str:
    raw = os.getenv(TAIL_CONSISTENCY_ENV, "").strip().lower()
    return raw if raw in _MODES else MODE_SEASONAL


def starved_band(cdf: np.ndarray, *, upper: bool) -> int:
    """How many terminal in-range bins on one side carry less than the starved multiple of the min step."""
    min_step, _ = grid_step_constraints(cdf.size)
    pmf = np.diff(cdf)
    if upper:
        pmf = pmf[::-1]
    threshold = TAIL_CONSISTENCY_STARVED_MULTIPLE * min_step
    starved = pmf < threshold
    return int(np.argmin(starved)) if not starved.all() else int(pmf.size)


def _required_mix(cdf: np.ndarray, band: int, *, upper: bool) -> float:
    """The smallest ``w`` lifting each of the ``band`` terminal bins to the target multiple under a uniform mix."""
    min_step, _ = grid_step_constraints(cdf.size)
    pmf = np.diff(cdf)
    bins = pmf[::-1][:band] if upper else pmf[:band]
    uniform_bin = 1.0 / pmf.size
    target = TAIL_CONSISTENCY_TARGET_MULTIPLE * min_step
    need = (target - bins) / (uniform_bin - bins)
    return float(np.clip(need.max(), 0.0, 1.0))


def repair_tail_consistency(
    cdf: np.ndarray, *, open_lower: bool, open_upper: bool
) -> tuple[np.ndarray, float, tuple[str, ...]]:
    """Lift starved open-side bands by one uniform mix; returns the heights, the mix weight and the sides moved.

    The caller re-applies the tail floors after the mix.
    """
    sides: list[tuple[str, bool]] = []
    if open_lower:
        sides.append((ACTION_TAIL_CONSISTENCY_LOWER, False))
    if open_upper:
        sides.append((ACTION_TAIL_CONSISTENCY_UPPER, True))
    w = 0.0
    actions: list[str] = []
    for action, upper in sides:
        band = starved_band(cdf, upper=upper)
        if band < TAIL_CONSISTENCY_MIN_BAND_BINS:
            continue
        need = _required_mix(cdf, band, upper=upper)
        if need > 0.0:
            w = max(w, need)
            actions.append(action)
    if not actions:
        return cdf, 0.0, ()
    out = mix_uniform(cdf, w)
    if not open_lower:
        out[0] = 0.0
    if not open_upper:
        out[-1] = 1.0
    return out, w, tuple(actions)


__all__ = [
    "ACTION_TAIL_CONSISTENCY_LOWER",
    "ACTION_TAIL_CONSISTENCY_UPPER",
    "MODE_ALL",
    "MODE_OFF",
    "MODE_SEASONAL",
    "TAIL_CONSISTENCY_ENV",
    "repair_tail_consistency",
    "starved_band",
    "tail_consistency_mode",
]
