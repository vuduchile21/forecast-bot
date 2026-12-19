"""QA1-18: the guards a quant forecast must pass before it may be POSTED (override or blend, chair decision 6).

Every class runs in SHADOW until it passes G2 (``routing.mode_for`` defaults to SHADOW), so these guards
change nothing that is published today. They exist so the first class switched to override or blend
cannot post a stale, mis-scaled or out-of-bounds number. Each guard answers "defer" on any doubt: the
LLM ensemble then answers alone, which is the safe side. A SHADOW forecast is still computed and saved
for scoring, with the guard's verdict recorded beside it, so G2 can see how often each guard fires.

- staleness: the series must carry an observation time and the source a freshness limit; a missing
  time, a missing limit or an observation in the future is doubt. (The existing rule then blends data
  up to 2x the limit and defers beyond it.) The event-count sources are counted by a query run now,
  so they carry no observation time by construction.
- units/scale against M3: M3 must have run; any M3 warning or conflict about units, scale, reporting
  multiples, percentage points or basis points defers; a binary threshold more than ``SCALE_BAND``x
  from the last observed level defers (a thousands-vs-units slip); a numeric median failing M3's own
  ``check_numeric_forecast`` defers.
- bounds sanity: finite values, a binary probability in [0, 1], numeric quantiles finite and
  non-decreasing with a non-zero spread, and the median inside [lower - range, upper + range].

Reason codes are words only (chair decision 3: logs carry ids and reasons, never a value).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import timedelta
from itertools import pairwise
from typing import Any

from metaculus_bot.m3.checker import ResolutionSpec, check_numeric_forecast

# Count sources: the model counts events with a query issued at ``now``, so no observation time exists.
LIVE_QUERY_PREFIXES: frozenset[str] = frozenset({"usgs", "launch"})
# An observation stamped this far after the fetch clock is a clock or timestamp-unit error, not fresh data.
FUTURE_TOLERANCE = timedelta(minutes=5)  # QA5 minor: clock skew only, not an hour of "future" data
# A binary threshold this many times above or below the last observed level is read as a units slip.
SCALE_BAND = 20.0
# Classes whose binary threshold is a LEVEL of the series, so its ratio to the last value is meaningful.
LEVEL_CLASSES: frozenset[str] = frozenset(
    {"price_rw", "fx_rw", "equity_rw", "commodity_rw", "yield_rw", "econ_release"}
)
# M3 text that signals a units or scale question the quant model cannot resolve on its own.
_SCALE_WORDS: tuple[str, ...] = (
    "units/scale",
    "reported in units of",
    "convert before forecasting",
    "percentage points",
    "basis points",
    "outside the question range by",
)


def staleness_guard(prefix: str, staleness: timedelta | None, limit: timedelta | None) -> str | None:
    if prefix in LIVE_QUERY_PREFIXES:
        return None
    if limit is None:
        return "guard_no_freshness_limit"
    if staleness is None:
        return "guard_staleness_unknown"
    if staleness < -FUTURE_TOLERANCE:
        return "guard_future_observation"
    return None


def m3_scale_guard(spec: ResolutionSpec | None) -> str | None:
    if spec is None:
        return "guard_m3_unavailable"
    lines = [*spec.warnings, *spec.conflicts]
    if any(word in line.lower() for line in lines for word in _SCALE_WORDS):
        return "guard_m3_scale_warning"
    if spec.reported_scale not in (None, 1.0) or spec.question_unit_scale != 1.0:
        return "guard_m3_reported_scale"
    return None


def threshold_scale_guard(threshold: float | None, last_value: float, *, level_series: bool) -> str | None:
    """A level series' binary threshold must sit within SCALE_BAND x of its last value (same sign)."""
    if not level_series or threshold is None:
        return None
    if not math.isfinite(threshold) or not math.isfinite(last_value):
        return "guard_not_finite"
    if threshold == 0.0 or last_value == 0.0:
        return None  # a zero level (a rate at 0) has no ratio to test; the bounds guard still runs
    ratio = abs(threshold / last_value)  # a sign change (growth crossing zero) is not a units signal
    if not (1.0 / SCALE_BAND <= ratio <= SCALE_BAND):
        return "guard_threshold_scale"
    return None


def binary_bounds_guard(p: Any) -> str | None:
    if not isinstance(p, (int, float)) or not math.isfinite(float(p)):
        return "guard_not_finite"
    if not 0.0 <= float(p) <= 1.0:
        return "guard_probability_out_of_bounds"
    return None


def numeric_bounds_guard(
    quantiles: Mapping[float, float],
    cdf: Sequence[float],
    *,
    lower: float,
    upper: float,
    spec: ResolutionSpec | None,
) -> str | None:
    values = [quantiles[q] for q in sorted(quantiles)]
    if not values or not all(math.isfinite(v) for v in values):
        return "guard_not_finite"
    if any(b < a for a, b in pairwise(values)):
        return "guard_quantiles_not_monotone"
    if values[-1] - values[0] <= 0.0:
        return "guard_degenerate_spread"
    if not cdf or not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in cdf):
        return "guard_cdf_out_of_bounds"
    if any(b < a for a, b in pairwise(cdf)):
        return "guard_cdf_not_monotone"
    median = quantiles.get(0.5)
    if median is None:
        return "guard_no_median"
    span = upper - lower
    if not (lower - span <= median <= upper + span):
        return "guard_median_off_range"
    if spec is not None and check_numeric_forecast(median, spec):
        return "guard_m3_median_check"
    return None


def first_failure(*verdicts: str | None) -> str | None:
    return next((v for v in verdicts if v is not None), None)
