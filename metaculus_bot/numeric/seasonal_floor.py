"""Per-tournament numeric width and tail floors (edges-2 item 3, 17_seasonal_plan_locked "Build" 3).

The seasonal FutureEval tournaments resolve far more numeric questions outside the displayed range
than MiniBench does (fall 22%, summer 10%, MiniBench 2%), and the bot-aggregate's error there is
wider: the best logistic scale around the bot-CP median was .168 x width on fall and .114 on summer,
against 0.07-0.083 on MiniBench. The summer-fit scale beat MiniBench's 0.075 on fall by +0.377
nats/q [+0.105, +0.670]. So on a SEASONAL question the published aggregate gets, as repairs before
publish that only ever widen:

* a central-spread floor: the logistic-equivalent scale (``IQR / 2 ln 3``, grid units) is raised to
  ``SEASONAL_SPREAD_FLOOR`` by the smallest quantile stretch around the median that reaches it;
* tail floors beyond the open bounds, upper-skewed when both are open (the one open side takes the
  total otherwise);
* a growing-count floor: a cumulative or still-growing count (outbreak totals, cumulative cases, box
  office) carries at least ``SEASONAL_GROWING_UPPER_TAIL_FLOOR`` above an open upper bound.

The LEVELS are the replay-tuned ones in ``numeric/config.py``, not the plan's 0.12 / 8% / 15%: on top of
the 2% platform floor every Metaculus publish already carries, the plan's levels failed the plan's ship
rule, and the tuned set passed it out of sample (numbers beside the constants).

MINIBENCH gets nothing here (its existing 2% floor stays the only one, and our own PIT recalibration
decides the rest); porting this floor there would cost heavily. Any other tournament, Mantic and the
date axis get nothing either. The tournament comes from the post's tournament slugs (or its default
project id); ``NUMERIC_FLOOR_PROFILE`` (seasonal | minibench | none) overrides the detection for a run.

``SEASONAL_NUMERIC_FLOOR_ENABLED`` (default on) switches the whole floor; the validation replay that
decided that default is ``scripts/seasonal_floor_replay.py`` (free, offline); numbers in 18_edges2_build_report.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from forecasting_tools import MetaculusClient
from forecasting_tools.data_models.questions import DateQuestion, MetaculusQuestion

from metaculus_bot.constants import (
    MINIBENCH_SLUG_ENV,
    PLATFORM_MANTIC,
    TOURNAMENT_ID,
    TOURNAMENT_SLUG_ENV,
    env_flag_enabled,
)
from metaculus_bot.numeric.cdf_repair import legalize, widen_to_scale
from metaculus_bot.numeric.config import (
    SEASONAL_GROWING_UPPER_TAIL_FLOOR,
    SEASONAL_LOWER_TAIL_FLOOR,
    SEASONAL_SINGLE_OPEN_TAIL_FLOOR,
    SEASONAL_SPREAD_FLOOR,
    SEASONAL_STRETCH_K_MAX,
    SEASONAL_UPPER_TAIL_FLOOR,
)
from metaculus_bot.numeric.out_of_range_floor import floor_out_of_range_tails
from metaculus_bot.question_platform import question_platform

logger = logging.getLogger(__name__)

SEASONAL_FLOOR_ENABLED_ENV = "SEASONAL_NUMERIC_FLOOR_ENABLED"
NUMERIC_FLOOR_PROFILE_ENV = "NUMERIC_FLOOR_PROFILE"

PROFILE_SEASONAL = "seasonal"
PROFILE_MINIBENCH = "minibench"
PROFILE_NONE = "none"
_PROFILES = frozenset({PROFILE_SEASONAL, PROFILE_MINIBENCH, PROFILE_NONE})

ACTION_SEASONAL_SPREAD = "seasonal_spread"
ACTION_SEASONAL_LOWER_TAIL = "seasonal_lower_tail"
ACTION_SEASONAL_UPPER_TAIL = "seasonal_upper_tail"

# The seasonal FutureEval / AI-benchmark tournament slugs across seasons (summer-futureeval-2026,
# fall-futureeval-2026, spring-futureeval-2027, and the older aib-* / ai-benchmarking-* names).
_SEASONAL_SLUG_RE = re.compile(r"futureeval|(?:^|-)aib(?:-|$)|ai-benchmark|bot-tournament", re.I)
_MINIBENCH_SLUG_RE = re.compile(r"minibench", re.I)

_GROWING_RE = re.compile(
    r"\b(?:cumulative|outbreak|box[- ]office|gross(?:es|ed)?\b|"
    r"(?:total|reported|confirmed|recorded)\s+(?:\w+\s+){0,3}?(?:cases|deaths|hospitali[sz]ations|infections)|"
    r"how many\s+(?:\w+\s+){0,4}?(?:cases|deaths|hospitali[sz]ations|infections))",
    re.I,
)


@dataclass(frozen=True)
class SeasonalFloorParams:
    """The seasonal floor's levels; the module constants by default, a fitted set in the validation replay."""

    spread: float = SEASONAL_SPREAD_FLOOR
    lower_tail: float = SEASONAL_LOWER_TAIL_FLOOR
    upper_tail: float = SEASONAL_UPPER_TAIL_FLOOR
    single_open_tail: float = SEASONAL_SINGLE_OPEN_TAIL_FLOOR
    growing_upper_tail: float = SEASONAL_GROWING_UPPER_TAIL_FLOOR
    k_max: float = SEASONAL_STRETCH_K_MAX

    def tail_floors(self, *, open_lower: bool, open_upper: bool, growing: bool) -> tuple[float, float]:
        """``(below the lower bound, above the upper bound)`` floors; ``0.0`` on a closed side."""
        if open_lower and open_upper:
            low, high = self.lower_tail, self.upper_tail
        else:
            low = self.single_open_tail if open_lower else 0.0
            high = self.single_open_tail if open_upper else 0.0
        if growing and open_upper:
            high = max(high, self.growing_upper_tail)
        return low, high


def _slugs(question: MetaculusQuestion) -> list[str]:
    raw = getattr(question, "tournament_slugs", None)
    slugs = [str(s) for s in raw] if isinstance(raw, (list, tuple)) else []
    project = getattr(question, "default_project_id", None)
    if isinstance(project, (int, str)):
        slugs.append(str(project))
    return slugs


def _configured(env_name: str, default: str | None) -> str | None:
    value = os.getenv(env_name, "").strip()
    return value or default


def classify_tournament(slugs: Iterable[str]) -> str:
    """``seasonal`` / ``minibench`` / ``none`` from a post's tournament slugs (or project ids).

    MiniBench wins a tie: a MiniBench post listed under a seasonal umbrella must never get the seasonal
    floor (the plan's one hard "do not"). The configured slugs (``METACULUS_TOURNAMENT_SLUG``,
    ``METACULUS_MINIBENCH_SLUG``) are matched exactly, so a renamed season still classifies.
    """
    names = [s.strip().lower() for s in slugs if s and s.strip()]
    minibench = {
        s.lower() for s in (_configured(MINIBENCH_SLUG_ENV, None), str(MetaculusClient.CURRENT_MINIBENCH_ID)) if s
    }
    seasonal = {s.lower() for s in (_configured(TOURNAMENT_SLUG_ENV, None), TOURNAMENT_ID) if s}
    if any(n in minibench or _MINIBENCH_SLUG_RE.search(n) for n in names):
        return PROFILE_MINIBENCH
    if any(n in seasonal or _SEASONAL_SLUG_RE.search(n) for n in names):
        return PROFILE_SEASONAL
    return PROFILE_NONE


# Final-QA fix 7: the run mode decides the profile; the slug regex is a cross-check only. Set once by the CLI.
_MODE_PROFILES: dict[str, str] = {"tournament": PROFILE_SEASONAL, "minibench": PROFILE_MINIBENCH}
_RUN_MODE: dict[str, str] = {}  # {"profile": ...} once bound; empty = unbound (tests, backtests)
_mismatch_logged: set[object] = set()


def set_run_mode(run_mode: str | None) -> None:
    """Bind the floor profile to the CLI's ``--mode``: tournament -> seasonal, minibench -> minibench, else none."""
    _RUN_MODE.clear()
    if run_mode is not None:
        _RUN_MODE["profile"] = _MODE_PROFILES.get(run_mode, PROFILE_NONE)
    _mismatch_logged.clear()


def numeric_floor_profile(question: MetaculusQuestion) -> str:
    """The floor profile for ``question``: the override, else the run mode, else its tournament slugs.

    ``none`` on Mantic and dates. With a run mode bound, the slugs only cross-check it: a disagreement is logged
    once per question (``FLOOR_PROFILE_MISMATCH``) and the mode wins, except that a post the slugs place in
    MiniBench never gets the seasonal floor (the plan's one hard "do not", which fails safe to no floor).
    """
    if question_platform(question) == PLATFORM_MANTIC or isinstance(question, DateQuestion):
        return PROFILE_NONE
    override = os.getenv(NUMERIC_FLOOR_PROFILE_ENV, "").strip().lower()
    if override in _PROFILES:
        return override
    by_slug = classify_tournament(_slugs(question))
    mode_profile = _RUN_MODE.get("profile")
    if mode_profile is None:
        return by_slug
    if by_slug != mode_profile:
        key: object = getattr(question, "id_of_question", None) or id(question)
        if key not in _mismatch_logged:
            _mismatch_logged.add(key)
            logger.warning(
                "FLOOR_PROFILE_MISMATCH: question=%s mode_profile=%s slug_profile=%s",
                getattr(question, "id_of_question", None),
                mode_profile,
                by_slug,
            )
        if mode_profile == PROFILE_SEASONAL and by_slug == PROFILE_MINIBENCH:
            return PROFILE_MINIBENCH
    return mode_profile


def is_growing_count(text: object) -> bool:
    """A cumulative or still-growing count: outbreak totals, cumulative cases, box office."""
    return isinstance(text, str) and bool(_GROWING_RE.search(text))


def apply_seasonal_floors(
    cdf: np.ndarray,
    *,
    open_lower: bool,
    open_upper: bool,
    growing: bool,
    params: SeasonalFloorParams | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """The spread floor, then the tail floors; widen-only. Returns the heights and the steps that moved."""
    p = params or SeasonalFloorParams()
    actions: list[str] = []
    out = cdf
    stretched, k = widen_to_scale(out, p.spread, open_lower=open_lower, open_upper=open_upper, k_max=p.k_max)
    if k > 1.0:
        out = legalize(stretched, open_lower=open_lower, open_upper=open_upper)
        actions.append(ACTION_SEASONAL_SPREAD)
    low_floor, high_floor = p.tail_floors(open_lower=open_lower, open_upper=open_upper, growing=growing)
    if open_lower and low_floor > 0.0:
        lifted = floor_out_of_range_tails(out, open_lower=True, open_upper=False, floor=low_floor)
        if lifted.floor > 0.0:
            out = lifted.cdf
            actions.append(ACTION_SEASONAL_LOWER_TAIL)
    if open_upper and high_floor > 0.0:
        lifted = floor_out_of_range_tails(out, open_lower=False, open_upper=True, floor=high_floor)
        if lifted.floor > 0.0:
            out = lifted.cdf
            actions.append(ACTION_SEASONAL_UPPER_TAIL)
    return out, tuple(actions)


def seasonal_floor_enabled() -> bool:
    return env_flag_enabled(SEASONAL_FLOOR_ENABLED_ENV, default=True)


__all__ = [
    "ACTION_SEASONAL_LOWER_TAIL",
    "ACTION_SEASONAL_SPREAD",
    "ACTION_SEASONAL_UPPER_TAIL",
    "NUMERIC_FLOOR_PROFILE_ENV",
    "PROFILE_MINIBENCH",
    "PROFILE_NONE",
    "PROFILE_SEASONAL",
    "SEASONAL_FLOOR_ENABLED_ENV",
    "SeasonalFloorParams",
    "apply_seasonal_floors",
    "classify_tournament",
    "is_growing_count",
    "numeric_floor_profile",
    "seasonal_floor_enabled",
    "set_run_mode",
]
