"""Single-projection rule, deterministic half (edges-2 item 2, 17_seasonal_plan_locked "Build" 2).

Receipt: Lake Mead elevation (46573), -220 baseline. Two of three members put the outcome above their
p99 because the median rested on one USBR projection with no allowance for that projection's miss rate.

The prompt half (``prompts._SINGLE_PROJECTION_RULE``) asks each member to widen to the projection's
historical error and to write "Single-projection: <source> - widened". This module reads that line
back out of the members' rationales and decides two things at the publish seam:

* a backstop widening: when at least half the members say their median rests on one projection, the
  published aggregate is stretched by ``SINGLE_PROJECTION_STRETCH`` around its median (widen-only,
  ``numeric.cdf_repair.stretch_cdf``). Members under-widen even when told to, and the aggregate of
  several members that share one source is as narrow as that source;
* a comment note naming the source(s), so the comment says the distribution was widened and why.

``SINGLE_PROJECTION_STRETCH`` (env, default 1.25; ``1`` disables the backstop, the note stays).
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from dataclasses import dataclass

SINGLE_PROJECTION_STRETCH_ENV = "SINGLE_PROJECTION_STRETCH"
SINGLE_PROJECTION_STRETCH_DEFAULT = 1.25
# A stretch beyond this is a configuration error, not a widening: clamp rather than publish it.
SINGLE_PROJECTION_STRETCH_MAX = 3.0

_LINE_RE = re.compile(r"^[\s>*\-•]*single[- ]projection\s*:\s*(?P<body>.+?)\s*$", re.I | re.M)
# "Single-projection: none" / "no" / "n/a" is a member saying the rule does not apply.
_NEGATIVE_RE = re.compile(r"^(?:none|no|n/?a|not applicable|-)\b", re.I)
_TRAILER_RE = re.compile(r"\s*[-\u2013\u2014:]+\s*widened\b.*$", re.I)


@dataclass(frozen=True)
class SingleProjectionVerdict:
    """How many members flagged a single-projection median, and the sources they named."""

    n_flagged: int
    n_members: int
    sources: tuple[str, ...]

    @property
    def widen(self) -> bool:
        """At least half the members (and at least one) rest their median on one projection."""
        return self.n_flagged > 0 and 2 * self.n_flagged >= self.n_members

    def comment_note(self) -> str:
        """The comment line; ``""`` when no member flagged it."""
        if self.n_flagged == 0:
            return ""
        named = "; ".join(self.sources) if self.sources else "unnamed source"
        action = "the published distribution was widened" if self.widen else "flagged members widened their own"
        return (
            f"Single-projection note: {self.n_flagged} of {self.n_members} forecasters rest their median on one "
            f"projection or source ({named}); {action} toward that source's historical error."
        )


def single_projection_source(reasoning: str) -> str | None:
    """The source a member named on its "Single-projection:" line; ``None`` when it wrote none or "none"."""
    for m in _LINE_RE.finditer(reasoning or ""):
        body = m.group("body").strip()
        if _NEGATIVE_RE.match(body):
            continue
        source = _TRAILER_RE.sub("", body).strip(" .;:")
        return source or "unnamed source"
    return None


def assess_single_projection(reasonings: Iterable[str]) -> SingleProjectionVerdict:
    """Count the members whose rationale carries a positive "Single-projection:" line."""
    texts = list(reasonings)
    sources: list[str] = []
    n_flagged = 0
    for text in texts:
        source = single_projection_source(text)
        if source is None:
            continue
        n_flagged += 1
        if source not in sources:
            sources.append(source)
    return SingleProjectionVerdict(n_flagged=n_flagged, n_members=len(texts), sources=tuple(sources))


def single_projection_stretch() -> float:
    """The backstop stretch factor from the environment, clamped to ``[1, SINGLE_PROJECTION_STRETCH_MAX]``."""
    raw = os.getenv(SINGLE_PROJECTION_STRETCH_ENV, "").strip()
    try:
        value = float(raw) if raw else SINGLE_PROJECTION_STRETCH_DEFAULT
    except ValueError:
        value = SINGLE_PROJECTION_STRETCH_DEFAULT
    return min(max(value, 1.0), SINGLE_PROJECTION_STRETCH_MAX)


__all__ = [
    "SINGLE_PROJECTION_STRETCH_ENV",
    "SingleProjectionVerdict",
    "assess_single_projection",
    "single_projection_source",
    "single_projection_stretch",
]
