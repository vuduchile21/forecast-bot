"""The leak guard: no data point available at or after the cutoff ever reaches a model.

Every observation carries two times:
  * ``t``             the time the value describes (the day, the slot start, the event time)
  * ``available_at``  the earliest time the value could have been read from the source
                      (a daily candle's close, a Treasury date's next midnight, a Kp slot's end, ...)

``LeakGuard.admit`` refuses an observation when EITHER time is at or after the cutoff
(``as_of`` = the question's open time). In the default mode refused points are dropped and
counted; in strict mode the first one raises ``LeakError``. ``assert_clean`` is a second,
independent check that the fetch layer runs on whatever it hands to a model, so a broken
``admit`` is still caught.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


class LeakError(RuntimeError):
    """A data point at or after the cutoff reached (or would have reached) a model."""


@dataclass(frozen=True, slots=True)
class Obs:
    t: datetime
    available_at: datetime
    value: float
    meta: dict[str, Any] | None = None


def _utc(d: datetime) -> datetime:
    if d.tzinfo is None:
        raise ValueError(f"naive datetime {d!r}: every time in the harness must be timezone-aware")
    return d.astimezone(UTC)


@dataclass
class LeakGuard:
    cutoff: datetime
    strict: bool = False
    excluded: Counter = field(default_factory=Counter)  # source -> number of refused points
    admitted: Counter = field(default_factory=Counter)

    def __post_init__(self) -> None:
        self.cutoff = _utc(self.cutoff)

    def refuses(self, o: Obs) -> bool:
        return _utc(o.available_at) >= self.cutoff or _utc(o.t) >= self.cutoff

    def admit(self, obs: Iterable[Obs], source: str) -> list[Obs]:
        kept: list[Obs] = []
        for o in obs:
            if self.refuses(o):
                if self.strict:
                    raise LeakError(
                        f"{source}: point t={o.t.isoformat()} available_at={o.available_at.isoformat()} "
                        f"is at/after cutoff {self.cutoff.isoformat()}"
                    )
                self.excluded[source] += 1
                continue
            kept.append(o)
        self.admitted[source] += len(kept)
        return kept

    def with_cutoff(self, cutoff: datetime) -> LeakGuard:
        return LeakGuard(cutoff=cutoff, strict=self.strict)


def assert_clean(obs: Sequence[Obs], cutoff: datetime, source: str) -> None:
    """Independent post-check: raise if anything at/after the cutoff is present."""
    c = _utc(cutoff)
    for o in obs:
        if _utc(o.available_at) >= c or _utc(o.t) >= c:
            raise LeakError(
                f"{source}: leak past the guard: t={o.t.isoformat()} available_at={o.available_at.isoformat()}"
            )
