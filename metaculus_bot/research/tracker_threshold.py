"""Tracker-threshold rule, research half (edges-2 item 1, 17_seasonal_plan_locked "Build" 1).

A "will metric X reach / exceed / fall below T by date D" question is a TRACKER question: the
answer is decided by where a published series stands at D. The five worst head-to-head losses in
nb35291 (Miami/Anchorage temperature, Virginia Beach home prices, Trump favorability, NZ pertussis,
Delhi AQI: -197 to -110) were all of this family, and all came from a stale or missing latest
value: the members argued from old numbers and read "No" as the status quo. For a tracker the
status quo is that the CURRENT VALUE PERSISTS, so the answer hinges on the latest value, its date,
the change still required and the time left.

This module classifies such questions and renders a research block that (a) states the threshold,
direction and deadline with the days left computed, and (b) tells the research loop, which reads the
bundle, to fetch the latest value and its as-of date and to compute the change still required. The
forecaster half is ``prompts._TRACKER_THRESHOLD_RULE``. No network: the provider is pure, so it costs
nothing and runs in every tier above FLOOR.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime

from forecasting_tools import BinaryQuestion
from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.research.providers import ResearchCallable

TRACKER_ENABLED_ENV = "TRACKER_THRESHOLD_ENABLED"
TRACKER_SECTION_HEADER = "## Tracker threshold check"

_NUM = r"(?P<num>[-\u2212]?\$?\d[\d,]*(?:\.\d+)?)\s*(?P<suffix>%|percent\b|k\b|thousand\b|million\b|billion\b|trillion\b|[mbt]n?\b)?"

# Comparator phrases, each tagged with the direction the metric must move to resolve Yes.
_UP_PHRASES = (
    r"reach(?:es)?(?: or exceed(?:s)?)?",
    r"exceed(?:s)?",
    r"surpass(?:es)?",
    r"top(?:s)?",
    r"hit(?:s)?",
    r"cross(?:es)?",
    r"climb(?:s)? (?:to|above)",
    r"rise(?:s)? (?:to|above)",
    r"(?:be |remain |stay |close |end |finish )?(?:at or )?above",
    r"(?:be |close |end |finish )?(?:at least|over|more than|greater than|higher than)",
)
_DOWN_PHRASES = (
    r"fall(?:s)? (?:to|below|under)",
    r"drop(?:s)? (?:to|below|under)",
    r"decline(?:s)? (?:to|below)",
    r"(?:be |remain |stay |close |end |finish )?(?:at or )?(?:below|under)",
    r"(?:be |close |end |finish )?(?:less than|lower than|fewer than|at most)",
)
_UP_SUFFIX = r"or (?:more|higher|above|greater)"
_DOWN_SUFFIX = r"or (?:less|lower|below|fewer)"

_UP_RE = re.compile(rf"\b(?:{'|'.join(_UP_PHRASES)})\s+(?:a |an |the )?(?:level of |value of |record of )?{_NUM}", re.I)
_DOWN_RE = re.compile(rf"\b(?:{'|'.join(_DOWN_PHRASES)})\s+(?:a |an |the )?(?:level of |value of )?{_NUM}", re.I)
_SUFFIX_RE = re.compile(rf"{_NUM}\s+(?:\w+\s+){{0,3}}?(?P<dir>{_UP_SUFFIX}|{_DOWN_SUFFIX})\b", re.I)

_MONTHS = {
    m: i
    for i, names in enumerate(
        (
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ),
        start=1,
    )
    for m in names
}
_DATE_RE = re.compile(
    r"\b(?P<prep>by|before|on|as of|at the end of|through|until|no later than)\s+"
    r"(?:(?P<mon>[A-Z][a-z]{2,8})\.?\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?,?\s+(?P<year>\d{4})"
    r"|(?P<iso>\d{4}-\d{2}-\d{2}))",
    re.I,
)
# A question that is a tracker in form but not in substance: elections, votes and one-off events
# resolve on an act, not on a series that keeps being published.
_EXCLUDE_RE = re.compile(
    r"\b(win|wins|elected|election|nominat\w*|vote|votes|seats?|approve[sd]?|sign|signs|launch|launches|announce)\b",
    re.I,
)
_TRAILING_VERB_RE = re.compile(r"\s+(?:be|is|was|will be|have|has)\s*$", re.I)
_STEM_RE = re.compile(r"^\s*(?:will|on [^,]+,\s*will|by [^,]+,\s*will)\s+(?:the\s+)?", re.I)

_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}
_SCALE |= {"t": 1e12, "tn": 1e12, "trillion": 1e12}


@dataclass(frozen=True)
class TrackerQuery:
    """One tracker-threshold question: the metric phrase, threshold, direction and deadline."""

    metric: str
    threshold: float
    threshold_text: str
    direction: str  # "up": Yes needs the metric at/above T; "down": at/below T
    deadline: date
    days_left: int


def _number(num: str, suffix: str | None) -> float:
    value = float(num.replace("$", "").replace(",", "").replace("\u2212", "-"))
    key = (suffix or "").lower().rstrip(".")
    return value * _SCALE.get(key, 1.0)


def _parse_deadline(text: str) -> date | None:
    """The last explicit "by/before/on <date>" in ``text``; None when there is none."""
    found: date | None = None
    for m in _DATE_RE.finditer(text):
        if m.group("iso"):
            try:
                found = date.fromisoformat(m.group("iso"))
            except ValueError:
                continue
            continue
        month = _MONTHS.get(m.group("mon").lower())
        if month is None:
            continue
        try:
            found = date(int(m.group("year")), month, int(m.group("day")))
        except ValueError:
            continue
    return found


def _comparator(title: str) -> tuple[str, re.Match[str]] | None:
    for direction, rx in (("up", _UP_RE), ("down", _DOWN_RE)):
        m = rx.search(title)
        if m:
            return direction, m
    m = _SUFFIX_RE.search(title)
    if m:
        direction = "up" if re.match(_UP_SUFFIX, m.group("dir"), re.I) else "down"
        return direction, m
    return None


def classify_tracker_question(
    title: str,
    resolution_criteria: str = "",
    *,
    now: datetime,
    resolve_date: date | None = None,
) -> TrackerQuery | None:
    """A "metric reaches/exceeds/falls below T by D" question, or None.

    The comparator and the number must be in the title (a threshold buried in the fine print is
    usually a resolution technicality, not the question). The deadline is the title's explicit
    date, else the criteria's, else the scheduled resolution date.
    """
    if _EXCLUDE_RE.search(title):
        return None
    hit = _comparator(title)
    if hit is None:
        return None
    direction, m = hit
    try:
        threshold = _number(m.group("num"), m.group("suffix"))
    except ValueError:
        return None
    deadline = _parse_deadline(title) or _parse_deadline(resolution_criteria) or resolve_date
    if deadline is None:
        return None
    today = now.date()
    if deadline < today:
        return None
    stem = _TRAILING_VERB_RE.sub("", _STEM_RE.sub("", title[: m.start()])).strip(" ,")
    metric = stem or title.strip()
    suffix = m.group("suffix") or ""
    threshold_text = f"{m.group('num')}{'' if len(suffix) <= 2 else ' '}{suffix}".strip()
    return TrackerQuery(
        metric=metric,
        threshold=threshold,
        threshold_text=threshold_text,
        direction=direction,
        deadline=deadline,
        days_left=(deadline - today).days,
    )


def render_tracker_block(q: TrackerQuery, now: datetime) -> str:
    """The research-bundle block: computed facts plus what the loop must fetch. Evidence framing only."""
    sign = ">=" if q.direction == "up" else "<="
    needed = "rise to or above" if q.direction == "up" else "fall to or below"
    met = "already at or above" if q.direction == "up" else "already at or below"
    return (
        f"- Tracked quantity: {q.metric}\n"
        f"- Yes needs the quantity {sign} {q.threshold_text} (it must {needed} the threshold)\n"
        f"- Deadline: {q.deadline.isoformat()} ({q.days_left} days after today, {now.date().isoformat()})\n"
        "- REQUIRED before forecasting: the LATEST published value of this quantity from the resolution "
        "source and its as-of date. Then: change still required = threshold - latest value; required pace = that "
        f"change / {q.days_left} days; compare the required pace with the quantity's realized pace over recent "
        "comparable windows.\n"
        "- Status quo: the CURRENT VALUE PERSISTS. If the latest value is "
        f"{met} the threshold, the status quo resolves Yes; otherwise it resolves No only if the required change "
        "exceeds the quantity's normal movement over the time left. A stale or missing latest value is the "
        "failure this check exists for: say so if it cannot be found."
    )


def tracker_threshold_provider(is_benchmarking: bool = False) -> ResearchCallable:
    """Research provider: the tracker block for a binary tracker question, ``""`` for every other question."""

    del is_benchmarking  # pure arithmetic on the question text: identical in a backtest

    async def _fetch(question: MetaculusQuestion) -> str:
        if not isinstance(question, BinaryQuestion):
            return ""
        now = datetime.now(UTC)
        resolve = getattr(question, "scheduled_resolution_time", None)
        q = classify_tracker_question(
            question.question_text or "",
            question.resolution_criteria or "",
            now=now,
            resolve_date=resolve.date() if isinstance(resolve, datetime) else None,
        )
        if q is None:
            return ""
        return render_tracker_block(q, now)

    return _fetch


__all__ = [
    "TRACKER_ENABLED_ENV",
    "TRACKER_SECTION_HEADER",
    "TrackerQuery",
    "classify_tracker_question",
    "render_tracker_block",
    "tracker_threshold_provider",
]
