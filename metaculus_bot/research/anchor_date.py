"""Anchor-date discipline, deterministic half (edges-2 item 6, backlog task-21).

The tracker losses (nb35291) and several numeric misses came from forecasting off a value that was
weeks old when the question opened. The prompt half (``prompts._ANCHOR_DATE_RULE``) makes every member
state its anchor as "Anchor: <value> as of <YYYY-MM-DD> (<source>)". This half checks the research
bundle BEFORE the members read it:

* applies to numeric/discrete questions and to binary TRACKER questions (``tracker_threshold``);
* finds the newest dated anchor statement in the bundle: a date on a line that says what the latest value
  is ("as of", "latest", "last observation", ``last_obs_ts``, "most recent", "data through", "Anchor:");
* if that date is older than the question's open date minus N days (N from the cadence the question
  names: daily 7, weekly 14, monthly 45, quarterly 120, annual 400, otherwise 30), or there is none,
  it FLAGS it (``ANCHOR_CHECK`` marker) and RE-FETCHES: one targeted native search for the latest value
  and its as-of date, appended to the bundle as "## Anchor refresh". A fresh anchor costs nothing.

``ANCHOR_DATE_CHECK_ENABLED`` switches it (workflow default on). It never runs when benchmarking (a
re-fetch would read today's value into a replay), on the time budget's fast path, in a tier without the
research loop (FLOOR), or with less than ``ANCHOR_REFETCH_MIN_REMAINING_S`` of the question's budget left.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from forecasting_tools import BinaryQuestion, NumericQuestion
from forecasting_tools.data_models.questions import DateQuestion, MetaculusQuestion

from metaculus_bot.research.tracker_threshold import classify_tracker_question

logger = logging.getLogger(__name__)

ANCHOR_DATE_CHECK_ENABLED_ENV = "ANCHOR_DATE_CHECK_ENABLED"
ANCHOR_REFRESH_HEADER = "## Anchor refresh (latest value and its date)"
ANCHOR_REFETCH_TIMEOUT_S = 60.0
ANCHOR_REFETCH_MIN_REMAINING_S = 240.0
DEFAULT_STALE_DAYS = 30

STATUS_FRESH = "fresh"
STATUS_STALE = "stale"
STATUS_MISSING = "missing"
STATUS_NOT_APPLICABLE = "not_applicable"

# Cadence words in the question -> how old (days before the open date) the anchor may be.
_CADENCE_DAYS = (
    (re.compile(r"\b(daily|day|intraday|close on|closing price|spot)\b", re.I), 7),
    (re.compile(r"\b(weekly|week)\b", re.I), 14),
    (re.compile(r"\b(monthly|month|CPI|PCE|payrolls?|jobs report|unemployment rate)\b", re.I), 45),
    (re.compile(r"\b(quarterly|quarter|Q[1-4]|GDP)\b", re.I), 120),
    (re.compile(r"\b(annual|annually|yearly|fiscal year)\b", re.I), 400),
)
_ANCHOR_LINE_RE = re.compile(
    r"as of|latest|last[_ ]obs|last observation|most recent|data through|anchor:|reported on|released on",
    re.I,
)
_MONTH_NAMES = {
    name: i
    for i, names in enumerate(
        (
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sep", "sept"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ),
        start=1,
    )
    for name in names
}
_ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})")
_LONG_RE = re.compile(r"\b([A-Z][a-z]{2,8})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b")
_MONTH_YEAR_RE = re.compile(r"\b([A-Z][a-z]{2,8})\.?\s+(\d{4})\b")


@dataclass(frozen=True)
class AnchorVerdict:
    status: str
    newest: date | None
    cutoff: date | None
    stale_days: int


def stale_days_for(text: str) -> int:
    """How many days before the open date the anchor may be, from the cadence the question names."""
    for rx, days in _CADENCE_DAYS:
        if rx.search(text or ""):
            return days
    return DEFAULT_STALE_DAYS


def _dates_in(line: str, today: date) -> list[date]:
    found: list[date] = []
    for y, m, d in _ISO_RE.findall(line):
        try:
            found.append(date(int(y), int(m), int(d)))
        except ValueError:
            continue
    for mon, d, y in _LONG_RE.findall(line):
        month = _MONTH_NAMES.get(mon.lower())
        if month is None:
            continue
        try:
            found.append(date(int(y), month, int(d)))
        except ValueError:
            continue
    if not found:
        for mon, y in _MONTH_YEAR_RE.findall(line):
            month = _MONTH_NAMES.get(mon.lower())
            if month is not None:
                found.append(date(int(y), month, 1))  # a monthly print describes the month: date it at its start
    return [d for d in found if d <= today]


def newest_anchor_date(bundle: str, today: date) -> date | None:
    """The newest date on any line of ``bundle`` that states a latest / as-of value."""
    newest: date | None = None
    for line in (bundle or "").splitlines():
        if not _ANCHOR_LINE_RE.search(line):
            continue
        for d in _dates_in(line, today):
            if newest is None or d > newest:
                newest = d
    return newest


def anchor_applies(question: MetaculusQuestion, now: datetime) -> bool:
    """Numeric and discrete questions, and binary tracker questions; never date or MC questions."""
    if isinstance(question, DateQuestion):
        return False
    if isinstance(question, NumericQuestion):
        return True
    if isinstance(question, BinaryQuestion):
        resolve = getattr(question, "scheduled_resolution_time", None)
        return (
            classify_tracker_question(
                question.question_text or "",
                question.resolution_criteria or "",
                now=now,
                resolve_date=resolve.date() if isinstance(resolve, datetime) else None,
            )
            is not None
        )
    return False


def assess_anchor(question: MetaculusQuestion, bundle: str, now: datetime) -> AnchorVerdict:
    """Fresh, stale or missing against the question's open date minus its cadence allowance."""
    text = f"{question.question_text or ''}\n{question.resolution_criteria or ''}"
    days = stale_days_for(text)
    if not anchor_applies(question, now):
        return AnchorVerdict(STATUS_NOT_APPLICABLE, None, None, days)
    opened = getattr(question, "open_time", None)
    open_date = opened.date() if isinstance(opened, datetime) else now.date()
    cutoff = open_date - timedelta(days=days)
    newest = newest_anchor_date(bundle, now.date())
    if newest is None:
        return AnchorVerdict(STATUS_MISSING, None, cutoff, days)
    return AnchorVerdict(STATUS_FRESH if newest >= cutoff else STATUS_STALE, newest, cutoff, days)


def refetch_crux(question: MetaculusQuestion, verdict: AnchorVerdict) -> str:
    """The targeted-search request: the latest published value and the date it describes."""
    seen = (
        f"the newest value in the research is dated {verdict.newest.isoformat()}"
        if verdict.newest
        else ("the research states no dated latest value")
    )
    return (
        "Find the LATEST published value of the quantity this question resolves on, from the resolution source "
        f"or the most authoritative publisher, and the exact date that value describes ({seen}, older than "
        f"{verdict.cutoff.isoformat() if verdict.cutoff else 'the question'}). Report: value, as-of date, source, "
        "and the previous few published values with their dates."
    )


def format_anchor_marker(question_id: int | None, status: str) -> str:
    """``ANCHOR_CHECK: question=<id> status=<word>``: no dates, no values (chair decision 3)."""
    return f"ANCHOR_CHECK: question={question_id} status={status}"


async def check_and_refresh_anchor(
    question: MetaculusQuestion,
    bundle: str,
    search: Callable[[str, str], Awaitable[str]],
    *,
    now: datetime | None = None,
) -> str:
    """The bundle, with an anchor-refresh section appended when its anchor is stale or missing."""
    moment = now or datetime.now(UTC)
    verdict = assess_anchor(question, bundle, moment)
    qid = getattr(question, "id_of_question", None)
    if verdict.status in (STATUS_NOT_APPLICABLE, STATUS_FRESH):
        if verdict.status == STATUS_FRESH:
            logger.info(format_anchor_marker(qid, STATUS_FRESH))
        return bundle
    logger.info(format_anchor_marker(qid, verdict.status))
    try:
        async with asyncio.timeout(ANCHOR_REFETCH_TIMEOUT_S):
            refreshed = await search(refetch_crux(question, verdict), question.question_text or "")
    except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: a failed re-fetch keeps the bundle; forecasting continues
        logger.info(format_anchor_marker(qid, f"refetch_failed_{type(exc).__name__}"))
        return bundle
    if not refreshed or not refreshed.strip():
        logger.info(format_anchor_marker(qid, "refetch_empty"))
        return bundle
    logger.info(format_anchor_marker(qid, "refetched"))
    note = (
        f"_The research's newest dated anchor was {verdict.status} "
        f"({verdict.newest.isoformat() if verdict.newest else 'none'}; allowed back to "
        f"{verdict.cutoff.isoformat() if verdict.cutoff else 'n/a'}). Re-fetched:_"
    )
    return f"{bundle.rstrip()}\n\n{ANCHOR_REFRESH_HEADER}\n{note}\n{refreshed.strip()}\n"


__all__ = [
    "ANCHOR_DATE_CHECK_ENABLED_ENV",
    "ANCHOR_REFRESH_HEADER",
    "AnchorVerdict",
    "anchor_applies",
    "assess_anchor",
    "check_and_refresh_anchor",
    "format_anchor_marker",
    "newest_anchor_date",
    "refetch_crux",
    "stale_days_for",
]
