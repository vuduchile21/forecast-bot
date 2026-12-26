"""Check the sources a report names against what the run's own tools returned.

A model that found nothing can still write "Reuters, Dec 15" in its table of evidence. The conversation holds every
result it was given, so a source that appears in none of them has no receipt. That proves only that nothing in this
run returned it. It does not prove the source is fake, and a receipt does not prove the source says what the row says.

Plain rules, no model: the same report always gets the same answer.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal

from metaculus_bot.research.agentic.dispatch import NOT_EVIDENCE
from metaculus_bot.research.agentic.fetch_outcomes import MISSING_PAGE

Receipt = Literal["opened", "seen", "none", "recalled"]

_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}")
_OK_RESULT = re.compile(r"^status: ok\b", re.MULTILINE)
_DATE = re.compile(
    r"\b(?:(?P<iso>\d{4}-\d{2}-\d{2})|(?:(?P<day>\d{1,2}) )?(?P<month>[A-Z][a-z]{2})[a-z]*\.? (?:(?P<day2>\d{1,2}),? )?"
    r"(?P<year>20\d{2}))\b"
)
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
# A timetable may carry the date of what it announces.
_PLANNED = re.compile(
    r"schedul|calendar|upcoming|anticipated|planned|expected|will be|to be (?:released|published)", re.I
)
_RECALLED = re.compile(
    r"memory|recall|unverified|training|prior knowledge|general knowledge|background knowledge", re.I
)
# A row that reports a failed lookup claims nothing.
_NOT_FOUND = re.compile(
    r"\b(?:unable|could not|couldn't|cannot|failed|not (?:available|accessible|found|retrieved)|unavailable|no (?:data|result|access))",
    re.I,
)
_DASHES = str.maketrans(dict.fromkeys("\u2010\u2011\u2012\u2013", "-") | dict.fromkeys("\u00a0\u202f", " "))
# A run of capitalised words, or one with inner capitals or digits (SpaceNews, DGS10).
_NAME = re.compile(r"(?:[A-Z][\w&']*|[a-z]+[A-Z]\w*)(?:[ .-](?:[A-Z][\w&']*|of the|of|for)(?=[ .,-]|$))*[\w&']*")
_GENERIC = frozenset(
    [
        "a",
        "an",
        "aggregator",
        "company",
        "government",
        "global",
        "blog",
        "database",
        "tracker",
        "newsletter",
        "literature",
        "studies",
        "study",
        "observation",
        "observations",
        "trend",
        "trends",
        "volatility",
        "analysis",
        "and",
        "announcement",
        "article",
        "assumption",
        "average",
        "base",
        "briefing",
        "calculated",
        "calculation",
        "calendar",
        "computed",
        "current",
        "data",
        "date",
        "estimate",
        "expert",
        "external",
        "fact",
        "forecast",
        "general",
        "google",
        "historical",
        "history",
        "index",
        "industry",
        "internal",
        "key",
        "latest",
        "law",
        "major",
        "market",
        "markets",
        "media",
        "memo",
        "model",
        "multiple",
        "my",
        "national",
        "news",
        "no",
        "none",
        "notes",
        "official",
        "online",
        "other",
        "outlet",
        "outlets",
        "own",
        "page",
        "poisson",
        "press",
        "primary",
        "prior",
        "private",
        "public",
        "python",
        "question",
        "rate",
        "recent",
        "record",
        "records",
        "release",
        "report",
        "reports",
        "research",
        "resolution",
        "result",
        "results",
        "run",
        "same",
        "schedule",
        "search",
        "secondary",
        "series",
        "several",
        "simulation",
        "site",
        "snapshot",
        "source",
        "sources",
        "statement",
        "statistical",
        "statistics",
        "status",
        "summary",
        "table",
        "the",
        "this",
        "tool",
        "update",
        "various",
        "web",
        "website",
        "wire",
    ]
)
# Generic at the start of a name but part of it at the end: Office of the Inspector General.
_LEADING_ONLY = frozenset(["general", "national"])
# Names a tool stands for even when its text spells them another way.
_ALIASES = {
    "fred": ("stlouisfed",),
    "federal reserve economic data": ("stlouisfed",),
    "st louis fed": ("stlouisfed",),
    "hvo": ("hawaiian volcano observatory", "volcanoes.usgs.gov"),
    "ap": ("associated press", "apnews"),
    "associated press": ("apnews",),
    "eia": ("eia.gov", "energy information administration"),
    "bls": ("bls.gov", "bureau of labor statistics"),
    "opm": ("opm.gov", "office of personnel management"),
}


@dataclass(frozen=True, slots=True)
class SourceRow:
    name: str
    receipt: Receipt
    # The proper name inside it, to find the same source in running text.
    key: str


def _cells(line: str) -> list[str]:
    return [re.sub(r"[*_`]", "", cell).strip() for cell in line.strip().strip("|").split("|")]


def _source_rows(report: str) -> list[tuple[str, str, str]]:
    """The source cell, the whole row and the date cell, for every table with a Source column."""
    rows: list[tuple[str, str, str]] = []
    lines = report.translate(_DASHES).splitlines()
    column = date_column = None
    for index, line in enumerate(lines):
        if "|" not in line:
            column = None
            continue
        if _SEPARATOR.match(line):
            header = [cell.lower() for cell in _cells(lines[index - 1])] if index else []
            column = next((i for i, cell in enumerate(header) if cell.startswith("source")), None)
            if column is not None and header[column].startswith("source tier"):
                column = None
            date_column = next((i for i, cell in enumerate(header) if "date" in cell or "published" in cell), None)
            continue
        cells = _cells(line)
        if column is not None and column < len(cells) and cells[column].strip("-— "):
            dated = cells[date_column] if date_column is not None and date_column < len(cells) else ""
            rows.append((cells[column], line, dated))
    return rows


def _names(cell: str) -> list[str]:
    """The proper names in a source cell; those in brackets count only when nothing outside them does."""
    outside = re.sub(r"\(.*?\)|\[.*?\]", " ", cell)
    acronyms = re.findall(r"\(([A-Z]{2,6})\)", cell)
    for text in (outside, cell):
        found = []
        for match in _NAME.finditer(re.sub(r"https?://(?:www\.)?|\bU\.?S\.? |(?<=\bSt)\.", "", text)):
            words = match.group(0).strip(" .-").split()
            while words and words[0].lower() in _GENERIC:
                words = words[1:]
            while words and words[-1].lower() in _GENERIC - _LEADING_ONLY and words != ["Associated", "Press"]:
                words = words[:-1]
            if words and len(" ".join(words)) > 1:
                found.append(" ".join(words))
        if found:
            return found + acronyms
    return re.findall(r"\b[\w-]+\.(?:com|org|gov|net|edu|int)\b", cell)


def _label(cell: str) -> str:
    """The source as the report writes it, without dates and detail, for messages a person reads."""
    label = re.split(r"\s[-(\[;]|[(\[;]", cell, maxsplit=1)[0].strip(" -,.")
    return label[:60].rstrip() if len(label) > 1 else cell[:60]


def _spellings(names: list[str]) -> list[str]:
    """The first name is the source; codes in it (FRED DGS10) and its bracketed acronym stand for it too."""
    first = names[0]
    codes = [word for word in first.split() if len(word) > 2 and re.fullmatch(r"[A-Z0-9&]+", word)]
    return [first, *codes, *(name for name in names[1:] if re.fullmatch(r"[A-Z]{2,6}", name))]


def _returned(messages: Sequence[Any]) -> tuple[str, str]:
    """All text the lookups returned, and the addresses of the pages and series they opened."""
    arguments: dict[str, str] = {}
    text, opened = [], []
    for message in messages:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments[str(call.get("id"))] = f"{function.get('name', '')} {function.get('arguments', '')}"
        if message.get("role") != "tool" or str(message.get("name", "")) in NOT_EVIDENCE:
            continue
        content = message.get("content")
        body = content if isinstance(content, str) else json.dumps(content, default=str)
        asked = arguments.get(str(message.get("tool_call_id")), "")
        if asked.split(" ", 1)[0] in NOT_EVIDENCE or not _OK_RESULT.search(body) or MISSING_PAGE.search(body):
            continue
        text.append(body)
        if not asked.startswith("search"):
            opened.append(asked)
            opened.extend(re.findall(r"https?://\S+", body.split("\n\n", 1)[0]))
    return "\n".join(text).translate(_DASHES).lower(), "\n".join(opened).lower()


def _python_output(messages: Sequence[Any]) -> str:
    """A series may be read from its saved file in Python, so a date printed there was seen."""
    return "\n".join(
        str(message.get("content"))
        for message in messages
        if isinstance(message, dict) and message.get("name") == "run_python"
    ).lower()


def _mentions(name: str, haystack: str) -> bool:
    spellings = (name.lower(), *_ALIASES.get(name.lower(), ()))
    return any(
        re.search(rf"(?<![a-z0-9]){re.escape(spelling)}(?![a-z0-9])", haystack)
        or (len(spelling) > 4 and spelling.replace(" ", "") in haystack)
        for spelling in spellings
    )


def _receipt(names: list[str], row: str, text: str, opened: str) -> Receipt:
    if any(_mentions(name, opened) for name in names):
        return "opened"
    if any(_mentions(name, text) for name in names):
        return "seen"
    return "recalled" if _RECALLED.search(row) else "none"


def check_sources(report: str, messages: Sequence[Any]) -> list[SourceRow]:
    """One entry per named source in the report's source tables, in order, without repeats."""
    text, opened = _returned(messages)
    checked: dict[str, SourceRow] = {}
    for cell, row, _ in _source_rows(report):
        names = _names(cell)
        if not names or cell.lower().startswith("no ") or _NOT_FOUND.search(row):
            continue
        checked.setdefault(
            names[0].lower(), SourceRow(_label(cell), _receipt(_spellings(names), row, text, opened), names[0])
        )
    return list(checked.values())


def still_claimed(draft: Sequence[SourceRow], report: str, brief: str) -> list[SourceRow]:
    """Sources with no receipt that left the table but are still cited in the text.

    Seen in the practice runs: asked to look its sources up or drop them, the agent dropped the table and kept "Reuters
    and SpaceNews have reported". A name the question itself uses is skipped, since the report has to use it too.
    """
    table_free = "\n".join(line for line in report.translate(_DASHES).splitlines() if "|" not in line)
    claims = "\n".join(s for s in re.split(r"(?<=[.!?])\s+|\n", table_free) if not _NOT_FOUND.search(s)).lower()
    brief = brief.translate(_DASHES).lower()
    return [
        row for row in draft if row.receipt == "none" and _mentions(row.key, claims) and not _mentions(row.key, brief)
    ]


def without_receipt(rows: Sequence[SourceRow]) -> list[str]:
    return [row.name for row in rows if row.receipt == "none"]


def _dates(text: str) -> list[date]:
    found = []
    for match in _DATE.finditer(text):
        try:
            if match["iso"]:
                found.append(date.fromisoformat(match["iso"]))
            elif match["month"] in _MONTHS:
                day = int(match["day"] or match["day2"] or 1)
                found.append(date(int(match["year"]), _MONTHS.index(match["month"]) + 1, day))
        except ValueError:
            continue
    return found


def dated_ahead(report: str, today: date) -> list[str]:
    """Sources the report dates after today, so they cannot exist yet. One day of slack covers time zones."""
    ahead = [
        _label(cell)
        for cell, row, dated in _source_rows(report)
        if any(found > today + timedelta(days=1) for found in _dates(dated)) and not _PLANNED.search(row)
    ]
    return list(dict.fromkeys(ahead))


def _written(day: date) -> list[str]:
    """The ways a page may print a date."""
    full, short = day.strftime("%B"), day.strftime("%b")
    return [
        day.isoformat(),
        day.strftime("%Y%m%d"),
        day.strftime("%Y/%m/%d"),
        *(f"{month} {day.day}, {day.year}" for month in (full, short, f"{short}.")),
        *(f"{day.day} {month} {day.year}" for month in (full, short)),
        f"{full} {day.year}",
    ]


def date_not_seen(report: str, messages: Sequence[Any], today: date) -> list[str]:
    """Rows whose publisher came back but whose date is in nothing that did: the agent read another document, or none.

    Matching names lets every Bank of England document through once a run has read any page that mentions the bank. A
    date is the part a made-up citation gets wrong. Today's date is skipped, since agents put it for the day they
    looked, and so are dates still to come, which dated_ahead reports.
    """
    text, opened = _returned(messages)
    haystack = f"{text}\n{opened}\n{_python_output(messages)}"
    unseen = []
    for cell, row, dated in _source_rows(report):
        names, days = _names(cell), _dates(dated)
        if not names or not days or _NOT_FOUND.search(row) or any(day >= today - timedelta(days=1) for day in days):
            continue
        came_back = any(_mentions(name, f"{text}\n{opened}") for name in _spellings(names))
        if came_back and not any(form.lower() in haystack for day in days for form in _written(day)):
            unseen.append(f"{_label(cell)} ({dated})")
    return list(dict.fromkeys(unseen))
