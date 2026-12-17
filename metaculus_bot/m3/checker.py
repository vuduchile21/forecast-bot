"""M3: resolution-criteria and Metaculus-conventions checker.

One cheap pass per question, before any forecast is finalized. Two halves:

1. Deterministic extraction (this module, stdlib only, no I/O): target date/time with timezone
   converted to UTC and the inclusive/exclusive edge that the preposition implies; thresholds with
   comparator (>= vs >) and units/scale (thousands, millions, %, pp, bps); the question's bounds and
   whether each is open or closed; the resolution source named in the text; data-vintage, rounding
   and annulment clauses; and the standing Metaculus convention that an open question has not
   resolved yet.
2. One cheap LLM pass (prompt constants below; the caller runs the model through the M4 router and
   hands the raw reply to ``merge_llm_reply``). The LLM fills what regexes cannot (which number is
   THE resolution threshold, which series, which vintage) and acts as a second reader. Where both
   halves read an explicit phrase and disagree, the conflict is recorded and rendered to the
   forecasters instead of being silently resolved.

Downstream consumers:
- forecasters: ``ResolutionSpec.to_prompt_block()`` is prepended to each member's research;
- M2 quant: ``spec.primary_threshold``, ``spec.target_utc``, ``horizon_days()``,
  ``threshold_probability()``;
- M1 validators: ``detect_scale_factor()``, ``check_numeric_forecast()``.

M3 never blocks a forecast. If the LLM half is skipped (cost governor, timeout, parse failure) the
deterministic spec still goes out with ``llm_status`` saying why.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

# ---------------------------------------------------------------------------
# LLM prompt constants
# ---------------------------------------------------------------------------

M3_SYSTEM_PROMPT = (
    "You are a careful reader of forecasting-question resolution criteria. You do not forecast. "
    "You extract exactly what the text says, in the JSON schema given, and you mark anything the "
    "text leaves unstated as null rather than guessing. Metaculus conventions: the resolution "
    "criteria and fine print govern over the title; dates and times with no stated timezone are "
    "read in UTC; an open question has not resolved yet."
)

M3_USER_PROMPT_TEMPLATE = """Read this forecasting question and return ONE JSON object, nothing else.

TITLE: {title}
QUESTION TYPE: {question_type}
UNIT OF MEASURE (from the platform): {unit_of_measure}
RANGE (from the platform): lower={lower_bound} ({lower_kind}), upper={upper_bound} ({upper_kind})
OPENS: {open_time_utc}   CLOSES: {close_time_utc}   SCHEDULED RESOLUTION: {scheduled_resolution_utc}

RESOLUTION CRITERIA:
{resolution_criteria}

FINE PRINT:
{fine_print}

BACKGROUND (first 1500 characters):
{background}

Return this JSON object (keys exactly as written; null where the text is silent):
{{
  "target_datetime_text": "the exact phrase that fixes when the outcome is measured or the deadline, verbatim",
  "target_datetime_utc": "ISO 8601 in UTC, e.g. 2026-12-31T23:59:59Z, after converting any stated timezone",
  "timezone_stated": "the timezone exactly as the text states it, or null if none is stated",
  "deadline_inclusive": "true if an event ON the deadline counts (by/on or before/through), false if it must be strictly before",
  "window_start_utc": "ISO 8601 UTC start of the counting window if the text sets one, else null",
  "threshold_value": "the number the outcome is compared with, as written (number only), or null",
  "threshold_comparator": "one of >=, >, <=, <, ==, or null",
  "threshold_phrase": "the verbatim phrase containing the comparator and number",
  "threshold_unit": "unit as written (USD, %, percentage points, bps, barrels/day, ...)",
  "threshold_scale": "1, 1e3, 1e6, 1e9 or 1e12 - the multiplier the text applies to the threshold",
  "reported_scale": "the multiplier the resolution SOURCE reports values in, if stated (e.g. 'in millions' -> 1e6), else null",
  "resolution_source": "the named source or URL that decides the outcome",
  "series_identifier": "ticker, FRED/BLS series id, or dataset name if stated",
  "data_vintage": "one of first_release, latest_revision, as_of_resolution_date, unstated",
  "rounding_rule": "verbatim rounding/precision rule, or null",
  "annulment_conditions": "verbatim conditions that annul the question, or null",
  "bound_behaviour": "verbatim text on what happens if the value falls outside the range, or null",
  "already_happened_signal": "verbatim text suggesting the event may already have occurred before the window, or null",
  "ambiguities": ["each place where a careful reader could resolve this two ways, one short sentence each"]
}}"""

M3_LLM_KEYS: tuple[str, ...] = (
    "target_datetime_text",
    "target_datetime_utc",
    "timezone_stated",
    "deadline_inclusive",
    "window_start_utc",
    "threshold_value",
    "threshold_comparator",
    "threshold_phrase",
    "threshold_unit",
    "threshold_scale",
    "reported_scale",
    "resolution_source",
    "series_identifier",
    "data_vintage",
    "rounding_rule",
    "annulment_conditions",
    "bound_behaviour",
    "already_happened_signal",
    "ambiguities",
)

# Output-token cap for the LLM pass; the JSON above is ~350 tokens filled.
M3_MAX_OUTPUT_TOKENS = 900
# Characters of background fed to the LLM; criteria and fine print are never truncated.
M3_BACKGROUND_CHARS = 1500

NOT_RESOLVED_YET_RULE = (
    "Metaculus convention: this question is open, so it has NOT resolved yet. If research suggests the "
    "event already happened, re-check it against the exact criteria (source, counting window, threshold "
    "inclusivity, timezone) before treating it as settled; a question that had already resolved would "
    "not have been opened."
)

# ---------------------------------------------------------------------------
# Small data types
# ---------------------------------------------------------------------------

COMPARATORS = (">=", ">", "<=", "<", "==")


@dataclass(frozen=True)
class NumberMention:
    raw: str
    value: float  # absolute value: number x scale (percent stays in percent units)
    number: float  # the number as written
    scale: float  # 1, 1e3, 1e6, 1e9, 1e12
    unit: str | None  # "USD", "EUR", "GBP", "JPY", "%", "pp", "bps" or None
    start: int
    end: int


@dataclass(frozen=True)
class ThresholdMention:
    comparator: str
    phrase: str
    number: NumberMention
    source_field: str  # "title" | "resolution_criteria" | "fine_print"


@dataclass(frozen=True)
class DateMention:
    raw: str
    day: date
    preposition: str | None
    time_text: str | None
    local_time: time | None
    tz_label: str | None
    tz_name: str  # IANA name used for conversion
    tz_assumed: bool
    target_utc: datetime  # the instant the criteria point at
    inclusive: bool  # True: an event AT target_utc counts; False: must be strictly before it
    role: str  # "deadline" | "as_of" | "window_start" | "mention"
    source_field: str
    start: int
    notes: tuple[str, ...] = ()


@dataclass
class QuestionView:
    """The fields M3 reads. ``from_question`` duck-types a forecasting-tools MetaculusQuestion."""

    title: str
    resolution_criteria: str = ""
    fine_print: str = ""
    background: str = ""
    question_type: str = "binary"  # binary | numeric | discrete | date | multiple_choice
    unit_of_measure: str | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None
    open_lower_bound: bool | None = None
    open_upper_bound: bool | None = None
    open_time: datetime | None = None
    close_time: datetime | None = None
    scheduled_resolution_time: datetime | None = None

    @classmethod
    def from_question(cls, q: Any) -> QuestionView:
        type_name = type(q).__name__.lower()
        qtype = "binary"
        for key, label in (
            ("multiplechoice", "multiple_choice"),
            ("discrete", "discrete"),
            ("date", "date"),
            ("numeric", "numeric"),
        ):
            if key in type_name:
                qtype = label
                break
        return cls(
            title=getattr(q, "question_text", "") or "",
            resolution_criteria=getattr(q, "resolution_criteria", "") or "",
            fine_print=getattr(q, "fine_print", "") or "",
            background=getattr(q, "background_info", "") or "",
            question_type=qtype,
            unit_of_measure=getattr(q, "unit_of_measure", None),
            lower_bound=_float_or_none(getattr(q, "lower_bound", None)),
            upper_bound=_float_or_none(getattr(q, "upper_bound", None)),
            open_lower_bound=getattr(q, "open_lower_bound", None),
            open_upper_bound=getattr(q, "open_upper_bound", None),
            open_time=getattr(q, "open_time", None),
            close_time=getattr(q, "close_time", None),
            scheduled_resolution_time=getattr(q, "scheduled_resolution_time", None),
        )


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.timestamp()
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass
class ResolutionSpec:
    target_utc: datetime | None = None
    target_inclusive: bool | None = None
    target_text: str | None = None
    tz_assumed: bool = True
    window_start_utc: datetime | None = None
    primary_threshold: ThresholdMention | None = None
    thresholds: list[ThresholdMention] = field(default_factory=list)
    dates: list[DateMention] = field(default_factory=list)
    question_unit: str | None = None
    question_unit_scale: float = 1.0
    reported_scale: float | None = None  # "values in millions" etc. stated in the criteria
    threshold_in_question_units: float | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None
    open_lower_bound: bool | None = None
    open_upper_bound: bool | None = None
    bound_behaviour: str | None = None
    resolution_sources: list[str] = field(default_factory=list)
    series_identifier: str | None = None
    data_vintage: str = "unstated"
    rounding_rule: str | None = None
    annulment_conditions: str | None = None
    already_happened_signal: str | None = None
    warnings: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    ambiguities: list[str] = field(default_factory=list)
    llm_status: str = "not_run"  # not_run | ok | skipped_budget | skipped_timeout | parse_error

    # -- consumers ---------------------------------------------------------

    def horizon_days(self, now: datetime) -> float | None:
        if self.target_utc is None:
            return None
        return (self.target_utc - _as_utc(now)).total_seconds() / 86400.0

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for key in ("target_utc", "window_start_utc"):
            value = getattr(self, key)
            out[key] = _iso(value) if value else None
        out["dates"] = [
            {**asdict(d), "day": d.day.isoformat(), "target_utc": _iso(d.target_utc), "local_time": str(d.local_time)}
            for d in self.dates
        ]
        return out

    def to_prompt_block(self) -> str:
        """The block every forecaster sees. Plain text, short, facts first, flags last."""
        lines = ["RESOLUTION CHECKLIST (machine-extracted by the conventions checker; criteria text governs)"]
        if self.target_utc is not None:
            edge = (
                "counts if it happens AT this instant"
                if self.target_inclusive
                else "must happen STRICTLY BEFORE this instant"
            )
            tz_note = " (no timezone stated: read as UTC per Metaculus convention)" if self.tz_assumed else ""
            lines.append(
                f'- Target/deadline: {_iso(self.target_utc)}{tz_note}; {edge}. Source phrase: "{self.target_text}"'
            )
        else:
            lines.append("- Target/deadline: not stated in the criteria; use the scheduled resolution time.")
        if self.window_start_utc is not None:
            lines.append(f"- Counting window starts: {_iso(self.window_start_utc)}; events before it do not count.")
        if self.primary_threshold is not None:
            t = self.primary_threshold
            unit = _unit_label(t.number.unit)
            lines.append(
                f"- Threshold: outcome {t.comparator} {_fmt(t.number.value)}{unit} "
                f'({_comparator_words(t.comparator)}). Phrase: "{t.phrase}"'
            )
            if self.threshold_in_question_units is not None and self.question_unit_scale != 1.0:
                lines.append(
                    f"- In the question's own units ({self.question_unit}): threshold = "
                    f"{_fmt(self.threshold_in_question_units)}"
                )
        if self.question_unit:
            lines.append(f"- Question unit: {self.question_unit} (scale x{_fmt(self.question_unit_scale)})")
        if self.reported_scale is not None:
            lines.append(f"- The criteria state values are reported in units of x{_fmt(self.reported_scale)}.")
        if self.lower_bound is not None or self.upper_bound is not None:
            lines.append(
                f"- Range: lower {_fmt_opt(self.lower_bound)} ({_bound_kind(self.open_lower_bound)}), "
                f"upper {_fmt_opt(self.upper_bound)} ({_bound_kind(self.open_upper_bound)}). "
                "A closed bound means the outcome cannot fall beyond it; an open bound means mass beyond it is scored."
            )
        if self.bound_behaviour:
            lines.append(f'- Out-of-range rule in the text: "{self.bound_behaviour}"')
        if self.resolution_sources:
            lines.append(f"- Resolution source: {', '.join(self.resolution_sources[:4])}")
        if self.data_vintage != "unstated":
            lines.append(f"- Data vintage: {self.data_vintage.replace('_', ' ')}")
        if self.rounding_rule:
            lines.append(f'- Rounding: "{self.rounding_rule}"')
        if self.annulment_conditions:
            lines.append(f'- Annulled if: "{self.annulment_conditions}"')
        lines.append(f"- {NOT_RESOLVED_YET_RULE}")
        if self.already_happened_signal:
            lines.append(f'- Possible already-happened signal in the text: "{self.already_happened_signal}"')
        for flag in (*self.conflicts, *self.warnings, *self.ambiguities):
            lines.append(f"- CHECK: {flag}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9,
    "sept": 9, "sep": 9, "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}  # fmt: skip
_MONTH_RE = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)"
)


def normalize_text(text: str) -> str:
    """Collapse the punctuation forms that break the regexes, keeping offsets meaningful per field."""
    t = text or ""
    t = t.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", " - ").replace("\u00a0", " ")
    t = t.replace("\u2265", ">=").replace("\u2264", "<=").replace("\u2019", "'")
    t = re.sub(r"\\([_&.\-#()$%*])", r"\1", t)  # Metaculus markdown escapes
    t = re.sub(r"\b([AaPp])\.\s?[Mm]\.", lambda m: m.group(1).lower() + "m", t)
    t = re.sub(rf"\b({_MONTH_RE})\.", r"\1", t)
    t = re.sub(r"\*\*|__", "", t)
    return t


# ---------------------------------------------------------------------------
# Numbers, units, scale
# ---------------------------------------------------------------------------

_SCALE_WORDS: dict[str, float] = {
    "thousand": 1e3, "thousands": 1e3, "k": 1e3,
    "million": 1e6, "millions": 1e6, "mn": 1e6, "mm": 1e6, "m": 1e6, "mil": 1e6,
    "billion": 1e9, "billions": 1e9, "bn": 1e9, "b": 1e9,
    "trillion": 1e12, "trillions": 1e12, "tn": 1e12, "t": 1e12,
}  # fmt: skip
_CURRENCY = {"$": "USD", "US$": "USD", "USD": "USD", "€": "EUR", "EUR": "EUR", "£": "GBP", "GBP": "GBP", "¥": "JPY"}

_NUMBER_RE = re.compile(
    r"(?P<cur>US\$|\$|€|£|¥|\bUSD\s|\bEUR\s|\bGBP\s)?\s?"
    r"(?P<sign>[-+])?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?P<sp>\s?)"
    r"(?P<scale>thousands?|millions?|billions?|trillions?|bn|mn|mm|tn|mil|k|m|b|t)?\b"
    r"(?P<usp>\s?)"
    r"(?P<unit>%|percentage points?|percent|per cent|pp\b|bps\b|basis points?)?",
    re.IGNORECASE,
)

_DURATION_AFTER = re.compile(
    r"^\s*(?:calendar\s+|business\s+|trading\s+)?(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|quarters?)\b",
    re.I,
)
_YEARISH_BEFORE = re.compile(
    rf"(?:{_MONTH_RE}\s+\d{{1,2}},?\s*|\b(?:in|by|of|year|since|until|before|after|Q[1-4])\s+)$", re.I
)


def parse_numbers(text: str) -> list[NumberMention]:
    out: list[NumberMention] = []
    for m in _NUMBER_RE.finditer(text):
        num_txt = m.group("num")
        try:
            number = float(num_txt.replace(",", ""))
        except ValueError:
            continue
        if m.group("sign") == "-":
            number = -number
        cur = (m.group("cur") or "").strip()
        currency = _CURRENCY.get(cur.upper() if cur.isalpha() else cur) if cur else None
        scale_txt = (m.group("scale") or "").lower()
        scale = 1.0
        if scale_txt:
            single_letter = len(scale_txt) == 1
            # "5 m" may be metres; a one-letter suffix counts only when glued to the number or after a currency.
            if single_letter and m.group("sp") and not currency:
                scale_txt = ""
            elif single_letter and not currency and scale_txt in ("m", "t", "b") and not m.group("sp"):
                # "5m" without currency: accept m/b/t only when followed by a non-letter (already ensured by \b)
                pass
            scale = _SCALE_WORDS.get(scale_txt, 1.0) if scale_txt else 1.0
        unit_txt = (m.group("unit") or "").lower()
        unit: str | None = currency
        if unit_txt:
            if unit_txt.startswith("percentage point") or unit_txt == "pp":
                unit = "pp"
            elif unit_txt in ("%", "percent", "per cent"):
                unit = "%"
            else:
                unit = "bps"
        end = m.end("unit") if m.group("unit") else (m.end("scale") if scale_txt else m.end("num"))
        if _DURATION_AFTER.match(text[end : end + 25]):
            continue
        if (
            scale == 1.0
            and unit is None
            and "." not in num_txt
            and "," not in num_txt
            and 1900 <= abs(number) <= 2100
            and _YEARISH_BEFORE.search(text[max(0, m.start() - 22) : m.start()])
        ):
            continue
        # a day-of-month right after a month name is a date, not a quantity
        if (
            unit is None
            and scale == 1.0
            and re.search(rf"{_MONTH_RE}\s*$", text[max(0, m.start() - 12) : m.start()], re.I)
        ):
            continue
        # ISO dates / times: digits glued to '-' or ':'
        if text[m.end("num") : m.end("num") + 1] in ("-", ":") or text[max(0, m.start("num") - 1) : m.start("num")] in (
            "-",
            ":",
            "/",
        ):
            if not m.group("sign"):
                continue
        start = m.start("cur") if m.group("cur") else (m.start("sign") if m.group("sign") else m.start("num"))
        out.append(
            NumberMention(
                raw=text[start:end].strip(),
                value=number * scale,
                number=number,
                scale=scale,
                unit=unit,
                start=start,
                end=end,
            )
        )
    return out


_UNIT_SCALE_RE = re.compile(r"\b(thousands?|millions?|billions?|trillions?|bn|mn|tn)\b", re.I)
_REPORTED_SCALE_RE = re.compile(
    r"\b(?:in|reported in|expressed in|denominated in|measured in|figures? in|values? in|units? of)\s+"
    r"(?:(?:US|U\.S\.)\s+)?(?:dollars?\s+)?(?:\(\s*)?(thousands?|millions?|billions?|trillions?)\b",
    re.I,
)


def unit_scale(unit_of_measure: str | None) -> float:
    """Scale implied by the platform's unit string: 'billions of USD' -> 1e9, 'USD' -> 1."""
    if not unit_of_measure:
        return 1.0
    m = _UNIT_SCALE_RE.search(unit_of_measure)
    return _SCALE_WORDS[m.group(1).lower()] if m else 1.0


def reported_scale(text: str) -> float | None:
    m = _REPORTED_SCALE_RE.search(text)
    return _SCALE_WORDS[m.group(1).lower()] if m else None


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

# Longest phrases first so "at or above" never reads as "above".
_PREFIX_COMPARATORS: list[tuple[str, str]] = sorted(
    [
        ("greater than or equal to", ">="), ("more than or equal to", ">="), ("higher than or equal to", ">="),
        ("equal to or greater than", ">="), ("equal to or more than", ">="), ("equal to or higher than", ">="),
        ("equal to or above", ">="), ("above or equal to", ">="), ("at or above", ">="), ("at or higher than", ">="),
        ("on or above", ">="), ("at least", ">="), ("no less than", ">="), ("not less than", ">="),
        ("no lower than", ">="), ("not below", ">="), ("does not fall below", ">="), ("not fall below", ">="),
        ("reaches or exceeds", ">="), ("meets or exceeds", ">="), ("equals or exceeds", ">="),
        ("reach or exceed", ">="), ("meet or exceed", ">="), ("equal or exceed", ">="), ("a minimum of", ">="),
        ("reaches", ">="), ("reach", ">="), (">=", ">="),
        ("less than or equal to", "<="), ("lower than or equal to", "<="), ("equal to or less than", "<="),
        ("equal to or lower than", "<="), ("equal to or below", "<="), ("at or below", "<="), ("on or below", "<="),
        ("at most", "<="), ("no more than", "<="), ("not more than", "<="), ("no greater than", "<="),
        ("no higher than", "<="), ("does not exceed", "<="), ("do not exceed", "<="), ("not exceed", "<="),
        ("not above", "<="), ("a maximum of", "<="), ("<=", "<="),
        ("strictly greater than", ">"), ("strictly above", ">"), ("greater than", ">"), ("more than", ">"),
        ("higher than", ">"), ("in excess of", ">"), ("exceeds", ">"), ("exceed", ">"), ("exceeding", ">"),
        ("surpasses", ">"), ("surpass", ">"), ("above", ">"), ("over", ">"), ("tops", ">"), (">", ">"),
        ("strictly less than", "<"), ("strictly below", "<"), ("less than", "<"), ("lower than", "<"),
        ("fewer than", "<"), ("falls below", "<"), ("below", "<"), ("under", "<"), ("<", "<"),
        ("exactly", "=="), ("equal to", "=="),
    ],
    key=lambda pair: -len(pair[0]),
)  # fmt: skip
_POSTFIX_COMPARATORS: list[tuple[str, str]] = [
    ("or more", ">="), ("or higher", ">="), ("or above", ">="), ("or greater", ">="), ("or over", ">="),
    ("and above", ">="), ("and higher", ">="), ("or less", "<="), ("or lower", "<="), ("or below", "<="),
    ("or fewer", "<="), ("or under", "<="), ("and below", "<="),
]  # fmt: skip

_PREFIX_RE = re.compile(r"(?<![\w>=<])(" + "|".join(re.escape(p) for p, _ in _PREFIX_COMPARATORS) + r")(?![\w])", re.I)
_PREFIX_MAP = {p.lower(): c for p, c in _PREFIX_COMPARATORS}
_POSTFIX_RE = re.compile(r"^\s*(" + "|".join(re.escape(p) for p, _ in _POSTFIX_COMPARATORS) + r")\b", re.I)
_POSTFIX_MAP = {p.lower(): c for p, c in _POSTFIX_COMPARATORS}
_SENTENCE_END = re.compile(r"(?<!\d)\.(?!\d)|;|\n|\?")


def extract_thresholds(text: str, source_field: str) -> list[ThresholdMention]:
    text = normalize_text(text)
    numbers = parse_numbers(text)
    found: list[ThresholdMention] = []
    used_numbers: set[int] = set()
    # postfix first: "5% or higher" is the most specific reading of that number
    for num in numbers:
        pm = _POSTFIX_RE.match(text[num.end : num.end + 20])
        if pm:
            comparator = _POSTFIX_MAP[pm.group(1).lower()]
            found.append(ThresholdMention(comparator, text[num.start : num.end + pm.end()].strip(), num, source_field))
            used_numbers.add(num.start)
    for cm in _PREFIX_RE.finditer(text):
        phrase = cm.group(1).lower()
        comparator = _PREFIX_MAP[phrase]
        # "reach(es)" counts only with a number right after it
        horizon = text[cm.end() : cm.end() + 45]
        stop = _SENTENCE_END.search(horizon)
        if stop:
            horizon = horizon[: stop.start()]
        candidates = [n for n in numbers if cm.end() <= n.start <= cm.end() + len(horizon)]
        if not candidates:
            continue
        num = candidates[0]
        between = text[cm.end() : num.start]
        if len(between.split()) > 5 or re.search(r"\d", between):
            # a digit in between means the comparator governs an earlier quantity (a duration, a date):
            # "less than 30 days old and above 2.5" must not read as "< 2.5"
            continue
        if num.start in used_numbers:
            continue
        # a negated strict comparator flips: "not above 3%" handled in the table; "not more than" too.
        # "less than 30 days" etc. were dropped by parse_numbers' duration filter.
        found.append(ThresholdMention(comparator, text[cm.start() : num.end].strip(), num, source_field))
        used_numbers.add(num.start)
    found.sort(key=lambda t: t.number.start)
    return found


# ---------------------------------------------------------------------------
# Dates, times, timezones
# ---------------------------------------------------------------------------

_TZ_ABBREV: dict[str, str] = {
    "UTC": "UTC", "GMT": "UTC", "Z": "UTC",
    "ET": "America/New_York", "EST": "America/New_York", "EDT": "America/New_York",
    "CT": "America/Chicago", "CST": "America/Chicago", "CDT": "America/Chicago",
    "MT": "America/Denver", "MST": "America/Denver", "MDT": "America/Denver",
    "PT": "America/Los_Angeles", "PST": "America/Los_Angeles", "PDT": "America/Los_Angeles",
    "CET": "Europe/Paris", "CEST": "Europe/Paris", "BST": "Europe/London",
    "JST": "Asia/Tokyo", "KST": "Asia/Seoul", "HKT": "Asia/Hong_Kong", "SGT": "Asia/Singapore",
    "AEST": "Australia/Sydney", "AEDT": "Australia/Sydney", "IST": "Asia/Kolkata",
    "BRT": "America/Sao_Paulo", "MSK": "Europe/Moscow",
}  # fmt: skip
_TZ_NAMES: dict[str, str] = {
    "coordinated universal time": "UTC", "eastern time": "America/New_York", "eastern": "America/New_York",
    "new york time": "America/New_York", "central time": "America/Chicago", "mountain time": "America/Denver",
    "pacific time": "America/Los_Angeles", "pacific": "America/Los_Angeles", "london time": "Europe/London",
    "uk time": "Europe/London", "tokyo time": "Asia/Tokyo",
}  # fmt: skip
# Fixed-offset labels: stating one in the wrong season is a red flag worth surfacing.
_FIXED_OFFSET_LABELS = {"EST": -5, "EDT": -4, "CST": -6, "CDT": -5, "MST": -7, "MDT": -6, "PST": -8, "PDT": -7}

_TZ_RE = re.compile(
    r"\(?\s*(?:"
    r"(?P<abbr>UTC|GMT|EST|EDT|ET|CST|CDT|CT|MST|MDT|MT|PST|PDT|PT|CEST|CET|BST|JST|KST|HKT|SGT|AEST|AEDT|IST|BRT|MSK|Z)"
    r"(?P<offset>[+-]\d{1,2}(?::?\d{2})?)?"
    r"|(?P<name>(?i:coordinated universal time|eastern time|central time|mountain time|pacific time|new york time|"
    r"london time|uk time|tokyo time|eastern|pacific))"
    r")\s*\)?(?![A-Za-z])"
)
_TIME_RE = re.compile(
    r"(?P<clock>\b(?P<h>\d{1,2})(?::(?P<m>\d{2}))(?::(?P<s>\d{2}))?\s*(?P<ampm>[ap]m)?\b"
    r"|\b(?P<h2>\d{1,2})\s*(?P<ampm2>[ap]m)\b)"
    r"|(?P<word>\bnoon\b|\bmidday\b|\bmidnight\b|\bend of (?:the )?(?:trading )?day\b|\bEOD\b|\bclose of business\b"
    r"|\bclose of trading\b|\bmarket close\b|\bthe close\b|\bclosing bell\b|\bstart of (?:the )?day\b)",
    re.I,
)
_DATE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "iso",
        re.compile(
            r"\b(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})"
            r"(?:[T ](?P<h>\d{2}):(?P<mi>\d{2})(?::(?P<s>\d{2}))?(?:\.\d+)?\s*(?P<z>Z|UTC|[+-]\d{2}:?\d{2})?)?\b"
        ),
    ),
    ("mdy", re.compile(rf"\b(?P<mon>{_MONTH_RE})\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s*(?P<y>\d{{4}}))?\b", re.I)),
    (
        "dmy",
        re.compile(
            rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<mon>{_MONTH_RE})(?:,?\s*(?P<y>\d{{4}}))?\b", re.I
        ),
    ),
    ("end_month", re.compile(rf"\bend of (?P<mon>{_MONTH_RE})(?:,?\s*(?P<y>\d{{4}}))?\b", re.I)),
    (
        "end_quarter",
        re.compile(
            r"\bend of (?:the )?(?:Q(?P<q>[1-4])|(?P<qw>first|second|third|fourth) quarter(?: of)?)\s*(?P<y>\d{4})\b",
            re.I,
        ),
    ),
    ("end_year", re.compile(r"\b(?:the )?end of (?:the year |calendar year |CY|year )?(?P<y>\d{4})\b", re.I)),
]
_PREPOSITIONS = [
    "on or before", "no later than", "up to and including", "on or after", "prior to", "before", "by",
    "through", "until", "till", "as of", "after", "from", "starting", "beginning", "between", "on", "at",
]  # fmt: skip
_PREP_RE = re.compile(r"\b(" + "|".join(re.escape(p) for p in _PREPOSITIONS) + r")\b", re.I)
_PREP_FILLER = {"the", "end", "of", "close", "day", "on", "at"}


def _preposition_before(text: str, start: int) -> str | None:
    """The preposition governing a date or clock time that starts at ``start``.

    Looks in the 40 chars before it, same sentence. A preposition is DIRECT when only filler words
    ("the", "end", "of", "day", "close", "on", "at") sit between it and the date: "by end of day on
    December 31" is governed by "by". Otherwise the nearest preposition with at most two content
    words between wins: in "data from FRED on December 31" the date's preposition is "on".
    """
    window_start = max(0, start - 40)
    window = text[window_start:start]
    stops = [s.end() for s in _SENTENCE_END.finditer(window)]
    if stops:
        window = window[stops[-1] :]
    direct: list[str] = []
    nearby: list[str] = []
    for m in _PREP_RE.finditer(window):
        tail = window[m.end() :]
        if re.search(r"\d", tail):
            continue
        content = [w for w in re.findall(r"[A-Za-z]+", tail) if w.lower() not in _PREP_FILLER]
        prep = m.group(1).lower()
        if not content:
            direct.append(prep)
        elif len(content) <= 2:
            nearby.append(prep)
    strong_direct = [p for p in direct if p not in ("on", "at")]
    if strong_direct:
        return strong_direct[0]
    if direct:
        return direct[-1]
    return nearby[-1] if nearby else None


def _resolve_tz(abbr: str | None, name: str | None) -> tuple[str, str | None]:
    if abbr:
        return _TZ_ABBREV[abbr.upper()], abbr.upper()
    if name:
        return _TZ_NAMES[name.lower()], name
    return "UTC", None


def _last_day_of_month(year: int, month: int) -> int:
    nxt = date(year + (month == 12), (month % 12) + 1, 1)
    return (nxt - timedelta(days=1)).day


def _infer_year(month: int, day: int, reference: datetime | None) -> int:
    ref = _as_utc(reference) if reference else datetime.now(UTC)
    year = ref.year
    try:
        candidate = date(year, month, day)
    except ValueError:
        return year
    if candidate < (ref.date() - timedelta(days=60)):
        return year + 1
    return year


def _find_time_near(text: str, start: int, end: int) -> re.Match[str] | None:
    """The time expression attached to a date: within 40 chars after it, else 40 before, same sentence."""
    after = text[end : end + 40]
    stop = _SENTENCE_END.search(after)
    window_after = after[: stop.start()] if stop else after
    m = _TIME_RE.search(window_after)
    if m:
        return _shift_match(m, end)
    before_start = max(0, start - 40)
    before = text[before_start:start]
    stop_positions = [s.end() for s in _SENTENCE_END.finditer(before)]
    if stop_positions:
        before_start += stop_positions[-1]
        before = text[before_start:start]
    matches = list(_TIME_RE.finditer(before))
    return _shift_match(matches[-1], before_start) if matches else None


class _Shifted:
    """A regex match re-based onto the full text's offsets."""

    def __init__(self, m: re.Match[str], offset: int) -> None:
        self._m = m
        self._offset = offset

    def group(self, *args: Any) -> Any:
        return self._m.group(*args)

    def start(self, g: int | str = 0) -> int:
        return self._m.start(g) + self._offset

    def end(self, g: int | str = 0) -> int:
        return self._m.end(g) + self._offset


def _shift_match(m: re.Match[str], offset: int) -> Any:
    return _Shifted(m, offset)


def _find_tz_near(text: str, pos: int) -> re.Match[str] | None:
    window = text[pos : pos + 25]
    m = _TZ_RE.match(window.lstrip(" ,"))
    if m and (m.group("abbr") or m.group("name")):
        return m
    return None


def _parse_time_match(tm: Any) -> tuple[time | None, str | None, list[str]]:
    notes: list[str] = []
    word = tm.group("word")
    if word:
        w = word.lower()
        if w in ("noon", "midday"):
            return time(12, 0), "fixed", notes
        if w == "midnight":
            notes.append('"midnight" is ambiguous (start vs end of the day); read as the END of the named day')
            return time(23, 59, 59), "end_of_day", notes
        if w.startswith("start of"):
            return time(0, 0), "start_of_day", notes
        if w in ("close of trading", "market close", "the close", "closing bell", "end of trading day"):
            notes.append("market close assumed 16:00 New York time (NYSE/Nasdaq regular session)")
            return time(16, 0), "market_close", notes
        return time(23, 59, 59), "end_of_day", notes
    if tm.group("h2"):
        hour, minute, second, ampm = int(tm.group("h2")), 0, 0, tm.group("ampm2").lower()
    else:
        hour, minute = int(tm.group("h")), int(tm.group("m"))
        second = int(tm.group("s") or 0)
        ampm = (tm.group("ampm") or "").lower()
    if ampm == "pm" and hour != 12:
        hour += 12
    if ampm == "am" and hour == 12:
        hour = 0
    if hour == 24 and minute == 0:
        return time(23, 59, 59), "end_of_day", ["24:00 read as end of day"]
    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
        return None, None, [f"unparseable time {tm.group(0)!r}"]
    return time(hour, minute, second), "fixed", notes


def _role_for(prep: str | None) -> str:
    if prep in ("after", "on or after", "from", "starting", "beginning"):
        return "window_start"
    if prep in ("as of", "on", "at"):
        return "as_of"
    if prep in (
        "by",
        "before",
        "prior to",
        "on or before",
        "no later than",
        "through",
        "until",
        "till",
        "up to and including",
    ):
        return "deadline"
    return "mention"


def extract_dates(text: str, source_field: str, reference_time: datetime | None) -> list[DateMention]:
    text = normalize_text(text)
    out: list[DateMention] = []
    claimed: list[tuple[int, int]] = []
    for kind, pattern in _DATE_PATTERNS:
        for m in pattern.finditer(text):
            if any(a <= m.start() < b or a < m.end() <= b for a, b in claimed):
                continue
            notes: list[str] = []
            explicit_time: time | None = None
            explicit_tz: str | None = None
            explicit_tz_label: str | None = None
            time_kind: str | None = None
            time_text: str | None = None
            time_start: int | None = None
            if kind == "iso":
                day = date(int(m.group("y")), int(m.group("mo")), int(m.group("d")))
                if m.group("h"):
                    explicit_time = time(int(m.group("h")), int(m.group("mi")), int(m.group("s") or 0))
                    time_kind, time_text = "fixed", m.group(0).strip()
                    z = m.group("z")
                    if z in ("Z", "UTC"):
                        explicit_tz, explicit_tz_label = "UTC", z
                    elif z:
                        sign = 1 if z[0] == "+" else -1
                        hh, mm = int(z[1:3]), int(z[-2:])
                        explicit_tz, explicit_tz_label = f"offset:{sign * (hh * 60 + mm)}", z
            elif kind in ("mdy", "dmy"):
                month = _MONTHS[m.group("mon").lower()]
                d = int(m.group("d"))
                year = int(m.group("y")) if m.group("y") else _infer_year(month, d, reference_time)
                if not m.group("y"):
                    notes.append(f"year not stated; inferred {year} from the question's open date")
                try:
                    day = date(year, month, d)
                except ValueError:
                    continue
            elif kind == "end_month":
                month = _MONTHS[m.group("mon").lower()]
                year = int(m.group("y")) if m.group("y") else _infer_year(month, 1, reference_time)
                day = date(year, month, _last_day_of_month(year, month))
                explicit_time, time_kind = time(23, 59, 59), "end_of_day"
            elif kind == "end_quarter":
                q = (
                    int(m.group("q"))
                    if m.group("q")
                    else {"first": 1, "second": 2, "third": 3, "fourth": 4}[m.group("qw").lower()]
                )
                year = int(m.group("y"))
                month = q * 3
                day = date(year, month, _last_day_of_month(year, month))
                explicit_time, time_kind = time(23, 59, 59), "end_of_day"
            else:  # end_year
                day = date(int(m.group("y")), 12, 31)
                explicit_time, time_kind = time(23, 59, 59), "end_of_day"
            claimed.append((m.start(), m.end()))

            # time and timezone attached to the date
            if explicit_time is None:
                tm = _find_time_near(text, m.start(), m.end())
                if tm is not None and tm.start() < m.start():
                    time_start = tm.start()
                if tm is not None:
                    parsed, time_kind, tnotes = _parse_time_match(tm)
                    notes.extend(tnotes)
                    if parsed is not None:
                        explicit_time, time_text = parsed, tm.group(0)
                        tzm = _find_tz_near(text, tm.end())
                        if tzm is None:
                            # "11:59 PM on December 31, 2026 (ET)" - tz after the date
                            tzm = _find_tz_near(text, m.end())
                        if tzm is not None:
                            explicit_tz, explicit_tz_label = _resolve_tz(tzm.group("abbr"), tzm.group("name"))
            if explicit_tz is None:
                tzm = _find_tz_near(text, m.end())
                if tzm is not None:
                    explicit_tz, explicit_tz_label = _resolve_tz(tzm.group("abbr"), tzm.group("name"))
            if explicit_tz is None and time_kind == "market_close":
                explicit_tz, explicit_tz_label = "America/New_York", None
            tz_assumed = explicit_tz is None
            tz_name = explicit_tz or "UTC"

            # preposition decides the edge
            prep = _preposition_before(text, m.start())
            if time_start is not None:
                # "before 11:59 PM ET on Dec 31": the clock time's preposition governs the instant
                time_prep = _preposition_before(text, time_start)
                if time_prep is not None and time_prep not in ("on", "at"):
                    prep = time_prep
            if prep == "between":
                role = "window_start"
            else:
                role = _role_for(prep)
            # second date of "between X and Y" is the deadline
            and_before = re.search(r"\band\s+(?:the\s+)?$", text[max(0, m.start() - 12) : m.start()], re.I)
            if and_before and any(d.role == "window_start" and d.preposition == "between" for d in out):
                role, prep = "deadline", "between...and"
                notes.append('end of a "between ... and ..." window read as inclusive; check the fine print')

            inclusive = True
            if explicit_time is not None:
                local_time = explicit_time
                if prep in ("before", "prior to") and time_kind == "fixed":
                    inclusive = False
            elif prep in ("before", "prior to"):
                local_time, inclusive = time(0, 0), False
            elif role == "window_start":
                local_time = (
                    time(0, 0)
                    if prep in ("on or after", "from", "starting", "beginning", "between")
                    else time(23, 59, 59)
                )
                inclusive = prep != "after"
            else:
                local_time = time(23, 59, 59)

            target = _to_utc(day, local_time, tz_name)
            if explicit_tz_label and explicit_tz_label.upper() in _FIXED_OFFSET_LABELS:
                actual = _utc_offset_hours(day, local_time, tz_name)
                stated = _FIXED_OFFSET_LABELS[explicit_tz_label.upper()]
                if actual != stated:
                    notes.append(
                        f"{explicit_tz_label} stated but {tz_name} is at UTC{actual:+d} on {day.isoformat()}; "
                        f"read as local clock time (UTC{actual:+d}); if the fixed offset UTC{stated:+d} was meant "
                        f"the instant moves by {abs(actual - stated)}h"
                    )
            if explicit_tz_label and explicit_tz_label.upper() == "IST":
                notes.append("IST read as India Standard Time (UTC+5:30), not Irish/Israel time")
            out.append(
                DateMention(
                    raw=text[m.start() : m.end()],
                    day=day,
                    preposition=prep,
                    time_text=time_text,
                    local_time=local_time,
                    tz_label=explicit_tz_label,
                    tz_name=tz_name,
                    tz_assumed=tz_assumed,
                    target_utc=target,
                    inclusive=inclusive,
                    role=role,
                    source_field=source_field,
                    start=m.start(),
                    notes=tuple(notes),
                )
            )
    out.sort(key=lambda d: d.start)
    return out


def _to_utc(day: date, local_time: time, tz_name: str) -> datetime:
    if tz_name.startswith("offset:"):
        minutes = int(tz_name.split(":", 1)[1])
        naive = datetime.combine(day, local_time)
        return (naive - timedelta(minutes=minutes)).replace(tzinfo=UTC)
    local = datetime.combine(day, local_time, tzinfo=ZoneInfo(tz_name))
    return local.astimezone(UTC)


def _utc_offset_hours(day: date, local_time: time, tz_name: str) -> int:
    local = datetime.combine(day, local_time, tzinfo=ZoneInfo(tz_name))
    offset = local.utcoffset() or timedelta(0)
    return int(offset.total_seconds() // 3600)


# ---------------------------------------------------------------------------
# Clauses: source, vintage, rounding, annulment, bound behaviour, already-happened
# ---------------------------------------------------------------------------

_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
_SOURCE_RE = re.compile(
    r"\b(?:according to|as reported by|per|resolve[sd]? (?:based on|according to|using|per)|source[sd]? (?:is|will be|from)|"
    r"data from|published by|as published (?:by|on))\s+(?:the\s+)?(?P<src>[A-Z][\w&.\-']*(?:\s+(?:[A-Z][\w&.\-']*|of|for|and|the|\(\w+\)))*)"
)
_FRED_RE = re.compile(r"fred\.stlouisfed\.org/series/([A-Z0-9_]+)", re.I)
_TICKER_RE = re.compile(r"\b(?:ticker|symbol)\s*:?\s*\(?([A-Z^][A-Z0-9.\-=^]{0,11})\)?")
_VINTAGE_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:first|initial|advance|preliminary|flash) (?:release|estimate|print|reading|report)|as (?:first|initially) (?:reported|published|released)|subsequent revisions (?:will|shall) not", re.I), "first_release"),
    (re.compile(r"\b(?:latest|most recent) (?:revised|revision|available) (?:data|figure|value|estimate)?|including (?:any )?revisions", re.I), "latest_revision"),
    (re.compile(r"\bas (?:shown|displayed|reported) on (?:the resolution date|that date)|value (?:shown|displayed) (?:at|on) the time of resolution", re.I), "as_of_resolution_date"),
]  # fmt: skip
_ROUNDING_RE = re.compile(
    r"[^.;\n]*\b(?:rounded|rounding|to (?:one|two|three|\d) decimal|nearest (?:whole|tenth|hundredth|integer))\b[^.;\n]*",
    re.I,
)
_ANNUL_RE = re.compile(r"[^.;\n]*\b(?:annul(?:led|ed)?|will be voided)\b[^.;\n]*", re.I)
_BOUND_RE = re.compile(
    r"[^.;\n]*\b(?:(?:above|below|greater than|less than|exceeds?|outside) the (?:upper|lower)? ?(?:bound|range)|"
    r"resolves? (?:as|at|to) (?:the )?(?:upper|lower) bound|"
    r"(?:will|shall) resolve (?:as|at) [\"'<>]+)[^.;\n]*",
    re.I,
)
_ALREADY_RE = re.compile(
    r"[^.;\n]*\b(?:already (?:happened|occurred|reached|exceeded|announced)|has already|as of (?:the )?(?:question )?(?:launch|opening|creation))\b[^.;\n]*",
    re.I,
)


def _first(pattern: re.Pattern[str], *texts: str) -> str | None:
    for t in texts:
        m = pattern.search(t)
        if m:
            return m.group(0).strip()
    return None


def extract_sources(*texts: str) -> tuple[list[str], str | None]:
    sources: list[str] = []
    series: str | None = None
    for t in texts:
        for url in _URL_RE.findall(t):
            url = url.rstrip(".,;:")
            if url not in sources:
                sources.append(url)
            fm = _FRED_RE.search(url)
            if fm and series is None:
                series = f"FRED:{fm.group(1).upper()}"
        for sm in _SOURCE_RE.finditer(t):
            name = sm.group("src").strip().rstrip(".,")
            if len(name) > 2 and name not in sources:
                sources.append(name)
        tm = _TICKER_RE.search(t)
        if tm and series is None:
            series = tm.group(1)
    return sources, series


# ---------------------------------------------------------------------------
# The deterministic checker
# ---------------------------------------------------------------------------


def check_question(q: QuestionView) -> ResolutionSpec:
    title = normalize_text(q.title)
    criteria = normalize_text(q.resolution_criteria)
    fine = normalize_text(q.fine_print)
    spec = ResolutionSpec()
    reference = q.open_time or q.close_time

    # thresholds: criteria govern over the title (Metaculus convention)
    t_title = extract_thresholds(title, "title")
    t_crit = extract_thresholds(criteria, "resolution_criteria")
    t_fine = extract_thresholds(fine, "fine_print")
    spec.thresholds = [*t_crit, *t_fine, *t_title]
    primary = t_crit[0] if t_crit else (t_title[0] if t_title else (t_fine[0] if t_fine else None))
    if t_crit and t_title:
        # same number (after scale) read with different comparators -> the classic inclusivity trap
        for tt in t_title:
            for tc in t_crit:
                if _same_value(tt.number, tc.number) and tt.comparator != tc.comparator:
                    spec.conflicts.append(
                        f'title says "{tt.phrase}" ({tt.comparator}) but the criteria say "{tc.phrase}" '
                        f"({tc.comparator}); the criteria govern, so use {tc.comparator}"
                    )
                    primary = tc
    spec.primary_threshold = primary

    # units and scale
    spec.question_unit = q.unit_of_measure
    spec.question_unit_scale = unit_scale(q.unit_of_measure)
    spec.reported_scale = reported_scale(" ".join((criteria, fine)))
    if primary is not None:
        n = primary.number
        absolute = n.value
        if n.scale == 1.0 and spec.reported_scale is not None and n.unit not in ("%", "pp", "bps"):
            absolute = n.number * spec.reported_scale
            spec.warnings.append(
                f"the criteria say values are reported in units of x{_fmt(spec.reported_scale)}, so the threshold "
                f'"{n.raw}" means {_fmt(absolute)} in absolute terms'
            )
        if n.unit not in ("%", "pp", "bps"):
            spec.threshold_in_question_units = absolute / spec.question_unit_scale
        else:
            spec.threshold_in_question_units = n.number
        if (
            spec.reported_scale is not None
            and spec.question_unit_scale != spec.reported_scale
            and n.unit not in ("%", "pp", "bps")
        ):
            spec.warnings.append(
                f"source reports in x{_fmt(spec.reported_scale)} but the question unit is "
                f"'{q.unit_of_measure or 'base units'}' (x{_fmt(spec.question_unit_scale)}); convert before forecasting"
            )
        if n.unit == "pp":
            spec.warnings.append("threshold is in percentage POINTS (absolute change), not a percent change")
        if n.unit == "bps":
            spec.warnings.append(
                f"threshold is in basis points: {_fmt(n.number)} bps = {_fmt(n.number / 100)} percentage points"
            )
        if q.question_type in ("numeric", "discrete") and spec.threshold_in_question_units is not None:
            factor = detect_scale_factor(spec.threshold_in_question_units, q.lower_bound, q.upper_bound)
            if factor not in (None, 1.0):
                spec.warnings.append(
                    f"a number in the criteria ({_fmt(spec.threshold_in_question_units)}) sits outside the question range by "
                    f"a factor of ~{_fmt(factor)}; check units/scale before trusting any figure"
                )
    if q.unit_of_measure and "%" in q.unit_of_measure and any(t.number.unit == "pp" for t in spec.thresholds):
        spec.warnings.append(
            "question unit is % but the criteria speak in percentage points; keep levels and changes apart"
        )

    # dates
    dates = [
        *extract_dates(criteria, "resolution_criteria", reference),
        *extract_dates(fine, "fine_print", reference),
        *extract_dates(title, "title", reference),
    ]
    spec.dates = dates
    targets = [d for d in dates if d.role in ("deadline", "as_of") and d.source_field != "title"] or [
        d for d in dates if d.role in ("deadline", "as_of")
    ]
    if not targets:
        targets = [d for d in dates if d.role == "mention" and d.source_field != "title"]
    if targets:
        primary_date = max(targets, key=lambda d: d.target_utc)
        spec.target_utc = primary_date.target_utc
        spec.target_inclusive = primary_date.inclusive
        spec.tz_assumed = primary_date.tz_assumed
        spec.target_text = primary_date.raw + (f" {primary_date.time_text}" if primary_date.time_text else "")
        if primary_date.preposition:
            spec.target_text = f"{primary_date.preposition} {spec.target_text}"
        for note in primary_date.notes:
            spec.warnings.append(note)
        if primary_date.tz_assumed:
            spec.warnings.append("no timezone stated for the target date; read as UTC (Metaculus convention)")
        # title vs criteria disagreement on the date
        title_dates = [d for d in dates if d.source_field == "title" and d.role in ("deadline", "as_of")]
        for td in title_dates:
            if td.day != primary_date.day:
                spec.conflicts.append(
                    f"title date {td.day.isoformat()} differs from the criteria date {primary_date.day.isoformat()}; "
                    "the criteria govern"
                )
    starts = [d for d in dates if d.role == "window_start"]
    if starts:
        spec.window_start_utc = min(starts, key=lambda d: d.target_utc).target_utc
    if spec.target_utc is not None and q.scheduled_resolution_time is not None:
        sched = _as_utc(q.scheduled_resolution_time)
        if spec.target_utc > sched + timedelta(days=1):
            spec.warnings.append(
                f"criteria target {_iso(spec.target_utc)} is after the scheduled resolution {_iso(sched)}; "
                "check which date the resolver will use"
            )
    if spec.target_utc is not None and q.close_time is not None and spec.target_utc < _as_utc(q.close_time):
        spec.warnings.append(
            "target instant is before the question closes; the outcome may be knowable at forecast time"
        )

    # bounds
    spec.lower_bound, spec.upper_bound = q.lower_bound, q.upper_bound
    spec.open_lower_bound, spec.open_upper_bound = q.open_lower_bound, q.open_upper_bound
    spec.bound_behaviour = _first(_BOUND_RE, criteria, fine)
    if spec.bound_behaviour and (q.open_upper_bound or q.open_lower_bound):
        if re.search(r"resolves? (?:as|at|to) (?:the )?(?:upper|lower) bound", spec.bound_behaviour, re.I):
            spec.warnings.append(
                "text says out-of-range values resolve AT the bound while the platform marks that bound open; "
                "scoring follows the platform: put mass beyond an open bound only for genuinely out-of-range outcomes"
            )

    # clauses
    spec.resolution_sources, spec.series_identifier = extract_sources(criteria, fine)
    for pattern, label in _VINTAGE_RULES:
        if pattern.search(criteria) or pattern.search(fine):
            spec.data_vintage = label
            break
    spec.rounding_rule = _first(_ROUNDING_RE, criteria, fine)
    spec.annulment_conditions = _first(_ANNUL_RE, criteria, fine)
    spec.already_happened_signal = _first(_ALREADY_RE, q.background or "", criteria)
    return spec


def _same_value(a: NumberMention, b: NumberMention) -> bool:
    if a.unit in ("%", "pp", "bps") or b.unit in ("%", "pp", "bps"):
        return math.isclose(a.number, b.number, rel_tol=1e-9)
    return math.isclose(a.value, b.value, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# LLM half: render the prompt, parse the reply, merge
# ---------------------------------------------------------------------------


def render_llm_prompt(q: QuestionView) -> tuple[str, str]:
    """(system, user) for the cheap LLM pass."""
    return M3_SYSTEM_PROMPT, M3_USER_PROMPT_TEMPLATE.format(
        title=q.title,
        question_type=q.question_type,
        unit_of_measure=q.unit_of_measure or "none",
        lower_bound=_fmt_opt(q.lower_bound),
        upper_bound=_fmt_opt(q.upper_bound),
        lower_kind=_bound_kind(q.open_lower_bound),
        upper_kind=_bound_kind(q.open_upper_bound),
        open_time_utc=_iso(_as_utc(q.open_time)) if q.open_time else "unknown",
        close_time_utc=_iso(_as_utc(q.close_time)) if q.close_time else "unknown",
        scheduled_resolution_utc=_iso(_as_utc(q.scheduled_resolution_time))
        if q.scheduled_resolution_time
        else "unknown",
        resolution_criteria=q.resolution_criteria or "(none)",
        fine_print=q.fine_print or "(none)",
        background=(q.background or "(none)")[:M3_BACKGROUND_CHARS],
    )


def parse_llm_reply(text: str) -> dict[str, Any]:
    """Pull the one JSON object out of a reply (fenced or bare). Raises ValueError when there is none."""
    if not text:
        raise ValueError("empty reply")
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fence.group(1) if fence else None
    if candidate is None:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object in reply")
        candidate = text[start : end + 1]
    data = json.loads(candidate)
    if not isinstance(data, dict):
        raise ValueError("reply JSON is not an object")
    return {k: data.get(k) for k in M3_LLM_KEYS}


def _parse_iso_utc(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    v = value.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(v)
    except ValueError:
        return None
    return _as_utc(dt)


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError:
        return None


def merge_llm_reply(spec: ResolutionSpec, reply: Mapping[str, Any]) -> ResolutionSpec:
    """Fold the LLM's reading into the deterministic spec.

    Precedence: an explicit phrase the regexes read (comparator, timezone-stated datetime) wins,
    and a disagreement becomes a ``conflicts`` line the forecasters see. Where the regexes found
    nothing, the LLM's value is adopted and labelled as LLM-read.
    """
    spec.llm_status = "ok"
    # datetime
    llm_dt = _parse_iso_utc(reply.get("target_datetime_utc"))
    if llm_dt is not None:
        if spec.target_utc is None:
            spec.target_utc = llm_dt
            spec.target_text = f"{reply.get('target_datetime_text') or ''} (LLM-read)".strip()
            spec.tz_assumed = not bool(reply.get("timezone_stated"))
            inc = reply.get("deadline_inclusive")
            spec.target_inclusive = inc if isinstance(inc, bool) else str(inc).lower() != "false"
        elif abs((llm_dt - spec.target_utc).total_seconds()) > 3600:
            spec.conflicts.append(
                f"target time: checker read {_iso(spec.target_utc)}, LLM read {_iso(llm_dt)} "
                f'from "{reply.get("target_datetime_text")}"; checker value kept, verify against the text'
            )
    if spec.window_start_utc is None:
        ws = _parse_iso_utc(reply.get("window_start_utc"))
        if ws is not None:
            spec.window_start_utc = ws
    # threshold comparator and value
    llm_cmp = reply.get("threshold_comparator")
    llm_val = _to_float(reply.get("threshold_value"))
    if llm_cmp in COMPARATORS and spec.primary_threshold is not None:
        det = spec.primary_threshold
        if llm_cmp != det.comparator:
            spec.conflicts.append(
                f'comparator: checker read {det.comparator} from "{det.phrase}", LLM read {llm_cmp} from '
                f'"{reply.get("threshold_phrase")}"; checker value kept, verify against the text'
            )
        if llm_val is not None and not math.isclose(llm_val, det.number.number, rel_tol=1e-6):
            llm_scale = _to_float(reply.get("threshold_scale")) or 1.0
            if not math.isclose(llm_val * llm_scale, det.number.value, rel_tol=1e-6):
                spec.conflicts.append(
                    f'threshold value: checker read {_fmt(det.number.value)} from "{det.phrase}", LLM read '
                    f"{_fmt(llm_val)} x{_fmt(llm_scale)}; there may be several numbers in the text"
                )
    elif llm_cmp in COMPARATORS and llm_val is not None and spec.primary_threshold is None:
        scale = _to_float(reply.get("threshold_scale")) or 1.0
        unit = _llm_unit(reply.get("threshold_unit"))
        num = NumberMention(
            str(reply.get("threshold_phrase") or llm_val), llm_val * scale, llm_val, scale, unit, -1, -1
        )
        spec.primary_threshold = ThresholdMention(
            llm_cmp, f"{reply.get('threshold_phrase') or ''} (LLM-read)", num, "llm"
        )
        if unit not in ("%", "pp", "bps"):
            spec.threshold_in_question_units = num.value / spec.question_unit_scale
        else:
            spec.threshold_in_question_units = llm_val
    # scale
    llm_rep = _to_float(reply.get("reported_scale"))
    if llm_rep and spec.reported_scale is None and llm_rep != 1.0:
        spec.reported_scale = llm_rep
        spec.warnings.append(
            f"LLM reads source values as reported in units of x{_fmt(llm_rep)}; confirm on the source page"
        )
    # clauses where the checker found nothing
    src = reply.get("resolution_source")
    if isinstance(src, str) and src and src not in spec.resolution_sources:
        spec.resolution_sources.append(src)
    if not spec.series_identifier and isinstance(reply.get("series_identifier"), str):
        spec.series_identifier = reply["series_identifier"]
    vintage = reply.get("data_vintage")
    if spec.data_vintage == "unstated" and vintage in ("first_release", "latest_revision", "as_of_resolution_date"):
        spec.data_vintage = vintage
    for key, attr in (
        ("rounding_rule", "rounding_rule"),
        ("annulment_conditions", "annulment_conditions"),
        ("bound_behaviour", "bound_behaviour"),
        ("already_happened_signal", "already_happened_signal"),
    ):
        if not getattr(spec, attr) and isinstance(reply.get(key), str) and reply[key].strip():
            setattr(spec, attr, reply[key].strip())
    amb = reply.get("ambiguities")
    if isinstance(amb, list):
        spec.ambiguities.extend(str(a) for a in amb[:5] if str(a).strip())
    return spec


def _llm_unit(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    v = value.lower().strip()
    if "point" in v or v == "pp":
        return "pp"
    if v in ("%", "percent", "per cent"):
        return "%"
    if "bps" in v or "basis" in v:
        return "bps"
    return value.strip() or None


async def run_checker(
    q: QuestionView,
    llm_call: Callable[[str, str, int], Any] | None,
    *,
    allow_llm: bool = True,
    timeout_s: float = 45.0,
) -> ResolutionSpec:
    """Deterministic pass, then the optional LLM pass. Never raises on the LLM half.

    ``llm_call(system, user, max_tokens)`` is an awaitable supplied by the M4 router (cheapest
    model). ``allow_llm`` is the governor's verdict; False keeps the deterministic spec only.
    """
    import asyncio

    spec = check_question(q)
    if llm_call is None or not allow_llm:
        spec.llm_status = "skipped_budget"
        return spec
    system, user = render_llm_prompt(q)
    try:
        reply_text = await asyncio.wait_for(llm_call(system, user, M3_MAX_OUTPUT_TOKENS), timeout=timeout_s)
    except TimeoutError:
        spec.llm_status = "skipped_timeout"
        return spec
    except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: the checker must never block a forecast
        spec.llm_status = f"llm_error:{type(exc).__name__}"
        return spec
    try:
        reply = parse_llm_reply(reply_text)
    except (ValueError, json.JSONDecodeError):
        spec.llm_status = "parse_error"
        return spec
    return merge_llm_reply(spec, reply)


# ---------------------------------------------------------------------------
# Validators and helpers for M1/M2
# ---------------------------------------------------------------------------


def detect_scale_factor(value: float, lower: float | None, upper: float | None) -> float | None:
    """1.0 if ``value`` is plausibly on the range's scale; else the power-of-1000 MULTIPLIER that brings
    it inside [lower, upper] (1500 against a 1e9..3e9 range returns 1e6: the value is in millions).

    "Plausibly" = within [lower / 20, upper * 20] (a wide band: thresholds and medians can legitimately
    sit beyond an open bound). Returns None when the range is unknown or no single factor fits.
    """
    if lower is None or upper is None or value == 0 or not math.isfinite(value):
        return None
    lo, hi = min(lower, upper), max(lower, upper)
    span_lo = lo / 20 if lo > 0 else lo - (hi - lo) * 20
    span_hi = hi * 20 if hi > 0 else hi + (hi - lo) * 20
    if span_lo <= value <= span_hi:
        return 1.0
    for exp in (1, 2, 3, 4, -1, -2, -3, -4):
        factor = 1000.0**exp
        scaled = value * factor
        if lo <= scaled <= hi:
            return factor
    return None


def check_numeric_forecast(median: float, spec: ResolutionSpec) -> list[str]:
    """Problems with a numeric forecast's median against the extracted spec (empty list = clean)."""
    problems: list[str] = []
    factor = detect_scale_factor(median, spec.lower_bound, spec.upper_bound)
    if factor is not None and factor != 1.0:
        problems.append(
            f"median {_fmt(median)} is off the question range by ~x{_fmt(factor)}: likely a units/scale error"
        )
    if spec.lower_bound is not None and spec.open_lower_bound is False and median < spec.lower_bound:
        problems.append(f"median {_fmt(median)} is below a CLOSED lower bound {_fmt(spec.lower_bound)}")
    if spec.upper_bound is not None and spec.open_upper_bound is False and median > spec.upper_bound:
        problems.append(f"median {_fmt(median)} is above a CLOSED upper bound {_fmt(spec.upper_bound)}")
    return problems


def threshold_probability(
    cdf: Callable[[float], float],
    threshold: float,
    comparator: str,
    *,
    step: float | None = None,
) -> float:
    """P(outcome <comparator> threshold) from a CDF F(x) = P(X <= x).

    For a discrete/integer outcome pass ``step`` (e.g. 1 for counts, 0.01 for a price quoted in
    cents) so >= and > differ by the mass AT the threshold. For a continuous outcome they coincide.
    """
    if comparator not in COMPARATORS:
        raise ValueError(f"unknown comparator {comparator!r}")
    below_or_at = cdf(threshold)
    strictly_below = cdf(threshold - step) if step else below_or_at
    if comparator == ">":
        p = 1.0 - below_or_at
    elif comparator == ">=":
        p = 1.0 - strictly_below
    elif comparator == "<":
        p = strictly_below
    elif comparator == "<=":
        p = below_or_at
    else:
        p = below_or_at - strictly_below
    return min(1.0, max(0.0, p))


def horizon_days(spec: ResolutionSpec, now: datetime) -> float | None:
    return spec.horizon_days(now)


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _iso(dt: datetime) -> str:
    return _as_utc(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt(x: float) -> str:
    if x == 0:
        return "0"
    ax = abs(x)
    if ax >= 1e15 or ax < 1e-4:
        return f"{x:.4g}"
    if float(x).is_integer():
        return f"{int(x):,}"
    return f"{x:,.6g}"


def _fmt_opt(x: float | None) -> str:
    return "none" if x is None else _fmt(x)


def _bound_kind(open_flag: bool | None) -> str:
    return "unknown" if open_flag is None else ("open" if open_flag else "closed")


def _unit_label(unit: str | None) -> str:
    if unit is None:
        return ""
    return {"%": "%", "pp": " percentage points", "bps": " bps"}.get(unit, f" {unit}")


def _comparator_words(c: str) -> str:
    return {
        ">=": "a value EXACTLY AT the threshold counts as YES",
        ">": "a value exactly at the threshold does NOT count",
        "<=": "a value EXACTLY AT the threshold counts as YES",
        "<": "a value exactly at the threshold does NOT count",
        "==": "only an exact match counts",
    }[c]


def iter_flags(spec: ResolutionSpec) -> Iterable[str]:
    yield from spec.conflicts
    yield from spec.warnings
    yield from spec.ambiguities
