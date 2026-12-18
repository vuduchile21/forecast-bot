"""M2 question classifier (03b section 1): which series, which target, which threshold. Sync, no I/O.

Type and bounds always come from the API object, never from text. Series detection runs on
title + resolution criteria + fine print, lowercased with markdown escapes stripped: URLs whose
domain is in the registry win; otherwise the 03b 1.2 keyword table, where exactly one series must
match (more than one is ambiguous -> LLM path). nostream's own deterministic router
(``research.ts_routing.route_question``) is consulted as a second input: a FRED ``DGS{N}`` route
maps to ``ust:{N}``.

Iran rial and election polls are deliberately absent (chair decision 7): they stay with the LLM.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import Literal, cast
from zoneinfo import ZoneInfo

from forecasting_tools import MetaculusQuestion

from metaculus_bot.cost_governor import question_qtype
from metaculus_bot.quant import series_patterns as sp
from metaculus_bot.research.ts_routing import route_question

logger = logging.getLogger(__name__)

Confidence = Literal["high", "medium", "low"]
Direction = Literal["above", "below"]
TargetKind = Literal["point", "window_max", "window_count", "period_value"]

# series prefix -> M2 class (the unit QUANT_CLASS_MODES configures)
SERIES_CLASS: dict[str, str] = {
    "cb": "price_rw",
    "lbma": "price_rw",
    "gold": "price_rw",
    "ar": "fx_rw",
    "ust": "yield_rw",
    "silso": "space_weather",
    "swpc": "space_weather",
    "kp": "space_weather",
    "usgs": "count_nb",
    "launch": "count_nb",
    "bcb": "econ_release",
}
# widened market series (series_patterns.detect_market, shared with the G2 harness): class by family
MARKET_CLASS: dict[str, str] = {"equity": "equity_rw", "commodity": "commodity_rw", "rates": "yield_rw", "fx": "fx_rw"}
MARKET_PREFIXES = frozenset({"yf", "fred", "fx"})
POINT_KEYS = frozenset({"cb", "lbma", "gold", "ar", "ust", "silso", "swpc"}) | MARKET_PREFIXES

# reporting precision of each source (03b 1.3)
TICKS: dict[str, float] = {
    "cb": 0.01,
    "lbma": 0.01,
    "gold": 0.01,
    "ar": 1.0,
    "ust": 0.01,
    "silso": 1.0,
    "swpc": 1.0,
    "kp": 1.0 / 3.0,
    "usgs": 1.0,
    "launch": 1.0,
    "bcb": 0.01,
}

# names/domains whose presence in the text counts as citing the resolution source (-> high)
SOURCE_CITES: dict[str, tuple[str, ...]] = {
    "cb": ("coinbase",),
    "lbma": ("lbma",),
    "gold": (),
    "ar": ("argentinadatos", "bluelytics", "dolarhoy", "ambito"),
    "ust": ("treasury.gov", "fred.stlouisfed.org/series/dgs"),
    "silso": ("silso", "sidc"),
    "swpc": ("swpc", "noaa"),
    "kp": ("gfz", "swpc", "noaa"),
    "usgs": ("usgs",),
    "launch": ("thespacedevs", "planet4589", "nextspaceflight", "launch library"),
    "bcb": ("ibge", "bcb.gov"),
}

_URL_DOMAINS: tuple[tuple[str, str], ...] = (
    ("exchange.coinbase.com", "cb"),
    ("coinbase.com", "cb"),
    ("lbma.org.uk", "lbma"),
    ("argentinadatos.com", "ar"),
    ("bluelytics.com.ar", "ar"),
    ("home.treasury.gov", "ust"),
    ("sidc.be", "silso"),
    ("swpc.noaa.gov", "swpc"),
    ("kp.gfz", "kp"),
    ("gfz-potsdam.de", "kp"),
    ("earthquake.usgs.gov", "usgs"),
    ("thespacedevs.com", "launch"),
    ("ibge.gov.br", "bcb"),
)

_MD_ESCAPE_RE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!$])")
_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")

_CRYPTO = {
    "bitcoin": "BTC",
    "btc": "BTC",
    "ether": "ETH",
    "ethereum": "ETH",
    "eth": "ETH",
    "solana": "SOL",
    "sol": "SOL",
    "xrp": "XRP",
    "dogecoin": "DOGE",
    "doge": "DOGE",
    "zcash": "ZEC",
    "zec": "ZEC",
    "cardano": "ADA",
    "ada": "ADA",
    "litecoin": "LTC",
    "ltc": "LTC",
}
_CRYPTO_NAMES = r"\b(bitcoin|btc|ether(?:eum)?|eth|solana|sol|xrp|dogecoin|doge|zcash|zec|cardano|ada|litecoin|ltc)\b"

_PATTERNS: tuple[tuple[str, re.Pattern[str], re.Pattern[str] | None, re.Pattern[str] | None], ...] = (
    # (series key, must match, also must match, must NOT match)
    (
        "cb",
        re.compile(_CRYPTO_NAMES),
        re.compile(r"\b(price|close|closing|trade|value|usd)\b|\$"),
        re.compile(
            r"\b(etf|inflows?|outflows?|dominance|market cap|hash ?rate|fees?|volume|tokeni[sz]ed|rwa|tvl|defi)\b"
        ),
    ),
    (
        "lbma",
        re.compile(r"\bgold\b"),
        re.compile(r"(lbma|pm (fix|price)|gold price pm|afternoon)"),
        re.compile(r"\b(etf|reserves?|futures? volume)\b"),
    ),
    (
        "ar",
        re.compile(
            r"(d[oó]lar\s+blue|blue\s+(dollar|rate|exchange)|informal\s+(exchange\s+)?rate|parallel\s+(exchange\s+)?rate)"
        ),
        re.compile(r"argentin"),
        None,
    ),
    (
        "ust",
        re.compile(
            r"(\d{1,2})[- ]?(year|yr|y)\b.{0,40}(treasury|par yield|t-note|yield)|\bust\s?\d{1,2}y\b|\bdgs\d{1,2}\b"
        ),
        None,
        # another sovereign's yield is not a US Treasury par yield (a JGB 10Y reached ust:10 in the first G2 run)
        re.compile(
            r"\b(spreads?|2s10s|curve inversion|tips|real yield|auction|japan(?:ese)?|jgb|german|bund|gilts?|oat|"
            r"ital(?:y|ian)|btp|china|chinese|canad\w*|australia\w*)\b"
        ),
    ),
    ("silso", re.compile(r"sunspot"), None, re.compile(r"\b(monthly|smoothed|13-month|area)\b")),
    (
        "kp",
        re.compile(r"\b(kp|k-index|planetary k)\b"),
        re.compile(r"(max|maximum|highest|peak|reach|at any (time|point)|or (higher|greater))"),
        re.compile(r"\b(average|mean|daily ap|dst)\b"),
    ),
    (
        "usgs",
        re.compile(r"earthquakes?|quakes?|seismic events?"),
        re.compile(r"(magnitude|\bm\s?\d(\.\d)?\+?)"),
        re.compile(r"\b(largest|strongest|deaths|tsunami)\b"),
    ),
    (
        "launch",
        re.compile(
            r"orbital\s+(launch|launch attempt)s?|launch(es| attempts)\s+to\s+orbit|rocket launches|"
            + sp.LAUNCH_EXTRA.pattern
        ),
        None,
        re.compile(r"\b(suborbital|starship flight test number|crewed only)\b|" + sp.LAUNCH_NOT_COUNT.pattern),
    ),
    (
        "bcb",
        re.compile(r"\bipca\b|brazil(ian)?\s+(consumer price|inflation|cpi)"),
        re.compile(r"(month|m/m|monthly|mês)"),
        re.compile(r"(12-month|12 meses|year-over-year|yoy|ipca-15|annual)"),
    ),
)

_MONTHS = {
    m: i
    for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)
}
_MONTH_RE = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATE_MDY = re.compile(rf"\b{_MONTH_RE}\s+(\d{{1,2}}),?\s+(\d{{4}})")
_DATE_DMY = re.compile(rf"\b(\d{{1,2}})\s+{_MONTH_RE}\s+(\d{{4}})")
_DATE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DATE_MD_NOYEAR = re.compile(rf"\b{_MONTH_RE}\s+(\d{{1,2}})\b(?!,?\s+\d{{4}})")
_MONTH_YEAR = re.compile(rf"\b{_MONTH_RE}\s+(\d{{4}})\b")
_TIME_RE = re.compile(
    r"\b(\d{1,2})(?::(\d{2}))\s*(am|pm)?\s*(utc|gmt|et|est|edt)?\b|\b(\d{1,2})\s*(am|pm)\s*(utc|gmt|et|est|edt)?\b"
)

_PREFIX_OPS: tuple[tuple[str, str, bool], ...] = (
    # phrase, direction, inclusive -- longest first so "at or above" never reads as "above"
    ("greater than or equal to", "above", True),
    ("less than or equal to", "below", True),
    ("no less than", "above", True),
    ("no more than", "below", True),
    ("at or above", "above", True),
    ("at or below", "below", True),
    ("at least", "above", True),
    ("at most", "below", True),
    ("greater than", "above", False),
    ("higher than", "above", False),
    ("more than", "above", False),
    ("lower than", "below", False),
    ("fewer than", "below", False),
    ("less than", "below", False),
    ("exceeding", "above", False),
    ("exceeds", "above", False),
    ("exceed", "above", False),
    ("above", "above", False),
    ("over", "above", False),
    ("below", "below", False),
    ("under", "below", False),
    ("≥", "above", True),
    (">=", "above", True),
    ("≤", "below", True),
    ("<=", "below", True),
    (">", "above", False),
    ("<", "below", False),
)
_POSTFIX_OPS: tuple[tuple[str, str, bool], ...] = (
    ("or more", "above", True),
    ("or higher", "above", True),
    ("or greater", "above", True),
    ("or above", "above", True),
    ("or less", "below", True),
    ("or lower", "below", True),
    ("or fewer", "below", True),
    ("or below", "below", True),
)
_NUM = r"(?:us)?\$?\s*([\d,]*\.?\d+)\s*(k|thousand|million|bn|billion|%|percent|bps|basis points)?(?![\w])"
_PREFIX_RE = re.compile(
    r"(" + "|".join(re.escape(p) for p, _, _ in _PREFIX_OPS) + r")\s*(?:a\s+)?(?:planetary\s+kp\s+of\s+)?" + _NUM
)
_POSTFIX_RE = re.compile(
    _NUM.replace("(?![\\w])", "")
    + r"\s*(?:ars\s+|m2\.5\+\s+)?("
    + "|".join(re.escape(p) for p, _, _ in _POSTFIX_OPS)
    + r")\b"
)
_MULT = {"k": 1e3, "thousand": 1e3, "million": 1e6, "bn": 1e9, "billion": 1e9}

_RADIUS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(km|kilomet\w*|mi\b|miles?)")
_MAG_RE = re.compile(r"(?:\bm|magnitude)\s*(\d(?:\.\d+)?)\s*(\+|or (?:greater|higher|more|above))?")
# hemisphere letters, or a signed decimal pair: "27, 2026" in a date must never read as coordinates
_COORD_RE = re.compile(r"(\d{1,2}(?:\.\d+)?)\s*°?\s*([ns])\b,?\s*(\d{1,3}(?:\.\d+)?)\s*°?\s*([ew])\b")
_COORD_DEC_RE = re.compile(r"(-?\d{1,2}\.\d+)\s*,\s*(-?\d{1,3}\.\d+)")
_PLACE_RE = re.compile(
    r"\b(?:within|of)\s+\d+(?:\.\d+)?\s*(?:km|kilomet\w*|mi|miles?)\s+(?:of|from|around)\s+([a-z][a-z .,'-]+?)(?=\s+(?:from|between|during|in|on|by|before)\b|[?.;]|$)"
)


@dataclass(frozen=True)
class Location:
    place: str | None
    lat: float | None
    lon: float | None
    radius_km: float
    min_magnitude: float


@dataclass(frozen=True)
class ParsedQuestion:
    series_id: str
    series_class: str
    qtype: str
    target_kind: TargetKind
    target_utc: datetime | None = None
    window_start_utc: datetime | None = None
    window_end_utc: datetime | None = None
    period: str | None = None  # "YYYY-MM" for period values
    threshold: float | None = None
    direction: Direction | None = None
    inclusive: bool | None = None
    tick: float = 0.0
    units: str | None = None
    location: Location | None = None
    confidence: Confidence = "low"
    source_cited: bool = False
    flags: tuple[str, ...] = field(default_factory=tuple)
    market: sp.MarketSeries | None = None  # yf:/fred:/fx: series (transform, calendar, proxy)
    launch_scope: sp.LaunchScope | None = None  # which launches a launch question counts

    @property
    def prefix(self) -> str:
        return self.series_id.split(":", 1)[0]


def normalize(text: str) -> str:
    return _MD_ESCAPE_RE.sub(r"\1", text or "").lower()


def raw_text_blob(question: MetaculusQuestion) -> str:
    """Title + criteria + fine print with markdown escapes stripped, original case (equity tickers)."""
    parts = [question.question_text or "", question.resolution_criteria or "", question.fine_print or ""]
    return _MD_ESCAPE_RE.sub(r"\1", "\n".join(parts))


def question_text_blob(question: MetaculusQuestion) -> tuple[str, str]:
    """(title, title + criteria + fine print), normalized."""
    title = normalize(question.question_text or "")
    criteria = normalize(" ".join(filter(None, [question.resolution_criteria, question.fine_print])))
    return title, f"{title}\n{criteria}"


def qtype_of(question: MetaculusQuestion) -> str:
    return question_qtype(question)


def detect_series(question: MetaculusQuestion) -> tuple[str | None, str]:
    """The series key ('cb', 'ust', ...) or None, and the step that decided."""
    _title, text = question_text_blob(question)
    for url in _URL_RE.findall(text):
        for domain, key in _URL_DOMAINS:
            if domain in url and (key == "cb" or _passes(key, text)):
                return key, "url"
    hits = [key for key, *_ in _PATTERNS if _passes(key, text)]
    hits += [f"mkt:{m.series_id}" for m in sp.detect_market(raw_text_blob(question), text)]
    if len(hits) == 1:
        return hits[0], "keyword"
    if len(hits) > 1:
        # sunspot + NOAA is one series (swpc:ssn), not an ambiguity
        if set(hits) == {"silso", "kp"} and "sunspot" in text:
            return "silso", "keyword"
        return None, f"ambiguous:{','.join(hits)}"
    route_key = _ts_routing_series(question)
    if route_key is not None:
        return route_key, "ts_routing"
    return None, "no_match"


def _passes(key: str, text: str) -> bool:
    for k, must, also, must_not in _PATTERNS:
        if k != key:
            continue
        if not must.search(text):
            return False
        if also is not None and not also.search(text):
            return False
        return not (must_not is not None and must_not.search(text))
    return False


def _ts_routing_series(question: MetaculusQuestion) -> str | None:
    """nostream's FRED/Yahoo router as a second input: a DGS{N} route is the UST par yield."""
    try:
        route = route_question(question)
    except Exception:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: a router error just means "no route"
        return None
    if route is None or route.kind != "single" or route.spec.source != "fred":
        return None
    m = re.fullmatch(r"DGS(\d{1,2})", route.spec.series_id)
    return f"ust_dgs:{m.group(1)}" if m else None


def classify(question: MetaculusQuestion, *, now: datetime | None = None) -> ParsedQuestion | None:
    """Parse a series question, or None when it is not one (the LLM path)."""
    key, step = detect_series(question)
    if key is None:
        return None
    tenor_from_router = None
    if key.startswith("ust_dgs:"):
        key, tenor_from_router = "ust", key.split(":", 1)[1]
    title, text = question_text_blob(question)
    reference = question.open_time or now or datetime.now(UTC)
    qtype = qtype_of(question)
    flags: list[str] = [f"detect:{step}"]

    market = None
    if key.startswith("mkt:"):
        series_id = key.split(":", 1)[1]
        key = series_id.split(":", 1)[0]
        market = next(m for m in sp.detect_market(raw_text_blob(question), text) if m.series_id == series_id)
    else:
        series_id = _series_id(key, text, tenor_from_router)
    if series_id is None:
        return None
    # A relative return / two-series spread / percent change, or a value that resolves on the path
    # (highest, any day, reach, before ...), is not this series' value at one date: the LLM path.
    # The G2 harness defers the same questions (path_dependent / two_series_or_change).
    if key in POINT_KEYS and (sp.two_series_or_change(title) or sp.path_dependent(title)):
        return None
    launch_scope = sp.launch_scope(text) if key == "launch" else None
    if key == "silso" and ("noaa" in text or "swpc" in text):
        series_id, key = "swpc:ssn", "swpc"

    parsed = _targets(key, series_id, text, reference, scope=launch_scope)
    if parsed is None:
        return None
    target_kind, target_utc, w_start, w_end, period = parsed

    threshold = direction = inclusive = None
    if qtype == "binary" and (thr := parse_threshold(title) or parse_threshold(text)) is not None:
        threshold, direction, inclusive = thr
        if "close above" in text or "closes above" in text:
            inclusive = False
    elif (
        qtype == "binary" and key == "launch" and re.search(r"\bwill (?:an?|any|at least one)\b.{0,40}\blaunch", title)
    ):
        threshold, direction, inclusive = 1.0, "above", True  # "will an orbital launch occur ..." = at least one
    if qtype == "binary" and threshold is None:
        return None

    location = _location(text) if key == "usgs" else None
    cited = any(c in text for c in SOURCE_CITES.get(key, ())) or step == "url"
    if market is not None:
        cited = not market.proxy and any(c in text for c in market.cite_terms)
    parsed_target = target_utc is not None or w_end is not None or period is not None
    if parsed_target and (qtype != "binary" or threshold is not None) and cited:
        confidence: Confidence = "high"
    elif parsed_target:
        confidence = "medium"
    else:
        confidence = "low"
    if key == "gold":
        confidence = "medium" if confidence == "high" else confidence  # proxy-only series
        flags.append("proxy_series")
    if key == "bcb" and period is not None and _ipca_released_before(period, reference):
        flags.append("resolution_possibly_known")
    if key == "kp" and threshold is not None and abs(threshold - round(threshold)) < 1e-9:
        flags.append("kp_minus_suffix_excluded")  # "5 or higher" does not count 5- (4.67) by default

    return ParsedQuestion(
        series_id=series_id,
        series_class=MARKET_CLASS[market.family] if market is not None else SERIES_CLASS[key],
        qtype=qtype,
        target_kind=target_kind,
        target_utc=target_utc,
        window_start_utc=w_start,
        window_end_utc=w_end,
        period=period,
        threshold=threshold,
        direction=cast(Direction | None, direction),
        inclusive=inclusive,
        tick=market.tick if market is not None else TICKS[key],
        units=_units(key),
        location=location,
        confidence=confidence,
        source_cited=cited,
        flags=tuple(flags),
        market=market,
        launch_scope=launch_scope,
    )


def _series_id(key: str, text: str, tenor: str | None) -> str | None:
    if key == "cb":
        m = re.search(_CRYPTO_NAMES, text)
        return f"cb:{_CRYPTO[m.group(1)]}-USD" if m else None
    if key == "lbma":
        return "lbma:gold_pm"
    if key == "ar":
        return "ar:blue"
    if key == "ust":
        if tenor is None:
            m = (
                re.search(r"(\d{1,2})[- ]?(?:year|yr|y)\b", text)
                or re.search(r"\bust\s?(\d{1,2})y\b", text)
                or re.search(r"\bdgs(\d{1,2})\b", text)
            )
            tenor = m.group(1) if m else None
        return f"ust:{int(tenor)}" if tenor else None
    if key == "silso":
        return "silso:daily"
    if key == "kp":
        return "kp:max"
    if key == "usgs":
        return "usgs:count"
    if key == "launch":
        return "launch:orbital"
    if key == "bcb":
        return "bcb:ipca"
    return None


def _units(key: str) -> str:
    return {
        "cb": "USD",
        "lbma": "USD/oz",
        "gold": "USD/oz",
        "ar": "ARS per USD",
        "ust": "%",
        "silso": "sunspot number",
        "swpc": "sunspot number",
        "kp": "Kp",
        "usgs": "earthquakes",
        "launch": "launch attempts",
        "bcb": "% m/m",
        "yf": "price",
        "fred": "series units",
        "fx": "quote per base",
    }[key]


def _dates(text: str, reference: datetime) -> list[tuple[int, date]]:
    """(position, date) for every date mention, year inferred from the open date when missing."""
    out: list[tuple[int, date]] = []
    taken: list[tuple[int, int]] = []
    for m in _DATE_MDY.finditer(text):
        out.append((m.start(), date(int(m.group(3)), _MONTHS[m.group(1)[:3]], int(m.group(2)))))
        taken.append(m.span())
    for m in _DATE_DMY.finditer(text):
        if not any(a <= m.start() < b for a, b in taken):
            out.append((m.start(), date(int(m.group(3)), _MONTHS[m.group(2)[:3]], int(m.group(1)))))
            taken.append(m.span())
    for m in _DATE_ISO.finditer(text):
        out.append((m.start(), date(int(m.group(1)), int(m.group(2)), int(m.group(3)))))
        taken.append(m.span())
    for m in _DATE_MD_NOYEAR.finditer(text):
        if any(a <= m.start() < b for a, b in taken):
            continue
        month, day = _MONTHS[m.group(1)[:3]], int(m.group(2))
        if day > 31:
            continue
        year = reference.year if (month, day) >= (reference.month, reference.day) else reference.year + 1
        out.append((m.start(), date(year, month, day)))
    out.sort()
    return out


def _window(text: str, reference: datetime) -> tuple[date, date] | None:
    dates = _dates(text, reference)
    if len(dates) < 2:
        return None
    for pattern in (r"between\s+(.{3,30}?)\s+and\s+", r"from\s+(.{3,30}?)\s+(?:to|through|until)\s+"):
        m = re.search(pattern, text)
        if m:
            after = [d for pos, d in dates if pos >= m.start()]
            if len(after) >= 2:
                return after[0], after[1]
    return dates[0][1], dates[1][1]


def _launch_window(text: str, reference: datetime, scope: sp.LaunchScope | None) -> tuple[date, date] | None:
    """Launch windows beyond 'between/from': halves of a month, one day ('on D'), and year-to-date totals."""
    win = _window(text, reference)
    if win is None:
        h = re.search(rf"\b(first|second) half of {_MONTH_RE}\s+(\d{{4}})", text)
        if h:
            y, mo = int(h.group(3)), _MONTHS[h.group(2)[:3]]
            last = (date(y + mo // 12, mo % 12 + 1, 1) - timedelta(days=1)).day
            win = (date(y, mo, 1), date(y, mo, 15)) if h.group(1) == "first" else (date(y, mo, 16), date(y, mo, last))
    if win is None:
        dates = _dates(text, reference)
        if dates and ((scope is not None and scope.cumulative) or re.search(rf"\bon\s+{_MONTH_RE}", text)):
            win = (dates[-1][1], dates[-1][1])
    if win is not None and scope is not None and scope.cumulative:
        win = (date(win[1].year, 1, 1), win[1])  # year-to-date: count from January 1
    return win


def _targets(
    key: str, series_id: str, text: str, reference: datetime, *, scope: sp.LaunchScope | None = None
) -> tuple[TargetKind, datetime | None, datetime | None, datetime | None, str | None] | None:
    if key in ("kp", "usgs", "launch"):
        win = _launch_window(text, reference, scope) if key == "launch" else _window(text, reference)
        if win is None:
            return None
        start = datetime.combine(win[0], time(0), tzinfo=UTC)
        end = datetime.combine(win[1] + timedelta(days=1), time(0), tzinfo=UTC)  # inclusive end day
        if "before" in text and re.search(r"before\s+" + _MONTH_RE, text):
            end -= timedelta(days=1)
        kind: TargetKind = "window_max" if key == "kp" else "window_count"
        return kind, None, start, end, None
    if key == "bcb":
        m = _MONTH_YEAR.search(text)
        if not m:
            return None
        return "period_value", None, None, None, f"{int(m.group(2)):04d}-{_MONTHS[m.group(1)[:3]]:02d}"
    # the title's last date (a "(Jun 1 - Jun 12)" period ends on Jun 12), else the criteria's: as the G2 harness
    title = text.split("\n", 1)[0]
    dates = _dates(title, reference) or _dates(text, reference)
    if not dates:
        return None
    d = dates[-1][1]
    clock = _explicit_time(text)
    if key == "cb":
        if clock is not None:
            return "point", datetime.combine(d, clock, tzinfo=UTC), None, None, None
        return "point", datetime.combine(d + timedelta(days=1), time(0), tzinfo=UTC), None, None, None
    if key in ("lbma", "gold"):
        local = datetime.combine(d, time(15, 0), tzinfo=ZoneInfo("Europe/London"))
        return "point", local.astimezone(UTC), None, None, None
    if key == "ust":
        local = datetime.combine(d, time(18, 0), tzinfo=ZoneInfo("America/New_York"))
        return "point", local.astimezone(UTC), None, None, None
    if key == "ar":
        local = datetime.combine(d, time(18, 0), tzinfo=ZoneInfo("America/Argentina/Buenos_Aires"))
        return "point", local.astimezone(UTC), None, None, None
    if key in ("silso", "swpc"):
        return "point", datetime.combine(d, time(12, 0), tzinfo=UTC), None, None, None
    if key in MARKET_PREFIXES:
        # the value dated D (a close, a fixing, a weekly print): every listed venue has closed by 21:00 UTC
        return "point", datetime.combine(d, time(21, 0), tzinfo=UTC), None, None, None
    return None


def _explicit_time(text: str) -> time | None:
    for m in _TIME_RE.finditer(text):
        if m.group(1) is not None:
            hour, minute, ampm = int(m.group(1)), int(m.group(2) or 0), m.group(3)
        else:
            hour, minute, ampm = int(m.group(5)), 0, m.group(6)
        if ampm == "pm" and hour < 12:
            hour += 12
        if ampm == "am" and hour == 12:
            hour = 0
        if 0 <= hour < 24 and 0 <= minute < 60:
            return time(hour, minute)
    return None


def parse_threshold(text: str) -> tuple[float, str, bool] | None:
    """(value, direction, inclusive) from the first comparator phrase; postfix forms ("30 or more") too."""
    best: tuple[int, float, str, bool] | None = None
    for m in _PREFIX_RE.finditer(text):
        phrase = m.group(1)
        direction, inclusive = next((d, i) for p, d, i in _PREFIX_OPS if p == phrase)
        value = _scaled(m.group(2), m.group(3))
        if value is not None and (best is None or m.start() < best[0]):
            best = (m.start(), value, direction, inclusive)
    for m in _POSTFIX_RE.finditer(text):
        direction, inclusive = next((d, i) for p, d, i in _POSTFIX_OPS if p == m.group(3))
        value = _scaled(m.group(1), m.group(2))
        if value is not None and (best is None or m.start() < best[0]):
            best = (m.start(), value, direction, inclusive)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _scaled(number: str, mult: str | None) -> float | None:
    try:
        value = float(number.replace(",", ""))
    except ValueError:
        return None
    if mult in _MULT:
        value *= _MULT[mult]
    elif mult in ("bps", "basis points"):
        value /= 100.0
    return value


def _location(text: str) -> Location | None:
    radius = _RADIUS_RE.search(text)
    mag = _MAG_RE.search(text)
    if radius is None or mag is None:
        return None
    r = float(radius.group(1))
    if radius.group(2).startswith("mi"):
        r *= 1.609344
    minmag = float(mag.group(1))
    if mag.group(2) is None and re.search(
        r"(greater|more|higher) than\s+(?:magnitude\s+)?" + re.escape(mag.group(1)), text
    ):
        minmag += 0.05  # strict "greater than 2.5": USGS minmagnitude is inclusive, magnitudes are 0.1 steps
    coord = _COORD_RE.search(text)
    if coord:
        lat = float(coord.group(1)) * (-1 if coord.group(2) == "s" else 1)
        lon = float(coord.group(3)) * (-1 if coord.group(4) == "w" else 1)
        return Location(place=None, lat=lat, lon=lon, radius_km=r, min_magnitude=minmag)
    dec = _COORD_DEC_RE.search(text)
    if dec:
        return Location(place=None, lat=float(dec.group(1)), lon=float(dec.group(2)), radius_km=r, min_magnitude=minmag)
    place = _PLACE_RE.search(text)
    name = place.group(1).strip(" ,") if place else None
    return Location(place=name, lat=None, lon=None, radius_km=r, min_magnitude=minmag)


def _ipca_released_before(period: str, reference: datetime) -> bool:
    year, month = (int(x) for x in period.split("-"))
    release_month = date(year + (month == 12), month % 12 + 1, 8)  # IBGE publishes ~8th-12th of the next month
    return release_month <= reference.date()
