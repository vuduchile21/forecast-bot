"""Standalone copy of the M2 question classifier (03b section 1), rules only, no LLM fallback.

The G2 replay never calls an LLM (03b section 6), so a ``low``-confidence parse is simply not
scored by the quant module (it would go to the LLM fallback live). Type and bounds come from
the API, never from text (1.1 step 1); this module only parses series, target, threshold,
inclusivity, tick and location from ``title + resolution_criteria + fine_print``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import Any
from zoneinfo import ZoneInfo

from ._core import patterns as sp

LONDON = ZoneInfo("Europe/London")

_MARKDOWN_ESCAPE_RE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!$|>~])")
_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")

MONTHS = {
    m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])
}
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?"

# ---------------------------------------------------------------------------------------------
# Series patterns (03b table 1.2)
# ---------------------------------------------------------------------------------------------

CRYPTO_BASES = {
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
_CRYPTO_RE = re.compile(
    r"\b(bitcoin|btc|ether(?:eum)?|eth|solana|sol|xrp|dogecoin|doge|zcash|zec|cardano|ada|litecoin|ltc)\b"
)
_CRYPTO_CTX = re.compile(r"(\bprice\b|\bclose\b|\bclosing\b|\btrade\b|\bvalue\b|\busd\b|\$)")
_CRYPTO_EXCL = re.compile(
    r"\b(etf|inflows?|outflows?|dominance|market cap|hash ?rate|fees?|volume|tokeni[sz]ed|rwa|tvl|defi)\b"
)

_GOLD = re.compile(r"\bgold\b")
_LBMA_CTX = re.compile(r"(lbma|pm (fix|price)|gold price pm|afternoon)")
_GOLD_SPOT_CTX = re.compile(r"(spot|ounce|xau|price)")
_GOLD_EXCL = re.compile(r"\b(etf|reserves?|futures? volume)\b")

_BLUE = re.compile(
    r"(d[oó]lar\s+blue|blue\s+(dollar|rate|exchange)|informal\s+(exchange\s+)?rate|parallel\s+(exchange\s+)?rate)"
)
_ARG = re.compile(r"argentin")

_UST = re.compile(
    r"(\d{1,2})[- ]?(?:year|yr|y)\b.{0,40}(?:treasury|par yield|t-note|yield)|\bust\s?(\d{1,2})y\b|\bdgs(\d{1,2})\b"
)
_UST_EXCL = re.compile(r"\b(spread|curve inversion|tips|real yield|auction)\b")
# another sovereign's yield is not a US Treasury par yield (the JGB 10Y reached ust:10 in the first run)
_UST_NOT_US = re.compile(
    r"\b(japan(?:ese)?|jgb|german|bund|gilts?|oat|ital(?:y|ian)|btp|china|chinese|canad\w*|australia\w*)\b"
)

_SUNSPOT = re.compile(r"sunspot")
_SUNSPOT_V2 = re.compile(r"\b(monthly|smoothed|13-month|area)\b")
_NOAA = re.compile(r"\b(noaa|swpc)\b")

_KP = re.compile(r"\b(kp|k-index|planetary k)\b")
_KP_CTX = re.compile(r"(\bmax\b|maximum|highest|peak|reach|at any (time|point)|or (higher|greater))")
_KP_EXCL = re.compile(r"\b(average|mean|daily ap|dst)\b")

_QUAKE = re.compile(r"earthquake|quake|seismic event")
_QUAKE_MAG = re.compile(r"magnitude|\bm\s?\d(\.\d)?\+?")
_QUAKE_LOC = re.compile(r"(within|\bof\b|near|\bkm\b|miles)")
_QUAKE_EXCL = re.compile(r"\b(largest|strongest|deaths|tsunami)\b")

_LAUNCH = re.compile(
    r"orbital\s+(launch|launch attempt)s?|launch(es| attempts)\s+to\s+orbit|rocket launches|" + sp.LAUNCH_EXTRA.pattern
)
_LAUNCH_EXCL = re.compile(r"\b(suborbital|starship flight test number|crewed only)\b")

_IPCA = re.compile(r"\bipca\b|brazil(ian)?\s+(consumer price|inflation|cpi)")
_IPCA_CTX = re.compile(r"(month|m/m|monthly|m[eê]s)")
_IPCA_EXCL = re.compile(r"(12-month|12 meses|year-over-year|yoy|ipca-15|annual)")

# Terms that count as "the criteria cite the registry's resolution source" (domain stems and names)
SOURCE_TERMS: dict[str, tuple[str, ...]] = {
    "cb": ("coinbase",),
    "lbma": ("lbma",),
    "gold:spot": (),
    "ar": ("argentinadatos", "bluelytics", "dolarhoy", "ambito"),
    "ust": ("home.treasury.gov", "treasury.gov", "fred.stlouisfed.org/series/dgs"),
    "silso": ("sidc.be", "silso"),
    "swpc": ("swpc.noaa.gov", "swpc", "noaa"),
    "kp": ("gfz.de", "gfz-potsdam.de", "gfz", "swpc.noaa.gov", "swpc"),
    "usgs": ("earthquake.usgs.gov", "usgs"),
    "launch": ("thespacedevs.com", "planet4589.org", "nextspaceflight.com", "launch library"),
    "bcb": ("ibge.gov.br", "bcb.gov.br", "ibge"),
}

# Reporting precision per family (03b 1.3)
TICKS = {
    "cb": 0.01,
    "lbma": 0.01,
    "gold": 0.01,
    "ar": 1.0,
    "ust": 0.01,
    "silso": 1.0,
    "swpc": 1.0,
    "kp": 0.0,
    "usgs": 1.0,
    "launch": 1.0,
    "bcb": 0.01,
}

# series families whose target is one value at one date (03b 3.1), and the widened market prefixes
POINT_PREFIXES = {"cb", "lbma", "gold", "ar", "ust", "silso", "swpc", "yf", "fred", "fx"}
MARKET_PREFIXES = {"yf", "fred", "fx"}
_MONTH_END = re.compile(r"\bend of " + _MON + r"\s+(\d{4})")
_ANY_EVENT = re.compile(r"\bwill (?:an?|any|at least one)\b.{0,40}\b(?:launch|earthquake|quake)\b")

# Families (= G2 classes)
FAMILY_OF = {
    "cb": "crypto",
    "lbma": "gold",
    "gold": "gold",
    "ar": "ar_blue",
    "ust": "ust",
    "silso": "sunspot",
    "swpc": "sunspot",
    "kp": "kp",
    "usgs": "usgs_count",
    "launch": "launches",
    "bcb": "ipca",
}


@dataclass
class Location:
    place: str | None
    lat: float | None
    lon: float | None
    radius_km: float | None
    min_magnitude: float | None


@dataclass
class Parse:
    series_id: str | None = None
    family: str | None = None
    target_kind: str | None = None  # point | window_max | window_count | period_value
    target: datetime | None = None  # point target (UTC)
    window: tuple[datetime, datetime] | None = None  # [start, end) UTC
    period: date | None = None  # IPCA reference month
    threshold: float | None = None
    direction: str | None = None  # above | below
    inclusive: bool | None = None
    tick: float = 0.0
    location: Location | None = None
    source_cited: bool = False
    confidence: str = "low"
    reasons: list[str] = field(default_factory=list)
    kp_source: str | None = None
    hourly: bool = False
    # series_patterns objects (that module is loaded by path, so its classes are not importable types here)
    market: Any = None  # MarketSeries for yf:/fred:/fx: series
    launch: Any = None  # LaunchScope for launch:orbital
    path_word: str | None = None  # set when a value question resolves on the path (-> defer)

    @property
    def prefix(self) -> str | None:
        return self.series_id.split(":")[0] if self.series_id else None


def normalize(text: str) -> str:
    t = _MARKDOWN_ESCAPE_RE.sub(r"\1", text or "")
    t = t.replace("’", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    return t.lower()


# ---------------------------------------------------------------------------------------------
# Series detection
# ---------------------------------------------------------------------------------------------


def detect_series(text: str, raw: str = "") -> tuple[list[str], list[str]]:
    """Return (candidate series ids, notes). ``raw`` is the un-lowercased text (equity tickers)."""
    c: list[str] = []
    notes: list[str] = []
    bases = sorted({CRYPTO_BASES[m.group(1)] for m in _CRYPTO_RE.finditer(text)})
    if bases and _CRYPTO_CTX.search(text) and not _CRYPTO_EXCL.search(text):
        if len(bases) == 1:
            c.append(f"cb:{bases[0]}-USD")
        else:
            notes.append(f"several crypto bases {bases}")
            c += [f"cb:{b}-USD" for b in bases]
    if _GOLD.search(text) and not _GOLD_EXCL.search(text):
        if _LBMA_CTX.search(text):
            c.append("lbma:gold_pm")
        elif _GOLD_SPOT_CTX.search(text):
            c.append("gold:spot")
    if _BLUE.search(text) and _ARG.search(text):
        c.append("ar:blue")
    if not _UST_EXCL.search(text) and not _UST_NOT_US.search(text):
        tenors = {int(m.group(1) or m.group(2) or m.group(3)) for m in _UST.finditer(text)}
        tenors &= {1, 2, 3, 5, 7, 10, 20, 30}
        if len(tenors) == 1:
            c.append(f"ust:{tenors.pop()}")
        elif len(tenors) > 1:
            notes.append(f"several tenors {sorted(tenors)}")
            c += [f"ust:{t}" for t in sorted(tenors)]
    if _SUNSPOT.search(text):
        if _SUNSPOT_V2.search(text):
            notes.append("sunspot monthly/smoothed is v2")
        elif _NOAA.search(text):
            c.append("swpc:ssn")
        else:
            c.append("silso:daily")
    if _KP.search(text) and _KP_CTX.search(text) and not _KP_EXCL.search(text):
        c.append("kp:max")
    if _QUAKE.search(text) and _QUAKE_MAG.search(text) and _QUAKE_LOC.search(text):
        if _QUAKE_EXCL.search(text):
            notes.append("largest-magnitude quake questions are v2")
        else:
            c.append("usgs:count")
    if _LAUNCH.search(text) and not _LAUNCH_EXCL.search(text) and not sp.LAUNCH_NOT_COUNT.search(text):
        c.append("launch:orbital")
    if _IPCA.search(text) and _IPCA_CTX.search(text):
        if _IPCA_EXCL.search(text):
            notes.append("12-month / IPCA-15 is v2")
        else:
            c.append("bcb:ipca")
    for ms in sp.detect_market(raw or text, text):
        # gold futures/spot stay with the gold rows (gold:spot is served by the GC=F proxy)
        if ms.series_id not in c and not (ms.symbol == "GC=F" and any(x.startswith(("gold", "lbma")) for x in c)):
            c.append(ms.series_id)
    return c, notes


def market_series(text: str, raw: str, sid: str):
    return next((m for m in sp.detect_market(raw or text, text) if m.series_id == sid), None)


# ---------------------------------------------------------------------------------------------
# Dates, times, windows
# ---------------------------------------------------------------------------------------------

_DATE_MDY = re.compile(_MON + r"\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?")
_DATE_DMY = re.compile(r"\b(\d{1,2})\s+" + _MON + r"\s+(\d{4})")
_DATE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MONTH_YEAR = re.compile(r"\b" + _MON + r"\s+(\d{4})\b")
_TIME = re.compile(
    r"\b(\d{1,2})(?::(\d{2}))\s*(am|pm)?\s*(utc|gmt|et|est|edt|ct|pt|bst|art)?\b|\b(\d{1,2})\s*(am|pm)\s*(utc|gmt|et|est|edt|ct|pt|bst|art)?\b"
)
TZ = {
    "utc": UTC,
    "gmt": UTC,
    "et": ZoneInfo("America/New_York"),
    "est": ZoneInfo("America/New_York"),
    "edt": ZoneInfo("America/New_York"),
    "ct": ZoneInfo("America/Chicago"),
    "pt": ZoneInfo("America/Los_Angeles"),
    "bst": LONDON,
    "art": ZoneInfo("America/Argentina/Buenos_Aires"),
}


@dataclass
class _DateHit:
    start: int
    end: int
    d: date | None
    month: int
    day: int
    year: int | None


def find_dates(text: str, default_year: int) -> list[_DateHit]:
    hits: list[_DateHit] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= x or a >= y for x, y in taken)

    for m in _DATE_ISO.finditer(text):
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            continue
        hits.append(_DateHit(m.start(), m.end(), d, d.month, d.day, d.year))
        taken.append((m.start(), m.end()))
    for m in _DATE_DMY.finditer(text):
        if free(m.start(), m.end()):
            hits.append(_DateHit(m.start(), m.end(), None, MONTHS[m.group(2)[:3]], int(m.group(1)), int(m.group(3))))
            taken.append((m.start(), m.end()))
    for m in _DATE_MDY.finditer(text):
        if free(m.start(), m.end()):
            y = int(m.group(3)) if m.group(3) else None
            hits.append(_DateHit(m.start(), m.end(), None, MONTHS[m.group(1)[:3]], int(m.group(2)), y))
            taken.append((m.start(), m.end()))
    hits.sort(key=lambda h: h.start)
    # a date without a year takes the year of the next date that has one ("December 18 and December 24, 2026")
    for i, h in enumerate(hits):
        if h.year is None:
            nxt = next((x.year for x in hits[i + 1 :] if x.year), None)
            h.year = nxt or default_year
        try:
            h.d = h.d or date(h.year, h.month, h.day)
        except ValueError:
            h.d = None
    return [h for h in hits if h.d]


def find_time(text: str) -> tuple[int, int, tzinfo] | None:
    for m in _TIME.finditer(text):
        if m.group(1) is not None:
            hh, mm, ap, tz = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
        else:
            hh, mm, ap, tz = int(m.group(5)), 0, m.group(6), m.group(7)
        if ap == "pm" and hh < 12:
            hh += 12
        if ap == "am" and hh == 12:
            hh = 0
        if hh > 23 or mm > 59:
            continue
        return hh, mm, TZ.get(tz or "utc", UTC)
    return None


_WINDOW_BETWEEN = re.compile(r"between\s+(?P<a>.{3,40}?)\s+and\s+(?P<b>.{3,40}?)(?=[,.?;)]|\s|$)")
_WINDOW_FROM = re.compile(r"from\s+(?P<a>.{3,40}?)\s+(?P<op>to|through|until|thru)\s+(?P<b>.{3,40}?)(?=[,.?;)]|\s|$)")
_WEEK_OF = re.compile(r"in the week of\s+")
_SHORT_RANGE = re.compile(_MON + r"\s*(\d{1,2})\s*-\s*(?:" + _MON + r"\s*)?(\d{1,2})(?:,?\s+(\d{4}))?\b")


def find_window(text: str, dates: list[_DateHit]) -> tuple[date, date, bool] | None:
    """(first day, last day, last-day-inclusive) for 'between D1 and D2' / 'from D1 to D2' / 'week of D'."""
    for i in range(len(dates) - 1):
        a, b = dates[i], dates[i + 1]
        mid = text[a.end : b.start]
        before = text[max(0, a.start - 12) : a.start]
        # find_dates returns only hits whose date resolved.
        assert a.d is not None and b.d is not None
        if re.fullmatch(r"\s*(and|to|through|thru|until|-)\s*", mid) and re.search(r"(between|from)\s*$", before):
            exclusive = bool(re.search(r"\b(before)\s*$", text[max(0, b.start - 10) : b.start])) or bool(
                re.match(r"\s*\(exclusive\)", text[b.end : b.end + 14])
            )
            return a.d, b.d, not exclusive
        if re.fullmatch(r"\s*(and\s+)?before\s*", mid) and re.search(r"(between|from|after)\s*$", before):
            return a.d, b.d, False
    m = _WEEK_OF.search(text)
    if m:
        for h in dates:
            if h.d is not None and h.start >= m.end() and h.start - m.end() < 3:
                return h.d, h.d + timedelta(days=6), True
    return None


_HALF_MONTH = re.compile(r"\b(first|second) half of " + _MON + r"\s+(\d{4})")


def find_short_range(text: str, default_year: int) -> tuple[date, date, bool] | None:
    """Card-title ranges: 'Jul 12-24', 'Sep 3-4', 'Oct30-Nov13', 'the second half of November 2026' (inclusive)."""
    h = _HALF_MONTH.search(text)
    if h:
        y, mo = int(h.group(3)), MONTHS[h.group(2)[:3]]
        end = (date(y + mo // 12, mo % 12 + 1, 1) - timedelta(days=1)).day
        return (
            (date(y, mo, 1), date(y, mo, 15), True)
            if h.group(1) == "first"
            else (date(y, mo, 16), date(y, mo, end), True)
        )
    m = _SHORT_RANGE.search(text)
    if not m:
        return None
    y = int(m.group(5)) if m.group(5) else default_year
    m1 = MONTHS[m.group(1)[:3]]
    m2 = MONTHS[m.group(3)[:3]] if m.group(3) else m1
    try:
        a, b = date(y, m1, int(m.group(2))), date(y, m2, int(m.group(4)))
    except ValueError:
        return None
    return (a, b, True) if b >= a else None


# ---------------------------------------------------------------------------------------------
# Threshold (binary)
# ---------------------------------------------------------------------------------------------

_INC_ABOVE = [
    "greater than or equal to",
    "at or above",
    "no less than",
    "at least",
    "or more",
    "or higher",
    "or above",
    "≥",
    ">=",
]
_STR_ABOVE = ["exceeding", "exceeds", "exceed", "greater than", "higher than", "more than", "above", "over", ">"]
_INC_BELOW = [
    "less than or equal to",
    "at or below",
    "no more than",
    "at most",
    "or less",
    "or lower",
    "or below",
    "≤",
    "<=",
]
_STR_BELOW = ["fewer than", "lower than", "less than", "below", "under", "<"]
_OPS = {
    **{o: ("above", True) for o in _INC_ABOVE},
    **{o: ("above", False) for o in _STR_ABOVE},
    **{o: ("below", True) for o in _INC_BELOW},
    **{o: ("below", False) for o in _STR_BELOW},
}
_POSTFIX = {"or more", "or higher", "or above", "or less", "or lower", "or below"}
_OP_ALT = "|".join(re.escape(o) for o in sorted(_OPS, key=len, reverse=True))
_NUM = r"(?:us)?\$?\s*(?P<num>\d[\d,]*\.?\d*|\.\d+)\s*(?P<mult>k\b|thousand|million|m\b|bn\b|billion|%|percent|bps|basis points)?"
_PREFIX_RE = re.compile(r"(?<![a-z])(?P<op>" + _OP_ALT + r")\s*(?:a\s+(?:value|price|level)\s+of\s+)?" + _NUM)
_POSTFIX_RE = re.compile(
    _NUM + r"\s*(?:[a-z+]+\s+){0,3}?(?P<op>or more|or higher|or above|or less|or lower|or below)\b"
)
_MULT = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "bn": 1e9, "billion": 1e9}


def _num(m: re.Match) -> float:
    v = float(m.group("num").replace(",", ""))
    mult = (m.group("mult") or "").strip()
    if mult in ("bps", "basis points"):
        return v / 100.0
    return v * _MULT.get(mult, 1.0)


def find_threshold(text: str, date_spans: list[tuple[int, int]]) -> tuple[float, str, bool] | None:
    def ok(m: re.Match) -> bool:
        a, b = m.start("num"), m.end("num")
        return all(b <= x or a >= y for x, y in date_spans)

    cands = []
    for m in _POSTFIX_RE.finditer(text):
        if ok(m):
            cands.append((m.start(), _num(m), *_OPS[m.group("op")]))
    for m in _PREFIX_RE.finditer(text):
        if m.group("op") in _POSTFIX or not ok(m):
            continue
        cands.append((m.start(), _num(m), *_OPS[m.group("op")]))
    if not cands:
        return None
    cands.sort()
    _, v, direction, inc = cands[0]
    return v, direction, inc


# ---------------------------------------------------------------------------------------------
# Location (USGS)
# ---------------------------------------------------------------------------------------------

_COORD = re.compile(r"(-?\d+\.?\d*)\s*°?\s*([ns])?,\s*(-?\d+\.?\d*)\s*°?\s*([ew])?")
_RADIUS = re.compile(r"(\d+(?:\.\d+)?)\s*(km|kilomet\w*|mi\b|miles?)")
_PLACE = re.compile(
    r"(?:within\s+\d+(?:\.\d+)?\s*(?:km|kilomet\w*|mi|miles?)\s+(?:of|from)|near)\s+(?P<place>.+?)(?=\s+(?:between|from|during|on|by|over|in the|before|after|since)\b|[?.;(]|$)"
)
_MINMAG = re.compile(r"(?:\bm|magnitude)\s*(\d(?:\.\d+)?)\s*(\+|or (?:greater|higher|more|above))?")
_MINMAG_STRICT = re.compile(r"magnitude\s+(?:greater|higher|more|larger)\s+than\s+(\d(?:\.\d+)?)")


def parse_location(text: str, geocoder: Callable[[str], tuple[float, float] | None] | None) -> Location:
    radius = None
    m = _RADIUS.search(text)
    if m:
        radius = float(m.group(1)) * (1.609344 if m.group(2).startswith("mi") else 1.0)
    minmag = None
    ms = _MINMAG_STRICT.search(text)
    if ms:
        minmag = float(ms.group(1)) + 0.05  # USGS minmagnitude is inclusive; strict ">2.5" -> 2.55
    else:
        mm = _MINMAG.search(text)
        if mm:
            minmag = float(mm.group(1))
    lat = lon = None
    place = None
    mc = _COORD.search(text)
    if mc and ("°" in mc.group(0) or mc.group(2) or mc.group(4) or "." in mc.group(1)):
        lat, lon = float(mc.group(1)), float(mc.group(3))
        if mc.group(2) == "s":
            lat = -abs(lat)
        if mc.group(4) == "w":
            lon = -abs(lon)
    else:
        mp = _PLACE.search(text)
        if mp:
            place = mp.group("place").strip(" ,\"'")
            if geocoder:
                g = geocoder(place)
                if g:
                    lat, lon = g
    return Location(place, lat, lon, radius, minmag)


# ---------------------------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------------------------


def _parse_open_time(q: dict) -> datetime | None:
    v = q.get("open_time")
    if not v:
        return None
    if isinstance(v, datetime):
        return v.astimezone(UTC)
    return datetime.fromisoformat(str(v).replace("Z", "+00:00")).astimezone(UTC)


def classify(q: dict, geocoder: Callable[[str], tuple[float, float] | None] | None = None) -> Parse:
    raw_title = _MARKDOWN_ESCAPE_RE.sub(r"\1", q.get("title", "") or "")
    title = normalize(raw_title)
    criteria = normalize(" ".join(str(q.get(k) or "") for k in ("resolution_criteria", "fine_print")))
    text = f"{title}\n{criteria}"
    raw = (
        raw_title
        + "\n"
        + _MARKDOWN_ESCAPE_RE.sub(r"\1", " ".join(str(q.get(k) or "") for k in ("resolution_criteria", "fine_print")))
    )
    p = Parse()
    open_time = _parse_open_time(q)
    default_year = open_time.year if open_time else datetime.now(UTC).year

    urls = _URL_RE.findall(text)
    cands, notes = detect_series(text, raw)
    p.reasons += notes
    # registry-domain URLs disambiguate between candidates
    if len(cands) > 1 and urls:
        by_url = [
            c for c in cands if any(t in u for u in urls for t in SOURCE_TERMS.get(c.split(":")[0], ()) if "." in t)
        ]
        if len(by_url) == 1:
            cands = by_url
    if len(cands) != 1:
        p.reasons.append("no series" if not cands else f"ambiguous: {cands}")
        return p
    sid = cands[0]
    pre = sid.split(":")[0]
    point_family = pre in POINT_PREFIXES
    if point_family and sp.two_series_or_change(title):
        # a relative return, a spread between two series or a percent change: not this series' value
        p.reasons.append(f"two_series_or_change: {sid}")
        return p
    p.series_id = sid
    if pre in MARKET_PREFIXES:
        ms = market_series(text, raw, sid)
        assert ms is not None
        p.market = ms
        p.family = ms.family
        p.tick = ms.tick
        p.source_cited = not ms.proxy and any(t in text for t in ms.cite_terms)
    else:
        p.family = FAMILY_OF["gold" if sid == "gold:spot" else pre]
        p.tick = TICKS.get("gold" if sid == "gold:spot" else pre, 0.0)
        p.source_cited = any(t in text for t in SOURCE_TERMS.get("gold:spot" if sid == "gold:spot" else pre, ()))
    if pre == "kp":
        p.kp_source = "swpc" if _NOAA.search(text) else "gfz"

    # --- target -------------------------------------------------------------------------------
    t_dates = find_dates(title, default_year)
    c_dates = find_dates(criteria, default_year)
    if pre == "bcb":
        p.target_kind = "period_value"
        m = _MONTH_YEAR.search(title) or _MONTH_YEAR.search(criteria)
        if m:
            p.period = date(int(m.group(2)), MONTHS[m.group(1)[:3]], 1)
    elif pre in ("kp", "usgs", "launch"):
        p.target_kind = "window_max" if pre == "kp" else "window_count"
        win = (
            find_window(title, t_dates)
            or find_window(criteria, c_dates)
            or find_short_range(title, default_year)
            or find_short_range(criteria, default_year)
        )
        if pre == "launch":
            scope = sp.launch_scope(title) if sp.launch_scope(title).label != "all" else sp.launch_scope(text)
            if sp.launch_scope(text).cumulative and not scope.cumulative:
                scope = sp.LaunchScope(scope.provider, scope.rocket, scope.site, cumulative=True)
            p.launch = scope
            last = (t_dates or c_dates)[-1].d if (t_dates or c_dates) else None
            if win is None and last is not None and (scope.cumulative or re.search(r"\bon\s+" + _MON, title)):
                win = (last, last, True)  # "on D" (one UTC day) or "as of D"
            if win and scope.cumulative:
                win = (date(win[1].year, 1, 1), win[1], win[2])  # year-to-date: count from January 1
        if win:
            a, b, inc = win
            end = b + timedelta(days=1) if inc else b
            p.window = (
                datetime(a.year, a.month, a.day, tzinfo=UTC),
                datetime(end.year, end.month, end.day, tzinfo=UTC),
            )
    else:
        p.target_kind = "point"
        dates = t_dates or c_dates
        if not dates:
            me = _MONTH_END.search(title) or _MONTH_END.search(criteria)
            if me:
                y, mo = int(me.group(2)), MONTHS[me.group(1)[:3]]
                last_day = (date(y + mo // 12, mo % 12 + 1, 1) - timedelta(days=1)).day
                dates = [_DateHit(me.start(), me.end(), date(y, mo, last_day), mo, last_day, y)]
        pw = sp.path_dependent(title)
        if pw:
            p.path_word = pw
            p.reasons.append(f"path_dependent: {pw}")
        if dates:
            d = dates[-1].d
            tm = find_time(title) or find_time(criteria)
            assert d is not None
            if tm:
                hh, mm, tz = tm
                p.target = datetime(d.year, d.month, d.day, hh, mm, tzinfo=tz).astimezone(UTC)
                p.hourly = pre == "cb"
            elif pre == "cb":
                p.target = datetime(d.year, d.month, d.day, tzinfo=UTC) + timedelta(
                    days=1
                )  # close of the UTC daily candle
            elif pre in ("lbma", "gold") and sid != "gold:spot":
                p.target = datetime(d.year, d.month, d.day, 15, 0, tzinfo=LONDON).astimezone(UTC)
            else:  # ust, ar, silso, swpc: the dated value (business-day or UTC day D)
                p.target = datetime(d.year, d.month, d.day, tzinfo=UTC)

    # --- threshold (binary only) --------------------------------------------------------------
    is_binary = q.get("type") == "binary"
    if is_binary:
        spans_c = [(h.start, h.end) for h in c_dates]
        spans_t = [(h.start, h.end) for h in t_dates]
        thr = find_threshold(criteria, spans_c) or find_threshold(
            title, spans_t
        )  # explicit criteria override the title
        if thr:
            v, direction, inc = thr  # "close above" is strict by the op map ("above")
            p.threshold, p.direction, p.inclusive = v, direction, inc
        elif p.target_kind == "window_count" and _ANY_EVENT.search(title):
            p.threshold, p.direction, p.inclusive = (
                1.0,
                "above",
                True,
            )  # "will an orbital launch occur ..." = at least one

    # --- location -----------------------------------------------------------------------------
    if pre == "usgs":
        p.location = parse_location(text, geocoder)

    # --- confidence ---------------------------------------------------------------------------
    target_ok = (
        (p.target_kind == "point" and p.target is not None)
        or (p.target_kind in ("window_max", "window_count") and p.window is not None)
        or (p.target_kind == "period_value" and p.period is not None)
    )
    if pre == "usgs":
        loc = p.location
        target_ok = (
            target_ok
            and loc is not None
            and loc.lat is not None
            and loc.radius_km is not None
            and loc.min_magnitude is not None
        )
    thr_ok = (not is_binary) or p.threshold is not None
    if not target_ok:
        p.reasons.append("target not parsed")
    if not thr_ok:
        p.reasons.append("threshold not parsed")
    if target_ok and thr_ok:
        p.confidence = "high" if (p.source_cited and sid != "gold:spot") else "medium"
    return p
