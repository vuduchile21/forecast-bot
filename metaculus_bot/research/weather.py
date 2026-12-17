"""Weather adapter: ensemble evidence for temperature, precipitation and snow questions (edges-1 item 4; edge E).

E5 counted weather at 17-22% of MiniBench and ~10% of the seasonal, and nostream had no weather source at all.
The red team swapped E5's Open-Meteo (free tier "non-commercial", ambiguous for prize play; killed) for:

* **NOAA/NWS API** (api.weather.gov, public domain): the official deterministic gridpoint forecast, US only;
* **NOAA NOMADS GEFS** (public domain): 31 ensemble members, 0.5 degrees, to 16 days (``weather_sources``);
* **ECMWF open-data ENS** (CC-BY-4.0): the 51-member ensemble's mean and spread for 2 m temperature.

What this module does with them: read the question (``classify_weather_question``), turn each source's
member values for the question's window into a probability of the question's event and a few quantiles
(``member_probability`` / ``gaussian_probability``), and render ONE evidence block for the research prompt.
It never posts anything: the block is evidence the forecasters weigh like any other section (the locked plan:
"fed to the research prompt as evidence. Do not post them directly."). Because the research section is part
of the published comment, the ECMWF attribution CC-BY-4.0 requires rides in the block itself.

The classifier is deliberately narrow: it fires only on a named place, a window inside the ensembles' range
and a temperature/precipitation/snow variable, and it refuses climate/global/anomaly/tropical-cyclone/
seasonal questions and the usual false friends (Snowflake the company, "rain" inside "Ukraine").
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from statistics import NormalDist
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)

Variable = Literal["temp_max", "temp_min", "temp_mean", "precip", "snowfall", "snow_depth"]
Comparator = Literal[">", ">=", "<", "<="]

WEATHER_ENABLED_ENV = "WEATHER_ENABLED"
# Ensembles reach ~15 (ECMWF ENS) and ~16 (GEFS) days; past that the block would be climatology in disguise.
MAX_LEAD_DAYS = 15
ECMWF_ATTRIBUTION = (
    "Contains modified ECMWF open data (Copernicus/ECMWF, CC-BY-4.0, https://www.ecmwf.int/en/forecasts/datasets/"
    "open-data); ECMWF does not accept any liability for this use. NOAA NWS and NOMADS GEFS data: public domain."
)

# ------------------------------------------------------------------------------------------- places

# A small gazetteer so the common cases never need a geocoder (Nominatim is the fallback in the provider).
# Coordinates are the airport or park station most resolution sources use.
GAZETTEER: dict[str, tuple[float, float, str]] = {
    "new york": (40.779, -73.969, "US"),  # Central Park
    "new york city": (40.779, -73.969, "US"),
    "nyc": (40.779, -73.969, "US"),
    "central park": (40.779, -73.969, "US"),
    "manhattan": (40.779, -73.969, "US"),
    "los angeles": (33.938, -118.389, "US"),
    "chicago": (41.960, -87.932, "US"),
    "houston": (29.980, -95.360, "US"),
    "phoenix": (33.428, -112.004, "US"),
    "philadelphia": (39.873, -75.227, "US"),
    "san antonio": (29.544, -98.484, "US"),
    "san diego": (32.734, -117.183, "US"),
    "dallas": (32.898, -97.019, "US"),
    "austin": (30.183, -97.680, "US"),
    "san francisco": (37.620, -122.365, "US"),
    "seattle": (47.444, -122.314, "US"),
    "denver": (39.847, -104.656, "US"),
    "washington": (38.848, -77.034, "US"),
    "washington dc": (38.848, -77.034, "US"),
    "washington, d.c.": (38.848, -77.034, "US"),
    "boston": (42.361, -71.010, "US"),
    "miami": (25.788, -80.317, "US"),
    "atlanta": (33.630, -84.442, "US"),
    "minneapolis": (44.883, -93.229, "US"),
    "detroit": (42.231, -83.331, "US"),
    "las vegas": (36.072, -115.163, "US"),
    "salt lake city": (40.778, -111.969, "US"),
    "anchorage": (61.169, -149.983, "US"),
    "honolulu": (21.324, -157.929, "US"),
    "buffalo": (42.941, -78.736, "US"),
    "omaha": (41.310, -95.899, "US"),
    "death valley": (36.462, -116.867, "US"),  # Furnace Creek
    # Airport codes MiniBench titles use as shorthand (e.g. "SFO precipitation Thanksgiving").
    "sfo": (37.620, -122.365, "US"),
    "lax": (33.938, -118.389, "US"),
    "jfk": (40.639, -73.779, "US"),
    "lga": (40.779, -73.880, "US"),
    "ord": (41.960, -87.932, "US"),
    "dfw": (32.898, -97.019, "US"),
    "den": (39.847, -104.656, "US"),
    "sea": (47.444, -122.314, "US"),
    "atl": (33.630, -84.442, "US"),
    "bos": (42.361, -71.010, "US"),
    "mia": (25.788, -80.317, "US"),
    "phx": (33.428, -112.004, "US"),
    "dca": (38.848, -77.034, "US"),
    "london": (51.479, -0.449, "GB"),  # Heathrow
    "paris": (48.717, 2.384, "FR"),
    "berlin": (52.366, 13.502, "DE"),
    "madrid": (40.472, -3.561, "ES"),
    "rome": (41.800, 12.239, "IT"),
    "moscow": (55.833, 37.617, "RU"),
    "tokyo": (35.692, 139.750, "JP"),
    "beijing": (40.080, 116.585, "CN"),
    "shanghai": (31.198, 121.336, "CN"),
    "delhi": (28.567, 77.103, "IN"),
    "new delhi": (28.567, 77.103, "IN"),
    "mumbai": (19.089, 72.868, "IN"),
    "sydney": (-33.946, 151.177, "AU"),
    "melbourne": (-37.674, 144.843, "AU"),
    "toronto": (43.677, -79.631, "CA"),
    "montreal": (45.468, -73.741, "CA"),
    "vancouver": (49.194, -123.184, "CA"),
    "mexico city": (19.436, -99.072, "MX"),
    "sao paulo": (-23.627, -46.656, "BR"),
    "são paulo": (-23.627, -46.656, "BR"),
    "dubai": (25.253, 55.364, "AE"),
    "singapore": (1.368, 103.982, "SG"),
    "hong kong": (22.302, 114.174, "HK"),
    "seoul": (37.558, 126.794, "KR"),
}
US_STATES = frozenset(
    [
        "AL",
        "AK",
        "AZ",
        "AR",
        "CA",
        "CO",
        "CT",
        "DE",
        "FL",
        "GA",
        "HI",
        "ID",
        "IL",
        "IN",
        "IA",
        "KS",
        "KY",
        "LA",
        "ME",
        "MD",
        "MA",
        "MI",
        "MN",
        "MS",
        "MO",
        "MT",
        "NE",
        "NV",
        "NH",
        "NJ",
        "NM",
        "NY",
        "NC",
        "ND",
        "OH",
        "OK",
        "OR",
        "PA",
        "RI",
        "SC",
        "SD",
        "TN",
        "TX",
        "UT",
        "VT",
        "VA",
        "WA",
        "WV",
        "WI",
        "WY",
        "DC",
    ]
)


@dataclass(frozen=True)
class WeatherQuery:
    variable: Variable
    place: str
    start: date
    end: date
    threshold: float | None  # in ``unit``
    comparator: Comparator
    unit: str  # "F", "C", "in", "mm", "cm"
    lat: float | None = None
    lon: float | None = None
    country: str | None = None

    @property
    def is_us(self) -> bool:
        return self.country == "US"


# ------------------------------------------------------------------------------------------- classifier

_SNOW_RE = re.compile(r"\b(?:snow(?:fall|s|ing|ed|y)?|snow\s+depth|inches\s+of\s+snow)\b", re.IGNORECASE)
_SNOW_DEPTH_RE = re.compile(r"\bsnow\s+depth\b|\bon\s+the\s+ground\b|\bsnow\s+cover\b", re.IGNORECASE)
_RAIN_RE = re.compile(r"\b(?:rain(?:fall|s|ing|ed|y)?|precipitation)\b", re.IGNORECASE)
_TEMP_RE = re.compile(
    r"\b(?:temperature|temperatures|(?:high|low|max|min|maximum|minimum)\s+temps?\b|degrees?\s*(?:f|c|fahrenheit|celsius)\b)|°\s*[fc]\b|\b\d+\s*°",
    re.IGNORECASE,
)
_MIN_RE = re.compile(
    r"\b(?:low(?:est)?\s+temperature|minimum\s+temperature|overnight\s+low|low\s+of|daily\s+low)\b", re.I
)
_MEAN_RE = re.compile(r"\b(?:average|mean)\s+(?:daily\s+)?temperature\b", re.IGNORECASE)
_EXCLUDE_RE = re.compile(
    r"\b(?:global|worldwide|world\s+average|anomal(?:y|ies)|climate|el\s+ni[ñn]o|la\s+ni[ñn]a|enso|sea\s+ice|"
    r"sea\s+surface|ocean|hurricane|tropical\s+storm|typhoon|cyclone|tornado(?:es)?|wildfire|"
    r"snowflake|stock|shares|ticker|nasdaq|nyse|warmest\s+year|hottest\s+year|on\s+record\s+for\s+the\s+year|"
    r"monthly\s+average|annual|season(?:al)?\s+total|noaa\s+(?:ranks|report)|copernicus\s+report)\b",
    re.IGNORECASE,
)
_MONTHS = {
    m: i + 1
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    )
}
_DATE_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:\s*[-\u2013]\s*(\d{1,2})\b)?"
    r"(?:,?\s*(\d{4}))?",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
_HOLIDAYS = {"christmas day": (12, 25), "christmas eve": (12, 24), "new year's day": (1, 1), "new year's eve": (12, 31)}
_THRESHOLD_RE = re.compile(
    r"(?P<cmp>at\s+least|more\s+than|greater\s+than|higher\s+than|above|over|exceed(?:s|ing)?|reach(?:es)?|"
    r"below|under|less\s+than|lower\s+than|fewer\s+than|at\s+most|no\s+more\s+than)?\s*"
    r"(?P<num>-?\d+(?:\.\d+)?)\s*"
    r"(?P<unit>°\s*f\b|°\s*c\b|°|degrees?\s+(?:f(?:ahrenheit)?|c(?:elsius)?)\b|degrees?\b|inch(?:es)?\b|in\.|\"|"
    r"mm\b|millimet(?:er|re)s?\b|cm\b|centimet(?:er|re)s?\b)"
    r"(?P<post>\s+or\s+(?:more|higher|greater|above|less|lower|below))?",
    re.IGNORECASE,
)
_PLACE_RE = re.compile(
    r"\b(?:in|at|for|over|across)\s+((?:the\s+)?[A-Z][\w.'\-]*(?:\s+[A-Z][\w.'\-]*){0,3})(?:,\s*([A-Z]{2})\b)?"
)


_CITY_STATE_RE = re.compile(r"\b([A-Z][\w.'\-]*(?:\s+[A-Z][\w.'\-]*){0,3}),\s*([A-Z]{2})\b")
_QUESTION_WORDS = frozenset({"Will", "Does", "Did", "Is", "Has", "Can", "Could", "Would", "Should", "In", "At"})


def _parse_dates(text: str, today: date) -> list[date]:
    out: list[date] = []
    for m in _ISO_DATE_RE.finditer(text):
        try:
            out.append(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            continue
    for m in _DATE_RE.finditer(text):
        month = _MONTHS[m.group(1)[:3].lower()]
        year = int(m.group(4)) if m.group(4) else today.year
        days = [int(m.group(2))] + ([int(m.group(3))] if m.group(3) else [])
        for day in days:
            try:
                d = date(year, month, day)
            except ValueError:
                continue
            if not m.group(4) and d < today - timedelta(days=30):
                d = date(year + 1, month, d.day)
            out.append(d)
    lowered = text.lower()
    if "thanksgiving" in lowered:  # US: the fourth Thursday of November
        first = date(today.year, 11, 1)
        d = first + timedelta(days=(3 - first.weekday()) % 7 + 21)
        out.append(d if d >= today - timedelta(days=1) else d.replace(year=today.year + 1))
    for name, (month, day) in _HOLIDAYS.items():
        if name in lowered:
            d = date(today.year, month, day)
            out.append(d if d >= today - timedelta(days=1) else date(today.year + 1, month, day))
    return sorted(set(out))


def _gazetteer_match(text: str) -> tuple[str, tuple[float, float, str]] | None:
    lowered = text.lower()
    for name in sorted(GAZETTEER, key=len, reverse=True):
        # an airport code counts only in capitals ("SFO"), never the word "sea" or "den"
        is_code = len(name) == 3 and name.isalpha()
        hit = re.search(rf"\b{name.upper()}\b", text) if is_code else re.search(rf"\b{re.escape(name)}\b", lowered)
        if hit:
            return name, GAZETTEER[name]
    return None


def _resolve_place(text: str) -> tuple[str, tuple[float, float, str]] | None:
    found = _gazetteer_match(text)
    if found is not None:
        return found
    for m in _CITY_STATE_RE.finditer(text):
        if m.group(2) in US_STATES:
            words = m.group(1).split()
            while words and words[0] in _QUESTION_WORDS:
                words = words[1:]
            if words:
                return f"{' '.join(words)}, {m.group(2)}", (math.nan, math.nan, "US")
    m = _PLACE_RE.search(text)
    if m:
        place = m.group(1).removeprefix("the ").strip()
        if place.split()[0].lower()[:3] in _MONTHS:  # "for December" is a date, not a place
            return None
        state = m.group(2)
        country = "US" if state in US_STATES else None
        label = f"{place}, {state}" if state else place
        return label, (math.nan, math.nan, country or "")
    return None


def _variable(text: str) -> Variable | None:
    if _SNOW_RE.search(text):
        return "snow_depth" if _SNOW_DEPTH_RE.search(text) else "snowfall"
    if _RAIN_RE.search(text):
        return "precip"
    if _TEMP_RE.search(text):
        if _MIN_RE.search(text):
            return "temp_min"
        return "temp_mean" if _MEAN_RE.search(text) else "temp_max"
    return None


_CMP_WORDS: dict[str, Comparator] = {
    "at least": ">=",
    "more than": ">",
    "greater than": ">",
    "higher than": ">",
    "above": ">",
    "over": ">",
    "exceed": ">",
    "exceeds": ">",
    "exceeding": ">",
    "reach": ">=",
    "reaches": ">=",
    "below": "<",
    "under": "<",
    "less than": "<",
    "lower than": "<",
    "fewer than": "<",
    "at most": "<=",
    "no more than": "<=",
}


def _unit_token(raw: str, variable: Variable, us: bool) -> str | None:
    u = raw.lower().replace(" ", "")
    if u.startswith(("°f", "degreef", "degreesf")) or u in ("degreesfahrenheit", "degreefahrenheit"):
        return "F"
    if u.startswith(("°c", "degreec", "degreesc")) or "celsius" in u:
        return "C"
    if u in ("°", "degree", "degrees"):
        return "F" if us else "C"
    if u.startswith("inch") or u in ("in.", '"'):
        return "in"
    if u.startswith(("mm", "millimet")):
        return "mm"
    if u.startswith(("cm", "centimet")):
        return "cm"
    return None


def _threshold(text: str, variable: Variable, us: bool) -> tuple[float | None, Comparator, str]:
    temp = variable.startswith("temp")
    for m in _THRESHOLD_RE.finditer(text):
        unit = _unit_token(m.group("unit"), variable, us)
        if unit is None or (temp != (unit in ("F", "C"))):
            continue
        cmp_word = re.sub(r"\s+", " ", (m.group("cmp") or "").lower())
        comparator: Comparator = _CMP_WORDS.get(cmp_word, ">=")
        post = (m.group("post") or "").lower()
        if any(w in post for w in ("more", "higher", "greater", "above")):
            comparator = ">="
        elif any(w in post for w in ("less", "lower", "below")):
            comparator = "<="
        return float(m.group("num")), comparator, unit
    if variable in ("snowfall", "precip"):
        # "Will it snow/rain": measurable, the NWS convention (0.1 in snow, 0.01 in precipitation).
        return (0.1 if variable == "snowfall" else 0.01), ">=", "in"
    if variable == "snow_depth":
        return 1.0, ">=", "in"
    return None, ">", "F" if us else "C"


def classify_weather_question(
    title: str,
    resolution_criteria: str = "",
    fine_print: str = "",
    *,
    now: datetime,
    resolve_date: date | None = None,
) -> WeatherQuery | None:
    """A temperature / precipitation / snow question at a named place inside the ensembles' range, or None."""
    text = f"{title}\n{resolution_criteria}"
    if _EXCLUDE_RE.search(text):
        return None
    variable = _variable(title) or _variable(text)
    if variable is None:
        return None
    place = _resolve_place(title) or _resolve_place(text)
    if place is None:
        return None
    label, (lat, lon, country) = place
    today = now.date()
    dates = _parse_dates(title, today) or _parse_dates(text, today)
    if dates and dates[-1] < today - timedelta(days=1):
        dates = []  # a window already over is not this question's window
    if dates:
        start, end = dates[0], dates[-1]
    elif resolve_date is not None:
        start, end = today, resolve_date
    else:
        return None
    if start > today + timedelta(days=MAX_LEAD_DAYS) or end < today or (end - start).days > MAX_LEAD_DAYS:
        return None
    us = country == "US"
    threshold, comparator, unit = _threshold(f"{title}\n{resolution_criteria}\n{fine_print}", variable, us)
    return WeatherQuery(
        variable=variable,
        place=label,
        start=max(start, today),
        end=min(end, today + timedelta(days=MAX_LEAD_DAYS)),
        threshold=threshold,
        comparator=comparator,
        unit=unit,
        lat=None if math.isnan(lat) else lat,
        lon=None if math.isnan(lon) else lon,
        country=country or None,
    )


# ------------------------------------------------------------------------------------------- units


def from_kelvin(k: float, unit: str) -> float:
    c = k - 273.15
    return c * 9 / 5 + 32 if unit == "F" else c


def from_celsius(c: float, unit: str) -> float:
    return c * 9 / 5 + 32 if unit == "F" else c


def from_mm(mm: float, unit: str) -> float:
    return {"in": mm / 25.4, "cm": mm / 10.0}.get(unit, mm)


def temp_spread_to_unit(spread_c: float, unit: str) -> float:
    return spread_c * 9 / 5 if unit == "F" else spread_c


# ------------------------------------------------------------------------------------------- ensembles


@dataclass(frozen=True)
class MemberEvidence:
    """Window aggregates per ensemble member, already in the question's unit."""

    source: str
    values: tuple[float, ...]
    run: str
    note: str = ""


@dataclass(frozen=True)
class GaussianEvidence:
    """An ensemble summarized by mean and spread (ECMWF em/es), already in the question's unit."""

    source: str
    mean: float
    spread: float
    run: str
    note: str = ""


@dataclass(frozen=True)
class DeterministicEvidence:
    source: str
    value: float | None
    pop_pct: float | None = None
    note: str = ""


@dataclass
class WeatherEvidence:
    query: WeatherQuery
    members: list[MemberEvidence] = field(default_factory=list)
    gaussians: list[GaussianEvidence] = field(default_factory=list)
    deterministic: list[DeterministicEvidence] = field(default_factory=list)
    unavailable: list[str] = field(default_factory=list)


def _holds(value: float, threshold: float, comparator: Comparator) -> bool:
    return {
        ">": value > threshold,
        ">=": value >= threshold,
        "<": value < threshold,
        "<=": value <= threshold,
    }[comparator]


def member_probability(values: tuple[float, ...] | list[float], threshold: float, comparator: Comparator) -> float:
    """Share of members meeting the event, shrunk toward 1/2 by half a member (never exactly 0 or 1)."""
    n = len(values)
    if n == 0:
        raise ValueError("no members")
    k = sum(_holds(v, threshold, comparator) for v in values)
    return (k + 0.5) / (n + 1)


# Point-vs-grid and model error added to an ensemble spread before reading a probability off it (dressing).
DRESSING_SD_C = 1.5


def gaussian_probability(mean: float, spread: float, threshold: float, comparator: Comparator, *, unit: str) -> float:
    sd = math.hypot(spread, temp_spread_to_unit(DRESSING_SD_C, unit))
    below = NormalDist(mean, max(sd, 1e-6)).cdf(threshold)
    p = below if comparator in ("<", "<=") else 1.0 - below
    return min(0.99, max(0.01, p))


def quantiles(values: tuple[float, ...] | list[float]) -> dict[int, float]:
    arr = np.asarray(values, dtype=float)
    return {q: float(np.percentile(arr, q)) for q in (10, 50, 90)}


def aggregate_window(variable: Variable, series: list[tuple[datetime, float]], start: date, end: date) -> float | None:
    """One member's window aggregate from its (valid time, value) series, values already in the question unit.

    temp_max: the highest value in the window; temp_min: the lowest; temp_mean: the mean; precip/snowfall: the sum of
    per-interval amounts; snow_depth: the last value. None when the window has no point.
    """
    pts = [v for t, v in series if start <= t.date() <= end and math.isfinite(v)]
    if not pts:
        return None
    if variable == "temp_max":
        return max(pts)
    if variable == "temp_min":
        return min(pts)
    if variable == "temp_mean":
        return float(np.mean(pts))
    if variable == "snow_depth":
        return pts[-1]
    return float(sum(pts))


# ------------------------------------------------------------------------------------------- rendering

_VARIABLE_LABEL = {
    "temp_max": "daily maximum temperature (highest in the window)",
    "temp_min": "daily minimum temperature (lowest in the window)",
    "temp_mean": "mean temperature over the window",
    "precip": "total precipitation over the window",
    "snowfall": "total snowfall over the window",
    "snow_depth": "snow depth at the end of the window",
}


def _fmt(v: float, unit: str) -> str:
    return f"{v:.0f}°{unit}" if unit in ("F", "C") else f"{v:.2f} {unit}"


def _member_lines(ev: WeatherEvidence, probs: list[float]) -> list[str]:
    q = ev.query
    lines = []
    for m in ev.members:
        qs = quantiles(m.values)
        line = f"- {m.source}, run {m.run}, {len(m.values)} members:"
        if q.threshold is not None:
            p = member_probability(m.values, q.threshold, q.comparator)
            probs.append(p)
            k = sum(_holds(v, q.threshold, q.comparator) for v in m.values)
            line += f" P(event) ≈ {p:.2f} ({k}/{len(m.values)} members);"
        line += f" median {_fmt(qs[50], q.unit)}, 10-90% {_fmt(qs[10], q.unit)} to {_fmt(qs[90], q.unit)}"
        lines.append(line + (f" ({m.note})" if m.note else ""))
    return lines


def _gaussian_lines(ev: WeatherEvidence, probs: list[float]) -> list[str]:
    q = ev.query
    lines = []
    for g in ev.gaussians:
        line = f"- {g.source}, run {g.run}: mean {_fmt(g.mean, q.unit)}, spread {g.spread:.1f}°{q.unit}"
        if q.threshold is not None:
            p = gaussian_probability(g.mean, g.spread, q.threshold, q.comparator, unit=q.unit)
            probs.append(p)
            line += f"; P(event) ≈ {p:.2f} (normal, spread dressed by {DRESSING_SD_C}°C for point-vs-grid error)"
        lines.append(line + (f" ({g.note})" if g.note else ""))
    return lines


def _deterministic_lines(ev: WeatherEvidence) -> list[str]:
    lines = []
    for d in ev.deterministic:
        parts = [f"- {d.source} (deterministic):"]
        if d.value is not None:
            parts.append(_fmt(d.value, ev.query.unit))
        if d.pop_pct is not None:
            parts.append(f"max chance of precipitation {d.pop_pct:.0f}%")
        if len(parts) > 1:
            lines.append(" ".join(parts) + (f" ({d.note})" if d.note else ""))
    return lines


def render_weather_block(ev: WeatherEvidence, now: datetime) -> str:
    """The evidence block, or "" when no source produced anything."""
    q = ev.query
    if not (ev.members or ev.gaussians or any(d.value is not None or d.pop_pct is not None for d in ev.deterministic)):
        return ""
    event = f"{q.comparator} {_fmt(q.threshold, q.unit)}" if q.threshold is not None else "(no threshold read)"
    where = q.place + (f" ({q.lat:.2f}, {q.lon:.2f})" if q.lat is not None and q.lon is not None else "")
    lines = [
        "## Weather ensemble evidence (computed from forecast models; evidence, not a forecast)",
        f"_Read as: {_VARIABLE_LABEL[q.variable]} at {where}, {q.start.isoformat()} to {q.end.isoformat()}, event "
        f"{event}. Retrieved {now.astimezone(UTC).strftime('%Y-%m-%dT%H:%MZ')}. Check this reading against the "
        "resolution criteria (station, units, local-day boundaries) before using any number below._",
    ]
    probs: list[float] = []
    lines += _member_lines(ev, probs)
    lines += _gaussian_lines(ev, probs)
    lines += _deterministic_lines(ev)
    if len(probs) > 1:
        lines.append(f"- Equal-weight average of the ensemble probabilities above: {float(np.mean(probs)):.2f}")
    if ev.unavailable:
        lines.append(f"- Not available this run: {', '.join(ev.unavailable)}")
    lines.append(
        "_Caveats: model grid points (0.25-0.5 degrees) are not the resolving station; 6-hourly model output "
        "understates daily extremes by about 1-2°C; ensembles are under-dispersive at short leads._"
    )
    lines.append(f"_Attribution: {ECMWF_ATTRIBUTION}_")
    return "\n".join(lines)
