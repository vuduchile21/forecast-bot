"""M2 series registry (03b section 2): one fetcher per source, all network behind ``HttpClient``.

Every fetcher takes ``as_of`` and keeps only observations published at or before it (the leakage
rule of 03b section 6), returns oldest-first values, and raises ``SeriesFetchError`` on any
failure; the forecaster turns that into a defer, never a missed question.

Implemented (endpoint paths from the providers' own docs, 03b section 2; none probed live from
the sandbox, which cannot reach these hosts):
  Coinbase Exchange candles, ArgentinaDatos blue, US Treasury par-yield CSV with FRED DGS{N}
  fallback (through nostream's ts_fetch), SILSO daily + EISN, GFZ Kp, USGS fdsnws query/count,
  Launch Library 2 launches, Nominatim geocoding.
Not implemented (03b marks them UNVERIFIED): LBMA gold PM JSON, BCB/Focus IPCA. Their classes
classify but defer to the LLM with reason ``no_fetcher``.

Transport: ``RequestsHttpClient`` rides nostream's ts_fetch HTTP seam (politeness gate, project
User-Agent, timeout), the existing transport for series data (AGENTS.md: no hand-rolled client).
Tests inject a fake ``HttpClient``.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Protocol

import numpy as np

from metaculus_bot.quant import series_patterns as sp
from metaculus_bot.research import ts_fetch

logger = logging.getLogger(__name__)


class SeriesFetchError(Exception):
    """A fetch failed, returned nothing usable, or would leak post-as_of data."""


class HttpClient(Protocol):
    def get_bytes(self, url: str, params: Mapping[str, str] | None = None) -> bytes: ...


class RequestsHttpClient:
    """The production transport: nostream's ts_fetch seam (politeness + project UA + status check)."""

    def get_bytes(self, url: str, params: Mapping[str, str] | None = None) -> bytes:
        try:
            return ts_fetch._http_get(url, dict(params or {}))
        except ts_fetch.FetchError as exc:
            raise SeriesFetchError(str(exc)) from exc


def _json(client: HttpClient, url: str, params: Mapping[str, str] | None = None) -> Any:
    try:
        return json.loads(client.get_bytes(url, params).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise SeriesFetchError(f"bad JSON from {url}: {type(exc).__name__}") from exc


@dataclass(frozen=True)
class Series:
    """Oldest-first observations with their UTC timestamps (publication-safe as of ``as_of``)."""

    times: tuple[datetime, ...]
    values: np.ndarray
    source_url: str
    step: timedelta

    @property
    def last_time(self) -> datetime:
        return self.times[-1]

    @property
    def last_value(self) -> float:
        return float(self.values[-1])

    def __post_init__(self) -> None:
        if len(self.times) != len(self.values) or len(self.times) < 3:
            raise SeriesFetchError("series too short")


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------------------- crypto

COINBASE_CANDLES = "https://api.exchange.coinbase.com/products/{product}/candles"


def fetch_coinbase(client: HttpClient, product: str, as_of: datetime, *, hourly: bool) -> Series:
    """Candle closes; a candle counts only once it has closed (time + granularity <= as_of)."""
    gran = 3600 if hourly else 86400
    n_calls = 8 if hourly else 4  # 2160 hourly / ~1095 daily candles, 300 per call
    end = as_of
    rows: dict[int, float] = {}
    url = COINBASE_CANDLES.format(product=product)
    for _ in range(n_calls):
        start = end - timedelta(seconds=gran * 300)
        data = _json(client, url, {"granularity": str(gran), "start": _iso(start), "end": _iso(end)})
        if not isinstance(data, list):
            raise SeriesFetchError("coinbase: unexpected payload")
        for row in data:
            t, close = int(row[0]), float(row[4])
            if t + gran <= as_of.timestamp():
                rows[t] = close
        end = start
    if not rows:
        raise SeriesFetchError("coinbase: no closed candles")
    keys = sorted(rows)
    return Series(
        times=tuple(datetime.fromtimestamp(k + gran, tz=UTC) for k in keys),  # value observed at candle close
        values=np.array([rows[k] for k in keys]),
        source_url=url,
        step=timedelta(seconds=gran),
    )


# --------------------------------------------------------------------------------------- FX

ARGENTINADATOS_BLUE = "https://api.argentinadatos.com/v1/cotizaciones/dolares/blue"


def fetch_argentina_blue(client: HttpClient, as_of: datetime) -> Series:
    """``venta`` per business day; 400 calendar days only (post-April-2025 regime, 03b section 2)."""
    data = _json(client, ARGENTINADATOS_BLUE)
    if not isinstance(data, list):
        raise SeriesFetchError("argentinadatos: unexpected payload")
    floor = (as_of - timedelta(days=400)).date()
    rows: dict[date, float] = {}
    for row in data:
        try:
            d = date.fromisoformat(str(row["fecha"])[:10])
            v = float(row["venta"])
        except (KeyError, ValueError, TypeError):
            continue
        # a day's quote is final at the end of that Buenos Aires day (UTC-3)
        published = datetime(d.year, d.month, d.day, 23, 59, tzinfo=UTC) + timedelta(hours=3)
        if floor <= d and published <= as_of + timedelta(hours=6):  # intraday latest quote counts as of today
            rows[d] = v
    return _daily_series(rows, ARGENTINADATOS_BLUE, hour=21)


# --------------------------------------------------------------------------------------- UST

TREASURY_CSV = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{year}/all"
)


def fetch_treasury_par(client: HttpClient, tenor: int, as_of: datetime) -> Series:
    """Daily par yields (%) for ``tenor`` years; FRED ``DGS{tenor}`` via ts_fetch when the CSV fails."""
    column = f"{tenor} Yr"
    rows: dict[date, float] = {}
    url = TREASURY_CSV.format(year=as_of.year)
    try:
        for year in range(as_of.year - 4, as_of.year + 1):
            raw = client.get_bytes(
                TREASURY_CSV.format(year=year),
                {"type": "daily_treasury_yield_curve", "field_tdr_date_value": str(year), "page": "", "_format": "csv"},
            )
            for rec in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
                try:
                    d = datetime.strptime(rec["Date"], "%m/%d/%Y").replace(tzinfo=UTC).date()
                    v = float(rec[column])
                except (KeyError, ValueError):
                    continue
                if d < as_of.date():  # Treasury publishes ~18:00 ET; same-day values are not yet safe
                    rows[d] = v
    except SeriesFetchError:
        rows = {}
    if len(rows) < 30:
        series = ts_fetch.fetch_series(
            ts_fetch.SeriesSpec(source="fred", series_id=f"DGS{tenor}"),
            as_of.date() - timedelta(days=1),
            lookback_years=5,
        )
        rows = {}
        for d, v in series.dropna().items():
            day = d.date() if isinstance(d, datetime) else d
            if isinstance(day, date):
                rows[day] = float(v)
        url = f"https://fred.stlouisfed.org/series/DGS{tenor}"
    return _daily_series(rows, url, hour=22)


# ------------------------------------------------------------------------------------ sunspots

SILSO_DAILY = "https://www.sidc.be/SILSO/INFO/sndtotcsv.php"
SILSO_EISN = "https://www.sidc.be/SILSO/DATA/EISN/EISN_current.csv"


def fetch_silso_daily(client: HttpClient, as_of: datetime) -> Series:
    """SN_d_tot up to its last date, then EISN; day d is published by d+1 (03b section 6)."""
    rows: dict[date, float] = {}
    last_safe = as_of.date() - timedelta(days=1)
    for line in client.get_bytes(SILSO_DAILY).decode("utf-8").splitlines():
        parts = [p.strip() for p in line.split(";")]
        if len(parts) >= 5:
            _put_sunspot(rows, parts[:3], parts[4], last_safe)
    for line in client.get_bytes(SILSO_EISN).decode("utf-8").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            d = _ymd(parts[:3])
            if d is not None and d not in rows:
                _put_sunspot(rows, parts[:3], parts[4], last_safe)
    floor = as_of.date() - timedelta(days=1095)
    return _daily_series({d: v for d, v in rows.items() if d >= floor}, SILSO_DAILY, hour=12)


def _ymd(parts: list[str]) -> date | None:
    try:
        return date(int(parts[0]), int(parts[1]), int(parts[2]))
    except ValueError:
        return None


def _put_sunspot(rows: dict[date, float], ymd: list[str], value: str, last_safe: date) -> None:
    d = _ymd(ymd)
    try:
        v = float(value)
    except ValueError:
        return
    if d is not None and v >= 0 and d <= last_safe:
        rows[d] = v


# ------------------------------------------------------------------------------------------ Kp

GFZ_KP = "https://kp.gfz.de/app/json/"


def fetch_gfz_kp(client: HttpClient, start: datetime, end: datetime, as_of: datetime) -> Series:
    """3-hour Kp slots (thirds) whose slot END is at or before ``as_of``; one call per year."""
    rows: dict[datetime, float] = {}
    cursor = start
    while cursor < end:
        chunk_end = min(end, cursor + timedelta(days=366))
        data = _json(client, GFZ_KP, {"start": _iso(cursor), "end": _iso(chunk_end), "index": "Kp"})
        for t_raw, v in zip(data.get("datetime", []), data.get("Kp", []), strict=False):
            t = datetime.fromisoformat(str(t_raw).replace("Z", "+00:00"))
            t = t if t.tzinfo else t.replace(tzinfo=UTC)
            if v is not None and t + timedelta(hours=3) <= as_of:
                rows[t] = round(float(v) * 3) / 3
        cursor = chunk_end
    if not rows:
        raise SeriesFetchError("gfz: no Kp slots")
    keys = sorted(rows)
    return Series(tuple(keys), np.array([rows[k] for k in keys]), GFZ_KP, timedelta(hours=3))


# -------------------------------------------------------------------------------------- counts

USGS_QUERY = "https://earthquake.usgs.gov/fdsnws/event/1/query"
USGS_COUNT = "https://earthquake.usgs.gov/fdsnws/event/1/count"


def fetch_usgs_event_times(
    client: HttpClient, *, lat: float, lon: float, radius_km: float, min_mag: float, start: datetime, end: datetime
) -> list[datetime]:
    params = {
        "format": "csv",
        "starttime": _iso(start),
        "endtime": _iso(end),
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "maxradiuskm": f"{radius_km:g}",
        "minmagnitude": f"{min_mag:g}",
        "orderby": "time-asc",
    }
    raw = client.get_bytes(USGS_QUERY, params).decode("utf-8")
    out: list[datetime] = []
    for rec in csv.DictReader(io.StringIO(raw)):
        try:
            t = datetime.fromisoformat(rec["time"].replace("Z", "+00:00"))
        except (KeyError, ValueError):
            continue
        if t <= end:
            out.append(t if t.tzinfo else t.replace(tzinfo=UTC))
    return out


def fetch_usgs_count(
    client: HttpClient, *, lat: float, lon: float, radius_km: float, min_mag: float, start: datetime, end: datetime
) -> int:
    params = {
        "format": "geojson",
        "starttime": _iso(start),
        "endtime": _iso(end),
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "maxradiuskm": f"{radius_km:g}",
        "minmagnitude": f"{min_mag:g}",
    }
    data = _json(client, USGS_COUNT, params)
    try:
        return int(data["count"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SeriesFetchError("usgs count: unexpected payload") from exc


LL2_LAUNCHES = "https://ll.thespacedevs.com/2.3.0/launches/"
_ATTEMPT_STATUSES = {"success", "failure", "partial failure"}


def fetch_launch_times(
    client: HttpClient, start: datetime, end: datetime, as_of: datetime, *, scope: sp.LaunchScope | None = None
) -> list[datetime]:
    """Orbital launch attempts with ``net`` in [start, end); at most 4 pages (LL2: 15 req/h anonymous).

    ``scope`` keeps only the launches a question counts (provider, rocket family, site), as the G2 harness does.
    """
    params = {"net__gte": _iso(start), "net__lte": _iso(end), "limit": "100", "mode": "normal", "ordering": "net"}
    url: str | None = LL2_LAUNCHES
    out: list[datetime] = []
    for _ in range(4):
        if url is None:
            break
        data = _json(client, url, params)
        for row in data.get("results", []):
            status = str((row.get("status") or {}).get("abbrev") or (row.get("status") or {}).get("name") or "").lower()
            orbit = str((((row.get("mission") or {}).get("orbit")) or {}).get("abbrev") or "").lower()
            t = datetime.fromisoformat(str(row.get("net", "")).replace("Z", "+00:00"))
            in_flight_done = status in {"in flight", "inflight"} and t <= as_of
            if scope is not None and not sp.launch_matches(
                scope,
                str((row.get("launch_service_provider") or {}).get("name") or ""),
                str(((row.get("rocket") or {}).get("configuration") or {}).get("name") or ""),
                str(((row.get("pad") or {}).get("location") or {}).get("name") or ""),
            ):
                continue
            if (status in _ATTEMPT_STATUSES or in_flight_done) and orbit != "sub" and t <= as_of:
                out.append(t)
        url, params = data.get("next"), None
    return out


FRANKFURTER = "https://api.frankfurter.app/{start}..{end}"
# FRED series served keyless from fredgraph.csv (they do not revise, so no ALFRED vintage is needed)
FRED_MARKET_SERIES = frozenset({"BAMLH0A0HYM2", "DCOILBRENTEU", "GASREGW", "MORTGAGE30US"})


def fetch_market(client: HttpClient, market: sp.MarketSeries, as_of: datetime, *, years: int = 5) -> Series:
    """A yf:/fred:/fx: series (series_patterns.detect_market) up to the last value dated before ``as_of``'s day.

    Yahoo and FRED go through nostream's ts_fetch (its yfinance and fredgraph paths, with its leakage
    invariant); ECB reference FX comes from Frankfurter. Today's row is never used: a daily close or fixing
    for today may still be forming, so the ceiling is yesterday.
    """
    ceiling = (as_of - timedelta(days=1)).date()
    if market.prefix in ("yf", "fred"):
        if market.prefix == "fred" and market.symbol not in FRED_MARKET_SERIES:
            raise SeriesFetchError(f"{market.symbol}: not a non-revising keyless FRED series")
        spec = ts_fetch.SeriesSpec(source="yfinance" if market.prefix == "yf" else "fred", series_id=market.symbol)
        try:
            raw = ts_fetch.fetch_series(spec, ceiling, lookback_years=years)
        except ts_fetch.FetchError as exc:
            raise SeriesFetchError(str(exc)) from exc
        rows = {date.fromisoformat(str(ts)[:10]): float(v) for ts, v in raw.items() if math.isfinite(float(v))}
        url = ts_fetch.FRED_CSV_URL if market.prefix == "fred" else f"https://finance.yahoo.com/quote/{market.symbol}"
    else:
        base, quote = market.symbol.split("-")
        url = FRANKFURTER.format(start=(ceiling - timedelta(days=365 * years)).isoformat(), end=ceiling.isoformat())
        data = _json(client, url, {"from": base, "to": quote})
        rows = {}
        for day, rates in (data.get("rates") or {}).items():
            v = (rates or {}).get(quote)
            if v is not None:
                rows[date.fromisoformat(day)] = float(v)
    rows = {d: v for d, v in rows.items() if d <= ceiling}
    series = _daily_series(rows, url, hour=0)
    if market.calendar == "weekly":
        return Series(times=series.times, values=series.values, source_url=url, step=timedelta(days=7))
    return series


NOMINATIM = "https://nominatim.openstreetmap.org/search"
_GEOCODE_CACHE: dict[str, tuple[float, float]] = {}


def geocode(client: HttpClient, place: str) -> tuple[float, float]:
    """Nominatim, cached forever per process (<= 1 request/second is the ts_fetch politeness gate)."""
    key = place.strip().lower()
    if key in _GEOCODE_CACHE:
        return _GEOCODE_CACHE[key]
    data = _json(client, NOMINATIM, {"q": place, "format": "json", "limit": "1"})
    if not data:
        raise SeriesFetchError(f"geocode: no match for {place!r}")
    lat, lon = float(data[0]["lat"]), float(data[0]["lon"])
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise SeriesFetchError("geocode: non-finite coordinates")
    _GEOCODE_CACHE[key] = (lat, lon)
    return lat, lon


def _daily_series(rows: Mapping[date, float], url: str, *, hour: int) -> Series:
    if len(rows) < 3:
        raise SeriesFetchError(f"{url}: fewer than 3 observations")
    days = sorted(rows)
    return Series(
        times=tuple(datetime(d.year, d.month, d.day, hour, tzinfo=UTC) for d in days),
        values=np.array([rows[d] for d in days]),
        source_url=url,
        step=timedelta(days=1),
    )
