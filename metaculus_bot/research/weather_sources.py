"""Network half of the weather adapter: NWS gridpoints, NOMADS GEFS members, ECMWF open-data ENS (edges-1 item 4).

All three are fetched through one ``WeatherHttp`` seam (production: an aiohttp session from
``http_fetch.build_session`` carrying the project User-Agent, which api.weather.gov requires), so tests inject a
fake and no test touches the network.

Endpoint shapes are from each provider's public documentation; the sandbox cannot reach any of these hosts, so
none was live-tested (UNVERIFIED, see the build report):

* NWS: ``GET https://api.weather.gov/points/{lat},{lon}`` -> ``properties.forecastGridData`` ->
  ``maxTemperature`` / ``minTemperature`` / ``quantitativePrecipitation`` / ``snowfallAmount`` /
  ``probabilityOfPrecipitation`` time series with ISO-8601 ``validTime`` intervals. US points only.
* GEFS: NOMADS GrADS Data Server (OPeNDAP), ASCII subsets of the 0.5-degree "all members" file:
  ``https://nomads.ncep.noaa.gov/dods/gefs/gefs{YYYYMMDD}/gefs_pgrb2ap5_all_{HH}z.ascii?tmax2m[0:30][0:N][i][j]``.
  Plain text, so no GRIB decoder is needed. Variables: tmax2m/tmin2m/tmp2m (K), apcpsfc (mm per output
  interval), csnowsfc (categorical snow, 0/1), snodsfc (m).
* ECMWF ENS: ``https://data.ecmwf.int/forecasts/{YYYYMMDD}/{HH}z/ifs/0p25/enfo/{YYYYMMDD}{HH}0000-{step}h-enfo-ef``
  ``.index`` (JSON lines with byte offsets) and ``.grib2`` (byte-range GETs of the ``2t`` ensemble mean ``em``
  and spread ``es`` fields only, ~1 MB each). Decoding GRIB2 needs ecCodes; without the optional ``eccodes``
  package (and its library) the source reports itself unavailable and the other two still run.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, time, timedelta
from typing import Any, Protocol
from urllib.parse import quote_plus

import aiohttp
from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.constants import PROJECT_USER_AGENT
from metaculus_bot.research.http_fetch import build_session, read_body_capped
from metaculus_bot.research.providers import ResearchCallable
from metaculus_bot.research.weather import (
    DeterministicEvidence,
    GaussianEvidence,
    MemberEvidence,
    WeatherEvidence,
    WeatherQuery,
    aggregate_window,
    classify_weather_question,
    from_celsius,
    from_kelvin,
    from_mm,
    render_weather_block,
    temp_spread_to_unit,
)

logger = logging.getLogger(__name__)

NWS_POINTS = "https://api.weather.gov/points/{lat:.4f},{lon:.4f}"
GEFS_BASE = "https://nomads.ncep.noaa.gov/dods/gefs/gefs{ymd}/gefs_pgrb2ap5_all_{hh:02d}z"
ECMWF_BASE = "https://data.ecmwf.int/forecasts/{ymd}/{hh:02d}z/ifs/0p25/enfo/{ymd}{hh:02d}0000-{step}h-enfo-ef"
GEFS_MEMBERS = 31
GEFS_RES_DEG = 0.5
GEFS_PUBLISH_LAG_H = 6  # a cycle's files are complete ~5-6 h after its nominal time
ECMWF_PUBLISH_LAG_H = 8
ECMWF_MAX_FIELDS = 24  # at most 12 steps x (em, es)
SNOW_LIQUID_RATIO = 10.0  # snowfall depth per unit liquid equivalent, the textbook 10:1
WEATHER_TIMEOUT_S = 45.0
MAX_BODY_BYTES = 8 * 1024 * 1024


class WeatherHttp(Protocol):
    async def get_json(self, url: str) -> Any: ...

    async def get_text(self, url: str) -> str: ...

    async def get_range(self, url: str, start: int, length: int) -> bytes: ...


class WeatherFetchError(Exception):
    pass


class AiohttpWeatherHttp:
    """The production seam: one aiohttp session, project User-Agent, capped bodies, non-200 -> WeatherFetchError."""

    def __init__(self, session: Any) -> None:
        self._session = session

    async def _get(self, url: str, headers: dict[str, str] | None = None) -> bytes:
        async with self._session.get(url, headers=headers) as resp:
            if resp.status not in (200, 206):
                raise WeatherFetchError(f"HTTP {resp.status} for {url}")
            body = await read_body_capped(resp, max_bytes=MAX_BODY_BYTES, label=url)
        if body is None:
            raise WeatherFetchError(f"oversized body from {url}")
        return body

    async def get_json(self, url: str) -> Any:
        return json.loads(await self._get(url, {"Accept": "application/geo+json, application/json"}))

    async def get_text(self, url: str) -> str:
        return (await self._get(url)).decode("utf-8", errors="replace")

    async def get_range(self, url: str, start: int, length: int) -> bytes:
        return await self._get(url, {"Range": f"bytes={start}-{start + length - 1}"})


# ------------------------------------------------------------------------------------------- NWS

_DURATION_RE = re.compile(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?)?")


def _interval_start(valid_time: str) -> datetime | None:
    try:
        return datetime.fromisoformat(valid_time.split("/")[0]).astimezone(UTC)
    except ValueError:
        return None


def _nws_series(grid: dict[str, Any], name: str) -> tuple[str, list[tuple[datetime, float]]]:
    prop = (grid.get("properties") or {}).get(name) or {}
    out = []
    for v in prop.get("values") or []:
        start = _interval_start(str(v.get("validTime", "")))
        value = v.get("value")
        if start is not None and isinstance(value, (int, float)):
            out.append((start, float(value)))
    return str(prop.get("uom", "")), out


def _local(series: list[tuple[datetime, float]], lon: float) -> list[tuple[datetime, float]]:
    """Shift UTC stamps to local solar time so window days are the place's own days (lon/15 hours)."""
    shift = timedelta(hours=lon / 15.0)
    return [(t + shift, v) for t, v in series]


async def fetch_nws(http: WeatherHttp, q: WeatherQuery) -> DeterministicEvidence | None:
    if not q.is_us or q.lat is None or q.lon is None:
        return None
    point = await http.get_json(NWS_POINTS.format(lat=q.lat, lon=q.lon))
    grid_url = ((point or {}).get("properties") or {}).get("forecastGridData")
    if not grid_url:
        raise WeatherFetchError("NWS points response has no forecastGridData")
    grid = await http.get_json(str(grid_url))
    name = {
        "temp_max": "maxTemperature",
        "temp_min": "minTemperature",
        "temp_mean": "temperature",
        "precip": "quantitativePrecipitation",
        "snowfall": "snowfallAmount",
        "snow_depth": "snowfallAmount",
    }[q.variable]
    uom, series = _nws_series(grid, name)
    if q.variable.startswith("temp"):
        series = [(t, from_celsius(v, q.unit)) for t, v in series] if "degC" in uom or not uom else series
    else:
        series = [(t, from_mm(v, q.unit)) for t, v in series]
    value = aggregate_window(q.variable, _local(series, q.lon), q.start, q.end)
    _uom, pops = _nws_series(grid, "probabilityOfPrecipitation")
    pop_window = [v for t, v in _local(pops, q.lon) if q.start <= t.date() <= q.end]
    pop = max(pop_window) if pop_window and q.variable in ("precip", "snowfall") else None
    if value is None and pop is None:
        return None
    return DeterministicEvidence(source="NWS official gridpoint forecast (api.weather.gov)", value=value, pop_pct=pop)


# ------------------------------------------------------------------------------------------- GEFS


_ASCII_ROW_RE = re.compile(r"^\[(\d+)\]\[(\d+)\](?:\[\d+\])*,\s*(.+)$")


def parse_grads_ascii(text: str, var: str) -> dict[tuple[int, int], float]:
    """GrADS-DODS ASCII rows ``[ens][time][lat], value`` of ``var`` -> {(ens, time): value}."""
    out: dict[tuple[int, int], float] = {}
    in_var = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(f"{var},"):
            in_var = True
            continue
        if in_var:
            m = _ASCII_ROW_RE.match(stripped)
            if m:
                try:
                    out[(int(m.group(1)), int(m.group(2)))] = float(m.group(3).split(",")[0])
                except ValueError:
                    continue
            elif stripped and not stripped.startswith("["):
                in_var = False
    return out


def parse_grads_time(text: str) -> list[float]:
    lines = [ln.strip() for ln in text.splitlines()]
    for i, ln in enumerate(lines):
        if ln.startswith("time,") and i + 1 < len(lines):
            return [float(x) for x in lines[i + 1].split(",") if x.strip()]
    return []


def grads_times_to_utc(raw: list[float], run: datetime) -> list[datetime]:
    """GrADS days-since-0001-01-01, re-anchored so index 0 is the run time (absorbs the calendar-offset ambiguity)."""
    if not raw:
        return []
    base = datetime(1, 1, 1, tzinfo=UTC)
    times = [base + timedelta(days=t) for t in raw]
    offset = run - times[0]
    return [t + offset for t in times]


def latest_cycle(now: datetime, lag_h: int, every_h: int) -> datetime:
    t = now - timedelta(hours=lag_h)
    return datetime.combine(t.date(), time(t.hour - t.hour % every_h), tzinfo=UTC)


def gefs_grid_index(lat: float, lon: float) -> tuple[int, int]:
    return round((lat + 90.0) / GEFS_RES_DEG), round((lon % 360.0) / GEFS_RES_DEG) % int(360 / GEFS_RES_DEG)


async def fetch_gefs(http: WeatherHttp, q: WeatherQuery, now: datetime) -> MemberEvidence | None:
    if q.lat is None or q.lon is None:
        return None
    run = latest_cycle(now, GEFS_PUBLISH_LAG_H, 6)
    last_exc: Exception | None = None
    for attempt in range(2):  # this cycle, then the one before (a late cycle is common)
        cycle = run - timedelta(hours=6 * attempt)
        base = GEFS_BASE.format(ymd=cycle.strftime("%Y%m%d"), hh=cycle.hour)
        try:
            return await _gefs_members(http, q, base, cycle)
        except WeatherFetchError as exc:
            last_exc = exc
    raise WeatherFetchError(str(last_exc))


async def _gefs_members(http: WeatherHttp, q: WeatherQuery, base: str, cycle: datetime) -> MemberEvidence | None:
    raw_time = parse_grads_time(await http.get_text(f"{base}.ascii?time"))
    if not raw_time:
        raise WeatherFetchError("GEFS time axis missing")
    times = grads_times_to_utc(raw_time, cycle)
    i, j = gefs_grid_index(q.lat or 0.0, q.lon or 0.0)
    n_t = len(times)
    var = {
        "temp_max": "tmax2m",
        "temp_min": "tmin2m",
        "temp_mean": "tmp2m",
        "precip": "apcpsfc",
        "snowfall": "apcpsfc",
        "snow_depth": "snodsfc",
    }[q.variable]

    async def grab(name: str) -> dict[tuple[int, int], float]:
        url = f"{base}.ascii?{name}[0:{GEFS_MEMBERS - 1}][0:{n_t - 1}][{i}][{j}]"
        return parse_grads_ascii(await http.get_text(url), name)

    values = await grab(var)
    snow_flag = await grab("csnowsfc") if q.variable == "snowfall" else {}
    members: list[float] = []
    for e in range(GEFS_MEMBERS):
        series: list[tuple[datetime, float]] = []
        for t_idx, t in enumerate(times):
            v = values.get((e, t_idx))
            if v is None or not math.isfinite(v) or abs(v) > 1e15:
                continue
            series.append((t, _gefs_to_unit(q, v, snow_flag.get((e, t_idx), 0.0))))
        agg = aggregate_window(q.variable, _local(series, q.lon or 0.0), q.start, q.end)
        if agg is not None:
            members.append(agg)
    if len(members) < 5:
        return None
    note = "snowfall = liquid precipitation in snow-flagged intervals x 10:1" if q.variable == "snowfall" else ""
    return MemberEvidence(
        source="NOAA GEFS (NOMADS, 0.5°)",
        values=tuple(members),
        run=cycle.strftime("%Y-%m-%d %HZ"),
        note=note,
    )


def _gefs_to_unit(q: WeatherQuery, v: float, snow: float) -> float:
    if q.variable.startswith("temp"):
        return from_kelvin(v, q.unit)
    if q.variable == "snow_depth":
        return from_mm(v * 1000.0, q.unit)
    if q.variable == "snowfall":
        return from_mm(v * (1.0 if snow >= 0.5 else 0.0) * SNOW_LIQUID_RATIO, q.unit)
    return from_mm(v, q.unit)


# ------------------------------------------------------------------------------------------- ECMWF


class GribPointDecoder(Protocol):
    def __call__(self, message: bytes, lat: float, lon: float) -> float: ...


class DecoderUnavailable(Exception):
    pass


def eccodes_decoder() -> GribPointDecoder:
    """ecCodes' nearest-grid-point read; raises DecoderUnavailable when ecCodes is not installed."""
    try:
        import eccodes  # noqa: PLC0415  # optional at runtime: the binding raises without the ecCodes C library
    except (ImportError, RuntimeError) as exc:
        raise DecoderUnavailable(f"eccodes not installed ({type(exc).__name__})") from exc

    def decode(message: bytes, lat: float, lon: float) -> float:
        gid = eccodes.codes_new_from_message(message)
        try:
            nearest = eccodes.codes_grib_find_nearest(gid, lat, lon)[0]
            return float(nearest["value"])
        finally:
            eccodes.codes_release(gid)

    return decode


def ecmwf_steps(run: datetime, q: WeatherQuery) -> list[int]:
    """6-hourly steps whose valid time falls in the window's local days, at most ECMWF_MAX_FIELDS // 2."""
    shift = timedelta(hours=(q.lon or 0.0) / 15.0)
    steps = [s for s in range(0, 361, 6) if q.start <= (run + timedelta(hours=s) + shift).date() <= q.end]
    cap = ECMWF_MAX_FIELDS // 2
    if len(steps) > cap:
        stride = math.ceil(len(steps) / cap)
        steps = steps[::stride]
    return steps


def _index_fields(index_text: str) -> dict[str, tuple[int, int]]:
    """Byte ranges of the 2 m temperature ensemble mean (em) and spread (es) from an ECMWF open-data .index file."""
    fields: dict[str, tuple[int, int]] = {}
    for line in index_text.splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("param") == "2t" and rec.get("type") in ("em", "es"):
            fields[str(rec["type"])] = (int(rec["_offset"]), int(rec["_length"]))
    return fields


def _pick_step(q: WeatherQuery, means: list[float], spreads: list[float]) -> tuple[float, float]:
    if q.variable == "temp_max":
        k = max(range(len(means)), key=means.__getitem__)
        return means[k], spreads[k]
    if q.variable == "temp_min":
        k = min(range(len(means)), key=means.__getitem__)
        return means[k], spreads[k]
    return sum(means) / len(means), sum(spreads) / len(spreads)


async def fetch_ecmwf(
    http: WeatherHttp, q: WeatherQuery, now: datetime, decoder_factory: Callable[[], GribPointDecoder] = eccodes_decoder
) -> GaussianEvidence | None:
    if not q.variable.startswith("temp") or q.lat is None or q.lon is None:
        return None
    decode = decoder_factory()
    run = latest_cycle(now, ECMWF_PUBLISH_LAG_H, 12)
    steps = ecmwf_steps(run, q)
    if not steps:
        return None
    means: list[float] = []
    spreads: list[float] = []
    ymd = run.strftime("%Y%m%d")
    for step in steps:
        base = ECMWF_BASE.format(ymd=ymd, hh=run.hour, step=step)
        fields = _index_fields(await http.get_text(f"{base}.index"))
        if set(fields) != {"em", "es"}:
            continue
        em = decode(await http.get_range(f"{base}.grib2", *fields["em"]), q.lat, q.lon)
        es = decode(await http.get_range(f"{base}.grib2", *fields["es"]), q.lat, q.lon)
        means.append(from_kelvin(em, q.unit))
        spreads.append(temp_spread_to_unit(es, q.unit))
    if not means:
        return None
    mean, spread = _pick_step(q, means, spreads)
    return GaussianEvidence(
        source="ECMWF ENS open data (51 members, mean/spread)",
        mean=mean,
        spread=spread,
        run=run.strftime("%Y-%m-%d %HZ"),
        note=f"{len(means)} 6-hourly steps",
    )


# ------------------------------------------------------------------------------------------- gather + provider


async def gather_weather_evidence(
    q: WeatherQuery,
    http: WeatherHttp,
    now: datetime,
    *,
    decoder_factory: Callable[[], GribPointDecoder] = eccodes_decoder,
) -> WeatherEvidence:
    ev = WeatherEvidence(query=q)
    results = await asyncio.gather(
        fetch_gefs(http, q, now),
        fetch_ecmwf(http, q, now, decoder_factory),
        fetch_nws(http, q),
        return_exceptions=True,
    )
    for name, res in zip(("NOAA GEFS", "ECMWF ENS", "NWS"), results, strict=True):
        if isinstance(res, BaseException):
            reason = str(res) if isinstance(res, DecoderUnavailable) else type(res).__name__
            ev.unavailable.append(f"{name} ({reason})")
            logger.info("WEATHER_SOURCE_FAILED: source=%s error=%s", name.replace(" ", "_"), type(res).__name__)
        elif isinstance(res, MemberEvidence):
            ev.members.append(res)
        elif isinstance(res, GaussianEvidence):
            ev.gaussians.append(res)
        elif isinstance(res, DeterministicEvidence):
            ev.deterministic.append(res)
    return ev


NOMINATIM = "https://nominatim.openstreetmap.org/search?format=json&limit=1&q={q}"


async def geocode(http: WeatherHttp, place: str) -> tuple[float, float, str | None] | None:
    """Nominatim (one request, project User-Agent, as its usage policy asks) for a place the gazetteer lacks."""
    try:
        data = await http.get_json(NOMINATIM.format(q=quote_plus(place)) + "&addressdetails=1")
    except (WeatherFetchError, ValueError, TimeoutError, aiohttp.ClientError):
        return None
    if not isinstance(data, list) or not data:
        return None
    try:
        lat, lon = float(data[0]["lat"]), float(data[0]["lon"])
    except (KeyError, TypeError, ValueError):
        return None
    country = str((data[0].get("address") or {}).get("country_code") or "").upper() or None
    return (lat, lon, country) if math.isfinite(lat) and math.isfinite(lon) else None


def weather_provider(is_benchmarking: bool = False) -> ResearchCallable:
    """Research provider: "" unless the question classifies as weather and some source answered."""

    async def _fetch(question: MetaculusQuestion) -> str:
        if is_benchmarking:
            return ""  # no archive of past ensemble runs here: a backtest would read today's forecast
        now = datetime.now(UTC)
        resolve = getattr(question, "scheduled_resolution_time", None)
        q = classify_weather_question(
            question.question_text or "",
            question.resolution_criteria or "",
            question.fine_print or "",
            now=now,
            resolve_date=resolve.date() if isinstance(resolve, datetime) else None,
        )
        if q is None:
            return ""
        async with asyncio.timeout(WEATHER_TIMEOUT_S):
            async with build_session(timeout_s=30.0, headers={"User-Agent": PROJECT_USER_AGENT}) as session:
                http = AiohttpWeatherHttp(session)
                if q.lat is None or q.lon is None:
                    found = await geocode(http, q.place)
                    if found is None:
                        return ""
                    q = replace(q, lat=found[0], lon=found[1], country=q.country or found[2])
                ev = await gather_weather_evidence(q, http, now)
        return render_weather_block(ev, now)

    return _fetch


__all__ = [
    "AiohttpWeatherHttp",
    "WeatherHttp",
    "fetch_ecmwf",
    "fetch_gefs",
    "fetch_nws",
    "gather_weather_evidence",
    "weather_provider",
]
