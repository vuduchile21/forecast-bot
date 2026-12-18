"""Series registry fetchers (03b section 2) and the guarded fetch layer.

Each source turns raw provider rows into ``Obs`` with an ``available_at`` time per the leakage
rules in 03b section 6:

  bars (Coinbase)    candle close time (start + granularity)
  LBMA gold PM       D 16:00 Europe/London (price set 15:00; one hour of margin)
  argentinadatos     D+1 00:00 Buenos Aires (the day's last quote is final at day end)
  Treasury par       D+1 00:00 UTC  (rule "date < as_of date")
  FRED/ALFRED        D+1 00:00 UTC and ALFRED realtime_end = as_of date
  SILSO / EISN       D+1 00:00 UTC  (rule "day <= as_of_date - 1")
  NOAA SSN           D+1 00:00 UTC
  Kp (GFZ)           slot start + 3 h (slot end)
  USGS               event time
  LL2 launches       net, with a final status
  Yahoo daily close  D+1 00:00 UTC (every exchange in the registry has closed by then)
  FRED keyless CSV   D + the series' release lag (only series that do not revise, so no vintage is needed)
  Frankfurter (ECB)  D+1 00:00 UTC (the ECB reference rate is published about 16:00 CET on D)
  IPCA actual        15th of the next month 00:00 Brasilia (IBGE releases ~8th-12th; conservative)
  Focus (consensus)  Data + 1 day

Sources fetch in cacheable chunks (a Coinbase 300-candle block, a Treasury year, an LL2 month),
so a chunk can hold points after a given question's cutoff. That is why every series a model sees
goes through ``GuardedFetcher``: ``LeakGuard.admit`` drops (or, strict, raises on) anything at or
after the cutoff, then ``assert_clean`` re-checks independently.

Endpoints marked UNVERIFIED in 03b are still UNVERIFIED here: none could be probed from the sandbox.
"""

from __future__ import annotations

import csv
import io
import logging
import math
import os
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from .leakguard import LeakGuard, Obs, assert_clean
from .net import Http, HttpError

logger = logging.getLogger(__name__)

LONDON = ZoneInfo("Europe/London")
NEW_YORK = ZoneInfo("America/New_York")
BUENOS_AIRES = ZoneInfo("America/Argentina/Buenos_Aires")
SAO_PAULO = ZoneInfo("America/Sao_Paulo")


def utcnow() -> datetime:
    return datetime.now(UTC)


def parse_iso(s: str) -> datetime:
    s = s.strip().replace("Z", "+00:00")
    d = datetime.fromisoformat(s)
    if d.tzinfo is None:
        d = d.replace(tzinfo=UTC)
    return d.astimezone(UTC)


def day_start(d: date, tz=UTC) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=tz).astimezone(UTC)


def _run_day_key() -> str:
    """Cache-key suffix for chunks that may still be filling: refreshed once per UTC day."""
    return f"#day={utcnow().date().isoformat()}"


# =============================================================================================
# Sources
# =============================================================================================


@dataclass(frozen=True)
class Coinbase:
    """Coinbase Exchange candles. ``product`` like BTC-USD, ``granularity`` 86400 or 3600."""

    name = "coinbase"
    BASE = "https://api.exchange.coinbase.com/products/{product}/candles"
    CHUNK = 300

    def raw(self, http: Http, start: datetime, end: datetime, *, product: str, granularity: int = 86400) -> list[Obs]:
        g = granularity
        span = self.CHUNK * g
        k0 = int(start.timestamp()) // span
        k1 = int(end.timestamp()) // span
        out: list[Obs] = []
        now = utcnow().timestamp()
        for k in range(k0, k1 + 1):
            c0 = k * span
            c1 = c0 + (self.CHUNK - 1) * g
            complete = c0 + span <= now - g
            params = {
                "granularity": g,
                "start": datetime.fromtimestamp(c0, UTC).isoformat().replace("+00:00", "Z"),
                "end": datetime.fromtimestamp(c1, UTC).isoformat().replace("+00:00", "Z"),
            }
            resp = http.get(
                self.BASE.format(product=product), params, cache_key_extra="" if complete else _run_day_key()
            )
            for row in resp.json():
                ts, _low, _high, _open, close = row[:5]
                t = datetime.fromtimestamp(int(ts), UTC)
                out.append(Obs(t=t, available_at=t + timedelta(seconds=g), value=float(close)))
        out.sort(key=lambda o: o.t)
        # de-dup (chunk edges)
        ded: dict[datetime, Obs] = {o.t: o for o in out}
        return [ded[k] for k in sorted(ded)]


@dataclass(frozen=True)
class LbmaGoldPM:
    name = "lbma_gold_pm"
    URL = "https://prices.lbma.org.uk/json/gold_pm.json"  # UNVERIFIED: was public; may be restricted

    def raw(self, http: Http, start: datetime, end: datetime) -> list[Obs]:
        rows = http.get(self.URL, cache_key_extra=_run_day_key()).json()
        out = []
        for r in rows:
            v = (r.get("v") or [None])[0]
            if not v:
                continue
            d = date.fromisoformat(r["d"])
            t = datetime(d.year, d.month, d.day, 15, 0, tzinfo=LONDON).astimezone(UTC)
            out.append(Obs(t=t, available_at=t + timedelta(hours=1), value=float(v)))
        return sorted(out, key=lambda o: o.t)


@dataclass(frozen=True)
class ArgentinaBlue:
    name = "argentinadatos_blue"
    URL = "https://api.argentinadatos.com/v1/cotizaciones/dolares/blue"  # doc-checked path and fields

    def raw(self, http: Http, start: datetime, end: datetime) -> list[Obs]:
        rows = http.get(self.URL, cache_key_extra=_run_day_key()).json()
        out = []
        for r in rows:
            if r.get("venta") is None:
                continue
            d = date.fromisoformat(r["fecha"][:10])
            t = day_start(d, BUENOS_AIRES)
            out.append(Obs(t=t, available_at=day_start(d + timedelta(days=1), BUENOS_AIRES), value=float(r["venta"])))
        return sorted(out, key=lambda o: o.t)


TREASURY_COLUMNS = {
    1: "1 Yr",
    2: "2 Yr",
    3: "3 Yr",
    5: "5 Yr",
    7: "7 Yr",
    10: "10 Yr",
    20: "20 Yr",
    30: "30 Yr",
}


@dataclass(frozen=True)
class TreasuryPar:
    name = "treasury_par"
    # UNVERIFIED exact query string (03b section 2: "widely used form").
    URL = (
        "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{year}/all"
    )

    def raw(self, http: Http, start: datetime, end: datetime, *, tenor: int) -> list[Obs]:
        col = TREASURY_COLUMNS[tenor]
        out = []
        for year in range(start.year, end.year + 1):
            params = {"type": "daily_treasury_yield_curve", "field_tdr_date_value": year, "page": "", "_format": "csv"}
            extra = _run_day_key() if year >= utcnow().year else ""
            try:
                text = http.get(self.URL.format(year=year), params, cache_key_extra=extra).text
            except HttpError as e:
                logger.warning("treasury %s: %s", year, e)
                continue
            for r in csv.DictReader(io.StringIO(text)):
                v = (r.get(col) or "").strip()
                if not v:
                    continue
                d = datetime.strptime(r["Date"].strip(), "%m/%d/%Y").date()
                out.append(Obs(t=day_start(d), available_at=day_start(d + timedelta(days=1)), value=float(v)))
        return sorted(out, key=lambda o: o.t)


@dataclass(frozen=True)
class FredSeries:
    """FRED/ALFRED fallback for par yields (DGS{N}); needs FRED_API_KEY. ALFRED vintage = as_of date."""

    name = "fred"
    URL = "https://api.stlouisfed.org/fred/series/observations"

    def raw(self, http: Http, start: datetime, end: datetime, *, series_id: str) -> list[Obs]:
        key = os.environ.get("FRED_API_KEY")
        if not key:
            raise HttpError(0, self.URL, "FRED_API_KEY not set")
        vintage = (end - timedelta(days=1)).date().isoformat()
        params = {
            "series_id": series_id,
            "api_key": key,
            "file_type": "json",
            "observation_start": start.date().isoformat(),
            "realtime_start": vintage,
            "realtime_end": vintage,
        }
        # never cache the key inside the cache file name/URL: strip it from the cache key
        resp = http.get(self.URL, params, cache=False)
        out = []
        for r in resp.json().get("observations", []):
            if r.get("value") in (None, "."):
                continue
            d = date.fromisoformat(r["date"])
            out.append(Obs(t=day_start(d), available_at=day_start(d + timedelta(days=1)), value=float(r["value"])))
        return out


@dataclass(frozen=True)
class SilsoDaily:
    name = "silso_daily"
    HIST = "https://www.sidc.be/SILSO/INFO/sndtotcsv.php"  # UNVERIFIED path
    EISN = "https://www.sidc.be/SILSO/DATA/EISN/EISN_current.csv"  # UNVERIFIED path

    def raw(self, http: Http, start: datetime, end: datetime) -> list[Obs]:
        out: dict[date, float] = {}
        text = http.get(self.HIST, cache_key_extra=_run_day_key()).text
        for line in text.splitlines():
            parts = [p.strip() for p in line.split(";")]
            if len(parts) < 5 or not parts[0].isdigit():
                continue
            d = date(int(parts[0]), int(parts[1]), int(parts[2]))
            sn = float(parts[4])
            if sn >= 0:
                out[d] = sn
        last_def = max(out) if out else date(1900, 1, 1)
        try:
            text = http.get(self.EISN, cache_key_extra=_run_day_key()).text
            for line in text.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 5 or not parts[0].isdigit():
                    continue
                d = date(int(parts[0]), int(parts[1]), int(parts[2]))
                sn = float(parts[4])
                if d > last_def and sn >= 0:
                    out[d] = sn
        except HttpError as e:
            logger.warning("EISN unavailable: %s", e)
        return [
            Obs(t=day_start(d), available_at=day_start(d + timedelta(days=1)), value=v) for d, v in sorted(out.items())
        ]


@dataclass(frozen=True)
class NoaaSsn:
    name = "noaa_ssn"
    URL = "https://services.swpc.noaa.gov/json/solar-cycle/swpc_observed_ssn.json"  # UNVERIFIED

    def raw(self, http: Http, start: datetime, end: datetime) -> list[Obs]:
        rows = http.get(self.URL, cache_key_extra=_run_day_key()).json()
        out = []
        for r in rows:
            v = r.get("swpc_ssn")
            if v is None or float(v) < 0:
                continue
            d = date.fromisoformat(str(r["Obsdate"])[:10])
            out.append(Obs(t=day_start(d), available_at=day_start(d + timedelta(days=1)), value=float(v)))
        return sorted(out, key=lambda o: o.t)


@dataclass(frozen=True)
class GfzKp:
    name = "gfz_kp"
    URL = "https://kp.gfz.de/app/json/"  # doc-checked example on kp.gfz.de

    def raw(self, http: Http, start: datetime, end: datetime) -> list[Obs]:
        out = []
        for year in range(start.year, end.year + 1):
            params = {"start": f"{year}-01-01T00:00:00Z", "end": f"{year}-12-31T23:59:59Z", "index": "Kp"}
            extra = _run_day_key() if year >= utcnow().year else ""
            d = http.get(self.URL, params, cache_key_extra=extra).json()
            for ts, kp in zip(d.get("datetime", []), d.get("Kp", []), strict=False):
                if kp is None or float(kp) < 0:
                    continue
                t = parse_iso(ts)
                out.append(Obs(t=t, available_at=t + timedelta(hours=3), value=round(float(kp) * 3) / 3))
        return sorted(out, key=lambda o: o.t)


@dataclass(frozen=True)
class UsgsEvents:
    name = "usgs"
    URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"

    def raw(
        self, http: Http, start: datetime, end: datetime, *, lat: float, lon: float, radius_km: float, min_mag: float
    ) -> list[Obs]:
        params = {
            "format": "csv",
            "starttime": start.strftime("%Y-%m-%dT%H:%M:%S"),
            "endtime": end.strftime("%Y-%m-%dT%H:%M:%S"),
            "latitude": f"{lat:.4f}",
            "longitude": f"{lon:.4f}",
            "maxradiuskm": f"{radius_km:g}",
            "minmagnitude": f"{min_mag:g}",
            "orderby": "time-asc",
        }
        text = http.get(self.URL, params).text
        out = []
        for r in csv.DictReader(io.StringIO(text)):
            if not r.get("time"):
                continue
            t = parse_iso(r["time"])
            out.append(Obs(t=t, available_at=t, value=1.0, meta={"mag": float(r.get("mag") or "nan")}))
        return out


@dataclass(frozen=True)
class YahooDaily:
    """Daily closes from Yahoo Finance through yfinance (equities, indices, futures, and the 03b gold proxy GC=F).
    One call per calendar year, kept in ``Http``'s JSON cache like every other source."""

    name = "yahoo"

    def raw(self, http: Http, start: datetime, end: datetime, *, symbol: str) -> list[Obs]:
        out: list[Obs] = []
        now = utcnow()
        for year in range(start.year, end.year + 1):
            y0, y1 = date(year, 1, 1), date(year + 1, 1, 1)
            extra = "" if datetime(year + 1, 1, 7, tzinfo=UTC) <= now else _run_day_key()
            rows = http.cached_call(f"yahoo:{symbol}:{year}{extra}", lambda y0=y0, y1=y1: yahoo_rows(symbol, y0, y1))
            for d_s, v in rows:
                if v is None or not math.isfinite(float(v)):
                    continue
                d = date.fromisoformat(d_s)
                out.append(Obs(t=day_start(d), available_at=day_start(d + timedelta(days=1)), value=float(v)))
        return sorted(out, key=lambda o: o.t)


def yahoo_rows(symbol: str, start: date, end: date) -> list[tuple[str, float]]:
    """[(YYYY-MM-DD, close)] for [start, end). yfinance is imported here: the offline tests never need it."""
    import yfinance  # noqa: PLC0415  (optional dependency of the harness; the offline suite runs without it)

    try:
        frame = yfinance.Ticker(symbol).history(
            start=start.isoformat(), end=end.isoformat(), interval="1d", auto_adjust=False
        )
    except Exception as e:  # noqa: BLE001  (yfinance raises many types; each means "no data from Yahoo")
        raise HttpError(0, f"yahoo:{symbol}", str(e)) from e
    if frame is None or frame.empty or "Close" not in frame:
        raise HttpError(404, f"yahoo:{symbol}", "empty history (bad or delisted symbol?)")
    return [(idx.date().isoformat(), float(v)) for idx, v in frame["Close"].items() if v == v]


# FRED series that do not revise, served from the keyless fredgraph CSV, with the delay in days after the
# observation date by which the value is surely public. Revising series are never routed here.
FRED_KEYLESS: dict[str, int] = {
    "DGS10": 1,
    "BAMLH0A0HYM2": 1,
    "DCOILBRENTEU": 8,  # EIA spot prices post weekly: a week plus a day
    "GASREGW": 1,  # Monday price, released Monday afternoon ET
    "MORTGAGE30US": 1,  # Thursday rate, released Thursday noon ET
}


@dataclass(frozen=True)
class FredGraph:
    name = "fredgraph"
    URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

    def raw(self, http: Http, start: datetime, end: datetime, *, series_id: str) -> list[Obs]:
        if series_id not in FRED_KEYLESS:
            raise HttpError(0, self.URL, f"{series_id} is not a non-revising keyless series")
        lag = FRED_KEYLESS[series_id]
        out = []
        for year in range(start.year, end.year + 1):
            params = {"id": series_id, "cosd": f"{year}-01-01", "coed": f"{year}-12-31"}
            extra = "" if datetime(year + 1, 1, 15, tzinfo=UTC) <= utcnow() else _run_day_key()
            text = http.get(self.URL, params, cache_key_extra=extra).text
            for r in csv.reader(io.StringIO(text)):
                if len(r) < 2 or not r[0][:4].isdigit() or r[1].strip() in ("", "."):
                    continue
                d = date.fromisoformat(r[0].strip())
                out.append(Obs(t=day_start(d), available_at=day_start(d + timedelta(days=lag)), value=float(r[1])))
        return sorted(out, key=lambda o: o.t)


@dataclass(frozen=True)
class Frankfurter:
    """ECB reference rates from api.frankfurter.app (no key). ``pair`` is BASE-QUOTE, e.g. EUR-USD or USD-ZAR."""

    name = "frankfurter"
    URL = "https://api.frankfurter.app/{start}..{end}"

    def raw(self, http: Http, start: datetime, end: datetime, *, pair: str) -> list[Obs]:
        base, quote = pair.split("-")
        out = []
        for year in range(start.year, end.year + 1):
            extra = "" if datetime(year + 1, 1, 7, tzinfo=UTC) <= utcnow() else _run_day_key()
            url = self.URL.format(start=f"{year}-01-01", end=f"{year}-12-31")
            d = http.get(url, {"from": base, "to": quote}, cache_key_extra=extra).json()
            for day, rates in (d.get("rates") or {}).items():
                v = rates.get(quote)
                if v is None:
                    continue
                dd = date.fromisoformat(day)
                out.append(Obs(t=day_start(dd), available_at=day_start(dd + timedelta(days=1)), value=float(v)))
        return sorted(out, key=lambda o: o.t)


LL2_ATTEMPT_STATUSES = {"success", "failure", "partial failure", "in flight"}


@dataclass(frozen=True)
class LaunchLibrary:
    name = "ll2_launches"
    URL = "https://ll.thespacedevs.com/2.3.0/launches/"  # filter names per apis.io listing, UNVERIFIED live

    def raw(self, http: Http, start: datetime, end: datetime) -> list[Obs]:
        # One calendar year per chunk, paged by ``next`` (~250 launches/yr -> ~3 calls/yr at 15 req/h).
        out = []
        now = utcnow()
        for y in range(start.year, end.year + 1):
            y0, y1 = datetime(y, 1, 1, tzinfo=UTC), datetime(y + 1, 1, 1, tzinfo=UTC)
            extra = "" if y1 <= now - timedelta(days=2) else _run_day_key()
            params: dict[str, Any] | None = {
                "net__gte": y0.isoformat().replace("+00:00", "Z"),
                "net__lt": y1.isoformat().replace("+00:00", "Z"),
                "limit": 100,
                "mode": "normal",
                "ordering": "net",
            }
            url = self.URL
            while url:
                d = http.get(url, params, cache_key_extra=extra).json()
                for r in d.get("results", []):
                    status = (
                        (r.get("status") or {}).get("abbrev") or (r.get("status") or {}).get("name") or ""
                    ).lower()
                    orbit = (r.get("mission") or {}).get("orbit") or {}
                    suborbital = (
                        str(orbit.get("abbrev", "")).lower() == "sub"
                        or "suborbital" in str(orbit.get("name", "")).lower()
                    )
                    if status not in LL2_ATTEMPT_STATUSES or suborbital:
                        continue
                    t = parse_iso(r["net"])
                    rocket = ((r.get("rocket") or {}).get("configuration") or {}).get("name") or ""
                    lsp = (r.get("launch_service_provider") or {}).get("name") or ""
                    pad = (r.get("pad") or {}).get("location") or {}
                    meta = {"status": status, "provider": lsp, "rocket": rocket, "location": pad.get("name") or ""}
                    out.append(Obs(t=t, available_at=t, value=1.0, meta=meta))
                url, params = d.get("next"), None
        return sorted(out, key=lambda o: o.t)


@dataclass(frozen=True)
class BcbIpca:
    name = "bcb_ipca"
    URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.433/dados"
    RELEASE_DAY = 15  # conservative: IBGE publishes about the 8th-12th of the next month (UNVERIFIED per month)

    def raw(self, http: Http, start: datetime, end: datetime) -> list[Obs]:
        params = {"formato": "json", "dataInicial": start.strftime("%d/%m/%Y"), "dataFinal": end.strftime("%d/%m/%Y")}
        rows = http.get(self.URL, params, cache_key_extra=_run_day_key()).json()
        out = []
        for r in rows:
            dd, mm, yy = (int(x) for x in r["data"].split("/"))
            ref = date(yy, mm, 1)
            nxt = date(yy + (mm == 12), mm % 12 + 1, self.RELEASE_DAY)
            out.append(
                Obs(
                    t=day_start(ref, SAO_PAULO),
                    available_at=day_start(nxt, SAO_PAULO),
                    value=float(r["valor"]),
                    meta={"ref": ref.isoformat()},
                )
            )
        return sorted(out, key=lambda o: o.t)


@dataclass(frozen=True)
class FocusIpca:
    name = "bcb_focus_ipca"
    URL = "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/ExpectativaMercadoMensais"

    def raw(self, http: Http, start: datetime, end: datetime, *, ref_month: date) -> list[Obs]:
        ref = ref_month.strftime("%m/%Y")
        params = {
            # UNVERIFIED baseCalculo semantics: 0 = all respondents, last 30 days
            "$filter": f"Indicador eq 'IPCA' and DataReferencia eq '{ref}' and baseCalculo eq 0",
            "$orderby": "Data desc",
            "$top": 1000,
            "$format": "json",
            "$select": "Data,DataReferencia,Mediana,Media,DesvioPadrao,numeroRespondentes",
        }
        complete = date(ref_month.year + 1, ref_month.month, 1) < utcnow().date()
        rows = http.get(self.URL, params, cache_key_extra="" if complete else _run_day_key()).json().get("value", [])
        out = []
        for r in rows:
            d = date.fromisoformat(r["Data"][:10])
            out.append(
                Obs(
                    t=day_start(d, SAO_PAULO),
                    available_at=day_start(d + timedelta(days=1), SAO_PAULO),
                    value=float(r["Mediana"]),
                    meta={"sd": r.get("DesvioPadrao"), "ref": ref_month.isoformat()},
                )
            )
        return sorted(out, key=lambda o: o.t)


SOURCES = {
    s.name: s
    for s in (
        Coinbase(),
        LbmaGoldPM(),
        ArgentinaBlue(),
        TreasuryPar(),
        FredSeries(),
        SilsoDaily(),
        NoaaSsn(),
        GfzKp(),
        UsgsEvents(),
        LaunchLibrary(),
        BcbIpca(),
        FocusIpca(),
        YahooDaily(),
        FredGraph(),
        Frankfurter(),
    )
}


# =============================================================================================
# The guarded fetch layer
# =============================================================================================


class GuardedFetcher:
    """The only way a model gets data. ``series`` returns observations strictly before the cutoff."""

    def __init__(self, http: Http, guard: LeakGuard, sources: dict[str, Any] | None = None):
        self.http = http
        self.guard = guard
        self.sources = sources or SOURCES

    @property
    def cutoff(self) -> datetime:
        return self.guard.cutoff

    def series(self, source: str, lookback: timedelta, **kw: Any) -> list[Obs]:
        src = self.sources[source]
        start = self.cutoff - lookback
        raw = src.raw(self.http, start, self.cutoff, **kw)
        kept = self.guard.admit(raw, source)
        kept = [o for o in kept if o.t >= start]
        assert_clean(kept, self.cutoff, source)
        return kept


# =============================================================================================
# Geocoding (not time series: no cutoff applies)
# =============================================================================================

NOMINATIM = "https://nominatim.openstreetmap.org/search"


def geocode(http: Http, place: str) -> tuple[float, float] | None:
    try:
        rows = http.get(NOMINATIM, {"q": place, "format": "json", "limit": 1}).json()
    except HttpError as e:
        logger.warning("geocode %r failed: %s", place, e)
        return None
    if not rows:
        return None
    return float(rows[0]["lat"]), float(rows[0]["lon"])


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0088 * 2 * math.asin(math.sqrt(a))
