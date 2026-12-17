"""Resolution-source API fallbacks for blocked hosts: BLS API v2, the IMF DataMapper API, yfinance (edges-1 item 3).

E5 #2 / red-team G: about 20% of resolution-source fetches stay blocked after the whole escalation ladder, and
the hosts that refuse us most (bls.gov answers bots 403; imf.org; ticker pages on nasdaq.com, marketwatch.com,
google.com/finance, cnbc.com, wsj.com) all have a public data API behind the same numbers. The known-API rung 0
already answers URLs a public API serves EXACTLY (FRED, Yahoo, Kalshi, EDGAR). These fallbacks are different:
they fire only AFTER the page ladder failed for a cited URL, and they serve the data behind the page rather than
the page, so each section says so in its own lead line.

* ``bls``: ``data.bls.gov/timeseries/<id>``-style URLs map to their series id; a news-release or program page
  (``bls.gov/news.release/cpi.nr0.htm``, ``bls.gov/cpi/``) maps to that release's headline series
  (``RELEASE_SERIES``). One POST to ``api.bls.gov/publicAPI/v2/timeseries/data/`` (``BLS_API_KEY`` optional;
  without it BLS applies its unregistered daily limits).
* ``imf``: ``imf.org/external/datamapper/<INDICATOR>@<DATASET>/<ISO>/...`` maps to
  ``imf.org/external/datamapper/api/v1/<INDICATOR>/<ISO>...``. Years from the current one on are WEO projections.
* ``yfinance``: quote pages on the hosts above map to a Yahoo symbol, served by the existing
  ``backends.yahoo_history`` (yfinance, the provider's own client).

Wired in ``resolution_source.fetch_resolution_sources`` (the "resolution-source ladder" of docs/research.md):
after the page phase, inside what remains of the provider's 45 s wall. A served fallback replaces the failed
result with route ``known_api`` (its caveat already says the section came from a public API rather than the
page). Every network call goes through the provider's own aiohttp session, so tests inject a fake session.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import parse_qs, urlparse

import aiohttp

from metaculus_bot.research.known_api import backends
from metaculus_bot.research.known_api.result import KnownApiResult
from metaculus_bot.research.market_retrieval.http import PLATFORM_HTTP_TIMEOUT, read_json_capped

logger = logging.getLogger(__name__)

BLS_API_URL = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
BLS_API_KEY_ENV = "BLS_API_KEY"
IMF_DATAMAPPER_API = "https://www.imf.org/external/datamapper/api/v1"
RESOLUTION_FALLBACKS_ENABLED_ENV = "RESOLUTION_FALLBACKS_ENABLED"
BLS_YEARS_BACK = 2
BLS_ROWS_SHOWN = 14
IMF_YEARS_SHOWN = 8
MAX_IMF_COUNTRIES = 6
MAX_BLS_SERIES = 4

# A BLS series id: letters then digits/letters (CUUR0000SA0, CES0000000001, LNS14000000, JTS000000000000000JOL).
_BLS_ID = r"[A-Z]{2,4}[A-Z0-9]{5,24}"
_BLS_ID_RE = re.compile(rf"\A{_BLS_ID}\Z")
_BLS_TIMESERIES_PATH_RE = re.compile(rf"/(?:dataViewer/view/)?timeseries/({_BLS_ID})", re.IGNORECASE)
_BLS_RELEASE_PATH_RE = re.compile(
    r"/news\.release/(?:archives/)?([a-z_]+?)(?:_\d+)?(?:\.[a-z0-9]+)?\.htm", re.IGNORECASE
)
_BLS_PROGRAM_PATH_RE = re.compile(r"\A/(cpi|ces|cps|ppi|jlt|eci|lpc|mxp)(?:/|\Z)", re.IGNORECASE)
_BLS_HOSTS = frozenset({"www.bls.gov", "bls.gov", "data.bls.gov", "beta.bls.gov", "api.bls.gov"})

# Headline series per release (BLS series-id formats, bls.gov/help/hlpforma.htm). The first id is the one the
# release's headline number is computed from; the rest are the companions questions most often cite.
RELEASE_SERIES: dict[str, tuple[str, ...]] = {
    "cpi": ("CUSR0000SA0", "CUUR0000SA0", "CUSR0000SA0L1E"),  # CPI-U all items SA, NSA, core SA
    "empsit": ("CES0000000001", "LNS14000000", "CES0500000003"),  # payrolls, unemployment rate, avg hourly earnings
    "ppi": ("WPSFD4", "WPUFD4"),  # PPI final demand SA, NSA
    "jolts": ("JTS000000000000000JOL", "JTS000000000000000HIL", "JTS000000000000000QUL"),  # openings, hires, quits
    "eci": ("CIU1010000000000I",),  # ECI civilian total compensation, 12-month % change
    "prod2": ("PRS85006092",),  # nonfarm business labor productivity, % change SAAR
    "ximpim": ("EIUIR", "EIUIQ"),  # import / export price indexes, all commodities
}
_PROGRAM_TO_RELEASE = {"cpi": "cpi", "ces": "empsit", "cps": "empsit", "ppi": "ppi", "jlt": "jolts", "eci": "eci"}
_PROGRAM_TO_RELEASE |= {"lpc": "prod2", "mxp": "ximpim"}

# Ticker pages -> Yahoo symbols.
_INDEX_TO_YAHOO = {
    "spx": "^GSPC",
    ".spx": "^GSPC",
    ".inx": "^GSPC",
    "djia": "^DJI",
    ".dji": "^DJI",
    "comp": "^IXIC",
    ".ixic": "^IXIC",
    "ndx": "^NDX",
    ".ndx": "^NDX",
    "vix": "^VIX",
    ".vix": "^VIX",
    "rut": "^RUT",
    ".rut": "^RUT",
    "us10y": "^TNX",
    "tmubmusd10y": "^TNX",
}
_CRYPTO_SLUG_TO_YAHOO = {
    "bitcoin": "BTC-USD",
    "ethereum": "ETH-USD",
    "solana": "SOL-USD",
    "xrp": "XRP-USD",
    "dogecoin": "DOGE-USD",
    "cardano": "ADA-USD",
}
_SYMBOL_RE = re.compile(r"\A\^?[A-Z0-9][A-Z0-9.\-]{0,11}(?:=X)?\Z")


@dataclass(frozen=True, slots=True)
class FallbackCall:
    kind: Literal["bls", "imf", "yfinance"]
    canonical_url: str
    note: str = ""
    bls_series_ids: tuple[str, ...] = ()
    imf_indicator: str | None = None
    imf_countries: tuple[str, ...] = ()
    ticker: str | None = None


def _host(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


# ------------------------------------------------------------------------------------------- translate


def _translate_bls(url: str) -> FallbackCall | None:
    parsed = urlparse(url)
    ids: list[str] = []
    for value in parse_qs(parsed.query).get("series_id", []):
        ids.extend(part.upper() for part in value.split(",") if _BLS_ID_RE.match(part.upper()))
    match = _BLS_TIMESERIES_PATH_RE.search(parsed.path)
    if match:
        ids.append(match.group(1).upper())
    api_path = re.search(rf"/timeseries/data/({_BLS_ID})", parsed.path, re.IGNORECASE)
    if api_path:
        ids.append(api_path.group(1).upper())
    if ids:
        ids = list(dict.fromkeys(ids))[:MAX_BLS_SERIES]
        return FallbackCall(
            kind="bls", canonical_url=f"https://data.bls.gov/timeseries/{ids[0]}", bls_series_ids=tuple(ids)
        )
    release = None
    rel_match = _BLS_RELEASE_PATH_RE.search(parsed.path)
    if rel_match:
        release = rel_match.group(1).lower()
    else:
        prog = _BLS_PROGRAM_PATH_RE.match(parsed.path)
        if prog:
            release = _PROGRAM_TO_RELEASE.get(prog.group(1).lower())
    if release in RELEASE_SERIES:
        return FallbackCall(
            kind="bls",
            canonical_url=url,
            bls_series_ids=RELEASE_SERIES[release],
            note=(
                f"The cited BLS page could not be fetched; these are the headline series of the `{release}` release "
                "from the BLS API, not the page's text. Check the question names the same series and seasonal "
                "adjustment before relying on them."
            ),
        )
    return None


def _translate_imf(url: str) -> FallbackCall | None:
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")
    api = re.match(r"\A/external/datamapper/api/v1/([A-Za-z0-9_]+)((?:/[A-Za-z0-9_]+)*)\Z", path)
    page = re.match(r"\A/external/datamapper/([A-Za-z0-9_]+)(?:@[A-Za-z0-9_]+)?((?:/[A-Za-z0-9_]+)*)\Z", path)
    match = api or page
    if not match or match.group(1).lower() in ("api", "profile", "datasets", "regions", "countries"):
        return None
    indicator = match.group(1).upper()
    countries = tuple(c.upper() for c in match.group(2).split("/") if c)[:MAX_IMF_COUNTRIES]
    return FallbackCall(
        kind="imf",
        canonical_url=f"https://www.imf.org/external/datamapper/{indicator}",
        imf_indicator=indicator,
        imf_countries=countries,
    )


def _nasdaq(parts: list[str], lower: list[str]) -> str | None:
    if len(parts) < 3 or lower[0] != "market-activity":
        return None
    if lower[1] in ("stocks", "etf", "funds-and-etfs"):
        return _clean_symbol(parts[2])
    if lower[1] == "index":
        return _INDEX_TO_YAHOO.get(lower[2])
    return f"{parts[2].upper()}-USD" if lower[1] == "cryptocurrency" else None


def _marketwatch(parts: list[str], lower: list[str]) -> str | None:
    if len(parts) < 3 or lower[0] != "investing":
        return None
    kind, ident = lower[1], lower[2]
    if kind in ("stock", "fund"):
        return _clean_symbol(parts[2])
    if kind in ("index", "bond"):
        return _INDEX_TO_YAHOO.get(ident)
    if kind == "currency" and len(ident) == 6:
        return f"{ident.upper()}=X"
    return f"{ident[:-3].upper()}-USD" if kind == "cryptocurrency" and ident.endswith("usd") else None


def _google_finance(parts: list[str], lower: list[str]) -> str | None:
    if len(parts) < 3 or lower[:2] != ["finance", "quote"]:
        return None
    sym, _, venue = parts[2].partition(":")
    if sym.startswith("."):
        return _INDEX_TO_YAHOO.get(sym.lower())
    if re.fullmatch(r"[A-Z]{3,4}-[A-Z]{3}", sym) and not venue:
        base, quote = sym.split("-")
        return f"{base}-{quote}" if base in _CRYPTO_BASES else f"{base}{quote}=X"
    return _clean_symbol(sym)


def _cnbc(parts: list[str], lower: list[str]) -> str | None:
    if len(parts) < 2 or lower[0] != "quotes":
        return None
    return _INDEX_TO_YAHOO.get(lower[1]) or _clean_symbol(parts[1])


def _wsj(parts: list[str], lower: list[str]) -> str | None:
    if "quotes" not in lower:
        return None
    idx = lower.index("quotes")
    if idx + 1 >= len(parts):
        return None
    raw = parts[-1] if lower[idx + 1] in ("index", "fx", "bond") else parts[idx + 1]
    return _INDEX_TO_YAHOO.get(raw.lower()) or _clean_symbol(raw)


def _coinmarketcap(parts: list[str], lower: list[str]) -> str | None:
    return _CRYPTO_SLUG_TO_YAHOO.get(lower[1]) if len(parts) >= 2 and lower[0] == "currencies" else None


_CRYPTO_BASES = frozenset({"BTC", "ETH", "SOL", "XRP", "DOGE", "ADA"})
_TICKER_PAGE_HOSTS = (
    ("nasdaq.com", _nasdaq),
    ("marketwatch.com", _marketwatch),
    ("google.com", _google_finance),
    ("cnbc.com", _cnbc),
    ("wsj.com", _wsj),
    ("coinmarketcap.com", _coinmarketcap),
)


def _clean_symbol(raw: str) -> str | None:
    symbol = raw.upper()
    return symbol if _SYMBOL_RE.match(symbol) else None


def _yahoo_symbol_from_page(host: str, path: str) -> str | None:
    parts = [p for p in path.split("/") if p]
    lower = [p.lower() for p in parts]
    for suffix, reader in _TICKER_PAGE_HOSTS:
        if host == suffix or host.endswith("." + suffix):
            return reader(parts, lower)
    return None


def _translate_ticker(url: str) -> FallbackCall | None:
    parsed = urlparse(url)
    symbol = _yahoo_symbol_from_page(_host(url), parsed.path)
    if symbol is None:
        return None
    return FallbackCall(
        kind="yfinance",
        canonical_url=f"https://finance.yahoo.com/quote/{symbol}/history/",
        ticker=symbol,
        note=(
            f"The cited quote page could not be fetched; this is `{symbol}`'s daily history from Yahoo Finance "
            "(yfinance). Prices can differ slightly from the cited venue's own print."
        ),
    )


def translate_fallback(url: str) -> FallbackCall | None:
    """The API fallback for a cited URL whose page could not be fetched, or None when no fallback owns the host."""
    host = _host(url)
    if host in _BLS_HOSTS:
        return _translate_bls(url)
    if host in ("www.imf.org", "imf.org"):
        return _translate_imf(url)
    return _translate_ticker(url)


# ------------------------------------------------------------------------------------------- backends


def _timeout() -> aiohttp.ClientTimeout:
    return aiohttp.ClientTimeout(total=PLATFORM_HTTP_TIMEOUT, sock_read=PLATFORM_HTTP_TIMEOUT)


def _bls_rows(series: dict[str, Any]) -> list[tuple[str, str, str, bool]]:
    rows = []
    for obs in series.get("data") or []:
        period = str(obs.get("period", ""))
        if not re.fullmatch(r"[MQAS]\d{2}", period) or period == "M13":
            continue
        footnotes = {str(f.get("code", "")) for f in (obs.get("footnotes") or []) if isinstance(f, dict)}
        label = f"{obs.get('year')} {obs.get('periodName') or period}"
        rows.append((f"{obs.get('year')}-{period}", label, str(obs.get("value", "")), "P" in footnotes))
    rows.sort(key=lambda r: r[0])
    return rows


def _pct(new: str, old: str) -> str | None:
    try:
        a, b = float(new), float(old)
    except ValueError:
        return None
    return None if b == 0 else f"{(a / b - 1) * 100:+.1f}%"


def render_bls(payload: dict[str, Any], call: FallbackCall) -> KnownApiResult:
    status = str(payload.get("status", ""))
    series_list = (payload.get("Results") or {}).get("series") or []
    if status != "REQUEST_SUCCEEDED" or not series_list:
        message = "; ".join(str(m) for m in payload.get("message") or []) or status or "no series"
        return KnownApiResult(status="error", content_markdown=f"BLS API: {message}", source_url=call.canonical_url)
    blocks: list[str] = []
    for series in series_list:
        sid = str(series.get("seriesID", ""))
        rows = _bls_rows(series)
        if not rows:
            continue
        lines = [f"### BLS series {sid} (BLS Public Data API v2)", f"Source: https://data.bls.gov/timeseries/{sid}"]
        latest = rows[-1]
        lines.append(f"- Latest: **{latest[2]}** ({latest[1]}){' — preliminary' if latest[3] else ''}")
        if len(rows) >= 13 and rows[-1][0].split("-")[1].startswith("M"):
            change = _pct(rows[-1][2], rows[-13][2])
            if change:
                lines.append(f"- Change over 12 periods: {change} (computed from the index levels above)")
        lines.append("")
        lines.append("| Period | Value |")
        lines.append("|---|---|")
        for _key, label, value, prelim in rows[-BLS_ROWS_SHOWN:]:
            lines.append(f"| {label} | {value}{' (P)' if prelim else ''} |")
        blocks.append("\n".join(lines))
    if not blocks:
        return KnownApiResult(
            status="empty", content_markdown="BLS API returned no observations.", source_url=call.canonical_url
        )
    lead = f"_{call.note}_\n\n" if call.note else ""
    return KnownApiResult(
        status="ok",
        content_markdown=lead + "\n\n".join(blocks),
        source_url=call.canonical_url,
        links=[call.canonical_url],
    )


async def bls_series(session: Any, call: FallbackCall, *, today: datetime | None = None) -> KnownApiResult:
    year = (today or datetime.now(UTC)).year
    body: dict[str, Any] = {
        "seriesid": list(call.bls_series_ids),
        "startyear": str(year - BLS_YEARS_BACK),
        "endyear": str(year),
    }
    key = os.getenv(BLS_API_KEY_ENV, "").strip()
    if key:
        body["registrationkey"] = key
    try:
        async with session.post(BLS_API_URL, json=body, timeout=_timeout()) as resp:
            if resp.status != 200:
                return KnownApiResult(
                    status="error", content_markdown=f"BLS API HTTP {resp.status}", source_url=call.canonical_url
                )
            payload = await read_json_capped(resp, label="bls api")
    except (TimeoutError, aiohttp.ClientError) as exc:
        return KnownApiResult(
            status="error", content_markdown=f"BLS API {type(exc).__name__}", source_url=call.canonical_url
        )
    if not isinstance(payload, dict):
        return KnownApiResult(
            status="error", content_markdown="BLS API: unreadable body", source_url=call.canonical_url
        )
    return render_bls(payload, call)


def render_imf(
    payload: dict[str, Any], call: FallbackCall, *, label: str = "", unit: str = "", year: int
) -> KnownApiResult:
    indicator = call.imf_indicator or ""
    by_country = ((payload.get("values") or {}).get(indicator)) or {}
    if not isinstance(by_country, dict) or not by_country:
        return KnownApiResult(
            status="empty", content_markdown=f"IMF DataMapper: no values for {indicator}", source_url=call.canonical_url
        )
    countries = list(call.imf_countries) or sorted(by_country)[:MAX_IMF_COUNTRIES]
    years = sorted({int(y) for c in countries for y in (by_country.get(c) or {}) if str(y).isdigit()})
    window = [y for y in years if y >= year - IMF_YEARS_SHOWN + 3][:IMF_YEARS_SHOWN]
    if not window:
        return KnownApiResult(
            status="empty",
            content_markdown=f"IMF DataMapper: no recent years for {indicator}",
            source_url=call.canonical_url,
        )
    title = f"{indicator}" + (f" — {label}" if label else "") + (f" ({unit})" if unit else "")
    lines = [
        f"### IMF DataMapper {title}",
        f"Source: {call.canonical_url} (IMF DataMapper API; years marked * are WEO projections)",
        "",
        "| Country | " + " | ".join(f"{y}{'*' if y >= year else ''}" for y in window) + " |",
        "|---|" + "---|" * len(window),
    ]
    for c in countries:
        values = by_country.get(c) or {}
        cells = [f"{values[str(y)]}" if str(y) in values else "" for y in window]
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    return KnownApiResult(
        status="ok", content_markdown="\n".join(lines), source_url=call.canonical_url, links=[call.canonical_url]
    )


async def _get_json(session: Any, url: str, label: str) -> Any | None:
    try:
        async with session.get(url, timeout=_timeout()) as resp:
            if resp.status != 200:
                return None
            return await read_json_capped(resp, label=label)
    except (TimeoutError, aiohttp.ClientError):
        return None


async def imf_indicator(session: Any, call: FallbackCall, *, today: datetime | None = None) -> KnownApiResult:
    path = "/".join([call.imf_indicator or "", *call.imf_countries])
    data = await _get_json(session, f"{IMF_DATAMAPPER_API}/{path}", "imf datamapper")
    if not isinstance(data, dict):
        return KnownApiResult(
            status="error", content_markdown="IMF DataMapper API unavailable", source_url=call.canonical_url
        )
    meta = await _get_json(session, f"{IMF_DATAMAPPER_API}/indicators/{call.imf_indicator}", "imf indicator")
    info = ((meta or {}).get("indicators") or {}).get(call.imf_indicator or "", {}) if isinstance(meta, dict) else {}
    return render_imf(
        data,
        call,
        label=str(info.get("label") or ""),
        unit=str(info.get("unit") or ""),
        year=(today or datetime.now(UTC)).year,
    )


async def run_fallback(session: Any, call: FallbackCall) -> KnownApiResult:
    if call.kind == "bls":
        return await bls_series(session, call)
    if call.kind == "imf":
        return await imf_indicator(session, call)
    assert call.ticker is not None
    result = await backends.yahoo_history(ticker=call.ticker)
    if result.status == "ok" and call.note:
        return KnownApiResult(
            status="ok",
            content_markdown=f"_{call.note}_\n\n{result.content_markdown}",
            source_url=result.source_url,
            links=list(result.links),
            local_payload=result.local_payload,
        )
    return result


def fallbacks_enabled() -> bool:
    return os.getenv(RESOLUTION_FALLBACKS_ENABLED_ENV, "true").strip().lower() not in ("0", "false", "no", "off")
