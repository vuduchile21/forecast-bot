"""Live quote and data age for price, FX and yield questions (14_edge_plan_locked "Build now" 2; edge H, prompt part).

The financial-data section already prints each series' latest daily close with its date. What a forecaster
on a short-window price question also needs is the freshest quote there is and exactly how old it is: a
"latest close" from Friday read on Monday looks current. This module adds one block at the top of the
financial-data section:

    ## Live quote and data age
    _now = 2026-12-16T15:04Z. Age is now - last_obs_ts (the timestamp of the last observation served)._
    - EURUSD=X (FX, yfinance 1-minute bars): **1.0832**, last_obs_ts 2026-12-16T15:02Z, age 2 min

Kinds: ``fx`` (Yahoo ``XXX=X`` / FRED ``DEXxxxx``), ``yield`` (FRED Treasury/TIPS yields and spreads, Yahoo
``^TNX``-style yield indices) and ``price`` (every other ticker: equities, indices, futures, crypto). Other
FRED series (CPI, payrolls) are not quotes and get no line. Benchmarking never calls this (no historical
"now"); the provider skips it there.

Transport: yfinance (the provider's own client) for tickers, ``ts_fetch`` (keyless fredgraph) for FRED.
Every fetch is behind ``QuoteFetcher`` so tests inject fakes; a failed fetch drops its line, never the section.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Literal

import pandas as pd
import yfinance

from metaculus_bot.research import ts_fetch
from metaculus_bot.research.fx_identifiers import is_fred_fx_series, is_yahoo_fx_ticker

logger = logging.getLogger(__name__)

SeriesKind = Literal["price", "fx", "yield"]

# FRED yields: constant-maturity Treasuries, bills, TIPS, the 10y-2y / 10y-3m spreads, corporate/mortgage rates.
_FRED_YIELD_RE = re.compile(
    r"^(?:DGS\d+(?:MO)?|DTB\d+(?:WK|MO)?|DFII\d+|T10Y2Y|T10Y3M|T5YIE|T10YIE|BAMLH0A0HYM2(?:EY)?|"
    r"BAMLC0A0CM(?:EY)?|MORTGAGE\d+US|DPRIME|SOFR\d*|EFFR|DFF|IORB|DPCREDIT)$"
)
_YAHOO_YIELD_TICKERS = frozenset({"^TNX", "^IRX", "^FVX", "^TYX"})
# Staleness thresholds for the age flag: a quote older than this on a weekday is called out as stale.
STALE_AFTER: dict[SeriesKind, timedelta] = {
    "price": timedelta(hours=26),  # decision 17's daily freshness limit (Coinbase daily 26h)
    "fx": timedelta(hours=26),
    "yield": timedelta(days=4),  # daily H.15 prints, a weekend and a holiday
}
MAX_LIVE_QUOTES = 6


@dataclass(frozen=True)
class QuoteTarget:
    symbol: str
    kind: SeriesKind
    source: Literal["yfinance", "fred"]


@dataclass(frozen=True)
class LiveQuote:
    target: QuoteTarget
    value: float
    last_obs_ts: datetime  # tz-aware UTC
    resolution: str  # "1-minute bars", "daily close", "daily observation"


def classify_targets(tickers: Iterable[str], fred_series: Iterable[str]) -> list[QuoteTarget]:
    """Which of the provider's identifiers are quotes (price / FX / yield), in order, capped."""
    targets: list[QuoteTarget] = []
    for ticker in tickers:
        sym = ticker.strip().upper()
        if not sym:
            continue
        if is_yahoo_fx_ticker(sym):
            targets.append(QuoteTarget(sym, "fx", "yfinance"))
        elif sym in _YAHOO_YIELD_TICKERS:
            targets.append(QuoteTarget(sym, "yield", "yfinance"))
        else:
            targets.append(QuoteTarget(sym, "price", "yfinance"))
    for series in fred_series:
        sid = series.strip().upper()
        if is_fred_fx_series(sid):
            targets.append(QuoteTarget(sid, "fx", "fred"))
        elif _FRED_YIELD_RE.match(sid):
            targets.append(QuoteTarget(sid, "yield", "fred"))
    seen: set[str] = set()
    unique = [t for t in targets if not (t.symbol in seen or seen.add(t.symbol))]
    return unique[:MAX_LIVE_QUOTES]


# --------------------------------------------------------------------------------- fetchers


def _to_utc(ts: pd.Timestamp | datetime) -> datetime:
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize(UTC)
    return stamp.tz_convert(UTC).to_pydatetime()


def _last_valid(frame: pd.DataFrame | pd.Series, column: str = "Close") -> tuple[datetime, float] | None:
    series = frame[column] if isinstance(frame, pd.DataFrame) else frame
    series = series.dropna()
    if series.empty:
        return None
    value = float(series.iloc[-1])
    if not math.isfinite(value):
        return None
    return _to_utc(series.index[-1]), value


def yfinance_quote(symbol: str) -> tuple[datetime, float, str] | None:
    """Freshest yfinance quote: the last 1-minute bar of the last 5 days, else the last daily close."""
    ticker = yfinance.Ticker(symbol)
    intraday = ticker.history(period="5d", interval="1m", prepost=True)
    if intraday is not None and not intraday.empty:
        last = _last_valid(intraday)
        if last is not None:
            return last[0], last[1], "1-minute bars"
    daily = ticker.history(period="10d", interval="1d")
    if daily is not None and not daily.empty:
        last = _last_valid(daily)
        if last is not None:
            # A daily bar's index is the session date at exchange midnight; the close prints at that session's end,
            # so the observation is no later than the next midnight. Use the session date's end as last_obs_ts.
            ts = last[0]
            return ts, last[1], "daily close"
    return None


def fred_quote(series_id: str, today: date) -> tuple[datetime, float, str] | None:
    """Latest FRED observation (keyless fredgraph via ts_fetch). FRED dates the observation, not the minute."""
    series = ts_fetch.fetch_series(ts_fetch.SeriesSpec(source="fred", series_id=series_id), today, lookback_years=1)
    series = series.dropna()
    if series.empty:
        return None
    obs_date = pd.Timestamp(series.index[-1]).date()
    # The H.15 daily value for date D is published the next business day; D's end is the earliest honest stamp.
    return datetime.combine(obs_date, time(23, 59), tzinfo=UTC), float(series.iloc[-1]), "daily observation"


QuoteFetcher = Callable[[QuoteTarget, datetime], "tuple[datetime, float, str] | None"]


def default_fetcher(target: QuoteTarget, now: datetime) -> tuple[datetime, float, str] | None:
    if target.source == "fred":
        return fred_quote(target.symbol, now.date())
    return yfinance_quote(target.symbol)


def fetch_live_quotes(
    targets: Iterable[QuoteTarget], now: datetime, fetcher: QuoteFetcher = default_fetcher
) -> list[LiveQuote]:
    quotes: list[LiveQuote] = []
    for target in targets:
        try:
            got = fetcher(target, now)
        except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: a failed quote drops its line only
            logger.warning("LIVE_QUOTE_FAILED: symbol=%s error=%s", target.symbol, type(exc).__name__)
            continue
        if got is None:
            continue
        ts, value, resolution = got
        ts = _to_utc(ts)
        if ts > now + timedelta(minutes=5):
            # A future timestamp is a vendor or tz bug; never present it as fresher than now.
            logger.warning("LIVE_QUOTE_FUTURE_TS: symbol=%s", target.symbol)
            ts = now
        quotes.append(LiveQuote(target=target, value=value, last_obs_ts=ts, resolution=resolution))
    return quotes


# --------------------------------------------------------------------------------- rendering


def format_age(age: timedelta) -> str:
    seconds = max(0.0, age.total_seconds())
    if seconds < 2 * 3600:
        return f"{seconds / 60:.0f} min"
    if seconds < 72 * 3600:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} days"


def _fmt_value(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:,.2f}"
    if abs(value) >= 1:
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _is_stale(quote: LiveQuote, now: datetime) -> bool:
    if quote.target.symbol.endswith("-USD"):  # 24/7 crypto: no weekend excuse
        return now - quote.last_obs_ts > STALE_AFTER["price"]
    if now.weekday() >= 5 or (now.weekday() == 0 and now.hour < 22):
        return now - quote.last_obs_ts > STALE_AFTER[quote.target.kind] + timedelta(days=2)
    return now - quote.last_obs_ts > STALE_AFTER[quote.target.kind]


def render_live_quote_block(quotes: list[LiveQuote], now: datetime) -> str:
    """The prompt block; "" when there is no quote (an empty section is absent, as in financial_data)."""
    if not quotes:
        return ""
    lines = [
        "## Live quote and data age",
        f"_now = {now.astimezone(UTC).strftime('%Y-%m-%dT%H:%MZ')}. Age is now - last_obs_ts, the timestamp of the "
        "last observation the source served. Anchor on the quote, then reason about what can move it in the time "
        "left; an old last_obs_ts means the market or the series has not printed since._",
    ]
    for q in quotes:
        age = now - q.last_obs_ts
        line = (
            f"- {q.target.symbol} ({q.target.kind}, {q.target.source} {q.resolution}): **{_fmt_value(q.value)}**, "
            f"last_obs_ts {q.last_obs_ts.strftime('%Y-%m-%dT%H:%MZ')}, age {format_age(age)}"
        )
        if _is_stale(q, now):
            line += " — ⚠ older than this series' normal cadence; treat it as stale"
        lines.append(line)
    return "\n".join(lines)


def build_live_quote_section(
    tickers: Iterable[str],
    fred_series: Iterable[str],
    *,
    now: datetime | None = None,
    fetcher: QuoteFetcher | None = None,
) -> str:
    """Sync (the provider runs it in a thread): classify, fetch, render."""
    now = now or datetime.now(UTC)
    targets = classify_targets(tickers, fred_series)
    if not targets:
        return ""
    return render_live_quote_block(fetch_live_quotes(targets, now, fetcher or default_fetcher), now)
