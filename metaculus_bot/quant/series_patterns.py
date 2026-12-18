"""Series patterns shared by the live M2 classifier and the G2 harness (03b section 1.2, widened).

Pure standard library, no bot imports: ``backtest/_core.py`` loads this file by path, the same way
it loads ``core.py``, so the live module and the replay classify with ONE copy of these rules.

What lives here (everything added after the first G2 run, where recall was 14 of 251 labelled
series questions):

* ``detect_market``: daily market series served by free sources the GitHub runner reaches:
  equities and indices (Yahoo via yfinance), futures (Yahoo), FRED keyless CSV series that do not
  revise (HY OAS, 30-year mortgage, weekly gasoline, Brent spot) and ECB reference FX
  (Frankfurter). Each match names the series, its 03b 3.1 transform, its step calendar and
  whether it is a proxy for the resolving source (a proxy caps confidence at ``medium``).
* ``path_dependent``: wording that makes a value question depend on the PATH (highest, lowest,
  any day, reach, before a date, new record ...). 03b 3.1 forecasts a value at one date, so
  these defer instead of being scored as the wrong quantity (three crypto "touch" binaries were
  scored as closes in the first run).
* ``two_series_or_change``: relative returns, spreads between two series and percent changes.
  A single-series level model is the wrong quantity for them (the two gold-futures-minus-S&P
  questions reached the gold class in the first run).
* ``launch_scope``: which launches a launch question counts (provider, rocket family, site) and
  whether it is a cumulative year-to-date total. The first run scored a filtered launch count
  against the global orbital-launch history; the outcome landed far above the model (-256 pts).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

# ---------------------------------------------------------------------------------------------
# Market series
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MarketSeries:
    series_id: str  # "yf:<symbol>", "fred:<ID>", "fx:<BASE>-<QUOTE>"
    family: str  # G2 class: equity | commodity | rates | fx
    transform: Literal["log", "level"]  # 03b 3.1: log for prices/FX, level for rates and spreads
    calendar: str  # us (NY business days) | weekdays | weekly
    proxy: bool  # the fetched series is not the resolving source itself -> confidence medium
    cite_terms: tuple[str, ...] = ()  # text that counts as citing the source (-> high when not proxy)
    tick: float = 0.01

    @property
    def prefix(self) -> str:
        return self.series_id.split(":", 1)[0]

    @property
    def symbol(self) -> str:
        return self.series_id.split(":", 1)[1]


_PRICE_CTX = re.compile(
    r"\b(close|closes|closing|settle|settles|settlement|price|prices|level|value|stock|shares?|index|quote|trade|"
    r"points?|futures)\b"
)
_EQUITY_CTX = re.compile(r"\b(close|closes|closing|stock|shares?|share price|stock price|settle)\b")

# index names (lowercased text) -> Yahoo symbol
INDEX_SYMBOLS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bnasdaq[- ]100\b|\bndx\b"), "^NDX"),
    (re.compile(r"\bnasdaq composite\b|\bthe nasdaq\b|\bnasdaq close\b|\bnasdaq (?:closes?|closing)\b"), "^IXIC"),
    (re.compile(r"\bs&p ?500\b|\bsp ?500\b|\bstandard (?:&|and) poor'?s 500\b"), "^GSPC"),
    (re.compile(r"\bdow jones industrial average\b|\bdow jones\b|\bdjia\b"), "^DJI"),
    (re.compile(r"\brussell 2000\b"), "^RUT"),
    (re.compile(r"\bibovespa\b"), "^BVSP"),
    (re.compile(r"\bbist[- ]?100\b"), "XU100.IS"),
    (re.compile(r"\bnikkei(?: 225)?\b"), "^N225"),
    (re.compile(r"\bftse 100\b"), "^FTSE"),
    (re.compile(r"\bdax\b"), "^GDAXI"),
    (re.compile(r"\bcac 40\b"), "^FCHI"),
    (re.compile(r"\bkospi\b"), "^KS11"),
    (re.compile(r"\bhang seng\b"), "^HSI"),
    (re.compile(r"\bsensex\b"), "^BSESN"),
    (re.compile(r"\bvix\b|\bcboe volatility index\b"), "^VIX"),
)
_US_INDEX = {"^NDX", "^IXIC", "^GSPC", "^DJI", "^RUT", "^VIX"}

# company names -> ticker, used only with equity wording ("stock price", "close", "shares")
COMPANY_TICKERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bapple\b"), "AAPL"),
    (re.compile(r"\bnvidia\b"), "NVDA"),
    (re.compile(r"\bmicrosoft\b"), "MSFT"),
    (re.compile(r"\btesla\b"), "TSLA"),
    (re.compile(r"\bmoderna\b"), "MRNA"),
    (re.compile(r"\bmicron\b"), "MU"),
    (re.compile(r"\bdelta air lines\b"), "DAL"),
    (re.compile(r"\bspacex\b"), "SPCX"),
    (re.compile(r"\banthropic\b"), "ANT"),
    (re.compile(r"\bamazon\b"), "AMZN"),
    (re.compile(r"\balphabet\b"), "GOOGL"),
    (re.compile(r"\bmeta platforms\b"), "META"),
    (re.compile(r"\bstrategy\b(?= \(mstr\))|\bmicrostrategy\b"), "MSTR"),
)

# raw-case ticker forms
_TICKER_PAREN = re.compile(r"\(([A-Z]{1,5})\)")
_TICKER_CLOSE = re.compile(
    r"(?<![\w.^])([A-Z]{2,5}|[A-Z]{4}\d{1,2}|\d{4}\.[A-Z]{2}|[A-Z]{1,5}\.[A-Z]{1,2})\s+(?:close|closing|settle)\b"
)
_B3 = re.compile(r"^[A-Z]{4}\d{1,2}$")
# all-caps tokens that are never equity tickers in a question title
_NOT_TICKERS = frozenset(
    {
        "US",
        "USA",
        "UK",
        "EU",
        "UN",
        "ECB",
        "CDC",
        "WHO",
        "IMF",
        "EIA",
        "FAO",
        "GDP",
        "CPI",
        "PPI",
        "NFP",
        "ETF",
        "ETFS",
        "AI",
        "UTC",
        "ET",
        "GMT",
        "NBP",
        "CBR",
        "AAA",
        "SAAR",
        "MOM",
        "YOY",
        "IPCA",
        "INDEC",
        "OAS",
        "VIX",
        "BTC",
        "ETH",
        "SOL",
        "XRP",
        "DOGE",
        "ZEC",
        "ADA",
        "LTC",
        "TAC",
        "USD",
        "EUR",
        "PLN",
        "RUB",
        "ARS",
        "JPY",
        "GBP",
        "CNY",
        "BRL",
        "ZAR",
        "SZL",
        "BOB",
        "CHF",
        "CBOT",
        "ICE",
        "NYMEX",
        "WTI",
        "DGS",
        "FRED",
        "NIFC",
        "USDA",
        "AMS",
        "OPEC",
        "IEA",
        "SPR",
        "TSA",
        "CBP",
        "FBI",
        "NOAA",
        "SWPC",
        "USGS",
        "NASA",
        "LL2",
        "B3",
    }
)

# futures and commodities (lowercased text) -> Yahoo symbol; ``futures`` wording or a price word required
FUTURES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bbrent\b"), "BZ=F"),
    (re.compile(r"\bwti\b|\bwest texas intermediate\b|\bnymex crude\b"), "CL=F"),
    (re.compile(r"\bwheat\b"), "ZW=F"),
    (re.compile(r"\bcorn\b"), "ZC=F"),
    (re.compile(r"\bsoybeans?\b"), "ZS=F"),
    (re.compile(r"\bcopper\b"), "HG=F"),
    (re.compile(r"\bhenry hub\b|\bnatural gas futures\b"), "NG=F"),
    (re.compile(r"\bsilver\b"), "SI=F"),
)
_BRENT_SPOT = re.compile(r"\b(spot|eia|dcoilbrenteu)\b")
_COMMODITY_CTX = re.compile(
    r"\b(price|prices|settle|settles|settlement|futures|close|closes|closing|per barrel|bushel)\b"
)

_US_GASOLINE = re.compile(r"\b(regular (?:unleaded )?(?:gas|gasoline)|gas prices?|gasoline prices?|unleaded gas)\b")
_US_WORDS = re.compile(r"u\.s\.|\b(?:us|united states|national average|aaa|nationwide)\b")
_MONTH_SCOPED = re.compile(r"\b(monthly average|for the month|during the month|calendar month)\b")

# FRED keyless series that do not revise (ts_fetch.FRED_NON_REVISING_SERIES plus MORTGAGE30US)
_HY_OAS = re.compile(r"\bhigh[- ]yield (?:option[- ]adjusted spread|oas)\b|\bice bofa us high yield\b|\bbamlh0a0hym2\b")
_MORTGAGE30 = re.compile(r"\b30[- ]year fixed(?:[- ]rate)? mortgage\b|\bmortgage30us\b")

# ECB reference rates (Frankfurter). Currencies the ECB publishes.
ECB_CURRENCIES = frozenset(
    [
        "USD",
        "JPY",
        "BGN",
        "CZK",
        "DKK",
        "GBP",
        "HUF",
        "PLN",
        "RON",
        "SEK",
        "CHF",
        "ISK",
        "NOK",
        "TRY",
        "AUD",
        "BRL",
        "CAD",
        "CNY",
        "HKD",
        "IDR",
        "ILS",
        "INR",
        "KRW",
        "MXN",
        "MYR",
        "NZD",
        "PHP",
        "SGD",
        "THB",
        "ZAR",
        "EUR",
    ]
)
_PAIR = re.compile(r"\b([a-z]{3})\s*/\s*([a-z]{3})\b")
# pegged currencies served by their anchor (proxy): lilangeni 1:1 ZAR
_PEGGED = ((re.compile(r"\bswazi lilangeni\b|\blilangeni\b|\bszl\b"), "USD-ZAR"),)
_FX_SOURCE_OFFICIAL = {
    # a non-ECB fixing of an ECB currency is a proxy (NBP fixes EUR/PLN at about 11:45 Warsaw)
    "nbp": "PLN",
}


def _market_ctx(text: str) -> bool:
    return bool(_PRICE_CTX.search(text))


# company quantities that are not the share price
_NOT_PRICE = re.compile(
    r"\b(earnings|eps|per share|revenue|market cap\w*|capitali[sz]ation|holdings|13f|ipo|dividends?|deliveries)\b"
)


def _equity_from_raw(raw: str, text: str) -> list[str]:
    syms: list[str] = []
    if _NOT_PRICE.search(text):
        return syms
    for m in _TICKER_CLOSE.finditer(raw):
        t = m.group(1)
        if t in _NOT_TICKERS:
            continue
        syms.append(t + ".SA" if _B3.match(t) else t)
    if _EQUITY_CTX.search(text):
        for m in _TICKER_PAREN.finditer(raw):
            t = m.group(1)
            if t not in _NOT_TICKERS:
                syms.append(t)
        if not syms:
            for rx, t in COMPANY_TICKERS:
                if rx.search(text):
                    syms.append(t)
    return list(dict.fromkeys(syms))


def detect_market(raw: str, text: str) -> list[MarketSeries]:
    """Market-series candidates. ``raw`` keeps the original case (tickers); ``text`` is normalized.

    Returns every distinct match; the caller requires exactly one (03b 1.1 step 2).
    """
    out: list[MarketSeries] = []
    # --- rates (FRED keyless, non-revising) ---
    if _HY_OAS.search(text):
        out.append(
            MarketSeries(
                "fred:BAMLH0A0HYM2",
                "rates",
                "level",
                "us",
                proxy=False,
                cite_terms=("fred", "bamlh0a0hym2", "ice bofa"),
            )
        )
    if _MORTGAGE30.search(text):
        out.append(
            MarketSeries(
                "fred:MORTGAGE30US", "rates", "level", "weekly", proxy=False, cite_terms=("freddie mac", "pmms", "fred")
            )
        )
    # --- indices ---
    for rx, sym in INDEX_SYMBOLS:
        if rx.search(text) and _market_ctx(text):
            cal = "us" if sym in _US_INDEX else "weekdays"
            out.append(MarketSeries(f"yf:{sym}", "equity", "log", cal, proxy=True, cite_terms=("yahoo",)))
            break
    # --- single stocks ---
    for sym in _equity_from_raw(raw, text):
        cal = "weekdays" if "." in sym else "us"
        out.append(MarketSeries(f"yf:{sym}", "equity", "log", cal, proxy=True, cite_terms=("yahoo",)))
    # --- futures and commodities ---
    if _COMMODITY_CTX.search(text):
        for rx, sym in FUTURES:
            if rx.search(text):
                if sym == "BZ=F" and _BRENT_SPOT.search(text):
                    out.append(
                        MarketSeries(
                            "fred:DCOILBRENTEU", "commodity", "log", "us", proxy=False, cite_terms=("eia", "fred")
                        )
                    )
                else:
                    out.append(MarketSeries(f"yf:{sym}", "commodity", "log", "us", proxy=True, cite_terms=("yahoo",)))
                break
    if _US_GASOLINE.search(text) and _US_WORDS.search(text) and "diesel" not in text and not _MONTH_SCOPED.search(text):
        # EIA weekly regular gasoline (Monday) as the proxy for the AAA daily national average
        out.append(
            MarketSeries(
                "fred:GASREGW",
                "commodity",
                "log",
                "weekly",
                proxy="aaa" in text or "eia" not in text,
                cite_terms=("eia",),
            )
        )
    # --- FX ---
    out += _fx(text)
    # one series may be reached twice (an index named by symbol and by name): keep the first
    seen: dict[str, MarketSeries] = {}
    for s in out:
        seen.setdefault(s.series_id, s)
    return list(seen.values())


def _fx(text: str) -> list[MarketSeries]:
    out: list[MarketSeries] = []
    for rx, pair in _PEGGED:
        if rx.search(text):
            out.append(MarketSeries(f"fx:{pair}", "fx", "log", "weekdays", proxy=True))
    if not re.search(r"exchange rate|reference rate|\bfix(?:ing)?\b|/", text):
        return out
    for m in _PAIR.finditer(text):
        a, b = m.group(1).upper(), m.group(2).upper()
        if a in ECB_CURRENCIES and b in ECB_CURRENCIES and a != b:
            proxy = any(k in text and _FX_SOURCE_OFFICIAL[k] in (a, b) for k in _FX_SOURCE_OFFICIAL)
            out.append(
                MarketSeries(f"fx:{a}-{b}", "fx", "log", "weekdays", proxy=proxy, cite_terms=("ecb", "frankfurter"))
            )
    if not out and re.search(r"\beuro\b", text) and re.search(r"\b(us dollar|u\.s\. dollar|usd)\b", text):
        out.append(MarketSeries("fx:EUR-USD", "fx", "log", "weekdays", proxy=False, cite_terms=("ecb", "frankfurter")))
    return out


# ---------------------------------------------------------------------------------------------
# Quantity guards for value questions
# ---------------------------------------------------------------------------------------------

_PATH = re.compile(
    r"\b(highest|lowest|maximum|minimum|peak|all-time|intraday|record (?:high|close|closing)|"
    r"new (?:record|high|low|all-time)|at any (?:time|point)|any (?:trading )?day|on any day|every (?:trading )?day|"
    r"reach(?:es|ed)?|hit(?:s)?|touch(?:es)?|fall(?:s)? (?:below|under|to)|drop(?:s)? (?:below|under|to)|"
    r"trade(?:s)? (?:above|below|over|under)|remain(?:s)?|stay(?:s)?|throughout|for the entire|entire month|"
    r"during)\b"
)
_TWO_SERIES = re.compile(
    r"\breturns? (?:exceed|minus|over)|\btotal price returns?\b|\boutperform|\bminus\b|\bversus\b|\bvs\.?\s|"
    r"\bdifference between\b|\bspread between\b|\bpercentage change\b|\bpercent change\b|% change|\bday over day\b|"
    r"\bpct change\b|\bhigher on .{3,40} than on\b|\blower on .{3,40} than on\b|\bratio\b|"
    r"\b(?:bull-bear|nob|oat-bund|spark) spread\b"
)


def path_dependent(text: str) -> str | None:
    """The matched path word when a value question resolves on the path, not on one date's value."""
    m = _PATH.search(text)
    return m.group(1) if m else None


def two_series_or_change(text: str) -> bool:
    return bool(_TWO_SERIES.search(text))


# ---------------------------------------------------------------------------------------------
# Launch scope
# ---------------------------------------------------------------------------------------------

LAUNCH_EXTRA = re.compile(
    r"\b(?:falcon(?:[ -]?(?:9|heavy|family))?(?:\s*/\s*heavy)?|spacex|rocket lab|electron)\s+(?:orbital\s+)?launch(?:es| attempts)\b"
)
# stock-of-objects questions and single named flights are not launch counts
LAUNCH_NOT_COUNT = re.compile(
    r"\bin orbit\b|\bon orbit\b|\bsatellites?\b|\bstarlink sats\b|\bstarship flight\b|\bflight \d+\b|"
    r"\breach orbit\b|\bspacewalk\b"
)
_YTD = re.compile(
    r"\bytd\b|\byear[- ]to[- ]date\b|\bso far (?:in|this year)\b|\bsince (?:january|jan\.?) 1\b|"
    r"\bin (?:20\d\d|the year)\b.{0,40}\bas of\b|\bas of\b.{0,40}\b(?:in|for) 20\d\d\b|\b20\d\d (?:ytd|total)\b"
)


@dataclass(frozen=True)
class LaunchScope:
    provider: str | None = None  # launch service provider name (LL2 launch_service_provider.name), lowercased
    rocket: str | None = None  # rocket configuration family prefix, lowercased ("falcon")
    site: str | None = None  # pad location name fragment, lowercased ("jiuquan")
    cumulative: bool = False  # year-to-date total: the window starts on January 1 of the target year

    @property
    def label(self) -> str:
        parts = [p for p in (self.provider, self.rocket, self.site) if p]
        return "+".join(parts) if parts else "all"


_SITES = (
    "jiuquan",
    "taiyuan",
    "xichang",
    "wenchang",
    "baikonur",
    "plesetsk",
    "vostochny",
    "kourou",
    "sriharikota",
    "vandenberg",
    "cape canaveral",
    "kennedy",
    "mahia",
    "tanegashima",
)


def launch_scope(text: str) -> LaunchScope:
    rocket = "falcon" if re.search(r"\bfalcon\b", text) else None
    provider = None
    if rocket is None and re.search(r"\bspacex\b", text):
        provider = "spacex"
    elif re.search(r"\brocket lab\b|\belectron\b", text):
        provider = "rocket lab"
    site = next((s for s in _SITES if s in text), None)
    return LaunchScope(provider=provider, rocket=rocket, site=site, cumulative=bool(_YTD.search(text)))


def launch_matches(scope: LaunchScope, provider: str, rocket: str, location: str) -> bool:
    """Whether one launch (LL2 provider name, rocket configuration name, pad location name) is counted."""
    if scope.provider and scope.provider not in provider.lower():
        return False
    if scope.rocket and not rocket.lower().startswith(scope.rocket):
        return False
    return not (scope.site and scope.site not in location.lower())
