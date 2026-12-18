"""The widened G2 classes (equities, futures, FRED keyless, ECB FX, gold proxy) and the launch-scope fix.

All offline: Yahoo goes through ``Http.cached_call`` with a stub, the HTTP sources through ``FixtureTransport``.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from backtest import sources
from backtest.classifier import classify
from backtest.leakguard import LeakGuard
from backtest.models import Defer, build_forecast, to_posted
from backtest.net import FixtureTransport, Http, HttpError, Response
from backtest.run_g2 import replay_question
from backtest.sources import GuardedFetcher

OPEN = "2026-08-24T12:00:00Z"


def _bdays(end: date, n: int) -> list[date]:
    out, d = [], end
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d -= timedelta(days=1)
    return out[::-1]


def _walk(n: int, start: float, vol: float, seed: int) -> list[float]:
    r = np.random.default_rng(seed)
    return list(start * np.exp(np.cumsum(r.normal(0, vol, n))))


class StubYahoo(Http):
    """Http whose cached_call serves a synthetic Yahoo history (the yfinance call is never made)."""

    def __init__(self, transport, series: dict[str, list[tuple[str, float]]]):
        super().__init__(transport, min_interval=0, host_intervals={})
        self.series = series
        self.yahoo_calls: list[str] = []

    def cached_call(self, key, fn):
        sym, year = key.split(":")[1], int(key.split(":")[2][:4])
        self.yahoo_calls.append(key)
        return [(d, v) for d, v in self.series[sym] if d.startswith(str(year))]


def _http() -> StubYahoo:
    tr = FixtureTransport()
    days = _bdays(date(2026, 8, 24), 1300)  # through the open day itself: its close must be dropped
    yahoo = {
        sym: list(zip([d.isoformat() for d in days], _walk(len(days), start, 0.006, i), strict=True))
        for i, (sym, start) in enumerate([("AAPL", 300.0), ("BZ=F", 80.0), ("GC=F", 4000.0), ("^GSPC", 6500.0)])
    }
    # FRED keyless CSV: HY OAS (level, percent)
    oas = [f"{d.isoformat()},{3.0 + 0.3 * math.sin(i / 40):.2f}" for i, d in enumerate(days)]
    tr.add(sources.FredGraph.URL, Response(200, "observation_date,BAMLH0A0HYM2\n" + "\n".join(oas)))
    # Frankfurter: one year per call
    for y in range(2021, 2027):
        rates = {
            d.isoformat(): {"USD": round(1.1 + 0.02 * math.sin(i / 30), 4)} for i, d in enumerate(days) if d.year == y
        }
        tr.add(
            sources.Frankfurter.URL.format(start=f"{y}-01-01", end=f"{y}-12-31"),
            Response(200, json.dumps({"rates": rates})),
        )
    return StubYahoo(tr, yahoo)


def _q(title, qtype, resolution, *, lo=None, hi=None, criteria="", **kw):
    q = {
        "question_id": abs(hash(title)) % 10**6,
        "post_id": 7,
        "status": "resolved",
        "type": qtype,
        "title": title,
        "resolution_criteria": criteria,
        "fine_print": "",
        "open_time": OPEN,
        "resolution": resolution,
        "cp": None,
        "bot_forecasts": [],
        "open_lower_bound": True,
        "open_upper_bound": True,
    }
    if lo is not None:
        q["scaling"] = {"range_min": lo, "range_max": hi, "zero_point": None}
    q.update(kw)
    return q


def _replay(q, http):
    return replay_question(
        q, http, strict=False, sources=None, model_override=None, template_prefix="metac-",
        rng=np.random.default_rng(0), geocoder=lambda _p: None,
    )  # fmt: skip


# --------------------------------------------------------------------------------------------- classifier


@pytest.mark.parametrize(
    ("title", "qtype", "series"),
    [
        ("AAPL close Sep 4", "numeric", "yf:AAPL"),
        ("BHIA3 close Nov 27", "discrete", "yf:BHIA3.SA"),
        ("Nan Ya Tech 2408.TW close Jul 24", "numeric", "yf:2408.TW"),
        ("S&P 500 close Sep 4", "discrete", "yf:^GSPC"),
        ("BIST 100 close Oct 16", "numeric", "yf:XU100.IS"),
        ("What will Moderna's closing stock price be on December 31, 2026?", "numeric", "yf:MRNA"),
        ("Will Delta Air Lines (DAL) stock close above $85.00 on October 15, 2026?", "binary", "yf:DAL"),
        ("Front-month Brent settle Jul 24", "numeric", "yf:BZ=F"),
        ("CBOT Dec wheat settle Oct 15", "numeric", "yf:ZW=F"),
        ("DGS10 Jul 23", "numeric", "ust:10"),
        ("What will be the ending value of the ICE BofA US High Yield OAS for these biweekly periods of Q4 2026? (Dec 7 - Dec 18)", "discrete", "fred:BAMLH0A0HYM2"),
        ("What will be the average US 30-year Fixed-Rate Mortgage on December 31, 2026?", "numeric", "fred:MORTGAGE30US"),
        ("AAA regular gas Oct 15", "numeric", "fred:GASREGW"),
        ("ECB EUR/USD reference Jul 23", "numeric", "fx:EUR-USD"),
        ("What will be the US dollar's spot exchange rate with the Swazi Lilangeni on August 31, 2026?", "numeric", "fx:USD-ZAR"),
        ("ZEC close Oct 15", "numeric", "cb:ZEC-USD"),
    ],
)  # fmt: skip
def test_widened_series_are_detected(title, qtype, series):
    p = classify({"title": title, "type": qtype, "open_time": OPEN})
    assert p.series_id == series
    assert p.confidence in ("medium", "high")
    assert p.target is not None


@pytest.mark.parametrize(
    "title",
    [
        "How much will Gold Futures total price returns exceed S&P 500 Futures in these biweekly periods of Q4 2026? (Dec 7 - Dec 18)",
        "What will be the percentage change in the S&P 500 from close of Aug 26, 2026 to open of Aug 31, 2026?",
        "What will be the Japanese 10Y Bond Yield on December 30, 2026?",
        "Solana tokenized RWA value Jul 23 $B",
        "What will the first reported earnings per share after November 2026 be for Micron?",
    ],
)  # fmt: skip
def test_other_quantities_are_not_taken_for_a_series_value(title):
    assert classify({"title": title, "type": "numeric", "open_time": OPEN}).series_id is None


@pytest.mark.parametrize(
    "title",
    [
        "Will Bitcoin trade above $120,000 before August 1, 2026?",
        "Will Solana (SOL) close above $85 on any day between July 11 and July 23, 2026?",
        "Will the price of Ethereum exceed $2,200 at any point in August 2026?",
        "What will be the highest intraday value of the VIX in August 2026?",
    ],
)
def test_path_dependent_value_questions_defer(title):
    p = classify({"title": title, "type": "binary" if title.startswith("Will") else "numeric", "open_time": OPEN})
    assert p.path_word
    with pytest.raises(Defer) as e:
        build_forecast(
            GuardedFetcher(_http(), LeakGuard(datetime(2026, 8, 24, 12, tzinfo=UTC))),
            p,
            datetime(2026, 8, 24, 12, tzinfo=UTC),
        )
    assert e.value.reason == "path_dependent"


# --------------------------------------------------------------------------------------------- end to end


@pytest.mark.parametrize(
    "q",
    [
        _q("AAPL close Sep 4", "numeric", "319.97", lo=250, hi=370),
        _q("Will the S&P 500 close above 6,400 on September 4, 2026?", "binary", "yes"),
        _q("Front-month Brent settle Sep 4", "numeric", "81", lo=60, hi=100),
        _q("What will be the price of gold on September 4, 2026?", "numeric", "4050", lo=3500, hi=4600),
        _q("What will be the ending value of the ICE BofA US High Yield OAS on September 4, 2026?", "numeric", "3.1", lo=2, hi=4.5),
        _q("ECB EUR/USD reference Sep 4", "numeric", "1.11", lo=1.0, hi=1.2),
    ],
    ids=["equity", "index_binary", "futures", "gold_proxy", "fred_oas", "ecb_fx"],
)  # fmt: skip
def test_widened_classes_end_to_end_without_leaks(q):
    rec, _p = _replay(q, _http())
    assert "score_quant" in rec, rec
    assert math.isfinite(rec["score_quant"])
    assert rec["family"] in {"equity", "commodity", "gold", "rates", "fx"}
    # the fixtures run through the open day: that day's value is dropped by the guard, never modelled
    assert sum(rec["leak_excluded"].values()) >= 1


def test_yahoo_close_of_the_open_day_is_not_admitted():
    http = _http()
    as_of = datetime(2026, 8, 24, 12, tzinfo=UTC)  # a Monday, before the US close
    obs = GuardedFetcher(http, LeakGuard(as_of)).series("yahoo", timedelta(days=30), symbol="AAPL")
    assert obs[-1].t.date() == date(2026, 8, 21)  # Friday's close; Monday's is not known at noon UTC


def test_fredgraph_refuses_revising_series():
    with pytest.raises(HttpError):
        sources.FredGraph().raw(
            _http(), datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 2, 1, tzinfo=UTC), series_id="PAYEMS"
        )


# --------------------------------------------------------------------------------------------- launches


def _ll2_http(open_t: datetime) -> Http:
    """Two years of launches: Falcon (SpaceX) about 0.45/day, everyone else about 0.40/day."""
    r = np.random.default_rng(5)
    tr = FixtureTransport()
    for y in (2025, 2026):
        res: list[dict] = []
        for lsp, rocket, loc, rate in (
            ("SpaceX", "Falcon 9", "Cape Canaveral SFS, FL, USA", 0.45),
            (
                "China Aerospace Science and Technology Corporation",
                "Long March 2D",
                "Jiuquan Satellite Launch Center, People's Republic of China",
                0.40,
            ),
        ):
            t = datetime(y, 1, 1, tzinfo=UTC)
            while True:
                t += timedelta(days=float(r.exponential(1 / rate)))
                if t.year != y or t >= open_t:
                    break
                res.append({
                    "net": t.isoformat().replace("+00:00", "Z"), "status": {"abbrev": "Success"},
                    "mission": {"orbit": {"abbrev": "LEO"}}, "launch_service_provider": {"name": lsp},
                    "rocket": {"configuration": {"name": rocket}}, "pad": {"location": {"name": loc}},
                })  # fmt: skip
        res.sort(key=lambda x: str(x["net"]))
        tr.add(
            f"{sources.LaunchLibrary.URL}?limit=100&mode=normal&net__gte={y}-01-01",
            Response(200, json.dumps({"next": None, "results": res})),
        )
    return Http(tr, min_interval=0, host_intervals={})


def _falcon_ytd(http: Http, open_t: datetime) -> int:
    obs = GuardedFetcher(http, LeakGuard(open_t)).series("ll2_launches", timedelta(days=400))
    return sum(1 for o in obs if o.t.year == 2026 and o.meta and o.meta["rocket"].startswith("Falcon"))


def test_launch_ytd_miss_is_reproduced_and_fixed():
    """First G2 run: 'Falcon launches 2026 YTD as of Sep 3' (range 99.5-116.5, outcome 104) landed far above the
    whole launch model (-256 pts). The parse now counts Falcon only, from January 1, with the observed offset."""
    open_t = datetime(2026, 8, 24, 12, tzinfo=UTC)
    http = _ll2_http(open_t)
    seen = _falcon_ytd(http, open_t)
    outcome = seen + 5  # ten more days at about 0.45/day
    lo, hi = float(seen) - 5.5, float(seen) + 12.5
    q = _q("Falcon launches 2026 YTD as of Sep 3", "discrete", str(outcome), lo=lo, hi=hi,
           inbound_outcome_count=int(hi - lo), open_time=open_t.isoformat().replace("+00:00", "Z"))  # fmt: skip
    p = classify(q)
    assert p.series_id == "launch:orbital" and p.launch.rocket == "falcon" and p.launch.cumulative
    assert p.window is not None
    assert p.window[0] == datetime(2026, 1, 1, tzinfo=UTC) and p.window[1] == datetime(2026, 9, 4, tzinfo=UTC)
    rec, _ = _replay(q, http)
    assert "score_quant" in rec, rec
    assert rec["last_value"] == seen  # the year-to-date offset
    q05, _q50, q95 = rec["q05_q50_q95"]
    assert q05 <= outcome <= q95
    assert 0.02 < rec["pit"] < 0.98


def test_mis_scoped_count_defers_instead_of_scoring():
    """The old parse (global launches over the remaining days only) puts the median far below the range: the
    03b units backstop, now applied to counts as the live forecaster does, defers it."""
    open_t = datetime(2026, 8, 24, 12, tzinfo=UTC)
    http = _ll2_http(open_t)
    q = _q("How many orbital launches will occur between August 25 and September 3, 2026?", "discrete", "104",
           lo=99.5, hi=116.5, inbound_outcome_count=17, open_time=open_t.isoformat().replace("+00:00", "Z"))  # fmt: skip
    p = classify(q)
    assert p.series_id == "launch:orbital" and p.launch.label == "all"
    fc = build_forecast(GuardedFetcher(http, LeakGuard(open_t)), p, open_t)
    with pytest.raises(Defer) as e:
        to_posted(fc, p, q)
    assert e.value.reason == "units"


def test_launch_site_binary_counts_that_site_only():
    open_t = datetime(2026, 8, 24, 12, tzinfo=UTC)
    q = _q("Will an orbital launch occur from Jiuquan on September 3, 2026 (UTC)?", "binary", "no",
           open_time=open_t.isoformat().replace("+00:00", "Z"))  # fmt: skip
    p = classify(q)
    assert p.launch.site == "jiuquan" and p.threshold == 1.0 and p.direction == "above" and p.inclusive
    rec, _ = _replay(q, _ll2_http(open_t))
    assert "score_quant" in rec, rec
    # one day at about 0.40/day of Jiuquan-like launches in the fixture: P(at least one) is about 1 - e^-0.4
    assert 0.15 < rec["p_quant"] < 0.6
