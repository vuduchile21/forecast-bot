"""Leak guard test-of-the-test.

Fixtures hold data points at or after the cutoff (a question's open time). The guard must drop them
(default) or raise (strict); the independent ``assert_clean`` must catch a broken guard; and the
planted point must be one that WOULD change the forecast, so these tests would notice a leak.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from backtest import leakguard, sources
from backtest.classifier import classify
from backtest.leakguard import LeakError, LeakGuard, Obs, assert_clean
from backtest.models import build_forecast, to_posted
from backtest.net import FixtureTransport, Http, Response
from backtest.run_g2 import replay_question
from backtest.sources import GuardedFetcher

FIX = Path(__file__).parent / "fixtures"
CUT = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)


def Z(*a):
    return datetime(*a, tzinfo=UTC)


# ---------------------------------------------------------------------------------------------
# The guard itself
# ---------------------------------------------------------------------------------------------


def test_guard_boundaries():
    g = LeakGuard(CUT)
    pts = [
        Obs(Z(2026, 12, 14), Z(2026, 12, 15), 1.0),  # available before: kept
        Obs(Z(2026, 12, 15), Z(2026, 12, 16), 2.0),  # observed before, available after (unfinished candle): refused
        Obs(CUT - timedelta(hours=1), CUT, 3.0),  # available exactly AT the cutoff: refused
        Obs(CUT, CUT, 4.0),  # observed at the cutoff: refused
        Obs(Z(2026, 12, 22), Z(2026, 12, 23), 5.0),  # future: refused
    ]
    kept = g.admit(pts, "x")
    assert [o.value for o in kept] == [1.0]
    assert g.excluded["x"] == 4
    with pytest.raises(LeakError):
        LeakGuard(CUT, strict=True).admit(pts, "x")
    with pytest.raises(LeakError):
        assert_clean(pts, CUT, "x")
    with pytest.raises(ValueError):
        LeakGuard(datetime(2026, 12, 15))  # naive datetimes are refused


# ---------------------------------------------------------------------------------------------
# Every registry source, fed a provider-format payload with planted future rows
# ---------------------------------------------------------------------------------------------


def _payloads() -> list[tuple[str, dict, list[tuple[str, str]], int]]:
    """(source, kwargs, [(url_prefix, body)], n_planted). Each payload has 60 clean rows and planted rows."""
    days = [date(2026, 12, 14) - timedelta(days=k) for k in range(60)][::-1]
    future = [date(2026, 12, 15), date(2026, 12, 23)]  # the open day itself (not final yet) and a target-like day
    out = []
    # LBMA: D 15:00 London + 1 h -> Dec 15 16:00 London is after a 12:00Z cutoff
    out.append(
        (
            "lbma_gold_pm",
            {},
            [
                (
                    sources.LbmaGoldPM.URL,
                    json.dumps(
                        [{"d": d.isoformat(), "v": [4000 + i, 3000, 3500]} for i, d in enumerate(days + future)]
                    ),
                )
            ],
            2,
        )
    )
    out.append(
        (
            "argentinadatos_blue",
            {},
            [
                (
                    sources.ArgentinaBlue.URL,
                    json.dumps(
                        [
                            {"moneda": "USD", "casa": "blue", "fecha": d.isoformat(), "compra": 1400, "venta": 1420 + i}
                            for i, d in enumerate(days + future)
                        ]
                    ),
                )
            ],
            2,
        )
    )
    sil = "\n".join(
        f"{d.year};{d.month:02d};{d.day:02d};{d.year}.5;{100 + i};5.0;30;1" for i, d in enumerate(days + future)
    )
    out.append(("silso_daily", {}, [(sources.SilsoDaily.HIST, sil), (sources.SilsoDaily.EISN, "")], 2))
    out.append(
        (
            "noaa_ssn",
            {},
            [
                (
                    sources.NoaaSsn.URL,
                    json.dumps(
                        [
                            {"Obsdate": f"{d.isoformat()}T00:00:00", "swpc_ssn": 90 + i}
                            for i, d in enumerate(days + future)
                        ]
                    ),
                )
            ],
            2,
        )
    )
    slots = [Z(2026, 12, 14, 0) - timedelta(hours=3 * k) for k in range(400)][::-1]
    planted_slots = [Z(2026, 12, 15, 9), Z(2026, 12, 15, 12), Z(2026, 12, 20, 0)]  # 09-12 slot ends AT the cutoff
    kp = {
        "datetime": [s.isoformat().replace("+00:00", "Z") for s in slots + planted_slots],
        "Kp": [2.333] * len(slots) + [8.0] * 3,
        "status": ["def"] * (len(slots) + 3),
    }
    out.append(("gfz_kp", {}, [(sources.GfzKp.URL, json.dumps(kp))], 3))
    ev = ["time,latitude,longitude,depth,mag"] + [
        f"{(Z(2026, 12, 1) + timedelta(hours=7 * k)).isoformat()},37.7,-122.4,5,2.3" for k in range(40)
    ]
    ev += [f"{CUT.isoformat()},37.7,-122.4,5,6.0", f"{Z(2026, 12, 20).isoformat()},37.7,-122.4,5,7.0"]
    out.append(
        (
            "usgs",
            dict(lat=37.7749, lon=-122.4194, radius_km=100, min_mag=2.0),
            [(sources.UsgsEvents.URL, "\n".join(ev))],
            2,
        )
    )
    ll = {
        "next": None,
        "results": [
            {
                "net": (Z(2026, 11, 1) + timedelta(hours=20 * k)).isoformat().replace("+00:00", "Z"),
                "status": {"abbrev": "Success"},
                "mission": {"orbit": {"abbrev": "LEO"}},
            }
            for k in range(40)
        ]
        + [
            {"net": "2026-12-15T12:00:00Z", "status": {"abbrev": "Success"}, "mission": {"orbit": {"abbrev": "LEO"}}},
            {"net": "2026-12-18T00:00:00Z", "status": {"abbrev": "Failure"}, "mission": {"orbit": {"abbrev": "SSO"}}},
        ],
    }
    out.append(("ll2_launches", {}, [(sources.LaunchLibrary.URL, json.dumps(ll))], 2))
    months = [date(2024, 1, 1)]
    for _ in range(34):  # Jan 2024 .. Nov 2026
        m = months[-1]
        months.append(date(m.year + (m.month == 12), m.month % 12 + 1, 1))
    # Nov 2026 IPCA (released ~Dec 10; available_at Dec 15 03:00Z under the conservative rule -> kept) and Dec 2026 (future)
    ip = [{"data": f"01/{m.month:02d}/{m.year}", "valor": "0.30"} for m in months] + [
        {"data": "01/12/2026", "valor": "0.99"}
    ]
    out.append(("bcb_ipca", {}, [(sources.BcbIpca.URL, json.dumps(ip))], 1))
    fo = {
        "value": [
            {"Data": d.isoformat(), "DataReferencia": "12/2026", "Mediana": 0.4, "DesvioPadrao": 0.1} for d in days
        ]
        + [{"Data": "2026-12-15", "DataReferencia": "12/2026", "Mediana": 0.9, "DesvioPadrao": 0.1}]
    }
    out.append(("bcb_focus_ipca", {"ref_month": date(2026, 12, 1)}, [(sources.FocusIpca.URL, json.dumps(fo))], 1))
    return out


@pytest.mark.parametrize("source,kw,routes,n_planted", _payloads(), ids=[p[0] for p in _payloads()])
def test_every_source_drops_or_raises_on_future_points(source, kw, routes, n_planted):
    tr = FixtureTransport([(u, Response(200, body)) for u, body in routes])
    http = Http(tr, min_interval=0, host_intervals={})
    g = LeakGuard(CUT)
    got = GuardedFetcher(http, g).series(source, timedelta(days=300), **kw)
    assert got, "clean history must come through"
    assert max(o.available_at for o in got) < CUT and max(o.t for o in got) < CUT
    assert g.excluded[source] == n_planted
    with pytest.raises(LeakError):
        GuardedFetcher(Http(tr, min_interval=0, host_intervals={}), LeakGuard(CUT, strict=True)).series(
            source, timedelta(days=300), **kw
        )


# ---------------------------------------------------------------------------------------------
# End to end on recorded-format fixtures: a numeric UST question and a BTC binary
# ---------------------------------------------------------------------------------------------

TREAS = sources.TreasuryPar.URL


def _treasury_http(planted: bool = True) -> Http:
    t26 = (FIX / "treasury_2026_with_planted_future_row.csv").read_text()
    if not planted:
        lines = t26.splitlines()
        t26 = "\n".join([lines[0]] + lines[2:]) + "\n"  # drop the planted (first data) row
    tr = FixtureTransport(
        [
            (TREAS.format(year=2026), Response(200, t26)),
            (TREAS.format(year=2025), Response(200, (FIX / "treasury_2025.csv").read_text())),
        ]
    )
    return Http(tr, min_interval=0, host_intervals={})


UST_Q = {
    "post_id": 1,
    "question_id": 1,
    "status": "resolved",
    "type": "numeric",
    "title": "What will the US 10-year Treasury par yield be on December 22, 2026?",
    "resolution_criteria": "Per the daily par yield curve rates at home.treasury.gov.",
    "fine_print": "",
    "open_time": "2026-12-15T12:00:00Z",
    "resolution": "4.31",
    "scaling": {"range_min": 3.5, "range_max": 5.0, "zero_point": None},
    "open_lower_bound": True,
    "open_upper_bound": True,
    "cp": None,
    "bot_forecasts": [],
}


def _forecast(http: Http, strict: bool = False):
    p = classify(UST_Q)
    assert p.series_id == "ust:10" and p.confidence == "high"
    g = LeakGuard(CUT, strict=strict)
    fc = build_forecast(GuardedFetcher(http, g), p, CUT)
    return fc, to_posted(fc, p, UST_Q), g


def test_planted_target_value_is_excluded_and_changes_nothing():
    fc, cdf, g = _forecast(_treasury_http(planted=True))
    fc0, cdf0, _ = _forecast(_treasury_http(planted=False))
    assert g.excluded["treasury_par"] == 1
    assert (
        fc.last_value == fc0.last_value and fc.h == fc0.h == 6
    )  # last point Mon Dec 14; Dec 15..22 = 6 NY business days
    assert np.allclose(cdf, cdf0)


def test_planted_target_value_raises_in_strict_mode():
    with pytest.raises(LeakError):
        _forecast(_treasury_http(planted=True), strict=True)


def test_broken_guard_is_caught_by_assert_clean(monkeypatch):
    """Test of the test: with LeakGuard.admit sabotaged to pass everything, the second check fires."""
    monkeypatch.setattr(LeakGuard, "admit", lambda self, obs, source: list(obs))
    with pytest.raises(LeakError):
        _forecast(_treasury_http(planted=True))


def test_planted_point_would_change_the_forecast(monkeypatch):
    """Test of the test: with BOTH checks sabotaged the planted 6.50% (dated Dec 18, after the open) reaches the model and moves the forecast,
    so the passing tests above are not passing because the planted point is inert."""
    _, clean, _ = _forecast(_treasury_http(planted=False))
    monkeypatch.setattr(LeakGuard, "admit", lambda self, obs, source: list(obs))
    monkeypatch.setattr(sources, "assert_clean", lambda *a, **k: None)
    fc, leaked, _ = _forecast(_treasury_http(planted=True))
    assert fc.last_value == pytest.approx(6.50) and fc.h == 2
    assert not np.allclose(leaked, clean, atol=1e-3)


def test_replay_strict_raises_and_default_scores():
    rng = np.random.default_rng(0)
    rec, _ = replay_question(
        UST_Q,
        _treasury_http(),
        strict=False,
        sources=None,
        model_override=None,
        template_prefix="metac-",
        rng=rng,
        geocoder=None,
    )
    assert "score_quant" in rec and rec["leak_excluded"] == {"treasury_par": 1}
    with pytest.raises(LeakError):
        replay_question(
            UST_Q,
            _treasury_http(),
            strict=True,
            sources=None,
            model_override=None,
            template_prefix="metac-",
            rng=rng,
            geocoder=None,
        )


def test_coinbase_unfinished_and_future_candles_are_excluded():
    body = (FIX / "coinbase_btc_daily_with_planted.json").read_text()
    tr = FixtureTransport([("https://api.exchange.coinbase.com/products/BTC-USD/candles", Response(200, body))])
    g = LeakGuard(CUT)
    obs = GuardedFetcher(Http(tr, min_interval=0, host_intervals={}), g).series(
        "coinbase", timedelta(days=90), product="BTC-USD", granularity=86400
    )
    assert g.excluded["coinbase"] == 2  # Dec 15 candle (closes Dec 16) and the planted Dec 24 candle
    assert obs[-1].t == Z(2026, 12, 14) and obs[-1].available_at == Z(2026, 12, 15)
    assert all(o.value != 1234567.0 for o in obs)


def test_leak_module_has_no_bypass_switch():
    """The guard has no 'off' flag: the only modes are drop (default) and raise (strict)."""
    import inspect

    params = set(inspect.signature(LeakGuard).parameters)
    assert params == {"cutoff", "strict", "excluded", "admitted"}
    assert leakguard.LeakError is LeakError
