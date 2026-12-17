"""Every series class end to end on provider-format fixtures: classify -> guarded fetch -> core -> posted -> scored."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from backtest import sources
from backtest.net import FixtureTransport, Http, Response
from backtest.run_g2 import replay_question

OPEN = datetime(2026, 12, 15, 12, tzinfo=UTC)
rng0 = np.random.default_rng(3)


def Z(*a):
    return datetime(*a, tzinfo=UTC)


def _days(n, end=date(2026, 12, 14)):
    return [end - timedelta(days=k) for k in range(n)][::-1]


def _http():
    r = np.random.default_rng(0)
    tr = FixtureTransport()
    d = _days(900)
    tr.add(
        sources.LbmaGoldPM.URL,
        Response(
            200,
            json.dumps(
                [
                    {"d": x.isoformat(), "v": [4200 * math.exp(0.01 * math.sin(i / 9)), 1, 1]}
                    for i, x in enumerate(d)
                    if x.weekday() < 5
                ]
            ),
        ),
    )
    tr.add(
        sources.ArgentinaBlue.URL,
        Response(
            200,
            json.dumps(
                [
                    {"fecha": x.isoformat(), "venta": 1400 + (i % 13), "compra": 1380}
                    for i, x in enumerate(d[-390:])
                    if x.weekday() < 5
                ]
            ),
        ),
    )
    tr.add(
        sources.SilsoDaily.HIST,
        Response(
            200,
            "\n".join(
                f"{x.year};{x.month};{x.day};0;{max(0, int(120 + 40 * math.sin(i / 13) + r.normal(0, 15)))};5;30;1"
                for i, x in enumerate(d)
            ),
        ),
    )
    tr.add(sources.SilsoDaily.EISN, Response(200, ""))
    slots = [Z(2026, 12, 15, 9) - timedelta(hours=3 * k) for k in range(8 * 1100)][::-1]
    kp = [round(min(9, max(0, r.gamma(2.0, 0.9))) * 3) / 3 for _ in slots]
    for y in (2023, 2024, 2025, 2026):
        sel = [(s, k) for s, k in zip(slots, kp, strict=True) if s.year == y]
        tr.add(
            f"{sources.GfzKp.URL}?end={y}-12-31",
            Response(
                200,
                json.dumps(
                    {"datetime": [s.isoformat().replace("+00:00", "Z") for s, _ in sel], "Kp": [k for _, k in sel]}
                ),
            ),
        )
    ev = ["time,latitude,longitude,depth,mag"]
    t = Z(2025, 12, 1)
    while t < OPEN:
        t += timedelta(hours=float(r.exponential(30)))
        if t < OPEN:
            ev.append(f"{t.isoformat()},37.7,-122.4,5,2.4")
    tr.add(sources.UsgsEvents.URL, Response(200, "\n".join(ev)))
    for y in (2025, 2026):
        res, t = [], Z(y, 1, 1)
        while t.year == y and t < OPEN:
            t += timedelta(hours=float(r.exponential(30)))
            if t.year == y and t < OPEN:
                res.append(
                    {
                        "net": t.isoformat().replace("+00:00", "Z"),
                        "status": {"abbrev": "Success"},
                        "mission": {"orbit": {"abbrev": "LEO"}},
                    }
                )
        tr.add(
            f"{sources.LaunchLibrary.URL}?limit=100&mode=normal&net__gte={y}-01-01",
            Response(200, json.dumps({"next": None, "results": res})),
        )
    months = [date(2023, 1, 1)]
    while months[-1] < date(2026, 11, 1):
        m = months[-1]
        months.append(date(m.year + (m.month == 12), m.month % 12 + 1, 1))
    tr.add(
        sources.BcbIpca.URL,
        Response(
            200,
            json.dumps(
                [{"data": f"01/{m:%m/%Y}", "valor": f"{0.35 + 0.1 * math.sin(i):.2f}"} for i, m in enumerate(months)]
            ),
        ),
    )

    def focus(url):
        import urllib.parse as up

        q = up.parse_qs(up.urlparse(url).query)
        ref = q["$filter"][0].split("DataReferencia eq '")[1][:7]
        mm, yy = int(ref[:2]), int(ref[3:])
        rows = []
        for k in range(60):
            dd = date(yy, mm, 1) - timedelta(days=20) + timedelta(days=k)
            rows.append({"Data": dd.isoformat(), "Mediana": 0.38, "DesvioPadrao": 0.08})
        return Response(200, json.dumps({"value": rows}))

    tr.add(sources.FocusIpca.URL, focus)
    return Http(tr, min_interval=0, host_intervals={})


def _q(title, qtype, resolution, criteria="", **kw):
    q = {
        "question_id": abs(hash(title)) % 10**6,
        "post_id": 1,
        "status": "resolved",
        "type": qtype,
        "title": title,
        "resolution_criteria": criteria,
        "fine_print": "",
        "open_time": "2026-12-15T12:00:00Z",
        "resolution": resolution,
        "cp": None,
        "bot_forecasts": [],
        "open_lower_bound": True,
        "open_upper_bound": True,
    }
    q.update(kw)
    return q


GEO = {"san francisco": (37.7749, -122.4194)}

CASES = [
    _q("Will the LBMA Gold Price PM be at least $4,300.00 on December 23, 2026?", "binary", "no"),
    _q(
        "What will Argentina's blue dollar selling rate be on December 23, 2026, according to ArgentinaDatos?",
        "numeric",
        "1415",
        scaling={"range_min": 1200, "range_max": 1600, "zero_point": None},
    ),
    _q(
        "What will the SILSO daily total sunspot number be for December 24, 2026?",
        "numeric",
        "88",
        scaling={"range_min": 0, "range_max": 300, "zero_point": None},
        open_lower_bound=False,
    ),
    _q(
        "Will NOAA SWPC report a planetary Kp of 5 or higher at any time from December 18 to December 25, 2026?",
        "binary",
        "yes",
    ),
    _q(
        "How many earthquakes of magnitude 2.0 or greater will USGS record within 100 km of San Francisco between December 17 and December 27, 2026?",
        "discrete",
        "9",
        scaling={"range_min": -0.5, "range_max": 30.5, "zero_point": None},
        inbound_outcome_count=31,
        open_lower_bound=False,
    ),
    _q(
        "Will there be more than 8 orbital launch attempts worldwide between December 17 and December 24, 2026?",
        "binary",
        "no",
    ),
    _q(
        "Will Brazil's month-over-month IPCA for December 2026 be at or above 0.40%?",
        "binary",
        "yes",
        criteria="Per IBGE.",
    ),
]


@pytest.mark.parametrize("q", CASES, ids=["gold", "blue", "silso", "kp", "usgs", "launch", "ipca"])
def test_class_end_to_end(q):
    rec, p = replay_question(
        q,
        _http(),
        strict=False,
        sources=None,
        model_override=None,
        template_prefix="metac-",
        rng=np.random.default_rng(0),
        geocoder=GEO.get,
    )
    assert "score_quant" in rec, rec
    assert math.isfinite(rec["score_quant"])
    if q["type"] == "binary":
        assert 0.02 <= rec["p_quant"] <= 0.98
    else:
        assert 0 <= rec["pit"] <= 1 and rec["q05_q50_q95"][0] <= rec["q05_q50_q95"][2]


def test_usgs_counts_include_events_already_in_the_window():
    q = _q(
        "How many earthquakes of magnitude 2.0 or greater will USGS record within 100 km of San Francisco between December 10 and December 20, 2026?",
        "discrete",
        "9",
        scaling={"range_min": -0.5, "range_max": 30.5, "zero_point": None},
        inbound_outcome_count=31,
        open_lower_bound=False,
    )
    rec, _ = replay_question(
        q,
        _http(),
        strict=False,
        sources=None,
        model_override=None,
        template_prefix="metac-",
        rng=np.random.default_rng(0),
        geocoder=GEO.get,
    )
    assert rec["last_value"] >= 1  # observed-so-far offset (events Dec 10 .. open)
    assert rec["q05_q50_q95"][0] >= rec["last_value"]


def test_ipca_already_published_defers():
    q = _q(
        "What will Brazil's monthly IPCA inflation be for November 2026, as published by IBGE?",
        "numeric",
        "0.3",
        scaling={"range_min": -1, "range_max": 2, "zero_point": None},
    )
    q["open_time"] = "2026-12-16T12:00:00Z"  # after the conservative Dec 15 availability of the November print
    rec, _ = replay_question(
        q,
        _http(),
        strict=False,
        sources=None,
        model_override=None,
        template_prefix="metac-",
        rng=np.random.default_rng(0),
        geocoder=None,
    )
    assert rec["skip"] == "defer:already_published"


def test_units_backstop_defers():
    q = _q(
        "What will Argentina's blue dollar selling rate be on December 23, 2026, according to ArgentinaDatos?",
        "numeric",
        "1.4",
        scaling={"range_min": 1.2, "range_max": 1.6, "zero_point": None},
    )  # thousands vs units
    rec, _ = replay_question(
        q,
        _http(),
        strict=False,
        sources=None,
        model_override=None,
        template_prefix="metac-",
        rng=np.random.default_rng(0),
        geocoder=None,
    )
    assert rec["skip"] == "defer:units"


def test_non_series_questions_are_not_scored():
    rec, _ = replay_question(
        _q("Will the Fed cut rates at its December 2026 meeting?", "binary", "no"),
        _http(),
        strict=True,
        sources=None,
        model_override=None,
        template_prefix="metac-",
        rng=rng0,
        geocoder=None,
    )
    assert rec["skip"] == "not_quant"
