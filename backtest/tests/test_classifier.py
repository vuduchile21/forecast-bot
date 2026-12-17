"""The 22 test titles of 03b section 1.5 (open time Dec 15 2026)."""

from datetime import UTC, date, datetime

import pytest

from backtest.classifier import classify

OPEN = "2026-12-15T12:00:00Z"
GEO = {"san francisco": (37.7749, -122.4194), "anchorage, alaska": (61.2181, -149.9003)}


def geocoder(place: str):
    return GEO.get(place)


def Z(*a):
    return datetime(*a, tzinfo=UTC)


CASES = [
    # (n, type, title, expected dict)
    (
        1,
        "binary",
        "Will Bitcoin's daily close on Coinbase be above $100,000 on December 24, 2026?",
        dict(
            series_id="cb:BTC-USD",
            target_kind="point",
            target=Z(2026, 12, 25),
            threshold=100000,
            direction="above",
            inclusive=False,
            tick=0.01,
            confidence="high",
        ),
    ),
    (
        2,
        "numeric",
        "What will the closing price of BTC-USD on Coinbase be on December 26, 2026?",
        dict(series_id="cb:BTC-USD", target=Z(2026, 12, 27), confidence="high"),
    ),
    (
        3,
        "numeric",
        "What will the ETH/USD price be at 12:00 UTC on December 22, 2026, per Coinbase?",
        dict(series_id="cb:ETH-USD", target=Z(2026, 12, 22, 12), hourly=True, confidence="high"),
    ),
    (
        4,
        "binary",
        "Will the LBMA Gold Price PM be at least $4,300.00 on December 23, 2026?",
        dict(
            series_id="lbma:gold_pm",
            target=Z(2026, 12, 23, 15),
            threshold=4300,
            direction="above",
            inclusive=True,
            confidence="high",
        ),
    ),
    (
        5,
        "numeric",
        "What will the LBMA Gold PM price be on December 22, 2026?",
        dict(series_id="lbma:gold_pm", target=Z(2026, 12, 22, 15)),
    ),
    (
        6,
        "numeric",
        "What will Argentina's blue dollar selling rate be on December 23, 2026, according to ArgentinaDatos?",
        dict(series_id="ar:blue", target=Z(2026, 12, 23), confidence="high"),
    ),
    (
        7,
        "binary",
        'Will the Argentine "dólar blue" sell rate exceed 1,500 ARS on December 24, 2026?',
        dict(series_id="ar:blue", threshold=1500, direction="above", inclusive=False, tick=1.0, confidence="medium"),
    ),
    (
        8,
        "binary",
        "Will the 10-year Treasury par yield be greater than or equal to 4.25% on December 22, 2026?",
        dict(
            series_id="ust:10",
            target=Z(2026, 12, 22),
            threshold=4.25,
            direction="above",
            inclusive=True,
            tick=0.01,
            confidence="medium",
        ),
    ),
    (
        9,
        "numeric",
        "What will the US 10-year Treasury par yield be on December 23, 2026?",
        dict(series_id="ust:10", target=Z(2026, 12, 23)),
    ),
    (
        10,
        "numeric",
        "What will the SILSO daily total sunspot number be for December 24, 2026?",
        dict(series_id="silso:daily", target=Z(2026, 12, 24), confidence="high"),
    ),
    (
        11,
        "binary",
        "Will the SILSO daily sunspot number for December 22, 2026 be below 100?",
        dict(series_id="silso:daily", threshold=100, direction="below", inclusive=False, tick=1.0),
    ),
    (
        12,
        "numeric",
        "What will be the maximum Kp index (GFZ) between December 18 and December 24, 2026?",
        dict(
            series_id="kp:max", target_kind="window_max", window=(Z(2026, 12, 18), Z(2026, 12, 25)), confidence="high"
        ),
    ),
    (
        13,
        "binary",
        "Will NOAA SWPC report a planetary Kp of 5 or higher at any time from December 18 to December 25, 2026?",
        dict(
            series_id="kp:max",
            window=(Z(2026, 12, 18), Z(2026, 12, 26)),
            threshold=5.0,
            direction="above",
            inclusive=True,
            kp_source="swpc",
        ),
    ),
    (
        14,
        "discrete",
        "How many earthquakes of magnitude 2.0 or greater will USGS record within 100 km of San Francisco between December 17 and December 27, 2026?",
        dict(
            series_id="usgs:count",
            target_kind="window_count",
            window=(Z(2026, 12, 17), Z(2026, 12, 28)),
            confidence="high",
        ),
    ),
    (
        15,
        "binary",
        "Will USGS record at least 30 M2.5+ earthquakes within 200 km of Anchorage, Alaska from December 16 to December 25, 2026?",
        dict(
            series_id="usgs:count",
            threshold=30,
            direction="above",
            inclusive=True,
            window=(Z(2026, 12, 16), Z(2026, 12, 26)),
        ),
    ),
    (
        16,
        "discrete",
        "How many orbital launch attempts will occur worldwide between December 16 and December 26, 2026?",
        dict(series_id="launch:orbital", window=(Z(2026, 12, 16), Z(2026, 12, 27)), confidence="medium"),
    ),
    (
        17,
        "binary",
        "Will there be more than 8 orbital launch attempts worldwide between December 17 and December 24, 2026?",
        dict(series_id="launch:orbital", threshold=8, direction="above", inclusive=False),
    ),
    (
        18,
        "numeric",
        "What will Brazil's monthly IPCA inflation be for November 2026, as published by IBGE?",
        dict(series_id="bcb:ipca", target_kind="period_value", period=date(2026, 11, 1), confidence="high"),
    ),
    (
        19,
        "binary",
        "Will Brazil's month-over-month IPCA for December 2026 be at or above 0.40%?",
        dict(
            series_id="bcb:ipca", period=date(2026, 12, 1), threshold=0.40, direction="above", inclusive=True, tick=0.01
        ),
    ),
    (20, "binary", "Will Bitcoin ETF net inflows exceed $1B this week?", dict(series_id=None, confidence="low")),
    (21, "binary", "Will the Fed cut rates at its December 2026 meeting?", dict(series_id=None, confidence="low")),
    (
        22,
        "binary",
        "Will the US 2s10s Treasury spread be positive on December 22, 2026?",
        dict(series_id=None, confidence="low"),
    ),
]


@pytest.mark.parametrize("n,qtype,title,exp", CASES, ids=[str(c[0]) for c in CASES])
def test_03b_cases(n, qtype, title, exp):
    p = classify(
        {"title": title, "type": qtype, "open_time": OPEN, "resolution_criteria": "", "fine_print": ""}, geocoder
    )
    for k, v in exp.items():
        got = getattr(p, k)
        if isinstance(v, float) or (isinstance(v, int) and not isinstance(v, bool)):
            assert got == pytest.approx(v), (k, got, p)
        else:
            assert got == v, (k, got, p)


def test_usgs_location_fields():
    p = classify({"title": CASES[13][2], "type": "discrete", "open_time": OPEN}, geocoder)
    assert p.location is not None
    assert p.location.lat == pytest.approx(37.7749) and p.location.radius_km == 100 and p.location.min_magnitude == 2.0
    p = classify({"title": CASES[14][2], "type": "binary", "open_time": OPEN}, geocoder)
    assert p.location is not None
    assert p.location.place == "anchorage, alaska" and p.location.radius_km == 200 and p.location.min_magnitude == 2.5


def test_criteria_threshold_overrides_title():
    q = {
        "title": "Will BTC close above $90,000 on December 24, 2026 on Coinbase?",
        "type": "binary",
        "open_time": OPEN,
        "resolution_criteria": "Resolves Yes if the Coinbase BTC-USD daily close is at least $95,000.",
    }
    p = classify(q)
    assert (p.threshold, p.inclusive) == (95000, True)


def test_markdown_escapes_and_word_boundaries():
    q = {
        "title": r"Will the Coinbase BTC\-USD price be higher than \$70,000 on Jan 5, 2027?",
        "type": "binary",
        "open_time": OPEN,
    }
    p = classify(q)
    assert p.series_id == "cb:BTC-USD" and p.threshold == 70000 and p.target == Z(2027, 1, 6)
    # "market 3" is not March 3; "moreover" is not the op "over"
    q = {
        "title": "Moreover, will the bitcoin price on Coinbase on the market 3 days... close above $1 on Dec 30, 2026?",
        "type": "binary",
        "open_time": OPEN,
    }
    p = classify(q)
    assert p.target == Z(2026, 12, 31) and p.threshold == 1
