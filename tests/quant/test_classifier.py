"""03b 1.5: the 22 classifier titles and their expected parses (round opened Dec 15 2026)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from forecasting_tools import BinaryQuestion, NumericQuestion
from forecasting_tools.data_models.questions import DiscreteQuestion

from metaculus_bot.quant.classifier import classify, parse_threshold

OPEN = datetime(2026, 12, 15, 14, 0, tzinfo=UTC)


def _binary(title: str) -> BinaryQuestion:
    return BinaryQuestion(
        question_text=title, id_of_question=1, id_of_post=1, page_url="u", open_time=OPEN, api_json={}
    )


def _numeric(title: str, *, lower: float = 0.0, upper: float = 1e6) -> NumericQuestion:
    return NumericQuestion(
        question_text=title,
        id_of_question=1,
        id_of_post=1,
        page_url="u",
        open_time=OPEN,
        api_json={},
        lower_bound=lower,
        upper_bound=upper,
        open_lower_bound=True,
        open_upper_bound=True,
    )


def _discrete(title: str) -> DiscreteQuestion:
    return DiscreteQuestion(
        question_text=title,
        id_of_question=1,
        id_of_post=1,
        page_url="u",
        open_time=OPEN,
        api_json={},
        lower_bound=-0.5,
        upper_bound=60.5,
        open_lower_bound=False,
        open_upper_bound=True,
        cdf_size=62,
    )


def T(s: str) -> datetime:  # short alias for the table
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


CASES: list[tuple[int, Any, dict[str, Any] | None]] = [
    (
        1,
        _binary("Will Bitcoin's daily close on Coinbase be above $100,000 on December 24, 2026?"),
        {
            "series_id": "cb:BTC-USD",
            "target_kind": "point",
            "target_utc": T("2026-12-25T00:00Z"),
            "threshold": 100000,
            "direction": "above",
            "inclusive": False,
            "tick": 0.01,
            "confidence": "high",
        },
    ),
    (
        2,
        _numeric("What will the closing price of BTC-USD on Coinbase be on December 26, 2026?"),
        {"series_id": "cb:BTC-USD", "target_utc": T("2026-12-27T00:00Z"), "units": "USD", "confidence": "high"},
    ),
    (
        3,
        _numeric("What will the ETH/USD price be at 12:00 UTC on December 22, 2026, per Coinbase?"),
        {"series_id": "cb:ETH-USD", "target_utc": T("2026-12-22T12:00Z"), "confidence": "high"},
    ),
    (
        4,
        _binary("Will the LBMA Gold Price PM be at least $4,300.00 on December 23, 2026?"),
        {
            "series_id": "lbma:gold_pm",
            "target_utc": T("2026-12-23T15:00Z"),
            "threshold": 4300,
            "direction": "above",
            "inclusive": True,
            "confidence": "high",
        },
    ),
    (
        5,
        _numeric("What will the LBMA Gold PM price be on December 22, 2026?"),
        {"series_id": "lbma:gold_pm", "target_utc": T("2026-12-22T15:00Z"), "units": "USD/oz"},
    ),
    (
        6,
        _numeric(
            "What will Argentina's blue dollar selling rate be on December 23, 2026, according to ArgentinaDatos?"
        ),
        {"series_id": "ar:blue", "units": "ARS per USD", "confidence": "high", "target_date": "2026-12-23"},
    ),
    (
        7,
        _binary('Will the Argentine "dólar blue" sell rate exceed 1,500 ARS on December 24, 2026?'),
        {
            "series_id": "ar:blue",
            "threshold": 1500,
            "direction": "above",
            "inclusive": False,
            "tick": 1.0,
            "confidence": "medium",
        },
    ),
    (
        8,
        _binary("Will the 10-year Treasury par yield be greater than or equal to 4.25% on December 22, 2026?"),
        {
            "series_id": "ust:10",
            "threshold": 4.25,
            "direction": "above",
            "inclusive": True,
            "tick": 0.01,
            "confidence": "medium",
            "target_date": "2026-12-22",
        },
    ),
    (
        9,
        _numeric("What will the US 10-year Treasury par yield be on December 23, 2026?"),
        {"series_id": "ust:10", "units": "%"},
    ),
    (
        10,
        _numeric("What will the SILSO daily total sunspot number be for December 24, 2026?"),
        {"series_id": "silso:daily", "target_date": "2026-12-24", "confidence": "high"},
    ),
    (
        11,
        _binary("Will the SILSO daily sunspot number for December 22, 2026 be below 100?"),
        {"series_id": "silso:daily", "threshold": 100, "direction": "below", "inclusive": False, "tick": 1.0},
    ),
    (
        12,
        _numeric("What will be the maximum Kp index (GFZ) between December 18 and December 24, 2026?"),
        {
            "series_id": "kp:max",
            "target_kind": "window_max",
            "window_start_utc": T("2026-12-18T00:00Z"),
            "window_end_utc": T("2026-12-25T00:00Z"),
            "confidence": "high",
        },
    ),
    (
        13,
        _binary(
            "Will NOAA SWPC report a planetary Kp of 5 or higher at any time from December 18 to December 25, 2026?"
        ),
        {
            "series_id": "kp:max",
            "window_start_utc": T("2026-12-18T00:00Z"),
            "window_end_utc": T("2026-12-26T00:00Z"),
            "threshold": 5.0,
            "direction": "above",
            "inclusive": True,
            "flag": "kp_minus_suffix_excluded",
        },
    ),
    (
        14,
        _discrete(
            "How many earthquakes of magnitude 2.0 or greater will USGS record within 100 km of San Francisco between December 17 and December 27, 2026?"
        ),
        {
            "series_id": "usgs:count",
            "target_kind": "window_count",
            "window_start_utc": T("2026-12-17T00:00Z"),
            "window_end_utc": T("2026-12-28T00:00Z"),
            "place": "san francisco",
            "radius_km": 100,
            "min_magnitude": 2.0,
        },
    ),
    (
        15,
        _binary(
            "Will USGS record at least 30 M2.5+ earthquakes within 200 km of Anchorage, Alaska from December 16 to December 25, 2026?"
        ),
        {
            "series_id": "usgs:count",
            "place": "anchorage, alaska",
            "radius_km": 200,
            "min_magnitude": 2.5,
            "threshold": 30,
            "direction": "above",
            "inclusive": True,
        },
    ),
    (
        16,
        _discrete("How many orbital launch attempts will occur worldwide between December 16 and December 26, 2026?"),
        {
            "series_id": "launch:orbital",
            "window_start_utc": T("2026-12-16T00:00Z"),
            "window_end_utc": T("2026-12-27T00:00Z"),
            "confidence": "medium",
        },
    ),
    (
        17,
        _binary(
            "Will there be more than 8 orbital launch attempts worldwide between December 17 and December 24, 2026?"
        ),
        {"series_id": "launch:orbital", "threshold": 8, "direction": "above", "inclusive": False},
    ),
    (
        18,
        _numeric("What will Brazil's monthly IPCA inflation be for November 2026, as published by IBGE?"),
        {"series_id": "bcb:ipca", "period": "2026-11", "flag": "resolution_possibly_known", "confidence": "high"},
    ),
    (
        19,
        _binary("Will Brazil's month-over-month IPCA for December 2026 be at or above 0.40%?"),
        {
            "series_id": "bcb:ipca",
            "period": "2026-12",
            "threshold": 0.40,
            "direction": "above",
            "inclusive": True,
            "tick": 0.01,
        },
    ),
    (20, _binary("Will Bitcoin ETF net inflows exceed $1B this week?"), None),
    (21, _binary("Will the Fed cut rates at its December 2026 meeting?"), None),
    (22, _binary("Will the US 2s10s Treasury spread be positive on December 22, 2026?"), None),
]


@pytest.mark.parametrize(("case", "question", "expected"), CASES, ids=[f"title{c[0]}" for c in CASES])
def test_title_parses(case: int, question: Any, expected: dict[str, Any] | None) -> None:
    parsed = classify(question)
    if expected is None:
        assert parsed is None, f"title {case} must stay on the LLM path"
        return
    assert parsed is not None, f"title {case} was not classified"
    for key, value in expected.items():
        if key == "target_date":
            assert parsed.target_utc is not None
            assert parsed.target_utc.date().isoformat() == value
        elif key == "flag":
            assert value in parsed.flags
        elif key in ("place", "radius_km", "min_magnitude"):
            assert parsed.location is not None
            actual = getattr(parsed.location, key)
            assert actual == pytest.approx(value) if isinstance(value, float | int) else actual == value
        elif isinstance(value, float | int) and not isinstance(value, bool):
            assert getattr(parsed, key) == pytest.approx(value), f"title {case}: {key}"
        else:
            assert getattr(parsed, key) == value, f"title {case}: {key}"


def test_strict_magnitude_moves_half_a_tenth() -> None:
    q = _discrete(
        "How many earthquakes greater than magnitude 2.5 will USGS record within 50 km of Tokyo between December 17 and December 20, 2026?"
    )
    parsed = classify(q)
    assert parsed is not None
    assert parsed.location is not None
    assert parsed.location.min_magnitude == pytest.approx(2.55)


def test_explicit_coordinates_win_over_a_place_name() -> None:
    q = _discrete(
        "How many earthquakes of magnitude 3.0 or greater will USGS record within 100 km of 35.5 N, 139.7 E between December 17 and December 20, 2026?"
    )
    parsed = classify(q)
    assert parsed is not None
    assert parsed.location is not None
    assert (parsed.location.lat, parsed.location.lon) == (35.5, 139.7)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("will it be at or above 4.5%", (4.5, "above", True)),
        ("5% or higher", (5.0, "above", True)),
        ("exceeds $100,000", (100000.0, "above", False)),
        ("no more than 25 bps", (0.25, "below", True)),
        ("fewer than 12k", (12000.0, "below", False)),
    ],
)
def test_threshold_phrases(text: str, expected: tuple[float, str, bool]) -> None:
    value, direction, inclusive = parse_threshold(text) or (None, None, None)
    assert (value, direction, inclusive) == (pytest.approx(expected[0]), expected[1], expected[2])
