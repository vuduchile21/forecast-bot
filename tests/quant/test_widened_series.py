"""The widened M2 series (series_patterns, shared with the G2 harness): classification, fetch and fit, offline."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from forecasting_tools import BinaryQuestion, NumericQuestion
from forecasting_tools.data_models.questions import DiscreteQuestion

from metaculus_bot.quant import registry
from metaculus_bot.quant import series_patterns as sp
from metaculus_bot.quant.classifier import classify
from metaculus_bot.quant.forecaster import QuantForecaster
from metaculus_bot.quant.routing import QuantMode
from metaculus_bot.research import ts_fetch

OPEN = datetime(2026, 8, 24, 14, 0, tzinfo=UTC)


def _numeric(title: str, lower: float, upper: float, qid: int = 1) -> NumericQuestion:
    return NumericQuestion(
        question_text=title, id_of_question=qid, id_of_post=qid, page_url="u", open_time=OPEN, api_json={},
        lower_bound=lower, upper_bound=upper, open_lower_bound=True, open_upper_bound=True,
    )  # fmt: skip


def _binary(title: str, qid: int = 2) -> BinaryQuestion:
    return BinaryQuestion(
        question_text=title, id_of_question=qid, id_of_post=qid, page_url="u", open_time=OPEN, api_json={}
    )


@pytest.mark.parametrize(
    ("title", "series", "series_class"),
    [
        ("AAPL close Sep 4", "yf:AAPL", "equity_rw"),
        ("BHIA3 close Nov 27", "yf:BHIA3.SA", "equity_rw"),
        ("S&P 500 close Sep 4", "yf:^GSPC", "equity_rw"),
        ("Front-month Brent settle Sep 4", "yf:BZ=F", "commodity_rw"),
        ("What will be the average US 30-year Fixed-Rate Mortgage on December 31, 2026?", "fred:MORTGAGE30US", "yield_rw"),
        ("ECB EUR/USD reference Sep 4", "fx:EUR-USD", "fx_rw"),
        ("DGS10 Sep 4", "ust:10", "yield_rw"),
        ("ZEC close Sep 4", "cb:ZEC-USD", "price_rw"),
    ],
)  # fmt: skip
def test_live_classifier_matches_the_shared_patterns(title, series, series_class):
    parsed = classify(_numeric(title, 0, 1e5))
    assert parsed is not None
    assert (parsed.series_id, parsed.series_class) == (series, series_class)
    assert parsed.target_utc is not None


@pytest.mark.parametrize(
    "title",
    [
        "What will be the Japanese 10Y Bond Yield on December 30, 2026?",
        "Will Bitcoin trade above $120,000 before August 1, 2026?",
        "What will be the highest intraday value of the VIX in August 2026?",
        "How much will Gold Futures total price returns exceed S&P 500 Futures in these biweekly periods of Q4 2026? (Dec 7 - Dec 18)",
    ],
)
def test_other_quantities_take_the_llm_path(title):
    q = _binary(title) if title.startswith("Will") else _numeric(title, 0, 1e5)
    assert classify(q) is None


def test_biweekly_period_targets_its_last_day():
    parsed = classify(
        _numeric(
            "What will be the ending value of the UST 10Y Yield for these biweekly periods of Q4 2026? (Dec 7 - Dec 18)",
            3,
            6,
        )
    )
    assert parsed is not None
    assert parsed.target_utc is not None
    assert parsed.target_utc.date() == date(2026, 12, 18)


def test_launch_ytd_scope_and_window():
    q = DiscreteQuestion(
        question_text="How many Falcon 9 and Falcon Heavy orbital launches will SpaceX conduct in 2026 as of September 3, 2026 (YTD)?",
        id_of_question=3, id_of_post=3, page_url="u", open_time=OPEN, api_json={}, lower_bound=99.5, upper_bound=116.5,
        open_lower_bound=True, open_upper_bound=True, cdf_size=18,
    )  # fmt: skip
    parsed = classify(q)
    assert parsed is not None
    assert parsed.launch_scope is not None
    assert parsed.launch_scope.rocket == "falcon"
    assert parsed.launch_scope.cumulative
    assert parsed.window_start_utc == datetime(2026, 1, 1, tzinfo=UTC)
    assert parsed.window_end_utc == datetime(2026, 9, 4, tzinfo=UTC)


class _LaunchHttp:
    def get_bytes(self, url: str, params: Mapping[str, str] | None = None) -> bytes:
        rows = []
        for i, (lsp, rocket) in enumerate([("SpaceX", "Falcon 9"), ("CASC", "Long March 2D")] * 5):
            rows.append({
                "net": (OPEN - timedelta(days=i + 1)).isoformat().replace("+00:00", "Z"),
                "status": {"abbrev": "Success"}, "mission": {"orbit": {"abbrev": "LEO"}},
                "launch_service_provider": {"name": lsp}, "rocket": {"configuration": {"name": rocket}},
                "pad": {"location": {"name": "Somewhere"}},
            })  # fmt: skip
        return json.dumps({"results": rows, "next": None}).encode()


def test_fetch_launch_times_keeps_the_scope_only():
    start = OPEN - timedelta(days=30)
    every = registry.fetch_launch_times(_LaunchHttp(), start, OPEN, OPEN)
    falcon = registry.fetch_launch_times(_LaunchHttp(), start, OPEN, OPEN, scope=sp.LaunchScope(rocket="falcon"))
    assert len(every) == 10
    assert len(falcon) == 5


def _closes(n: int = 1300) -> pd.Series:
    days = pd.bdate_range(end=pd.Timestamp(2026, 8, 21), periods=n)
    r = np.random.default_rng(1)
    return pd.Series(300 * np.exp(np.cumsum(r.normal(0, 0.012, n))), index=days)


def test_equity_close_forecast_end_to_end(monkeypatch: pytest.MonkeyPatch):
    seen: dict[str, object] = {}

    def fake_fetch(spec, ceiling, *, vintage=None, lookback_years=15):
        seen["spec"], seen["ceiling"] = spec, ceiling
        s = _closes()
        return s[s.index <= pd.Timestamp(ceiling)]

    monkeypatch.setattr(ts_fetch, "fetch_series", fake_fetch)
    last = float(_closes().iloc[-1])
    q = _numeric("AAPL close Sep 4", 0.7 * last, 1.3 * last, qid=11)
    quant = QuantForecaster(
        registry.RequestsHttpClient(), class_modes={"equity_rw": QuantMode.SHADOW}, clock=lambda: OPEN
    )
    elig = quant.classify(q)
    assert elig.parsed is not None, elig.reason
    result = quant.forecast_sync(q, elig)
    spec = seen["spec"]
    assert isinstance(spec, ts_fetch.SeriesSpec)
    assert spec.source == "yfinance"
    assert spec.series_id == "AAPL"
    assert seen["ceiling"] == date(2026, 8, 23)  # never the open day's own (still forming) close
    med = result.diagnostics["quantiles"][0.5]
    assert math.isclose(med, last, rel_tol=0.02)


class _FxHttp:
    def get_bytes(self, url: str, params: Mapping[str, str] | None = None) -> bytes:
        assert url.startswith("https://api.frankfurter.app/")
        assert params == {"from": "EUR", "to": "USD"}
        days = pd.bdate_range(end=pd.Timestamp(2026, 8, 24), periods=900)  # includes the open day: must be cut
        rates = {d.date().isoformat(): {"USD": 1.1 + 0.01 * math.sin(i / 20)} for i, d in enumerate(days)}
        return json.dumps({"rates": rates}).encode()


def test_ecb_fx_forecast_drops_the_open_day():
    q = _numeric("ECB EUR/USD reference Sep 4", 1.0, 1.2, qid=12)
    quant = QuantForecaster(_FxHttp(), class_modes={}, clock=lambda: OPEN)
    elig = quant.classify(q)
    assert elig.parsed is not None
    assert elig.parsed.market is not None
    series = registry.fetch_market(_FxHttp(), elig.parsed.market, OPEN)
    assert series.last_time.date() == date(2026, 8, 21)
    result = quant.forecast_sync(q, elig)
    assert 1.0 < result.diagnostics["quantiles"][0.5] < 1.2
