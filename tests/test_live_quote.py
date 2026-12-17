"""edges-1 item 2: the live quote and ``now - last_obs_ts`` lead the research context for price, FX and yield questions."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from metaculus_bot.research import financial_data, live_quote
from metaculus_bot.research.live_quote import (
    LiveQuote,
    QuoteTarget,
    build_live_quote_section,
    classify_targets,
    fetch_live_quotes,
    format_age,
    render_live_quote_block,
)
from tests.conftest import make_mock_binary_question

NOW = datetime(2026, 12, 16, 15, 4, tzinfo=UTC)  # a Wednesday


class TestClassify:
    def test_kinds(self) -> None:
        targets = classify_targets(["EURUSD=X", "AAPL", "^TNX"], ["DGS10", "DEXJPUS", "CPIAUCSL", "T10Y2Y"])
        targets += classify_targets(["BTC-USD"], [])
        kinds = {t.symbol: (t.kind, t.source) for t in targets}
        assert kinds["EURUSD=X"] == ("fx", "yfinance")
        assert kinds["AAPL"] == ("price", "yfinance")
        assert kinds["^TNX"] == ("yield", "yfinance")
        assert kinds["BTC-USD"] == ("price", "yfinance")
        assert kinds["DGS10"] == ("yield", "fred")
        assert kinds["DEXJPUS"] == ("fx", "fred")
        assert kinds["T10Y2Y"] == ("yield", "fred")
        assert "CPIAUCSL" not in kinds  # not a quote: no live line

    def test_dedup_and_cap(self) -> None:
        targets = classify_targets(["aapl", "AAPL", *[f"T{i}" for i in range(10)]], [])
        assert targets[0].symbol == "AAPL"
        assert len(targets) == live_quote.MAX_LIVE_QUOTES

    def test_no_quote_identifiers_no_section(self) -> None:
        assert build_live_quote_section([], ["CPIAUCSL", "PAYEMS"], now=NOW, fetcher=lambda *_: None) == ""


class TestAgeAndRender:
    def test_format_age(self) -> None:
        assert format_age(timedelta(minutes=2)) == "2 min"
        assert format_age(timedelta(hours=5)) == "5.0 h"
        assert format_age(timedelta(days=4)) == "4.0 days"
        assert format_age(timedelta(seconds=-30)) == "0 min"

    def test_block_carries_quote_timestamp_and_age(self) -> None:
        q = LiveQuote(QuoteTarget("EURUSD=X", "fx", "yfinance"), 1.08321, NOW - timedelta(minutes=2), "1-minute bars")
        block = render_live_quote_block([q], NOW)
        assert block.startswith("## Live quote and data age")
        assert "now = 2026-12-16T15:04Z" in block
        assert "now - last_obs_ts" in block
        assert "EURUSD=X (fx, yfinance 1-minute bars): **1.0832**" in block
        assert "last_obs_ts 2026-12-16T15:02Z, age 2 min" in block
        assert "stale" not in block.split("\n", 2)[2]

    def test_a_weekday_quote_older_than_its_cadence_is_flagged(self) -> None:
        q = LiveQuote(QuoteTarget("AAPL", "price", "yfinance"), 230.0, NOW - timedelta(hours=30), "daily close")
        assert "treat it as stale" in render_live_quote_block([q], NOW)

    def test_a_weekend_gap_is_not_stale_for_equities_but_is_for_crypto(self) -> None:
        monday_morning = datetime(2026, 12, 14, 14, 0, tzinfo=UTC)
        friday_close = datetime(2026, 12, 11, 21, 0, tzinfo=UTC)
        eq = LiveQuote(QuoteTarget("AAPL", "price", "yfinance"), 230.0, friday_close, "daily close")
        btc = LiveQuote(QuoteTarget("BTC-USD", "price", "yfinance"), 9e4, friday_close, "daily close")
        assert "stale" not in render_live_quote_block([eq], monday_morning).split("\n", 2)[2]
        assert "treat it as stale" in render_live_quote_block([btc], monday_morning)

    def test_yields_tolerate_a_few_days(self) -> None:
        q = LiveQuote(QuoteTarget("DGS10", "yield", "fred"), 4.21, NOW - timedelta(days=2), "daily observation")
        assert "stale" not in render_live_quote_block([q], NOW).split("\n", 2)[2]

    def test_empty_is_absent(self) -> None:
        assert render_live_quote_block([], NOW) == ""


class TestFetch:
    def test_failures_drop_only_their_line_and_future_stamps_are_clamped(self) -> None:
        def fetcher(target: QuoteTarget, now: datetime) -> Any:
            if target.symbol == "BAD":
                raise OSError("blocked")
            if target.symbol == "NONE":
                return None
            if target.symbol == "FUT":
                return now + timedelta(hours=3), 1.0, "1-minute bars"
            return now - timedelta(minutes=10), 2.0, "1-minute bars"

        targets = classify_targets(["BAD", "NONE", "FUT", "OK"], [])
        quotes = fetch_live_quotes(targets, NOW, fetcher)
        assert [q.target.symbol for q in quotes] == ["FUT", "OK"]
        assert quotes[0].last_obs_ts == NOW

    def test_yfinance_prefers_minute_bars_then_daily(self, monkeypatch: pytest.MonkeyPatch) -> None:
        idx = pd.DatetimeIndex(["2026-12-16 09:58", "2026-12-16 09:59"], tz="America/New_York")
        minute = pd.DataFrame({"Close": [10.0, 10.5]}, index=idx)

        class FakeTicker:
            def __init__(self, sym: str) -> None:
                self.sym = sym

            def history(self, period: str, interval: str, **_: Any) -> pd.DataFrame:
                if interval == "1m":
                    return minute if self.sym == "AAA" else pd.DataFrame()
                day_idx = pd.DatetimeIndex(["2026-12-15"], tz="America/New_York")
                return pd.DataFrame({"Close": [7.0]}, index=day_idx)

        monkeypatch.setattr(live_quote.yfinance, "Ticker", FakeTicker)
        got = live_quote.yfinance_quote("AAA")
        assert got is not None
        ts, value, res = got
        assert (value, res) == (10.5, "1-minute bars")
        assert ts == datetime(2026, 12, 16, 14, 59, tzinfo=UTC)
        got = live_quote.yfinance_quote("BBB")
        assert got is not None
        _ts, value, res = got
        assert (value, res) == (7.0, "daily close")

    def test_fred_quote_uses_the_latest_observation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        series = pd.Series([4.1, 4.2, float("nan")], index=pd.to_datetime(["2026-12-11", "2026-12-14", "2026-12-15"]))
        monkeypatch.setattr(live_quote.ts_fetch, "fetch_series", lambda *a, **k: series)
        got = live_quote.fred_quote("DGS10", NOW.date())
        assert got is not None
        ts, value, res = got
        assert value == 4.2
        assert ts.date().isoformat() == "2026-12-14"
        assert res == "daily observation"

    def test_end_to_end_section(self) -> None:
        def fetcher(target: QuoteTarget, now: datetime) -> Any:
            return now - timedelta(hours=3), 4.25 if target.kind == "yield" else 1.1, "daily observation"

        block = build_live_quote_section(["EURUSD=X"], ["DGS2"], now=NOW, fetcher=fetcher)
        assert "EURUSD=X (fx" in block
        assert "DGS2 (yield, fred daily observation): **4.25**" in block
        assert block.count("age 3.0 h") == 2


class TestProviderWiring:
    async def _run(self, monkeypatch: pytest.MonkeyPatch, *, benchmarking: bool, enabled: str | None) -> str:
        if enabled is None:
            monkeypatch.delenv("LIVE_QUOTE_ENABLED", raising=False)
        else:
            monkeypatch.setenv("LIVE_QUOTE_ENABLED", enabled)
        monkeypatch.setattr(
            live_quote,
            "default_fetcher",
            lambda target, now: (now - timedelta(minutes=5), 1.2345, "1-minute bars"),
        )
        q = make_mock_binary_question()
        q.question_text = "Will EUR/USD close above 1.10 on December 31, 2026?"
        q.resolution_criteria = "Resolves per https://finance.yahoo.com/quote/EURUSD=X/"
        q.fine_print = ""
        with (
            patch.object(
                financial_data,
                "_classify_financial_question",
                AsyncMock(return_value=({"tickers": ["EURUSD=X"], "fred_series": []}, None)),
            ),
            patch.object(financial_data, "_fetch_yfinance_data", return_value="### EURUSD=X\n- Latest price: 1.23"),
            patch.object(financial_data, "_resolve_fetch_as_of", return_value=NOW),
        ):
            provider = financial_data.financial_data_provider(is_benchmarking=benchmarking)
            return await provider(q)

    async def test_live_block_leads_the_financial_section(self, monkeypatch: pytest.MonkeyPatch) -> None:
        out = await self._run(monkeypatch, benchmarking=False, enabled=None)
        assert out.startswith("## Live quote and data age")
        assert "EURUSD=X (fx, yfinance 1-minute bars): **1.2345**" in out
        assert "age 5 min" in out
        assert out.index("## Live quote") < out.index("### EURUSD=X")

    async def test_never_in_a_backtest(self, monkeypatch: pytest.MonkeyPatch) -> None:
        out = await self._run(monkeypatch, benchmarking=True, enabled=None)
        assert "Live quote" not in out

    async def test_switch_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        out = await self._run(monkeypatch, benchmarking=False, enabled="false")
        assert "Live quote" not in out
        assert "### EURUSD=X" in out
