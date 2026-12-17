"""edges-1 item 3: BLS v2, IMF DataMapper and yfinance fallbacks for resolution-source URLs the page ladder could not read.

Every network call is mocked: a fake aiohttp session for BLS/IMF, a patched ``backends.yahoo_history`` for yfinance,
and a patched ``ladder.fetch_url`` for the page phase.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any

import pytest

from metaculus_bot.research import resolution_source
from metaculus_bot.research.known_api import fallbacks
from metaculus_bot.research.known_api.fallbacks import FallbackCall, translate_fallback
from metaculus_bot.research.known_api.result import KnownApiResult
from metaculus_bot.research.resolution_fetch_result import FetchResult, FetchStatus

TODAY = datetime(2026, 12, 16, tzinfo=UTC)


class FakeResp:
    def __init__(self, status: int, body: Any) -> None:
        self.status = status
        self._raw = json.dumps(body).encode()
        self.content_length = len(self._raw)
        self.headers = {"Content-Type": "application/json"}
        self.content = self

    async def read(self, n: int = -1) -> bytes:
        data, self._raw = (self._raw, b"") if n < 0 else (self._raw[:n], self._raw[n:])
        return data

    async def iter_chunked(self, n: int):  # pragma: no cover - read_json_capped may stream
        while self._raw:
            chunk, self._raw = self._raw[:n], self._raw[n:]
            yield chunk

    async def json(self, **_: Any) -> Any:
        return json.loads(self._raw.decode())

    async def text(self) -> str:
        return self._raw.decode()

    async def __aenter__(self) -> FakeResp:
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None


class FakeSession:
    def __init__(self, routes: dict[str, tuple[int, Any]]) -> None:
        self.routes = routes
        self.calls: list[tuple[str, str, Any]] = []

    def _match(self, url: str) -> tuple[int, Any]:
        for prefix, answer in self.routes.items():
            if url.startswith(prefix):
                return answer
        return 404, {}

    def get(self, url: str, **_: Any) -> FakeResp:
        self.calls.append(("GET", url, None))
        return FakeResp(*self._match(url))

    def post(self, url: str, json: Any = None, **_: Any) -> FakeResp:
        self.calls.append(("POST", url, json))
        return FakeResp(*self._match(url))


def _bls_payload(sid: str = "CUSR0000SA0", n: int = 14) -> dict[str, Any]:
    data = []
    for i in range(n):
        year, month = 2025 + (i + 10) // 12, (i + 10) % 12 + 1
        data.append(
            {
                "year": str(year),
                "period": f"M{month:02d}",
                "periodName": f"Month{month}",
                "value": f"{300 + i:.1f}",
                "footnotes": [{"code": "P"}] if i == n - 1 else [{}],
            }
        )
    data.append({"year": "2025", "period": "M13", "periodName": "Annual", "value": "999", "footnotes": []})
    return {
        "status": "REQUEST_SUCCEEDED",
        "message": [],
        "Results": {"series": [{"seriesID": sid, "data": data[::-1]}]},
    }


# ------------------------------------------------------------------------------------------- translate


class TestTranslate:
    @pytest.mark.parametrize(
        ("url", "ids"),
        [
            ("https://data.bls.gov/timeseries/CUUR0000SA0", ("CUUR0000SA0",)),
            ("https://data.bls.gov/timeseries/cuur0000sa0?output_view=pct_12mths", ("CUUR0000SA0",)),
            ("https://beta.bls.gov/dataViewer/view/timeseries/LNS14000000", ("LNS14000000",)),
            ("https://data.bls.gov/pdq/SurveyOutputServlet?series_id=CES0000000001", ("CES0000000001",)),
            ("https://api.bls.gov/publicAPI/v2/timeseries/data/CUSR0000SA0", ("CUSR0000SA0",)),
            ("https://www.bls.gov/news.release/cpi.nr0.htm", fallbacks.RELEASE_SERIES["cpi"]),
            ("https://www.bls.gov/news.release/empsit.t01.htm", fallbacks.RELEASE_SERIES["empsit"]),
            ("https://www.bls.gov/news.release/archives/cpi_11132026.htm", fallbacks.RELEASE_SERIES["cpi"]),
            ("https://www.bls.gov/cpi/", fallbacks.RELEASE_SERIES["cpi"]),
            ("https://www.bls.gov/jlt/home.htm", fallbacks.RELEASE_SERIES["jolts"]),
        ],
    )
    def test_bls_shapes(self, url: str, ids: tuple[str, ...]) -> None:
        call = translate_fallback(url)
        assert call is not None
        assert call.kind == "bls"
        assert call.bls_series_ids == ids

    def test_a_release_mapping_says_it_is_not_the_page(self) -> None:
        call = translate_fallback("https://www.bls.gov/news.release/cpi.nr0.htm")
        assert call is not None
        assert "not the page's text" in call.note

    def test_unmapped_bls_pages_decline(self) -> None:
        assert translate_fallback("https://www.bls.gov/bls/blswage.htm") is None

    @pytest.mark.parametrize(
        ("url", "indicator", "countries"),
        [
            ("https://www.imf.org/external/datamapper/NGDP_RPCH@WEO/USA/CHN", "NGDP_RPCH", ("USA", "CHN")),
            (
                "https://www.imf.org/external/datamapper/PCPIPCH@WEO/OEMDC/ADVEC/WEOWORLD",
                "PCPIPCH",
                ("OEMDC", "ADVEC", "WEOWORLD"),
            ),
            ("https://www.imf.org/external/datamapper/api/v1/LUR/DEU", "LUR", ("DEU",)),
            ("https://www.imf.org/external/datamapper/GGXWDG_NGDP@WEO", "GGXWDG_NGDP", ()),
        ],
    )
    def test_imf_shapes(self, url: str, indicator: str, countries: tuple[str, ...]) -> None:
        call = translate_fallback(url)
        assert call is not None
        assert (call.kind, call.imf_indicator, call.imf_countries) == ("imf", indicator, countries)

    def test_imf_non_datamapper_declines(self) -> None:
        assert translate_fallback("https://www.imf.org/en/Publications/WEO") is None
        assert translate_fallback("https://www.imf.org/external/datamapper/profile/USA") is None

    @pytest.mark.parametrize(
        ("url", "symbol"),
        [
            ("https://www.nasdaq.com/market-activity/stocks/aapl", "AAPL"),
            ("https://www.nasdaq.com/market-activity/stocks/nvda/historical", "NVDA"),
            ("https://www.nasdaq.com/market-activity/index/ndx", "^NDX"),
            ("https://www.marketwatch.com/investing/stock/tsla", "TSLA"),
            ("https://www.marketwatch.com/investing/index/spx", "^GSPC"),
            ("https://www.marketwatch.com/investing/currency/eurusd", "EURUSD=X"),
            ("https://www.marketwatch.com/investing/cryptocurrency/btcusd", "BTC-USD"),
            ("https://www.google.com/finance/quote/MSFT:NASDAQ", "MSFT"),
            ("https://www.google.com/finance/quote/.INX:INDEXSP", "^GSPC"),
            ("https://www.google.com/finance/quote/BTC-USD", "BTC-USD"),
            ("https://www.google.com/finance/quote/EUR-USD", "EURUSD=X"),
            ("https://www.cnbc.com/quotes/US10Y", "^TNX"),
            ("https://www.cnbc.com/quotes/AMZN", "AMZN"),
            ("https://www.wsj.com/market-data/quotes/IBM", "IBM"),
            ("https://coinmarketcap.com/currencies/ethereum/", "ETH-USD"),
        ],
    )
    def test_ticker_pages(self, url: str, symbol: str) -> None:
        call = translate_fallback(url)
        assert call is not None
        assert (call.kind, call.ticker) == ("yfinance", symbol)

    @pytest.mark.parametrize(
        "url",
        [
            "https://www.google.com/search?q=aapl",
            "https://www.cnbc.com/2026/12/01/markets.html",
            "https://www.nasdaq.com/articles/foo",
            "https://example.com/quotes/AAPL",
            "https://www.nasdaq.com/market-activity/stocks/<script>",
        ],
    )
    def test_unowned_urls_decline(self, url: str) -> None:
        assert translate_fallback(url) is None


# ------------------------------------------------------------------------------------------- backends


class TestBls:
    async def test_post_body_and_render(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(fallbacks.BLS_API_KEY_ENV, "bls-key")
        session = FakeSession({fallbacks.BLS_API_URL: (200, _bls_payload())})
        call = FallbackCall(kind="bls", canonical_url="u", bls_series_ids=("CUSR0000SA0",), note="NOTE")
        result = await fallbacks.bls_series(session, call, today=TODAY)
        method, url, body = session.calls[0]
        assert (method, url) == ("POST", fallbacks.BLS_API_URL)
        assert body == {
            "seriesid": ["CUSR0000SA0"],
            "startyear": "2024",
            "endyear": "2026",
            "registrationkey": "bls-key",
        }
        assert result.status == "ok"
        text = result.content_markdown
        assert text.startswith("_NOTE_")
        assert "BLS series CUSR0000SA0" in text
        assert "Latest: **313.0**" in text
        assert "preliminary" in text
        assert "Change over 12 periods: +4.0%" in text  # 313.0 against 301.0 twelve months earlier
        assert "999" not in text  # the M13 annual average is not a period

    async def test_no_key_sends_no_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(fallbacks.BLS_API_KEY_ENV, raising=False)
        session = FakeSession({fallbacks.BLS_API_URL: (200, _bls_payload())})
        await fallbacks.bls_series(
            session, FallbackCall(kind="bls", canonical_url="u", bls_series_ids=("X",)), today=TODAY
        )
        assert "registrationkey" not in session.calls[0][2]

    async def test_failures_are_errors_not_raises(self) -> None:
        call = FallbackCall(kind="bls", canonical_url="u", bls_series_ids=("CUSR0000SA0",))
        refused = await fallbacks.bls_series(FakeSession({fallbacks.BLS_API_URL: (403, {})}), call, today=TODAY)
        assert refused.status == "error"
        not_processed = {"status": "REQUEST_NOT_PROCESSED", "message": ["daily threshold reached"], "Results": {}}
        limited = await fallbacks.bls_series(
            FakeSession({fallbacks.BLS_API_URL: (200, not_processed)}), call, today=TODAY
        )
        assert limited.status == "error"
        assert "daily threshold" in limited.content_markdown


class TestImf:
    async def test_fetch_and_render_with_projection_marks(self) -> None:
        values = {"NGDP_RPCH": {"USA": {str(y): round(2 + (y % 3) * 0.1, 1) for y in range(2015, 2031)}}}
        meta = {"indicators": {"NGDP_RPCH": {"label": "Real GDP growth", "unit": "Annual percent change"}}}
        session = FakeSession(
            {
                f"{fallbacks.IMF_DATAMAPPER_API}/indicators/": (200, meta),
                f"{fallbacks.IMF_DATAMAPPER_API}/NGDP_RPCH/USA": (200, {"values": values}),
            }
        )
        call = translate_fallback("https://www.imf.org/external/datamapper/NGDP_RPCH@WEO/USA")
        assert call is not None
        result = await fallbacks.imf_indicator(session, call, today=TODAY)
        assert result.status == "ok"
        text = result.content_markdown
        assert "IMF DataMapper NGDP_RPCH — Real GDP growth (Annual percent change)" in text
        assert "2026*" in text  # the current year on are projections
        assert "2025*" not in text
        assert "| USA |" in text

    async def test_missing_values_are_empty(self) -> None:
        session = FakeSession({f"{fallbacks.IMF_DATAMAPPER_API}/XX": (200, {"values": {}})})
        result = await fallbacks.imf_indicator(session, FallbackCall(kind="imf", canonical_url="u", imf_indicator="XX"))
        assert result.status in ("empty", "error")


class TestYfinance:
    async def test_note_leads_the_yahoo_history(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def fake_history(*, ticker: str, **_: Any) -> KnownApiResult:
            return KnownApiResult(status="ok", content_markdown=f"### {ticker} history", source_url="y", links=["y"])

        monkeypatch.setattr(fallbacks.backends, "yahoo_history", fake_history)
        call = translate_fallback("https://www.nasdaq.com/market-activity/stocks/aapl")
        assert call is not None
        result = await fallbacks.run_fallback(object(), call)
        assert result.content_markdown.startswith("_The cited quote page could not be fetched")
        assert "### AAPL history" in result.content_markdown


# ------------------------------------------------------------------------------------------- ladder wiring


def _failed(url: str, status: FetchStatus = "blocked") -> FetchResult:
    return FetchResult(url=url, status=status, text="", http_status=403, content_type=None)


class TestLadderWiring:
    async def test_blocked_pages_are_replaced_by_their_api_and_successes_kept(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        urls = [
            "https://www.bls.gov/news.release/cpi.nr0.htm",
            "https://www.example.org/ok",
            "https://www.nasdaq.com/market-activity/stocks/aapl",
            "https://www.bls.gov/bls/unmapped.htm",
        ]

        async def fake_fetch_url(url: str, **_: Any) -> FetchResult:
            if url.endswith("/ok"):
                return FetchResult(
                    url=url, status="success", text="page text", http_status=200, content_type="text/html"
                )
            return _failed(url)

        async def fake_run(session: Any, call: FallbackCall) -> KnownApiResult:
            return KnownApiResult(status="ok", content_markdown=f"API {call.kind}", source_url=call.canonical_url)

        monkeypatch.setattr(resolution_source.ladder, "fetch_url", fake_fetch_url)
        monkeypatch.setattr(fallbacks, "run_fallback", fake_run)
        results = await resolution_source.fetch_resolution_sources(urls)
        by_url = {r.url: r for r in results}
        assert by_url[urls[0]].status == "success"
        assert by_url[urls[0]].route == "known_api"
        assert by_url[urls[0]].text == "API bls"
        assert by_url[urls[1]].text == "page text"
        assert by_url[urls[1]].route == "direct"
        assert by_url[urls[2]].text == "API yfinance"
        assert by_url[urls[3]].status == "blocked"  # no fallback owns it: the page's own result stands

    async def test_a_failed_fallback_leaves_the_page_result(self, monkeypatch: pytest.MonkeyPatch) -> None:
        url = "https://data.bls.gov/timeseries/CUUR0000SA0"

        async def fake_fetch_url(u: str, **_: Any) -> FetchResult:
            return _failed(u, "error")

        async def boom(session: Any, call: FallbackCall) -> KnownApiResult:
            raise RuntimeError("api down")

        monkeypatch.setattr(resolution_source.ladder, "fetch_url", fake_fetch_url)
        monkeypatch.setattr(fallbacks, "run_fallback", boom)
        (result,) = await resolution_source.fetch_resolution_sources([url])
        assert result.status == "error"
        assert result.route == "direct"

    async def test_success_and_not_found_never_trigger(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[str] = []

        async def fake_fetch_url(u: str, **_: Any) -> FetchResult:
            status = "not_found" if "404" in u else "success"
            return FetchResult(
                url=u, status=status, text="t" if status == "success" else "", http_status=200, content_type=None
            )  # type: ignore[arg-type]

        async def spy(session: Any, call: FallbackCall) -> KnownApiResult:
            calls.append(call.kind)
            return KnownApiResult(status="ok", content_markdown="x", source_url="u")

        monkeypatch.setattr(resolution_source.ladder, "fetch_url", fake_fetch_url)
        monkeypatch.setattr(fallbacks, "run_fallback", spy)
        await resolution_source.fetch_resolution_sources(
            ["https://data.bls.gov/timeseries/CUUR0000SA0", "https://data.bls.gov/timeseries/404X0000000"]
        )
        assert calls == []

    async def test_the_kill_switch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(fallbacks.RESOLUTION_FALLBACKS_ENABLED_ENV, "false")

        async def fake_fetch_url(u: str, **_: Any) -> FetchResult:
            return _failed(u)

        monkeypatch.setattr(resolution_source.ladder, "fetch_url", fake_fetch_url)
        (result,) = await resolution_source.fetch_resolution_sources(["https://data.bls.gov/timeseries/CUUR0000SA0"])
        assert result.status == "blocked"

    async def test_fallbacks_respect_the_remaining_wall(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def fake_fetch_url(u: str, **_: Any) -> FetchResult:
            return _failed(u)

        async def slow(session: Any, call: FallbackCall) -> KnownApiResult:
            await asyncio.sleep(10)
            return KnownApiResult(status="ok", content_markdown="late", source_url="u")

        monkeypatch.setattr(resolution_source.ladder, "fetch_url", fake_fetch_url)
        monkeypatch.setattr(fallbacks, "run_fallback", slow)
        monkeypatch.setattr(resolution_source, "RESOLUTION_SOURCE_WALL_TIMEOUT", 5.5)
        (result,) = await resolution_source.fetch_resolution_sources(["https://data.bls.gov/timeseries/CUUR0000SA0"])
        assert result.status == "blocked"
