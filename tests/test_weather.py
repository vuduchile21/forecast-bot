"""edges-1 item 4: the weather adapter (NWS, NOMADS GEFS, ECMWF open-data ENS), fully mocked.

Pins the classifier (fires on real weather questions, refuses the false friends), the ensemble probability math,
each source's parsing, the evidence block (evidence only, with the CC-BY-4.0 attribution), and the wiring into the
orchestrator behind WEATHER_ENABLED and the tier plan. Open-Meteo is never a source (killed in 12_edge_redteam).
"""

from __future__ import annotations

import inspect
import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from typing import Any, cast

import pytest

from metaculus_bot.research import weather, weather_sources
from metaculus_bot.research.orchestrator import ResearchOrchestrator
from metaculus_bot.research.tier_plan import research_plan_scope
from metaculus_bot.research.weather import (
    MemberEvidence,
    WeatherEvidence,
    WeatherQuery,
    aggregate_window,
    classify_weather_question,
    gaussian_probability,
    member_probability,
    render_weather_block,
)
from metaculus_bot.research.weather_sources import (
    DecoderUnavailable,
    fetch_ecmwf,
    fetch_gefs,
    fetch_nws,
    gather_weather_evidence,
    parse_grads_ascii,
    parse_grads_time,
)
from metaculus_bot.tier_profiles import TIER_PROFILES, Tier
from tests.conftest import make_mock_binary_question

NOW = datetime(2026, 12, 16, 15, 0, tzinfo=UTC)


def _classify(title: str, criteria: str = "", **kw: Any) -> WeatherQuery | None:
    return classify_weather_question(title, criteria, now=NOW, **kw)


# ------------------------------------------------------------------------------------------- classifier


class TestClassifier:
    def test_temperature_max_with_threshold_in_f(self) -> None:
        q = _classify("Will the high temperature in New York City exceed 50°F on December 20, 2026?")
        assert q is not None
        assert (q.variable, q.comparator, q.threshold, q.unit) == ("temp_max", ">", 50.0, "F")
        assert q.start == q.end == date(2026, 12, 20)
        assert q.country == "US"
        assert q.lat == pytest.approx(40.779)

    def test_low_temperature_below_zero_c_abroad(self) -> None:
        q = _classify("Will the overnight low in Berlin fall below -5 °C on Dec 22?")
        assert q is not None
        assert (q.variable, q.comparator, q.threshold, q.unit) == ("temp_min", "<", -5.0, "C")

    def test_snowfall_amount_and_window(self) -> None:
        q = _classify("Will Chicago get at least 3 inches of snow between December 18 and December 21, 2026?")
        assert q is not None
        assert (q.variable, q.comparator, q.threshold, q.unit) == ("snowfall", ">=", 3.0, "in")
        assert (q.start, q.end) == (date(2026, 12, 18), date(2026, 12, 21))

    def test_will_it_snow_means_measurable(self) -> None:
        q = _classify("Will it snow in Boston on Christmas Day?")
        assert q is not None
        assert (q.variable, q.threshold, q.comparator, q.unit) == ("snowfall", 0.1, ">=", "in")
        assert q.start == date(2026, 12, 25)

    def test_rain_in_mm(self) -> None:
        q = _classify("Will London record more than 10 mm of rain on 2026-12-19?")
        assert q is not None
        assert (q.variable, q.comparator, q.threshold, q.unit) == ("precip", ">", 10.0, "mm")

    def test_snow_depth(self) -> None:
        q = _classify("Will snow depth in Denver be at least 2 inches on December 24?")
        assert q is not None
        assert q.variable == "snow_depth"

    def test_unknown_place_is_left_for_the_geocoder(self) -> None:
        q = _classify("Will Bozeman, MT see more than 6 inches of snow on December 19, 2026?")
        assert q is not None
        assert q.place == "Bozeman, MT"
        assert q.lat is None
        assert q.country == "US"

    def test_window_defaults_to_resolution_date(self) -> None:
        q = _classify("Will Seattle get any rain before the question closes?", resolve_date=date(2026, 12, 18))
        assert q is not None
        assert (q.start, q.end) == (NOW.date(), date(2026, 12, 18))

    @pytest.mark.parametrize(
        "title",
        [
            "Will 2026 be the hottest year on record globally?",
            "Will the global mean temperature anomaly for December exceed 1.5°C?",
            "Will El Niño conditions persist through February 2027?",
            "Will Snowflake (SNOW) stock close above $200 on December 20?",
            "Will a hurricane make landfall in Miami before December 30?",
            "Will Arctic sea ice extent be below 12 million km2 on December 20?",
            "Will Ukraine and Russia sign a ceasefire by December 20, 2026?",
            "Will the Fed raise rates on December 17, 2026?",
            "Will the NYC subway carry more than 4 million riders on December 20?",
            "Will it snow in Chicago on March 3, 2027?",  # beyond the ensembles' range
            "Will it rain in Paris?",  # no date, no resolution date
            "Will Train's new album chart on December 20?",
            "Will Bahrain beat Qatar in Doha on December 20, 2026?",  # "rain" inside a word
        ],
    )
    def test_misfires_are_refused(self, title: str) -> None:
        assert _classify(title) is None

    @pytest.mark.parametrize(
        "title",
        [
            # each has a place, a variable and a window inside the range: only the exclusion guard refuses it
            "Will hurricane remnants drop more than 5 inches of rain on Miami on December 19, 2026?",
            "Will the monthly average temperature in Chicago exceed 40°F?",
            "Will a tropical storm bring at least 50 mm of rain to Honolulu on December 21, 2026?",
            "Will the climate report say Boston reached 60°F on December 18, 2026?",
        ],
    )
    def test_the_exclusion_guard_is_what_refuses_these(self, title: str) -> None:
        assert _classify(title, resolve_date=date(2026, 12, 22)) is None

    # Gate E (12_edge_redteam): MiniBench card titles from edge/e2_data, classified at their round date.
    def test_e2_minibench_weather_cards_are_detected(self) -> None:
        dv = classify_weather_question(
            "Death Valley max temp Jul 11-23 F",
            now=datetime(2026, 7, 13, 12, tzinfo=UTC),
            resolve_date=date(2026, 7, 24),
        )
        assert dv is not None
        assert (dv.variable, dv.place, dv.start, dv.end, dv.unit) == (
            "temp_max",
            "death valley",
            date(2026, 7, 13),
            date(2026, 7, 23),
            "F",
        )
        sfo = classify_weather_question(
            "SFO precipitation Thanksgiving",
            now=datetime(2026, 11, 16, 12, tzinfo=UTC),
            resolve_date=date(2026, 11, 27),
        )
        assert sfo is not None
        assert (sfo.variable, sfo.place, sfo.start, sfo.end) == (
            "precip",
            "sfo",
            date(2026, 11, 26),
            date(2026, 11, 26),
        )

    @pytest.mark.parametrize(
        "title",
        [
            "Highest observed water level (ft MLLW) La Jolla 9410230 Nov 26-27 2026",
            "How many storms will UK-Ireland-Netherlands group have named by end of 28 November 2026?",
            "Atlantic named storms by Sep 5",
            "Will a hurricane be active in the Eastern Pacific at any point between October 15 and October 17, 2026?",
            "Will La Jolla's tide gauge record observed water level above 6.0 ft MLLW on October 15 or 16, 2026?",
            "Will the sea be calm in Seattle on December 20, 2026?",  # "sea" in lower case is not the SEA airport code
        ],
    )
    def test_e2_weather_adjacent_cards_are_out_of_scope(self, title: str) -> None:
        assert (
            classify_weather_question(title, now=datetime(2026, 10, 5, tzinfo=UTC), resolve_date=date(2026, 10, 16))
            is None
        )

    def test_a_month_after_a_preposition_is_not_a_place(self) -> None:
        q = _classify("Will Seattle see snow for December 20, 2026?")
        assert q is not None
        assert q.place == "seattle"


# ------------------------------------------------------------------------------------------- math


class TestEnsembleMath:
    def test_member_probability_is_shrunk_off_0_and_1(self) -> None:
        assert member_probability([1.0] * 30, 0.5, ">") == pytest.approx(30.5 / 31)
        assert member_probability([0.0] * 30, 0.5, ">") == pytest.approx(0.5 / 31)
        assert member_probability([1, 2, 3, 4], 2, ">=") == pytest.approx(3.5 / 5)

    def test_gaussian_probability_dresses_the_spread(self) -> None:
        tight = gaussian_probability(50, 0.1, 52, ">", unit="F")
        assert 0.05 < tight < 0.5  # dressing keeps a 2°F gap from reading as certainty
        assert gaussian_probability(50, 3, 50, ">", unit="F") == pytest.approx(0.5)
        assert gaussian_probability(50, 3, 40, "<", unit="F") == pytest.approx(0.01)

    def test_window_aggregates(self) -> None:
        t0 = datetime(2026, 12, 20, 0, tzinfo=UTC)
        series = [(t0 + timedelta(hours=6 * i), float(v)) for i, v in enumerate([1, 5, 3, 2, 7, 0])]
        d1, d2 = date(2026, 12, 20), date(2026, 12, 21)
        assert aggregate_window("temp_max", series, d1, d1) == 5
        assert aggregate_window("temp_min", series, d1, d2) == 0
        assert aggregate_window("precip", series, d1, d2) == 18
        assert aggregate_window("snow_depth", series, d1, d2) == 0
        assert aggregate_window("temp_max", series, date(2026, 12, 25), date(2026, 12, 25)) is None


# ------------------------------------------------------------------------------------------- sources


class FakeHttp:
    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.urls: list[str] = []

    def _find(self, url: str) -> Any:
        self.urls.append(url)
        for key, value in self.routes.items():
            if key in url:
                if isinstance(value, Exception):
                    raise value
                return value
        raise weather_sources.WeatherFetchError(f"no route {url}")

    async def get_json(self, url: str) -> Any:
        return self._find(url)

    async def get_text(self, url: str) -> str:
        return self._find(url)

    async def get_range(self, url: str, start: int, length: int) -> bytes:
        return self._find(f"{url}#{start}")


def _gefs_ascii(var: str, members: int, steps: int, fn: Any) -> str:
    rows = [f"{var}, [{members}][{steps}][1][1]"]
    for e in range(members):
        for t in range(steps):
            rows.append(f"[{e}][{t}][0], {fn(e, t)}")
    return "\n".join(rows) + "\n"


def _gefs_time(run: datetime, steps: int) -> str:
    base = (run - datetime(1, 1, 1, tzinfo=UTC)).total_seconds() / 86400 + 2  # an arbitrary calendar offset
    return f"time, [{steps}]\n" + ", ".join(f"{base + i * 0.25:.4f}" for i in range(steps)) + "\n"


NYC_Q = WeatherQuery(
    variable="temp_max",
    place="new york",
    start=date(2026, 12, 18),
    end=date(2026, 12, 18),
    threshold=50.0,
    comparator=">",
    unit="F",
    lat=40.779,
    lon=-73.969,
    country="US",
)


class TestGefs:
    def test_ascii_parsers(self) -> None:
        text = _gefs_ascii("tmax2m", 2, 3, lambda e, t: 270 + e + t)
        parsed = parse_grads_ascii(text, "tmax2m")
        assert parsed[(1, 2)] == 273.0
        assert len(parsed) == 6
        assert len(parse_grads_time("time, [3]\n1.0, 1.25, 1.5\n")) == 3

    async def test_members_become_window_maxima_in_f(self) -> None:
        run = weather_sources.latest_cycle(NOW, weather_sources.GEFS_PUBLISH_LAG_H, 6)
        steps = 16  # 4 days of 6-hourly output

        def kelvin(e: int, t: int) -> float:
            return 283.15 + (e - 15) * 0.2 + (2.0 if t % 4 == 2 else 0.0)  # 10°C +/- spread, peak mid-day

        http = FakeHttp(
            {
                ".ascii?time": _gefs_time(run, steps),
                ".ascii?tmax2m": _gefs_ascii("tmax2m", 31, steps, kelvin),
            }
        )
        ev = await fetch_gefs(http, NYC_Q, NOW)
        assert ev is not None
        assert len(ev.values) == 31
        assert 52 < sorted(ev.values)[15] < 56  # 12°C peak = 53.6°F at the median member
        assert any("gefs_pgrb2ap5_all_" in u and "[0:30]" in u for u in http.urls)
        i, j = weather_sources.gefs_grid_index(40.779, -73.969)
        assert f"[{i}][{j}]" in http.urls[-1]

    async def test_falls_back_to_the_previous_cycle_then_raises(self) -> None:
        http = FakeHttp({})
        with pytest.raises(weather_sources.WeatherFetchError):
            await fetch_gefs(http, NYC_Q, NOW)
        assert len({u.split("/dods/gefs/")[1].split(".ascii")[0] for u in http.urls}) == 2


class TestNws:
    async def test_gridpoint_forecast_us_only(self) -> None:
        grid = {
            "properties": {
                "maxTemperature": {
                    "uom": "wmoUnit:degC",
                    "values": [
                        {"validTime": "2026-12-18T12:00:00+00:00/PT13H", "value": 11.0},
                        {"validTime": "2026-12-19T12:00:00+00:00/PT13H", "value": 4.0},
                    ],
                },
                "probabilityOfPrecipitation": {"uom": "wmoUnit:percent", "values": []},
            }
        }
        http = FakeHttp(
            {
                "api.weather.gov/points/40.7790,-73.9690": {
                    "properties": {"forecastGridData": "https://api.weather.gov/gridpoints/OKX/33,37"}
                },
                "gridpoints/OKX": grid,
            }
        )
        ev = await fetch_nws(http, NYC_Q)
        assert ev is not None
        assert ev.value == pytest.approx(51.8)
        abroad = replace(NYC_Q, country="GB")
        assert await fetch_nws(http, abroad) is None


def _ecmwf_index(offset: int) -> str:
    rows = [
        {"param": "2t", "type": "em", "_offset": offset, "_length": 10},
        {"param": "2t", "type": "es", "_offset": offset + 10, "_length": 10},
        {"param": "tp", "type": "em", "_offset": 999, "_length": 10},
    ]
    return "\n".join(json.dumps(r) for r in rows)


class TestEcmwf:
    async def test_em_es_by_byte_range_and_a_point_decoder(self) -> None:
        http = FakeHttp({".index": _ecmwf_index(100), ".grib2#100": b"EM", ".grib2#110": b"ES"})

        def decoder() -> Any:
            return lambda msg, lat, lon: 285.15 if msg == b"EM" else 2.0

        ev = await fetch_ecmwf(http, NYC_Q, NOW, decoder)
        assert ev is not None
        assert ev.mean == pytest.approx(53.6)
        assert ev.spread == pytest.approx(3.6)
        assert all("data.ecmwf.int/forecasts/" in u for u in http.urls)
        assert any("-enfo-ef.index" in u for u in http.urls)

    async def test_without_eccodes_it_is_unavailable_and_others_still_run(self) -> None:
        def no_decoder() -> Any:
            raise DecoderUnavailable("eccodes not installed (ImportError)")

        run = weather_sources.latest_cycle(NOW, weather_sources.GEFS_PUBLISH_LAG_H, 6)
        http = FakeHttp(
            {
                ".ascii?time": _gefs_time(run, 16),
                ".ascii?tmax2m": _gefs_ascii("tmax2m", 31, 16, lambda e, t: 280.0 + e * 0.3),
                "api.weather.gov": weather_sources.WeatherFetchError("HTTP 503"),
            }
        )
        ev = await gather_weather_evidence(NYC_Q, http, NOW, decoder_factory=no_decoder)
        assert len(ev.members) == 1
        assert any("eccodes not installed" in u for u in ev.unavailable)
        assert any(u.startswith("NWS") for u in ev.unavailable)

    def test_the_real_eccodes_decoder_reads_the_nearest_point(self) -> None:
        # Runs where the ecCodes library is installed (the forecast loop's runner); skipped elsewhere.
        try:
            decode = weather_sources.eccodes_decoder()
        except DecoderUnavailable:
            pytest.skip("ecCodes library not installed")
        import eccodes  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
        n = eccodes.codes_get_long(gid, "Ni") * eccodes.codes_get_long(gid, "Nj")
        eccodes.codes_set_values(gid, np.full(n, 285.15))
        message = eccodes.codes_get_message(gid)
        eccodes.codes_release(gid)
        assert decode(message, 30.0, 5.0) == pytest.approx(285.15, abs=1e-3)

    def test_steps_are_capped(self) -> None:
        q = replace(NYC_Q, end=date(2026, 12, 30))
        run = weather_sources.latest_cycle(NOW, weather_sources.ECMWF_PUBLISH_LAG_H, 12)
        assert len(weather_sources.ecmwf_steps(run, q)) <= weather_sources.ECMWF_MAX_FIELDS // 2


# ------------------------------------------------------------------------------------------- block + provider


class TestBlock:
    def test_evidence_block_carries_probabilities_and_attribution(self) -> None:
        ev = WeatherEvidence(
            query=NYC_Q,
            members=[MemberEvidence("NOAA GEFS (NOMADS, 0.5°)", (45.0,) * 20 + (55.0,) * 11, "2026-12-16 06Z")],
        )
        block = render_weather_block(ev, NOW)
        assert block.startswith("## Weather ensemble evidence")
        assert "evidence, not a forecast" in block
        assert "P(event) ≈ 0.36 (11/31 members)" in block
        assert "CC-BY-4.0" in block
        assert "ECMWF" in block
        assert "public domain" in block

    def test_nothing_answered_means_no_block(self) -> None:
        assert render_weather_block(WeatherEvidence(query=NYC_Q, unavailable=["x"]), NOW) == ""

    def test_open_meteo_is_never_a_source(self) -> None:
        for module in (weather, weather_sources):
            source = inspect.getsource(module).lower()
            assert "open-meteo.com" not in source
            assert "api.open-meteo" not in source


class TestProvider:
    async def test_benchmarking_and_non_weather_questions_return_nothing(self) -> None:
        q = make_mock_binary_question()
        q.question_text = "Will it snow in Boston on Christmas Day?"
        assert await weather_sources.weather_provider(is_benchmarking=True)(q) == ""
        q.question_text = "Will the S&P 500 close above 7000 on December 31?"
        q.resolution_criteria = ""
        q.fine_print = ""
        assert await weather_sources.weather_provider()(q) == ""

    async def test_live_question_renders_the_block(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def fake_gather(query: WeatherQuery, http: Any, now: datetime, **_: Any) -> WeatherEvidence:
            return WeatherEvidence(query=query, members=[MemberEvidence("NOAA GEFS", (0.0, 0.3, 0.5, 0.0, 0.2), "r")])

        monkeypatch.setattr(weather_sources, "gather_weather_evidence", fake_gather)
        q = make_mock_binary_question()
        q.question_text = f"Will it snow in Boston on {(datetime.now(UTC) + timedelta(days=3)).strftime('%B %d, %Y')}?"
        q.resolution_criteria = ""
        q.fine_print = ""
        out = await weather_sources.weather_provider()(q)
        assert "## Weather ensemble evidence" in out
        assert "boston" in out

    def test_orchestrator_runs_it_only_when_enabled_and_allowed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        orch = ResearchOrchestrator(default_llm=cast(Any, None), summarizer_llm=cast(Any, None))
        monkeypatch.delenv(weather.WEATHER_ENABLED_ENV, raising=False)
        assert "weather" not in [n for _, n in orch._select_research_providers()]
        monkeypatch.setenv(weather.WEATHER_ENABLED_ENV, "true")
        assert "weather" in [n for _, n in orch._select_research_providers()]
        with research_plan_scope(TIER_PROFILES[Tier.MINIMAL].research):
            assert "weather" in [n for _, n in orch._select_research_providers()]
        with research_plan_scope(TIER_PROFILES[Tier.FLOOR].research):
            assert "weather" not in [n for _, n in orch._select_research_providers()]
