"""M2 end to end with mocked fetches (03b, chair decision 6): classify -> fetch -> model -> route -> publish.

Each test drives ``TemplateForecaster._run_individual_question`` with the real publish hardening, the
real final validator and a fake ``requests.post``, so what is asserted is the payload Metaculus would
receive. Series data comes from an injected ``HttpClient``; no test touches the network.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests
from forecasting_tools import BinaryQuestion, NumericQuestion, ReasonedPrediction
from forecasting_tools.data_models.questions import DiscreteQuestion
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from metaculus_bot import publish_hardening
from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.numeric.grid_distribution import distribution_from_grid_cdf
from metaculus_bot.numeric.pmf_cdf import validate_grid_cdf
from metaculus_bot.quant import registry
from metaculus_bot.quant.core import binary_threshold_prob, fit_change_distribution
from metaculus_bot.quant.forecaster import QuantForecaster
from metaculus_bot.quant.routing import QuantMode
from tests.pipeline_test_helpers import make_e2e_bot

# Chair decision 17 (QA2 bug 3): the quant clock is PINNED to 12:00 UTC yesterday, so every run sees the
# same time of day (the last daily candle 12 h old). It used to be "an hour ago", which made the override
# tests pass only between 00:00 and 03:00 UTC. Only the question's close time follows the real clock,
# because the publish gate compares it to the wall clock.
REAL_NOW = datetime.now(UTC)
NOW = REAL_NOW.replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=1)


def _day(d: datetime) -> str:
    return f"{d:%B} {d.day}, {d.year}"


TARGET_DAY = NOW + timedelta(days=9)
SF = (37.7749, -122.4194)


# ----------------------------------------------------------------------------------- fake data


def _btc_closes(n: int = 1100, seed: int = 4) -> dict[int, float]:
    rng = np.random.default_rng(seed)
    today = NOW.replace(hour=0)
    steps = 0.03 * rng.standard_t(4, size=n)
    level = 95_000.0 * np.exp(np.cumsum(steps) - np.sum(steps))  # ends at 95,000
    return {int((today - timedelta(days=n - 1 - i)).timestamp()): float(level[i]) for i in range(n)}


def _quake_times(seed: int = 9) -> list[datetime]:
    rng = np.random.default_rng(seed)
    out: list[datetime] = []
    start = NOW - timedelta(days=365)
    for day in range(365):
        n = rng.negative_binomial(1.2, 1.2 / (1.2 + 0.6))  # mean 0.6/day, overdispersed
        out += [start + timedelta(days=day, hours=float(h)) for h in rng.uniform(0, 24, n)]
    return out


class FakeHttp:
    """Routes the registry's GETs to synthetic payloads in each source's documented shape."""

    def __init__(self) -> None:
        self.btc = _btc_closes()
        self.quakes = _quake_times()
        self.calls: list[str] = []

    def get_bytes(self, url: str, params: Mapping[str, str] | None = None) -> bytes:
        self.calls.append(url)
        p = dict(params or {})
        if "coinbase.com" in url:
            start = datetime.fromisoformat(p["start"].replace("Z", "+00:00")).timestamp()
            end = datetime.fromisoformat(p["end"].replace("Z", "+00:00")).timestamp()
            rows = [[t, c * 0.99, c * 1.01, c, c, 1.0] for t, c in self.btc.items() if start <= t < end]
            return json.dumps(sorted(rows, reverse=True)).encode()
        if url == registry.NOMINATIM:
            return json.dumps([{"lat": str(SF[0]), "lon": str(SF[1])}]).encode()
        if url == registry.USGS_COUNT:
            return json.dumps({"count": 2}).encode()
        if url == registry.USGS_QUERY:
            start = datetime.fromisoformat(p["starttime"].replace("Z", "+00:00"))
            end = datetime.fromisoformat(p["endtime"].replace("Z", "+00:00"))
            lines = ["time,latitude,longitude,depth,mag"] + [
                f"{t:%Y-%m-%dT%H:%M:%S.000Z},{SF[0]},{SF[1]},5,2.3" for t in self.quakes if start <= t <= end
            ]
            return "\n".join(lines).encode()
        raise AssertionError(f"unexpected fetch {url}")


# ------------------------------------------------------------------------------- bot + publish


class FakePost:
    def __init__(self) -> None:
        self.forecasts: list[Any] = []
        self.comments: list[Any] = []

    def __call__(self, url: str, *args: Any, json: Any = None, **kwargs: Any) -> Any:
        (self.forecasts if url.endswith("/questions/forecast/") else self.comments).append(json)
        response = MagicMock()
        response.raise_for_status.return_value = None
        return response


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakePost:
    # apply_publish_hardening installs its timeout layer on requests.post permanently; record the original
    # first so teardown restores it (otherwise later CLI e2e tests in the same worker inherit the layer).
    monkeypatch.setattr(requests, "post", requests.post)
    for name in publish_hardening._PATCHED_METHODS:
        monkeypatch.setattr(MetaculusClient, name, MetaculusClient.__dict__[name])
    # setattr (not delattr): teardown must also undo the sentinel apply_publish_hardening sets below,
    # or later tests in the worker see 'applied' over the restored, unhardened methods.
    monkeypatch.setattr(MetaculusClient, publish_hardening._SENTINEL, False, raising=False)
    for report_type in publish_hardening._PATCHED_REPORT_TYPES:
        raw = report_type.__dict__[publish_hardening._PUBLISH_METHOD]
        monkeypatch.setattr(report_type, publish_hardening._PUBLISH_METHOD, getattr(raw, "__wrapped__", raw))
    monkeypatch.setattr(MetaculusClient, "_sleep_between_requests", lambda self: None)
    monkeypatch.setenv("FORECAST_EXPLANATIONS_DIR", str(tmp_path / "explanations"))
    monkeypatch.setenv("FORECAST_CACHE_DIR", str(tmp_path / "cache"))
    publish_hardening.apply_publish_hardening()
    fake = FakePost()
    monkeypatch.setattr(requests, "post", fake)
    return fake


def _bot(modes: dict[str, QuantMode], http: FakeHttp, llm_value: Any = None) -> Any:
    """A publishing bot with the quant forecaster wired in. Returned as Any: tests read ``llm_calls``."""
    quant = QuantForecaster(http, class_modes=modes, clock=lambda: NOW)
    bot = make_e2e_bot(
        AggregationStrategy.CONDITIONAL_STACKING,
        n_forecasters=2,
        min_forecasters_to_publish=1,
        publish_reports_to_metaculus=True,
        is_benchmarking=False,
        quant_forecaster=quant,
        metaculus_client=MetaculusClient(token="t"),
    )
    calls: list[str] = []
    setattr(bot, "llm_calls", calls)  # noqa: B010  # what the LLM path was asked to do, for assertions

    async def research(*_a: Any, **_k: Any) -> tuple[str, None]:
        calls.append("research")
        return "research bundle", None

    async def member(_q: Any, _research: str, llm: Any, *_a: Any, **_k: Any) -> ReasonedPrediction:
        calls.append(llm.model)
        if llm_value is None:
            raise AssertionError("no LLM call expected on the quant-only path")
        return ReasonedPrediction(prediction_value=llm_value, reasoning=f"Model: {llm.model}\n\nllm")

    setattr(bot, "run_research_with_loop", research)  # noqa: B010
    setattr(bot, "_make_prediction", member)  # noqa: B010
    return bot


def _common(qid: int, title: str, criteria: str = "") -> dict[str, Any]:
    return {
        "question_text": title,
        "id_of_question": qid,
        "id_of_post": qid + 100_000,
        "page_url": f"https://www.metaculus.com/questions/{qid}/",
        "resolution_criteria": criteria,
        "fine_print": "",
        "background_info": "",
        "open_time": NOW - timedelta(hours=1),
        "close_time": REAL_NOW + timedelta(hours=4),
        "scheduled_resolution_time": TARGET_DAY + timedelta(days=2),
        "api_json": {"question": {"my_forecasts": {"latest": None}}},
    }


def _btc_binary(qid: int = 7001, criteria: str = "") -> BinaryQuestion:
    title = f"Will Bitcoin's daily close on Coinbase be above $100,000 on {_day(TARGET_DAY)}?"
    return BinaryQuestion(**_common(qid, title, criteria))


# ---------------------------------------------------------------------------------------- tests


async def test_btc_threshold_binary_override_posts_the_quant_probability(wire: FakePost) -> None:
    http = FakeHttp()
    bot = _bot({"cb": QuantMode.OVERRIDE}, http)
    report = await bot._run_individual_question(_btc_binary())

    assert bot.llm_calls == [], "quant-only: no research, no ensemble"
    (payload,) = wire.forecasts
    posted = payload[0]["probability_yes"]
    assert 0.02 <= posted <= 0.98
    # recompute independently from the same candles: closed daily candles, log RW, strict >, tick 0.01
    closes = np.array([v for _, v in sorted(http.btc.items())])
    last_close_time = datetime.fromtimestamp(max(http.btc) + 86400, tz=UTC)
    target = datetime(TARGET_DAY.year, TARGET_DAY.month, TARGET_DAY.day, tzinfo=UTC) + timedelta(days=1)
    closed = closes if last_close_time <= NOW else closes[:-1]
    h = (target - (last_close_time if last_close_time <= NOW else last_close_time - timedelta(days=1))) / timedelta(
        days=1
    )
    dist = fit_change_distribution(closed, h, transform="log")
    assert posted == pytest.approx(binary_threshold_prob(dist, 100_000, direction="above", inclusive=False, tick=0.01))
    (comment,) = wire.comments
    assert comment["is_private"] is True
    assert "Model: quant/price_rw" in comment["text"]
    assert "No LLM" in comment["text"] or "no LLM ensemble" in comment["text"]
    assert report.prediction == posted


async def test_numeric_cdf_override_is_server_legal(wire: FakePost) -> None:
    title = f"What will the closing price of BTC-USD on Coinbase be on {_day(TARGET_DAY)}?"
    q = NumericQuestion(
        **_common(7002, title),
        lower_bound=50_000.0,
        upper_bound=150_000.0,
        open_lower_bound=True,
        open_upper_bound=True,
        cdf_size=201,
    )
    bot = _bot({"price_rw": QuantMode.OVERRIDE}, FakeHttp())
    await bot._run_individual_question(q)
    assert bot.llm_calls == []
    cdf = wire.forecasts[0][0]["continuous_cdf"]
    assert len(cdf) == 201
    validate_grid_cdf(cdf, cdf_size=201, open_lower=True, open_upper=True)
    # centred on the last value with no drift: the median sits near 95,000 on the linear grid
    grid = np.linspace(50_000, 150_000, 201)
    median = float(np.interp(0.5, np.asarray(cdf), grid))
    assert 85_000 < median < 105_000


async def test_negative_binomial_count_on_a_discrete_question(wire: FakePost) -> None:
    d1, d2 = NOW - timedelta(days=1), TARGET_DAY
    title = (
        "How many earthquakes of magnitude 2.0 or greater will USGS record within 100 km of San Francisco "
        f"between {_day(d1)} and {_day(d2)}?"
    )
    q = DiscreteQuestion(
        **_common(7003, title),
        lower_bound=-0.5,
        upper_bound=40.5,
        open_lower_bound=False,
        open_upper_bound=True,
        cdf_size=42,
    )
    http = FakeHttp()
    bot = _bot({"count_nb": QuantMode.OVERRIDE}, http)
    await bot._run_individual_question(q)
    assert bot.llm_calls == []
    assert registry.NOMINATIM in http.calls
    assert registry.USGS_COUNT in http.calls
    cdf = np.asarray(wire.forecasts[0][0]["continuous_cdf"])
    assert cdf.size == 42
    validate_grid_cdf(cdf, cdf_size=42, open_lower=False, open_upper=True)
    # two events already observed: P(X <= 1) is only the legal floor mass, never real probability
    assert cdf[2] < 0.01
    comment = wire.comments[0]["text"]
    assert "negative binomial" in comment
    assert "+ 2 already observed" in comment


async def test_default_shadow_posts_the_llm_and_caches_the_quant(wire: FakePost, tmp_path: Path) -> None:
    bot = _bot({}, FakeHttp(), llm_value=0.61)  # no modes configured: every class is SHADOW
    await bot._run_individual_question(_btc_binary(7004))
    assert wire.forecasts[0][0]["probability_yes"] == pytest.approx(0.61), "SHADOW never posts the quant value"
    assert await bot.drain_shadow_tasks() == 0  # QA5 N-20: the shadow save lands after the post, in the background
    saved = json.loads((tmp_path / "cache" / "quant_shadow" / "107004.json").read_text())
    assert saved["series_id"] == "cb:BTC-USD"
    assert 0.02 <= saved["forecast"] <= 0.98
    assert "Model: quant" not in wire.comments[0]["text"]


async def test_blend_pools_half_and_half(wire: FakePost) -> None:
    http = FakeHttp()
    quant_only = _bot({"cb": QuantMode.OVERRIDE}, http)
    await quant_only._run_individual_question(_btc_binary(7005))
    p_quant = wire.forecasts[-1][0]["probability_yes"]
    bot = _bot({"cb": QuantMode.BLEND}, http, llm_value=0.70)
    await bot._run_individual_question(_btc_binary(7006))
    assert wire.forecasts[-1][0]["probability_yes"] == pytest.approx(0.5 * p_quant + 0.5 * 0.70)
    assert "## Blend" in wire.comments[-1]["text"]


async def test_an_m3_comparator_conflict_defers_to_the_llm(wire: FakePost) -> None:
    criteria = "Resolves YES if the Coinbase BTC-USD daily close is at least $100,000."  # title says strictly above
    bot = _bot({"cb": QuantMode.OVERRIDE}, FakeHttp(), llm_value=0.42)
    await bot._run_individual_question(_btc_binary(7007, criteria=criteria))
    assert "research" in bot.llm_calls
    assert wire.forecasts[0][0]["probability_yes"] == pytest.approx(0.42)


async def test_a_units_mismatch_defers_to_the_llm(wire: FakePost) -> None:
    title = f"What will the closing price of BTC-USD on Coinbase be on {_day(TARGET_DAY)}, in thousands of USD?"
    q = NumericQuestion(
        **_common(7008, title),
        lower_bound=50.0,
        upper_bound=150.0,
        open_lower_bound=True,
        open_upper_bound=True,
        cdf_size=201,
    )
    llm_cdf = distribution_from_grid_cdf(q, [0.001 + 0.998 * i / 200 for i in range(201)])
    bot = _bot({"cb": QuantMode.OVERRIDE}, FakeHttp(), llm_value=llm_cdf)
    await bot._run_individual_question(q)
    assert "research" in bot.llm_calls, "95,000 against a 50..150 range is a scale error: the LLM answers"
    validate_grid_cdf(wire.forecasts[0][0]["continuous_cdf"], cdf_size=201, open_lower=True, open_upper=True)


async def test_a_fetch_failure_defers_and_still_publishes(wire: FakePost) -> None:
    class DownHttp(FakeHttp):
        def get_bytes(self, url: str, params: Mapping[str, str] | None = None) -> bytes:
            raise registry.SeriesFetchError("host down")

    bot = _bot({"cb": QuantMode.OVERRIDE}, DownHttp(), llm_value=0.33)
    await bot._run_individual_question(_btc_binary(7009))
    assert wire.forecasts[0][0]["probability_yes"] == pytest.approx(0.33)


def test_the_quant_package_never_publishes() -> None:
    """03c C4 single-publisher rule, as the CI grep the seam table asks for."""
    root = Path(__file__).resolve().parents[2] / "metaculus_bot" / "quant"
    pattern = re.compile(r"MetaculusClient|post_\w*prediction|comments/create|publish_report_to_metaculus")
    offenders = [p.name for p in root.glob("*.py") if pattern.search(p.read_text())]
    assert offenders == []


async def test_floor_forecast_publishes_with_its_comment(wire: FakePost) -> None:
    """M1 regression: the never-skip floor must survive comment building and publish (it once tripped the
    comment builder's stacker-outcome assertion, which would have lost the question in production)."""
    bot = _bot({}, FakeHttp(), llm_value=None)

    async def research_down(*_a: Any, **_k: Any) -> tuple[str, None]:
        raise ConnectionError("every research provider down")

    async def floor_down(*_a: Any, **_k: Any) -> ReasonedPrediction:
        raise ConnectionError("402 key limit exceeded")

    setattr(bot, "run_research_with_loop", research_down)  # noqa: B010
    setattr(bot, "_make_prediction", floor_down)  # noqa: B010
    q = BinaryQuestion(**_common(7010, "Will the Fed cut rates at its next meeting?"))
    await bot._run_individual_question(q)
    assert wire.forecasts[0][0]["probability_yes"] == pytest.approx(0.30)
    assert "floor/prior" in wire.comments[0]["text"]
