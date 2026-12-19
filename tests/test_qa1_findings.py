# ruff: noqa: PLC0415, PT018, I001, F401  # QA1 demonstration tests
"""QA1 findings: each test FAILS on tony-bot as built and passes once the matching qa1 patch is applied.

One test (or class) per finding ID in 06_qa1_report.md.
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import requests
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from metaculus_bot.cost_governor import CostGovernor, GovernorConfig
from metaculus_bot.quant import forecaster as quant_forecaster_module
from metaculus_bot.quant.routing import QuantMode
from metaculus_bot.tier_profiles import Tier
from tests.quant.test_quant_e2e import FakeHttp, _bot, _btc_binary
from tests.quant.test_quant_e2e import wire as wire  # fixture re-export
from tests.test_m1_hardening import (
    _FakePost,
    _legal_numeric_cdf,
    _numeric_question,
    hardened_publish as hardened_publish,  # fixture re-export
)

REPO = Path(__file__).resolve().parents[1]


def _load_poll():
    spec = importlib.util.spec_from_file_location(
        "poll_open_questions_qa1", REPO / ".github/scripts/poll_open_questions.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["poll_open_questions_qa1"] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- QA1-03: stale season end -> FULL blowout


def test_qa1_03_a_passed_season_end_does_not_unlock_the_full_tier() -> None:
    """SEASON_END_DATE left at the fall default while the spring season runs: the calendar reads 0 days
    left, the remaining-question estimate collapses to the handful open right now, and the whole balance
    is divided over them, so every question is FULL until the key is drained."""
    now = datetime(2027, 1, 10, 12, tzinfo=UTC)
    gov = CostGovernor(
        GovernorConfig(season_end=date(2027, 1, 6)),
        api_key="k",
        fetcher=lambda _k, _t: {"limit": 250.0, "limit_remaining": 240.0, "usage": 10.0},
        clock=lambda: now,
    )
    gov.refresh_balance()
    gov.known_open_questions = 6
    tier, allowance, _ = gov.choose_tier("binary")
    assert tier is not Tier.FULL, f"stale season end paced ${allowance:.2f}/question"
    assert allowance < 1.0


# ------------------------------------------------- QA1-04: the comment must describe the posted forecast


class TestQa1_04CommentMatchesPostedForecast:
    async def test_floored_forecast_comment_says_so(
        self, hardened_publish: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from forecasting_tools import Percentile
        from forecasting_tools.data_models.numeric_report import NumericReport

        from metaculus_bot.numeric.grid_distribution import distribution_from_grid_cdf

        fake = _FakePost(comment_fails=False, saved_dir=hardened_publish)
        monkeypatch.setattr(requests, "post", fake)
        q = _numeric_question()
        report = NumericReport(
            question=q,
            prediction=distribution_from_grid_cdf(q, _legal_numeric_cdf(q)),
            explanation="# FORECASTS\nmedian 5000\n",
        )
        report.prediction.declared_percentiles[6] = Percentile(percentile=0.5, value=5000.0)  # range 0..20
        comments: list[str] = []
        real = MetaculusClient.post_question_comment

        def spy(self: Any, post_id: int, text: str) -> Any:
            comments.append(text)
            return real(self, post_id, text)

        monkeypatch.setattr(MetaculusClient, "post_question_comment", spy)
        await report.publish_report_to_metaculus(MetaculusClient(token="t"))
        assert comments, "a comment was posted"
        assert "Final validation" in comments[0], (
            "a flat prior was posted under a comment that still describes the LLM's median-5000 forecast"
        )

    async def test_clipped_binary_comment_says_so(
        self, hardened_publish: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.test_m1_hardening import _binary_report

        fake = _FakePost(comment_fails=False, saved_dir=hardened_publish)
        monkeypatch.setattr(requests, "post", fake)
        report = _binary_report(0.5)
        report.prediction = 1.3  # garbage outside [0, 1] reaching the publish seam: "repaired"
        await report.publish_report_to_metaculus(MetaculusClient(token="t"))
        assert "Final validation" in (hardened_publish / "11001_1001.confirmed").read_text()


# -------------------------------------------------------------- QA1-05: SHADOW must never change a post


async def test_qa1_05_shadow_classify_crash_does_not_floor_the_llm_forecast(
    wire: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_view: Any) -> Any:
        raise ValueError("m3 deterministic pass crashed")

    monkeypatch.setattr(quant_forecaster_module, "check_question", boom)
    bot = _bot({}, FakeHttp(), llm_value=0.61)  # every class SHADOW
    await bot._run_individual_question(_btc_binary(7301))
    from metaculus_bot.llm_configs import FLOOR_LUNA_FORECASTER

    assert FLOOR_LUNA_FORECASTER.model not in bot.llm_calls, (
        "a crash in the SHADOW classifier threw away the LLM path and posted the FLOOR forecast"
    )
    assert "research" in bot.llm_calls


async def test_qa1_05_shadow_save_crash_does_not_floor_the_llm_forecast(
    wire: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import metaculus_bot.forecaster as forecaster_module

    def boom(*_a: Any, **_k: Any) -> Any:
        raise TypeError("record not serialisable")

    monkeypatch.setattr(forecaster_module, "save_shadow", boom)
    bot = _bot({}, FakeHttp(), llm_value=0.61)
    await bot._run_individual_question(_btc_binary(7302))
    from metaculus_bot.llm_configs import FLOOR_LUNA_FORECASTER

    assert FLOOR_LUNA_FORECASTER.model not in bot.llm_calls, (
        "a SHADOW save failure discarded the finished LLM forecast and posted the FLOOR forecast instead"
    )


# ------------------------------------------------------------ QA1-06: no paid key may reach a Metaculus run


@pytest.mark.parametrize(
    "var", ["OPENROUTER_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "EXA_API_KEY", "PERSONAL_ANT_KEY"]
)
def test_qa1_06_a_paid_key_in_the_environment_fails_shut(monkeypatch: pytest.MonkeyPatch, var: str) -> None:
    from metaculus_bot import cli

    monkeypatch.setenv(var, "sk-personal")
    assert hasattr(cli, "_assert_no_paid_fallback_keys"), "no guard exists: a .env personal key is silently used"
    with pytest.raises(RuntimeError, match=var):
        cli._assert_no_paid_fallback_keys("tournament")


# ------------------------------------- QA1-08 / QA1-09: poll plan must surface every silent-loss state


def test_qa1_08_unknown_forecast_state_is_surfaced_for_alerting() -> None:
    poll = _load_poll()
    now = datetime(2027, 1, 10, 12, tzinfo=UTC)
    post = {"id": 5, "question": {"scheduled_close_time": (now + timedelta(hours=2)).isoformat()}}  # no my_forecasts
    plan = poll.plan_mode([post], {}, now)
    assert plan["unknown"] == [5]
    assert "unknown_alert" in plan and plan["unknown_alert"] == [5], (
        "a post whose forecast state cannot be read is never forecast and never alerted"
    )


def test_qa1_09_an_unknown_question_closing_soon_alerts_and_is_not_run() -> None:
    """QA5 N-09 replaced the near-close bypass: an unknown state is alerted, never run because the close is near."""
    poll = _load_poll()
    now = datetime(2027, 1, 10, 12, tzinfo=UTC)
    post = {
        "id": 6,
        "question": {
            "id": 60,
            "my_forecasts": {"latest": None},
            "scheduled_close_time": (now + timedelta(minutes=12)).isoformat(),
        },
    }
    states = {"60": {"post": 6, "state": "unknown", "updated": now.timestamp() - 60}}
    plan = poll.plan_mode([post], {}, now, states)  # no reconcile possible: it stays unknown
    assert plan["normal"] == [] and plan["next_batch"] == []
    assert plan["awaiting_visibility"] == [6]


# ------------------------------------------------------------ QA1-12: test_questions only on the test area


def test_qa1_12_test_questions_refuses_a_tournament_question(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from metaculus_bot import cli

    open_tournament_q = SimpleNamespace(tournament_slugs=["spring-futureeval-2027"], page_url="u1", id_of_post=1)
    test_area_q = SimpleNamespace(tournament_slugs=["bot-testing-area"], page_url="u2", id_of_post=2)
    monkeypatch.setenv("TEST_QUESTIONS_OVERRIDE", "u1 u2")
    lookup = {"u1": open_tournament_q, "u2": test_area_q}
    monkeypatch.setattr(cli.METACULUS_CLIENT, "get_question_by_url", lambda url: lookup[url])
    captured: list[Any] = []

    class Bot:
        skip_previously_forecasted_questions = True

        async def forecast_questions(self, qs: list[Any], return_exceptions: bool = True) -> list[Any]:
            captured.extend(qs)
            return []

    import asyncio
    from typing import cast

    from metaculus_bot.forecaster import TemplateForecaster

    # A duck-typed stand-in: _test_questions_source touches only the two members Bot defines.
    forecast = cli._test_questions_source(cast(TemplateForecaster, Bot()))

    async def run() -> list[Any]:
        return await forecast()

    asyncio.run(run())
    assert captured == [test_area_q], (
        "a TEST_QUESTIONS_OVERRIDE URL outside bot-testing-area was forecast and published"
    )
