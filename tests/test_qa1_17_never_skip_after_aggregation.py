"""QA1-17: the never-skip layer after aggregation (06_qa1_report.md, chair decision 5).

Every test drives ``TemplateForecaster._run_individual_question`` with the real publish hardening, the
real final validator and a fake ``requests.post`` (the ``wire`` fixture), and injects one failure at a
stage between the members returning and the prediction POST. What is asserted is what Metaculus would
receive: how many forecast POSTs, which value, and what the comment says.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import requests

import metaculus_bot.forecaster as forecaster_module
from metaculus_bot import publish_hardening
from metaculus_bot.constants import FLOOR_BINARY_PRIOR, PUBLISH_RESERVE_SECONDS
from metaculus_bot.llm_configs import FLOOR_LUNA_FORECASTER
from metaculus_bot.publish_hardening import ForecastStateUnknownError
from tests.quant.test_quant_e2e import FakeHttp, FakePost, _bot, _btc_binary
from tests.quant.test_quant_e2e import wire as wire  # fixture re-export

REPO = Path(__file__).resolve().parents[1]
LLM_VALUE = 0.61


def _fail_first(original: Callable[..., Any], n: int = 1, exc: type[Exception] = ValueError) -> Callable[..., Any]:
    """Raise on the first ``n`` calls, then delegate (sync or async ``original``)."""
    calls = {"n": 0}

    def sync(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] <= n:
            raise exc("injected")
        return original(*args, **kwargs)

    async def coro(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] <= n:
            raise exc("injected")
        return await original(*args, **kwargs)

    return coro if inspect.iscoroutinefunction(original) else sync


def _always_fail(*_a: Any, **_k: Any) -> Any:
    raise ValueError("injected, every call")


def _posted_probabilities(wire: FakePost) -> list[float]:
    return [payload[0]["probability_yes"] for payload in wire.forecasts]


def _comment_texts(wire: FakePost) -> list[str]:
    return [c["text"] for c in wire.comments]


class TestEachStageFallsBackToTheFloor:
    async def test_aggregation_failure_posts_the_floor_once_with_a_comment(self, wire: FakePost, monkeypatch) -> None:
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)
        monkeypatch.setattr(bot, "_aggregate_predictions", _fail_first(bot._aggregate_predictions))
        report = await bot._run_individual_question(_btc_binary(7401))

        assert FLOOR_LUNA_FORECASTER.model in bot.llm_calls, "rung 1 is the luna floor call (chair decision 5)"
        assert len(wire.forecasts) == 1, "exactly one prediction POST"
        assert len(wire.comments) == 1, "and its comment"
        comment = _comment_texts(wire)[0]
        assert "Never-skip fallback" in comment
        assert "aggregation step failed" in comment
        assert "floor:after_aggregation:ValueError" in report.errors
        assert bot._late_never_skip_used == 1
        assert bot._floor_forecasts_used == 1

    async def test_comment_build_failure_posts_the_floor(self, wire: FakePost, monkeypatch) -> None:
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)
        # the explanation builder's own body raises once (the builder's bug #1 class)
        monkeypatch.setattr(
            forecaster_module, "build_unified_explanation", _fail_first(forecaster_module.build_unified_explanation)
        )
        await bot._run_individual_question(_btc_binary(7402))

        assert FLOOR_LUNA_FORECASTER.model in bot.llm_calls
        assert len(wire.forecasts) == 1
        assert "comment_build step failed" in _comment_texts(wire)[0]

    async def test_final_validation_failure_posts_the_floor(self, wire: FakePost, monkeypatch) -> None:
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)
        monkeypatch.setattr(
            publish_hardening, "validate_and_repair", _fail_first(publish_hardening.validate_and_repair)
        )
        await bot._run_individual_question(_btc_binary(7403))

        assert len(wire.forecasts) == 1, "the failed validation never reached a POST; the floor's did"
        assert "validation step failed" in _comment_texts(wire)[0]
        assert bot._late_never_skip_used == 1

    async def test_save_pending_failure_posts_the_floor(self, wire: FakePost, monkeypatch) -> None:
        # the last step inside the publish seam before the POST: the comment text going to the retry queue
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)
        monkeypatch.setattr(publish_hardening, "save_pending", _fail_first(publish_hardening.save_pending, exc=OSError))
        await bot._run_individual_question(_btc_binary(7404))

        assert len(wire.forecasts) == 1
        assert "validation step failed" in _comment_texts(wire)[0]


class TestSecondRungIsThePrior:
    async def test_a_broken_aggregator_posts_the_prior_with_its_fixed_comment(
        self, wire: FakePost, monkeypatch
    ) -> None:
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)
        monkeypatch.setattr(bot, "_aggregate_predictions", _always_fail)
        report = await bot._run_individual_question(_btc_binary(7411))

        assert _posted_probabilities(wire) == [pytest.approx(FLOOR_BINARY_PRIOR)]
        comment = _comment_texts(wire)[0]
        assert "fixed, uninformed prior" in comment, "the prior's own template, not the broken builder"
        assert "Never-skip fallback" in comment
        assert any("floor_failed:ValueError" in e for e in report.errors)

    async def test_a_broken_comment_builder_still_posts_the_floor(self, wire: FakePost, monkeypatch) -> None:
        # 19-#1: the late floor's comment is its own minimal template, so a comment-writer bug that broke the
        # ensemble's comment cannot break rung 1 the same way and drop the question to the prior.
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)
        monkeypatch.setattr(forecaster_module, "build_unified_explanation", _always_fail)
        await bot._run_individual_question(_btc_binary(7412))

        assert _posted_probabilities(wire) == [pytest.approx(LLM_VALUE)]
        assert len(wire.comments) == 1
        assert "Never-skip fallback" in _comment_texts(wire)[0]

    async def test_the_late_floor_reads_the_members_research(self, wire: FakePost, monkeypatch) -> None:
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)
        seen: list[str] = []
        original = bot._make_prediction

        async def spy(question: Any, research: str, llm: Any) -> Any:
            seen.append(research)
            return await original(question, research, llm)

        monkeypatch.setattr(bot, "_make_prediction", spy)
        monkeypatch.setattr(bot, "_aggregate_predictions", _fail_first(bot._aggregate_predictions))
        await bot._run_individual_question(_btc_binary(7414))
        assert len(seen) >= 2, "the members, then the late floor's one call"
        assert seen[-1], "the floor got research, not an empty bundle"
        assert seen[-1] == seen[0], "the floor got the members' research"
        assert bot._late_research == {}, "nothing kept after the question"

    async def test_prior_disabled_reraises_the_original_failure(self, wire: FakePost, monkeypatch, caplog) -> None:
        monkeypatch.setenv("FLOOR_POST_PRIOR", "false")
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)
        monkeypatch.setattr(bot, "_aggregate_predictions", _always_fail)
        with caplog.at_level("ERROR"), pytest.raises(ValueError, match="every call"):
            await bot._run_individual_question(_btc_binary(7413))
        assert wire.forecasts == []
        # Final-QA minor: the marker (and so the loop's alert) says nothing was posted, not "prior".
        late = [r.getMessage() for r in caplog.records if r.getMessage().startswith("NEVER_SKIP_LATE")]
        assert late
        assert late[-1].endswith("action=prior_disabled")
        assert not any(m.endswith("action=prior") for m in late)


class TestNeverDoublePosts:
    async def test_a_failed_prediction_post_is_not_followed_by_a_floor_post(self, wire: FakePost, monkeypatch) -> None:
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)
        attempts: list[str] = []

        def forecast_down(url: str, *_a: Any, **_k: Any) -> Any:
            attempts.append(url)
            raise requests.ConnectionError("forecast endpoint down")

        monkeypatch.setattr(requests, "post", forecast_down)
        # QA5 N-02: the state cannot be read back here, so the hardening posts nothing more after the first try.
        with pytest.raises(ForecastStateUnknownError):
            await bot._run_individual_question(_btc_binary(7421))
        assert FLOOR_LUNA_FORECASTER.model not in bot.llm_calls, "no floor after a POST was attempted"
        assert all(u.endswith("/questions/forecast/") for u in attempts)
        assert len(attempts) == 1, "one POST; no blind retry"
        assert bot._late_never_skip_used == 0

    async def test_a_failure_after_the_post_landed_is_not_reposted(self, wire: FakePost, monkeypatch) -> None:
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)
        monkeypatch.setattr(publish_hardening, "_finish_publish", _always_fail)
        with pytest.raises(ValueError, match="every call"):
            await bot._run_individual_question(_btc_binary(7422))
        assert _posted_probabilities(wire) == [pytest.approx(LLM_VALUE)], "the ensemble's one POST, nothing more"
        assert FLOOR_LUNA_FORECASTER.model not in bot.llm_calls

    async def test_a_floor_whose_own_post_fails_does_not_fall_to_a_prior_post(
        self, wire: FakePost, monkeypatch
    ) -> None:
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)
        monkeypatch.setattr(bot, "_aggregate_predictions", _fail_first(bot._aggregate_predictions))
        seen: list[str] = []

        def forecast_down(url: str, *_a: Any, **_k: Any) -> Any:
            seen.append(url)
            raise requests.ConnectionError("forecast endpoint down")

        monkeypatch.setattr(requests, "post", forecast_down)
        with pytest.raises(ForecastStateUnknownError):
            await bot._run_individual_question(_btc_binary(7423))
        assert len(seen) == 1, "the floor's one POST only; no retry, no prior POST after it"


class TestDeadlines:
    async def test_run_deadline_too_thin_for_the_floor_call_goes_straight_to_the_prior(
        self, wire: FakePost, monkeypatch
    ) -> None:
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)

        def fail_and_shrink(*_a: Any, **_k: Any) -> Any:
            # the run deadline arrives while the ensemble is being combined: 40 s left after the POST reserve, under
            # FLOOR_MIN_S (45 s) but enough that the floor's own call window (remaining - 30 s) would still open
            monkeypatch.setenv("RUN_DEADLINE_EPOCH", str(time.time() + PUBLISH_RESERVE_SECONDS + 40))
            raise ValueError("injected")

        monkeypatch.setattr(bot, "_aggregate_predictions", fail_and_shrink)
        await bot._run_individual_question(_btc_binary(7431))
        assert FLOOR_LUNA_FORECASTER.model not in bot.llm_calls, "no LLM call inside FLOOR_MIN_S"
        assert _posted_probabilities(wire) == [pytest.approx(FLOOR_BINARY_PRIOR)]

    async def test_run_deadline_passed_posts_nothing(self, wire: FakePost, monkeypatch) -> None:
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)

        def fail_and_expire(*_a: Any, **_k: Any) -> Any:
            monkeypatch.setenv("RUN_DEADLINE_EPOCH", str(time.time() - 5))
            raise ValueError("injected")

        monkeypatch.setattr(bot, "_aggregate_predictions", fail_and_expire)
        with pytest.raises(ValueError, match="injected"):
            await bot._run_individual_question(_btc_binary(7432))
        assert wire.forecasts == []
        assert bot._late_never_skip_used == 0


class TestScope:
    async def test_a_failure_before_the_members_returned_is_left_to_its_own_net(
        self, wire: FakePost, monkeypatch
    ) -> None:
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)

        async def forfeit(_q: Any) -> Any:
            raise RuntimeError("no viable time budget")  # the deliberate forfeit below FLOOR_MIN_S

        monkeypatch.setattr(bot, "_research_and_make_predictions_never_skip", forfeit)
        with pytest.raises(Exception, match="no viable time budget"):  # ft wraps it in a group
            await bot._run_individual_question(_btc_binary(7441))
        assert wire.forecasts == []

    async def test_not_publishing_reraises(self, wire: FakePost, monkeypatch) -> None:
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)
        bot.publish_reports_to_metaculus = False
        monkeypatch.setattr(bot, "_aggregate_predictions", _always_fail)
        with pytest.raises(ValueError, match="every call"):
            await bot._run_individual_question(_btc_binary(7442))

    async def test_clean_run_is_untouched(self, wire: FakePost) -> None:
        bot = _bot({}, FakeHttp(), llm_value=LLM_VALUE)
        await bot._run_individual_question(_btc_binary(7443))
        assert _posted_probabilities(wire) == [pytest.approx(LLM_VALUE)]
        assert "Never-skip fallback" not in _comment_texts(wire)[0]
        assert bot._late_never_skip_used == 0


def test_the_marker_passes_the_safe_log_filter_and_the_loop_alerts_on_it() -> None:
    spec = importlib.util.spec_from_file_location("safe_log_filter_q17", REPO / ".github/scripts/safe_log_filter.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["safe_log_filter_q17"] = module
    spec.loader.exec_module(module)
    line = "2027-01-10 12:00:00,000 - metaculus_bot.forecaster - ERROR - NEVER_SKIP_LATE: post=107401 question=7401 stage=aggregation error=ValueError action=prior_disabled"
    assert list(module.safe_lines([line])) == [line.split(" - ERROR - ", 1)[1]]
    assert list(module.safe_lines([line + " p=0.61"])) == [], "nothing may ride along"
    # QA7 n1: action=floor names a question that may have got the public prior, so it stays private.
    assert list(module.safe_lines([line.replace("action=prior_disabled", "action=floor")])) == []
    workflow = (REPO / ".github/workflows/forecast-loop.yml").read_text()
    # Final-QA fix 1: the loop alerts through the run-log scanner, one issue per condition.
    assert "loop_alerts.py scan-run" in workflow
