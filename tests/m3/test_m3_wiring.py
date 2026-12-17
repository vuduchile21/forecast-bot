"""M3 wired into ``_prepare_forecast_tasks`` (03c B3, C7): concurrent with research, never blocking."""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from metaculus_bot import forecaster as forecaster_module
from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.cost_governor import static_plan
from metaculus_bot.final_validation import _NUMERIC_CHECKS
from metaculus_bot.tier_profiles import Tier
from tests.pipeline_test_helpers import make_e2e_bot, make_real_binary_question

LLM_REPLY = '{"primary_threshold": {"comparator": ">=", "value": 4.5, "unit": "%"}}'


def _question() -> Any:
    q = make_real_binary_question(qid=4242)
    q.resolution_criteria = "Resolves YES if the US unemployment rate is at or above 4.5% on December 31, 2026."
    return q


async def _prepare(bot: Any, q: Any, plan: Any = None) -> str:
    setattr(bot, "run_research_with_loop", AsyncMock(return_value=("RAW RESEARCH", None)))  # noqa: B010
    research, tasks, _context = await bot._prepare_forecast_tasks(q, bot._build_time_budget(q), plan=plan)
    for task in tasks:
        task.close()
    return research


class TestM3Wiring:
    async def test_enabled_prepends_the_checklist_and_registers_the_numeric_check(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("M3_CHECKER_ENABLED", "true")
        bot = make_e2e_bot(AggregationStrategy.MEAN, n_forecasters=2)
        llm = AsyncMock(return_value=LLM_REPLY)
        with patch.object(forecaster_module, "_m3_llm_call", llm):
            research = await _prepare(bot, _question())
        assert research.startswith("RESOLUTION CHECKLIST")
        assert research.endswith("RAW RESEARCH")
        assert "outcome >= 4.5" in research, "the comparator is spelled out for the forecasters"
        llm.assert_awaited_once()
        assert bot._m3_specs[4242].primary_threshold is not None
        assert 4242 in _NUMERIC_CHECKS

    async def test_governor_hard_stop_keeps_the_deterministic_half_only(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("M3_CHECKER_ENABLED", "true")
        bot = make_e2e_bot(AggregationStrategy.MEAN, n_forecasters=2)
        plan = dataclasses.replace(static_plan(Tier.LEAN, "test"), m3_llm_allowed=False)
        llm = AsyncMock(return_value=LLM_REPLY)
        with patch.object(forecaster_module, "_m3_llm_call", llm):
            research = await _prepare(bot, _question(), plan=plan)
        llm.assert_not_awaited()
        assert bot._m3_specs[4242].llm_status == "skipped_budget"
        assert "RESOLUTION CHECKLIST" in research

    async def test_a_failing_llm_never_blocks_the_forecast(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("M3_CHECKER_ENABLED", "true")
        bot = make_e2e_bot(AggregationStrategy.MEAN, n_forecasters=2)
        with patch.object(forecaster_module, "_m3_llm_call", AsyncMock(side_effect=ConnectionError("down"))):
            research = await _prepare(bot, _question())
        assert bot._m3_specs[4242].llm_status.startswith("llm_error")
        assert research.endswith("RAW RESEARCH")

    async def test_m3_runs_concurrently_with_research(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("M3_CHECKER_ENABLED", "true")
        bot = make_e2e_bot(AggregationStrategy.MEAN, n_forecasters=2)
        order: list[str] = []

        async def slow_research(*_a: Any, **_k: Any) -> tuple[str, None]:
            order.append("research_start")
            await asyncio.sleep(0.05)
            order.append("research_end")
            return "RAW RESEARCH", None

        async def llm(*_a: Any) -> str:
            order.append("m3_llm")
            return LLM_REPLY

        monkeypatch.setattr(bot, "run_research_with_loop", slow_research)
        q = _question()
        with patch.object(forecaster_module, "_m3_llm_call", llm):
            _r, tasks, _c = await bot._prepare_forecast_tasks(q, bot._build_time_budget(q))
        for task in tasks:
            task.close()
        assert order.index("m3_llm") < order.index("research_end")

    async def test_disabled_changes_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("M3_CHECKER_ENABLED", raising=False)
        bot = make_e2e_bot(AggregationStrategy.MEAN, n_forecasters=2)
        assert await _prepare(bot, _question()) == "RAW RESEARCH"
        assert bot._m3_specs == {}
