"""Final-QA fix 2: questions past the research semaphore's width keep their research window.

Before, a question's research window ran from intake, so a question queued behind the 6-slot research
semaphore spent its window waiting and lost the gap-fill loop. Two changes: the loop's batch is the
semaphore's width (derived), and the research window starts when the slot is acquired, on terms that are
strictly safer on every deadline (the close and the run deadline still bound the end, the forecast keeps
its granted share, research never ends earlier than before).
"""

from __future__ import annotations

import asyncio
import sys
import time
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from forecasting_tools import GeneralLlm

from metaculus_bot.constants import (
    DEFAULT_MAX_CONCURRENT_RESEARCH,
    PUBLISH_RESERVE_SECONDS,
    RESEARCH_PHASE_BUDGET_SHARE,
)
from metaculus_bot.research import gap_fill_stages
from metaculus_bot.research.agentic_gap_fill import GapFillResult
from metaculus_bot.research.orchestrator import ResearchOrchestrator
from metaculus_bot.time_budget import QuestionTimeBudget, build_question_time_budget
from tests.loop_bash_harness import REPO
from tests.pipeline_test_helpers import make_real_binary_question

sys.path.insert(0, str(REPO / ".github" / "scripts"))

from poll_open_questions import RUN_BATCH_SIZE, plan_mode

SHARE = RESEARCH_PHASE_BUDGET_SHARE


def test_the_loop_batch_is_the_research_semaphores_width() -> None:
    assert RUN_BATCH_SIZE == DEFAULT_MAX_CONCURRENT_RESEARCH


def test_ten_open_questions_split_into_a_semaphore_wide_batch_and_the_rest_deferred() -> None:
    now = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)
    posts = [
        {
            "id": 100 + i,
            "question": {
                "id": 1000 + i,
                "my_forecasts": {"history": []},
                "scheduled_close_time": (now + timedelta(hours=2 + i)).isoformat(),
            },
        }
        for i in range(10)
    ]
    plan = plan_mode(posts, {}, now, set())
    assert plan["next_batch"] == [100 + i for i in range(DEFAULT_MAX_CONCURRENT_RESEARCH)]
    assert plan["deferred_to_next_poll"] == [100 + i for i in range(DEFAULT_MAX_CONCURRENT_RESEARCH, 10)]


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    c = _Clock()
    monkeypatch.setattr("metaculus_bot.time_budget.time.monotonic", c)
    return c


def _budget(clock: _Clock, *, total: float, static: float, hard: float | None) -> QuestionTimeBudget:
    return QuestionTimeBudget(
        total_s=total, started_at=clock.t, close_time=None, close_limited=False, hard_limit_s=hard, static_s=static
    )


class TestRebaseIsStrictlySafer:
    def test_a_roomy_question_gets_its_full_research_window_after_waiting(self, clock: _Clock) -> None:
        b = _budget(clock, total=3510, static=3510, hard=None)
        clock.t += 1200  # queued behind the semaphore
        b.begin_research()
        assert b.research_phase_deadline_s() == pytest.approx(3510 * SHARE)
        assert b.remaining_s() == pytest.approx(3510)

    def test_the_close_still_bounds_the_end(self, clock: _Clock) -> None:
        b = _budget(clock, total=3510, static=3510, hard=4000)
        clock.t += 1200
        b.begin_research()
        assert b.remaining_s() == pytest.approx(4000 - 1200), "the end never passes the hard limit"
        # The forecast keeps its granted share: research ends no later than end - (1 - share) * total.
        research_end = 1200 + b.research_phase_deadline_s()
        assert 4000 - research_end >= (1 - SHARE) * 3510 - 1e-6

    def test_a_close_limited_budget_is_never_extended(self, clock: _Clock) -> None:
        b = _budget(clock, total=2000, static=3510, hard=2000)
        clock.t += 600
        b.begin_research()
        assert b.remaining_s() == pytest.approx(2000 - 600)
        assert b.research_phase_deadline_s() == pytest.approx(2000 * SHARE - 600)

    @pytest.mark.parametrize("wait", [0.0, 10.0, 600.0, 1500.0, 1800.0, 3000.0])
    @pytest.mark.parametrize("hard", [None, 1000.0, 3000.0, 3600.0, 5000.0, 9000.0])
    def test_never_less_research_or_forecast_than_before_and_never_past_the_hard_limit(
        self, clock: _Clock, wait: float, hard: float | None
    ) -> None:
        static = 3510.0
        total = static if hard is None else min(static, hard)
        old_research_end = total * SHARE
        b = _budget(clock, total=total, static=static, hard=hard)
        clock.t += wait
        b.begin_research()
        end = wait + b.remaining_s()
        research_end = wait + b.research_phase_deadline_s() if b.research_phase_deadline_s() > 0 else None
        assert end >= total - 1e-6
        if hard is not None:
            assert end <= hard + 1e-6
        if research_end is not None:
            assert research_end >= old_research_end - 1e-6
            assert end - research_end >= (1 - SHARE) * total - 1e-6
        assert b.total_s == total, "total_s (and so fast_path) stays as granted at intake"

    def test_the_first_call_wins(self, clock: _Clock) -> None:
        b = _budget(clock, total=100, static=100, hard=None)
        clock.t += 50
        b.begin_research()
        first = b.remaining_s()
        clock.t += 10
        b.begin_research()
        assert b.remaining_s() == pytest.approx(first - 10)

    def test_a_non_publishing_budget_is_unchanged(self, clock: _Clock) -> None:
        q = make_real_binary_question(1)
        b = build_question_time_budget(q, close_aware=False, static_deadline_s=100.0)
        clock.t += 40
        b.begin_research()
        assert b.remaining_s() == pytest.approx(60)

    def test_the_built_budget_carries_the_close_as_its_hard_limit(self, clock: _Clock, monkeypatch) -> None:
        monkeypatch.delenv("RUN_DEADLINE_EPOCH", raising=False)
        now = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)
        q = make_real_binary_question(1, close_time=now + timedelta(seconds=5000))
        b = build_question_time_budget(q, close_aware=True, static_deadline_s=3510.0, now=now)
        assert b.hard_limit_s == pytest.approx(5000 - PUBLISH_RESERVE_SECONDS)
        assert b.static_s == 3510.0

    def test_the_run_deadline_is_a_hard_limit_too(self, clock: _Clock, monkeypatch) -> None:
        now = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)
        monkeypatch.setenv("RUN_DEADLINE_EPOCH", str(now.timestamp() + 2000))
        q = make_real_binary_question(1, close_time=now + timedelta(days=3))
        b = build_question_time_budget(q, close_aware=True, static_deadline_s=3510.0, now=now)
        assert b.hard_limit_s == pytest.approx(2000 - PUBLISH_RESERVE_SECONDS)


@pytest.mark.asyncio
async def test_ten_concurrent_questions_the_seventh_to_tenth_still_get_the_gap_fill_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One run of 10 questions behind the 6-slot semaphore (a group post, or any batch over the width)."""
    monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
    monkeypatch.delenv("RUN_DEADLINE_EPOCH", raising=False)
    monkeypatch.setattr(gap_fill_stages, "GAP_FILL_V2_RESEARCH_MARGIN_S", 0.2)
    monkeypatch.setattr("metaculus_bot.time_budget.TIME_BUDGET_FAST_PATH_THRESHOLD", 0.5)  # a 2 s budget is "full"
    llm = GeneralLlm(model="test/model", temperature=0.0)
    orch = ResearchOrchestrator(
        default_llm=llm, summarizer_llm=llm, max_concurrent_research=DEFAULT_MAX_CONCURRENT_RESEARCH
    )
    provider_s = 0.6
    static_s = 2.0  # research window 1.0 s; a question that waited one provider phase had 0.4 s left before

    async def provider(*_a: Any, **_k: Any) -> str:
        await asyncio.sleep(provider_s)
        return "First-pass research"

    gap_filled: list[int] = []

    async def gap_fill(question: Any, *_a: Any, **_k: Any) -> GapFillResult:
        gap_filled.append(question.id_of_question)
        return GapFillResult("## Agentic Research Findings\n\nEvidence")

    close = datetime.now(UTC) + timedelta(days=1)
    questions = [make_real_binary_question(2000 + i, close_time=close) for i in range(10)]
    started = time.monotonic()
    budgets = [build_question_time_budget(q, close_aware=True, static_deadline_s=static_s) for q in questions]
    with (
        patch.object(orch, "_select_research_providers", return_value=[(provider, "native_search")]),
        patch("metaculus_bot.research.agentic_gap_fill.run_gap_fill_v2", new=AsyncMock(side_effect=gap_fill)),
    ):
        await asyncio.gather(*(orch.run_research(q, b) for q, b in zip(questions, budgets, strict=True)))
    assert time.monotonic() - started >= 2 * provider_s, "the last four really waited for a slot"
    assert sorted(gap_filled) == [q.id_of_question for q in questions], "every question got the gap-fill loop"
