"""QA1-14: the question closing soonest is forecast first, and neither the per-run cap nor the run deadline
can starve it (06_qa1_report.md).

Two layers. The loop's poll plan (``.github/scripts/poll_open_questions.py``) hands one bot run at most
``RUN_BATCH_SIZE`` posts in close order and marks only those attempted. Inside a run the bot sorts its
questions tightest-close-first before the 50-question cap, so the cap only ever drops the latest closers.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.test_max_questions_cap import _bot, _capture_forwarded, _supported_question

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / ".github" / "scripts"))

from poll_open_questions import (  # noqa: E402
    RUN_BATCH_SIZE,
    cmd_mark_attempted,
    next_batch,
    plan_mode,
)

NOW = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)


def _post(pid: int, close: datetime | None, forecast: bool = False) -> dict[str, Any]:
    q: dict[str, Any] = {"id": pid * 10, "my_forecasts": {"history": [1] if forecast else []}}
    if close is not None:
        q["scheduled_close_time"] = close.isoformat()
    return {"id": pid, "question": q}


def _many_open(n: int, seed: int = 3) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    return [_post(1000 + i, NOW + timedelta(hours=float(rng.uniform(2, 240)))) for i in range(n)]


class TestPollPlan:
    def test_the_soonest_closer_leads_the_batch_whatever_its_post_id(self) -> None:
        posts = _many_open(60)
        posts.append(_post(9, NOW + timedelta(minutes=50)))  # a low id, so the old pid sort put it first anyway
        posts.append(_post(99_999, NOW + timedelta(minutes=40)))  # the highest id: last under the old sort
        plan = plan_mode(posts, {}, NOW)
        assert plan["next_batch"][:2] == [99_999, 9]
        assert len(plan["next_batch"]) == RUN_BATCH_SIZE
        assert len(plan["deferred_to_next_poll"]) == 62 - RUN_BATCH_SIZE

    def test_the_batch_is_the_soonest_closers_in_order(self) -> None:
        posts = _many_open(80, seed=11)
        plan = plan_mode(posts, {}, NOW)
        closes = {p["id"]: p["question"]["scheduled_close_time"] for p in posts}
        ordered = sorted(closes, key=lambda pid: (closes[pid], pid))
        assert plan["next_batch"] == ordered[:RUN_BATCH_SIZE]
        assert plan["run_order"] == ordered
        assert plan["normal"] == sorted(closes), "the existing lists keep their id order (a data contract)"

    def test_a_post_with_no_close_time_runs_last(self) -> None:
        plan = plan_mode([_post(1, None), _post(2, NOW + timedelta(days=30))], {}, NOW)
        assert plan["run_order"] == [2, 1]

    def test_a_safe_mode_post_closing_soonest_gets_its_own_run_first(self) -> None:
        posts = [
            _post(1, NOW + timedelta(hours=5)),
            _post(2, NOW + timedelta(hours=1)),
            _post(3, NOW + timedelta(hours=9)),
        ]
        plan = plan_mode(posts, {"2": 2}, NOW)  # post 2 failed twice: safe mode
        assert plan["next_batch"] == [2]
        assert plan["next_batch_safe"] == 1
        assert plan["deferred_to_next_poll"] == [1, 3]

    def test_a_batch_never_mixes_modes(self) -> None:
        posts = [_post(i, NOW + timedelta(hours=i)) for i in range(1, 7)]
        plan = plan_mode(posts, {"3": 2}, NOW)
        assert plan["next_batch"] == [1, 2]
        assert plan["next_batch_safe"] == 0

    def test_empty(self) -> None:
        assert next_batch([], [], {}) == {
            "run_order": [],
            "next_batch": [],
            "next_batch_safe": 0,
            "deferred_to_next_poll": [],
            "next_close": None,
        }

    def test_qa5_n08_the_plan_carries_the_batch_close_for_the_cross_mode_queue(self) -> None:
        posts = [_post(1, NOW + timedelta(hours=5)), _post(2, NOW + timedelta(hours=1))]
        plan = plan_mode(posts, {}, NOW)
        assert plan["next_batch"][0] == 2
        assert datetime.fromisoformat(plan["next_close"]) == NOW + timedelta(hours=1)

    def test_only_the_batch_is_marked_attempted(self, tmp_path: Path) -> None:
        """The loop passes ``next_batch`` to run_bot, which marks exactly those ids; a deferred post keeps a clean ledger."""
        plan = plan_mode(_many_open(30), {}, NOW)
        ledger = tmp_path / "ledger.json"

        args = argparse.Namespace(ledger=str(ledger), ids=",".join(map(str, plan["next_batch"])))
        cmd_mark_attempted(args)
        marked = json.loads(ledger.read_text())
        assert set(map(int, marked)) == set(plan["next_batch"])
        assert not set(map(int, marked)) & set(plan["deferred_to_next_poll"])
        workflow = (REPO / ".github/workflows/forecast-loop.yml").read_text()
        assert 'run_bot "$chosen" "$chosen_batch" "$chosen_safe"' in workflow  # final-QA fix 5: one mode per poll
        assert ".modes[$m].normal | map(tostring)" not in workflow, "the whole normal list is no longer one run"


def test_simulated_loop_never_starves_a_near_closing_post() -> None:
    """Fifty posts open at once, a run takes an hour, and a post closing in 75 minutes appears at the second poll.

    Each iteration polls, runs ``next_batch`` (marking those posts forecast) and advances the clock by the
    run time. The late arrival must be in the very next batch, and every post must be forecast before it
    closes.
    """
    posts = {p["id"]: p for p in _many_open(50, seed=5)}
    now = NOW
    forecast_at: dict[int, datetime] = {}
    for iteration in range(20):
        if iteration == 1:
            posts[77] = _post(77, now + timedelta(minutes=75))
        open_posts = [p for p in posts.values() if datetime.fromisoformat(p["question"]["scheduled_close_time"]) > now]
        plan = plan_mode(open_posts, {}, now)
        if iteration == 1:
            assert plan["next_batch"][0] == 77, "the late near-closer jumps the queue at the next poll"
        if not plan["next_batch"]:
            break
        now += timedelta(hours=1)
        for pid in plan["next_batch"]:
            posts[pid]["question"]["my_forecasts"] = {"history": [1]}
            forecast_at[pid] = now
    assert set(forecast_at) == set(posts), "every post was forecast"
    for pid, at in forecast_at.items():
        assert at <= datetime.fromisoformat(posts[pid]["question"]["scheduled_close_time"]), pid


class TestBotRunOrderAndCap:
    @pytest.mark.asyncio
    async def test_with_many_open_the_cap_keeps_the_near_closers_and_runs_them_first(self, monkeypatch) -> None:
        forwarded = _capture_forwarded(monkeypatch)
        bot = _bot(max_questions_per_run=50)
        rng = np.random.default_rng(7)
        far = [_supported_question(closes_in=timedelta(hours=float(rng.uniform(6, 400)))) for _ in range(70)]
        urgent = _supported_question(closes_in=timedelta(minutes=30))
        await bot.forecast_questions([*far, urgent])
        (sent,) = forwarded
        assert len(sent) == 50
        assert sent[0] is urgent, "the soonest closer starts first, so it wins the first research slot"

        def close_of(q: Any) -> datetime:
            assert q.close_time is not None
            return q.close_time

        closes = [close_of(q) for q in sent]
        assert closes == sorted(closes)
        assert max(closes) <= min(close_of(q) for q in [*far, urgent] if q not in sent), (
            "the cap drops only late closers"
        )
