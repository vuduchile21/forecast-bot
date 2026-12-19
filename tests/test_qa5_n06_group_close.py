"""QA5 N-06: a group post is ranked by its open, unforecast sub-questions, not by a closed sibling."""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta

from tests.loop_bash_harness import REPO

sys.path.insert(0, str(REPO / ".github" / "scripts"))

from poll_open_questions import plan_mode, post_close_time

NOW = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)


def _sub(qid: int, close: datetime, forecast: bool = False) -> dict:
    return {
        "id": qid,
        "scheduled_close_time": close.isoformat(),
        "my_forecasts": {"history": [1] if forecast else [], "latest": {"x": 1} if forecast else None},
    }


def _group(*subs: dict) -> dict:
    return {"id": 700, "group_of_questions": {"questions": list(subs)}}


def test_one_closed_sub_and_one_open_sub_is_runnable() -> None:
    post = _group(_sub(701, NOW - timedelta(hours=1)), _sub(702, NOW + timedelta(hours=2)))
    assert post_close_time(post, NOW) == NOW + timedelta(hours=2)
    plan = plan_mode([post], {}, NOW, set())
    assert plan["next_batch"] == [700], "the reproduction: this used to be an empty batch"


def test_a_forecast_sub_does_not_set_the_urgency() -> None:
    post = _group(_sub(701, NOW + timedelta(minutes=20), forecast=True), _sub(702, NOW + timedelta(hours=5)))
    assert post_close_time(post, NOW) == NOW + timedelta(hours=5)


def test_without_now_the_old_minimum_is_kept() -> None:
    post = _group(_sub(701, NOW - timedelta(hours=1)), _sub(702, NOW + timedelta(hours=2)))
    assert post_close_time(post) == NOW - timedelta(hours=1)
