# pyright: reportOptionalMemberAccess=false, reportArgumentType=false, reportMissingImports=false, reportAttributeAccessIssue=false
# (the panel's test file, moved unchanged: it exercises Optional returns and list-for-array arguments on purpose)
"""The forecast loop's stdlib poll script (.github/scripts/poll_open_questions.py), panel tests moved unchanged."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".github" / "scripts"))

from poll_open_questions import (
    FORECAST_ABSENT,
    FORECAST_PRESENT,
    FORECAST_UNKNOWN,
    bot_forecast_state,
    cmd_mark_attempted,
    forecast_without_comment,
    missing_comment_posts,
    plan_mode,
    post_state,
    recently_published_posts,
)

NOW = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)


def _post(pid: int, my_forecasts, close_in_min: int = 120) -> dict:
    q: dict = {"id": pid * 10, "scheduled_close_time": (NOW + timedelta(minutes=close_in_min)).isoformat()}
    if my_forecasts != "MISSING":
        q["my_forecasts"] = my_forecasts
    return {"id": pid, "question": q}


def test_state_mirrors_nostream_semantics():
    assert bot_forecast_state({}) == FORECAST_UNKNOWN
    assert bot_forecast_state({"my_forecasts": None}) == FORECAST_UNKNOWN
    assert bot_forecast_state({"my_forecasts": {"history": [], "latest": None}}) == FORECAST_ABSENT
    assert bot_forecast_state({"my_forecasts": {"history": [{"x": 1}]}}) == FORECAST_PRESENT
    assert bot_forecast_state({"my_forecasts": {"history": [], "latest": {"x": 1}}}) == FORECAST_PRESENT


def test_group_post_absent_if_any_member_absent():
    post = {
        "id": 1,
        "group_of_questions": {"questions": [{"my_forecasts": {"history": [1]}}, {"my_forecasts": {"history": []}}]},
    }
    assert post_state(post) == FORECAST_ABSENT


def test_plan_splits_by_attempts_and_flags_closing():
    posts = [
        _post(1, {"history": []}),
        _post(2, {"history": []}),
        _post(3, {"history": []}),
        _post(4, {"history": [1]}),
        _post(5, "MISSING"),
        _post(6, {"history": []}, close_in_min=20),
        _post(7, {"history": []}, close_in_min=-5),
    ]
    plan = plan_mode(posts, {"2": 2, "3": 4}, NOW)
    assert plan["normal"] == [1, 6]
    assert plan["safe_mode"] == [2]
    assert plan["abandoned"] == [3]
    assert plan["forecast_present"] == [4]
    assert plan["unknown"] == [5]
    assert plan["closing_soon_unforecast"] == [6]


def test_missing_comment_posts():
    assert missing_comment_posts([1, 2, 3], [2, 3, 9], {3}) == [2]


def test_mark_attempted_increments(tmp_path):
    ledger = tmp_path / "ledger.json"

    class A:
        pass

    a = A()
    a.ledger, a.ids = str(ledger), "11,12"
    cmd_mark_attempted(a)
    a.ids = "11"
    cmd_mark_attempted(a)
    assert json.loads(ledger.read_text()) == {"11": 2, "12": 1}


def test_recently_published_post_is_held_not_reforecast(tmp_path):
    (tmp_path / "1.md").write_text("x")
    (tmp_path / "2.confirmed").write_text("x")
    old = tmp_path / "3.md"
    old.write_text("x")
    stale = time.time() - 3600
    os.utime(old, (stale, stale))
    recent = recently_published_posts(tmp_path, time.time())
    assert recent == {1, 2}
    plan = plan_mode([_post(1, {"history": []}), _post(3, {"history": []})], {}, NOW, recent)
    assert plan["awaiting_visibility"] == [1]
    assert plan["normal"] == [3]


def test_forecast_without_comment_and_without_saved_text():
    assert forecast_without_comment([1, 2, 3], {1}, {2}) == [3]
