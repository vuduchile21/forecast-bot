"""QA5 N-10: a forecast without its comment is found per QUESTION, not per post; QA1-08 residual: in a mixed
group, an unknown sub-question wins over an absent one (the post is held and alerted, never run).

The loop's real ``repair-comments`` and ``poll`` subcommands run against a loopback fake Metaculus.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from tests.fake_metaculus import FakeMetaculus, poll
from tests.fake_metaculus import fake_metaculus as fake_metaculus  # fixture re-export

POST, QA, QB, BOT = 50100, 50101, 50102, 316812


def _group(a_forecast: bool, b_forecast: bool, b_state_listed: bool = True) -> dict[str, Any]:
    close = (datetime.now(UTC) + timedelta(hours=2)).isoformat()

    def q(qid: int, forecast: bool) -> dict[str, Any]:
        return {
            "id": qid,
            "scheduled_close_time": close,
            "my_forecasts": {"latest": {"v": 1} if forecast else None, "history": [1] if forecast else []},
        }

    b = q(QB, b_forecast)
    if not b_state_listed:
        del b["my_forecasts"]
    return {"id": POST, "group_of_questions": {"questions": [q(QA, a_forecast), b]}}


def _repair(tmp_path: Path, fake: FakeMetaculus) -> int:
    d = tmp_path / "explanations"
    d.mkdir(exist_ok=True)
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "modes": {
                    "tournament": {
                        "forecast_present": [POST],
                        "forecast_present_questions": [f"{POST}_{QA}", f"{POST}_{QB}"],
                        "group_posts": [POST],
                    }
                }
            }
        )
    )
    return poll.main(["repair-comments", "--plan", str(plan), "--explanations-dir", str(d), "--bot-user-id", str(BOT)])


def test_a_group_sub_without_its_own_comment_gets_one_placeholder(
    tmp_path: Path, fake_metaculus: FakeMetaculus
) -> None:
    fake_metaculus.posts[POST] = _group(True, True)
    fake_metaculus.comments = [{"on_post": POST, "text": f"A's comment <!-- QUESTION_ID={QA} -->"}]
    assert _repair(tmp_path, fake_metaculus) == 5
    new = fake_metaculus.comments[1:]
    assert len(new) == 1, "exactly one placeholder, for B; A's comment does not hide B's gap"
    assert f"<!-- QUESTION_ID={QB} -->" in new[0]["text"]
    assert (tmp_path / "explanations" / f"{POST}_{QB}.orphan").exists()


def test_the_placeholder_is_not_posted_twice(tmp_path: Path, fake_metaculus: FakeMetaculus) -> None:
    fake_metaculus.posts[POST] = _group(True, True)
    fake_metaculus.comments = [{"on_post": POST, "text": f"A <!-- QUESTION_ID={QA} -->"}]
    _repair(tmp_path, fake_metaculus)
    assert _repair(tmp_path, fake_metaculus) == 0
    assert fake_metaculus.comment_posts() == 1


def test_both_subs_commented_is_quiet(tmp_path: Path, fake_metaculus: FakeMetaculus) -> None:
    fake_metaculus.posts[POST] = _group(True, True)
    fake_metaculus.comments = [
        {"on_post": POST, "text": f"A <!-- QUESTION_ID={QA} -->"},
        {"on_post": POST, "text": f"B <!-- QUESTION_ID={QB} -->"},
    ]
    assert _repair(tmp_path, fake_metaculus) == 0
    assert fake_metaculus.comment_posts() == 0


def test_a_mixed_group_with_an_unknown_sub_is_held_not_run(tmp_path: Path, fake_metaculus: FakeMetaculus) -> None:
    """QA1-08 residual: A absent, B's state missing (unknown) -> unknown wins: no run, an alert."""
    fake_metaculus.posts[POST] = _group(False, False, b_state_listed=False)
    fake_metaculus.listing["s"] = [POST]
    out = tmp_path / "plan.json"
    args = ["poll", "--mode", "tournament=s", "--ledger", str(tmp_path / "l.json"), "--out", str(out)]
    assert poll.main([*args, "--state", str(tmp_path / "qs.json")]) == 0
    plan = json.loads(out.read_text())["modes"]["tournament"]
    assert plan["next_batch"] == []
    assert plan["unknown_alert"] == [POST]
