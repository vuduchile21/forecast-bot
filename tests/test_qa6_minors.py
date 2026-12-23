"""QA6 minors: behaviour tests with real files, a loopback fake Metaculus and the loop's own bash text."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import textwrap
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import requests

from tests.fake_metaculus import FakeMetaculus, poll
from tests.fake_metaculus import fake_metaculus as fake_metaculus  # fixture re-export
from tests.loop_bash_harness import REPO, gh_calls, loop_script, run_bash


def _loop_lines(start_marker: str) -> str:
    text = loop_script()
    start = text.rindex("\n", 0, text.index(start_marker)) + 1
    end = text.index("done\n", start) + len("done\n")
    return textwrap.dedent(text[start:end])


def test_m1_a_held_unknown_closing_inside_the_hold_is_alerted(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    q = {
        "id": 501,
        "scheduled_close_time": (now + timedelta(minutes=10)).isoformat(),
        "my_forecasts": {"latest": None, "history": []},
    }
    post = {"id": 500, "question": q}
    states = {"501": {"post": 500, "state": "unknown", "updated": now.timestamp() - 5 * 60}}
    plan = poll.plan_mode([post], {}, now, states, reconcile=lambda _pid: post)
    assert plan["awaiting_visibility"] == [500]
    assert plan["next_batch"] == [], "still never re-posted"
    assert plan["closing_soon_held"] == [500]
    (tmp_path / "plan.json").write_text(json.dumps({"modes": {"tournament": plan}}))
    body = f'PLAN="{tmp_path / "plan.json"}"; mode=tournament\n' + _loop_lines("closing_soon_held")
    run_bash(tmp_path, body, functions=("alert",))
    assert any("closing-held" in c for c in gh_calls(tmp_path))


def test_m2_the_public_console_never_names_a_question_that_got_the_prior(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    log.write_text(
        "2027-01-10 10:00:00 - metaculus_bot.floor - WARNING - FLOOR_PRIOR_POSTED: question=7 reason=floor_failed\n"
        "2027-01-10 10:00:01 - metaculus_bot.forecaster - ERROR - NEVER_SKIP_LATE: post=17 question=7 "
        "stage=aggregation error=ValueError action=prior\n"
        "2027-01-10 10:00:02 - metaculus_bot.floor - WARNING - FLOOR_FORECAST: question=8 reason=time\n"
    )
    out = subprocess.run(
        [sys.executable, str(REPO / ".github/scripts/safe_log_filter.py"), str(log)],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout
    assert "question=7" not in out
    assert "post=17" not in out
    assert "question=8" not in out, "QA7 n1: a floor line naming a question is private too"


def _repair(tmp_path: Path, plan: dict) -> int:
    (tmp_path / "plan.json").write_text(json.dumps({"modes": {"tournament": plan}}))
    args = argparse.Namespace(
        token_env="METACULUS_TOKEN",
        explanations_dir=str(tmp_path / "expl"),
        plan=str(tmp_path / "plan.json"),
        bot_user_id=1,
        fallback_dir=None,
    )
    return poll.cmd_repair_comments(args)


def _failed_repair(tmp_path: Path, age_s: float) -> Path:
    (tmp_path / "expl").mkdir(exist_ok=True)
    path = tmp_path / "expl" / "900_901.repair_failed"
    path.write_text("the queued explanation\n\n<!-- QUESTION_ID=901 -->")
    old = time.time() - age_s
    os.utime(path, (old, old))
    return path


def _closed_forecast_post(fake: FakeMetaculus) -> None:
    fake.posts[900] = {"id": 900, "question": {"id": 901, "my_forecasts": {"latest": {"v": 1}}}}


def test_m3_a_failed_repair_is_posted_once_more_only_if_still_absent(
    tmp_path: Path, fake_metaculus: FakeMetaculus
) -> None:
    _closed_forecast_post(fake_metaculus)
    path = _failed_repair(tmp_path, poll.REPAIR_RECHECK_S + 60)
    _repair(tmp_path, {"forecast_present": [900]})
    assert fake_metaculus.comment_posts() == 1
    assert (tmp_path / "expl" / "900_901.repaired").exists()
    assert not path.exists()
    _repair(tmp_path, {"forecast_present": [900]})
    assert fake_metaculus.comment_posts() == 1, "never a further copy"


def test_m3_a_failed_repair_that_had_landed_is_confirmed_not_resent(
    tmp_path: Path, fake_metaculus: FakeMetaculus
) -> None:
    _closed_forecast_post(fake_metaculus)
    fake_metaculus.comments.append({"on_post": 900, "text": "the queued explanation\n\n<!-- QUESTION_ID=901 -->"})
    _failed_repair(tmp_path, poll.REPAIR_RECHECK_S + 60)
    _repair(tmp_path, {})  # the post is not in the plan: the pending recheck alone runs the pass
    assert fake_metaculus.comment_posts() == 0
    assert (tmp_path / "expl" / "900_901.confirmed").exists()


def test_m3_a_recent_failed_repair_waits(tmp_path: Path, fake_metaculus: FakeMetaculus) -> None:
    _closed_forecast_post(fake_metaculus)
    path = _failed_repair(tmp_path, 60)
    _repair(tmp_path, {"forecast_present": [900]})
    assert fake_metaculus.comment_posts() == 0
    assert path.exists()


def test_m5_a_full_last_page_is_flagged_and_alerted(
    tmp_path: Path, fake_metaculus: FakeMetaculus, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(poll, "MAX_PAGES", 2)
    monkeypatch.setattr(poll, "PAGE_SIZE", 3)
    close = (datetime.now(UTC) + timedelta(days=3)).isoformat()
    for pid in range(1, 8):  # 7 open posts, 6 readable
        fake_metaculus.posts[pid] = {
            "id": pid,
            "question": {"id": 100 + pid, "scheduled_close_time": close, "my_forecasts": {"latest": None}},
        }
    fake_metaculus.listing["s"] = list(range(1, 8))
    out = tmp_path / "plan.json"
    assert poll.main(["poll", "--mode", "tournament=s", "--out", str(out), "--state", str(tmp_path / "qs.json")]) == 0
    plan = json.loads(out.read_text())
    assert plan["modes"]["tournament"]["listing_truncated"] is True
    text = loop_script()
    start = text.rindex("\n", 0, text.index("listing_truncated // false")) + 1
    block = textwrap.dedent(text[start : text.index("fi\n", start) + 3])
    run_bash(tmp_path, f'PLAN="{out}"; mode=tournament\n' + block, functions=("alert",))
    assert any("listing-truncated" in c for c in gh_calls(tmp_path))
    fake_metaculus.listing["s"] = list(range(1, 5))
    assert poll.main(["poll", "--mode", "tournament=s", "--out", str(out), "--state", str(tmp_path / "qs.json")]) == 0
    assert json.loads(out.read_text())["modes"]["tournament"]["listing_truncated"] is False


def test_m9_a_real_host_is_refused_even_with_a_loopback_proxy_configured() -> None:
    """The suite's egress guard clears proxy variables, so a client dials the real host and the guard refuses it."""
    assert not any(os.environ.get(n) for n in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"))
    with pytest.raises((RuntimeError, requests.exceptions.ConnectionError)):  # guard refusal, or no DNS: never sent
        requests.get("https://www.metaculus.com/api/posts/1/", timeout=5)
