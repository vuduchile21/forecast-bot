"""QA5 N-03: the comment queue no longer depends on the open-question poll.

A queued comment whose post closed (so the poll no longer lists it), or whose mode's poll failed, is reconciled
against its own post and repaired; a read failure keeps it queued; age never prunes it.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
import urllib.error
from email.message import Message
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.loop_bash_harness import LOOP, REPO

sys.path.insert(0, str(REPO / ".github" / "scripts"))

import poll_open_questions as poll

PID, QID = 40100, 40101


def _closed_post(forecast: bool) -> dict[str, Any]:
    return {
        "id": PID,
        "question": {
            "id": QID,
            "my_forecasts": {"latest": {"x": 1} if forecast else None, "history": [1] if forecast else []},
        },
    }


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, post_answer: Any) -> list[Any]:
    d = tmp_path / "explanations"
    d.mkdir(exist_ok=True)
    (d / f"{PID}_{QID}.md").write_text("queued comment <!-- QUESTION_ID=40101 -->")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"modes": {}}))  # the poll failed, or the post closed and is no longer listed
    posted: list[Any] = []

    def request(method: str, path: str, token: str, params: Any = None, body: Any = None) -> Any:
        if method == "POST":
            posted.append(body)
            return None
        assert path == f"/posts/{PID}/"
        if isinstance(post_answer, BaseException):
            raise post_answer
        return post_answer

    monkeypatch.setenv("METACULUS_TOKEN", "t")
    monkeypatch.setattr(poll, "_request", request)
    monkeypatch.setattr(poll, "fetch_own_comments", lambda token, uid: {})
    monkeypatch.setattr(poll.time, "sleep", lambda s: None)
    args = argparse.Namespace(token_env="METACULUS_TOKEN", explanations_dir=str(d), plan=str(plan), bot_user_id=1)
    poll.cmd_repair_comments(args)
    return posted


def test_a_closed_posts_queued_comment_is_repaired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    posted = _run(tmp_path, monkeypatch, _closed_post(forecast=True))
    assert [b["on_post"] for b in posted] == [PID]
    assert (tmp_path / "explanations" / f"{PID}_{QID}.repaired").exists()


def test_an_unforecast_post_keeps_its_entry_queued(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run(tmp_path, monkeypatch, _closed_post(forecast=False)) == []
    assert (tmp_path / "explanations" / f"{PID}_{QID}.md").exists()


def test_a_read_failure_keeps_it_queued(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    err = urllib.error.HTTPError("u", 503, "x", Message(), io.BytesIO(b""))
    assert _run(tmp_path, monkeypatch, err) == []
    assert (tmp_path / "explanations" / f"{PID}_{QID}.md").exists()


def _prune_script() -> str:
    steps = yaml.safe_load(LOOP.read_text())["jobs"]["loop"]["steps"]
    return next(s for s in steps if s.get("name") == "Prune old private files")["run"]


def test_age_never_prunes_a_queued_comment(tmp_path: Path) -> None:
    cache = tmp_path / ".forecast_cache"
    (cache / "explanations").mkdir(parents=True)
    (cache / "logs").mkdir()
    queued, done, log = cache / "explanations/1_2.md", cache / "explanations/3_4.confirmed", cache / "logs/old.log"
    for f in (queued, done, log):
        f.write_text("x")
        old = time.time() - 90 * 86400
        os.utime(f, (old, old))
    env = {**os.environ, "CACHE_DIR": ".forecast_cache", "CACHE_KEEP_DAYS": "21", "SHADOW_KEEP_DAYS": "400"}
    subprocess.run(["bash", "-c", _prune_script()], cwd=tmp_path, env=env, check=True, timeout=30)
    assert queued.exists(), "an unresolved queued comment survives any age"
    assert not done.exists()
    assert not log.exists()


def test_the_loop_repairs_whatever_the_poll_returned() -> None:
    text = LOOP.read_text()
    repair = text.index("poll_open_questions.py repair-comments")
    plan_block = text.index('if [ "$poll_ok" -eq 1 ] && [ -s "$PLAN" ]; then')
    assert repair > text.index("QA5 N-03: the queue is repaired every iteration") > plan_block
