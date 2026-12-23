"""QA7 n6: a ``.repair_final`` left by a run that died mid-POST is settled by the next repair pass, never resent.

A real crash: the loop's real ``repair-comments`` command runs as a subprocess against a loopback fake Metaculus,
whose comment endpoint holds the last-chance repair POST open; the test SIGKILLs the process there. The comment
either was stored before the kill or not. The next pass (in-process) must settle the leftover: present ->
``.confirmed``; absent -> ``.repair_final_failed`` with exit 4 (the loop's comment-repair alert). Neither sends it.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from tests.fake_metaculus import FakeMetaculus, poll
from tests.fake_metaculus import fake_metaculus as fake_metaculus  # fixture re-export
from tests.loop_bash_harness import REPO

SCRIPT = REPO / ".github/scripts/poll_open_questions.py"
PID, QID = 900, 901
TEXT = f"the queued explanation\n\n<!-- QUESTION_ID={QID} -->"


def _setup(tmp_path: Path, fake: FakeMetaculus) -> tuple[Path, Path]:
    fake.posts[PID] = {"id": PID, "question": {"id": QID, "my_forecasts": {"latest": {"v": 1}}}}
    expl = tmp_path / "expl"
    expl.mkdir()
    path = expl / f"{PID}_{QID}.repair_failed"
    path.write_text(TEXT)
    old = time.time() - poll.REPAIR_RECHECK_S - 60
    os.utime(path, (old, old))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"modes": {"tournament": {"forecast_present": [PID]}}}))
    return expl, plan


def _crash_mid_post(tmp_path: Path, fake: FakeMetaculus, monkeypatch: pytest.MonkeyPatch, *, stored: bool) -> Path:
    expl, plan = _setup(tmp_path, fake)
    arrived, release = threading.Event(), threading.Event()
    answer = fake.answer

    def holding(method: str, path: str, query: Any, body: Any) -> tuple[int, Any]:
        if method == "POST" and path == "/comments/create/":
            fake.calls.append((method, path))
            if stored:
                fake.comments.append({"on_post": body["on_post"], "text": body["text"]})
            arrived.set()
            release.wait(30)
            return 201, {"id": 1}
        return answer(method, path, query, body)

    monkeypatch.setattr(fake, "answer", holding)
    env = {**os.environ, "METACULUS_API_BASE": fake.base, "METACULUS_TOKEN": "t"}
    proc = subprocess.Popen(
        [
            "python3",
            str(SCRIPT),
            "repair-comments",
            "--plan",
            str(plan),
            "--explanations-dir",
            str(expl),
            "--bot-user-id",
            "1",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert arrived.wait(30), "the last-chance POST reached the server"
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=30)
    finally:
        release.set()
        monkeypatch.setattr(fake, "answer", answer)
    leftover = expl / f"{PID}_{QID}.repair_final"
    assert leftover.exists(), "the crash left the renamed file"
    return expl


def _next_pass(tmp_path: Path, expl: Path) -> int:
    args = argparse.Namespace(
        token_env="METACULUS_TOKEN",
        explanations_dir=str(expl),
        plan=str(tmp_path / "plan.json"),
        bot_user_id=1,
        fallback_dir=None,
    )
    return poll.cmd_repair_comments(args)


@pytest.mark.timeout(120)
def test_a_crash_after_the_comment_landed_is_confirmed(
    tmp_path: Path, fake_metaculus: FakeMetaculus, monkeypatch: pytest.MonkeyPatch
) -> None:
    expl = _crash_mid_post(tmp_path, fake_metaculus, monkeypatch, stored=True)
    posts = fake_metaculus.comment_posts()
    assert _next_pass(tmp_path, expl) == 0
    assert fake_metaculus.comment_posts() == posts, "never sent again"
    assert (expl / f"{PID}_{QID}.confirmed").exists()
    assert not (expl / f"{PID}_{QID}.repair_final").exists()


@pytest.mark.timeout(120)
def test_a_crash_before_it_landed_is_failed_and_alerted(
    tmp_path: Path, fake_metaculus: FakeMetaculus, monkeypatch: pytest.MonkeyPatch
) -> None:
    expl = _crash_mid_post(tmp_path, fake_metaculus, monkeypatch, stored=False)
    posts = fake_metaculus.comment_posts()
    assert _next_pass(tmp_path, expl) == 4, "exit 4 is the loop's comment-repair alert"
    assert fake_metaculus.comment_posts() == posts, "the POST may have gone out: a person checks, it is not resent"
    assert (expl / f"{PID}_{QID}.repair_final_failed").exists()
    assert not (expl / f"{PID}_{QID}.repair_final").exists()
    assert _next_pass(tmp_path, expl) == 0, "settled once; later passes are quiet"
    assert fake_metaculus.comment_posts() == posts
