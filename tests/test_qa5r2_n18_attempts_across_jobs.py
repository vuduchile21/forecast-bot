"""QA5 N-18: per-question attempts and terminal states survive the job boundary.

Job 1 polls a loopback fake Metaculus and counts attempts with the loop's real ``mark-attempted``; the cache is
then sealed with the real encrypt script, deleted, and restored with the real decrypt script, as the next job
does. Job 2's poll must still see the count: safe mode after 2 attempts, abandoned (terminal) after 4.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from metaculus_bot.question_state import record_reached
from tests.fake_metaculus import FakeMetaculus, poll
from tests.fake_metaculus import fake_metaculus as fake_metaculus  # fixture re-export
from tests.loop_bash_harness import REPO

POST, QID, SLUG, KEY = 60100, 60101, "s", "test-passphrase-not-a-secret"

pytestmark = pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl not installed")


def _job_boundary(root: Path) -> None:
    env = {**os.environ, "FORECAST_CACHE_KEY": KEY, "RUNNER_TEMP": str(root), "CACHE_DIR": ".forecast_cache"}
    for script in ("cache_encrypt.sh", "cache_decrypt.sh"):
        if script == "cache_decrypt.sh":
            shutil.rmtree(root / ".forecast_cache")  # a new job starts on a fresh runner
        r = subprocess.run(
            ["bash", f".github/scripts/{script}"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert r.returncode == 0, r.stderr


def _poll(root: Path) -> dict:
    out = root / "plan.json"
    args = ["poll", "--mode", f"tournament={SLUG}", "--out", str(out)]
    assert poll.main([*args, "--state", str(root / ".forecast_cache/question_state.json")]) == 0
    return json.loads(out.read_text())["modes"]["tournament"]


def _attempt(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The loop launches the run (mark-attempted), and the bot reaches the question (QA6 M2: that is the count)."""
    state = str(root / ".forecast_cache/question_state.json")
    assert poll.main(["mark-attempted", "--state", state, "--plan", str(root / "plan.json"), "--ids", str(POST)]) == 0
    monkeypatch.setenv("FORECAST_QUESTION_STATE_PATH", state)
    record_reached(QID, POST)


@pytest.fixture
def root(tmp_path: Path, fake_metaculus: FakeMetaculus) -> Path:
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "scripts").symlink_to(REPO / ".github" / "scripts")
    (tmp_path / ".forecast_cache").mkdir()
    close = (datetime.now(UTC) + timedelta(hours=2)).isoformat()
    question = {"id": QID, "scheduled_close_time": close, "my_forecasts": {"latest": None, "history": []}}
    fake_metaculus.posts[POST] = {"id": POST, "question": question}
    fake_metaculus.listing[SLUG] = [POST]
    return tmp_path


def test_attempts_survive_the_job_boundary(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _poll(root)["normal"] == [POST]
    _attempt(root, monkeypatch)
    _attempt(root, monkeypatch)
    _job_boundary(root)
    plan = _poll(root)
    assert plan["safe_mode"] == [POST], "two attempts in the last job: this job runs it in safe mode"
    _attempt(root, monkeypatch)
    _attempt(root, monkeypatch)
    _job_boundary(root)
    plan = _poll(root)
    assert plan["abandoned"] == [POST]
    assert plan["next_batch"] == []
    entry = json.loads((root / ".forecast_cache/question_state.json").read_text())["questions"][str(QID)]
    assert entry["terminal"] == "abandoned"
    assert entry["attempts"] == 4


def test_an_unwritable_state_fails_the_count(root: Path) -> None:
    _poll(root)
    blocker = root / "blocker"
    blocker.write_text("a file where a directory should be")
    with pytest.raises(FileExistsError):  # mkdir over a file: a real filesystem error
        poll.main(
            [
                "mark-attempted",
                "--state",
                str(blocker / "qs.json"),
                "--plan",
                str(root / "plan.json"),
                "--ids",
                str(POST),
            ]
        )
