"""QA7 n1: the public console never names a question that got a floor forecast.

The real ``_floor_forecast`` runs with its one LLM call failing, so it posts the fixed prior. Its log records are
written in the bot's log format to a private file, and the loop's own filter script (a real subprocess) prints the
public console. The console may say that a floor was used, with a counter, and nothing about which question or what
value. The loop's alert scanner reads the private log and its public issue text carries counts only.
"""

from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from metaculus_bot.constants import FLOOR_BINARY_PRIOR
from tests.loop_bash_harness import REPO
from tests.pipeline_test_helpers import make_real_binary_question
from tests.test_m1_hardening import _floor_bot

QID = 7340917  # an id that cannot collide with a counter or a timestamp field


def _private_log(tmp_path: Path, qids: list[int]) -> Path:
    bot = _floor_bot()

    async def failing(*_a: Any, **_k: Any) -> Any:
        raise TimeoutError("floor model unavailable")

    path = tmp_path / "run.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    old_level = root.level
    root.setLevel(logging.INFO)
    try:
        with patch.object(bot, "_make_prediction", failing):
            for qid in qids:
                result = asyncio.run(bot._floor_forecast(make_real_binary_question(qid=qid), None, "t", None))
                assert result.predictions[0].prediction_value == FLOOR_BINARY_PRIOR, "the prior was posted"
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)
        handler.close()
    return path


def _console(log: Path) -> str:
    return subprocess.run(
        [sys.executable, str(REPO / ".github/scripts/safe_log_filter.py"), str(log)],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout


def test_a_failed_floor_that_posts_the_prior_is_invisible_by_id_in_public(tmp_path: Path) -> None:
    log = _private_log(tmp_path, [QID])
    private = log.read_text()
    assert f"question={QID}" in private, "the private log keeps the id"
    out = _console(log)
    assert str(QID) not in out
    assert str(FLOOR_BINARY_PRIOR) not in out
    assert out.strip().splitlines() == ["FLOOR_USED: count=1"], "a floor was used, as a counter, and nothing else"


def test_the_floor_alert_issue_carries_a_count_not_the_ids(tmp_path: Path) -> None:
    ids = [QID, QID + 1, QID + 2]
    log = _private_log(tmp_path, ids)
    out = subprocess.run(
        [
            sys.executable,
            str(REPO / ".github/scripts/loop_alerts.py"),
            "scan-run",
            "--log",
            str(log),
            "--mode",
            "tournament",
            "--floor-threshold",
            "2",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout
    floors = [line for line in out.splitlines() if line.startswith("floor-forecasts\t")]
    assert len(floors) == 1, out
    assert "3 questions" in floors[0]
    for q in ids:
        assert str(q) not in out, "no public issue names a question that got the prior"


@pytest.mark.parametrize("action", ["floor", "prior"])
def test_the_late_layer_alert_counts_floor_and_prior_posts(tmp_path: Path, action: str) -> None:
    log = tmp_path / "run.log"
    log.write_text(
        "2027-01-10 10:00:00,000 - metaculus_bot.forecaster - ERROR - NEVER_SKIP_LATE: "
        f"post=1{QID} question={QID} stage=aggregation error=ValueError action={action}\n"
    )
    out = subprocess.run(
        [sys.executable, str(REPO / ".github/scripts/loop_alerts.py"), "scan-run", "--log", str(log), "--mode", "t"],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout
    assert out.startswith("never-skip-late\t")
    assert str(QID) not in out
    assert _console(log) == ""
