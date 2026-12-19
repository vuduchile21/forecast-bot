"""QA5 N-04: the comment text must be on disk before the forecast POST, or the forecast is not sent.

Uses a real filesystem failure: the queue "directory" is a regular file, so mkdir and the write fail with a
real OSError (a read-only chmod does not stop root, which the CI container runs as).

N-04's preferred order (comment POST before forecast POST) needs Metaculus to accept a private comment with
``included_forecast=True`` on a question the bot has not forecast. Neither the forecasting-tools source nor the
cached API notes establish that, so the chair's fallback is implemented: persist (primary, then fallback
directory, read back) -> forecast -> comment, and fail closed when nothing could be persisted.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import requests
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from metaculus_bot import comment_queue
from metaculus_bot.comment_queue import CommentPersistError
from tests.loop_bash_harness import REPO
from tests.quant.test_quant_e2e import FakeHttp, FakePost, _bot, _btc_binary
from tests.quant.test_quant_e2e import wire as wire  # fixture re-export
from tests.test_m1_hardening import _binary_report, _FakePost
from tests.test_m1_hardening import hardened_publish as hardened_publish  # fixture re-export

sys.path.insert(0, str(REPO / ".github" / "scripts"))

import poll_open_questions as poll
from loop_alerts import scan_run


def _blocked(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_text("not a directory")
    return path


class TestSavePending:
    def test_a_broken_primary_falls_back_and_reads_back(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("FORECAST_EXPLANATIONS_DIR", str(_blocked(tmp_path, "primary")))
        monkeypatch.setenv("FORECAST_EXPLANATIONS_FALLBACK_DIR", str(tmp_path / "fallback"))
        path = comment_queue.save_pending(5, "text", question_id=6)
        assert path == tmp_path / "fallback" / "5_6.md"
        assert (tmp_path / "fallback" / "5_6.md").read_text() == "text"

    def test_both_broken_raises(self, tmp_path: Path, monkeypatch, caplog) -> None:
        monkeypatch.setenv("FORECAST_EXPLANATIONS_DIR", str(_blocked(tmp_path, "primary")))
        monkeypatch.setenv("FORECAST_EXPLANATIONS_FALLBACK_DIR", str(_blocked(tmp_path, "fallback")))
        with pytest.raises(CommentPersistError):
            comment_queue.save_pending(5, "text", question_id=6)
        assert any("COMMENT_PERSIST_FAILED: post=5 question=6" in r.getMessage() for r in caplog.records)


class TestPublishFailsClosed:
    async def test_no_forecast_post_when_the_comment_cannot_be_persisted(
        self, hardened_publish: Path, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("FORECAST_EXPLANATIONS_DIR", str(_blocked(tmp_path, "primary")))
        monkeypatch.setenv("FORECAST_EXPLANATIONS_FALLBACK_DIR", str(_blocked(tmp_path, "fallback")))
        fake = _FakePost(comment_fails=False, saved_dir=tmp_path)
        monkeypatch.setattr(requests, "post", fake)
        with pytest.raises(CommentPersistError):
            await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
        assert fake.events == [], "neither the forecast nor the comment was POSTed"

    async def test_the_fallback_keeps_the_forecast_and_its_comment(
        self, hardened_publish: Path, tmp_path: Path, monkeypatch
    ) -> None:
        fallback = tmp_path / "fallback"
        monkeypatch.setenv("FORECAST_EXPLANATIONS_DIR", str(_blocked(tmp_path, "primary")))
        monkeypatch.setenv("FORECAST_EXPLANATIONS_FALLBACK_DIR", str(fallback))
        fake = _FakePost(comment_fails=True, saved_dir=fallback)
        monkeypatch.setattr(requests, "post", fake)
        await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
        assert fake.events[0] == "forecast", "persisted (in the fallback) before the forecast POST"
        assert (fallback / "11001_1001.md").exists(), "queued for repair in the fallback directory"


def test_the_repair_pass_reads_the_fallback_directory(tmp_path: Path, monkeypatch) -> None:
    primary, fallback = tmp_path / "explanations", tmp_path / "fallback"
    primary.mkdir()
    fallback.mkdir()
    (fallback / "11001_1001.md").write_text("queued text")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"modes": {"tournament": {"forecast_present": [11001]}}}))
    posted: list[Any] = []
    monkeypatch.setenv("METACULUS_TOKEN", "t")
    monkeypatch.setattr(poll, "fetch_own_comments", lambda token, uid: {})
    monkeypatch.setattr(poll, "_request", lambda m, p, t, params=None, body=None: posted.append(body))
    monkeypatch.setattr(poll.time, "sleep", lambda s: None)
    args = argparse.Namespace(
        token_env="METACULUS_TOKEN",
        explanations_dir=str(primary),
        plan=str(plan),
        bot_user_id=1,
        fallback_dir=str(fallback),
    )
    assert poll.cmd_repair_comments(args) == 0
    assert [b["text"] for b in posted] == ["queued text"], "the queued text, not a placeholder"


def test_the_loop_alerts_on_a_persist_failure() -> None:
    line = "x - metaculus_bot.comment_queue - ERROR - COMMENT_PERSIST_FAILED: post=5 question=6 errors=OSError"
    alerts = scan_run([line], "tournament", floor_threshold=2, now=datetime(2027, 1, 1, tzinfo=UTC))
    assert [a[0] for a in alerts] == ["comment-persist-failed"]


async def test_end_to_end_a_question_is_not_forecast_without_a_persisted_comment(
    wire: FakePost, tmp_path: Path, monkeypatch
) -> None:
    """The whole per-question path, never-skip layers included: no forecast POST goes out without its comment."""
    monkeypatch.setenv("FORECAST_EXPLANATIONS_DIR", str(_blocked(tmp_path, "primary")))
    monkeypatch.setenv("FORECAST_EXPLANATIONS_FALLBACK_DIR", str(_blocked(tmp_path, "fallback")))
    bot = _bot({}, FakeHttp(), llm_value=0.61)
    with pytest.raises(CommentPersistError):
        await bot._run_individual_question(_btc_binary(7501))
    assert wire.forecasts == []
    assert wire.comments == []
