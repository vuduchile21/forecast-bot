"""QA1-11: the comment-retry queue is keyed per question, so a failed comment is never lost or attached to
the wrong sub-question of a group post, and the repair pass re-posts only what is not already there."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests
from forecasting_tools import BinaryQuestion
from forecasting_tools.data_models.binary_report import BinaryReport
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from metaculus_bot import comment_queue, publish_hardening
from tests.pipeline_test_helpers import make_real_binary_question
from tests.test_m1_hardening import hardened_publish as hardened_publish  # fixture re-export

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / ".github" / "scripts"))

import poll_open_questions as poll  # noqa: E402

GROUP_POST = 40_000
QA, QB = 40_001, 40_002


def _sub_question(qid: int) -> BinaryQuestion:
    q = make_real_binary_question(qid=qid, close_time=datetime.now(UTC) + timedelta(days=1))
    q.id_of_post = GROUP_POST  # both sub-questions live on one group post
    return q


def _report(qid: int) -> BinaryReport:
    return BinaryReport(question=_sub_question(qid), prediction=0.4, explanation=f"# SUMMARY\nsub-question {qid}\n")


class _Post:
    """requests.post double: the comment POST fails while ``fail_comment_for`` names the question in its text."""

    def __init__(self, fail_comment_for: int | None) -> None:
        self.fail_comment_for = fail_comment_for
        self.comments: list[dict[str, Any]] = []

    def __call__(self, url: str, *args: Any, json: Any = None, **kwargs: Any) -> Any:
        if not url.endswith("/questions/forecast/"):
            if self.fail_comment_for is not None and f"sub-question {self.fail_comment_for}" in json["text"]:
                raise requests.ConnectionError("comment endpoint down")
            self.comments.append(json)
        response = MagicMock()
        response.raise_for_status.return_value = None
        return response


class TestPublishKeysPerQuestion:
    @pytest.mark.parametrize("order", [(QA, QB), (QB, QA)])
    async def test_a_failed_sub_question_comment_stays_queued_under_its_own_key(
        self, hardened_publish: Path, monkeypatch: pytest.MonkeyPatch, order: tuple[int, int]
    ) -> None:
        """QA1-11's scenario both ways round: B's comment fails. Neither publish may overwrite or retire the other's file."""
        monkeypatch.setattr(requests, "post", _Post(fail_comment_for=QB))
        for qid in order:
            await _report(qid).publish_report_to_metaculus(MetaculusClient(token="t"))
        a_done = hardened_publish / f"{GROUP_POST}_{QA}.confirmed"
        b_queued = hardened_publish / f"{GROUP_POST}_{QB}.md"
        assert a_done.exists()
        assert b_queued.exists(), "B's unposted comment is still queued"
        assert f"sub-question {QB}" in b_queued.read_text(), "and it is B's text, not A's"
        assert comment_queue.question_marker(QB) in b_queued.read_text()
        assert not (hardened_publish / f"{GROUP_POST}.md").exists(), "no post-keyed file to collide on"
        assert publish_hardening.comments_queued() == 1

    def test_confirm_retires_only_its_own_question(self, tmp_path: Path) -> None:
        comment_queue.save_pending(GROUP_POST, "a", tmp_path, question_id=QA)
        comment_queue.save_pending(GROUP_POST, "b", tmp_path, question_id=QB)
        comment_queue.confirm(GROUP_POST, tmp_path, question_id=QA)
        assert (tmp_path / f"{GROUP_POST}_{QA}.confirmed").read_text() == "a"
        assert (tmp_path / f"{GROUP_POST}_{QB}.md").read_text() == "b"
        assert comment_queue.pending_post_ids(tmp_path) == [GROUP_POST]


# ------------------------------------------------------------------------------------- repair pass


def _group_plan(tmp_path: Path, *, post_forecast: bool = True, present_questions: tuple[int, ...] = (QA, QB)) -> Path:
    plan = tmp_path / "plan.json"
    mode = {
        "forecast_present": [GROUP_POST] if post_forecast else [],
        "forecast_present_questions": [f"{GROUP_POST}_{q}" for q in present_questions],
        "group_posts": [GROUP_POST],
    }
    plan.write_text(json.dumps({"modes": {"tournament": mode}}))
    return plan


def _repair(
    tmp_path: Path, plan: Path, own: dict[int, list[str]], monkeypatch: pytest.MonkeyPatch
) -> tuple[int, list[Any]]:
    posted: list[Any] = []
    monkeypatch.setenv("METACULUS_TOKEN", "t")
    monkeypatch.setattr(poll, "fetch_own_comments", lambda token, uid: own)
    monkeypatch.setattr(poll, "_request", lambda method, path, token, params=None, body=None: posted.append(body))
    monkeypatch.setattr(poll.time, "sleep", lambda s: None)
    args = argparse.Namespace(
        token_env="METACULUS_TOKEN", explanations_dir=str(tmp_path), plan=str(plan), bot_user_id=1
    )
    return poll.cmd_repair_comments(args), posted


def _queue(tmp_path: Path, qid: int | None, text: str) -> Path:
    name = f"{GROUP_POST}_{qid}.md" if qid is not None else f"{GROUP_POST}.md"
    path = tmp_path / name
    path.write_text(text)
    return path


def _text(qid: int) -> str:
    return f"# SUMMARY\nsub-question {qid}\n\n{comment_queue.question_marker(qid)}"


class TestRepair:
    def test_a_sibling_comment_does_not_hide_a_missing_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _queue(tmp_path, QB, _text(QB))
        rc, posted = _repair(tmp_path, _group_plan(tmp_path), {GROUP_POST: [_text(QA)]}, monkeypatch)
        assert rc == 0
        assert [(b["on_post"], f"sub-question {QB}" in b["text"]) for b in posted] == [(GROUP_POST, True)]
        assert (tmp_path / f"{GROUP_POST}_{QB}.repaired").exists()

    def test_an_already_posted_comment_is_retired_not_reposted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _queue(tmp_path, QA, _text(QA))
        _queue(tmp_path, QB, _text(QB))
        own = {GROUP_POST: [_text(QA), "server-rendered <p>x</p>\n" + comment_queue.question_marker(QB)]}
        rc, posted = _repair(tmp_path, _group_plan(tmp_path), own, monkeypatch)
        assert rc == 0
        assert posted == []
        assert (tmp_path / f"{GROUP_POST}_{QA}.confirmed").exists()
        assert (tmp_path / f"{GROUP_POST}_{QB}.confirmed").exists()

    def test_a_marker_stripped_by_the_server_still_matches_on_the_text(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _queue(tmp_path, QB, "# SUMMARY\nsub-question B text")
        rc, posted = _repair(
            tmp_path, _group_plan(tmp_path), {GROUP_POST: ["# SUMMARY   sub-question B text\n"]}, monkeypatch
        )
        assert (rc, posted) == (0, [])

    def test_a_part_forecast_group_post_is_still_repaired(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only A is forecast, so the post as a whole is 'absent'; A's queued comment must not wait on B."""
        _queue(tmp_path, QA, _text(QA))
        _queue(tmp_path, QB, _text(QB))
        rc, posted = _repair(
            tmp_path, _group_plan(tmp_path, post_forecast=False, present_questions=(QA,)), {}, monkeypatch
        )
        assert rc == 0
        assert [f"sub-question {QA}" in b["text"] for b in posted] == [True], "A only: B has no forecast to attach to"
        assert (tmp_path / f"{GROUP_POST}_{QB}.md").exists()

    def test_a_reposted_comment_is_never_posted_a_second_time(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _queue(tmp_path, QB, _text(QB))
        plan = _group_plan(tmp_path)
        _, first = _repair(tmp_path, plan, {}, monkeypatch)
        _, second = _repair(tmp_path, plan, {}, monkeypatch)  # the listing lags and still shows nothing
        assert (len(first), len(second)) == (1, 0)

    def test_a_single_question_post_keeps_the_any_comment_rule(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _queue(tmp_path, QA, _text(QA))
        plan = tmp_path / "plan.json"
        plan.write_text(json.dumps({"modes": {"t": {"forecast_present": [GROUP_POST], "group_posts": []}}}))
        rc, posted = _repair(tmp_path, plan, {GROUP_POST: ["an older rendering of the same comment"]}, monkeypatch)
        assert (rc, posted) == (0, [])

    def test_a_legacy_post_keyed_file_is_still_repaired(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _queue(tmp_path, None, "legacy")
        plan = tmp_path / "plan.json"
        plan.write_text(json.dumps({"modes": {"t": {"forecast_present": [GROUP_POST]}}}))
        rc, posted = _repair(tmp_path, plan, {}, monkeypatch)
        assert rc == 0
        assert [b["text"] for b in posted] == ["legacy"]
        assert (tmp_path / f"{GROUP_POST}.repaired").exists()

    def test_a_question_keyed_file_counts_as_saved_text_for_the_orphan_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / f"{GROUP_POST}_{QA}.confirmed").write_text("x")
        rc, _ = _repair(tmp_path, _group_plan(tmp_path), {}, monkeypatch)
        assert rc == 0, "not reported as a forecast with no saved text"


class TestPollPlan:
    def test_the_plan_names_group_posts_and_forecast_sub_questions(self) -> None:
        now = datetime(2027, 1, 10, tzinfo=UTC)
        close = (now + timedelta(days=2)).isoformat()
        post = {
            "id": GROUP_POST,
            "group_of_questions": {
                "questions": [
                    {"id": QA, "scheduled_close_time": close, "my_forecasts": {"history": [1]}},
                    {"id": QB, "scheduled_close_time": close, "my_forecasts": {"history": []}},
                ]
            },
        }
        plan = poll.plan_mode([post], {}, now)
        assert plan["group_posts"] == [GROUP_POST]
        assert plan["forecast_present_questions"] == [f"{GROUP_POST}_{QA}"]
        assert plan["normal"] == [GROUP_POST], "B is still unforecast"

    def test_recently_published_reads_question_keyed_names(self, tmp_path: Path) -> None:
        (tmp_path / f"{GROUP_POST}_{QA}.md").write_text("x")
        (tmp_path / "junk_name.md").write_text("x")
        assert poll.recently_published_posts(tmp_path, time.time()) == {GROUP_POST}

    def test_the_marker_format_matches_the_bot(self) -> None:
        assert poll.QUESTION_MARKER.format(qid=QA) == comment_queue.question_marker(QA)
