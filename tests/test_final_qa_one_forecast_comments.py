"""Final-QA fix 4 and QA1-15: never a second forecast, never more than two copies of a comment.

- The orphan path (a published forecast with no comment and no saved text) posts a short value-free placeholder
  comment once, instead of telling the owner to re-forecast with ``--force-posts``.
- ``--force-posts`` is refused in every tournament mode (tests/test_m1_hardening.py), and no alert text advises a
  re-forecast.
- A comment POST that may have landed is never sent again in-run (only a 429, which stores nothing, is retried),
  and the repair pass sends it at most once more and never retries its own POST.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.error
from email.message import Message
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import requests
from forecasting_tools.helpers.metaculus_client import MetaculusClient
from urllib3.exceptions import NewConnectionError

from metaculus_bot import publish_hardening
from metaculus_bot.constants import COMMENT_POST_ATTEMPTS
from tests.loop_bash_harness import REPO, loop_script
from tests.test_m1_hardening import _binary_report, _FakePost
from tests.test_m1_hardening import hardened_publish as hardened_publish  # fixture re-export

sys.path.insert(0, str(REPO / ".github" / "scripts"))

import poll_open_questions as poll

POST = 51001


def _plan(tmp_path: Path, present: list[int]) -> Path:
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"modes": {"tournament": {"forecast_present": present}}}))
    return plan


def _repair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, own: dict[int, list[str]], post: Any) -> int:
    monkeypatch.setenv("METACULUS_TOKEN", "t")
    monkeypatch.setattr(poll, "fetch_own_comments", lambda token, uid: own)
    monkeypatch.setattr(poll, "_request", post)
    monkeypatch.setattr(poll.time, "sleep", lambda s: None)
    explanations = tmp_path / "explanations"
    explanations.mkdir(exist_ok=True)
    args = argparse.Namespace(
        token_env="METACULUS_TOKEN",
        explanations_dir=str(explanations),
        plan=str(_plan(tmp_path, [POST])),
        bot_user_id=1,
    )
    return poll.cmd_repair_comments(args)


class TestOrphanPostsAPlaceholderOnce:
    def test_an_orphan_gets_one_value_free_placeholder_comment(self, tmp_path: Path, monkeypatch) -> None:
        posted: list[Any] = []
        rc = _repair(tmp_path, monkeypatch, {}, lambda m, p, t, params=None, body=None: posted.append((m, p, body)))
        assert rc == 5
        assert [(m, p) for m, p, _ in posted] == [("POST", "/comments/create/")], "a comment, never a forecast"
        assert posted[0][2]["text"] == poll.ORPHAN_PLACEHOLDER
        # Next poll: the comment listing may lag, but the marker file means it is never posted again.
        posted.clear()
        assert _repair(tmp_path, monkeypatch, {}, lambda m, p, t, params=None, body=None: posted.append(1)) == 0
        assert posted == []

    def test_a_failed_placeholder_is_not_retried_and_is_alerted(self, tmp_path: Path, monkeypatch) -> None:
        def down(*_a: Any, **_k: Any) -> Any:
            raise TimeoutError("x")

        assert _repair(tmp_path, monkeypatch, {}, down) == 4
        posted: list[Any] = []
        assert _repair(tmp_path, monkeypatch, {}, lambda *a, **k: posted.append(1)) == 0
        assert posted == []

    def test_the_orphan_alert_gives_no_re_forecast_advice(self) -> None:
        script = loop_script()
        assert "--force-posts" not in script
        assert "re-forecast" not in script.lower()
        assert "placeholder" in script


class TestRepairNeverSendsAThirdCopy:
    def _queue(self, tmp_path: Path) -> Path:
        d = tmp_path / "explanations"
        d.mkdir(exist_ok=True)
        path = d / f"{POST}_9.md"
        path.write_text("# SUMMARY\nx")
        return path

    def test_an_ambiguous_repair_failure_retires_the_file(self, tmp_path: Path, monkeypatch) -> None:
        path = self._queue(tmp_path)

        def timeout(*_a: Any, **_k: Any) -> Any:
            raise TimeoutError("x")

        assert _repair(tmp_path, monkeypatch, {POST + 1: ["other"]}, timeout) == 4
        assert not path.exists()
        assert path.with_suffix(".repair_failed").exists()
        posted: list[Any] = []
        _repair(tmp_path, monkeypatch, {POST + 1: ["other"]}, lambda *a, **k: posted.append(1))
        assert posted == [], "a comment that may have landed is never sent a third time"

    def test_a_rejected_repair_stays_queued_for_a_retry(self, tmp_path: Path, monkeypatch) -> None:
        path = self._queue(tmp_path)

        def rejected(*_a: Any, **_k: Any) -> Any:
            raise urllib.error.HTTPError("u", 400, "bad", Message(), io.BytesIO(b""))

        assert _repair(tmp_path, monkeypatch, {POST + 1: ["other"]}, rejected) == 4
        assert path.exists(), "a 4xx stored nothing, so the next poll may try again"


class TestRequestNeverRetriesAPost:
    def _urlopen(self, monkeypatch: pytest.MonkeyPatch, exc: BaseException) -> list[str]:
        calls: list[str] = []

        def urlopen(req: Any, timeout: float) -> Any:
            calls.append(req.get_method())
            raise exc

        monkeypatch.setattr(poll.urllib.request, "urlopen", urlopen)
        monkeypatch.setattr(poll.time, "sleep", lambda s: None)
        return calls

    @pytest.mark.parametrize(
        "exc",
        [
            TimeoutError("t"),
            urllib.error.URLError("down"),
            urllib.error.HTTPError("u", 502, "bad gateway", Message(), io.BytesIO(b"")),
        ],  # type: ignore[arg-type]
    )
    def test_a_post_is_sent_once(self, monkeypatch: pytest.MonkeyPatch, exc: BaseException) -> None:
        calls = self._urlopen(monkeypatch, exc)
        with pytest.raises(type(exc)):
            poll._request("POST", "/comments/create/", "t", body={"x": 1})
        assert calls == ["POST"]

    def test_a_get_is_still_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = self._urlopen(monkeypatch, TimeoutError("t"))
        with pytest.raises(TimeoutError):
            poll._request("GET", "/posts/", "t")
        assert calls == ["GET"] * poll.RETRIES


class TestInRunCommentIsSentOnce:
    """QA1-15 in the publish wrapper, with the production retry setting on the timeout layer."""

    async def test_a_timeout_is_not_retried_by_either_layer(self, hardened_publish: Path, monkeypatch) -> None:
        monkeypatch.setattr(publish_hardening, "PUBLISH_POST_RETRIES", 1)
        fake = _FakePost(comment_fails=True, saved_dir=hardened_publish)
        monkeypatch.setattr(requests, "post", fake)
        await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
        assert fake.events.count("comment") == 1
        assert publish_hardening.comments_queued() == 1

    async def test_a_429_is_retried_up_to_the_attempt_cap(self, hardened_publish: Path, monkeypatch) -> None:
        monkeypatch.setattr(publish_hardening, "PUBLISH_POST_RETRIES", 1)
        events: list[str] = []

        def post(url: str, *_a: Any, **_k: Any) -> Any:
            response = MagicMock()
            if url.endswith("/questions/forecast/"):
                events.append("forecast")
                response.raise_for_status.return_value = None
                return response
            events.append("comment")
            response.status_code = 429
            response.raise_for_status.side_effect = requests.HTTPError("429", response=response)
            return response

        def own_comments(url: str, *_a: Any, **_k: Any) -> Any:  # QA5 N-17: the check finds no comment yet
            response = MagicMock()
            response.raise_for_status.return_value = None
            response.json.return_value = {"results": [], "next": None}
            return response

        monkeypatch.setenv("METACULUS_BOT_USER_ID", "316812")
        monkeypatch.setattr(requests, "post", post)
        monkeypatch.setattr(requests, "get", own_comments)
        await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
        assert events.count("forecast") == 1
        assert events.count("comment") == COMMENT_POST_ATTEMPTS

    async def test_the_forecast_post_keeps_its_own_retry(self, hardened_publish: Path, monkeypatch) -> None:
        monkeypatch.setattr(publish_hardening, "PUBLISH_POST_RETRIES", 1)
        events: list[str] = []

        def post(url: str, *_a: Any, **_k: Any) -> Any:
            events.append(url)
            if url.endswith("/questions/forecast/") and len(events) == 1:
                # QA7 n3: a connect-phase blip sent nothing, so the forecast POST keeps its in-run retry.
                raise requests.ConnectionError(NewConnectionError(cast("Any", None), "blip"))
            response = MagicMock()
            response.raise_for_status.return_value = None
            return response

        def read_back(url: str, *_a: Any, **_k: Any) -> Any:  # QA5 N-02: the blip stored nothing
            response = MagicMock()
            response.raise_for_status.return_value = None
            response.json.return_value = {"question": {"id": 1001, "my_forecasts": {"latest": None, "history": []}}}
            return response

        monkeypatch.setattr(requests, "post", post)
        monkeypatch.setattr(requests, "get", read_back)
        monkeypatch.setattr(publish_hardening, "FORECAST_RECONCILE_WAIT_S", 0.0)
        await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
        assert sum(u.endswith("/questions/forecast/") for u in events) == 2
