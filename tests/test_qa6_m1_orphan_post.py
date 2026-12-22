"""QA6 M1: a forecast POST that times out while it is still running is never sent a second time.

Real thread timing at the transport seam: ``requests.post`` blocks on its worker thread past the caller-side timeout
and then lands, or raises a read timeout and the server commits later. The read-back goes through ``requests.get``
of the post's ``my_forecasts`` block. Every case must end with exactly one stored forecast.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from metaculus_bot import publish_hardening
from metaculus_bot.publish_hardening import ForecastStateUnknownError
from tests.test_m1_hardening import _binary_report
from tests.test_m1_hardening import hardened_publish as hardened_publish  # fixture re-export

POST, QID = 11001, 1001


def _ok() -> Any:
    response = MagicMock()
    response.raise_for_status.return_value = None
    return response


class SlowServer:
    """``block_s``: the first forecast POST holds its worker this long, then stores and answers 200.
    ``commit_after_timeout_s``: the first forecast POST raises a read timeout and the server stores it this much later.
    ``comment_block_s``: the first comment POST holds its worker this long, then stores and answers 200."""

    def __init__(self, *, block_s: float = 0.0, commit_after_timeout_s: float = 0.0, comment_block_s: float = 0.0):
        self.block_s = block_s
        self.commit_after_timeout_s = commit_after_timeout_s
        self.comment_block_s = comment_block_s
        self.lock = threading.Lock()
        self.stored: list[Any] = []
        self.comments: list[Any] = []
        self.forecast_posts = 0
        self.comment_posts = 0

    def post(self, url: str, *_a: Any, json: Any = None, **_k: Any) -> Any:
        if url.endswith("/questions/forecast/"):
            with self.lock:
                self.forecast_posts += 1
                first = self.forecast_posts == 1
            if first and self.commit_after_timeout_s:
                threading.Timer(self.commit_after_timeout_s, lambda: self.stored.append(json)).start()
                raise requests.ReadTimeout("read timed out (server still processing)")
            if first and self.block_s:
                time.sleep(self.block_s)
            self.stored.append(json)
            return _ok()
        with self.lock:
            self.comment_posts += 1
            first = self.comment_posts == 1
        if first and self.comment_block_s:
            time.sleep(self.comment_block_s)
        self.comments.append(json)
        return _ok()

    def get(self, url: str, *_a: Any, **_k: Any) -> Any:
        response = _ok()
        latest = {"forecast_values": [1]} if self.stored else None
        response.json.return_value = {"id": POST, "question": {"id": QID, "my_forecasts": {"latest": latest}}}
        return response


@pytest.fixture
def slow(hardened_publish: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(publish_hardening, "PUBLISH_POST_RETRIES", 1)  # the production value
    monkeypatch.setattr(publish_hardening, "PUBLISH_POST_TIMEOUT", 0.3)  # caller-side timeout, scaled down
    monkeypatch.setattr(publish_hardening, "FORECAST_RECONCILE_WAIT_S", 0.25)
    monkeypatch.setattr(publish_hardening, "FORECAST_RECONCILE_READS", 6)
    monkeypatch.setattr(publish_hardening, "FORECAST_ORPHAN_WAIT_S", 3.0)

    def install(srv: SlowServer) -> SlowServer:
        monkeypatch.setattr(requests, "post", srv.post)
        monkeypatch.setattr(requests, "get", srv.get)
        return srv

    return install


async def test_a_post_that_lands_after_the_caller_timeout_is_stored_once(slow: Any) -> None:
    srv = slow(SlowServer(block_s=1.2))  # well past the 0.3 s caller timeout, inside the orphan bound
    await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    await asyncio.sleep(0.3)
    assert srv.forecast_posts == 1, "no second POST while the first was still running"
    assert len(srv.stored) == 1
    assert len(srv.comments) == 1


async def test_a_read_timeout_then_a_slow_commit_is_stored_once(slow: Any) -> None:
    srv = slow(SlowServer(commit_after_timeout_s=1.0))  # the server commits 1 s after the client gave up
    await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    await asyncio.sleep(1.2)
    assert srv.forecast_posts == 1, "the polled read-back saw the late commit; nothing was re-sent"
    assert len(srv.stored) == 1


async def test_a_post_still_running_past_the_bound_is_left_unknown(
    slow: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(publish_hardening, "FORECAST_ORPHAN_WAIT_S", 0.3)
    srv = slow(SlowServer(block_s=1.5))
    with pytest.raises(ForecastStateUnknownError):
        await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    await asyncio.sleep(1.5)
    assert srv.forecast_posts == 1, "no retry: the worker may still have been sending"
    assert len(srv.stored) == 1
    assert srv.comments == []
    assert any(r.getMessage().startswith("FORECAST_STATE_UNKNOWN: post=") for r in caplog.records)


async def test_an_in_run_comment_that_lands_late_is_sent_once(slow: Any) -> None:
    srv = slow(SlowServer(comment_block_s=1.0))
    await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    await asyncio.sleep(1.0)
    assert srv.comment_posts == 1
    assert len(srv.comments) == 1
    assert len(srv.stored) == 1


def test_an_unscoped_comment_post_is_not_resent_while_its_worker_runs(slow: Any) -> None:
    """The same rule for a comment POST outside a publish scope: wait for the timed-out worker, never resend."""
    srv = slow(SlowServer(comment_block_s=1.0))
    MetaculusClient(token="t").post_question_comment(POST, "text")
    assert srv.comment_posts == 1
    assert len(srv.comments) == 1
