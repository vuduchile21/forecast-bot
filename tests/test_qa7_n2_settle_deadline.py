"""QA7 n2: the settle after an ambiguous forecast failure never runs past the close or the run deadline.

Real thread timing at the transport seam, scaled down: the read-back is 6 reads x 0.25 s (1.5 s) and the orphan wait
3 s, against a close or RUN_DEADLINE_EPOCH well under a second away. The settle must end by that bound, never send a
second POST, log ``FORECAST_STATE_UNKNOWN_AT_DEADLINE``, and the loop's real alert scanner must raise an alert on it.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests
from forecasting_tools.data_models.binary_report import BinaryReport
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from metaculus_bot import publish_hardening
from metaculus_bot.publish_hardening import ForecastStateUnknownError
from tests.loop_bash_harness import REPO
from tests.pipeline_test_helpers import make_real_binary_question
from tests.test_m1_hardening import EXPLANATION
from tests.test_m1_hardening import hardened_publish as hardened_publish  # fixture re-export

QID = 1001
POST = QID + 10000
MARGIN = 0.1


def _ok() -> Any:
    response = MagicMock()
    response.raise_for_status.return_value = None
    return response


class Server:
    """``mode``: ``read_timeout`` (raises, stores ``commit_after_s`` later, 0 = never) or ``block`` (holds ``block_s``)."""

    def __init__(self, mode: str, *, commit_after_s: float = 0.0, block_s: float = 0.0) -> None:
        self.mode, self.commit_after_s, self.block_s = mode, commit_after_s, block_s
        self.stored: list[Any] = []
        self.forecast_posts = 0
        self.lock = threading.Lock()

    def post(self, url: str, *_a: Any, json: Any = None, **_k: Any) -> Any:
        if not url.endswith("/questions/forecast/"):
            return _ok()
        with self.lock:
            self.forecast_posts += 1
        if self.mode == "block":
            time.sleep(self.block_s)
            self.stored.append(json)
            return _ok()
        if self.commit_after_s:
            threading.Timer(self.commit_after_s, lambda: self.stored.append(json)).start()
        raise requests.ReadTimeout("read timed out")

    def get(self, url: str, *_a: Any, **_k: Any) -> Any:
        response = _ok()
        latest = {"v": 1} if self.stored else None
        response.json.return_value = {"id": POST, "question": {"id": QID, "my_forecasts": {"latest": latest}}}
        return response


@pytest.fixture
def server(hardened_publish: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(publish_hardening, "PUBLISH_POST_RETRIES", 1)
    monkeypatch.setattr(publish_hardening, "PUBLISH_POST_TIMEOUT", 0.3)
    monkeypatch.setattr(publish_hardening, "FORECAST_RECONCILE_WAIT_S", 0.25)
    monkeypatch.setattr(publish_hardening, "FORECAST_RECONCILE_READS", 6)
    monkeypatch.setattr(publish_hardening, "FORECAST_ORPHAN_WAIT_S", 3.0)
    monkeypatch.setattr(publish_hardening, "SETTLE_DEADLINE_MARGIN_S", MARGIN)
    monkeypatch.delenv("RUN_DEADLINE_EPOCH", raising=False)

    def install(srv: Server) -> Server:
        monkeypatch.setattr(requests, "post", srv.post)
        monkeypatch.setattr(requests, "get", srv.get)
        return srv

    return install


def _report(close_in_s: float) -> BinaryReport:
    q = make_real_binary_question(qid=QID, close_time=datetime.now(UTC) + timedelta(seconds=close_in_s))
    return BinaryReport(question=q, prediction=0.4, explanation=EXPLANATION)


def _deadline_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORECAST_STATE_UNKNOWN_AT_DEADLINE")]


async def test_a_read_back_near_the_close_ends_by_the_close(server: Any, caplog: pytest.LogCaptureFixture) -> None:
    srv = server(Server("read_timeout"))
    close_in = 0.7  # the full read-back (1.5 s) would run 0.8 s past the close
    started = time.monotonic()
    with pytest.raises(ForecastStateUnknownError):
        await _report(close_in).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert time.monotonic() - started < close_in + 0.25, "the settle stopped at the close"
    assert srv.forecast_posts == 1, "never a blind retry"
    assert _deadline_lines(caplog) == [f"FORECAST_STATE_UNKNOWN_AT_DEADLINE: post={POST} question={QID} reason=close"]


async def test_a_read_back_near_the_run_deadline_ends_by_it(
    server: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    srv = server(Server("read_timeout"))
    monkeypatch.setenv("RUN_DEADLINE_EPOCH", str(time.time() + 0.7))
    started = time.monotonic()
    with pytest.raises(ForecastStateUnknownError):
        await _report(3600).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert time.monotonic() - started < 0.95
    assert srv.forecast_posts == 1
    assert [line.rsplit("=", 1)[1] for line in _deadline_lines(caplog)] == ["run_deadline"]


async def test_the_orphan_wait_is_bounded_by_the_close(server: Any, caplog: pytest.LogCaptureFixture) -> None:
    srv = server(Server("block", block_s=2.5))  # the POST holds its worker past the 3 s orphan bound's budget
    started = time.monotonic()
    with pytest.raises(ForecastStateUnknownError):
        await _report(1.0).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert time.monotonic() - started < 1.3, "the orphan wait ended at the close, not after 3 s"
    assert srv.forecast_posts == 1, "the worker may still land: nothing more is sent"
    assert len(_deadline_lines(caplog)) == 1


async def test_a_commit_seen_before_the_close_is_still_reconciled(
    server: Any, caplog: pytest.LogCaptureFixture
) -> None:
    srv = server(Server("read_timeout", commit_after_s=0.1))
    await _report(0.9).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert srv.forecast_posts == 1
    assert _deadline_lines(caplog) == []
    assert any(r.getMessage().startswith("FORECAST_RECONCILED: post=") for r in caplog.records)


async def test_far_from_any_deadline_the_full_window_runs(server: Any, caplog: pytest.LogCaptureFixture) -> None:
    srv = server(Server("read_timeout"))
    started = time.monotonic()
    with pytest.raises(ForecastStateUnknownError):
        await _report(3600).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert time.monotonic() - started >= 6 * 0.25
    assert srv.forecast_posts == 1
    assert _deadline_lines(caplog) == []


def test_the_terminal_unknown_is_alerted_and_shown(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR):
        publish_hardening._unknown_at_deadline(POST, QID, "close")
    line = f"2027-01-10 10:00:00,000 - metaculus_bot.publish_hardening - ERROR - {caplog.records[-1].getMessage()}"
    log = tmp_path / "run.log"
    log.write_text(line + "\n")
    alerts = subprocess.run(
        [sys.executable, str(REPO / ".github/scripts/loop_alerts.py"), "scan-run", "--log", str(log), "--mode", "t"],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout
    assert alerts.startswith("forecast-unknown-at-deadline\t")
    assert str(POST) in alerts
    console = subprocess.run(
        [sys.executable, str(REPO / ".github/scripts/safe_log_filter.py"), str(log)],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout
    assert console.strip() == line.split(" - ERROR - ", 1)[1]
