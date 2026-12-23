"""QA7 n3: a server that commits after the whole read-back window never gets a second forecast POST.

Real thread timing at the transport seam: the forecast POST raises a read timeout (or answers 502) and the fake server
stores it later, after every in-run read has said absent. The publish path must leave the question ``unknown`` and
send nothing more. The loop's real poll logic then reconciles it on every poll: held while absent inside the duplicate
guard N (``VISIBILITY_HOLD_S``, 20 min), present once the late commit shows, and runnable only after N. A failure in
the connect phase (nothing was sent) is still retried in-run.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import requests
from forecasting_tools.helpers.metaculus_client import MetaculusClient
from urllib3.exceptions import NewConnectionError

from metaculus_bot import publish_hardening
from metaculus_bot.publish_hardening import ForecastStateUnknownError
from tests.fake_metaculus import poll
from tests.test_m1_hardening import _binary_report
from tests.test_m1_hardening import hardened_publish as hardened_publish  # fixture re-export

POST, QID = 11001, 1001


def _ok() -> Any:
    response = MagicMock()
    response.raise_for_status.return_value = None
    return response


class LateCommitServer:
    """The first forecast POST fails (``first``) and is stored ``commit_after_s`` later (0: never stored)."""

    def __init__(self, first: str, commit_after_s: float) -> None:
        self.first = first
        self.commit_after_s = commit_after_s
        self.lock = threading.Lock()
        self.stored: list[Any] = []
        self.forecast_posts = 0

    def post(self, url: str, *_a: Any, json: Any = None, **_k: Any) -> Any:
        if not url.endswith("/questions/forecast/"):
            return _ok()
        with self.lock:
            self.forecast_posts += 1
            first = self.forecast_posts == 1
        if first:
            if self.commit_after_s:
                threading.Timer(self.commit_after_s, lambda: self.stored.append(json)).start()
            if self.first == "read_timeout":
                raise requests.ReadTimeout("read timed out (server still processing)")
            if self.first == "502":
                response = MagicMock()
                response.status_code = 502
                response.raise_for_status.side_effect = requests.HTTPError("502 Bad Gateway", response=response)
                return response
            if self.first == "refused":
                cause = NewConnectionError(
                    cast("Any", None), "Failed to establish a new connection: [Errno 111] refused"
                )
                raise requests.ConnectionError(cause)
        self.stored.append(json)
        return _ok()

    def post_view(self) -> dict[str, Any]:
        latest = {"forecast_values": [1]} if self.stored else None
        return {"id": POST, "question": {"id": QID, "my_forecasts": {"latest": latest, "history": []}}}

    def get(self, url: str, *_a: Any, **_k: Any) -> Any:
        response = _ok()
        response.json.return_value = self.post_view()
        return response


@pytest.fixture
def server(hardened_publish: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(publish_hardening, "PUBLISH_POST_RETRIES", 1)  # the production value
    monkeypatch.setattr(publish_hardening, "PUBLISH_POST_TIMEOUT", 0.3)
    monkeypatch.setattr(publish_hardening, "FORECAST_RECONCILE_WAIT_S", 0.05)
    monkeypatch.setattr(publish_hardening, "FORECAST_RECONCILE_READS", 4)  # the window is ~0.2 s, scaled down
    monkeypatch.setattr(publish_hardening, "FORECAST_ORPHAN_WAIT_S", 1.0)
    state = tmp_path / "cache" / "question_state.json"
    monkeypatch.setenv("FORECAST_QUESTION_STATE_PATH", str(state))

    def install(srv: LateCommitServer) -> tuple[LateCommitServer, Path]:
        monkeypatch.setattr(requests, "post", srv.post)
        monkeypatch.setattr(requests, "get", srv.get)
        return srv, state

    return install


def _poll_verdict(srv: LateCommitServer, state: Path, at: float) -> str:
    states = poll.load_states(state)
    listed = {"id": QID, "my_forecasts": {"latest": None, "history": []}}  # the listing lags: absent
    return poll.question_runnable(listed, POST, states, at, lambda _pid: srv.post_view(), {})


@pytest.mark.parametrize("first", ["read_timeout", "502"])
async def test_a_commit_after_the_read_window_is_never_posted_twice(server: Any, first: str) -> None:
    srv, state = server(LateCommitServer(first, commit_after_s=0.8))  # well after the ~0.2 s read window
    with pytest.raises(ForecastStateUnknownError):
        await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert srv.forecast_posts == 1, "absence in the read window is not proof: no second POST in-run"
    entry = json.loads(state.read_text())["questions"][str(QID)]
    assert entry["state"] == "unknown"
    posted_at = float(entry["posted_at"])
    # The next poll, still before the late commit, inside N: held, never runnable.
    assert _poll_verdict(srv, state, time.time()) == "hold"
    await asyncio.sleep(1.0)
    assert len(srv.stored) == 1, "the server committed late"
    # A later poll sees the commit and settles it; even past N it is never runnable again.
    assert _poll_verdict(srv, state, posted_at + poll.VISIBILITY_HOLD_S + 60) == "present"
    assert len(srv.stored) == 1


async def test_a_post_that_never_landed_is_rerun_only_after_n(server: Any) -> None:
    srv, state = server(LateCommitServer("read_timeout", commit_after_s=0.0))  # stored nothing
    with pytest.raises(ForecastStateUnknownError):
        await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert srv.forecast_posts == 1
    posted_at = float(json.loads(state.read_text())["questions"][str(QID)]["posted_at"])
    assert poll.VISIBILITY_HOLD_S >= 10 * 60, "N is at least 10 minutes"
    for minutes in (1, 5, 9.9, poll.VISIBILITY_HOLD_S / 60 - 0.5):
        assert _poll_verdict(srv, state, posted_at + minutes * 60) == "hold", minutes
    assert _poll_verdict(srv, state, posted_at + poll.VISIBILITY_HOLD_S + 1) == "runnable"


async def test_the_guard_counts_from_the_post_not_from_a_later_write(server: Any) -> None:
    srv, state = server(LateCommitServer("read_timeout", commit_after_s=0.0))
    with pytest.raises(ForecastStateUnknownError):
        await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    data = json.loads(state.read_text())
    entry = data["questions"][str(QID)]
    posted_at = float(entry["posted_at"])
    entry["updated"] = posted_at - poll.VISIBILITY_HOLD_S * 2  # some other write left an old "updated"
    state.write_text(json.dumps(data))
    assert _poll_verdict(srv, state, posted_at + 60) == "hold"


async def test_a_connect_phase_failure_is_still_retried_in_run(server: Any) -> None:
    srv, state = server(LateCommitServer("refused", commit_after_s=0.0))
    await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert srv.forecast_posts == 2, "the refused connection sent nothing, so the retry is safe"
    assert len(srv.stored) == 1
    assert json.loads(state.read_text())["questions"][str(QID)]["state"] == "complete"


def test_the_plan_never_runs_a_held_unknown(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    states = {str(QID): {"post": POST, "state": "unknown", "posted_at": now.timestamp() - 5 * 60}}
    post = {"id": POST, "question": {"id": QID, "my_forecasts": {"latest": None, "history": []}}}
    plan = poll.plan_mode([post], {}, now, states, reconcile=lambda _pid: post)
    assert plan["next_batch"] == []
    assert plan["awaiting_visibility"] == [POST]
