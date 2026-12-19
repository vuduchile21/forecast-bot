"""QA5 N-09: explicit per-question publication states replace the mtime visibility hold.

The publish path (ft's real report body through the hardened client) writes the states to a real file; the loop's
real ``poll`` subcommand reads them and reconciles an ``unknown`` against the bot's own forecast history over real
HTTP (a loopback fake Metaculus). No path makes an unknown runnable because the close is near.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from metaculus_bot import publish_hardening
from metaculus_bot.question_state import QuestionStateError
from tests.fake_metaculus import FakeMetaculus, poll
from tests.fake_metaculus import fake_metaculus as fake_metaculus  # fixture re-export
from tests.test_m1_hardening import _binary_report
from tests.test_m1_hardening import hardened_publish as hardened_publish  # fixture re-export

POST, QID, SLUG = 11001, 1001, "spring-test"


def _ok() -> Any:
    response = MagicMock()
    response.raise_for_status.return_value = None
    return response


# ------------------------------------------------------------------ the publish path writes the states


@pytest.fixture
def state_file(hardened_publish: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "cache" / "question_state.json"
    monkeypatch.setenv("FORECAST_QUESTION_STATE_PATH", str(path))
    return path


def _state(path: Path) -> str:
    return json.loads(path.read_text())["questions"][str(QID)]["state"]


async def test_a_clean_publish_ends_complete(state_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def post(url: str, *_a: Any, **_k: Any) -> Any:
        seen.append(_state(state_file))  # the state on disk at the moment each POST goes out
        return _ok()

    monkeypatch.setattr(requests, "post", post)
    await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert seen[0] == "unknown", "write-ahead: unknown is on disk before the forecast POST"
    assert _state(state_file) == "complete"


async def test_a_queued_comment_ends_comment_pending(state_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def post(url: str, *_a: Any, **_k: Any) -> Any:
        if url.endswith("/comments/create/"):
            raise requests.ConnectionError("comment endpoint down")
        return _ok()

    monkeypatch.setattr(requests, "post", post)
    await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert _state(state_file) == "comment_pending"


async def test_an_ambiguous_unreadable_failure_stays_unknown(state_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(publish_hardening, "PUBLISH_POST_RETRIES", 1)
    monkeypatch.setattr(publish_hardening, "FORECAST_RECONCILE_WAIT_S", 0.0)

    def post(url: str, *_a: Any, **_k: Any) -> Any:
        raise requests.ConnectionError("reset after send")

    def get(url: str, *_a: Any, **_k: Any) -> Any:
        raise requests.ConnectionError("read failed")

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(publish_hardening.ForecastStateUnknownError):
        await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert _state(state_file) == "unknown"


async def test_a_refused_forecast_is_rejected(state_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def post(url: str, *_a: Any, **_k: Any) -> Any:
        response = MagicMock()
        response.status_code = 400
        response.raise_for_status.side_effect = requests.HTTPError("400", response=response)
        return response

    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(requests.HTTPError):
        await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert _state(state_file) == "rejected"


async def test_an_unwritable_state_file_sends_no_forecast(
    hardened_publish: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("a file where the cache directory should be")
    monkeypatch.setenv("FORECAST_QUESTION_STATE_PATH", str(blocker / "question_state.json"))
    posts: list[str] = []
    monkeypatch.setattr(requests, "post", lambda url, *_a, **_k: posts.append(url) or _ok())
    with pytest.raises(QuestionStateError):
        await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert not any(u.endswith("/questions/forecast/") for u in posts)


# ------------------------------------------------------------------ the poll reads and reconciles them


def _post(*, listed_forecast: bool, close_in: timedelta) -> dict[str, Any]:
    close = (datetime.now(UTC) + close_in).isoformat()
    mine = {"latest": {"v": 1} if listed_forecast else None, "history": [1] if listed_forecast else []}
    return {"id": POST, "question": {"id": QID, "scheduled_close_time": close, "my_forecasts": mine}}


def _poll(tmp_path: Path, fake: FakeMetaculus, state: str | None, age_s: float) -> tuple[dict[str, Any], dict]:
    qstate = tmp_path / "question_state.json"
    if state is not None:
        entry = {"post": POST, "state": state, "updated": time.time() - age_s}
        qstate.write_text(json.dumps({"version": 1, "questions": {str(QID): entry}}))
    out = tmp_path / "plan.json"
    rc = poll.main(
        [
            *("poll", "--mode", f"tournament={SLUG}", "--ledger", str(tmp_path / "l.json")),
            *("--out", str(out), "--state", str(qstate)),
        ]
    )
    assert rc == 0
    states = json.loads(qstate.read_text())["questions"] if qstate.exists() else {}
    return json.loads(out.read_text())["modes"]["tournament"], states


@pytest.fixture
def listed(fake_metaculus: FakeMetaculus) -> FakeMetaculus:
    """The listing shows NO bot forecast, and the post closes in 5 minutes (the old bypass window)."""
    fake_metaculus.posts[POST] = _post(listed_forecast=False, close_in=timedelta(minutes=5))
    fake_metaculus.listing[SLUG] = [POST]
    return fake_metaculus


def test_a_young_unknown_is_held_even_minutes_before_close(tmp_path: Path, listed: FakeMetaculus) -> None:
    plan, _ = _poll(tmp_path, listed, "unknown", age_s=60)
    assert plan["next_batch"] == []
    assert plan["awaiting_visibility"] == [POST]


def test_an_old_unknown_whose_history_is_absent_is_rejected_and_runnable(tmp_path: Path, listed: FakeMetaculus) -> None:
    plan, states = _poll(tmp_path, listed, "unknown", age_s=3600)
    assert ("GET", f"/posts/{POST}/") in listed.calls, "reconciled on a fresh read of its own history"
    assert plan["next_batch"] == [POST]
    assert states[str(QID)]["state"] == "rejected"


def test_an_unknown_whose_history_shows_the_forecast_becomes_accepted(tmp_path: Path, listed: FakeMetaculus) -> None:
    listed.posts[POST] = _post(listed_forecast=True, close_in=timedelta(minutes=5))
    listed.listing[SLUG] = []  # the fresh read sees it, the stale listing does not
    listed.posts[POST + 1] = {**_post(listed_forecast=False, close_in=timedelta(minutes=5)), "id": POST}
    listed.listing[SLUG] = [POST + 1]
    plan, states = _poll(tmp_path, listed, "unknown", age_s=3600)
    assert plan["next_batch"] == []
    assert states[str(QID)]["state"] == "accepted"


def test_an_unreadable_history_keeps_it_unknown_and_alerts(tmp_path: Path, listed: FakeMetaculus) -> None:
    listed.fail_get = {f"/posts/{POST}/"}
    plan, states = _poll(tmp_path, listed, "unknown", age_s=3600)
    assert plan["next_batch"] == []
    assert plan["unknown_alert"] == [POST]
    assert states[str(QID)]["state"] == "unknown"


@pytest.mark.parametrize("landed", ["accepted", "comment_pending", "complete"])
def test_a_landed_state_is_never_rerun_on_a_lagging_listing(tmp_path: Path, listed: FakeMetaculus, landed: str) -> None:
    plan, _ = _poll(tmp_path, listed, landed, age_s=3600)
    assert plan["next_batch"] == []


@pytest.mark.parametrize("fresh", [None, "rejected"])
def test_not_attempted_and_rejected_run(tmp_path: Path, listed: FakeMetaculus, fresh: str | None) -> None:
    plan, _ = _poll(tmp_path, listed, fresh, age_s=0)
    assert plan["next_batch"] == [POST]


def test_an_unreadable_state_file_fails_the_poll(tmp_path: Path, listed: FakeMetaculus) -> None:
    (tmp_path / "question_state.json").write_text("{not json")
    with pytest.raises(json.JSONDecodeError):
        _poll(tmp_path, listed, None, age_s=0)
