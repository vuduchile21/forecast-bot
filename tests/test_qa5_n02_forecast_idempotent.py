"""QA5 N-02: a forecast POST that failed ambiguously is read back before any second POST.

Real HTTP failures at the transport seam (``requests.post`` timing out after "landing", a 502), and a real
read-back through ``requests.get`` of the post's ``my_forecasts`` block.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import requests
from forecasting_tools.helpers.metaculus_client import MetaculusClient
from urllib3.exceptions import NewConnectionError

from metaculus_bot import publish_hardening
from metaculus_bot.publish_hardening import ForecastStateUnknownError
from tests.test_m1_hardening import _binary_report
from tests.test_m1_hardening import hardened_publish as hardened_publish  # fixture re-export

POST, QID = 11001, 1001


def _ok() -> Any:
    response = MagicMock()
    response.raise_for_status.return_value = None
    return response


class Server:
    """The forecast endpoint: ``store_then_fail`` stores the forecast and then drops the connection."""

    def __init__(self, *, store_then_fail: int = 0, fail_without_store: int = 0, readable: bool = True) -> None:
        self.store_then_fail = store_then_fail
        self.fail_without_store = fail_without_store
        self.readable = readable
        self.stored: list[Any] = []
        self.comments: list[Any] = []
        self.forecast_posts = 0

    def post(self, url: str, *_a: Any, json: Any = None, **_k: Any) -> Any:
        if url.endswith("/questions/forecast/"):
            self.forecast_posts += 1
            if self.fail_without_store:
                self.fail_without_store -= 1
                # QA7 n3: refused in the connect phase, so nothing was sent (the only in-run retry case).
                raise requests.ConnectionError(NewConnectionError(cast("Any", None), "refused before send"))
            self.stored.append(json)
            if self.store_then_fail:
                self.store_then_fail -= 1
                raise requests.ConnectionError("connection reset after the server stored it")
            return _ok()
        self.comments.append(json)
        return _ok()

    def get(self, url: str, *_a: Any, **_k: Any) -> Any:
        if not self.readable:
            raise requests.ConnectionError("read failed")
        assert url.endswith(f"/posts/{POST}/")
        response = _ok()
        latest = {"forecast_values": [1]} if self.stored else None
        response.json.return_value = {
            "id": POST,
            "question": {"id": QID, "my_forecasts": {"latest": latest, "history": []}},
        }
        return response


@pytest.fixture
def server(hardened_publish: Path, monkeypatch: pytest.MonkeyPatch) -> Server:
    monkeypatch.setattr(publish_hardening, "PUBLISH_POST_RETRIES", 1)
    monkeypatch.setattr(publish_hardening, "FORECAST_RECONCILE_WAIT_S", 0.0)
    srv = Server()
    monkeypatch.setattr(requests, "post", srv.post)
    monkeypatch.setattr(requests, "get", srv.get)
    return srv


async def test_a_forecast_that_landed_is_not_posted_again(server: Server) -> None:
    server.store_then_fail = 1
    await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert server.forecast_posts == 1, "the read-back found it, so no second forecast POST"
    assert len(server.stored) == 1
    assert len(server.comments) == 1, "the comment still goes out"


async def test_a_forecast_that_did_not_land_is_retried_once(server: Server) -> None:
    server.fail_without_store = 1
    await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert server.forecast_posts == 2
    assert len(server.stored) == 1


async def test_an_unreadable_state_posts_nothing_more(server: Server, caplog) -> None:
    server.store_then_fail = 1
    server.readable = False
    with pytest.raises(ForecastStateUnknownError):
        await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    assert server.forecast_posts == 1
    assert server.comments == []
    assert any(r.getMessage().startswith("FORECAST_STATE_UNKNOWN: post=11001") for r in caplog.records)
