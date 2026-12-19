"""QA5 N-15: the G2 pull caches only sanitized closed or resolved records, never the raw authenticated page.

A FixtureTransport serves a raw page carrying the bot's own forecast and an open group sibling; the test then
reads every file the real on-disk cache holds.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from backtest.net import FixtureTransport, Http, Response
from backtest.pull_questions import BASE_URL, MetaculusClient

NOW = datetime(2026, 12, 1, tzinfo=UTC)
SLUG = "minibench-2026-11-16"


def _q(qid: int, status: str, close: str = "2026-11-16T18:00:00Z") -> dict:
    return {
        "id": qid,
        "type": "binary",
        "status": status,
        "scheduled_close_time": close,
        "resolution": "yes" if status == "resolved" else None,
        "my_forecasts": {"latest": {"forecast_values": [0.37, 0.63]}},  # the bot's own forecast
        "user_permission": "forecaster",
    }


def _page() -> dict:
    return {
        "next": None,
        "results": [
            {"id": 1, "title": "single", "question": _q(11, "resolved"), "user_vote": 1},
            {
                "id": 2,
                "title": "group",
                "group_of_questions": {"questions": [_q(21, "resolved"), _q(22, "open", "2027-03-01T00:00:00Z")]},
            },
            {"id": 3, "title": "upcoming", "question": _q(31, "upcoming", "2027-01-01T00:00:00Z")},
            {"id": 4, "title": "closed but close ahead", "question": _q(41, "closed", "2027-01-01T00:00:00Z")},
        ],
    }


def _pull(tmp_path: Path) -> tuple[list[dict], FixtureTransport]:
    tr = FixtureTransport()
    tr.add(f"{BASE_URL}/posts/", Response(200, json.dumps(_page())))
    http = Http(tr, cache_dir=tmp_path / "c", min_interval=0.0)
    return MetaculusClient(http, "SECRET-TOKEN").resolved_posts(SLUG, now=NOW), tr


def test_only_done_questions_are_kept(tmp_path: Path) -> None:
    posts, _ = _pull(tmp_path)
    assert [p["id"] for p in posts] == [1, 2]
    assert [q["id"] for q in posts[1]["group_of_questions"]["questions"]] == [21], "the open sibling is dropped"


def test_the_cache_holds_no_user_data_and_no_open_question(tmp_path: Path) -> None:
    _pull(tmp_path)
    files = list((tmp_path / "c").glob("*.json"))
    assert files, "the sanitized page is cached"
    blob = "".join(f.read_text() for f in files)
    for leaked in ("my_forecasts", "0.37", "user_permission", "user_vote", '"id": 22', '"id": 31', '"id": 41'):
        assert leaked not in blob, leaked


def test_the_sanitized_cache_is_reused(tmp_path: Path) -> None:
    _, tr = _pull(tmp_path)
    posts, tr2 = _pull(tmp_path)
    assert len(tr.calls) == 1
    assert tr2.calls == [], "the second pull is served from the sanitized cache"
    assert [p["id"] for p in posts] == [1, 2]
