"""pull_questions: pagination, 1 req/s pacing, cache, resolved-only filter, aggregate extraction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backtest.net import FixtureTransport, Http, Response
from backtest.pull_questions import MetaculusClient, extract_question, minibench_candidates, pull, questions_on_post

FIX = Path(__file__).parent / "fixtures"
API = "https://www.metaculus.com/api"


def _q(qid, qtype="binary", status="resolved", resolution="no", **kw):
    q = {
        "id": qid,
        "title": f"Q{qid}",
        "type": qtype,
        "status": status,
        "resolution": resolution,
        "open_time": "2026-11-30T15:00:00Z",
        "actual_close_time": "2026-11-30T18:00:00Z",
        "scheduled_close_time": "2026-11-30T18:00:00Z",
        "resolution_criteria": "rc",
        "fine_print": "fp",
        "aggregations": {
            "recency_weighted": {
                "history": [
                    {"start_time": 1764514800.0, "end_time": None, "centers": [0.3]}
                ],  # no forecast_values on list pages
                "latest": {
                    "start_time": 1764514800.0,
                    "end_time": None,
                    "centers": [0.3],
                    "forecast_values": [0.7, 0.3],
                    "forecaster_count": 40,
                },
                "score_data": {
                    "disagreement_forecasts": {
                        "forecasts": [
                            {
                                "author_id": 1,
                                "author_username": "metac-gpt-5+asknews",
                                "start_time": 1764514000.0,
                                "end_time": None,
                                "values": [0.6, 0.4],
                            },
                            {
                                "author_id": 2,
                                "author_username": "someotherbot",
                                "start_time": 1764514000.0,
                                "end_time": None,
                                "values": [0.9, 0.1],
                            },
                        ]
                    }
                },
            }
        },
    }
    q.update(kw)
    return q


def _pages():
    p1 = {
        "next": f"{API}/posts/?offset=100",
        "results": [
            {"id": 10, "title": "Q10", "status": "resolved", "question": _q(10)},
            {
                "id": 11,
                "title": "group",
                "status": "resolved",
                "group_of_questions": {
                    "questions": [
                        _q(
                            12,
                            "numeric",
                            resolution="4.2",
                            scaling={"range_min": 3, "range_max": 5, "zero_point": None},
                            open_lower_bound=True,
                            open_upper_bound=False,
                        ),
                        _q(13, "numeric", status="closed", resolution=None),
                    ]
                },
            },  # not resolved: must never be written
        ],
    }
    p2 = {
        "next": None,
        "results": [
            {"id": 20, "title": "[PRACTICE] x", "status": "resolved", "question": _q(20)},
            {"id": 21, "title": "d", "status": "resolved", "question": _q(21, "date", resolution="2026-12-01")},
            {"id": 22, "title": "a", "status": "resolved", "question": _q(22, resolution="annulled")},
        ],
    }
    return p1, p2


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def _client(tmp_path, tr, clock=None):
    clock = clock or Clock()
    http = Http(tr, cache_dir=tmp_path / "c", min_interval=1.0, sleep=clock.sleep, clock=clock)
    return MetaculusClient(http, "SECRET-TOKEN"), http, clock


def _transport():
    p1, p2 = _pages()
    tr = FixtureTransport()
    tr.add(f"{API}/projects/tournaments/minibench-2026-11-30/", Response(200, "{}"))
    tr.add(
        f"{API}/posts/?limit=100&offset=0&statuses=resolved&tournaments=minibench-2026-11-30&with_cp=true",
        Response(200, json.dumps(p1)),
    )
    tr.add(
        f"{API}/posts/?limit=100&offset=100&statuses=resolved&tournaments=minibench-2026-11-30&with_cp=true",
        Response(200, json.dumps(p2)),
    )
    return tr


def test_pull_paginates_filters_and_extracts(tmp_path):
    tr = _transport()
    seen_headers = []
    orig = tr.__call__

    def spy(url, params, headers):
        seen_headers.append(headers)
        return orig(url, params, headers)

    client, http, clock = _client(tmp_path, spy)
    res = pull(client, ["minibench-2026-11-30", "minibench-2026-11-29"])
    assert res["slugs_found"] == ["minibench-2026-11-30"] and res["slugs_absent"] == ["minibench-2026-11-29"]
    ids = sorted(q["question_id"] for q in res["questions"])
    assert ids == [10, 12]  # closed, practice, date, annulled are dropped
    b = next(q for q in res["questions"] if q["question_id"] == 10)
    assert b["cp"]["p_yes"] == pytest.approx(0.3) and b["cp"]["forecaster_count"] == 40
    assert b["template_bots"] == ["metac-gpt-5+asknews"]
    assert [x["p_yes"] for x in b["bot_forecasts"]] == [0.4, 0.1]
    assert b["resolution_criteria"] == "rc" and b["fine_print"] == "fp" and b["open_time"] == "2026-11-30T15:00:00Z"
    n = next(q for q in res["questions"] if q["question_id"] == 12)
    assert n["scaling"]["range_min"] == 3 and n["open_lower_bound"] is True and n["open_upper_bound"] is False
    assert all(h.get("Authorization") == "Token SECRET-TOKEN" for h in seen_headers)
    # 1 req/s: every request start at least 1 s after the previous one (same host)
    starts = [t for t, _ in http.request_log]
    assert len(starts) == 4 and all(b - a >= 1.0 - 1e-9 for a, b in zip(starts, starts[1:], strict=False))
    # the token never lands in the cache
    assert all("SECRET-TOKEN" not in p.read_text() for p in (tmp_path / "c").iterdir())


def test_pull_is_cached(tmp_path):
    tr = _transport()
    client, http, _ = _client(tmp_path, tr)
    pull(client, ["minibench-2026-11-30"], probe=False)
    n1 = http.n_requests
    client2, http2, _ = _client(tmp_path, tr)
    res = pull(client2, ["minibench-2026-11-30"], probe=False)
    assert n1 == 2 and http2.n_requests == 0 and http2.n_cache_hits == 2 and res["n_questions"] == 2


def test_rate_limit_retry_after(tmp_path):
    calls = {"n": 0}

    def tr(url, params, headers):
        calls["n"] += 1
        if calls["n"] == 1:
            return Response(429, "slow down", {"Retry-After": "7"})
        return Response(200, json.dumps({"next": None, "results": []}))

    client, http, clock = _client(tmp_path, tr)
    assert client.resolved_posts("x") == []
    assert calls["n"] == 2 and clock.t >= 7


def test_recorded_mantic_payload_field_names():
    """nostream's recorded with_cp list page (Mantic, a Metaculus fork): the field names we read exist there."""
    data = json.loads((FIX / "mantic_resolved_list_with_cp_2026_09_09.json").read_text())
    recs = [extract_question(p, q, "series-1") for p in data["results"] for q in questions_on_post(p)]
    recs = [r for r in recs if r]
    assert recs, "resolved questions must extract"
    with_cp = [r for r in recs if r["cp"]]
    with_bots = [r for r in recs if r["bot_forecasts"]]
    assert with_cp and with_bots
    r = with_cp[0]
    assert r["type"] in ("binary", "numeric", "discrete") and r["open_time"] and r["resolution"]
    if r["type"] != "binary":
        assert len(r["cp"]["forecast_values"]) == len(r["scaling"]["continuous_range"])
    assert all(b["author_username"] for b in with_bots[0]["bot_forecasts"])


def test_minibench_candidates():
    c = minibench_candidates(jitter_days=0)
    assert (
        c[0] == "minibench-2026-11-30"
        and c[1] == "minibench-2026-11-16"
        and c[-1] == "minibench-2026-06-01"
        and len(c) == 14
    )
    assert "minibench-2026-11-29" in minibench_candidates(jitter_days=1)
