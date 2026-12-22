"""QA1 minor findings fixed by the fixer (06_qa1_report.md): QA1-16 (part), QA1-19, QA1-20, QA1-22 (part)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

from tests.test_cost_governor import _governor

REPO = Path(__file__).resolve().parents[1]
LOOP = REPO / ".github" / "workflows" / "forecast-loop.yml"


def _filter():
    spec = importlib.util.spec_from_file_location("safe_log_filter_m", REPO / ".github/scripts/safe_log_filter.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_poll():
    spec = importlib.util.spec_from_file_location(
        "poll_open_questions_m", REPO / ".github/scripts/poll_open_questions.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_qa1_19_a_capped_key_without_limit_remaining_uses_its_own_cap() -> None:
    gov = _governor(None, limit=40.0, usage=30.0)  # season budget default 100
    assert gov.remaining_usd() == 10.0


def test_qa1_19_an_uncapped_key_still_uses_the_season_budget(tmp_path: Path) -> None:
    # QA6 B1: the budget counts this season's usage: $30 at the season's start, $60 now.
    _governor(None, limit=None, usage=30.0, baseline_path=tmp_path / "b.json")
    gov = _governor(None, limit=None, usage=60.0, baseline_path=tmp_path / "b.json")
    assert gov.remaining_usd() == 70.0


def test_qa1_20_validator_lines_naming_an_exception_class_reach_the_console() -> None:
    line = "FINAL_VALIDATION: question=1 post=2 status=floored rules=validator_error:TypeError"
    assert list(_filter().safe_lines([line])) == [line]
    assert list(_filter().safe_lines(["FINAL_VALIDATION: question=1 post=2 status=floored rules=p 0.42"])) == []


def test_qa1_16_the_bot_process_never_inherits_the_actions_token() -> None:
    run = next(s for s in yaml.safe_load(LOOP.read_text())["jobs"]["loop"]["steps"] if s.get("id") == "loop")["run"]
    assert "env -u GH_TOKEN -u CACHE_KEY_FOR_SNAPSHOT uv run --frozen --no-dev python main.py" in run


def test_qa1_22_the_heartbeat_also_re_enables_the_workflow_by_api() -> None:
    steps = yaml.safe_load(LOOP.read_text())["jobs"]["loop"]["steps"]
    heartbeat = next(s for s in steps if s.get("name", "").startswith("Heartbeat"))
    assert "actions/workflows/forecast-loop.yml/enable" in heartbeat["run"]


def test_qa1_10_own_comment_listing_pages_past_the_first_100(monkeypatch) -> None:
    poll = _load_poll()
    calls: list[int] = []

    def fake_request(_method: str, _path: str, _token: str, params: dict) -> dict:
        offset = int(params["offset"])
        calls.append(offset)
        total = 250 if params.get("is_private") else 0
        rows = [{"on_post": 1000 + i} for i in range(offset, min(offset + poll.PAGE_SIZE, total))]
        nxt = "more" if offset + poll.PAGE_SIZE < total else None
        return {"results": rows, "next": nxt}

    monkeypatch.setattr(poll, "_request", fake_request)
    monkeypatch.setattr(poll.time, "sleep", lambda _s: None)
    posts = poll.fetch_own_comment_posts("t", 7)
    assert len(posts) == 250
    assert 1249 in posts
