"""QA6 M2: an attempt counts only when the bot reached the question, counts expire, and abandonment is alerted.

The loop's real ``run_bot`` bash function launches a fake ``uv`` (a real process): one that crashes at startup, as an
identity preflight 502 or an import error would, and one that reaches the question (the bot's real
``record_reached``) and then fails. Polls go through the real ``poll`` command against a loopback fake Metaculus.
"""

from __future__ import annotations

import json
import sys
import textwrap
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from metaculus_bot.question_state import record_reached
from tests.fake_metaculus import FakeMetaculus, poll
from tests.fake_metaculus import fake_metaculus as fake_metaculus  # fixture re-export
from tests.loop_bash_harness import REPO, gh_calls, loop_script, run_bash
from tests.quant.test_quant_e2e import FakeHttp, FakePost, _bot, _btc_binary
from tests.quant.test_quant_e2e import wire as wire  # fixture re-export

POST, QID, SLUG = 60200, 60201, "s"

CRASH_AT_STARTUP = """#!/usr/bin/env bash
echo "Traceback (most recent call last): RuntimeError: /users/me returned 502" >&2
exit 1
"""

REACH_THEN_FAIL = f"""#!/usr/bin/env bash
{sys.executable} -c "from metaculus_bot.question_state import record_reached; record_reached({QID}, {POST})"
echo "the run failed on the question itself" >&2
exit 1
"""


@pytest.fixture
def loop(tmp_path: Path, fake_metaculus: FakeMetaculus) -> Path:
    close = (datetime.now(UTC) + timedelta(days=5)).isoformat()
    question = {"id": QID, "scheduled_close_time": close, "my_forecasts": {"latest": None, "history": []}}
    fake_metaculus.posts[POST] = {"id": POST, "question": question}
    fake_metaculus.listing[SLUG] = [POST]
    (tmp_path / "cache" / "logs").mkdir(parents=True)
    return tmp_path


def _poll(root: Path) -> dict:
    out = root / "plan.json"
    assert poll.main(["poll", "--mode", f"tournament={SLUG}", "--out", str(out), "--state", str(_qstate(root))]) == 0
    return json.loads(out.read_text())["modes"]["tournament"]


def _qstate(root: Path) -> Path:
    return root / "cache" / "question_state.json"


def _run_bot(root: Path, fake_uv: str) -> None:
    (root / "bin").mkdir(exist_ok=True)
    uv = root / "bin" / "uv"
    uv.write_text(fake_uv)
    uv.chmod(0o755)
    env = {
        "HARD_END": "9999999999",
        "MIN_RUN_SECONDS": "1",
        "MAX_RUN_SECONDS": "60",
        "QSTATE": str(_qstate(root)),
        "PLAN": str(root / "plan.json"),
        "CACHE_DIR": str(root / "cache"),
        "FLOOR_ALERT_THRESHOLD": "2",
        "PYTHONPATH": str(REPO),
    }
    run_bash(
        root,
        f'cd "{REPO}"; bot_runs=0; bot_failures=0\nrun_bot tournament {POST} 0',
        functions=("alert", "alert_lines", "run_bot"),
        env=env,
    )


def _bucket(plan: dict) -> str:
    return next(k for k in ("normal", "safe_mode", "abandoned", "awaiting_visibility", "unknown") if POST in plan[k])


def test_startup_crashes_never_abandon_a_question(loop: Path) -> None:
    for _ in range(6):
        plan = _poll(loop)
        assert _bucket(plan) == "normal", "a run that never reached the question is not an attempt"
        assert plan["next_batch"] == [POST]
        _run_bot(loop, CRASH_AT_STARTUP)
    entry = json.loads(_qstate(loop).read_text())["questions"][str(QID)]
    assert int(entry.get("attempts", 0)) == 0
    assert "terminal" not in entry
    assert not any("abandoned" in c for c in gh_calls(loop))


def test_failures_on_the_question_abandon_it_and_one_alert_lists_its_ids(loop: Path) -> None:
    seen = []
    for _ in range(4):
        plan = _poll(loop)
        seen.append(_bucket(plan))
        _run_bot(loop, REACH_THEN_FAIL)
    plan = _poll(loop)
    seen.append(_bucket(plan))
    assert seen == ["normal", "normal", "safe_mode", "safe_mode", "abandoned"]
    assert plan["abandoned_questions"] == [QID]
    assert plan["next_batch"] == []
    # the loop's own alert lines, run on this plan: one alert naming the posts and the questions
    body = f'cd "{REPO}"\nPLAN="{loop / "plan.json"}"; mode=tournament\n' + _abandoned_block()
    run_bash(loop, body, functions=("alert",))
    calls = [c for c in gh_calls(loop) if "issue create" in c or "issue comment" in c]
    assert len(calls) == 1
    assert f"Posts {POST} (questions {QID}; tournament)" in calls[0]


def _abandoned_block() -> str:
    """The loop's abandoned-alert lines, cut out of the workflow text."""
    text = loop_script()
    start = text.rindex("\n", 0, text.index("abandoned_posts=$(")) + 1
    end = text.index("fi\n", start) + len("fi\n")
    return textwrap.dedent(text[start:end])


def test_an_expired_count_is_rearmed(loop: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORECAST_QUESTION_STATE_PATH", str(_qstate(loop)))
    _poll(loop)
    for _ in range(4):
        record_reached(QID, POST)
    assert _bucket(_poll(loop)) == "abandoned"
    data = json.loads(_qstate(loop).read_text())
    data["questions"][str(QID)]["attempted_at"] -= poll.ATTEMPT_WINDOW_S + 60  # the burst is 6 h old
    _qstate(loop).write_text(json.dumps(data))
    plan = _poll(loop)
    assert _bucket(plan) == "normal"
    entry = json.loads(_qstate(loop).read_text())["questions"][str(QID)]
    assert entry["attempts"] == 0
    assert "terminal" not in entry
    record_reached(QID, POST)
    assert _bucket(_poll(loop)) == "normal", "a re-armed question starts a fresh count"


async def test_the_bot_counts_the_attempt_when_it_reaches_the_question(
    wire: FakePost, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "qs.json"
    monkeypatch.setenv("FORECAST_QUESTION_STATE_PATH", str(state))
    monkeypatch.setenv("FORECAST_EXPLANATIONS_DIR", str(tmp_path / "expl"))
    bot = _bot({}, FakeHttp(), llm_value=0.61)
    question = _btc_binary(7601)
    await bot._run_individual_question(question)
    entry = json.loads(state.read_text())["questions"][str(question.id_of_question)]
    assert entry["attempts"] == 1
