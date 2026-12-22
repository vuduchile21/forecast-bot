"""QA5 N-21 / QA1-07: the bot's user id is derived from /users/me, and the loop fails closed without it.

The real ``whoami`` subcommand talks HTTP to a loopback fake Metaculus, and the loop's own start-up block (cut from
the workflow text) runs in bash with a fake ``gh``: without a verified id the step exits before any forecast.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tests.fake_metaculus import FakeMetaculus, poll
from tests.fake_metaculus import fake_metaculus as fake_metaculus  # fixture re-export
from tests.loop_bash_harness import REPO, gh_calls, loop_script, run_bash

SCRIPT = REPO / ".github/scripts/poll_open_questions.py"


def _whoami(fake: FakeMetaculus, expect: str = "") -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "METACULUS_API_BASE": fake.base, "METACULUS_TOKEN": "t"}
    return subprocess.run(
        ["python3", str(SCRIPT), "whoami", "--expect", expect, "--retry-budget", "0"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_the_id_comes_from_users_me(fake_metaculus: FakeMetaculus) -> None:
    fake_metaculus.me = {"id": 316812, "username": "bot"}
    r = _whoami(fake_metaculus)
    assert r.returncode == 0
    assert r.stdout.strip() == "316812"


@pytest.mark.parametrize(
    ("me", "expect", "rc"),
    [(None, "", 7), ({"username": "no id"}, "", 6), ({"id": 999}, "316812", 6)],
    ids=["users-me-500", "no-id", "mismatch"],
)
def test_missing_or_mismatched_fails_closed(
    fake_metaculus: FakeMetaculus, me: dict | None, expect: str, rc: int
) -> None:
    """No id is printed either way; QA6 M3: a 5xx is transient (7), a verdict on the token is definitive (6)."""
    fake_metaculus.me = me
    r = _whoami(fake_metaculus, expect)
    assert r.returncode == rc
    assert r.stdout == ""
    assert "BOT_ID_ERROR" in r.stderr


def test_a_configured_id_never_replaces_an_unreadable_one(fake_metaculus: FakeMetaculus) -> None:
    fake_metaculus.me = None
    with pytest.raises(poll.BotIdError):
        poll.resolve_bot_user_id("t", 316812, retry_budget_s=0)


def _startup_block() -> str:
    script = loop_script()
    start = script.index("whoami_rc=0")
    end = script.index("\n", script.index('echo "LOOP: bot user id'))
    return script[start:end]


def _run_startup(tmp_path: Path, fake: FakeMetaculus, configured: str) -> tuple[int, str]:
    body = (
        f"cd {REPO}\nexport GITHUB_OUTPUT={tmp_path}/out.txt\n"
        "set +e\n( " + _startup_block() + '\necho "FORECASTING with ${BOT_USER_ID}"\n); echo "rc=$?"\n'
    )
    out = run_bash(
        tmp_path,
        body,
        functions=("alert",),
        env={
            "METACULUS_API_BASE": fake.base,
            "METACULUS_TOKEN": "t",
            "METACULUS_BOT_USER_ID": configured,
            "CACHE_DIR": str(tmp_path / "cache"),
            "WHOAMI_RETRY_BUDGET_S": "0",
        },
    )
    rc = int(out.strip().splitlines()[-1].removeprefix("rc="))
    return rc, out


def test_the_loop_makes_no_forecast_and_alerts_without_a_verified_id(
    tmp_path: Path, fake_metaculus: FakeMetaculus
) -> None:
    fake_metaculus.me = {"id": 999}
    rc, out = _run_startup(tmp_path, fake_metaculus, "316812")
    assert rc == 1
    assert "FORECASTING" not in out
    assert any(c.startswith("issue create --title forecast-loop alert: bot-user-id") for c in gh_calls(tmp_path))


def test_the_loop_goes_on_with_the_derived_id(tmp_path: Path, fake_metaculus: FakeMetaculus) -> None:
    fake_metaculus.me = {"id": 316812}
    rc, out = _run_startup(tmp_path, fake_metaculus, "")
    assert rc == 0
    assert "FORECASTING with 316812" in out
    assert gh_calls(tmp_path) == []
