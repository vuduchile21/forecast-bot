"""QA6 M3: a short Metaculus outage at loop start no longer ends the job; only a verdict on the token fails closed.

A loopback server answers ``/users/me`` with a scripted run of statuses (503s, then 200; or 401). The real
``whoami`` command and the loop's real start-up block (cut from the workflow, run in bash with a fake ``gh``) talk
to it over HTTP. In-process runs record the backoff sleeps instead of waiting them out.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from tests.fake_metaculus import poll
from tests.loop_bash_harness import REPO, gh_calls, loop_script, run_bash

SCRIPT = REPO / ".github/scripts/poll_open_questions.py"
BOT_ID = 316812


class Me:
    def __init__(self, statuses: list[int]) -> None:
        self.statuses = statuses  # one status per GET, in turn; afterwards 200
        self.gets = 0
        self.base = ""


@pytest.fixture
def me(monkeypatch: pytest.MonkeyPatch) -> Iterator[Me]:
    state = Me([])

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            state.gets += 1
            status = state.statuses.pop(0) if state.statuses else 200
            body = json.dumps({"id": BOT_ID} if status == 200 else {"detail": "x"}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.base = f"http://127.0.0.1:{server.server_address[1]}/api"
    monkeypatch.setattr(poll, "API_BASE", state.base)
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    seen: list[float] = []
    monkeypatch.setattr(poll.time, "sleep", seen.append)
    return seen


def test_a_blip_longer_than_the_old_12s_window_recovers(me: Me, sleeps: list[float]) -> None:
    me.statuses = [503] * 7  # three whoami rounds of 3 GETs fail; the old code gave up after the first round
    assert poll.resolve_bot_user_id("t", None) == BOT_ID
    assert me.gets == 8
    backoff = [s for s in sleeps if s >= poll.WHOAMI_FIRST_DELAY_S]
    assert backoff == [5.0, 10.0], "backoff between rounds"


def test_the_retry_window_is_about_two_to_three_minutes(me: Me, sleeps: list[float]) -> None:
    """Backoff sleeps advance a clock; _request's own short sleeps are recorded but do not count here."""
    me.statuses = [503] * 10_000
    now = [0.0]
    backoff: list[float] = []

    def sleep(seconds: float) -> None:
        backoff.append(seconds)
        now[0] += seconds

    with pytest.raises(poll.BotIdTransientError):
        poll.resolve_bot_user_id("t", None, sleep=sleep, clock=lambda: now[0])
    assert 100 <= sum(backoff) <= 200, backoff


def test_a_401_fails_closed_at_once(me: Me, sleeps: list[float]) -> None:
    me.statuses = [401]
    with pytest.raises(poll.BotIdError) as info:
        poll.resolve_bot_user_id("t", None)
    assert not isinstance(info.value, poll.BotIdTransientError)
    assert me.gets == 1
    assert sleeps == []


def test_the_final_failed_attempt_does_not_sleep(me: Me, sleeps: list[float]) -> None:
    """QA6 m7: _request sleeps between attempts, never after the last one."""
    me.statuses = [503] * poll.RETRIES
    with pytest.raises(poll.BotIdTransientError):
        poll.resolve_bot_user_id("t", None, retry_budget_s=0)
    assert len(sleeps) == poll.RETRIES - 1


def _whoami(me: Me, cache: Path, who: str = "t", expect: str = "") -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "METACULUS_API_BASE": me.base, "METACULUS_TOKEN": who}
    args = ["python3", str(SCRIPT), "whoami", "--expect", expect, "--cache", str(cache), "--retry-budget", "0"]
    return subprocess.run(args, env=env, capture_output=True, text=True, timeout=60, check=False)


def test_a_cached_id_for_the_same_token_covers_a_transient_failure(me: Me, tmp_path: Path) -> None:
    cache = tmp_path / "bot_user_id.json"
    assert _whoami(me, cache).stdout.strip() == str(BOT_ID)  # verified and cached
    assert "t" not in json.loads(cache.read_text()), "the cache keys a fingerprint, never the token"
    me.statuses = [503] * 3
    r = _whoami(me, cache)
    assert r.returncode == 0
    assert r.stdout.strip() == str(BOT_ID)
    assert "BOT_ID_CACHED" in r.stderr
    me.statuses = [503] * 3
    other = _whoami(me, cache, who="another-token")
    assert other.returncode == 7, "another token's cached id is never used"
    assert other.stdout == ""
    me.statuses = [401]
    assert _whoami(me, cache).returncode == 6, "a verdict on the token never falls back to the cache"
    me.statuses = [503] * 3
    assert _whoami(me, cache, expect="999").returncode == 6, "a mismatch with the cached id fails closed"


def _startup_block() -> str:
    script = loop_script()
    start = script.index("whoami_rc=0")
    end = script.index("\n", script.index('echo "LOOP: bot user id'))
    return script[start:end]


def _run_startup(tmp_path: Path, me: Me) -> tuple[int, str]:
    body = (
        f"cd {REPO}\nexport GITHUB_OUTPUT={tmp_path}/out.txt\ndispatched=false\n"
        "set +e\n( " + _startup_block() + '\necho "FORECASTING with ${BOT_USER_ID}"\n); echo "rc=$?"\n'
    )
    out = run_bash(
        tmp_path,
        body,
        functions=("alert", "dispatch_successor"),
        env={
            "METACULUS_API_BASE": me.base,
            "METACULUS_TOKEN": "t",
            "METACULUS_BOT_USER_ID": "",
            "CACHE_DIR": str(tmp_path / "cache"),
            "WHOAMI_RETRY_BUDGET_S": "0",
            "DEFAULT_BRANCH": "main",
        },
    )
    return int(out.strip().splitlines()[-1].removeprefix("rc=")), out


def test_a_transient_failure_at_loop_start_hands_over_to_a_successor(me: Me, tmp_path: Path) -> None:
    me.statuses = [503] * 3
    rc, out = _run_startup(tmp_path, me)
    assert rc == 1
    assert "FORECASTING" not in out
    calls = gh_calls(tmp_path)
    assert any(c.startswith("workflow run forecast-loop.yml") for c in calls), "a successor was dispatched"
    assert any("bot-user-id-transient" in c for c in calls)


def test_the_loop_goes_on_with_a_cached_id_through_a_blip(me: Me, tmp_path: Path) -> None:
    rc, out = _run_startup(tmp_path, me)  # verified: cached in the (encrypted) cache dir
    assert rc == 0
    me.statuses = [503] * 3
    rc, out = _run_startup(tmp_path, me)
    assert rc == 0
    assert f"FORECASTING with {BOT_ID}" in out
