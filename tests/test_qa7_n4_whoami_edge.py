"""QA7 n4: a 403 or 408 from an edge proxy is not a verdict on the token.

A loopback server answers ``/users/me`` with scripted (status, content type, body) triples: an HTML 403 page as a
WAF or CDN would send, a bare 408, Metaculus's own JSON 403 (``{"detail": ...}``), a 401. The real ``whoami``
command and the loop's real start-up block (cut from the workflow, run in bash with a fake ``gh``) talk to it over
HTTP. An edge answer backs off, then hands over to a successor (exit 7); only a 401 or Metaculus's JSON auth error
fails closed (exit 6).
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
HTML_403 = (403, "text/html", b"<html><body><h1>Access denied</h1>Ray ID: 8f1e</body></html>")
EMPTY_408 = (408, "text/plain", b"")
PROXY_JSON_403 = (403, "application/json", json.dumps({"error": "blocked by policy", "code": 1020}).encode())
JSON_403 = (403, "application/json", json.dumps({"detail": "You do not have permission."}).encode())
JSON_401 = (401, "application/json", json.dumps({"detail": "Invalid token."}).encode())


class Me:
    def __init__(self) -> None:
        self.answers: list[tuple[int, str, bytes]] = []  # one per GET, in turn; afterwards 200 with the id
        self.gets = 0
        self.base = ""


@pytest.fixture
def me(monkeypatch: pytest.MonkeyPatch) -> Iterator[Me]:
    state = Me()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            state.gets += 1
            if state.answers:
                status, ctype, body = state.answers.pop(0)
            else:
                status, ctype, body = 200, "application/json", json.dumps({"id": BOT_ID}).encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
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


@pytest.mark.parametrize("edge", [HTML_403, EMPTY_408, PROXY_JSON_403], ids=["html-403", "408", "proxy-json-403"])
def test_an_edge_answer_backs_off_and_recovers(me: Me, sleeps: list[float], edge: tuple[int, str, bytes]) -> None:
    me.answers = [edge] * 4
    assert poll.resolve_bot_user_id("t", None) == BOT_ID
    assert [s for s in sleeps if s >= poll.WHOAMI_FIRST_DELAY_S], "it backed off before trying again"


@pytest.mark.parametrize("verdict", [JSON_401, JSON_403, (401, "text/html", b"<html>login</html>")])
def test_a_metaculus_verdict_fails_closed_at_once(me: Me, sleeps: list[float], verdict: tuple[int, str, bytes]) -> None:
    me.answers = [verdict]
    with pytest.raises(poll.BotIdError) as info:
        poll.resolve_bot_user_id("t", None)
    assert not isinstance(info.value, poll.BotIdTransientError)
    assert me.gets == 1
    assert [s for s in sleeps if s >= poll.WHOAMI_FIRST_DELAY_S] == []


def _whoami(me: Me, cache: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "METACULUS_API_BASE": me.base, "METACULUS_TOKEN": "t"}
    args = ["python3", str(SCRIPT), "whoami", "--expect", "", "--cache", str(cache), "--retry-budget", "0"]
    return subprocess.run(args, env=env, capture_output=True, text=True, timeout=60, check=False)


def test_whoami_exit_codes(me: Me, tmp_path: Path) -> None:
    cache = tmp_path / "none" / "bot_user_id.json"
    me.answers = [HTML_403] * 3
    assert _whoami(me, cache).returncode == 7, "an edge 403 is transient"
    me.answers = [JSON_403]
    assert _whoami(me, cache).returncode == 6, "Metaculus's own 403 fails closed"
    cached = tmp_path / "cache" / "bot_user_id.json"
    assert _whoami(me, cached).returncode == 0  # verified and cached
    me.answers = [HTML_403] * 3
    r = _whoami(me, cached)
    assert (r.returncode, r.stdout.strip()) == (0, str(BOT_ID)), "the id verified for this token stands in"


def _run_startup(tmp_path: Path, me: Me) -> tuple[int, str]:
    script = loop_script()
    start = script.index("whoami_rc=0")
    end = script.index("\n", script.index('echo "LOOP: bot user id'))
    body = (
        f"cd {REPO}\nexport GITHUB_OUTPUT={tmp_path}/out.txt\n"
        "set +e\n( " + script[start:end] + '\necho "FORECASTING with ${BOT_USER_ID}"\n); echo "rc=$?"\n'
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


def test_an_edge_403_at_loop_start_hands_over_to_a_successor(me: Me, tmp_path: Path) -> None:
    me.answers = [HTML_403] * 3
    rc, out = _run_startup(tmp_path, me)
    assert rc == 1
    assert "FORECASTING" not in out
    calls = gh_calls(tmp_path)
    assert any(c.startswith("workflow run forecast-loop.yml") for c in calls), "a successor was dispatched"
    assert any("bot-user-id-transient" in c for c in calls)


def test_a_json_403_at_loop_start_fails_closed_without_a_successor(me: Me, tmp_path: Path) -> None:
    me.answers = [JSON_403]
    rc, _out = _run_startup(tmp_path, me)
    assert rc == 1
    calls = gh_calls(tmp_path)
    assert not any(c.startswith("workflow run forecast-loop.yml") for c in calls)
    assert any("bot-user-id-unverified" in c for c in calls)
