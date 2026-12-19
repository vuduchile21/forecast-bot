"""Final-QA fix 6 (wrong slug) and the bot-user-id minor: checks the loop makes once at start."""

from __future__ import annotations

import io
import sys
import urllib.error
from email.message import Message
from typing import Any

import pytest

from tests.loop_bash_harness import REPO, loop_script

sys.path.insert(0, str(REPO / ".github" / "scripts"))

import poll_open_questions as poll

# QA1-02 residual: a tournament the metadata check accepts (open, with an end date ahead).
OPEN_PROJECT = {"id": 1, "forecasting_end_date": "2099-01-01T00:00:00Z"}


def _http(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("u", code, "x", Message(), io.BytesIO(b""))


def _api(monkeypatch: pytest.MonkeyPatch, answers: dict[str, Any]) -> list[str]:
    seen: list[str] = []

    def request(method: str, path: str, token: str, params: Any = None, body: Any = None) -> Any:
        seen.append(path)
        answer = answers[path]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(poll, "_request", request)
    return seen


def test_a_slug_that_404s_alerts(monkeypatch: pytest.MonkeyPatch) -> None:
    _api(monkeypatch, {"/projects/tournaments/fall-futureeval-2062/": _http(404)})
    alerts = poll.preflight_alerts(["tournament=fall-futureeval-2062"], "t", None)
    assert [a[0] for a in alerts] == ["tournament-slug-404-tournament"]
    assert "fall-futureeval-2062" in alerts[0][2]


def test_a_live_slug_and_a_dead_api_do_not(monkeypatch: pytest.MonkeyPatch) -> None:
    _api(
        monkeypatch,
        {"/projects/tournaments/ok/": OPEN_PROJECT, "/projects/tournaments/down/": _http(503)},
    )
    assert poll.preflight_alerts(["tournament=ok", "minibench=down"], "t", None) == []


def test_a_bot_user_id_that_is_not_the_tokens_user_alerts(monkeypatch: pytest.MonkeyPatch) -> None:
    _api(monkeypatch, {"/projects/tournaments/ok/": OPEN_PROJECT, "/users/me": {"id": 999}})
    alerts = poll.preflight_alerts(["tournament=ok"], "t", 316812)
    assert [a[0] for a in alerts] == ["bot-user-id-mismatch"]


def test_the_matching_user_id_and_an_unreadable_me_do_not_alert(monkeypatch: pytest.MonkeyPatch) -> None:
    _api(monkeypatch, {"/projects/tournaments/ok/": OPEN_PROJECT, "/users/me": {"id": 316812}})
    assert poll.preflight_alerts(["tournament=ok"], "t", 316812) == []
    _api(monkeypatch, {"/projects/tournaments/ok/": OPEN_PROJECT, "/users/me": _http(500)})
    assert poll.preflight_alerts(["tournament=ok"], "t", 316812) == []


def test_the_cli_prints_alert_lines(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("METACULUS_TOKEN", "t")
    _api(monkeypatch, {"/projects/tournaments/bad/": _http(404), "/users/me": {"id": 2}})
    assert poll.main(["preflight", "--mode", "tournament=bad", "--bot-user-id", "1"]) == 0
    conds = [line.split("\t")[0] for line in capsys.readouterr().out.strip().splitlines()]
    assert conds == ["tournament-slug-404-tournament", "bot-user-id-mismatch"]


def test_the_loop_runs_the_preflight_before_polling() -> None:
    script = loop_script()
    pre = script.index("poll_open_questions.py preflight")
    assert pre < script.index('while [ "$(date +%s)" -lt "$SOFT_END" ]')
