"""Final-QA fixes 3 and 6 (and the stale-plan minor): poll health the loop used to miss.

- A poll failure in one mode while the other mode is fine was silent: ``cmd_poll`` returns 0 unless EVERY mode
  errors, and the loop just skipped the mode. Now a mode that errors for N polls in a row, or for over an hour,
  opens an alert.
- A wrong but valid-looking slug lists 0 open posts forever. An enabled mode that has listed 0 open posts for over
  72 hours opens an alert (the slug 404 check at loop start is in test_final_qa_preflight.py).
- A failed poll never reuses the previous iteration's plan.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tests.loop_bash_harness import REPO, loop_script

sys.path.insert(0, str(REPO / ".github" / "scripts"))

from loop_alerts import EMPTY_MODE_SECONDS, POLL_ERROR_POLLS, POLL_ERROR_SECONDS, poll_health
from loop_alerts import main as alerts_main

T0 = 1_800_000_000.0
MODES = ["tournament", "minibench"]


def _plan(tournament: dict | None = None, minibench: dict | None = None) -> dict:
    modes = {}
    if tournament is not None:
        modes["tournament"] = tournament
    if minibench is not None:
        modes["minibench"] = minibench
    return {"modes": modes}


OK = {"slug": "s", "open_posts": 4}
ERR = {"slug": "mb", "error": "HTTPError: HTTP Error 500"}


class TestOneModeErroring:
    def test_a_single_error_is_not_alerted(self) -> None:
        state: dict = {}
        assert poll_health(_plan(OK, ERR), MODES, state, now=T0) == []

    def test_n_consecutive_errors_alert_while_the_other_mode_is_fine(self) -> None:
        state: dict = {}
        alerts = []
        for i in range(POLL_ERROR_POLLS):
            alerts = poll_health(_plan(OK, ERR), MODES, state, now=T0 + 60 * i)
        assert [a[0] for a in alerts] == ["poll-error-minibench"]

    def test_an_hour_of_errors_alerts_even_with_few_polls(self) -> None:
        state: dict = {}
        poll_health(_plan(OK, ERR), MODES, state, now=T0)
        alerts = poll_health(_plan(OK, ERR), MODES, state, now=T0 + POLL_ERROR_SECONDS)
        assert [a[0] for a in alerts] == ["poll-error-minibench"]

    def test_a_good_poll_resets_the_episode(self) -> None:
        state: dict = {}
        for i in range(POLL_ERROR_POLLS - 1):
            poll_health(_plan(OK, ERR), MODES, state, now=T0 + i)
        poll_health(_plan(OK, {"slug": "mb", "open_posts": 2}), MODES, state, now=T0 + 10)
        assert poll_health(_plan(OK, ERR), MODES, state, now=T0 + 20) == []

    def test_one_episode_keeps_one_dedup_key(self) -> None:
        state: dict = {}
        keys = set()
        for i in range(POLL_ERROR_POLLS + 3):
            keys |= {a[1] for a in poll_health(_plan(OK, ERR), MODES, state, now=T0 + 540 * i)}
        assert len(keys) == 1

    def test_a_poll_that_wrote_no_plan_counts_as_an_error_for_every_mode(self) -> None:
        state: dict = {}
        alerts: list = []
        for i in range(POLL_ERROR_POLLS):
            alerts = poll_health(None, MODES, state, now=T0 + i)
        assert sorted(a[0] for a in alerts) == ["poll-error-minibench", "poll-error-tournament"]

    def test_a_disabled_mode_is_never_alerted(self) -> None:
        state: dict = {}
        alerts: list = [("sentinel",)]
        for i in range(POLL_ERROR_POLLS + 1):
            alerts = poll_health(_plan(OK), ["tournament"], state, now=T0 + i)
        assert alerts == []


class TestEmptyListing:
    def test_zero_open_posts_for_72_hours_alerts(self) -> None:
        state: dict = {}
        empty = {"slug": "wrong-but-plausible", "open_posts": 0}
        assert poll_health(_plan(empty), ["tournament"], state, now=T0) == []
        assert poll_health(_plan(empty), ["tournament"], state, now=T0 + EMPTY_MODE_SECONDS - 1) == []
        alerts = poll_health(_plan(empty), ["tournament"], state, now=T0 + EMPTY_MODE_SECONDS)
        assert [a[0] for a in alerts] == ["no-open-posts-tournament"]
        assert "wrong-but-plausible" in alerts[0][2]

    def test_one_open_post_resets_the_clock(self) -> None:
        state: dict = {}
        empty = {"slug": "s", "open_posts": 0}
        poll_health(_plan(empty), ["tournament"], state, now=T0)
        poll_health(_plan(OK), ["tournament"], state, now=T0 + 3600)
        assert poll_health(_plan(empty), ["tournament"], state, now=T0 + EMPTY_MODE_SECONDS + 7200) == []

    def test_an_errored_poll_neither_starts_nor_resets_the_empty_clock(self) -> None:
        state: dict = {}
        empty = {"slug": "s", "open_posts": 0}
        poll_health(_plan(empty), ["tournament"], state, now=T0)
        poll_health(_plan({"slug": "s", "error": "x"}), ["tournament"], state, now=T0 + 10)
        alerts = poll_health(_plan(empty), ["tournament"], state, now=T0 + EMPTY_MODE_SECONDS)
        assert [a[0] for a in alerts] == ["no-open-posts-tournament"]


def test_the_cli_persists_state_across_invocations(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plan, state = tmp_path / "plan.json", tmp_path / "cache" / "health.json"
    plan.write_text(json.dumps(_plan(OK, ERR)))
    for _ in range(POLL_ERROR_POLLS):
        args = ["poll-health", "--plan", str(plan), "--state", str(state), "--modes", "tournament,minibench,"]
        alerts_main([*args, "--poll-ok", "1"])
    out = capsys.readouterr().out.strip().splitlines()
    assert out
    assert out[-1].split("\t")[0] == "poll-error-minibench"
    assert json.loads(state.read_text())["minibench"]["error_polls"] == POLL_ERROR_POLLS


def test_a_failed_poll_ignores_a_plan_file_left_on_disk(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plan, state = tmp_path / "plan.json", tmp_path / "health.json"
    plan.write_text(json.dumps(_plan(OK)))
    for _ in range(POLL_ERROR_POLLS):
        alerts_main(
            ["poll-health", "--plan", str(plan), "--state", str(state), "--modes", "tournament", "--poll-ok", "0"]
        )
    assert "poll-error-tournament" in capsys.readouterr().out


class TestLoopWiring:
    def test_the_plan_is_deleted_before_each_poll_and_read_only_after_a_good_one(self) -> None:
        script = loop_script()
        body = script[script.index('while [ "$(date +%s)" -lt "$SOFT_END" ]') :]
        rm_at = body.index('rm -f "$PLAN"')
        poll_at = body.index("poll_open_questions.py poll ")
        assert rm_at < poll_at
        assert 'if [ "$poll_ok" -eq 1 ] && [ -s "$PLAN" ]; then' in body

    def test_poll_health_runs_after_every_poll_with_the_enabled_modes(self) -> None:
        script = loop_script()
        body = script[script.index("poll_open_questions.py poll ") :]
        assert "loop_alerts.py poll-health" in body
        assert '--modes "$mode_names" --poll-ok "$poll_ok"' in body
        assert 'HEALTH="$CACHE_DIR/' in script, "the clocks live in the private cache, so they survive job boundaries"
