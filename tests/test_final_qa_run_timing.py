"""Final-QA fix 5 and the HARD_END minor: run timing in the forecast loop.

Bot runs for the enabled modes run one after another, so a fresh question waits for whatever run is in
progress, and at the job boundary for the hand-over to the successor job. This simulates the loop from the
workflow's own numbers (worst case: every run uses its whole cap, setup is slow) and checks that a question
opened at ANY moment gets a full-budget run that finishes well inside its 3-hour window.
"""

from __future__ import annotations

import functools
import sys
from typing import Any

import pytest
import yaml

from metaculus_bot.constants import PUBLISH_RESERVE_SECONDS, TIME_BUDGET_FAST_PATH_THRESHOLD
from tests.loop_bash_harness import LOOP, loop_script

WINDOW_S = 3 * 3600
SETUP_S = 15 * 60  # job start -> first poll (checkout, cache, uv sync, apt, Playwright), pessimistic
POLL_S = 60  # one poll's own duration
STARTUP_S = 120  # bot process start -> first question intake


@functools.cache
def _wf() -> dict[str, Any]:
    return yaml.safe_load(LOOP.read_text())


def _env() -> dict[str, int]:
    return {k: int(v) for k, v in _wf()["env"].items() if isinstance(v, str) and v.isdigit()}


def _post_loop_s(wf: dict[str, Any]) -> int:
    """Worst case from HARD_END to the next job's start: the kill-after, every always() step's cap, a minute's start lag."""
    steps = wf["jobs"]["loop"]["steps"]
    always = sum(int(s.get("timeout-minutes", 0)) * 60 for s in steps if "always()" in str(s.get("if", "")))
    return 60 + always + 60


def _simulate(modes: int, *, busy: bool = True, horizon_jobs: int = 3) -> list[tuple[float, int, float, float]]:
    """Every bot run as (poll time, mode, end, cap) over a chain of jobs, worst case.

    The loop's own rules: one run per poll for the mode that ran least recently (``last_run_<mode>`` lives in the
    cache, so it carries across jobs); an immediate re-poll when another mode had work; hand-over as soon as no
    full-budget run fits. ``busy`` gives every mode work at every poll (the worst case for the other mode's wait);
    otherwise only the mode under test has work.
    """
    env, wf = _env(), _wf()
    runs: list[tuple[float, int, float, float]] = []
    last = dict.fromkeys(range(modes), -1e18)
    job_start = 0.0
    for _ in range(horizon_jobs):
        soft, hard = job_start + env["LOOP_MINUTES"] * 60, job_start + env["HARD_MINUTES"] * 60
        t = job_start + SETUP_S
        while t < soft:
            iter_start = t
            if hard - iter_start < env["MIN_RUN_SECONDS"]:
                break
            t += POLL_S
            with_work = list(range(modes)) if busy else [modes - 1]
            m = min(with_work, key=lambda k: last[k])
            remaining = hard - t
            ran = False
            if remaining >= env["MIN_RUN_SECONDS"]:
                cap = min(remaining, env["MAX_RUN_SECONDS"])
                runs.append((iter_start, m, t + cap, cap))
                last[m] = t
                t += cap
                ran = True
            others = len(with_work) > 1
            if not (ran and others):
                t = max(t, min(iter_start + env["POLL_SECONDS"], soft))
        job_start = t + _post_loop_s(wf)
    return runs


def _worst_wait(modes: int) -> float:
    """Max over open times and modes of (done - open): a question is in the first run of its mode polled after it."""
    worst = 0.0
    for busy in (True, False):
        runs = _simulate(modes, busy=busy)
        for mode in {m for _p, m, _e, _c in runs}:
            mine = [(poll, end) for poll, m, end, _ in runs if m == mode]
            t, horizon = float(SETUP_S), 2 * _env()["HARD_MINUTES"] * 60
            while t < horizon:
                done = min(end for poll, end in mine if poll >= t)
                worst = max(worst, done - t)
                t += 30
    return worst


# MiniBench is off (chair decision 10), so one mode is the deployed case; two modes is the bound once it is enabled.
@pytest.mark.parametrize(("modes", "bound_min"), [(1, 135), (2, 170)])
def test_a_fresh_question_is_forecast_well_inside_its_window(modes: int, bound_min: int) -> None:
    assert bound_min * 60 <= WINDOW_S - 10 * 60
    assert _worst_wait(modes) <= bound_min * 60


def test_every_run_gets_a_full_budget() -> None:
    for _poll, _m, _end, cap in _simulate(2):
        budget = cap - 90 - PUBLISH_RESERVE_SECONDS - STARTUP_S
        assert budget >= TIME_BUDGET_FAST_PATH_THRESHOLD, "a run started late would get the degraded fast path"


def test_the_old_numbers_were_worse(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pre-fix MIN/MAX (1500 s / 4200 s) leave a fresh question waiting longer, even with the new loop."""
    new_worst = _worst_wait(2)
    old = {**_env(), "MIN_RUN_SECONDS": 1500, "MAX_RUN_SECONDS": 4200}
    monkeypatch.setattr(sys.modules[__name__], "_env", lambda: old)
    assert _worst_wait(2) > new_worst + 30 * 60


def test_the_loop_runs_one_mode_per_poll_and_hands_over_early() -> None:
    script = loop_script()
    body = script[script.index('while [ "$(date +%s)" -lt "$SOFT_END" ]') :]
    assert 'if [ $(( HARD_END - iter_start )) -lt "$MIN_RUN_SECONDS" ]; then' in body
    assert body.count("run_bot ") == 1, "one bot run per poll iteration"
    assert '"$CACHE_DIR/last_run_${chosen}"' in body


class TestHardEndFromTheJobStart:
    def test_the_job_start_is_recorded_first(self) -> None:
        steps = _wf()["jobs"]["loop"]["steps"]
        assert "JOB_START_EPOCH" in steps[0]["run"]

    def test_the_loop_counts_both_ends_from_the_job_start(self) -> None:
        script = loop_script()
        assert "SOFT_END=$(( JOB_START + LOOP_MINUTES * 60 ))" in script
        assert "HARD_END=$(( JOB_START + HARD_MINUTES * 60 ))" in script
        assert 'JOB_START="${JOB_START_EPOCH:-$START}"' in script

    def test_the_cache_save_always_fits_in_the_job_cap(self) -> None:
        wf = _wf()
        job_cap_s = wf["jobs"]["loop"]["timeout-minutes"] * 60
        # HARD_END, then the bot run's kill-after, then every always() step at its own cap.
        assert _env()["HARD_MINUTES"] * 60 + _post_loop_s(wf) - 60 < job_cap_s
