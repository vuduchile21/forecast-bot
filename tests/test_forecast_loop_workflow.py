"""Pins the deployable workflow set and forecast-loop.yml's policy (chair decisions 3, 9, 10; 03c part A)."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / ".github" / "workflows"
LOOP = WORKFLOWS / "forecast-loop.yml"


def _loop() -> dict:
    return yaml.safe_load(LOOP.read_text())


def _loop_job_text() -> str:
    return LOOP.read_text()


def test_the_loop_is_the_only_forecasting_workflow() -> None:
    names = sorted(p.name for p in WORKFLOWS.glob("*.y*ml"))
    assert names == ["ci.yaml", "forecast-loop.yml", "g2-backtest.yml", "practice-trace.yml", "test_slow.yaml"]
    for path in WORKFLOWS.glob("*.y*ml"):
        if path != LOOP:
            assert "main.py" not in path.read_text(), f"{path.name} must not run the bot"


def test_the_practice_trace_can_neither_publish_nor_spend() -> None:
    text = (WORKFLOWS / "practice-trace.yml").read_text()
    used = {part.split("}}")[0].strip() for part in text.split("secrets.")[1:]}
    assert used == {"SENTRY_DSN", "FRED_API_KEY"}


def test_no_paid_or_personal_key_reaches_the_bot() -> None:
    env = _loop()["jobs"]["loop"]["env"]
    for key in ("OPENROUTER_API_KEY", "GOOGLE_API_KEY", "EXA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        assert key not in env, f"{key} must not be passed (chair decision 9)"
    assert env["OAI_ANTH_OPENROUTER_KEY"] == "${{ secrets.OAI_ANTH_OPENROUTER_KEY }}"
    assert env["GEMINI_SEARCH_ENABLED"] == "false"
    assert env["RESOLUTION_SOURCE_URL_CONTEXT_ENABLED"] == "false"
    # edges-1: the loop is on, but only ever under the governor (whose tiers name a cheap driver), never nostream's
    # ungoverned Opus default, and never with the Exa or Google keys its paid tools would use.
    assert env["GAP_FILL_V2_ENABLED"] == "true"
    assert env["COST_GOVERNOR_ENABLED"] == "true"
    for key in ("GAP_FILL_V2_DRIVER_MODEL", "GAP_FILL_V2_DRIVER_EFFORT", "GAP_FILL_V2_MAX_TOOL_CALLS"):
        assert key not in env, f"{key} would retarget the loop away from the tiers' drivers"
    assert "GEMINI_USE_DONATED_OPENROUTER_KEY" not in env


def test_slugs_and_toggles_are_repo_variables_with_minibench_off() -> None:
    env = _loop()["jobs"]["loop"]["env"]
    assert env["MINIBENCH_ENABLED"] == "${{ vars.MINIBENCH_ENABLED || 'false' }}"
    assert env["SEASONAL_ENABLED"] == "${{ vars.SEASONAL_ENABLED || 'false' }}"
    assert env["METACULUS_TOURNAMENT_SLUG"] == "${{ vars.SEASONAL_SLUG }}"
    assert env["METACULUS_MINIBENCH_SLUG"] == "${{ vars.MINIBENCH_SLUG }}"
    assert env["QUANT_CLASS_MODES"] == "${{ vars.QUANT_CLASS_MODES || '' }}", "unset = every class in SHADOW"


def test_bot_output_never_reaches_the_public_console() -> None:
    text = _loop_job_text()
    (bot_line,) = [line for line in text.splitlines() if "uv run" in line and "python main.py" in line]
    assert bot_line.rstrip().endswith('> "$log" 2>&1'), "the bot's output goes to the private log only"
    assert "tee" not in bot_line
    assert re.search(r'safe_log_filter\.py "\$log"', text), "only the allowlist filter echoes the log"
    assert "upload-artifact" not in text, "no artifact: they are public on a public repo"
    log_assign = next(line for line in text.splitlines() if line.strip().startswith('log="'))
    assert "$CACHE_DIR/logs/" in log_assign


def test_the_private_cache_is_restored_and_saved_and_never_committed() -> None:
    steps = _loop()["jobs"]["loop"]["steps"]
    uses = [s.get("uses", "") for s in steps]
    assert any(u.startswith("actions/cache/restore@") for u in uses)
    save = next(s for s in steps if s.get("uses", "").startswith("actions/cache/save@"))
    encrypt = next(s for s in steps if s.get("id") == "encrypt")
    assert encrypt["if"] == "always()", "a red run must still persist the comment queue"
    assert save["if"].startswith("always()"), "a red run must still persist the comment queue"
    # QA1-01: a fork PR can restore default-branch caches, so only the encrypted blob is ever cached
    for step in steps:
        if step.get("uses", "").startswith(("actions/cache/save@", "actions/cache/restore@")):
            assert step["with"]["path"] == ".forecast_cache.tar.enc", step
    assert "secrets.FORECAST_CACHE_KEY" in encrypt["env"]["FORECAST_CACHE_KEY"]
    assert ".forecast_cache/" in (REPO / ".gitignore").read_text()
    env = _loop()["jobs"]["loop"]["env"]
    assert env["FORECAST_EXPLANATIONS_DIR"].startswith(".forecast_cache/")
    heartbeat = next(s for s in steps if s.get("name", "").startswith("Heartbeat"))
    assert "git add .bot/heartbeat.json" in heartbeat["run"], "the only commit is the timestamp heartbeat"


def test_scheduler_contract_with_the_bot() -> None:
    text = _loop_job_text()
    assert 'FORECAST_SAFE_MODE="$safe"' in text
    assert "RUN_DEADLINE_EPOCH=" in text
    assert '--only-posts "$ids"' in text
    loop = _loop()
    assert loop["concurrency"] == {"group": "forecast-loop", "cancel-in-progress": False}
    assert loop["jobs"]["loop"]["timeout-minutes"] < 360
    on = loop[True] if True in loop else loop["on"]  # PyYAML reads the bare key `on` as True
    assert [c["cron"] for c in on["schedule"]] == ["7 * * * *", "27 * * * *", "47 * * * *"]


def test_failures_alert_the_owner_through_an_assigned_issue() -> None:
    jobs = _loop()["jobs"]
    alert = jobs["alert"]
    assert alert["needs"] == ["loop", "chain"]
    assert "failure" in alert["if"]
    assert '--assignee "$GITHUB_REPOSITORY_OWNER"' in alert["steps"][0]["run"]
    assert _loop()["jobs"]["alert"]["permissions"] == {"issues": "write"}
    assert _loop()["jobs"]["loop"]["permissions"]["issues"] == "write"


def test_scripts_live_under_dot_github() -> None:
    assert (REPO / ".github/scripts/poll_open_questions.py").is_file()
    assert (REPO / ".github/scripts/safe_log_filter.py").is_file()
    assert ".github/scripts/poll_open_questions.py" in _loop_job_text()
