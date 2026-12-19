"""QA5 privacy: the comment-repair step goes through the private-file + allowlist path, and in a CI console a
standalone run or a probe prints no forecast value.

The repair test runs the loop's own repair block (cut from the workflow) in bash against a loopback fake Metaculus.
The CI tests run real subprocesses with GITHUB_ACTIONS=true and read what reached their stdout and stderr.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tests.fake_metaculus import FakeMetaculus
from tests.fake_metaculus import fake_metaculus as fake_metaculus  # fixture re-export
from tests.loop_bash_harness import REPO, loop_script

SECRET_VALUE = "0.3719"  # a forecast-looking value that must never reach a public console


def _repair_block() -> str:
    script = loop_script()
    start = script.index('repair_log="$CACHE_DIR/logs/comment_repair_')
    end = script.index('case "$repair_rc" in')
    return script[start:end]


def test_the_repair_pass_output_is_private_and_allowlisted(tmp_path: Path, fake_metaculus: FakeMetaculus) -> None:
    cache = tmp_path / "cache"
    (cache / "explanations").mkdir(parents=True)
    (cache / "logs").mkdir()
    (cache / "explanations" / "7001_7002.md").write_text(f"forecast {SECRET_VALUE} reasoning")
    fake_metaculus.posts[7001] = {
        "id": 7001,
        "question": {"id": 7002, "my_forecasts": {"latest": {"v": 1}, "history": [1]}},
    }
    fake_metaculus.comment_answers = [(400, False)]  # a refused repair POST: an error line on stderr
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"modes": {}}))
    body = f"cd {REPO}\n" + _repair_block() + 'echo "rc=$repair_rc"\n'
    env = {
        **os.environ,
        "CACHE_DIR": str(cache),
        "PLAN": str(plan),
        "BOT_USER_ID": "316812",
        "GITHUB_RUN_ID": "1",
        "METACULUS_API_BASE": fake_metaculus.base,
        "METACULUS_TOKEN": "t",
    }
    r = subprocess.run(["bash", "-c", body], env=env, capture_output=True, text=True, timeout=60, check=False)
    console = r.stdout + r.stderr
    assert "rc=4" in console, console
    assert "COMMENT_REPAIR_FAILED: post=7001 question=7002 error=HTTPError" in console
    assert SECRET_VALUE not in console
    assert "HTTP Error" not in console, "no free text from the exception on the console"
    audit = (cache / "logs" / "comment_audit_1.log").read_text()
    assert "COMMENT_REPAIR_FAILED" in audit, "the full output is kept in the private audit log"


_LOGGING_SNIPPET = f"""
import logging
from metaculus_bot.ci_privacy import install_ci_log_privacy
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
path = install_ci_log_privacy()
log = logging.getLogger("metaculus_bot.forecaster_runners")
log.info("Forecasted URL https://x/1 with prediction: {SECRET_VALUE}")
log.info("QUANT_DEFER: question=1 reason=stale_data")
print("PRIVATE_PATH=" + str(path))
"""


def _run_python(code: str, tmp_path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    full: dict[str, str] = {**os.environ, "RUNNER_TEMP": str(tmp_path), **env}
    full.pop("FORECAST_CACHE_DIR", None)
    return subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, env=full, capture_output=True, text=True, timeout=120, check=False
    )


def test_a_ci_console_gets_only_allowlisted_lines(tmp_path: Path) -> None:
    r = _run_python(_LOGGING_SNIPPET, tmp_path, GITHUB_ACTIONS="true")
    assert r.returncode == 0, r.stderr
    console = r.stdout + r.stderr
    assert SECRET_VALUE not in console
    assert "QUANT_DEFER: question=1 reason=stale_data" in console
    private = Path(r.stdout.split("PRIVATE_PATH=")[1].strip())
    assert SECRET_VALUE in private.read_text(), "the full log is kept privately"


def test_outside_ci_nothing_changes(tmp_path: Path) -> None:
    r = _run_python(_LOGGING_SNIPPET, tmp_path, GITHUB_ACTIONS="false", CI="false")
    assert SECRET_VALUE in r.stderr


def test_the_loops_private_log_is_left_alone(tmp_path: Path) -> None:
    r = _run_python(_LOGGING_SNIPPET, tmp_path, GITHUB_ACTIONS="true", FORECAST_STDOUT_IS_PRIVATE="1")
    assert SECRET_VALUE in r.stderr, "the loop captures the bot's console into its own private file already"


def test_a_probe_result_never_reaches_a_ci_console(tmp_path: Path) -> None:
    code = (
        "from metaculus_bot.ci_privacy import emit_result\n"
        f"emit_result({{'questions': [{{'qid': 1, 'forecast': {SECRET_VALUE}}}]}}, label='probe')\n"
    )
    r = _run_python(code, tmp_path, GITHUB_ACTIONS="true")
    assert r.returncode == 0, r.stderr
    assert SECRET_VALUE not in r.stdout + r.stderr
    files = list(tmp_path.glob("probe_*.json"))
    assert len(files) == 1
    assert SECRET_VALUE in files[0].read_text()
    local = _run_python(code, tmp_path, GITHUB_ACTIONS="false", CI="false")
    assert SECRET_VALUE in local.stdout
