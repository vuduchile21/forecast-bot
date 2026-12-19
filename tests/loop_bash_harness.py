"""Run the forecast loop's bash helper functions in isolation, against a fake ``gh`` (final-QA tests).

The functions are cut out of the "Long-poll and forecast" step's script by name, so a test exercises the
exact text the workflow runs. ``gh`` is a stub script: it appends its argv to a call log and answers
``issue list`` / ``issue view`` from JSON files the test writes.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
LOOP = REPO / ".github/workflows/forecast-loop.yml"

FAKE_GH = r"""#!/usr/bin/env bash
all="$*"; printf '%s\n' "${all//$'\n'/ }" >> "$FAKE_GH_LOG"
case "$1 $2" in
  "issue list") cat "$FAKE_GH_DIR/issues.json" ;;
  "issue view")
    # --jq is applied by the real gh; emulate it with jq.
    jqexpr=""; prev=""
    for a in "$@"; do [ "$prev" = "--jq" ] && jqexpr="$a"; prev="$a"; done
    f="$FAKE_GH_DIR/issue_$3.json"
    [ -f "$f" ] && jq -r "$jqexpr" "$f" ;;
esac
exit 0
"""


def loop_script() -> str:
    wf = yaml.safe_load(LOOP.read_text())
    for step in wf["jobs"]["loop"]["steps"]:
        if step.get("name") == "Long-poll and forecast":
            return step["run"]
    raise AssertionError("loop step not found")


def bash_function(name: str) -> str:
    """The text of ``name() { ... }`` from the loop script (functions close with a line holding only '}')."""
    m = re.search(rf"^{re.escape(name)}\(\) \{{.*?^\}}$", loop_script(), re.S | re.M)
    assert m is not None, f"function {name} not found in the loop script"
    return m.group(0)


def run_bash(tmp: Path, body: str, *, functions: tuple[str, ...], env: dict[str, str] | None = None) -> str:
    """Run ``body`` after defining ``functions``; returns stdout. The fake gh logs to ``tmp/gh.log``."""
    bin_dir = tmp / "bin"
    bin_dir.mkdir(exist_ok=True)
    gh = bin_dir / "gh"
    gh.write_text(FAKE_GH)
    gh.chmod(0o755)
    (tmp / "gh.log").touch()
    if not (tmp / "issues.json").exists():
        (tmp / "issues.json").write_text("[]")
    script = "\n".join(bash_function(f) for f in functions) + "\n" + body
    full_env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "FAKE_GH_LOG": str(tmp / "gh.log"),
        "FAKE_GH_DIR": str(tmp),
        "ALERTED": str(tmp / "alerted.txt"),
        "ALERT_LABEL": "forecast-loop-alert",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "o/r",
        "GITHUB_RUN_ID": "1",
        "GITHUB_REPOSITORY_OWNER": "o",
        "GEN": "0",
        **(env or {}),
    }
    (tmp / "alerted.txt").touch()
    r = subprocess.run(
        ["bash", "-c", f"set -uo pipefail\n{script}"],
        env=full_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    return r.stdout


def gh_calls(tmp: Path) -> list[str]:
    return [line for line in (tmp / "gh.log").read_text().splitlines() if line]
