"""QA2 bug 1 (chair decision 17): the G2 harness's JSON fixtures must not be gitignored.

`*.json` in .gitignore once dropped them silently from a commit, so backtest/tests failed on every fresh
checkout (and the G2 workflow went red before scoring). This pins the negation.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURES = sorted((REPO / "backtest" / "tests" / "fixtures").glob("*.json"))


def test_the_backtest_json_fixtures_exist() -> None:
    names = {p.name for p in FIXTURES}
    assert {"coinbase_btc_daily_with_planted.json", "mantic_resolved_list_with_cp_2026_09_09.json"} <= names


@pytest.mark.skipif(shutil.which("git") is None or not (REPO / ".git").exists(), reason="needs a git checkout")
@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.name)
def test_no_backtest_fixture_is_gitignored(path: Path) -> None:
    rel = path.relative_to(REPO).as_posix()
    result = subprocess.run(["git", "check-ignore", "-q", rel], cwd=REPO, check=False)
    assert result.returncode == 1, f"{rel} is gitignored: a fresh checkout would not have it"
