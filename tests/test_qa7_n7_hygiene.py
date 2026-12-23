"""QA7 n7: hygiene. The loop's real prune step keeps a queued fallback comment; the pillow ignore has an expiry."""

from __future__ import annotations

import os
import subprocess
import time
import tomllib
from datetime import date
from pathlib import Path

import yaml

from tests.loop_bash_harness import LOOP, REPO


def test_the_prune_step_keeps_queued_comments_in_both_queues(tmp_path: Path) -> None:
    steps = yaml.safe_load(LOOP.read_text())["jobs"]["loop"]["steps"]
    script = next(s for s in steps if s.get("name") == "Prune old private files")["run"]
    cache = tmp_path / ".forecast_cache"
    files = {
        "explanations/900_901.md": True,  # a queued comment: kept whatever its age
        "explanations_fallback/902_903.md": True,  # the fallback queue's copy: kept too
        "explanations_fallback/904_905.repaired": False,  # settled: pruned for age
        "logs/run_1.log": False,
    }
    old = time.time() - 90 * 86400
    for rel in files:
        path = cache / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
        os.utime(path, (old, old))
    env = {**os.environ, "CACHE_DIR": ".forecast_cache", "CACHE_KEEP_DAYS": "21", "SHADOW_KEEP_DAYS": "400"}
    subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env, check=True, timeout=30)
    assert {rel: (cache / rel).exists() for rel in files} == files


def test_the_unfixed_pillow_ignore_expires() -> None:
    """An advisory ignored for want of a fix lapses on a date, so the audit fails again and it is re-checked."""
    config = tomllib.loads((REPO / "osv-scanner.toml").read_text())
    pillow = [v for v in config["IgnoredVulns"] if v["id"] == "GHSA-rr9w-vmjp-9cg9"]
    assert len(pillow) == 1
    until = pillow[0].get("ignoreUntil")
    assert isinstance(until, date), "a TOML date osv-scanner reads"
    assert until > date(2026, 12, 22)
