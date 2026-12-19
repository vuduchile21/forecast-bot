"""Chair decision 18 (QA1-01): the private forecast cache is encrypted, and pull_request CI never restores it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((REPO / ".github" / "workflows").glob("*.y*ml"))
LOOP = REPO / ".github" / "workflows" / "forecast-loop.yml"


# YAML 1.1 reads a bare ``on:`` key as the boolean True, so a workflow's top-level keys are str or bool.
Workflow = dict[str | bool, Any]


def _load(path: Path) -> Workflow:
    return yaml.safe_load(path.read_text())


def _triggers(workflow: Workflow) -> dict[str, Any]:
    on = workflow.get("on") or workflow.get(True) or {}
    return on if isinstance(on, dict) else dict.fromkeys([on] if isinstance(on, str) else on)


def _pr_workflows() -> list[Path]:
    return [p for p in WORKFLOWS if {"pull_request", "pull_request_target"} & set(_triggers(_load(p)))]


def test_pull_request_workflows_exist_and_are_known() -> None:
    assert sorted(p.name for p in _pr_workflows()) == ["ci.yaml", "test_slow.yaml"]


@pytest.mark.parametrize("path", _pr_workflows(), ids=lambda p: p.name)
def test_no_pull_request_workflow_touches_the_forecast_cache(path: Path) -> None:
    text = path.read_text()
    for needle in ("forecast-cache", ".forecast_cache", "FORECAST_CACHE_KEY"):
        assert needle not in text, f"{path.name} references {needle}: a PR run could read the private cache"


@pytest.mark.parametrize("path", _pr_workflows(), ids=lambda p: p.name)
def test_pull_request_workflows_have_a_read_only_token(path: Path) -> None:
    assert _load(path).get("permissions") == {"contents": "read"}


def test_no_workflow_uses_pull_request_target() -> None:
    for path in WORKFLOWS:
        assert "pull_request_target" not in _triggers(_load(path)), path.name


def test_the_loop_never_runs_on_pull_request_and_its_restore_says_so() -> None:
    loop = _load(LOOP)
    assert not {"pull_request", "pull_request_target"} & set(_triggers(loop))
    steps = loop["jobs"]["loop"]["steps"]
    restores = [s for s in steps if s.get("uses", "").startswith(("actions/cache/restore@", "actions/cache@"))]
    assert restores
    for step in restores:
        assert "github.event_name != 'pull_request'" in step["if"]
        assert step["with"]["path"] == ".forecast_cache.tar.enc"


def test_only_the_encrypted_blob_is_cached_and_plaintext_caches_are_purged() -> None:
    steps = _load(LOOP)["jobs"]["loop"]["steps"]
    for step in steps:
        if step.get("uses", "").startswith("actions/cache"):
            assert step["with"]["path"] == ".forecast_cache.tar.enc"
            assert step["with"]["key"].startswith("forecast-cache-enc-")
    encrypt = next(s for s in steps if s.get("id") == "encrypt")
    assert (
        encrypt["run"] == "bash .github/scripts/cache_encrypt.sh"
    )  # QA5 N-05: tests/test_qa5_n05_cache_fail_shut.py runs it
    assert encrypt["env"]["FORECAST_CACHE_KEY"] == "${{ secrets.FORECAST_CACHE_KEY }}"
    purge = next(s for s in steps if s.get("name") == "Delete legacy plaintext caches")
    assert 'startswith("forecast-cache-enc-") | not' in purge["run"]
