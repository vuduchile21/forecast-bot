"""QA1-16 remainder (final-QA minor): checkouts keep no credentials; every job asks only for what it uses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from metaculus_bot.constants import GOV_DEFAULT_QUESTIONS_PER_DAY, GOV_MINIBENCH_QUESTIONS_PER_DAY
from tests.loop_bash_harness import LOOP, REPO

WORKFLOWS = sorted((REPO / ".github" / "workflows").glob("*.y*ml"))


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_checkout_drops_its_credentials(path: Path) -> None:
    for job in _load(path)["jobs"].values():
        for step in job.get("steps", []):
            if str(step.get("uses", "")).startswith("actions/checkout@"):
                assert (step.get("with") or {}).get("persist-credentials") is False, f"{path.name}: {step}"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_job_declares_its_own_permissions(path: Path) -> None:
    for name, job in _load(path)["jobs"].items():
        assert "permissions" in job, f"{path.name}: job {name} inherits the workflow's token scope"


def test_the_loop_grants_nothing_by_default_and_each_job_only_its_needs() -> None:
    wf = _load(LOOP)
    assert wf["permissions"] == {}
    assert wf["jobs"]["chain"]["permissions"] == {"actions": "write"}
    assert wf["jobs"]["alert"]["permissions"] == {"issues": "write"}
    assert set(wf["jobs"]["loop"]["permissions"]) == {"contents", "actions", "issues"}


def test_the_heartbeat_push_passes_the_token_for_that_push_only() -> None:
    steps = _load(LOOP)["jobs"]["loop"]["steps"]
    heartbeat = next(s for s in steps if str(s.get("name", "")).startswith("Heartbeat"))
    assert 'git -c http.extraheader="$auth" push' in heartbeat["run"]
    assert "git config --global" not in heartbeat["run"]
    assert "credential.helper" not in heartbeat["run"]
    assert "gh auth setup-git" not in heartbeat["run"]


def test_the_governor_paces_both_calendars_when_minibench_is_on() -> None:
    """Final-QA Section B: one governor calendar must cover every enabled tournament on the shared key."""
    expr = _load(LOOP)["jobs"]["loop"]["env"]["GOV_QUESTIONS_PER_DAY"]
    both = round(GOV_DEFAULT_QUESTIONS_PER_DAY + GOV_MINIBENCH_QUESTIONS_PER_DAY, 1)
    assert f"vars.MINIBENCH_ENABLED == 'true' && '{both}' || '{GOV_DEFAULT_QUESTIONS_PER_DAY}'" in expr
    assert expr.startswith("${{ vars.GOV_QUESTIONS_PER_DAY ||")
