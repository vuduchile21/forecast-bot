"""AskNews is the forecast loop's primary research provider (nostream's Mantic/Cup workflows were deleted,
chair decision 9). The loop must wire its credentials and must not switch the provider off."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_WORKFLOWS_DIR = Path(__file__).resolve().parent.parent / ".github" / "workflows"
_ASKNEWS_CREDENTIAL_VARIABLES = ("ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET")


def _loop_environment() -> dict[str, Any]:
    workflow = yaml.safe_load((_WORKFLOWS_DIR / "forecast-loop.yml").read_text())
    return workflow["jobs"]["loop"]["env"]


def test_asknews_stays_on_for_the_forecast_loop() -> None:
    environment = _loop_environment()
    assert "RESEARCH_PROVIDER" not in environment
    for variable in _ASKNEWS_CREDENTIAL_VARIABLES:
        assert environment[variable] == f"${{{{ secrets.{variable} }}}}"


def test_asknews_runs_at_the_metaculus_allotment_pace() -> None:
    environment = _loop_environment()
    assert environment["ASKNEWS_MAX_CONCURRENCY"] == "1"
