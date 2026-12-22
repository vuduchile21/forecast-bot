"""Final-QA fix 7: the numeric floor profile comes from the run mode; the slug regex only cross-checks it."""

from __future__ import annotations

import importlib.util
import logging
import sys

import pytest
from forecasting_tools.data_models.questions import NumericQuestion

from metaculus_bot import cli
from metaculus_bot.cli import RunMode
from metaculus_bot.numeric import seasonal_floor
from metaculus_bot.numeric.seasonal_floor import (
    PROFILE_MINIBENCH,
    PROFILE_NONE,
    PROFILE_SEASONAL,
    numeric_floor_profile,
)
from tests.cli_test_helpers import _configure_process_stubs
from tests.loop_bash_harness import REPO
from tests.pipeline_test_helpers import make_real_numeric_question


def _q(slugs: list[str], qid: int = 1) -> NumericQuestion:
    return make_real_numeric_question(qid).model_copy(update={"tournament_slugs": slugs})


@pytest.fixture(autouse=True)
def _no_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NUMERIC_FLOOR_PROFILE", raising=False)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("tournament", PROFILE_SEASONAL),
        ("minibench", PROFILE_MINIBENCH),
        ("metaculus_cup", PROFILE_NONE),
        ("test_questions", PROFILE_NONE),
    ],
)
def test_the_run_mode_decides(mode: str, expected: str) -> None:
    seasonal_floor.set_run_mode(mode)
    # A renamed season whose slug the regex does not know still gets the seasonal floor in a tournament run.
    assert numeric_floor_profile(_q(["spring-bot-cup-2027-renamed"])) == expected


def test_a_disagreeing_slug_is_logged_once_and_the_mode_wins(caplog: pytest.LogCaptureFixture) -> None:
    seasonal_floor.set_run_mode("minibench")
    q = _q(["fall-futureeval-2026"], qid=7)
    with caplog.at_level(logging.WARNING):
        assert numeric_floor_profile(q) == PROFILE_MINIBENCH
        assert numeric_floor_profile(q) == PROFILE_MINIBENCH
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FLOOR_PROFILE_MISMATCH")]
    assert lines == ["FLOOR_PROFILE_MISMATCH: question=7 mode_profile=minibench slug_profile=seasonal"]


def test_a_minibench_post_never_gets_the_seasonal_floor_whatever_the_mode() -> None:
    seasonal_floor.set_run_mode("tournament")
    assert numeric_floor_profile(_q(["minibench-2027-01"])) == PROFILE_MINIBENCH


def test_without_a_run_mode_the_slugs_still_decide() -> None:
    seasonal_floor.set_run_mode(None)
    assert numeric_floor_profile(_q(["fall-futureeval-2026"])) == PROFILE_SEASONAL
    assert numeric_floor_profile(_q(["something-else"])) == PROFILE_NONE


def test_the_override_still_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    seasonal_floor.set_run_mode("tournament")
    monkeypatch.setenv("NUMERIC_FLOOR_PROFILE", "none")
    assert numeric_floor_profile(_q(["fall-futureeval-2026"])) == PROFILE_NONE


def test_the_mismatch_marker_passes_the_public_log_filter() -> None:
    spec = importlib.util.spec_from_file_location("slf_fq7", REPO / ".github/scripts/safe_log_filter.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["slf_fq7"] = module
    spec.loader.exec_module(module)
    line = "FLOOR_PROFILE_MISMATCH: question=7 mode_profile=minibench slug_profile=seasonal"
    assert list(module.safe_lines([line])) == [line]


_MODE_PROFILES: list[tuple[RunMode, str]] = [("tournament", "seasonal"), ("minibench", "minibench")]


@pytest.mark.parametrize(("mode", "profile"), _MODE_PROFILES)
def test_the_cli_binds_the_run_mode_at_process_setup(
    mode: RunMode, profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA6 m8: behaviour, not source text: after process setup a question with no slug gets the mode's profile."""
    monkeypatch.delenv("NUMERIC_FLOOR_PROFILE", raising=False)
    with _configure_process_stubs():
        cli._configure_process(mode)
    assert numeric_floor_profile(_q([])) == profile
