"""Chair decision 19 (QA1-06): paid-key paths are removed or refused.

The CLI refuses to start in every Metaculus mode while any paid key is present; the Makefile no longer
offers the personal-key Mantic runs or the cron-job.org dispatcher. (Mantic mode keeps nostream's own
personal-keys-only guard; see cli._assert_no_paid_fallback_keys.)
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from metaculus_bot import cli

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("mode", ["tournament", "minibench", "quarterly_cup", "metaculus_cup", "test_questions"])
@pytest.mark.parametrize("var", cli.PAID_FALLBACK_KEY_ENVS)
def test_any_paid_key_refuses_every_metaculus_mode(monkeypatch: pytest.MonkeyPatch, mode: str, var: str) -> None:
    for name in cli.PAID_FALLBACK_KEY_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(var, "sk-personal")
    with pytest.raises(RuntimeError, match=var):
        cli._assert_no_paid_fallback_keys(mode)  # type: ignore[arg-type]


def test_no_paid_key_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in cli.PAID_FALLBACK_KEY_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OAI_ANTH_OPENROUTER_KEY", "sk-donated")
    cli._assert_no_paid_fallback_keys("tournament")


def test_the_refusal_runs_at_process_configuration() -> None:
    assert "_assert_no_paid_fallback_keys(run_mode)" in inspect.getsource(cli._configure_process)


def test_the_paid_make_targets_are_gone() -> None:
    makefile = (REPO / "Makefile").read_text()
    for target in ("run_mantic:", "run_mantic_one:", "cronjob_dispatch_setup:"):
        assert f"\n{target}" not in makefile, target
