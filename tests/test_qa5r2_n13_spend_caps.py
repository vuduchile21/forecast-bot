"""QA5 N-13: hard spend ceilings at the shared transport, with actual billed usage.

litellm makes real HTTP calls to a loopback endpoint that bills each call (``usage.cost``). The guard is installed
on the real seams (forecasting-tools' ``acompletion`` and the agentic loop's), and the tests count the requests
that actually reached the endpoint: a refused call must never be sent.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from forecasting_tools.ai_models import general_llm as ft_general_llm

from metaculus_bot import llm_transport
from metaculus_bot.cost_governor import CostGovernor, GovernorConfig, set_active_governor
from metaculus_bot.llm_transport import SpendCapError, current_question
from metaculus_bot.research.agentic import llm as agentic_llm
from tests.fake_openrouter import FakeOpenRouter
from tests.fake_openrouter import fake_openrouter as fake_openrouter  # fixture re-export

MODEL = "openrouter/openai/gpt-test"


@pytest.fixture
def guarded(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for module, name in llm_transport._SEAMS:
        monkeypatch.setattr(module, name, getattr(module, name))  # restored after the test
    monkeypatch.setenv("OAI_ANTH_OPENROUTER_KEY", "k")  # the donated key: the only key the guard lets through
    llm_transport.install_transport_guard()
    llm_transport.reset_transport_ledger()
    yield
    set_active_governor(None)
    llm_transport.reset_transport_ledger()


async def _call(seam: Any, fake: FakeOpenRouter) -> Any:
    return await seam(model=MODEL, api_base=fake.base, api_key="k", messages=[{"role": "user", "content": "q"}])


async def test_the_per_question_cap_refuses_before_sending(
    guarded: None, fake_openrouter: FakeOpenRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUESTION_MAX_SPEND_USD", "0.05")
    token = current_question.set(9001)
    try:
        await _call(ft_general_llm.acompletion, fake_openrouter)  # 0.03
        await _call(agentic_llm.acompletion, fake_openrouter)  # research loop: 0.06 now
        with pytest.raises(SpendCapError):
            await _call(ft_general_llm.acompletion, fake_openrouter)
        with pytest.raises(SpendCapError):
            await _call(agentic_llm.acompletion, fake_openrouter)
    finally:
        current_question.reset(token)
    assert len(fake_openrouter.requests) == 2, "the refused calls never reached the endpoint"
    assert llm_transport.question_spend(9001) == pytest.approx(0.06), "actual billed usage, off the responses"


async def test_the_cap_is_per_question(
    guarded: None, fake_openrouter: FakeOpenRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUESTION_MAX_SPEND_USD", "0.02")
    for qid in (1, 2):
        token = current_question.set(qid)
        try:
            await _call(ft_general_llm.acompletion, fake_openrouter)
            with pytest.raises(SpendCapError):
                await _call(ft_general_llm.acompletion, fake_openrouter)
        finally:
            current_question.reset(token)
    assert len(fake_openrouter.requests) == 2


def _governor(*, limit_remaining: float | None, usage: float, cap: float | None) -> CostGovernor:
    now = datetime(2027, 2, 1, tzinfo=UTC)
    # QA6 B1: a key with no usage before this season (baseline 0), so lifetime usage equals season usage here.
    config = GovernorConfig(
        season_end=(now + timedelta(days=60)).date(), season_max_spend_usd=cap, season_usage_baseline_usd=0.0
    )
    gov = CostGovernor(
        config,
        api_key="k",
        fetcher=lambda _k, _t: {"limit": None, "limit_remaining": limit_remaining, "usage": usage},
        clock=lambda: now,
    )
    gov.refresh_balance()
    return gov


def test_remaining_is_the_min_of_the_key_and_the_season_ceiling() -> None:
    assert _governor(limit_remaining=100.0, usage=49.9, cap=50.0).remaining_usd() == pytest.approx(0.1)
    assert _governor(limit_remaining=0.2, usage=10.0, cap=50.0).remaining_usd() == pytest.approx(0.2)
    assert _governor(limit_remaining=100.0, usage=60.0, cap=50.0).remaining_usd() == 0.0


async def test_the_season_ceiling_stops_paid_calls_mid_run(guarded: None, fake_openrouter: FakeOpenRouter) -> None:
    gov = _governor(limit_remaining=100.0, usage=49.95, cap=50.0)  # 0.05 left under SEASON_MAX_SPEND
    set_active_governor(gov)
    await _call(ft_general_llm.acompletion, fake_openrouter)  # 0.03 billed -> 0.02 left
    await _call(ft_general_llm.acompletion, fake_openrouter)  # 0.03 billed -> 0 left
    with pytest.raises(SpendCapError):
        await _call(agentic_llm.acompletion, fake_openrouter)
    assert len(fake_openrouter.requests) == 2
    assert gov.actual_since_read_usd == pytest.approx(0.06)


def test_a_bad_season_ceiling_value_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEASON_MAX_SPEND", "fifty")
    assert GovernorConfig.from_env().season_max_spend_usd == 0.0


async def test_installing_twice_books_a_call_once(
    guarded: None, fake_openrouter: FakeOpenRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm_transport.install_transport_guard()
    assert llm_transport.transport_guard_installed()
    token = current_question.set(7)
    try:
        await _call(ft_general_llm.acompletion, fake_openrouter)
    finally:
        current_question.reset(token)
    assert llm_transport.question_spend(7) == pytest.approx(0.03)
