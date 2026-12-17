"""Chair decision 17 (QA2 bug 6): the agentic research loop and the forecast continuation call litellm
directly (bypassing MultimodalLlm.invoke), so their transport honours the run's 402 credit latch itself:
a credit failure there sets the latch, and once it is set no further call is made.
"""

from __future__ import annotations

from typing import Any

import pytest

from metaculus_bot import cost_governor as cg
from metaculus_bot.fallback_openrouter import (
    CreditLatchedError,
    add_credit_exhausted_listener,
    add_credit_latch_probe,
)
from metaculus_bot.forecaster import ContinuationForecaster
from metaculus_bot.research.agentic import llm as agentic_llm
from metaculus_bot.research.agentic.types import ContinuationContext, LoopConfig
from metaculus_bot.tier_profiles import Tier
from tests.conftest import make_mock_binary_question
from tests.test_cost_governor import _governor


@pytest.fixture
def governor(monkeypatch: pytest.MonkeyPatch) -> cg.CostGovernor:
    monkeypatch.setenv("OAI_ANTH_OPENROUTER_KEY", "sk-donated")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    gov = _governor(500.0)
    cg.set_active_governor(gov)
    add_credit_exhausted_listener(cg.notify_credit_exhausted)
    add_credit_latch_probe(cg.credit_latch_active)
    return gov


def _payment_required(**_kwargs: Any) -> Any:
    raise RuntimeError("OpenrouterException - 402 Payment Required: key limit exceeded")


async def test_a_402_in_the_agentic_transport_trips_the_latch(
    governor: cg.CostGovernor, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def acompletion(**kwargs: Any) -> Any:
        return _payment_required(**kwargs)

    monkeypatch.setattr(agentic_llm, "acompletion", acompletion)
    call = agentic_llm.build_default_llm_call(LoopConfig(model="openai/gpt-x", wall_deadline_s=5.0))
    # The builder's declared type is the LlmCall protocol; the retry-free leg lives on the concrete class.
    assert isinstance(call, agentic_llm.DefaultLlmCall)
    with pytest.raises(RuntimeError, match="402"):
        await call.single_attempt([{"role": "user", "content": "hi"}], None)
    assert governor.exhausted
    assert governor.plan_for(make_mock_binary_question()).tier is Tier.FLOOR


async def test_once_latched_the_agentic_transport_makes_no_call(
    governor: cg.CostGovernor, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []

    async def acompletion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        raise AssertionError("no paid call after the latch")

    monkeypatch.setattr(agentic_llm, "acompletion", acompletion)
    governor.on_credit_exhausted("test")
    call = agentic_llm.build_default_llm_call(LoopConfig(model="openai/gpt-x", wall_deadline_s=5.0))
    with pytest.raises(CreditLatchedError):
        await call([{"role": "user", "content": "hi"}], None)
    assert calls == []


async def test_a_402_in_the_continuation_forecast_trips_the_latch(
    governor: cg.CostGovernor, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def acompletion(**kwargs: Any) -> Any:
        return _payment_required(**kwargs)

    monkeypatch.setattr(agentic_llm, "acompletion", acompletion)
    llm_call = agentic_llm.build_default_llm_call(LoopConfig(model="openai/gpt-x", wall_deadline_s=5.0))
    context = ContinuationContext(
        messages=[{"role": "user", "content": "research"}], tools_json=[], llm_call=llm_call, driver_model="x"
    )
    with pytest.raises(RuntimeError, match="402"):
        await ContinuationForecaster("openrouter/openai/gpt-x", context).invoke("forecast now")
    assert governor.exhausted
