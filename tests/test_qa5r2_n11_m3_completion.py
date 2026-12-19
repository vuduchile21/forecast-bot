"""QA5 N-11: a quant-only forecast publishes only after a COMPLETE M3 pass.

End to end through ``_run_individual_question`` and the real publish path (``wire``): the real M3 checker runs
with its LLM half answering through a stub transport that times out, raises, or returns unparseable text. Each
incomplete pass must defer to the LLM route; a complete pass lets the quant post.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

import metaculus_bot.forecaster as forecaster_module
from metaculus_bot.quant.routing import QuantMode
from tests.quant.test_quant_e2e import FakeHttp, FakePost, _bot, _btc_binary
from tests.quant.test_quant_e2e import wire as wire  # fixture re-export


async def _times_out(*_a: Any) -> str:
    await asyncio.sleep(5)
    return "{}"


async def _raises(*_a: Any) -> str:
    raise ConnectionError("m3 model endpoint refused")


async def _garbage(*_a: Any) -> str:
    return "I think the threshold is fine, no JSON here"


@pytest.fixture
def m3_on(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setenv("M3_CHECKER_ENABLED", "true")
    monkeypatch.setattr(forecaster_module, "M3_TIMEOUT_S", 0.05)
    return monkeypatch


@pytest.mark.parametrize("llm", [_times_out, _raises, _garbage], ids=["skipped_timeout", "llm_error", "parse_error"])
async def test_an_incomplete_m3_pass_defers_to_the_llm(wire: FakePost, m3_on: pytest.MonkeyPatch, llm: Any) -> None:
    m3_on.setattr(forecaster_module, "_m3_llm_call", llm)
    bot = _bot({"cb": QuantMode.OVERRIDE}, FakeHttp(), llm_value=0.42)
    await bot._run_individual_question(_btc_binary(7601))
    assert "research" in bot.llm_calls, "the LLM route ran"
    assert wire.forecasts[0][0]["probability_yes"] == pytest.approx(0.42)


async def test_a_complete_m3_pass_lets_the_quant_post(wire: FakePost, m3_on: pytest.MonkeyPatch) -> None:
    async def clean(*_a: Any) -> str:
        return '{"conflicts": [], "warnings": []}'

    m3_on.setattr(forecaster_module, "_m3_llm_call", clean)
    bot = _bot({"cb": QuantMode.OVERRIDE}, FakeHttp())
    await bot._run_individual_question(_btc_binary(7602))
    assert bot.llm_calls == []
    assert len(wire.forecasts) == 1


def test_the_completion_rule() -> None:
    spec = type("Spec", (), {"llm_status": "skipped_budget"})()
    assert forecaster_module.m3_incomplete(spec, allow_llm=False) is None, "the governor chose no LLM half"
    assert forecaster_module.m3_incomplete(spec, allow_llm=True) == "m3_incomplete:skipped_budget"
    assert forecaster_module.m3_incomplete(object(), allow_llm=True) == "m3_incomplete:missing"
