"""QA5 N-12: an override downgraded to BLEND for safety is never published quant-only, not even over a floor.

End to end: an override-class BTC threshold 60 days out (outside the 0.5-30 day override range, so the quant
forecaster downgrades itself to blend), every LLM member and the floor's cheap call failing on a real
transport error, so the LLM side is the deterministic prior. The post must be the blend, not the quant alone.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from forecasting_tools import BinaryQuestion

from metaculus_bot.quant.routing import QuantMode
from tests.quant.test_quant_e2e import NOW, FakeHttp, FakePost, _bot, _common, _day
from tests.quant.test_quant_e2e import wire as wire  # fixture re-export

PRIOR = 0.30  # the deterministic binary prior the floor falls back to


async def test_a_downgraded_override_over_a_floor_posts_the_blend(wire: FakePost) -> None:
    target = NOW + timedelta(days=60)
    title = f"Will Bitcoin's daily close on Coinbase be above $100,000 on {_day(target)}?"
    fields: dict[str, Any] = _common(7701, title)
    fields["scheduled_resolution_time"] = target + timedelta(days=2)
    q = BinaryQuestion(**fields)
    bot = _bot({"cb": QuantMode.OVERRIDE}, FakeHttp(), llm_value=None)

    async def members_down(*_a: Any, **_k: Any) -> Any:
        raise ConnectionError("402 key limit exceeded")

    setattr(bot, "_make_prediction", members_down)  # noqa: B010
    await bot._run_individual_question(q)
    (payload,) = wire.forecasts
    comment = wire.comments[0]["text"]
    assert "## Blend" in comment, "pooled with the floor, never the quant alone"
    assert "weight 0.50 on the quant model" in comment
    assert payload[0]["probability_yes"] != pytest.approx(PRIOR), "the quant half is in it"
