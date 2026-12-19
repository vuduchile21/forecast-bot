"""QA5 N-20: a SHADOW quant forecast never holds up the post.

End to end through ``_run_individual_question`` and the real publish path: the quant forecaster's series fetch
is made slow (a real ``time.sleep`` in its HTTP transport, inside its worker thread). The LLM forecast must be
POSTED before the shadow forecast finishes, and the shadow is still saved afterwards.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from tests.quant.test_quant_e2e import FakeHttp, FakePost, _bot, _btc_binary
from tests.quant.test_quant_e2e import wire as wire  # fixture re-export

SLOW_S = 1.5


class SlowHttp(FakeHttp):
    def get_bytes(self, url: str, params: Any = None) -> bytes:
        time.sleep(SLOW_S)  # a slow upstream, in the quant forecaster's worker thread
        return super().get_bytes(url, params)


async def test_the_post_goes_out_before_a_slow_shadow_finishes(wire: FakePost, tmp_path: Path) -> None:
    bot = _bot({}, SlowHttp(), llm_value=0.61)  # every class SHADOW
    started = time.monotonic()
    await bot._run_individual_question(_btc_binary(7801))
    posted_after = time.monotonic() - started
    assert wire.forecasts[0][0]["probability_yes"] == pytest.approx(0.61)
    assert posted_after < SLOW_S, "the publish did not wait for the shadow quant"
    shadow = tmp_path / "cache" / "quant_shadow" / "107801.json"
    assert not shadow.exists(), "still running in the background at publish time"
    assert await bot.drain_shadow_tasks(timeout_s=30) == 0
    assert json.loads(shadow.read_text())["series_id"] == "cb:BTC-USD"


async def test_a_shadow_past_its_timeout_is_dropped_not_waited_for(wire: FakePost, tmp_path: Path) -> None:
    bot = _bot({}, SlowHttp(), llm_value=0.61)
    await bot._run_individual_question(_btc_binary(7802))
    left = await bot.drain_shadow_tasks(timeout_s=0.05)
    assert left == 1
    assert len(wire.forecasts) == 1
