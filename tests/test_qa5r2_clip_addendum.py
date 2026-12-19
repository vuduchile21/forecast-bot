"""QA1-04 residual: whenever the posted value differs from the value in the reasoning, clipping included, the
comment says so. Publish level: ft's real report body through the hardened client, the POSTed comment captured at
the ``requests.post`` seam. Member level: the real binary runner on a reply stating a value past the clamp.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import requests
from forecasting_tools import BinaryQuestion, GeneralLlm
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from metaculus_bot.forecaster_runners import MEMBER_CLIP_NOTE, run_binary_forecast
from tests.test_m1_hardening import _binary_report
from tests.test_m1_hardening import hardened_publish as hardened_publish  # fixture re-export


def _capture(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []

    def post(url: str, *_a: Any, json: Any = None, **_k: Any) -> Any:
        sent.append({"url": url, "json": json})
        response = MagicMock()
        response.raise_for_status.return_value = None
        return response

    monkeypatch.setattr(requests, "post", post)
    return sent


@pytest.mark.parametrize("value", [0.995, 0.004])
async def test_a_clipped_binary_carries_the_addendum(
    hardened_publish: Path, monkeypatch: pytest.MonkeyPatch, value: float
) -> None:
    sent = _capture(monkeypatch)
    await _binary_report(value).publish_report_to_metaculus(MetaculusClient(token="t"))
    forecast = next(s["json"] for s in sent if s["url"].endswith("/questions/forecast/"))
    comment = next(s["json"]["text"] for s in sent if s["url"].endswith("/comments/create/"))
    assert forecast[0]["probability_yes"] in (0.98, 0.02)
    assert "## Final validation" in comment
    assert "clipped to the nearest bound" in comment


async def test_an_unclipped_binary_has_no_addendum(hardened_publish: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _capture(monkeypatch)
    await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(token="t"))
    comment = next(s["json"]["text"] for s in sent if s["url"].endswith("/comments/create/"))
    assert "## Final validation" not in comment


@pytest.mark.parametrize(("stated", "noted"), [(0.995, True), (0.75, False)])
async def test_a_member_value_moved_by_the_clamp_is_noted(stated: float, noted: bool) -> None:
    question = MagicMock(spec=BinaryQuestion)
    question.id_of_question = 1001
    question.page_url = "https://metaculus.com/questions/1001"
    forecaster = GeneralLlm(model="test-forecaster")
    reply = f'```json\n{{"question_type":"binary","posterior_prob":{stated}}}\n```'
    with (
        patch("metaculus_bot.forecaster_runners.binary_prompt", return_value="prompt"),
        patch.object(forecaster, "invoke", new=AsyncMock(return_value=reply)),
    ):
        result = await run_binary_forecast(question, "research", forecaster, GeneralLlm(model="test-parser"))
    assert (MEMBER_CLIP_NOTE in result.reasoning) is noted
