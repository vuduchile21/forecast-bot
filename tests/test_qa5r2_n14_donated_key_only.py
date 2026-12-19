"""QA5 N-14 / QA1-06 residual: only the donated OpenRouter key can be spent, at the shared transport.

litellm talks real HTTP to a loopback endpoint; the tests count what reached it. The personal-key, direct-Anthropic
and keyless paths are refused before sending, whatever the environment says, and Mantic mode will not start.
"""

from __future__ import annotations

from typing import Any

import pytest
from forecasting_tools.ai_models import general_llm as ft_general_llm

from metaculus_bot import cli, llm_transport
from metaculus_bot.fallback_openrouter import build_llm_with_openrouter_fallback
from metaculus_bot.llm_transport import NonDonatedKeyError
from metaculus_bot.research.agentic import llm as agentic_llm
from tests.fake_openrouter import FakeOpenRouter
from tests.fake_openrouter import fake_openrouter as fake_openrouter  # fixture re-export

DONATED, PERSONAL = "sk-donated-test", "sk-personal-test"


@pytest.fixture
def guarded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OAI_ANTH_OPENROUTER_KEY", DONATED)
    monkeypatch.setenv("OPENROUTER_API_KEY", PERSONAL)
    llm_transport.install_transport_guard()  # conftest restores the seams after each test


async def _send(seam: Any, fake: FakeOpenRouter, **kw: Any) -> Any:
    return await seam(api_base=fake.base, messages=[{"role": "user", "content": "q"}], **kw)


async def test_the_donated_key_goes_through(guarded: None, fake_openrouter: FakeOpenRouter) -> None:
    await _send(ft_general_llm.acompletion, fake_openrouter, model="openrouter/openai/x", api_key=DONATED)
    assert fake_openrouter.auth == [f"Bearer {DONATED}"]


@pytest.mark.parametrize(
    "kw",
    [
        {"model": "openrouter/openai/x", "api_key": PERSONAL},
        {"model": "openrouter/openai/x"},  # keyless: litellm would read the personal key from the env
        {"model": "anthropic/claude-opus-5-5", "api_key": DONATED},  # the direct Anthropic route
    ],
    ids=["personal-key", "keyless", "direct-anthropic"],
)
@pytest.mark.parametrize("seam_name", ["ft", "agentic"])
async def test_every_other_route_is_refused_before_sending(
    guarded: None, fake_openrouter: FakeOpenRouter, kw: dict[str, Any], seam_name: str
) -> None:
    seam = ft_general_llm.acompletion if seam_name == "ft" else agentic_llm.acompletion
    with pytest.raises(NonDonatedKeyError):
        await _send(seam, fake_openrouter, **kw)
    assert fake_openrouter.requests == []


async def test_the_donated_switch_cannot_turn_personal_spend_on(
    guarded: None, fake_openrouter: FakeOpenRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DONATED_OPENROUTER_KEY_ENABLED=false used to route every slug to the personal key (Mantic's setup)."""
    monkeypatch.setenv("DONATED_OPENROUTER_KEY_ENABLED", "false")
    llm = build_llm_with_openrouter_fallback("openrouter/openai/gpt-test", role="parser")
    llm.litellm_kwargs["api_base"] = fake_openrouter.base
    llm.litellm_kwargs["allowed_tries"] = 1
    with pytest.raises(NonDonatedKeyError):
        await ft_general_llm.acompletion(**{**llm.litellm_kwargs, "messages": [{"role": "user", "content": "q"}]})
    assert fake_openrouter.requests == []


def test_mantic_mode_will_not_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DONATED_OPENROUTER_KEY_ENABLED", "false")
    with pytest.raises(RuntimeError, match="hard-disabled"):
        cli._configure_process("mantic")


def test_a_personal_key_blocks_every_mode_mantic_included(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", PERSONAL)
    for mode in ("tournament", "minibench", "mantic"):
        with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
            cli._assert_no_paid_fallback_keys(mode)
