"""Critic arm B (12_edge_redteam B, 14_edge_plan_locked item 7): one GPT-class critic, at most two rounds, with search.

Policy, as locked:
* **skipped when the members agree**: binary spread within ``AGREE_POINTS`` (5 points), MC/numeric largest
  member KL from the mean under ``KL_THRESHOLD``; the arm's forecast is then the production mean, at no cost;
* otherwise, per round (at most ``MAX_ROUNDS`` = 2): the critic reads the research and the members' forecasts and
  rationales, searches (the research loop's own news-search and fetch tools), and writes a critique; every member
  then re-forecasts with the critique appended to the research;
* **stops** as soon as the revised members agree (same 5-point / KL rule), or after round 2.
The arm's forecast is the mean of the last revised members (production's aggregation, so the comparison isolates
the critic).

The critic and the member re-forecast are injected callables, so tests run the whole loop with fakes. Production
callables are built by ``make_search_critic`` (an agentic loop on SHADOW_CRITIC_MODEL with a small tool budget).
Nothing here logs a forecast value or a critique.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from metaculus_bot.shadow_arms.core import disagreement, mean_forecast

logger = logging.getLogger(__name__)

MAX_ROUNDS = 2
AGREE_POINTS = 5.0
KL_THRESHOLD = 0.02
CRITIC_MAX_TOOL_CALLS = 6
CRITIC_WALL_S = 180.0
CRITIC_MAX_STEPS = 8

# critic(question_text, research, member_summaries, round_index) -> critique text
CriticFn = Callable[[str, str, Sequence[str], int], Awaitable[str]]
# revise(member_index, research_with_critique) -> the member's new forecast payload (serialize_value shape)
ReviseFn = Callable[[int, str], Awaitable[dict[str, Any]]]


@dataclass
class CriticOutcome:
    forecast: dict[str, Any]
    rounds: int
    status: str  # "skipped_members_agree" | "converged" | "max_rounds" | "no_members"
    disagreement_before: float
    disagreement_after: float
    critique_chars: list[int] = field(default_factory=list)


def agree(kind: str, values: Sequence[dict[str, Any]]) -> bool:
    d = disagreement(kind, values)
    return d <= AGREE_POINTS if kind == "binary" else d < KL_THRESHOLD


def _summaries(kind: str, values: Sequence[dict[str, Any]], rationales: Sequence[str]) -> list[str]:
    out = []
    for i, (v, why) in enumerate(zip(values, rationales, strict=True), start=1):
        if kind == "binary":
            head = f"Forecaster {i}: P(yes) = {v['p']:.2f}"
        elif kind == "multiple_choice":
            head = f"Forecaster {i}: " + ", ".join(f"{k}: {p:.2f}" for k, p in v["options"].items())
        else:
            cdf = v["cdf"]
            head = f"Forecaster {i}: CDF at 10/50/90% of the grid = {cdf[len(cdf) // 10]:.2f}/{cdf[len(cdf) // 2]:.2f}/{cdf[9 * len(cdf) // 10]:.2f}"
        out.append(f"{head}\n{why[-1500:]}")
    return out


async def run_critic_arm(
    kind: str,
    question_text: str,
    research: str,
    members: Sequence[dict[str, Any]],
    *,
    rationales: Sequence[str],
    critic: CriticFn,
    revise: ReviseFn,
    max_rounds: int = MAX_ROUNDS,
) -> CriticOutcome:
    if not members:
        return CriticOutcome(
            forecast={}, rounds=0, status="no_members", disagreement_before=0.0, disagreement_after=0.0
        )
    before = disagreement(kind, members)
    if agree(kind, members):
        return CriticOutcome(
            forecast=mean_forecast(kind, members),
            rounds=0,
            status="skipped_members_agree",
            disagreement_before=before,
            disagreement_after=before,
        )
    current = list(members)
    current_why = list(rationales)
    lengths: list[int] = []
    rounds = 0
    status = "max_rounds"
    for round_index in range(1, max(1, min(max_rounds, MAX_ROUNDS)) + 1):
        rounds = round_index
        critique = await critic(question_text, research, _summaries(kind, current, current_why), round_index)
        lengths.append(len(critique))
        revised_research = f"{research}\n\n## Critic review (round {round_index})\n{critique}"
        revised: list[dict[str, Any]] = []
        for i in range(len(current)):
            try:
                revised.append(await revise(i, revised_research))
            except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: a failed revision keeps the member's last forecast
                logger.warning("SHADOW_CRITIC_REVISE_FAILED: member=%d error=%s", i, type(exc).__name__)
                revised.append(current[i])
        current = revised
        current_why = [f"(revised after critic round {round_index})"] * len(current)
        if agree(kind, current):
            status = "converged"
            break
    return CriticOutcome(
        forecast=mean_forecast(kind, current),
        rounds=rounds,
        status=status,
        disagreement_before=before,
        disagreement_after=disagreement(kind, current),
        critique_chars=lengths,
    )


CRITIC_SYSTEM_PROMPT = (
    "You are the critic in a forecasting ensemble. Several forecasters disagree about the question below. Find the "
    "crux of their disagreement, check it against the evidence (search news and fetch sources as needed), point out "
    "errors of fact, misread resolution criteria, stale data and miscalibration, and say which direction the "
    "evidence supports. Be concrete and brief. Do not state a probability of your own; the forecasters will revise."
)


def make_search_critic() -> CriticFn:
    """Production critic: an agentic loop on SHADOW_CRITIC_MODEL with the research loop's search and fetch tools."""
    from metaculus_bot.llm_configs import (  # noqa: PLC0415  # lazy: heavy imports
        SHADOW_CRITIC_EFFORT,
        SHADOW_CRITIC_MODEL,
    )
    from metaculus_bot.research.agentic import LoopConfig, build_gap_fill_tools, run_agentic_loop  # noqa: PLC0415

    async def critic(question_text: str, research: str, summaries: Sequence[str], round_index: int) -> str:
        tools = [t for t in build_gap_fill_tools(question_text) if t.name in ("search_news", "fetch")]
        config = LoopConfig(
            model=SHADOW_CRITIC_MODEL,
            reasoning_effort=SHADOW_CRITIC_EFFORT,
            max_tool_calls=CRITIC_MAX_TOOL_CALLS,
            wall_deadline_s=CRITIC_WALL_S,
            conclude_threshold_s=30.0,
            max_steps=CRITIC_MAX_STEPS,
            max_output_tokens=32_000,
        )
        brief = (
            f"# Question\n{question_text}\n\n# Research the forecasters saw\n{research[-12000:]}\n\n"
            f"# Forecasters (round {round_index})\n" + "\n\n".join(summaries)
        )
        result = await run_agentic_loop(CRITIC_SYSTEM_PROMPT, brief, tools, config, log_prefix="shadow_critic ")
        return result.findings_markdown or ""

    return critic
