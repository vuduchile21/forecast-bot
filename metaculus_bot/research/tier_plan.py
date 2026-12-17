"""The research half of an M4 tier plan, carried to the orchestrator in a ContextVar.

The cost governor (``metaculus_bot.cost_governor``) picks a tier per question; the research
orchestrator must honor it (which providers run, which summarizer, whether the agentic loop runs)
but may not import the forecaster stages (import-linter contract "research does not import the
forecast/aggregation/stacking stages"). So the governor's plan is reduced to this small value and
set in a ContextVar around the question's research call. Every provider task the orchestrator
creates inherits it.

Unset (``None``) means "no governor": the orchestrator behaves exactly as upstream nostream, with
the env flags alone deciding. The env flags stay master kill switches either way: a provider runs
only when its flag is on AND the plan allows it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

# Provider names as ``ResearchOrchestrator._select_research_providers`` labels them.
PROVIDER_ASKNEWS = "asknews"
PROVIDER_NATIVE_SEARCH = "native_search"
PROVIDER_GEMINI_SEARCH = "gemini_search"
PROVIDER_FINANCIAL_DATA = "financial_data"
PROVIDER_TS_ANCHOR = "timeseries_anchor"
PROVIDER_PREDICTION_MARKET = "prediction_market"
PROVIDER_RESOLUTION_SOURCE = "resolution_source"
PROVIDER_WEATHER = "weather"
PROVIDER_TRACKER = "tracker_threshold"
PROVIDER_CONGRESS = "congress_gov"
PROVIDER_FEDERAL_REGISTER = "federal_register"


@dataclass(frozen=True)
class ResearchPlan:
    """What one question's research may spend.

    ``providers`` names the add-on providers allowed to run (the primary AskNews provider always
    runs when configured). ``summarizer_llm`` replaces the AskNews summarizer; ``None`` with
    ``asknews_raw_char_cap`` set means "no summarizer, ship the raw articles trimmed to the cap".
    ``gap_fill`` False skips the agentic research loop. ``url_context`` False keeps the paid Gemini
    url_context rung of the resolution-source ladder off. ``loop_driver`` / ``loop_max_steps`` /
    ``loop_max_output_tokens`` make the loop the tier's cheap one (edges-1: every tier above FLOOR runs it).
    """

    tier: str
    providers: frozenset[str]
    native_search_model: str | None = None
    summarizer_llm: Any | None = None
    asknews_raw_char_cap: int | None = None
    gap_fill: bool = False
    url_context: bool = False
    fast_path: bool = False
    # edges-1: the tier's own research-loop driver (model, effort, tool-call cap, wall) and hard step cap. None keeps
    # nostream's GAP_FILL_V2_DEFAULT_CONFIG (the ungoverned path). Typed loosely so research/ need not import llm_configs.
    loop_driver: Any | None = None
    loop_max_steps: int | None = None
    loop_max_output_tokens: int | None = None


current_research_plan: ContextVar[ResearchPlan | None] = ContextVar("current_research_plan", default=None)


def active_research_plan() -> ResearchPlan | None:
    return current_research_plan.get()


@contextmanager
def research_plan_scope(plan: ResearchPlan | None) -> Iterator[None]:
    token = current_research_plan.set(plan)
    try:
        yield
    finally:
        current_research_plan.reset(token)


def provider_allowed(name: str) -> bool:
    """True when no plan is active or the active plan allows ``name``."""
    plan = current_research_plan.get()
    return plan is None or name in plan.providers
