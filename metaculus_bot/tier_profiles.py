"""The five M4 tiers: what each one runs and what it is estimated to cost (edges-1 redesign).

14_edge_plan_locked.md, "Critical defect": the agentic research loop is worth +14 to +21 pts/q, and the old
LEAN/MINIMAL tiers dropped it, which put the bot in the single-prompt band (~0/q). So:

* **every tier above FLOOR keeps an agentic research loop** (a cheap driver at high/max effort with a capped
  number of steps), and
* **spend priority is research first, then final-forecast effort, then samples** (E7 "Where to spend").

The three LLM tiers are not hand-written rosters any more: each is ``compose_profile`` applied to the tier's
budget, which funds the richest research loop that still leaves the cheapest member, then the highest
effort for the first member, then adds samples while the budget lasts. That makes the priority a property
of the code (pinned in tests) instead of a convention a later edit could drift from.

FULL      terra-high loop (12 tool calls), markets, terra summarizer, members haiku-5.5 max / luna max x5.
LEAN      luna-high loop (16 tool calls), markets, luna summarizer, members haiku max, luna max, haiku max.
MINIMAL   luna-high loop (8 tool calls), raw AskNews trimmed, one haiku-5.5 xhigh member + luna max fallback
          (research first: at this budget the loop is kept and effort steps down from max to xhigh).
QUANT_ONLY  M2's deterministic forecast; no ensemble.
FLOOR     one luna call + parser, no loop; the deterministic prior only if even that fails (decision 5).

Costs are priors (USD/question), from E7's $/call table and the loop's measured shape (17k in per step,
~2-6k out at high); recalibrate from the CREDIT_ROLE_SPEND ledger after the first runs. The governor only
compares them with the live allowance, so a recalibration is a table edit here.

Haiku-5.5 is UNVERIFIED on the donated key: ``metaculus_bot.model_probe`` checks at startup and calls
``rebuild_tier_profiles`` with the unserved models, which swaps them for luna (same price) everywhere.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from enum import StrEnum

from forecasting_tools import GeneralLlm

from metaculus_bot.constants import GapFillDriverConfig
from metaculus_bot.llm_configs import (
    FLOOR_LUNA_FORECASTER,
    LOOP_DRIVER_LUNA_HIGH,
    LOOP_DRIVER_LUNA_HIGH_SHORT,
    LOOP_DRIVER_TERRA_HIGH,
    LOOP_DRIVERS_BY_NAME,
    LOOP_MAX_OUTPUT_TOKENS,
    PROBE_FALLBACK_MODEL,
    SUMMARIZER_LLM,
    TIER_HAIKU_MAX_FORECASTER,
    TIER_HAIKU_XHIGH_FORECASTER,
    TIER_LUNA_HIGH_FORECASTER,
    TIER_LUNA_MAX_FORECASTER,
    TIER_LUNA_SUMMARIZER,
)
from metaculus_bot.research.tier_plan import (
    PROVIDER_CONGRESS,
    PROVIDER_FEDERAL_REGISTER,
    PROVIDER_FINANCIAL_DATA,
    PROVIDER_PREDICTION_MARKET,
    PROVIDER_RESOLUTION_SOURCE,
    PROVIDER_TRACKER,
    PROVIDER_TS_ANCHOR,
    PROVIDER_WEATHER,
    ResearchPlan,
)


class Tier(StrEnum):
    FULL = "FULL"
    LEAN = "LEAN"
    MINIMAL = "MINIMAL"
    QUANT_ONLY = "QUANT_ONLY"
    FLOOR = "FLOOR"


# Richest first: the governor walks this list and takes the first tier that fits the allowance.
LLM_TIERS_RICHEST_FIRST: tuple[Tier, ...] = (Tier.FULL, Tier.LEAN, Tier.MINIMAL)

QTYPES: tuple[str, ...] = ("binary", "multiple_choice", "numeric", "discrete", "date")

_QTYPE_COST_FACTOR: dict[str, float] = {
    "binary": 1.0,
    "multiple_choice": 1.0,
    "numeric": 1.1,
    "discrete": 1.1,
    "date": 1.1,
}
# AskNews raw text kept when a tier has no summarizer (~6k tokens).
MINIMAL_ASKNEWS_CHARS: int = 24_000
FLOOR_ASKNEWS_CHARS: int = 12_000

# Override a tier's loop driver by name (repo variable TIER_LOOP_DRIVER_OVERRIDE, e.g. "LEAN=haiku_max"); for opting
# in to an UNVERIFIED driver (haiku_max, gemini_flash_high) once the donated key is shown to serve it.
TIER_LOOP_DRIVER_OVERRIDE_ENV = "TIER_LOOP_DRIVER_OVERRIDE"


# ------------------------------------------------------------------------------------------- components


@dataclass(frozen=True)
class LoopOption:
    """One research-loop configuration: its driver, a hard step cap and its prior cost per question."""

    name: str
    driver: GapFillDriverConfig
    max_steps: int
    est_cost_usd: float


@dataclass(frozen=True)
class MemberOption:
    """One final-forecast call: the LLM slot, its effort rank (higher is more effort) and its prior cost."""

    name: str
    llm: GeneralLlm
    effort_rank: int
    est_cost_usd: float


# Cheapest first. Priors scaled from the one measured loop cost (Opus high, 50 tool calls: ~$1.20/q, AGENTS.md
# probe_agent_forecaster) by list price per M tokens (Opus $4/$20, terra $1/$5, luna $0.10/$0.50; E7) and tool-call
# count, then doubled for luna/terra verbosity at high effort (Opus is terse, E7). Recalibrate from the ledger.
LOOP_LADDER: tuple[LoopOption, ...] = (
    LoopOption("luna_high_short", LOOP_DRIVER_LUNA_HIGH_SHORT, max_steps=10, est_cost_usd=0.016),
    LoopOption("luna_high", LOOP_DRIVER_LUNA_HIGH, max_steps=20, est_cost_usd=0.045),
    LoopOption("terra_high", LOOP_DRIVER_TERRA_HIGH, max_steps=16, est_cost_usd=0.180),
)
# Effort ladder for the FIRST member, highest effort first (E7: max beats low by 3-4 peer points in every family).
EFFORT_LADDER: tuple[MemberOption, ...] = (
    MemberOption("haiku_max", TIER_HAIKU_MAX_FORECASTER, effort_rank=3, est_cost_usd=0.012),
    MemberOption("haiku_xhigh", TIER_HAIKU_XHIGH_FORECASTER, effort_rank=2, est_cost_usd=0.007),
    MemberOption("luna_high", TIER_LUNA_HIGH_FORECASTER, effort_rank=1, est_cost_usd=0.005),
)
# Extra samples, cycled cross-vendor at max effort (E7: 3-5 samples ~ +1 point; most of the gain by 5).
SAMPLE_CYCLE: tuple[MemberOption, ...] = (
    MemberOption("luna_max", TIER_LUNA_MAX_FORECASTER, effort_rank=3, est_cost_usd=0.019),
    MemberOption("haiku_max", TIER_HAIKU_MAX_FORECASTER, effort_rank=3, est_cost_usd=0.012),
)
MAX_MEMBERS: int = 5
# Markets ranker+author ~$0.008, AskNews summary, parser and repairs; per tier (03a 2.2 shape).
_MARKETS_USD = 0.008
_PARSER_USD = 0.006


@dataclass(frozen=True)
class TierBudget:
    tier: Tier
    budget_usd: float
    overhead_usd: float
    providers: frozenset[str]
    summarizer_llm: GeneralLlm | None
    asknews_raw_char_cap: int | None
    min_loop: str | None = None  # the cheapest loop this tier may run (None: any)


@dataclass(frozen=True)
class Composition:
    """What ``compose_profile`` bought, in priority order, with the running cost."""

    loop: LoopOption | None
    members: tuple[MemberOption, ...]
    est_cost_usd: float
    priority_log: tuple[str, ...] = field(default_factory=tuple)


def compose(budget: TierBudget, *, loops: tuple[LoopOption, ...] = LOOP_LADDER) -> Composition:
    """Research first, then effort, then samples (E7 "Where to spend"; 14 "Critical defect").

    1. research: the richest loop whose cost still leaves the cheapest first-member option;
    2. effort: the highest-effort first member that fits what is left;
    3. samples: cross-vendor max-effort members while they fit, up to MAX_MEMBERS.
    """
    remaining = budget.budget_usd - budget.overhead_usd
    log: list[str] = []
    cheapest_member = min(m.est_cost_usd for m in EFFORT_LADDER)
    loop: LoopOption | None = None
    for option in reversed(loops):  # richest first
        if option.est_cost_usd + cheapest_member <= remaining + 1e-12:
            loop = option
            break
    if loop is None:
        loop = loops[0]  # never drop the loop above FLOOR: the cheapest one is the minimum, budget or not
        log.append("research:min_forced")
    remaining -= loop.est_cost_usd
    log.append(f"research:{loop.name}")
    members: list[MemberOption] = []
    first = next((m for m in EFFORT_LADDER if m.est_cost_usd <= remaining + 1e-12), EFFORT_LADDER[-1])
    members.append(first)
    remaining -= first.est_cost_usd
    log.append(f"effort:{first.name}")
    i = 0
    misses = 0
    while len(members) < MAX_MEMBERS and misses < len(SAMPLE_CYCLE):
        option = SAMPLE_CYCLE[i % len(SAMPLE_CYCLE)]
        i += 1
        if option.est_cost_usd <= remaining + 1e-12:
            members.append(option)
            remaining -= option.est_cost_usd
            log.append(f"sample:{option.name}")
            misses = 0
        else:
            misses += 1
    cost = budget.overhead_usd + loop.est_cost_usd + sum(m.est_cost_usd for m in members)
    return Composition(loop=loop, members=tuple(members), est_cost_usd=round(cost, 4), priority_log=tuple(log))


# ------------------------------------------------------------------------------------------- profiles


@dataclass(frozen=True)
class TierProfile:
    tier: Tier
    forecaster_llms: tuple[GeneralLlm, ...]
    fallback_llm: GeneralLlm | None
    research: ResearchPlan
    est_cost_usd: float = 0.0
    composition: Composition | None = None


_FREE_DATA = frozenset(
    {
        PROVIDER_FINANCIAL_DATA,
        PROVIDER_TS_ANCHOR,
        PROVIDER_RESOLUTION_SOURCE,
        PROVIDER_WEATHER,
        PROVIDER_TRACKER,
        PROVIDER_CONGRESS,
        PROVIDER_FEDERAL_REGISTER,
    }
)

TIER_BUDGETS: dict[Tier, TierBudget] = {
    Tier.FULL: TierBudget(
        Tier.FULL,
        budget_usd=0.30,
        overhead_usd=_MARKETS_USD + 0.010 + _PARSER_USD,  # terra AskNews summary
        providers=_FREE_DATA | {PROVIDER_PREDICTION_MARKET},
        summarizer_llm=SUMMARIZER_LLM,
        asknews_raw_char_cap=None,
    ),
    Tier.LEAN: TierBudget(
        Tier.LEAN,
        budget_usd=0.11,
        overhead_usd=_MARKETS_USD + 0.002 + _PARSER_USD,  # luna AskNews summary
        providers=_FREE_DATA | {PROVIDER_PREDICTION_MARKET},
        summarizer_llm=TIER_LUNA_SUMMARIZER,
        asknews_raw_char_cap=None,
    ),
    Tier.MINIMAL: TierBudget(
        Tier.MINIMAL,
        budget_usd=0.032,
        overhead_usd=_PARSER_USD,
        providers=_FREE_DATA,
        summarizer_llm=None,
        asknews_raw_char_cap=MINIMAL_ASKNEWS_CHARS,
    ),
}

# QUANT_ONLY and FLOOR keep their 03a priors; FLOOR is one luna call and never runs the loop (decision 5).
_FIXED_COST_USD: dict[Tier, float] = {Tier.QUANT_ONLY: 0.001, Tier.FLOOR: 0.003}


def _loop_override(tier: Tier) -> GapFillDriverConfig | None:
    raw = os.getenv(TIER_LOOP_DRIVER_OVERRIDE_ENV, "").strip()
    for part in raw.split(","):
        name, _, driver = part.partition("=")
        if name.strip().upper() == tier.value and driver.strip() in LOOP_DRIVERS_BY_NAME:
            return LOOP_DRIVERS_BY_NAME[driver.strip()]
    return None


def _swap_llm(llm: GeneralLlm, unserved: frozenset[str], substitutes: dict[str, GeneralLlm]) -> GeneralLlm:
    slug = llm.model.removeprefix("openrouter/")
    if slug in unserved:
        return substitutes.get(slug, TIER_LUNA_MAX_FORECASTER)
    return llm


def _swap_driver(driver: GapFillDriverConfig, unserved: frozenset[str]) -> GapFillDriverConfig:
    if driver.model in unserved:
        fallback = PROBE_FALLBACK_MODEL.get(driver.model, LOOP_DRIVER_LUNA_HIGH.model)
        return driver._replace(model=fallback, effort="high")
    return driver


def _llm_profile(budget: TierBudget, unserved: frozenset[str]) -> TierProfile:
    comp = compose(budget)
    assert comp.loop is not None
    substitutes = {
        TIER_HAIKU_MAX_FORECASTER.model.removeprefix("openrouter/"): TIER_LUNA_MAX_FORECASTER,
    }
    members = tuple(_swap_llm(m.llm, unserved, substitutes) for m in comp.members)
    driver = _loop_override(budget.tier) or comp.loop.driver
    driver = _swap_driver(driver, unserved)
    fallback = None
    if len(members) == 1:
        # The lone-member tier's cross-call fallback (03a 4.2(6)): the other vendor at max effort.
        fallback = TIER_LUNA_MAX_FORECASTER if "anthropic/" in members[0].model else TIER_HAIKU_MAX_FORECASTER
        fallback = _swap_llm(fallback, unserved, {})
        if fallback.model == members[0].model:
            fallback = TIER_LUNA_HIGH_FORECASTER
    research = ResearchPlan(
        tier=budget.tier.value,
        providers=budget.providers,
        summarizer_llm=budget.summarizer_llm,
        asknews_raw_char_cap=budget.asknews_raw_char_cap,
        gap_fill=True,
        loop_driver=driver,
        loop_max_steps=comp.loop.max_steps,
        loop_max_output_tokens=LOOP_MAX_OUTPUT_TOKENS,
    )
    return TierProfile(
        tier=budget.tier,
        forecaster_llms=members,
        fallback_llm=fallback,
        research=research,
        est_cost_usd=comp.est_cost_usd,
        composition=comp,
    )


def build_tier_profiles(unserved_models: Iterable[str] = ()) -> dict[Tier, TierProfile]:
    """All five profiles; ``unserved_models`` (bare vendor slugs the startup probe found unserved) are swapped out."""
    unserved = frozenset(m.removeprefix("openrouter/") for m in unserved_models)
    profiles = {tier: _llm_profile(TIER_BUDGETS[tier], unserved) for tier in LLM_TIERS_RICHEST_FIRST}
    profiles[Tier.QUANT_ONLY] = TierProfile(
        tier=Tier.QUANT_ONLY,
        forecaster_llms=(),
        fallback_llm=None,
        research=ResearchPlan(tier=Tier.QUANT_ONLY.value, providers=frozenset()),
        est_cost_usd=_FIXED_COST_USD[Tier.QUANT_ONLY],
    )
    profiles[Tier.FLOOR] = TierProfile(
        tier=Tier.FLOOR,
        forecaster_llms=(FLOOR_LUNA_FORECASTER,),
        fallback_llm=None,
        research=ResearchPlan(
            tier=Tier.FLOOR.value,
            providers=frozenset({PROVIDER_RESOLUTION_SOURCE}),
            summarizer_llm=None,
            asknews_raw_char_cap=FLOOR_ASKNEWS_CHARS,
            fast_path=True,
        ),
        est_cost_usd=_FIXED_COST_USD[Tier.FLOOR],
    )
    return profiles


TIER_PROFILES: dict[Tier, TierProfile] = build_tier_profiles()


def rebuild_tier_profiles(unserved_models: Iterable[str]) -> dict[Tier, TierProfile]:
    """Swap unserved models out of every tier, in place (the governor reads TIER_PROFILES at issue time)."""
    TIER_PROFILES.clear()
    TIER_PROFILES.update(build_tier_profiles(unserved_models))
    return TIER_PROFILES


def safe_mode_research(research: ResearchPlan) -> ResearchPlan:
    """Safe mode (a question's 3rd/4th attempt after two failures) keeps MINIMAL's members but drops the loop and the
    slow providers: the retry trades research depth for the fewest moving parts. This is a retry mode, not a tier;
    the tiers themselves all keep the loop (pinned in tests/test_edges1_tiers.py)."""
    return replace(research, gap_fill=False, loop_driver=None, loop_max_steps=None, fast_path=True)


def tier_models(profiles: dict[Tier, TierProfile] | None = None) -> list[str]:
    """Every bare vendor slug the tiers can call (members, fallbacks, loop drivers): what the startup probe checks."""
    profiles = profiles if profiles is not None else TIER_PROFILES
    seen: dict[str, None] = {}
    for profile in profiles.values():
        for llm in (*profile.forecaster_llms, profile.fallback_llm):
            if llm is not None:
                seen[llm.model.removeprefix("openrouter/")] = None
        if profile.research.loop_driver is not None:
            seen[profile.research.loop_driver.model.removeprefix("openrouter/")] = None
    return list(seen)


def est_cost_usd(tier: Tier, qtype: str) -> float:
    base = TIER_PROFILES[tier].est_cost_usd if tier in TIER_PROFILES else _FIXED_COST_USD.get(tier, 0.0)
    return base * _QTYPE_COST_FACTOR.get(qtype, 1.1)


__all__ = [
    "EFFORT_LADDER",
    "LLM_TIERS_RICHEST_FIRST",
    "LOOP_LADDER",
    "SAMPLE_CYCLE",
    "TIER_BUDGETS",
    "TIER_PROFILES",
    "Composition",
    "LoopOption",
    "MemberOption",
    "Tier",
    "TierBudget",
    "TierProfile",
    "build_tier_profiles",
    "compose",
    "est_cost_usd",
    "rebuild_tier_profiles",
    "safe_mode_research",
    "tier_models",
]
