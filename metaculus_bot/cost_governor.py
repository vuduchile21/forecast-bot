"""M4 cost governor: pace the season's credits per question instead of thresholding them (03a section 3).

    spendable  = remaining_usd - floor_reserve - m3_reserve - safety_margin - committed_this_run
    allowance  = spendable / max(1, expected_remaining_llm_questions - issued_this_run)
    tier       = richest tier whose estimated cost fits the allowance (step up needs 1.15x headroom)

``remaining_usd`` is read LIVE from OpenRouter's ``GET /api/v1/key`` (``limit_remaining``) once per
run (chair decision 2: no spend log in the repo). An uncapped key (``limit`` null) falls back to
``GOV_SEASON_BUDGET_USD - usage``. A failed read never blocks the run: the governor pro-rates the
season budget by the calendar and caps the tier at LEAN until a real reading arrives.

Remaining questions come from the season calendar (``GOV_SEASON_END``, ``GOV_QUESTIONS_PER_DAY``)
and the number of open, unforecast questions this run actually sees, whichever is larger.

Reserved lines that richer tiers never touch:
- ``floor_reserve``: enough for the FLOOR forecast on every remaining question, plus a base.
- ``m3_reserve``: M3's LLM pass (03c C7), exempt from downgrade until the hard stop.
- ``safety_margin``: OpenRouter's settled usage trails in-run spend (~40%).

Mid-run credit exhaustion (a 402 / "key limit exceeded" from any LLM call) sets a run-global latch;
every later plan is FLOOR, whose own failure falls through to the deterministic prior. Nothing here
ever skips a question.
"""

from __future__ import annotations

import logging
import os
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

import httpx
from forecasting_tools import GeneralLlm, MetaculusQuestion, MultipleChoiceQuestion, NumericQuestion
from forecasting_tools.data_models.questions import DateQuestion, DiscreteQuestion

from metaculus_bot.constants import (
    GOV_BALANCE_TIMEOUT_S,
    GOV_DEFAULT_QUESTIONS_PER_DAY,
    GOV_DEFAULT_SEASON_BUDGET_USD,
    GOV_FLOOR_RESERVE_BASE_USD,
    GOV_FLOOR_RESERVE_PER_Q_USD,
    GOV_M3_RESERVE_PER_Q_USD,
    GOV_QUANT_SHARE_ENV,
    GOV_QUESTIONS_PER_DAY_ENV,
    GOV_SAFETY_MARGIN_USD,
    GOV_SEASON_BUDGET_ENV,
    GOV_SEASON_END_ENV,
    GOV_STEP_UP_HYSTERESIS,
    OAI_ANTH_OPENROUTER_KEY_ENV,
    OPENROUTER_KEY_URL,
    SEASON_MAX_SPEND_ENV,
    TOURNAMENT_END_DATE,
    TOURNAMENT_ID,
)
from metaculus_bot.research.tier_plan import ResearchPlan
from metaculus_bot.season_check import SEASON_OK, SEASON_PASSED, parse_end, season_end_status
from metaculus_bot.tier_profiles import (
    LLM_TIERS_RICHEST_FIRST,
    TIER_PROFILES,
    Tier,
    est_cost_usd,
    safe_mode_research,
)

logger = logging.getLogger(__name__)

# The legacy alias nostream's credit telemetry reads; tried when the documented endpoint fails.
OPENROUTER_LEGACY_KEY_URL = "https://openrouter.ai/api/v1/auth/key"

BalanceFetcher = Callable[[str, float], Mapping[str, Any]]


def question_qtype(question: MetaculusQuestion) -> str:
    """The governor's question-type label, from the forecasting-tools class name."""
    if isinstance(question, MultipleChoiceQuestion):
        return "multiple_choice"
    if isinstance(question, DateQuestion):
        return "date"
    if isinstance(question, DiscreteQuestion):
        return "discrete"
    if isinstance(question, NumericQuestion):
        return "numeric"
    return "binary"


def default_balance_fetcher(api_key: str, timeout_s: float) -> Mapping[str, Any]:
    """``GET /api/v1/key`` (documented), then the ``/auth/key`` alias. Returns the ``data`` object."""
    last_exc: Exception | None = None
    for url in (OPENROUTER_KEY_URL, OPENROUTER_LEGACY_KEY_URL):
        try:
            response = httpx.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout_s)
            response.raise_for_status()
            payload = response.json()
            return payload.get("data", payload)
        except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: the balance read never blocks a run
            last_exc = exc
    assert last_exc is not None
    raise last_exc


@dataclass(frozen=True)
class BalanceReading:
    ok: bool
    limit: float | None = None
    limit_remaining: float | None = None
    usage: float | None = None
    read_at: datetime | None = None
    error: str | None = None


@dataclass(frozen=True)
class GovernorConfig:
    season_end: date
    season_budget_usd: float = GOV_DEFAULT_SEASON_BUDGET_USD
    questions_per_day: float = GOV_DEFAULT_QUESTIONS_PER_DAY
    quant_share: float = 0.0
    floor_reserve_per_q_usd: float = GOV_FLOOR_RESERVE_PER_Q_USD
    floor_reserve_base_usd: float = GOV_FLOOR_RESERVE_BASE_USD
    m3_reserve_per_q_usd: float = GOV_M3_RESERVE_PER_Q_USD
    safety_margin_usd: float = GOV_SAFETY_MARGIN_USD
    step_up_hysteresis: float = GOV_STEP_UP_HYSTERESIS
    # Season length used to pro-rate the budget when no balance could be read, and the full season the
    # governor paces over while the configured season end is stale (chair decisions 14 and 16).
    season_days: float = 120.0
    type_weight: Mapping[str, float] = field(default_factory=dict)
    # season_check status of the configured (slug, end date) at startup: ok / missing / mismatch / passed.
    season_status: str = SEASON_OK
    # QA5 N-13: the hard season ceiling in the key's own usage dollars (SEASON_MAX_SPEND). None = unset: the key's
    # limit alone caps a capped key, and GOV_SEASON_BUDGET_USD - usage an uncapped one (the pre-N-13 rule).
    season_max_spend_usd: float | None = None

    @classmethod
    def from_env(cls) -> GovernorConfig:
        end_raw = os.getenv(GOV_SEASON_END_ENV) or TOURNAMENT_END_DATE
        status = season_end_status(TOURNAMENT_ID, end_raw)
        end = parse_end(end_raw)
        return cls(
            # A missing or unparseable end date reads as long past, so it is stale on the clock as well.
            season_end=end if end is not None else date.min,
            season_status=status,
            season_budget_usd=_env_float(GOV_SEASON_BUDGET_ENV, GOV_DEFAULT_SEASON_BUDGET_USD),
            season_max_spend_usd=_env_opt_float(SEASON_MAX_SPEND_ENV),
            questions_per_day=_env_float(GOV_QUESTIONS_PER_DAY_ENV, GOV_DEFAULT_QUESTIONS_PER_DAY),
            quant_share=min(0.95, max(0.0, _env_float(GOV_QUANT_SHARE_ENV, 0.0))),
        )


def _env_opt_float(name: str) -> float | None:
    """A set, numeric env var, else None. A value that is set but not a number fails closed at 0 (nothing to spend)."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        logger.error("GOV_CONFIG: %s=%r is not a number; treating the ceiling as 0 (no paid call)", name, raw)
        return 0.0


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("GOV_CONFIG: %s=%r is not a number; using %s", name, raw, default)
        return default


@dataclass(frozen=True)
class TierPlan:
    """One question's plan: the tier, the LLMs it may call, the research it may run."""

    tier: Tier
    forecaster_llms: tuple[GeneralLlm, ...]
    fallback_llm: GeneralLlm | None
    research: ResearchPlan
    est_cost_usd: float
    allowance_usd: float
    reason: str
    m3_llm_allowed: bool


class CostGovernor:
    def __init__(
        self,
        config: GovernorConfig,
        *,
        api_key: str | None = None,
        fetcher: BalanceFetcher | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.config = config
        self._api_key = api_key
        self._fetcher = fetcher or default_balance_fetcher
        self._clock = clock or (lambda: datetime.now(UTC))
        self.reading: BalanceReading = BalanceReading(ok=False, error="not_read")
        self.exhausted: bool = False
        self.known_open_questions: int = 0
        self._committed_usd: float = 0.0
        self._issued: int = 0
        self._last_tier_by_qtype: dict[str, Tier] = {}
        self.tier_counts: Counter[str] = Counter()
        self.spend_by_qid: dict[int, float] = {}
        self.floor_used: int = 0
        self.actual_since_read_usd: float = 0.0  # QA5 N-13: billed usage the transport saw since the balance read

    @classmethod
    def from_env(cls, **kwargs: Any) -> CostGovernor:
        return cls(GovernorConfig.from_env(), api_key=os.getenv(OAI_ANTH_OPENROUTER_KEY_ENV), **kwargs)

    # -- balance ----------------------------------------------------------------------------

    def refresh_balance(self) -> BalanceReading:
        """One live read; resets the in-run commitments it now accounts for. Never raises."""
        now = self._clock()
        if not self._api_key:
            self.reading = BalanceReading(ok=False, read_at=now, error="no_key")
        else:
            try:
                data = self._fetcher(self._api_key, GOV_BALANCE_TIMEOUT_S)
                self.reading = BalanceReading(
                    ok=True,
                    limit=_opt_float(data.get("limit")),
                    limit_remaining=_opt_float(data.get("limit_remaining")),
                    usage=_opt_float(data.get("usage")),
                    read_at=now,
                )
            except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: a failed read degrades, never blocks
                self.reading = BalanceReading(ok=False, read_at=now, error=type(exc).__name__)
        self._committed_usd = 0.0
        self.actual_since_read_usd = 0.0
        if self.season_end_stale:
            logger.error(
                "GOV_STALE_SEASON_END: status=%s; pacing over a full %d-day season and capping the tier at LEAN",
                self.season_status,
                int(self.config.season_days),
            )
        logger.info(
            "GOV_BALANCE: ok=%s limit=%s remaining=%s usage=%s error=%s",
            str(self.reading.ok).lower(),
            _fmt_usd(self.reading.limit),
            _fmt_usd(self.reading.limit_remaining),
            _fmt_usd(self.reading.usage),
            self.reading.error or "none",
        )
        return self.reading

    def remaining_usd(self) -> float:
        """Credits left for the season, before reserves and in-run commitments.

        QA5 N-13: a hard ceiling, min(the key's own remaining, SEASON_MAX_SPEND - spent), where spent is the key's
        usage at the balance read plus the billed usage the transport has seen since. Both legs drop by the in-run
        billed usage, so the ceiling holds within the run too.
        """
        r = self.reading
        actual = self.actual_since_read_usd
        legs: list[float] = []
        if r.ok and r.limit_remaining is not None:
            legs.append(r.limit_remaining - actual)
        elif r.ok and r.limit is not None and r.usage is not None:
            # QA1-19: a capped key without limit_remaining: the key's own cap.
            legs.append(r.limit - r.usage - actual)
        cap = self.config.season_max_spend_usd
        if r.ok and r.usage is not None and (cap is not None or not legs):
            legs.append((cap if cap is not None else self.config.season_budget_usd) - r.usage - actual)
        if legs:
            return max(0.0, min(legs))
        # No reading: pro-rate the season budget by the calendar (conservative; tier capped at LEAN).
        share = min(1.0, self._pacing_days() / max(1.0, self.config.season_days))
        budget = self.config.season_budget_usd if cap is None else min(self.config.season_budget_usd, cap)
        return max(0.0, budget * share - actual)

    def record_actual_usage(self, usd: float) -> None:
        """QA5 N-13: billed usage off one model response (the shared transport calls this)."""
        self.actual_since_read_usd += max(0.0, usd)

    def season_cap_reached(self) -> bool:
        """The hard ceiling: nothing at all is left under min(key remaining, SEASON_MAX_SPEND - spent)."""
        return self.remaining_usd() <= 0.0

    @property
    def balance_known(self) -> bool:
        r = self.reading
        return r.ok and (r.limit_remaining is not None or r.usage is not None)

    # -- pacing ----------------------------------------------------------------------------

    def _days_left(self) -> float:
        end = datetime.combine(self.config.season_end, time(23, 59, 59), tzinfo=UTC)
        return max(0.0, (end - self._clock()).total_seconds() / 86400.0)

    @property
    def season_end_passed(self) -> bool:
        """GOV_SEASON_END is behind the clock: a stale config (e.g. the fall date left in for spring)."""
        return self._days_left() <= 0.0

    @property
    def season_status(self) -> str:
        """ok / missing / mismatch / passed (season_check); the clock can turn ok into passed mid-season."""
        if self.config.season_status != SEASON_OK:
            return self.config.season_status
        return SEASON_PASSED if self.season_end_passed else SEASON_OK

    @property
    def season_end_stale(self) -> bool:
        """Chair decisions 14/16 (QA1-03, QA3-M2): a season end that is missing, already past or does not
        match the slug is a misconfiguration, never "the season is over, spend it all"."""
        return self.season_status != SEASON_OK

    def _pacing_days(self) -> float:
        # Stale: pace as if a whole season (120 days) lies ahead instead of dividing the balance over the
        # questions open right now, and cap the tier at LEAN (choose_tier) until the date is fixed.
        return self.config.season_days if self.season_end_stale else self._days_left()

    def expected_remaining_questions(self) -> float:
        calendar = self._pacing_days() * self.config.questions_per_day
        return max(float(self.known_open_questions), calendar)

    def expected_remaining_llm_questions(self) -> float:
        n = self.expected_remaining_questions() * (1.0 - self.config.quant_share)
        return max(1.0, n - self._issued)

    def reserved_usd(self) -> float:
        n = max(0.0, self.expected_remaining_questions() - self._issued)
        per_q = self.config.floor_reserve_per_q_usd + self.config.m3_reserve_per_q_usd
        return n * per_q + self.config.floor_reserve_base_usd

    def spendable_usd(self) -> float:
        return self.remaining_usd() - self.reserved_usd() - self.config.safety_margin_usd - self._committed_usd

    def allowance(self) -> float:
        return self.spendable_usd() / self.expected_remaining_llm_questions()

    def allow_m3(self) -> bool:
        """M3's reserved line: on until the hard stop (latch, or the floor base is all that is left)."""
        if self.exhausted:
            return False
        return self.remaining_usd() - self._committed_usd > self.config.floor_reserve_base_usd

    # -- selection --------------------------------------------------------------------------

    def choose_tier(
        self, qtype: str, *, quant_route: str | None = None, safe_mode: bool = False
    ) -> tuple[Tier, float, str]:
        """Pure given the governor's state: the tier, the allowance it was judged against, and why."""
        allowance = self.allowance()
        if self.exhausted:
            return Tier.FLOOR, allowance, "credit_exhausted"
        if quant_route == "replace":
            return Tier.QUANT_ONLY, allowance, "quant_override"
        weight = self.config.type_weight.get(qtype, 1.0)
        candidates: tuple[Tier, ...] = (Tier.MINIMAL,) if safe_mode else LLM_TIERS_RICHEST_FIRST
        if (not self.balance_known or self.season_end_stale) and Tier.FULL in candidates:
            candidates = tuple(t for t in candidates if t is not Tier.FULL)
        last = self._last_tier_by_qtype.get(qtype)
        for tier in candidates:
            cost = est_cost_usd(tier, qtype)
            needed = cost
            if last is not None and _rank(tier) < _rank(last):
                needed = cost * self.config.step_up_hysteresis  # stepping up: demand headroom
            if allowance * weight >= needed:
                reason = (
                    "safe_mode"
                    if safe_mode
                    else "balance_unknown"
                    if not self.balance_known
                    else "season_end_stale"
                    if self.season_end_stale
                    else "fits"
                )
                return tier, allowance, reason
        return Tier.FLOOR, allowance, "allowance_below_minimal"

    def plan_for(
        self,
        question: MetaculusQuestion,
        *,
        quant_route: str | None = None,
        safe_mode: bool = False,
    ) -> TierPlan:
        qtype = question_qtype(question)
        tier, allowance, reason = self.choose_tier(qtype, quant_route=quant_route, safe_mode=safe_mode)
        return self._issue(tier, qtype, allowance, reason)

    def floor_plan(self, question: MetaculusQuestion, reason: str) -> TierPlan:
        """The FLOOR plan, issued outside normal selection (time-exhausted or all members failed)."""
        return self._issue(Tier.FLOOR, question_qtype(question), self.allowance(), reason)

    def _issue(self, tier: Tier, qtype: str, allowance: float, reason: str) -> TierPlan:
        profile = TIER_PROFILES[tier]
        cost = est_cost_usd(tier, qtype)
        self._committed_usd += cost
        self._issued += 1
        if tier in LLM_TIERS_RICHEST_FIRST:
            self._last_tier_by_qtype[qtype] = tier
        self.tier_counts[tier.value] += 1
        if tier is Tier.FLOOR:
            self.floor_used += 1
        return TierPlan(
            tier=tier,
            forecaster_llms=profile.forecaster_llms,
            fallback_llm=profile.fallback_llm,
            research=safe_mode_research(profile.research) if reason == "safe_mode" else profile.research,
            est_cost_usd=cost,
            allowance_usd=allowance,
            reason=reason,
            m3_llm_allowed=self.allow_m3(),
        )

    def commit_extra(self, usd: float) -> None:
        """Book spend outside the tier plan (a shadow arm) so the rest of the run is paced with it."""
        self._committed_usd += max(0.0, usd)

    # -- feedback ---------------------------------------------------------------------------

    def record_spend(self, qid: int, usd: float) -> None:
        self.spend_by_qid[qid] = self.spend_by_qid.get(qid, 0.0) + usd

    def on_credit_exhausted(self, reason: str = "credit_failure") -> None:
        if not self.exhausted:
            logger.error("GOV_CREDIT_EXHAUSTED: reason=%s; every later question this run uses the FLOOR tier", reason)
        self.exhausted = True

    def summary_line(self) -> str:
        tiers = ",".join(f"{k}={v}" for k, v in sorted(self.tier_counts.items())) or "none"
        return (
            f"GOV_SUMMARY: tiers={tiers} floor_used={self.floor_used} exhausted={str(self.exhausted).lower()} "
            f"remaining={_fmt_usd(self.remaining_usd())} allowance={self.allowance():.4f} "
            f"expected_llm_questions={self.expected_remaining_llm_questions():.0f}"
        )


def static_plan(tier: Tier, reason: str) -> TierPlan:
    """A plan for a tier without a governor (safe mode in tests, a local run with the governor off)."""
    profile = TIER_PROFILES[tier]
    return TierPlan(
        tier=tier,
        forecaster_llms=profile.forecaster_llms,
        fallback_llm=profile.fallback_llm,
        research=safe_mode_research(profile.research) if reason == "safe_mode" else profile.research,
        est_cost_usd=est_cost_usd(tier, "binary"),
        allowance_usd=float("nan"),
        reason=reason,
        m3_llm_allowed=True,
    )


def format_tier_marker(qid: int | None, plan: TierPlan) -> str:
    """``TIER:`` marker. Carries cost and tier only, never a forecast value (chair decision 3)."""
    return (
        f"TIER: question={qid} tier={plan.tier.value} est={plan.est_cost_usd:.4f} "
        f"allowance={plan.allowance_usd:.4f} reason={plan.reason}"
    )


def _rank(tier: Tier) -> int:
    order = (Tier.FULL, Tier.LEAN, Tier.MINIMAL, Tier.QUANT_ONLY, Tier.FLOOR)
    return order.index(tier)


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt_usd(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


# -- the run's governor, for hooks that have no handle on the bot (credit exhaustion) --------------

_ACTIVE: list[CostGovernor] = []


def set_active_governor(governor: CostGovernor | None) -> None:
    _ACTIVE.clear()
    if governor is not None:
        _ACTIVE.append(governor)


def active_governor() -> CostGovernor | None:
    return _ACTIVE[0] if _ACTIVE else None


def credit_latch_active() -> bool:
    """The active governor's credit latch (False without one); the agentic transport's probe."""
    governor = active_governor()
    return governor is not None and governor.exhausted


def notify_credit_exhausted(reason: str = "credit_failure") -> None:
    """Called from the LLM layer on a 402 / key-limit failure; a no-op without an active governor."""
    governor = active_governor()
    if governor is not None:
        governor.on_credit_exhausted(reason)


def season_end_after(days: float, now: datetime) -> date:
    """Helper for tests and the simulator: the season-end date ``days`` after ``now``."""
    return (now + timedelta(days=days)).date()
