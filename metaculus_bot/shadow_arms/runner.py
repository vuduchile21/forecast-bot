"""Runs the enabled shadow arms beside the production forecast, in the background, and saves what they compute.

Called from the forecaster once a question's members have produced their forecasts and before the post is
routed (``TemplateForecaster._schedule_shadow_arms``). It only READS the member values: it copies them into plain
JSON, schedules one background task per sampled arm, and returns at once, so an arm can neither delay nor change
the post. The run drains the tasks at its end (``drain_active``, called from the CLI's forecast wrapper), bounded
by the run deadline; an arm still running then is cancelled and saves nothing.

Gates, in order, each logged as a reason code (``SHADOW_ARM: ... status=skipped reason=...``): the arm handles this
question type; the deterministic sample says yes; the governor's credit latch is not set; the question's tier is an
LLM tier (never FLOOR / QUANT_ONLY); the per-question allowance still covers the production tier plus the arm; the
arm's season budget (private ledger) covers its estimate. A started arm commits its estimate to the governor, so
later questions in the run are paced with it.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from forecasting_tools import GeneralLlm, MetaculusQuestion

from metaculus_bot.shadow_arms.core import (
    ARM_QTYPES,
    ArmConfig,
    SpendLedger,
    arms_from_env,
    logpool_mc,
    mean_forecast,
    now_iso,
    question_kind,
    question_meta,
    sampled,
    save_arm_record,
    serialize_value,
    shadow_root,
)
from metaculus_bot.shadow_arms.critic import CriticFn, make_search_critic, run_critic_arm

logger = logging.getLogger(__name__)

Predictor = Callable[[MetaculusQuestion, str, GeneralLlm], Awaitable[Any]]
SHADOW_DRAIN_TIMEOUT_S = 600.0
SHADOW_ARM_TIMEOUT_S = 420.0
_LLM_TIERS = frozenset({"FULL", "LEAN", "MINIMAL"})


def _arm_rosters() -> dict[str, tuple[GeneralLlm, ...]]:
    from metaculus_bot.llm_configs import (  # noqa: PLC0415  # lazy: the rosters build GeneralLlm slots
        SHADOW_CURRENT_MIX_FORECASTERS,
        SHADOW_UPSTREAM_PARITY_FORECASTERS,
    )

    return {"current_mix": SHADOW_CURRENT_MIX_FORECASTERS, "upstream_parity": SHADOW_UPSTREAM_PARITY_FORECASTERS}


@dataclass(frozen=True)
class _Job:
    """One arm on one question: what the arm may read (copies, never the post's own objects)."""

    arm: ArmConfig
    question: MetaculusQuestion
    kind: str
    research: str
    members: list[dict[str, Any]]
    rationales: list[str]
    member_llms: list[GeneralLlm]


class ShadowArmRunner:
    def __init__(
        self,
        arms: Sequence[ArmConfig],
        *,
        predictor: Predictor,
        governor: Any | None = None,
        root: Path | None = None,
        critic_factory: Callable[[], CriticFn] = make_search_critic,
        rosters: dict[str, tuple[GeneralLlm, ...]] | None = None,
    ) -> None:
        self.arms = list(arms)
        self._predictor = predictor
        self._governor = governor
        self._root = root if root is not None else shadow_root()
        self._critic_factory = critic_factory
        self._rosters = rosters
        self.ledger = SpendLedger(self._root)
        self._tasks: list[asyncio.Task[None]] = []
        self.saved: list[tuple[str, int]] = []

    @classmethod
    def from_env(cls, *, predictor: Predictor, governor: Any | None) -> ShadowArmRunner | None:
        arms = [a for a in arms_from_env() if a.rate > 0.0]
        if not arms:
            return None
        return cls(arms, predictor=predictor, governor=governor)

    # ---------------------------------------------------------------------------------------- scheduling

    def _skip_reason(
        self, arm: ArmConfig, kind: str | None, post_id: int | None, *, tier: str | None, est: float
    ) -> str | None:
        if kind is None or kind not in ARM_QTYPES[arm.name]:
            return "qtype"
        if not sampled(arm.name, post_id, arm.rate):
            return "not_sampled"
        if arm.est_cost_usd <= 0.0:
            return None
        gov = self._governor
        if gov is not None and getattr(gov, "exhausted", False):
            return "credit_exhausted"
        if tier is not None and tier not in _LLM_TIERS:
            return "tier"
        if gov is not None and gov.allowance() < est + arm.est_cost_usd:
            return "allowance"
        if not self.ledger.can_spend(arm):
            return "budget"
        return None

    def schedule(
        self,
        question: MetaculusQuestion,
        research: str,
        predictions: Sequence[Any],
        member_llms: Sequence[GeneralLlm],
        *,
        tier: str | None = None,
        tier_est_usd: float = 0.0,
    ) -> int:
        """Copy the members' values and start each sampled arm in the background. Never raises; never awaits."""
        kind = question_kind(question)
        qid, post_id = getattr(question, "id_of_question", None), getattr(question, "id_of_post", None)
        try:
            members = [serialize_value(kind, p.prediction_value) for p in predictions] if kind else []
            rationales = [str(getattr(p, "reasoning", ""))[-4000:] for p in predictions]
        except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: a shadow arm never touches the post
            logger.warning(
                "SHADOW_ARM: question=%s post=%s arm=all status=failed reason=%s", qid, post_id, type(exc).__name__
            )
            return 0
        started = 0
        for arm in self.arms:
            reason = self._skip_reason(arm, kind, post_id, tier=tier, est=tier_est_usd)
            if reason is None and not members:
                reason = "no_members"
            if reason is not None:
                if reason != "not_sampled":
                    logger.info(_line(qid, post_id, arm, "skipped", reason=reason))
                continue
            assert kind is not None
            if arm.est_cost_usd > 0.0:
                self.ledger.add(arm)
                if self._governor is not None:
                    self._governor.commit_extra(arm.est_cost_usd)
            logger.info(_line(qid, post_id, arm, "scheduled", reason="sampled"))
            job = _Job(arm, question, kind, research, list(members), list(rationales), list(member_llms))
            task = asyncio.get_running_loop().create_task(self._run(job))
            self._tasks.append(task)
            started += 1
        return started

    # ---------------------------------------------------------------------------------------- execution

    async def _run(self, job: _Job) -> None:
        arm, question = job.arm, job.question
        qid, post_id = getattr(question, "id_of_question", None), getattr(question, "id_of_post", None)
        try:
            async with asyncio.timeout(SHADOW_ARM_TIMEOUT_S):
                forecast, status, detail = await self._compute(job)
        except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: an arm failure is logged by type only
            logger.warning(_line(qid, post_id, arm, "failed", reason=type(exc).__name__))
            return
        if not forecast:
            logger.info(_line(qid, post_id, arm, "skipped", reason=status))
            return
        record = {
            **question_meta(question, job.kind),
            "arm": arm.name,
            "status": status,
            "baseline": mean_forecast(job.kind, job.members),
            "forecast": forecast,
            "n_members": len(job.members),
            "est_cost_usd": arm.est_cost_usd,
            "detail": detail,
            "saved_at": now_iso(),
        }
        path = save_arm_record(arm.name, post_id, record, root=self._root)
        if path is not None and post_id is not None:
            self.saved.append((arm.name, post_id))
        logger.info(_line(qid, post_id, arm, "saved" if path is not None else "unsaved", reason=status))

    async def _compute(self, job: _Job) -> tuple[dict[str, Any], str, dict[str, Any]]:
        arm, question, kind = job.arm, job.question, job.kind
        if arm.name == "mc_logpool":
            return logpool_mc(job.members), "pooled", {}
        if arm.name in ("current_mix", "upstream_parity"):
            roster = (self._rosters or _arm_rosters())[arm.name]
            results = await asyncio.gather(
                *(self._predictor(question, job.research, llm) for llm in roster), return_exceptions=True
            )
            values = [serialize_value(kind, r.prediction_value) for r in results if not isinstance(r, BaseException)]
            if not values:
                return {}, "all_members_failed", {}
            return mean_forecast(kind, values), "ok", {"members_ok": len(values), "members": len(roster)}
        if arm.name == "critic_b":
            critic = self._critic_factory()
            llms = job.member_llms

            async def revise(i: int, text: str) -> dict[str, Any]:
                llm = llms[i % len(llms)]
                return serialize_value(kind, (await self._predictor(question, text, llm)).prediction_value)

            outcome = await run_critic_arm(
                kind,
                question.question_text or "",
                job.research,
                job.members,
                rationales=job.rationales,
                critic=critic,
                revise=revise,
            )
            detail = {
                "rounds": outcome.rounds,
                "disagreement_before": round(outcome.disagreement_before, 4),
                "disagreement_after": round(outcome.disagreement_after, 4),
            }
            return outcome.forecast, outcome.status, detail
        raise AssertionError(f"unhandled arm {arm.name}")

    async def drain(self, timeout_s: float | None = None) -> int:
        """Wait for scheduled arms (bounded); cancel stragglers. Returns how many finished."""
        pending = [t for t in self._tasks if not t.done()]
        if pending:
            budget = _drain_budget(timeout_s)
            _done, still = await asyncio.wait(pending, timeout=budget)
            for task in still:
                task.cancel()
            if still:
                await asyncio.gather(*still, return_exceptions=True)
                logger.warning("SHADOW_ARM_DRAIN: cancelled=%d", len(still))
        finished = sum(1 for t in self._tasks if t.done() and not t.cancelled())
        self._tasks.clear()
        return finished


def _drain_budget(timeout_s: float | None) -> float:
    budget = SHADOW_DRAIN_TIMEOUT_S if timeout_s is None else timeout_s
    raw = os.getenv("RUN_DEADLINE_EPOCH", "").strip()
    try:
        deadline = float(raw) if raw else None
    except ValueError:
        deadline = None
    if deadline is not None:
        budget = min(budget, max(0.0, deadline - time.time() - 60.0))
    return budget


def _line(qid: int | None, post_id: int | None, arm: ArmConfig, status: str, *, reason: str) -> str:
    """The one SHADOW_ARM log shape (allowlisted for the public console): ids, arm, status, reason, estimate."""
    return f"SHADOW_ARM: question={qid} post={post_id} arm={arm.name} status={status} reason={reason} est={arm.est_cost_usd:.4f}"


# -- the run's runner, for the CLI's end-of-run drain -------------------------------------------------------------

_ACTIVE: list[ShadowArmRunner] = []


def set_active_runner(runner: ShadowArmRunner | None) -> None:
    _ACTIVE.clear()
    if runner is not None:
        _ACTIVE.append(runner)


async def drain_active(timeout_s: float | None = None) -> int:
    if not _ACTIVE:
        return 0
    try:
        return await _ACTIVE[0].drain(timeout_s)
    except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: draining never fails a run
        logger.warning("SHADOW_ARM_DRAIN: error=%s", type(exc).__name__)
        return 0
