import asyncio
import logging
import time
from collections import defaultdict
from collections.abc import Callable, Coroutine, Mapping, Sequence
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, Literal, cast, overload, override

from forecasting_tools import (
    BinaryQuestion,
    GeneralLlm,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    PredictedOptionList,
    ReasonedPrediction,
)
from forecasting_tools.ai_models.ai_utils.openai_utils import VisionMessageData
from forecasting_tools.data_models.data_organizer import DataOrganizer, PredictionTypes
from forecasting_tools.data_models.forecast_report import ForecastReport, ResearchWithPredictions
from forecasting_tools.data_models.questions import ConditionalQuestion, DateQuestion
from forecasting_tools.helpers.metaculus_client import MetaculusClient
from forecasting_tools.util.misc import clean_indents

from metaculus_bot.agent_tracing import agent_span, conversation, record_tool_outcome, tool_span
from metaculus_bot.aggregation_pipeline import AggregationPipeline
from metaculus_bot.aggregation_strategies import (
    AggregationStrategy,
)
from metaculus_bot.close_margin import format_close_margin_marker
from metaculus_bot.comment.formatting import (
    build_unified_explanation,
    format_research_summary_with_models,
)
from metaculus_bot.config import load_environment
from metaculus_bot.constants import (
    CONDITIONAL_STACKING_BINARY_PROB_RANGE_THRESHOLD,
    CONDITIONAL_STACKING_MC_MAX_OPTION_THRESHOLD,
    CONDITIONAL_STACKING_NUMERIC_NORMALIZED_THRESHOLD,
    CONTINUATION_MAX_PYTHON_CALLS,
    CONTINUATION_MAX_STEPS,
    DEFAULT_MAX_CONCURRENT_RESEARCH,
    FLOOR_MIN_S,
    FORECAST_SAFE_MODE_ENV,
    FORECASTER_SOFT_DEADLINE,
    M3_CHECKER_ENABLED_ENV,
    M3_TIMEOUT_S,
    MANTIC_FALLBACK_RESERVE_S,
    MIN_FORECASTERS_TO_PUBLISH,
    PER_QUESTION_WALL_CLOCK_DEADLINE,
    PLATFORM_MANTIC,
    PUBLISH_RESERVE_SECONDS,
    PYTHON_OUTPUT_LIMIT,
    PYTHON_TIMEOUT_S,
    QUANT_BLEND_WEIGHT,
    QUANT_BLEND_WEIGHT_CAP,
    QUANT_TIMEOUT_S,
    SHADOW_QUANT_TIMEOUT_S,
    TS_ANCHOR_CHART_ENABLED_ENV,
    env_flag_enabled,
)
from metaculus_bot.cost_governor import CostGovernor, TierPlan, format_tier_marker, static_plan
from metaculus_bot.degradation_counters import (
    DegradationSnapshot,
    alertable_total,
    format_conditional_stacking_summary,
    format_degradation_summary,
)
from metaculus_bot.drop_telemetry import (
    DROP_CAUSE_CONTINUATION_FALLBACK,
    DROP_CAUSE_TIMEOUT_SOFT_DEADLINE,
    DROP_CAUSE_TIMEOUT_WALL_CLOCK,
    ForecasterDrop,
    classify_raised_drop_cause,
    emit_drop_telemetry,
)
from metaculus_bot.extreme_call import format_extreme_call_markers
from metaculus_bot.final_validation import register_numeric_check
from metaculus_bot.floor_prior import floor_prior_enabled, prior_prediction, prior_value
from metaculus_bot.forecaster_runners import (
    run_binary_forecast,
    run_date_forecast,
    run_mc_forecast,
    run_numeric_forecast,
)
from metaculus_bot.llm_configs import (
    FLOOR_LUNA_FORECASTER,
    M3_CHECKER_LLM,
    MANTIC_FALLBACK_FORECASTER,
    OPUS_FORECASTER,
    forecaster_role,
)
from metaculus_bot.llm_retry import ContinuationStepExhaustedError
from metaculus_bot.llm_setup import LlmRole, prepare_llm_config
from metaculus_bot.llm_transport import current_question
from metaculus_bot.m3.checker import QuestionView, ResolutionSpec, check_numeric_forecast, run_checker
from metaculus_bot.member_forecast import (
    NUMERIC_COMBINE_METHOD_UNRECORDED,
    continuation_cache_usage,
    forecast_method,
    format_numeric_aggregate_marker,
)
from metaculus_bot.numeric.date_axis import numeric_qtype, numeric_view
from metaculus_bot.numeric.pchip_processing import log_pchip_summary, reset_pchip_stats
from metaculus_bot.numeric.publish_repairs import format_numeric_repair_marker, repair_published_numeric
from metaculus_bot.numeric.single_projection import SingleProjectionVerdict, assess_single_projection
from metaculus_bot.performance_analysis.parsing import extract_model_display_name_from_reasoning
from metaculus_bot.publish_gate import (
    publish_skipped_closed_count,
    record_publish_skipped_closed,
    reset_publish_skipped_closed,
)
from metaculus_bot.publish_hardening import (
    STAGE_POSTING,
    forget_publish_stage,
    publish_attempt_failures,
    publish_stage,
    reset_publish_attempt_failures,
    reset_publish_stages,
)
from metaculus_bot.quant.blend import blend_binary, blend_numeric
from metaculus_bot.quant.forecaster import QuantDefer, QuantEligibility, QuantForecaster, QuantResult, m3_conflict
from metaculus_bot.quant.guards import m3_scale_guard
from metaculus_bot.quant.shadow import save_shadow
from metaculus_bot.question_platform import question_platform
from metaculus_bot.question_state import record_reached as record_question_reached
from metaculus_bot.research.agentic import python_tool
from metaculus_bot.research.agentic.dispatch import format_tool_content, parse_arguments
from metaculus_bot.research.agentic.llm import call_role
from metaculus_bot.research.agentic.loop_state import cache_token_usage, parse_replay_message, replay_response_message
from metaculus_bot.research.agentic.types import ContinuationContext, ResearchLoopResult, ToolOutcome
from metaculus_bot.research.image_assets import ImageView
from metaculus_bot.research.orchestrator import ResearchOrchestrator
from metaculus_bot.research.providers import (
    ResearchCallable,
)
from metaculus_bot.research.tier_plan import research_plan_scope
from metaculus_bot.research.timeseries_anchor import _session_charts
from metaculus_bot.run_status import RUN_STATUS
from metaculus_bot.shadow_arms.runner import ShadowArmRunner, set_active_runner
from metaculus_bot.stacking_route import route_after_forecasts
from metaculus_bot.tier_profiles import Tier
from metaculus_bot.time_budget import (
    QuestionTimeBudget,
    build_question_time_budget,
    format_time_budget_marker,
    run_deadline_allows_s,
)
from metaculus_bot.time_utils import _as_utc
from metaculus_bot.tool_runner import run_tools_for_forecaster
from metaculus_bot.utils.logging_utils import CompactLoggingForecastBot

_forecaster_task_models: ContextVar[dict[asyncio.Task[Any], str] | None] = ContextVar(
    "forecaster_task_models", default=None
)


CONTINUATION_INSTRUCTION = (
    "Give your private post-research forecast now. Reconsider the initial estimate independently. Research and web tools are closed. Use run_python up to {max_calls} times for quantitative modeling, "
    "simulation or distribution checks if useful, then end with the STRUCTURED FORECAST block.\n\n"
)
_CONTINUATION_RESEARCH_REFUSAL = (
    "Research is over; only run_python is available for modeling and calculations. Emit your STRUCTURED FORECAST now."
)
_CONTINUATION_PYTHON_CAP_REFUSAL = "The run_python limit is used up; emit your STRUCTURED FORECAST now."


class ContinuationForecaster:
    """Run a forecast on the research driver's conversation and transport."""

    def __init__(self, model: str, context: ContinuationContext, deadline: float = float("inf")) -> None:
        self.model = model
        self.context = context
        self.deadline = deadline
        self.python_calls = 0
        self.steps = 0
        self.messages: list[dict[str, Any]] | None = None

    async def invoke(self, prompt: str | VisionMessageData) -> str:
        instruction = CONTINUATION_INSTRUCTION.format(max_calls=CONTINUATION_MAX_PYTHON_CALLS)
        if isinstance(prompt, VisionMessageData):
            content: str | list[dict[str, Any]] = [
                {"type": "text", "text": instruction + prompt.prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{prompt.b64_image}",
                        "detail": prompt.image_resolution,
                    },
                },
            ]
        else:
            content = instruction + prompt
        user_message = {"role": "user", "content": content}
        if self.messages is None:
            self.messages = [*self.context.messages, user_message]
        elif self.messages[len(self.context.messages)] != user_message:
            raise ValueError("Continuation cannot be invoked with a different prompt")
        role_token = call_role.set(forecaster_role(OPUS_FORECASTER.model))
        try:
            with agent_span("forecaster", self.model):
                return await self._continue(self.messages)
        finally:
            call_role.reset(role_token)
            if self.python_calls:
                logger.info("CONTINUATION_PYTHON: continuation_python_calls=%d", self.python_calls)

    async def _continue(self, messages: list[dict[str, Any]]) -> str:
        while self.steps < CONTINUATION_MAX_STEPS:
            response = await self.context.llm_call(messages, self.context.tools_json)
            cache_usage = continuation_cache_usage.get()
            if cache_usage is not None:
                read, write = cache_token_usage(response)
                cache_usage["cache_read_tokens"] += read
                cache_usage["cache_write_tokens"] += write
            replay = replay_response_message(response)
            message = parse_replay_message(replay)
            calls = message.get("tool_calls", [])
            if not calls:
                if not message["content"]:
                    raise ValueError("Forecast continuation returned no content")
                return cast(str, message["content"])
            replies = [await self._tool_reply(call) for call in calls]
            messages.extend([replay, *replies])
            self.steps += 1
        raise ContinuationStepExhaustedError("Forecast continuation exhausted tool steps without emitting a forecast")

    async def _tool_reply(self, call: dict[str, Any]) -> dict[str, Any]:
        name = call["function"]["name"]
        offered = any((tool.get("function") or tool).get("name") == name for tool in self.context.tools_json)
        with tool_span(name, call["function"]["arguments"], offered=offered) as span:
            outcome, reply = await self._run_tool_reply(call)
            record_tool_outcome(span, status=outcome.status, method=outcome.method, content=reply["content"])
            return reply

    async def _run_tool_reply(self, call: dict[str, Any]) -> tuple[ToolOutcome, dict[str, Any]]:
        name = call["function"]["name"]
        workspace = self.context.workspace
        max_chars = workspace.max_result_chars if workspace is not None else PYTHON_OUTPUT_LIMIT
        if name == "run_python" and workspace is not None and self.python_calls < CONTINUATION_MAX_PYTHON_CALLS:
            self.python_calls += 1
            timeout = min(PYTHON_TIMEOUT_S, self.deadline - time.monotonic())
            if timeout <= 0:
                raise TimeoutError("Forecast continuation timed out")
            try:
                arguments = parse_arguments(call["function"]["arguments"])
            except ValueError as exc:
                outcome = ToolOutcome(content_markdown=str(exc), status="error", method="internal")
            else:
                try:
                    outcome = await python_tool.run_python(
                        **arguments,
                        ws=workspace,
                        timeout_s=timeout,
                    )
                except TypeError as exc:
                    outcome = ToolOutcome(content_markdown=str(exc), status="error", method="internal")
        else:
            refusal = (
                _CONTINUATION_PYTHON_CAP_REFUSAL
                if name == "run_python" and self.python_calls >= CONTINUATION_MAX_PYTHON_CALLS
                else _CONTINUATION_RESEARCH_REFUSAL
            )
            outcome = ToolOutcome(content_markdown=refusal, status="error", method="internal")
        content = format_tool_content(name, outcome, max_chars)
        return outcome, {"role": "tool", "tool_call_id": call["id"], "content": content}


class ContinuationFallbackError(Exception):
    """Both the continuation and its ordinary forecast failed."""


# QA1-17: where the per-question pipeline was when the never-skip layer after aggregation took over.
LATE_STAGE_AGGREGATION = "aggregation"
LATE_STAGE_COMMENT_BUILD = "comment_build"
LATE_STAGE_VALIDATION = "validation"


def _late_fallback_explanation(
    question: MetaculusQuestion, report_type: type[ForecastReport], value: Any, *, reasoning: str, stage: str
) -> str:
    """The never-skip-after-aggregation comment (both rungs): a fixed template independent of the comment builder."""
    return (
        f"# SUMMARY\n*Question*: {question.question_text}\n"
        f"*Final Prediction*: {report_type.make_readable_prediction(value)}\n\n"
        f"# FORECASTS\n{reasoning}\n\n{_late_never_skip_note(stage)}\n"
    )


def _late_never_skip_note(stage: str) -> str:
    """The comment section a never-skip-after-aggregation publish carries. Holds no forecast value."""
    return (
        "## Never-skip fallback\n\n"
        f"Note: the ensemble forecast for this question could not be published (the {stage} step failed), so "
        "the floor forecast described here was posted instead, so the question is not left blank."
    )


def _can_continue(llm: GeneralLlm, context: ContinuationContext | None) -> bool:
    if context is None:
        return False
    return llm.model == OPUS_FORECASTER.model and context.driver_model.removeprefix(
        "openrouter/"
    ) == OPUS_FORECASTER.model.removeprefix("openrouter/")


logger = logging.getLogger(__name__)


# Sort sentinel for a missing close_time, so the tightest-close-first sort never compares None to a datetime.
_CLOSE_TIME_MAX = datetime.max.replace(tzinfo=UTC)

load_environment()


async def _m3_llm_call(system: str, user: str, _max_tokens: int) -> str:
    """M3's LLM half on the cheapest router model (03c B2); max tokens are fixed on the slot."""
    return await M3_CHECKER_LLM.invoke(user, system_prompt=system)


def _forecast_history_is_readable(question: MetaculusQuestion) -> bool:
    """True when the payload carries the ``my_forecasts`` field ``already_forecasted`` is derived from."""
    question_json = question.api_json.get("question") or {}
    return question_json.get("my_forecasts") is not None


def _drop_questions_with_unreadable_forecast_history(questions: Sequence[MetaculusQuestion]) -> list[MetaculusQuestion]:
    """The skip guard's fail-shut leg: a question whose ``my_forecasts`` field is unreadable is not eligible.

    The framework derives ``already_forecasted`` inside a blanket except that answers False, so a
    payload without the field (a list GET without ``with_cp=true``, an unauthenticated Mantic read,
    an API change) would read as never forecast and re-publish every question on every hourly run.
    One WARNING marker per dropped question keeps the drop visible in the telemetry archive.
    """
    readable: list[MetaculusQuestion] = []
    for question in questions:
        if _forecast_history_is_readable(question):
            readable.append(question)
            continue
        logger.warning(
            "SKIP_GUARD_UNREADABLE: question=%s post_id=%s platform=%s reason=my_forecasts_missing",
            question.id_of_question,
            question.id_of_post,
            question_platform(question),
        )
    if len(readable) != len(questions):
        logger.warning(
            "Dropped %d question(s) with no readable my_forecasts field; the skip guard fails shut",
            len(questions) - len(readable),
        )
    return readable


# QA5 N-11: the M3 completion states that let a quant-only forecast publish. "ok": the LLM half ran and parsed.
# "skipped_budget" only when the governor itself said no LLM half (allow_llm False): a deliberate deterministic-only
# pass. Anything else (skipped_timeout, parse_error, llm_error:*, not_run, a skipped_budget the governor did not
# ask for) is an incomplete check, and an incomplete check defers to the LLM route.
M3_COMPLETE_STATES = frozenset({"ok"})


def m3_incomplete(spec: Any, *, allow_llm: bool) -> str | None:
    """A defer reason when the full M3 pass did not complete, else None."""
    status = str(getattr(spec, "llm_status", "") or "missing")
    if status in M3_COMPLETE_STATES or (status == "skipped_budget" and not allow_llm):
        return None
    return f"m3_incomplete:{status}"


class TemplateForecaster(CompactLoggingForecastBot):
    def __init__(
        self,
        *,
        research_reports_per_question: int = 1,
        predictions_per_research_report: int = 1,
        publish_reports_to_metaculus: bool = False,
        folder_to_save_reports_to: str | None = None,
        skip_previously_forecasted_questions: bool = False,
        llms: Mapping[str, LlmRole] | None = None,
        aggregation_strategy: AggregationStrategy = AggregationStrategy.MEAN,
        research_provider: ResearchCallable | None = None,
        max_questions_per_run: int | None = 10,
        is_benchmarking: bool = False,
        max_concurrent_research: int = DEFAULT_MAX_CONCURRENT_RESEARCH,
        research_cache: dict[int, str] | None = None,
        stacking_fallback_on_failure: bool = True,
        stacking_randomize_order: bool = True,
        stacking_spread_thresholds: dict[str, float] | None = None,
        min_forecasters_to_publish: int | None = None,
        research_sink: Any | None = None,
        metaculus_client: MetaculusClient | None = None,
        cost_governor: CostGovernor | None = None,
        force_post_ids: frozenset[int] = frozenset(),
        quant_forecaster: QuantForecaster | None = None,
    ) -> None:
        # tony-bot M2: series questions; None keeps the LLM-only path (tests, backtests).
        self._quant: QuantForecaster | None = quant_forecaster
        # tony-bot M4: the per-question tier plan; None keeps nostream's fixed roster (tests, backtests).
        self._governor: CostGovernor | None = cost_governor
        self._plans: dict[int, TierPlan] = {}
        # edges-1: shadow arms (off unless SHADOW_ARMS names one); governed runs only, never posting.
        self._shadow_arms: ShadowArmRunner | None = (
            ShadowArmRunner.from_env(predictor=self._shadow_predict, governor=cost_governor)
            if cost_governor is not None
            else None
        )
        set_active_runner(self._shadow_arms)
        self._m3_specs: dict[int, ResolutionSpec] = {}
        self._shadow_tasks: set[asyncio.Task[None]] = set()  # QA5 N-20: background shadow-quant saves
        # --force-posts (03c C6): the skip guard is off for these post ids only.
        self.force_post_ids: frozenset[int] = force_post_ids
        setup = prepare_llm_config(
            llms=llms,
            aggregation_strategy=aggregation_strategy,
            predictions_per_report=predictions_per_research_report,
        )

        self._forecaster_llms: list[GeneralLlm] = setup.forecaster_llms
        self._analyzer_llm: GeneralLlm | None = setup.analyzer_llm
        normalized_llms: dict[str, str | GeneralLlm | None] = setup.normalized_llms
        predictions_per_research_report = setup.predictions_per_report

        self._custom_research_provider: ResearchCallable | None = research_provider
        self.research_provider: ResearchCallable | None = research_provider  # For framework config access
        self.research_sink: Any | None = research_sink  # For framework config access
        if max_questions_per_run is not None and max_questions_per_run <= 0:
            raise ValueError("max_questions_per_run must be a positive integer if provided")
        self.max_questions_per_run: int | None = max_questions_per_run
        self.is_benchmarking: bool = is_benchmarking
        self.research_cache: dict[int, str] | None = research_cache
        # Tests and harnesses override the prod constant; a 2-model ensemble would otherwise always fail the guard.
        self.min_forecasters_to_publish: int = (
            min_forecasters_to_publish if min_forecasters_to_publish is not None else MIN_FORECASTERS_TO_PUBLISH
        )
        if self.min_forecasters_to_publish <= 0:
            raise ValueError(
                f"min_forecasters_to_publish must be a positive integer, got {self.min_forecasters_to_publish}"
            )
        if self.min_forecasters_to_publish > len(self._forecaster_llms):
            logger.warning(
                "min_forecasters_to_publish=%d exceeds configured forecaster count=%d; "
                "every question will fail the guard and skip publication",
                self.min_forecasters_to_publish,
                len(self._forecaster_llms),
            )
        # Conditional stacking thresholds (overridable per question type)
        _valid_threshold_keys = {"binary", "mc", "numeric"}
        if stacking_spread_thresholds is not None:
            unknown_keys = set(stacking_spread_thresholds) - _valid_threshold_keys
            if unknown_keys:
                raise ValueError(
                    f"Unknown stacking_spread_thresholds keys: {unknown_keys}. Valid keys: {_valid_threshold_keys}"
                )
        stacking_spread_thresholds_by_type: dict[str, float] = {
            "binary": CONDITIONAL_STACKING_BINARY_PROB_RANGE_THRESHOLD,
            "mc": CONDITIONAL_STACKING_MC_MAX_OPTION_THRESHOLD,
            "numeric": CONDITIONAL_STACKING_NUMERIC_NORMALIZED_THRESHOLD,
        } | (stacking_spread_thresholds or {})

        # Aggregation pipeline owns stacking state, counters, and dispatch
        self._pipeline = AggregationPipeline(
            strategy=aggregation_strategy,
            forecaster_count=len(self._forecaster_llms),
            stacker_llm=setup.stacker_llm,
            parser_llm=GeneralLlm(model="placeholder"),  # replaced after super().__init__
            stacking_fallback_on_failure=stacking_fallback_on_failure,
            stacking_randomize_order=stacking_randomize_order,
            stacking_spread_thresholds=stacking_spread_thresholds_by_type,
        )

        self._init_alerting_counters()

        if max_concurrent_research <= 0:
            raise ValueError("max_concurrent_research must be a positive integer")
        # Persist for framework config introspection and logging
        self.max_concurrent_research: int = max_concurrent_research
        # Instance-level semaphore to avoid cross-instance throttling
        self._concurrency_limiter: asyncio.Semaphore = asyncio.Semaphore(max_concurrent_research)

        super().__init__(
            research_reports_per_question=research_reports_per_question,
            predictions_per_research_report=predictions_per_research_report,
            publish_reports_to_metaculus=publish_reports_to_metaculus,
            folder_to_save_reports_to=folder_to_save_reports_to,
            skip_previously_forecasted_questions=skip_previously_forecasted_questions,
            llms=normalized_llms,
            # Off so our guard is the sole arbiter of a degraded publish; see docs/architecture.md "4. Min-forecasters guard".
            required_successful_predictions=0.0,
            # None keeps the framework's default Metaculus client; mantic mode injects a ManticClient.
            metaculus_client=metaculus_client,
        )

        # Declared so the harnesses' display-name tag is statically known; see docs/architecture.md "Harness seams".
        self.name: str = getattr(self, "name", type(self).__name__)

        # Now that super().__init__ has run, resolve the parser LLM.
        self._pipeline.parser_llm = self.get_llm("parser", "llm")

        self._research = ResearchOrchestrator(
            default_llm=self.get_llm("default", "llm"),
            summarizer_llm=self.get_llm("summarizer", "llm"),
            custom_provider=research_provider,
            research_cache=research_cache,
            is_benchmarking=is_benchmarking,
            max_concurrent_research=max_concurrent_research,
            research_sink=research_sink,
        )

        self._log_ensemble_configuration()

    def _init_alerting_counters(self) -> None:
        """Zero the run-level counters cli.py reads to decide the process exit status.

        One bot instance == one run, so these are per-run totals rather than per-question.
        """
        self._forecasters_dropped_count: int = 0
        # _record_forecaster_drop is the single write path that keeps this list and the scalar above in lockstep.
        self._forecaster_drops: list[ForecasterDrop] = []
        self._questions_failed_to_publish: int = 0
        # A fast-path publish is a degraded publish and reddens CI; see docs/architecture.md "Run-level counters".
        self._time_budget_fast_path_count: int = 0
        # qid -> FORECASTERS_USED contributor count; a stacked publish collapses predictions to one, so count it here.
        self._contributing_forecasters: defaultdict[int, int] = defaultdict(int)
        # edges-2: per-question member flags read at the aggregation seam, and comment notes the seam leaves.
        self._single_projection: dict[int, SingleProjectionVerdict] = {}
        self._comment_notes: dict[int, list[str]] = {}
        # tony-bot: questions answered by the never-skip FLOOR path (each also reddens CI).
        self._floor_forecasts_used: int = 0
        # QA1-17: qid -> how far the per-question pipeline got after the members returned (never-skip layer 2).
        self._late_stage: dict[int, str] = {}
        # Final-QA minor: the members' research, kept for the late never-skip floor's one call.
        self._late_research: dict[int, str] = {}
        # QA1-17: questions the never-skip layer after aggregation answered with the floor (alerted by the loop).
        self._late_never_skip_used: int = 0

    @property
    def aggregation_strategy(self) -> AggregationStrategy:
        return self._pipeline.strategy

    @aggregation_strategy.setter
    def aggregation_strategy(self, value: AggregationStrategy) -> None:
        self._pipeline.strategy = value

    @property
    def stacking_fallback_on_failure(self) -> bool:
        return self._pipeline.stacking_fallback_on_failure

    @stacking_fallback_on_failure.setter
    def stacking_fallback_on_failure(self, value: bool) -> None:
        self._pipeline.stacking_fallback_on_failure = value

    @property
    def stacking_spread_thresholds(self) -> dict[str, float]:
        return self._pipeline.stacking_spread_thresholds

    @property
    def stacking_randomize_order(self) -> bool:
        return self._pipeline.stacking_randomize_order

    @stacking_randomize_order.setter
    def stacking_randomize_order(self, value: bool) -> None:
        self._pipeline.stacking_randomize_order = value

    def _log_ensemble_configuration(self) -> None:
        """Log the ensemble + aggregation configuration once on init."""
        num_models = len(self._forecaster_llms) if self._forecaster_llms else 1
        logger.info(
            "Ensemble configured: %s model(s) | Aggregation: %s",
            num_models,
            self.aggregation_strategy.value,
        )
        if self.aggregation_strategy not in (AggregationStrategy.STACKING, AggregationStrategy.CONDITIONAL_STACKING):
            return

        stacker_name = self._pipeline.stacker_llm.model if self._pipeline.stacker_llm else "<missing>"
        base_models = [m.model for m in self._forecaster_llms]
        shown_models = base_models[:6]  # HARNESS-SCAN-EXEMPT-subsampling: log-line display truncation, no computation
        short_list = base_models if len(base_models) <= 6 else [*shown_models, "..."]

        if self.aggregation_strategy == AggregationStrategy.STACKING:
            logger.info(
                "STACKING config | stacker=%s | base_forecasters(%d)=%s | final_outputs_per_question=1",
                stacker_name,
                len(base_models),
                short_list,
            )
            return

        analyzer_name = self._analyzer_llm.model if self._analyzer_llm else "<missing>"
        logger.info(
            "CONDITIONAL_STACKING config | stacker=%s | analyzer=%s | base_forecasters(%d)=%s | thresholds=%s",
            stacker_name,
            analyzer_name,
            len(base_models),
            short_list,
            self._pipeline.stacking_spread_thresholds,
        )

    @overload
    async def forecast_questions(
        self, questions: Sequence[MetaculusQuestion], return_exceptions: Literal[False] = False
    ) -> list[ForecastReport]: ...

    @overload
    async def forecast_questions(
        self, questions: Sequence[MetaculusQuestion], return_exceptions: Literal[True] = True
    ) -> list[ForecastReport | BaseException]: ...

    @overload
    async def forecast_questions(
        self, questions: Sequence[MetaculusQuestion], return_exceptions: bool = False
    ) -> list[ForecastReport] | list[ForecastReport | BaseException]: ...

    async def forecast_questions(
        self,
        questions: Sequence[MetaculusQuestion],
        return_exceptions: bool = False,
    ) -> list[ForecastReport] | list[ForecastReport | BaseException]:
        """Filter, sort and cap the fetched questions, then hand the survivors to the framework fan-out.

        The single chokepoint every entry path funnels through (forecast_on_tournament and
        forecast_question both call it): the unsupported-type guard drops the ConditionalQuestion
        the 0.2.92 tournament fetch can return, the skip guard fails shut on an unreadable
        ``my_forecasts``, and the tightest-close-first sort decides who wins the shared research
        semaphore and the per-run cap. DiscreteQuestion is a NumericQuestion and stays; DateQuestion
        runs through the numeric pipeline on its epoch-seconds axis.
        """
        # A loud WARNING here beats a per-question exception in the fan-out (_make_prediction has no runner).
        supported_types = (BinaryQuestion, MultipleChoiceQuestion, NumericQuestion, DateQuestion)
        supported_questions = [q for q in questions if isinstance(q, supported_types)]
        if len(supported_questions) != len(questions):
            dropped_type_names = sorted({type(q).__name__ for q in questions if not isinstance(q, supported_types)})
            logger.warning(
                "Skipping %d unsupported question(s) this bot cannot forecast (types: %s)",
                len(questions) - len(supported_questions),
                dropped_type_names,
            )
            questions = supported_questions

        # Apply skip filter first (mirrors base class behavior) so we cap unforecasted items
        if self.skip_previously_forecasted_questions:
            # --force-posts bypasses the guard for the listed posts only (a by-hand re-forecast, 03c C6/C15).
            forced = [q for q in questions if q.id_of_post in self.force_post_ids]
            if forced:
                logger.warning("FORCE_POSTS: skip guard off for posts=%s", ",".join(str(q.id_of_post) for q in forced))
            questions = [q for q in questions if q.id_of_post not in self.force_post_ids]
            questions = _drop_questions_with_unreadable_forecast_history(questions)
            unforecasted_questions = [q for q in questions if not q.already_forecasted]
            if len(questions) != len(unforecasted_questions):
                logger.info(f"Skipping {len(questions) - len(unforecasted_questions)} previously forecasted questions")
            questions = forced + unforecasted_questions

        # Stable, so questions sharing a close time keep fetch order; a missing close_time sorts LAST (no urgency).
        questions = sorted(
            questions,
            key=lambda q: (
                q.close_time is None,
                _as_utc(q.close_time) if q.close_time is not None else _CLOSE_TIME_MAX,
            ),
        )

        # A registered WARNING marker names the forfeited posts; an unharvestable forfeit is gone at the 90-day log expiry.
        if self.max_questions_per_run is not None and len(questions) > self.max_questions_per_run:
            dropped = list(questions)[self.max_questions_per_run :]
            logger.warning(
                "QUESTION_CAP_FORFEIT: platform=%s cap=%d total=%d dropped=%d posts=%s",
                question_platform(dropped[0]),
                self.max_questions_per_run,
                len(questions),
                len(dropped),
                ",".join(str(q.id_of_post) for q in dropped),
            )
            questions = list(questions)[: self.max_questions_per_run]

        if self._governor is not None:
            self._governor.known_open_questions = max(self._governor.known_open_questions, len(questions))

        if questions:
            bot_name = getattr(self, "name", "Bot")
            logger.info(f"📊 {bot_name}: Processing {len(questions)} questions...")

        reset_pchip_stats()
        RUN_STATUS.reset(stage="runtime")
        self._research.reset_run_degradation_counters()
        # The publish wrapper and the close gate have no handle back to the bot, so their counters are module-scoped.
        reset_publish_attempt_failures()
        reset_publish_skipped_closed()
        reset_publish_stages()

        results = await super().forecast_questions(questions, return_exceptions)
        # QA5 N-20: every post is out; give the background shadow saves a bounded chance to land.
        await self.drain_shadow_tasks()

        log_pchip_summary()

        degradation = self._degradation_snapshot()
        RUN_STATUS.record_degradation_snapshot(degradation)
        if self.aggregation_strategy == AggregationStrategy.CONDITIONAL_STACKING:
            logger.info(format_conditional_stacking_summary(degradation))

        # Any non-zero counter reddens CI via cli.py, after every publishable question has already published.
        logger.info(format_degradation_summary(degradation))
        self._emit_forecaster_drop_telemetry()
        # Emitted even at zero, so "no provider degraded" is a recorded fact rather than an absent line.
        self._research.log_provider_degradation_summary()

        return results

    @property
    def _research_provider_failure_count(self) -> int:
        return self._research.provider_failure_count

    @_research_provider_failure_count.setter
    def _research_provider_failure_count(self, value: int) -> None:
        self._research.provider_failure_count = value

    @property
    def _summarizer_failure_count(self) -> int:
        return self._research.summarizer_failure_count

    @_summarizer_failure_count.setter
    def _summarizer_failure_count(self, value: int) -> None:
        self._research.summarizer_failure_count = value

    @property
    def _prediction_market_degraded_count(self) -> int:
        return self._research.prediction_market_degraded_count

    @property
    def _prediction_market_source_loss_count(self) -> int:
        return self._research.prediction_market_source_loss_count

    @property
    def _provider_degradation_count(self) -> int:
        return self._research.provider_degradation_count

    @property
    def _publish_attempt_failures(self) -> int:
        return publish_attempt_failures()

    @property
    def _publish_skipped_closed_count(self) -> int:
        return publish_skipped_closed_count()

    @property
    def _gap_fill_v2_error_count(self) -> int:
        return self._research.gap_fill_v2_error_count

    @_gap_fill_v2_error_count.setter
    def _gap_fill_v2_error_count(self, value: int) -> None:
        self._research.gap_fill_v2_error_count = value

    @property
    def alertable_count(self) -> int:
        """Sum of counters whose non-zero value should page us (see degradation_counters)."""
        return alertable_total(self._degradation_snapshot())

    def _degradation_snapshot(self) -> DegradationSnapshot:
        """Read the current counters into one immutable, point-in-time value.

        This is deliberately uncached: ``cli.py`` reads ``alertable_count`` after
        forecasting, while the end-of-run log reads happen earlier in the lifecycle.
        Each read must see any counters changed since the previous one.
        """
        aggregation_counters = self._pipeline.counters
        return DegradationSnapshot(
            forecasters_dropped=self._forecasters_dropped_count,
            questions_failed_to_publish=self._questions_failed_to_publish,
            stacker_primary_failed=aggregation_counters.stacker_primary_failed_count,
            stacker_fallback_used=aggregation_counters.stacker_fallback_used_count,
            stacker_fallback_failed=aggregation_counters.stacker_fallback_failed_count,
            research_provider_failures=self._research_provider_failure_count,
            summarizer_failures=self._summarizer_failure_count,
            gap_fill_v2_errors=self._gap_fill_v2_error_count,
            prediction_market_degraded=self._prediction_market_degraded_count,
            prediction_market_source_losses=self._prediction_market_source_loss_count,
            provider_degradation=self._provider_degradation_count,
            publish_attempt_failures=self._publish_attempt_failures,
            publish_skipped_closed=self._publish_skipped_closed_count,
            time_budget_fast_path=self._time_budget_fast_path_count,
            research_budget_cuts=self._research.research_budget_cut_count,
            conditional_stacking_triggered=aggregation_counters.conditional_stacking_triggered_count,
            conditional_stacking_skipped=aggregation_counters.conditional_stacking_skipped_count,
            conditional_stacking_skipped_single_forecaster=(
                aggregation_counters.conditional_stacking_skipped_single_forecaster_count
            ),
            conditional_stacking_crux_failures=aggregation_counters.conditional_stacking_crux_failures,
            conditional_stacking_search_failures=aggregation_counters.conditional_stacking_search_failures,
        )

    def _record_forecaster_drop(self, *, model: str, qid: int | None, cause: str) -> None:
        """Record ONE dropped ensemble member with attribution, bumping the scalar.

        The single write path for both the attributed drops list (which model,
        which question, why) and the legacy ``_forecasters_dropped_count`` scalar,
        so the two can never drift. The scalar stays a plain settable int for
        continuity — the telemetry archive and ``alertable_count`` both read it.
        """
        self._forecaster_drops.append(ForecasterDrop(model=model, qid=qid, cause=cause))
        self._forecasters_dropped_count += 1
        RUN_STATUS.record_model_drop(cause)

    def _emit_forecaster_drop_telemetry(self) -> None:
        """Emit this run's per-model drop attribution (see drop_telemetry)."""
        emit_drop_telemetry(self._forecaster_drops)

    async def run_research(
        self,
        question: MetaculusQuestion,
        time_budget: QuestionTimeBudget | None = None,
    ) -> str:
        return await self._research.run_research(question, time_budget=time_budget)

    async def run_research_with_loop(
        self,
        question: MetaculusQuestion,
        time_budget: QuestionTimeBudget | None = None,
    ) -> tuple[str, ResearchLoopResult | None]:
        return await self._research.run_research_with_loop(question, time_budget=time_budget)

    def _select_research_providers(self) -> list[tuple[ResearchCallable, str]]:
        return self._research._select_research_providers()

    def _build_time_budget(self, question: MetaculusQuestion) -> QuestionTimeBudget:
        """Grant this question its wall-clock budget (see time_budget.py).

        Close-derived only when we intend to publish: backtests
        forecast RESOLVED questions whose close time is in the past, and deriving a
        budget from that would hand every one a negative budget and skip the run.
        ``PER_QUESTION_WALL_CLOCK_DEADLINE`` is read here, from this module's
        globals, so it stays the single knob tests monkeypatch.
        """
        return build_question_time_budget(
            question,
            close_aware=self.publish_reports_to_metaculus,
            static_deadline_s=PER_QUESTION_WALL_CLOCK_DEADLINE,
        )

    async def _gather_predictions_with_wall_clock(
        self,
        coros: list[Coroutine[Any, Any, ReasonedPrediction[Any]]],
        qid_for_log: int,
        time_budget: QuestionTimeBudget,
    ) -> tuple[list[ReasonedPrediction[PredictionTypes]], list[str], ExceptionGroup | None]:
        """Run forecaster coroutines concurrently with a wall-clock cap.

        Differs from the parent ``_gather_results_and_exceptions`` in two ways:
        - Pending tasks at deadline are cancelled (parent's ``asyncio.gather``
          can't cancel mid-flight).
        - Drops counter is bumped on cancellation so end-of-run alerting
          surfaces the abort.

        Mirrors ``_gather_results_and_exceptions`` return shape so callers
        treat it identically. Tests can patch this method directly to inject
        a synthetic prediction list without spinning up real tasks.
        """
        # coros are built from self._forecaster_llms in order, so idx names the model; "unknown" only if they desync.
        tasks: list[asyncio.Task[Any]] = []
        task_model: dict[asyncio.Task[Any], str] = {}
        token = _forecaster_task_models.set(task_model)
        try:
            for idx, coro in enumerate(coros):
                task = asyncio.create_task(coro, name=f"forecaster:{idx}:q{qid_for_log}")
                tasks.append(task)
                roster = self._roster_for(qid_for_log)
                task_model[task] = roster[idx].model if idx < len(roster) else "unknown"
        finally:
            _forecaster_task_models.reset(token)
        n_total = len(tasks)
        RUN_STATUS.record_model_attempt(n_total)
        remaining = time_budget.remaining_s()
        wait_timeout = max(0.0, remaining)
        try:
            done_set, pending_set = await asyncio.wait(tasks, timeout=wait_timeout, return_when=asyncio.ALL_COMPLETED)
        except asyncio.CancelledError:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        if pending_set:
            for pending in pending_set:
                pending.cancel()
            # Give cancelled tasks a chance to clean up so we don't leak warnings.
            await asyncio.wait(pending_set, timeout=2.0)
            for pending in pending_set:
                self._record_forecaster_drop(
                    model=task_model.get(pending, "unknown"),
                    qid=qid_for_log,
                    cause=DROP_CAUSE_TIMEOUT_WALL_CLOCK,
                )
            logger.warning(
                "WALLCLOCK_ABORT: qid=%s elapsed=%.1fs forecasters_completed=%d/%d cancelled=%d remaining_budget=%.1fs",
                qid_for_log,
                time_budget.elapsed_s(),
                len(done_set),
                n_total,
                len(pending_set),
                remaining,
            )

        # Sort by task name (stable across runs) since asyncio.wait returns sets.
        done_sorted = sorted(done_set, key=lambda t: t.get_name())
        valid_predictions: list[ReasonedPrediction[PredictionTypes]] = []
        errors: list[str] = []
        exceptions: list[BaseException] = []
        for task in done_sorted:
            exc = task.exception()
            if exc is None:
                valid_predictions.append(cast(ReasonedPrediction[PredictionTypes], task.result()))
                RUN_STATUS.record_model_success()
            else:
                errors.append(f"{type(exc).__name__}: {exc}")
                exceptions.append(exc)
        exception_group: ExceptionGroup | None = (
            ExceptionGroup(f"Errors: {errors}", cast(list[Exception], exceptions)) if exceptions else None
        )
        return valid_predictions, errors, exception_group

    async def _run_individual_question(self, question: MetaculusQuestion) -> ForecastReport:
        """Run the base per-question pipeline, then log the close-margin marker on submit.

        The base method publishes the report to Metaculus at its tail (when
        ``publish_reports_to_metaculus`` is set), so the moment it returns is the
        submission time. We gate the marker on that flag: backtests/benchmarks don't
        submit and run resolved (past-close) questions, so a margin there would be a
        meaningless negative — the marker is a *submission*-latency watch signal.
        """
        qid = getattr(question, "id_of_question", None)  # a spec'd test double may not carry it
        if qid is not None:
            self._late_stage.pop(qid, None)
            self._late_research.pop(qid, None)
        forget_publish_stage(question)
        # QA6 M2: the loop counts an attempt only once the bot has reached the question (never on a startup crash).
        record_question_reached(qid, getattr(question, "id_of_post", None))
        # QA5 N-13: every model call made for this question (its tasks inherit the context) is charged to it.
        spend_token = current_question.set(qid)
        try:
            with conversation(f"question-{qid}"):
                report = await super()._run_individual_question(question)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: re-raised unless the layer may answer
            report = await self._never_skip_after_aggregation(question, exc)
        finally:
            current_question.reset(spend_token)
            if qid is not None:
                self._late_research.pop(qid, None)
        if self.publish_reports_to_metaculus:
            marker = format_close_margin_marker(question, datetime.now(UTC))
            if marker is not None:
                logger.info(marker)
        return report

    async def _research_and_make_predictions(
        self,
        question: MetaculusQuestion,
    ) -> ResearchWithPredictions[PredictionTypes]:
        """The members' stage; on return, the never-skip layer after aggregation (QA1-17) arms for this question."""
        collection = await self._research_and_make_predictions_never_skip(question)
        if question.id_of_question is not None:
            self._late_stage[question.id_of_question] = LATE_STAGE_AGGREGATION
            if collection.research_report:
                self._late_research[question.id_of_question] = collection.research_report
        return collection

    async def _research_and_make_predictions_never_skip(
        self,
        question: MetaculusQuestion,
    ) -> ResearchWithPredictions[PredictionTypes]:
        """Research once and fan out over the tier's roster; never skip (tony-bot M1, chair decision 5).

        Any failure on the way (research crash, every member dropped, a plan that says FLOOR) ends in
        the FLOOR forecast rather than a forfeit. The one exception is a question whose remaining
        window is below ``FLOOR_MIN_S``: there even the floor's POST cannot land.
        """
        if not self._forecaster_llms:
            return await super()._research_and_make_predictions(question)

        assert question.id_of_question is not None, "id_of_question must not be None for stacking state-dict keying"

        # Granted before any spend so research alone cannot overshoot the shared per-question budget.
        time_budget = self._build_time_budget(question)
        logger.info(format_time_budget_marker(question, time_budget))

        # Unpublishable before any spend (the q45085 shape); see docs/architecture.md "0. Close-derived time budget".
        if time_budget.is_exhausted:
            if time_budget.total_s > FLOOR_MIN_S:
                # tony-bot: the window is too thin for research + an ensemble, not for one cheap call.
                return await self._floor_forecast(question, None, "time_budget_thin", time_budget)
            # The close gate's counter, not the min-forecasters floor's: latency losses have one home however early.
            record_publish_skipped_closed()
            msg = (
                f"Q {question.id_of_question} has no viable time budget "
                f"(close_time={time_budget.close_time}, budget={time_budget.total_s:.0f}s, "
                f"below the {FLOOR_MIN_S:.0f}s the floor forecast needs); "
                "skipping before any research or forecaster spend."
            )
            logger.error(msg)
            raise RuntimeError(msg)

        if self.research_reports_per_question != 1:
            # Several reports per question (backtests only): a failed report is not a skipped question,
            # the framework aggregates the survivors, so the never-skip net stays out of the way.
            return self._note_member_flags(question, await self._plan_and_forecast(question, time_budget))
        try:
            return self._note_member_flags(question, await self._plan_and_forecast(question, time_budget))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: never skip; the floor answers
            logger.error(
                "NEVER_SKIP: question=%s pipeline failed (%s); running the floor forecast",
                question.id_of_question,
                type(exc).__name__,
            )
            return await self._floor_forecast(question, None, f"pipeline_error:{type(exc).__name__}", time_budget)

    def _late_window_s(self, question: MetaculusQuestion) -> float:
        """Seconds the never-skip layer may still use: RUN_DEADLINE_EPOCH and the close, each less the POST reserve."""
        now = datetime.now(UTC)
        windows = [float("inf")]
        run_allows = run_deadline_allows_s(now)
        if run_allows is not None:
            windows.append(run_allows)
        if question.close_time is not None:
            windows.append((_as_utc(question.close_time) - now).total_seconds() - PUBLISH_RESERVE_SECONDS)
        return min(windows)

    async def _never_skip_after_aggregation(self, question: MetaculusQuestion, exc: Exception) -> ForecastReport:
        """QA1-17: a failure after the members returned and before any POST still publishes the floor.

        Re-raises ``exc`` unchanged (the old behaviour: the loop's retry ledger and "abandoned" alert) when
        this layer must not answer: not publishing, the members never returned (that stage has its own
        never-skip net, and its deliberate forfeits stay forfeits), a prediction POST may already have
        landed (never post twice), or RUN_DEADLINE_EPOCH / the close leave no room for a POST.

        Rung 1 is the FLOOR forecast (chair decision 5: one cheap luna call) through the normal aggregate ->
        comment -> validate -> publish path, with a comment note saying why. If the window is too thin for
        the call, or rung 1 fails again before its POST, rung 2 posts the deterministic prior (behind
        FLOOR_POST_PRIOR) under the prior's own fixed comment, built without the comment builder. Each use
        logs NEVER_SKIP_LATE, which the forecast loop turns into an alert.
        """
        qid = question.id_of_question
        stage = self._late_stage.pop(qid, None) if qid is not None else None
        if not self.publish_reports_to_metaculus or stage is None:
            raise exc
        if publish_stage(question) == STAGE_POSTING:
            raise exc
        if publish_stage(question) is not None:
            stage = LATE_STAGE_VALIDATION
        window = self._late_window_s(question)
        if window <= 0.0:
            logger.error(
                "NEVER_SKIP_LATE: post=%s question=%s stage=%s error=%s action=none_no_time",
                question.id_of_post,
                qid,
                stage,
                type(exc).__name__,
            )
            raise exc
        self._late_never_skip_used += 1
        reason = f"after_{stage}:{type(exc).__name__}"
        report_type = DataOrganizer.get_report_type_for_question_type(type(question))
        started = time.monotonic()
        try:
            if window > FLOOR_MIN_S:
                logger.error(
                    "NEVER_SKIP_LATE: post=%s question=%s stage=%s error=%s action=floor",
                    question.id_of_post,
                    qid,
                    stage,
                    type(exc).__name__,
                )
                try:
                    return await self._publish_late_floor(
                        question, reason=reason, stage=stage, window=window, report_type=report_type, started=started
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as floor_exc:  # HARNESS-SCAN-EXEMPT-broad-except: rung 2 answers
                    if publish_stage(question) == STAGE_POSTING:
                        raise
                    reason = f"{reason}+floor_failed:{type(floor_exc).__name__}"
            # Final-QA minor: the marker names the action actually taken, so the loop's alert says what posted.
            prior_on = floor_prior_enabled()
            logger.error(
                "NEVER_SKIP_LATE: post=%s question=%s stage=%s error=%s action=%s",
                question.id_of_post,
                qid,
                stage,
                type(exc).__name__,
                "prior" if prior_on else "prior_disabled",
            )
            if not prior_on:
                raise exc
            return await self._publish_late_prior(
                question, reason=reason, stage=stage, report_type=report_type, started=started
            )
        finally:
            # ft removes the per-question notepad at the end of a clean run; the failed run left it behind.
            await self._remove_notepad(question)

    async def _publish_late_floor(
        self,
        question: MetaculusQuestion,
        *,
        reason: str,
        stage: str,
        window: float,
        report_type: type[ForecastReport],
        started: float,
    ) -> ForecastReport:
        qid = question.id_of_question
        budget = QuestionTimeBudget(
            total_s=window, started_at=started, close_time=question.close_time, close_limited=True
        )
        # Final-QA minor: the floor's one call reads the members' research, not an empty bundle.
        research = self._late_research.get(qid) if qid is not None else None
        collection = await self._floor_forecast(question, research, reason, budget)
        aggregated = await self._aggregate_predictions([p.prediction_value for p in collection.predictions], question)
        minutes = (time.monotonic() - started) / 60
        # 19-#1: a minimal template of its own, never the comment builder, which may be the step that failed (a
        # comment-writer bug would fail rung 1 the same way and drop it to the prior).
        reasoning = collection.predictions[0].reasoning if collection.predictions else ""
        explanation = _late_fallback_explanation(question, report_type, aggregated, reasoning=reasoning, stage=stage)
        report = report_type(
            question=question,
            prediction=aggregated,
            explanation=explanation,
            price_estimate=0.0,
            minutes_taken=minutes,
            errors=list(collection.errors),
        )
        await report.publish_report_to_metaculus(metaculus_client=self.metaculus_client)
        return report

    async def _publish_late_prior(
        self,
        question: MetaculusQuestion,
        *,
        reason: str,
        stage: str,
        report_type: type[ForecastReport],
        started: float,
    ) -> ForecastReport:
        logger.warning("FLOOR_PRIOR_POSTED: question=%s reason=%s", question.id_of_question, reason)
        prior = prior_prediction(question, reason)
        value = prior_value(question)
        # The fixed template only, never the comment builder (rung 1 may have failed inside it).
        explanation = _late_fallback_explanation(question, report_type, value, reasoning=prior.reasoning, stage=stage)
        report = report_type(
            question=question,
            prediction=value,
            explanation=explanation,
            price_estimate=0.0,
            minutes_taken=(time.monotonic() - started) / 60,
            errors=[f"floor:{reason}"],
        )
        await report.publish_report_to_metaculus(metaculus_client=self.metaculus_client)
        return report

    def _note_member_flags(
        self, question: MetaculusQuestion, collection: ResearchWithPredictions[PredictionTypes]
    ) -> ResearchWithPredictions[PredictionTypes]:
        """Read the members' single-projection lines (edges-2 item 2) for the aggregation seam; pass-through."""
        qid = question.id_of_question
        if qid is not None and isinstance(question, (NumericQuestion, DateQuestion)):
            self._single_projection[qid] = assess_single_projection(p.reasoning for p in collection.predictions)
        return collection

    def _plan_question(self, question: MetaculusQuestion, *, quant_route: str | None = None) -> TierPlan | None:
        """The governor's tier for this question (safe mode forces MINIMAL); None without a governor."""
        safe_mode = env_flag_enabled(FORECAST_SAFE_MODE_ENV)
        if self._governor is not None:
            plan = self._governor.plan_for(question, quant_route=quant_route, safe_mode=safe_mode)
        elif safe_mode:
            plan = static_plan(Tier.MINIMAL, "safe_mode")
        else:
            return None
        if question.id_of_question is not None:
            self._plans[question.id_of_question] = plan
        logger.info(format_tier_marker(question.id_of_question, plan))
        return plan

    def _roster_for(self, qid: int | None) -> list[GeneralLlm]:
        plan = self._plans.get(qid) if qid is not None else None
        if plan is not None and plan.forecaster_llms:
            return list(plan.forecaster_llms)
        return self._forecaster_llms

    async def _plan_and_forecast(
        self, question: MetaculusQuestion, time_budget: QuestionTimeBudget
    ) -> ResearchWithPredictions[PredictionTypes]:
        """M2 routing hook (03a 5.1, chair decision 6) around the LLM path; the single publisher stays ft's."""
        elig = self._classify_quant(question)
        if elig is None or elig.route in ("none", "defer"):
            return await self._llm_path(question, time_budget, self._plan_question(question))
        if elig.route == "override":
            # QA1-18: ONE governor plan per question. The quant run needs no plan, so the tier is chosen once its
            # verdict is in: quant-only, or the LLM tier on a defer or a downgrade to blend.
            result = await self._run_quant(question, elig, time_budget)
            if result is not None and result.route == "override":
                doubt = await self._quant_m3_doubt(question, elig)
                if doubt is None:
                    self._plan_question(question, quant_route="replace")
                    return self._quant_collection(question, result, elig.spec)
                logger.info("QUANT_DEFER: question=%s reason=%s", question.id_of_question, doubt)
                return await self._llm_path(question, time_budget, self._plan_question(question))
            collection = await self._llm_path(question, time_budget, self._plan_question(question))
            if result is None:
                return collection  # deferred: the LLM answers alone
            # downgraded to blend (stale-ish data, long horizon): pool with the LLM ensemble
            return self._blend_or_keep(question, collection, result, elig)
        # shadow and blend: the quant forecast runs alongside the LLM path
        quant_task = asyncio.create_task(self._run_quant(question, elig, time_budget))
        try:
            collection = await self._llm_path(question, time_budget, self._plan_question(question))
        except BaseException:
            quant_task.cancel()
            await asyncio.gather(quant_task, return_exceptions=True)
            raise
        if elig.route == "shadow":
            # QA5 N-20: SHADOW never holds up the post. The LLM collection goes on to publish now; the shadow
            # forecast finishes in the background (bounded by SHADOW_QUANT_TIMEOUT_S) and is saved when it does.
            self._spawn_shadow_save(question, elig, quant_task)
            return collection
        result = await quant_task
        return self._blend_or_keep(question, collection, result, elig)

    def _spawn_shadow_save(
        self, question: MetaculusQuestion, elig: QuantEligibility, quant_task: asyncio.Task[QuantResult | None]
    ) -> None:
        async def finish() -> None:
            try:
                result = await asyncio.wait_for(quant_task, timeout=SHADOW_QUANT_TIMEOUT_S)
                self._save_shadow(question, elig, result)
            except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: SHADOW never changes a post
                logger.warning("QUANT_SHADOW_FAILED: question=%s error=%s", question.id_of_question, type(exc).__name__)

        task = asyncio.create_task(finish())
        self._shadow_tasks.add(task)
        task.add_done_callback(self._shadow_tasks.discard)

    async def drain_shadow_tasks(self, timeout_s: float = SHADOW_QUANT_TIMEOUT_S) -> int:
        """Wait (bounded) for background shadow saves at the end of a run; returns how many were left unfinished."""
        pending = set(self._shadow_tasks)
        if not pending:
            return 0
        _done, left = await asyncio.wait(pending, timeout=timeout_s)
        for task in left:
            task.cancel()
        return len(left)

    def _classify_quant(self, question: MetaculusQuestion) -> QuantEligibility | None:
        if self._quant is None:
            return None
        try:
            elig = self._quant.classify(question)
        except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: a quant crash is the LLM path
            logger.warning(
                "QUANT_DEFER: question=%s reason=classify_crash:%s", question.id_of_question, type(exc).__name__
            )
            return None
        if elig.route != "none":
            logger.info(
                "QUANT_ROUTE: question=%s class=%s series=%s route=%s reason=%s",
                question.id_of_question,
                elig.series_class,
                elig.source_id,
                elig.route,
                elig.reason,
            )
        return elig

    async def _run_quant(
        self, question: MetaculusQuestion, elig: QuantEligibility, time_budget: QuestionTimeBudget
    ) -> QuantResult | None:
        """The quant forecast, time-boxed; any failure is a defer (logged by reason code, never a value)."""
        assert self._quant is not None
        deadline = max(1.0, min(QUANT_TIMEOUT_S, time_budget.remaining_s() / 3))
        try:
            return await self._quant.forecast(question, elig, deadline_s=deadline)
        except QuantDefer as exc:
            reason = exc.reason
        except TimeoutError:
            reason = "timeout"
        except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: any quant failure is a defer
            reason = f"error:{type(exc).__name__}"
        logger.info("QUANT_DEFER: question=%s reason=%s", question.id_of_question, reason)
        return None

    async def _quant_m3_doubt(self, question: MetaculusQuestion, elig: QuantEligibility) -> str | None:
        """QA1-18: before a quant-only post, the FULL M3 pass (with its cheap LLM half when the plan allows).

        The classify-time check was the deterministic half only. Any conflict on the threshold or target, or
        any units/scale warning, defers to the LLM (chair decision 6). M3 enabled but failed is doubt too.
        """
        if not env_flag_enabled(M3_CHECKER_ENABLED_ENV):
            return None  # the deterministic spec checked at classify time is the cross-check
        allow_llm = self._governor.allow_m3() if self._governor is not None else True
        spec = await self._run_m3(question, None, allow_llm=allow_llm)
        if spec is None:
            return "m3_failed"
        incomplete = m3_incomplete(spec, allow_llm=allow_llm)
        if incomplete is not None:
            return incomplete
        assert elig.parsed is not None
        return m3_conflict(elig.parsed, spec) or m3_scale_guard(spec)

    def _quant_collection(
        self, question: MetaculusQuestion, result: QuantResult, spec: ResolutionSpec | None = None
    ) -> ResearchWithPredictions[PredictionTypes]:
        qid = question.id_of_question
        if qid is not None and spec is not None and qid not in self._m3_specs:
            # QA1-18: the final validator's M3 scale check on the posted median, from the classify-time spec.
            register_numeric_check(qid, lambda median, spec=spec: check_numeric_forecast(median, spec))
        self._register_single_published(question)
        logger.info("QUANT_PUBLISH: question=%s route=quant_only", qid)
        return ResearchWithPredictions(
            research_report="_Statistical series model; no LLM research bundle (see FORECASTS)._",
            summary_report="_Quant series forecast._",
            errors=[],
            predictions=[result.prediction],
        )

    def _register_single_published(self, question: MetaculusQuestion) -> None:
        """One pre-combined prediction (quant, floor): published as-is through the base combine.

        The stacker outcome is recorded as "skipped" with no skip reason: the comment builder requires an
        outcome under the stacking strategies, and the "single_forecaster" reason would apply the
        thin-publish floor meant for a lone survivor of a larger ensemble.
        """
        qid = question.id_of_question
        self._pipeline.register_expected_base_combine(question)
        if qid is not None:
            self._contributing_forecasters[qid] += 1
            self._pipeline.outcomes[qid] = "skipped"
            self._pipeline.skip_reasons.pop(qid, None)

    def _blend_or_keep(
        self,
        question: MetaculusQuestion,
        collection: ResearchWithPredictions[PredictionTypes],
        result: QuantResult | None,
        elig: QuantEligibility | None,
    ) -> ResearchWithPredictions[PredictionTypes]:
        """Blend at w=0.5 (chair decision 6) as ONE pre-combined prediction; the LLM alone on a defer."""
        if result is None:
            return collection
        qid = question.id_of_question
        full_spec = self._m3_specs.get(qid) if qid is not None else None
        if full_spec is not None and elig is not None and elig.parsed is not None:
            # QA1-18: the LLM path's full M3 pass may see what the classify-time check could not; any doubt defers.
            doubt = m3_conflict(elig.parsed, full_spec) or m3_scale_guard(full_spec)
            if doubt is not None:
                logger.info("QUANT_DEFER: question=%s reason=%s", qid, doubt)
                return collection
        # QA5 N-12: a quant result that reaches this point is a BLEND (a blend class, or an override downgraded for
        # safety: stale-ish data, a long horizon, capped dispersion). It is never published alone, not even over a
        # FLOOR: it is pooled with the floor's forecast at the capped blend weight, like any LLM answer.
        values = [p.prediction_value for p in collection.predictions]
        w = min(QUANT_BLEND_WEIGHT, QUANT_BLEND_WEIGHT_CAP)
        if isinstance(question, BinaryQuestion):
            blended: Any = blend_binary(cast(float, result.prediction.prediction_value), cast(list[float], values), w)
        elif isinstance(question, NumericQuestion):
            blended = blend_numeric(
                question, cast(NumericDistribution, result.prediction.prediction_value), cast(list[Any], values), w
            )
        else:
            return collection
        qid = question.id_of_question
        if qid is not None:
            self._pipeline.skip_reasons.pop(qid, None)  # a pooled forecast is not a lone raw survivor
        self._pipeline.register_expected_base_combine(question)
        members = "\n\n".join(p.reasoning for p in collection.predictions)
        reasoning = (
            f"{result.prediction.reasoning}\n\n## Blend\n- Linear pool, weight {w:.2f} on the quant model and "
            f"{1 - w:.2f} on the mean of {len(values)} LLM member(s)\n\n## LLM members\n{members}"
        )
        logger.info("QUANT_PUBLISH: question=%s route=blend members=%d", qid, len(values))
        return ResearchWithPredictions(
            research_report=collection.research_report,
            summary_report=collection.summary_report,
            errors=collection.errors,
            predictions=[ReasonedPrediction[PredictionTypes](prediction_value=blended, reasoning=reasoning)],
        )

    def _save_shadow(self, question: MetaculusQuestion, elig: QuantEligibility, result: QuantResult | None) -> None:
        """SHADOW (chair decision 6): computed and cached for scoring, never posted, never logged."""
        if result is None:
            return
        value = result.prediction.prediction_value
        payload: Any = (
            [float(p.percentile) for p in value.get_cdf()]
            if isinstance(value, NumericDistribution)
            else float(cast(float, value))
        )
        save_shadow(
            question.id_of_post,
            {
                "post_id": question.id_of_post,
                "question_id": question.id_of_question,
                "series_id": elig.source_id,
                "series_class": elig.series_class,
                "route_if_enabled": result.route,
                "forecast": payload,
                "diagnostics": result.diagnostics,
                "saved_at": datetime.now(UTC).isoformat(),
            },
        )
        logger.info("QUANT_SHADOW_SAVED: question=%s series=%s", question.id_of_question, elig.source_id)

    async def _llm_path(
        self, question: MetaculusQuestion, time_budget: QuestionTimeBudget, plan: TierPlan | None
    ) -> ResearchWithPredictions[PredictionTypes]:
        if plan is not None and plan.tier is Tier.FLOOR:
            return await self._floor_forecast(question, None, plan.reason, time_budget, plan=plan)

        if time_budget.fast_path:
            self._time_budget_fast_path_count += 1
            logger.warning(
                "TIME_BUDGET_FAST_PATH: qid=%s budget=%.0fs close_time=%s; "
                "dropping the slow search providers and gap-fill to protect the prediction POST",
                question.id_of_question,
                time_budget.total_s,
                time_budget.close_time,
            )

        (await self._get_notepad(question)).total_research_reports_attempted += 1
        with research_plan_scope(plan.research if plan is not None else None):
            research, tasks, context = await self._prepare_forecast_tasks(question, time_budget, plan=plan)

        # Withheld from every prompt; the router re-appends it to the comment-bound research only.
        try:
            diagnostics_block = self._research.pop_provider_diagnostics(question.id_of_question)

            # A stub: the framework renders both fields, so the full text here doubled the comment past its cap.
            summary_report = "_Full research in the RESEARCH section below._"

            qid_for_log = question.id_of_question
            assert qid_for_log is not None
            (
                valid_predictions,
                errors,
                exception_group,
            ) = await self._gather_predictions_with_wall_clock(tasks, qid_for_log, time_budget)
        finally:
            if context is not None:
                await context.cleanup()
        if errors:
            logger.warning(f"Encountered errors while predicting: {errors}")

        n_roster = len(self._roster_for(qid_for_log))
        # Min-forecasters guard: tony-bot never skips; the floor answers and the counter still reddens CI.
        n_valid = len(valid_predictions)
        if n_valid < self.min_forecasters_to_publish:
            self._questions_failed_to_publish += 1
            if self.research_reports_per_question != 1:
                # Several reports (backtests): this report fails and the framework aggregates the others.
                msg = (
                    f"Only {n_valid}/{n_roster} forecasters succeeded for Q {qid_for_log} "
                    f"(need >= {self.min_forecasters_to_publish}); skipping this report."
                )
                logger.error(msg)
                if exception_group is not None:
                    self._reraise_exception_with_prepended_message(exception_group, msg)
                raise RuntimeError(msg)
            logger.error(
                "Only %d/%d forecasters succeeded for Q %s (need >= %d); running the floor forecast.",
                n_valid,
                n_roster,
                qid_for_log,
                self.min_forecasters_to_publish,
            )
            return await self._floor_forecast(question, research, "min_forecasters", time_budget, plan=plan)

        # Accumulated, not assigned, so several research reports still match the per-model bullet count.
        self._contributing_forecasters[qid_for_log] += n_valid

        # Read off each prediction's Model: prefix, not the roster, so a degraded run is never relabelled as full.
        survivor_names = [extract_model_display_name_from_reasoning(pred.reasoning) for pred in valid_predictions]
        survivor_models = sorted(filter(None, survivor_names))
        logger.info(
            "FORECASTERS_SURVIVED: question=%s survived=%d/%d models=%s",
            qid_for_log,
            n_valid,
            n_roster,
            ",".join(survivor_models) if survivor_models else "unknown",
        )

        # Binary members are floats by runner dispatch, so the cast is exact; an isinstance filter could drop one silently.
        if isinstance(question, BinaryQuestion):
            for marker in format_extreme_call_markers(
                qid_for_log,
                [
                    (name, cast(float, pred.prediction_value))
                    for name, pred in zip(survivor_names, valid_predictions, strict=True)
                ],
            ):
                logger.info(marker)

        self._schedule_shadow_arms(question, research, valid_predictions, plan)
        return await route_after_forecasts(
            self._pipeline,
            analyzer_llm=self._analyzer_llm,
            is_benchmarking=self.is_benchmarking,
            research_reports_per_question=self.research_reports_per_question,
            question=question,
            qid=qid_for_log,
            valid_predictions=valid_predictions,
            errors=errors,
            research=research,
            summary_report=summary_report,
            diagnostics_block=diagnostics_block,
            time_budget=time_budget,
        )

    def _schedule_shadow_arms(
        self,
        question: MetaculusQuestion,
        research: str,
        valid_predictions: list[ReasonedPrediction[Any]],
        plan: TierPlan | None,
    ) -> None:
        """Hand copies of the members' values to the shadow arms (background, never posting). Never raises."""
        if self._shadow_arms is None:
            return
        try:
            roster = self._roster_for(question.id_of_question)
            by_model = {llm.model.rsplit("/", 1)[-1]: llm for llm in roster}
            member_llms = [
                by_model.get(extract_model_display_name_from_reasoning(p.reasoning) or "", roster[i % len(roster)])
                for i, p in enumerate(valid_predictions)
            ]
            self._shadow_arms.schedule(
                question,
                research,
                list(valid_predictions),
                member_llms,
                tier=plan.tier.value if plan is not None else None,
                tier_est_usd=plan.est_cost_usd if plan is not None else 0.0,
            )
        except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: a shadow arm never touches the post
            logger.warning("SHADOW_ARM: question=%s schedule_error=%s", question.id_of_question, type(exc).__name__)

    async def _shadow_predict(
        self, question: MetaculusQuestion, research: str, llm: GeneralLlm
    ) -> ReasonedPrediction[Any]:
        """One member forecast for a shadow arm: the per-type runners, no notepad, no pipeline bookkeeping."""
        if isinstance(question, BinaryQuestion):
            return await self._run_forecast_on_binary(question, research, llm)
        if isinstance(question, MultipleChoiceQuestion):
            return await self._run_forecast_on_multiple_choice(question, research, llm)
        if isinstance(question, DateQuestion):
            return await self._run_forecast_on_date(question, research, llm)
        if isinstance(question, NumericQuestion):
            return await self._run_forecast_on_numeric(question, research, llm)
        raise ValueError(f"shadow arms do not handle {type(question).__name__}")

    async def _floor_forecast(
        self,
        question: MetaculusQuestion,
        research: str | None,
        reason: str,
        time_budget: QuestionTimeBudget | None,
        *,
        plan: TierPlan | None = None,
    ) -> ResearchWithPredictions[PredictionTypes]:
        """FLOOR (chair decision 5): one cheap luna call; the deterministic prior only if that fails.

        Returns ONE prediction registered for the base combine, so it publishes as-is through the
        normal aggregate -> comment -> publish path (and the final validator), without the
        single-survivor thin-publish floor a 1-of-N ensemble survivor gets.
        """
        qid = question.id_of_question
        self._floor_forecasts_used += 1
        # QA7 n1: the id goes to the private log only. The public console gets a counter, never the question id: a
        # floor line plus a later floor failure would tell an observer that the (public, fixed) prior was posted.
        logger.warning("FLOOR_FORECAST: question=%s reason=%s", qid, reason)
        logger.warning("FLOOR_USED: count=%d", self._floor_forecasts_used)
        if plan is None or plan.tier is not Tier.FLOOR:
            plan = self._governor.floor_plan(question, reason) if self._governor is not None else None
        research_text = research or ""
        prediction: ReasonedPrediction[PredictionTypes] | None = None
        credit_gone = self._governor is not None and self._governor.exhausted
        remaining = time_budget.remaining_s() if time_budget is not None else 180.0
        call_window = min(180.0, remaining - 30.0)
        if not credit_gone and call_window > 5.0:
            floor_llm = plan.forecaster_llms[0] if plan is not None and plan.forecaster_llms else FLOOR_LUNA_FORECASTER
            token = forecast_method.set("floor")
            try:
                prediction = await asyncio.wait_for(
                    self._make_prediction(question, research_text, floor_llm), timeout=call_window
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: the prior is the next rung
                logger.warning("FLOOR_FORECAST_LLM_FAILED: question=%s error=%s", qid, type(exc).__name__)
            finally:
                forecast_method.reset(token)
        if prediction is None:
            if not floor_prior_enabled():
                raise RuntimeError(f"Q {qid}: floor forecast failed and FLOOR_POST_PRIOR is off; question forfeited")
            logger.warning("FLOOR_PRIOR_POSTED: question=%s reason=%s", qid, reason)
            prediction = prior_prediction(question, reason)
        self._register_single_published(question)
        return ResearchWithPredictions(
            research_report=research_text or "_No research: floor forecast._",
            summary_report="_Floor forecast (cheapest model or fixed prior); see FORECASTS._",
            errors=[f"floor:{reason}"],
            predictions=[prediction],
        )

    @classmethod
    def _format_and_expand_research_summary(
        cls,
        report_number: int,
        report_type: type[ForecastReport],
        predicted_research: ResearchWithPredictions,
    ) -> str:
        text = super()._format_and_expand_research_summary(report_number, report_type, predicted_research)
        return format_research_summary_with_models(text, predicted_research.predictions)

    def _format_forecaster_rationales(
        self,
        report_number: int,
        researched_predictions: ResearchWithPredictions,
    ) -> str:
        return super()._format_forecaster_rationales(report_number, researched_predictions).lstrip()

    @override
    def _create_comment(
        self,
        question: MetaculusQuestion,
        research_prediction_collections: list[ResearchWithPredictions],
        aggregated_prediction: PredictionTypes,
        final_cost: float,
        time_spent_in_minutes: float,
    ) -> str:
        """The framework's comment layout, without its destructive size guard.

        ``ForecastBot._create_comment`` replaces a comment above 150,000 characters with its first
        2,000 characters, before ``_create_unified_explanation`` can run ``trim_comment``, which
        keeps every model's attribution and forecast. So this rebuilds the same sections and leaves
        all trimming to ``trim_comment``.
        """
        report_type = DataOrganizer.get_report_type_for_question_type(type(question))
        collections = list(enumerate(research_prediction_collections, start=1))
        combined_summaries = "\n".join(
            self._format_and_expand_research_summary(number, report_type, collection)
            for number, collection in collections
        )
        combined_research = "\n".join(
            self._format_main_research(number, collection) for number, collection in collections
        )
        combined_rationales = "\n".join(
            self._format_forecaster_rationales(number, collection) for number, collection in collections
        )
        metadata_disabled = "extra_metadata_in_explanation is disabled"
        show_metadata = self.extra_metadata_in_explanation
        metadata = clean_indents(
            f"""
            # SUMMARY
            *Question*: {question.question_text}
            *Final Prediction*: {report_type.make_readable_prediction(aggregated_prediction)}
            *Total Cost*: {f"${round(final_cost, 4)} (estimated)" if show_metadata else metadata_disabled}
            *Time Spent*: {f"{round(time_spent_in_minutes, 2)} minutes" if show_metadata else metadata_disabled}
            *LLMs*: `{self.make_llm_dict() if show_metadata else metadata_disabled}`
            *Bot Name*: {self.__class__.__name__ if show_metadata else metadata_disabled}
            """
        )
        return (
            f"{metadata}\n{combined_summaries}\n\n# RESEARCH\n{combined_research}\n\n"
            f"# FORECASTS\n{combined_rationales}\n"
        )

    @override
    def _create_unified_explanation(
        self,
        question: MetaculusQuestion,
        research_prediction_collections: list[ResearchWithPredictions],
        aggregated_prediction: PredictionTypes,
        final_cost: float,
        time_spent_in_minutes: float,
    ) -> str:
        base_text = super()._create_unified_explanation(
            question,
            research_prediction_collections,
            aggregated_prediction,
            final_cost,
            time_spent_in_minutes,
        )
        qid = question.id_of_question
        notes = self._comment_notes.pop(qid, []) if qid is not None else []
        if notes:
            base_text = f"{base_text}\n\n" + "\n".join(notes)
        stacker_outcome = self._pipeline.outcomes.pop(qid, None) if qid is not None else None
        stacker_skip_reason = self._pipeline.skip_reasons.pop(qid, None) if qid is not None else None
        # Fan-out count, not the collections' (a stacked publish holds one); docs/architecture.md "Ensemble-size disclosure".
        recorded_used = self._contributing_forecasters.pop(qid, None) if qid is not None else None
        n_used = (
            recorded_used
            if recorded_used is not None
            else sum(len(collection.predictions) for collection in research_prediction_collections)
        )
        plan = self._plans.pop(qid, None) if qid is not None else None
        if plan is not None and plan.tier is Tier.QUANT_ONLY:
            n_configured = 1
        elif plan is not None and plan.forecaster_llms:
            n_configured = len(plan.forecaster_llms)
        else:
            n_configured = len(self._forecaster_llms) or self.predictions_per_research_report
        return build_unified_explanation(
            base_text,
            question,
            self.aggregation_strategy,
            stacker_outcome,
            skip_reason=stacker_skip_reason,
            n_used=n_used,
            n_configured=n_configured,
        )

    def _prepare_peer_inputs(
        self, question: MetaculusQuestion, research: str, loop_result: ResearchLoopResult | None
    ) -> tuple[str, str | None, tuple[ImageView, ...]]:
        transcript = loop_result.peer_transcript if loop_result else ""
        briefing = loop_result.briefing if loop_result and loop_result.briefing is not None else research
        member_research = f"{briefing}\n\n---\n\n{transcript}" if transcript else research
        chart_b64 = self._pull_research_chart(question.id_of_question)
        return member_research, chart_b64, tuple(loop_result.peer_images) if loop_result else ()

    async def _prepare_forecast_tasks(
        self,
        question: MetaculusQuestion,
        time_budget: QuestionTimeBudget,
        plan: TierPlan | None = None,
    ) -> tuple[str, list[Coroutine[Any, Any, ReasonedPrediction[Any]]], ContinuationContext | None]:
        roster = list(plan.forecaster_llms) if plan is not None and plan.forecaster_llms else self._forecaster_llms
        # M3 (03c B3): the conventions check runs concurrently with research and never delays it.
        (research, loop_result), spec = await asyncio.gather(
            self.run_research_with_loop(question, time_budget=time_budget),
            self._run_m3(question, plan),
        )
        if spec is not None:
            # Forecasters see it ahead of the research; the comment carries it too (what the bot assumed).
            research = f"{spec.to_prompt_block()}\n\n{research}"
        context = loop_result.continuation_context if loop_result else None
        handed_off = False
        try:
            member_research, chart_b64, peer_images = self._prepare_peer_inputs(question, research, loop_result)
            tasks = [
                self._continuation_with_fallback(
                    question,
                    member_research,
                    llm,
                    context=context,
                    time_budget=time_budget,
                    chart_b64=chart_b64,
                    peer_images=peer_images,
                )
                if _can_continue(llm, context)
                else self._forecaster_with_soft_deadline(
                    question,
                    member_research,
                    llm,
                    qid=question.id_of_question,
                    chart_b64=chart_b64,
                    peer_images=peer_images,
                )
                for llm in roster
            ]
            # Generalized single-model fallback (03a 4.2(6)): a one-member tier with a fallback runs it on
            # failure or timeout. nostream's Mantic Opus -> Sol substitution is the same mechanism.
            fallback_llm: GeneralLlm | None = plan.fallback_llm if plan is not None else None
            marker = "SOLO_FALLBACK"
            if (
                fallback_llm is None
                and question_platform(question) == PLATFORM_MANTIC
                and len(roster) == 1
                and roster[0].model == OPUS_FORECASTER.model
            ):
                fallback_llm, marker = MANTIC_FALLBACK_FORECASTER, "MANTIC_SOLO_FALLBACK"
            if fallback_llm is not None and len(tasks) == 1:
                tasks = [
                    self._mantic_substitute(
                        tasks[0],
                        question,
                        member_research,
                        chart_b64=chart_b64,
                        time_budget=time_budget,
                        peer_images=peer_images,
                        fallback_llm=fallback_llm,
                        primary_model=roster[0].model,
                        marker=marker,
                    )
                ]
            handed_off = True
            return research, cast(list[Coroutine[Any, Any, ReasonedPrediction[Any]]], tasks), context

        finally:
            if not handed_off and context is not None:
                await context.cleanup()

    async def _run_m3(
        self, question: MetaculusQuestion, plan: TierPlan | None, *, allow_llm: bool | None = None
    ) -> ResolutionSpec | None:
        """The M3 spec (deterministic half always; the cheap LLM half when the governor allows). Never raises."""
        if not env_flag_enabled(M3_CHECKER_ENABLED_ENV):
            return None
        qid = question.id_of_question
        try:
            spec = await run_checker(
                QuestionView.from_question(question),
                _m3_llm_call,
                allow_llm=allow_llm if allow_llm is not None else (plan.m3_llm_allowed if plan is not None else True),
                timeout_s=M3_TIMEOUT_S,
            )
        except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: M3 never blocks a forecast
            logger.warning("M3_CHECK_FAILED: question=%s error=%s", qid, type(exc).__name__)
            return None
        if qid is not None:
            self._m3_specs[qid] = spec
            register_numeric_check(qid, lambda median, spec=spec: check_numeric_forecast(median, spec))
        logger.info(
            "M3_CHECK: question=%s llm_status=%s conflicts=%d warnings=%d",
            qid,
            spec.llm_status,
            len(spec.conflicts),
            len(spec.warnings),
        )
        return spec

    async def _mantic_substitute(
        self,
        primary: Coroutine[Any, Any, ReasonedPrediction[Any]],
        question: MetaculusQuestion,
        research: str,
        *,
        chart_b64: str | None,
        time_budget: QuestionTimeBudget,
        peer_images: tuple[ImageView, ...] = (),
        fallback_llm: GeneralLlm = MANTIC_FALLBACK_FORECASTER,
        primary_model: str | None = None,
        marker: str = "MANTIC_SOLO_FALLBACK",
    ) -> ReasonedPrediction[PredictionTypes]:
        task = asyncio.create_task(primary)
        try:
            try:
                result = (
                    await asyncio.wait_for(
                        asyncio.gather(task, return_exceptions=True),
                        timeout=max(0.0, time_budget.remaining_s() - MANTIC_FALLBACK_RESERVE_S),
                    )
                )[0]
                if not isinstance(result, BaseException):
                    return result
            except TimeoutError:
                if task.cancelled():
                    self._record_forecaster_drop(
                        model=primary_model or self._forecaster_llms[0].model,
                        qid=question.id_of_question,
                        cause=DROP_CAUSE_TIMEOUT_WALL_CLOCK,
                    )
            logger.warning("%s: question=%s", marker, question.id_of_question)
            RUN_STATUS.record_model_attempt(1)
            task_models = _forecaster_task_models.get()
            if task_models is not None:
                current_task = asyncio.current_task()
                assert current_task is not None
                task_models[current_task] = fallback_llm.model
            token = forecast_method.set("fallback")
            try:
                return await self._forecaster_with_soft_deadline(
                    question,
                    research,
                    fallback_llm,
                    qid=question.id_of_question,
                    chart_b64=chart_b64,
                    peer_images=peer_images,
                )
            finally:
                forecast_method.reset(token)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def _continuation_with_fallback(
        self,
        question: MetaculusQuestion,
        research: str,
        llm: GeneralLlm,
        *,
        context: ContinuationContext | None,
        time_budget: QuestionTimeBudget,
        chart_b64: str | None,
        peer_images: tuple[ImageView, ...] = (),
    ) -> ReasonedPrediction[PredictionTypes]:
        assert context is not None
        started = time.monotonic()

        async def attempt(
            member: GeneralLlm, text: str, method: str, deadline_s: float
        ) -> tuple[Any, BaseException | None]:
            async def predict() -> ReasonedPrediction[PredictionTypes]:
                token = forecast_method.set(method)
                try:
                    return await self._make_prediction(
                        question, text, member, chart_b64, peer_images=peer_images if method == "fallback" else ()
                    )
                finally:
                    forecast_method.reset(token)

            task = asyncio.create_task(predict())
            try:
                done, _ = await asyncio.wait({task}, timeout=max(0.0, deadline_s))
                if not done:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    return None, TimeoutError(f"{method} forecast timed out")
                error = task.exception()
                return (task.result(), None) if error is None else (None, error)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

        continuation_wall = min(FORECASTER_SOFT_DEADLINE / 2, time_budget.remaining_s())
        continuation = cast(
            GeneralLlm, ContinuationForecaster(llm.model, context, time.monotonic() + continuation_wall)
        )
        pointer = "Research is in the preceding conversation."
        cache_usage_token = continuation_cache_usage.set({"cache_read_tokens": 0, "cache_write_tokens": 0})
        try:
            prediction, error = await attempt(
                continuation, pointer, "continuation", min(continuation_wall, time_budget.remaining_s())
            )
        finally:
            continuation_cache_usage.reset(cache_usage_token)
        if error is None:
            return cast(ReasonedPrediction[PredictionTypes], prediction)
        logger.warning("Continuation forecast failed for %s: %s; trying a single call", llm.model, error)
        remaining = min(FORECASTER_SOFT_DEADLINE - (time.monotonic() - started), time_budget.remaining_s())
        prediction, error = await attempt(llm, research, "fallback", remaining)
        if error is not None:
            self._record_forecaster_drop(
                model=llm.model, qid=question.id_of_question, cause=DROP_CAUSE_CONTINUATION_FALLBACK
            )
            raise ContinuationFallbackError(f"Continuation and fallback failed for {llm.model}") from error
        return cast(ReasonedPrediction[PredictionTypes], prediction)

    async def _forecaster_with_soft_deadline(
        self,
        question: MetaculusQuestion,
        research: str,
        llm: GeneralLlm,
        *,
        qid: int | None,
        chart_b64: str | None = None,
        peer_images: tuple[ImageView, ...] = (),
    ) -> ReasonedPrediction[PredictionTypes]:
        """Run a single forecaster with FORECASTER_SOFT_DEADLINE.

        Why the deadline: a single stuck forecaster used to be able to hold a
        question for REASONING_MODEL_CONFIG's litellm timeout times its
        allowed_tries. This caps each forecaster at FORECASTER_SOFT_DEADLINE.

        On timeout: bumps _forecasters_dropped_count, logs a loud WARNING
        identifying the model + question, and re-raises TimeoutError so the
        caller's _gather_results_and_exceptions treats it like any other failed
        forecaster (dropped from the ensemble; the other models in the ensemble
        carry the question).

        ``chart_b64`` is the optional time-series-anchor chart image forwarded to
        the base runners; None (the default) when the chart flag is off.
        """
        start = time.monotonic()
        try:
            return await asyncio.wait_for(
                self._make_prediction(question, research, llm, chart_b64, peer_images=peer_images),
                timeout=FORECASTER_SOFT_DEADLINE,
            )
        except TimeoutError:
            elapsed = time.monotonic() - start
            self._record_forecaster_drop(model=llm.model, qid=qid, cause=DROP_CAUSE_TIMEOUT_SOFT_DEADLINE)
            logger.warning(
                "SOFT_DEADLINE: forecaster model=%s qid=%s exceeded %ds (elapsed=%.0fs); dropping this forecaster",
                llm.model,
                qid,
                FORECASTER_SOFT_DEADLINE,
                elapsed,
            )
            raise
        except Exception as exc:
            self._record_forecaster_drop(model=llm.model, qid=qid, cause=classify_raised_drop_cause(exc))
            raise

    async def _make_prediction(
        self,
        question: MetaculusQuestion,
        research: str,
        llm_to_use: GeneralLlm | None = None,
        chart_b64: str | None = None,
        *,
        peer_images: tuple[ImageView, ...] = (),
    ) -> ReasonedPrediction[PredictionTypes]:
        notepad = await self._get_notepad(question)
        notepad.total_predictions_attempted += 1

        actual_llm = llm_to_use if llm_to_use else self.get_llm("default", "llm")

        forecast_function: Callable[..., Coroutine[Any, Any, ReasonedPrediction[Any]]]
        if isinstance(question, BinaryQuestion):
            forecast_function = lambda q, r, llm: self._run_forecast_on_binary(  # noqa: E731
                q, r, llm, chart_b64, peer_images=peer_images
            )
        elif isinstance(question, MultipleChoiceQuestion):
            forecast_function = lambda q, r, llm: self._run_forecast_on_multiple_choice(  # noqa: E731
                q, r, llm, chart_b64, peer_images=peer_images
            )
        elif isinstance(question, NumericQuestion):
            forecast_function = lambda q, r, llm: self._run_forecast_on_numeric(  # noqa: E731
                q, r, llm, chart_b64, peer_images=peer_images
            )
        elif isinstance(question, DateQuestion):
            forecast_function = lambda q, r, llm: self._run_forecast_on_date(  # noqa: E731
                q, r, llm, chart_b64, peer_images=peer_images
            )
        elif isinstance(question, ConditionalQuestion):
            # forecast_questions filters these out; this backstops a caller that reaches _make_prediction directly.
            raise NotImplementedError(f"{type(question).__name__} is not supported by this bot")
        else:
            raise ValueError(f"Unknown question type: {type(question)}")

        prediction = await forecast_function(question, research, actual_llm)
        # Load-bearing: performance_analysis.parsing pulls per-model attribution from this "Model:" prefix.
        prediction.reasoning = f"Model: {actual_llm.model}\n\n{prediction.reasoning}"

        # No-ops when PROBABILISTIC_TOOLS_ENABLED is off (prod) or no block was emitted, so callers do not gate.
        computed_md = run_tools_for_forecaster(
            question=question,
            rationale=prediction.reasoning,
            forecaster_id=actual_llm.model,
        )
        if computed_md:
            prediction.reasoning = f"{prediction.reasoning}\n\n## Computed quantities\n{computed_md}"

        return ReasonedPrediction[PredictionTypes](
            prediction_value=prediction.prediction_value, reasoning=prediction.reasoning
        )

    # The PLR0917 noqa is permanent: forecasting-tools calls the first two params POSITIONALLY; the rest are ours.
    async def _aggregate_predictions(  # noqa: PLR0917  # signature is fixed by the ft base class, see comment above
        self,
        predictions: list[PredictionTypes],
        question: MetaculusQuestion,
        research: str | None = None,
        reasoned_predictions: list[ReasonedPrediction[PredictionTypes]] | None = None,
        aggregated_tool_output: str | None = None,
    ) -> PredictionTypes:
        aggregated = await self._aggregate_predictions_inner(
            predictions, question, research, reasoned_predictions, aggregated_tool_output
        )
        # QA1-17: the combine succeeded, so a failure from here to the POST is a comment-build failure.
        qid = getattr(question, "id_of_question", None)  # a spec'd test double may not carry it
        if qid in self._late_stage:
            self._late_stage[qid] = LATE_STAGE_COMMENT_BUILD
        return aggregated

    async def _aggregate_predictions_inner(  # noqa: PLR0917  # mirrors the ft-fixed signature above
        self,
        predictions: list[PredictionTypes],
        question: MetaculusQuestion,
        research: str | None,
        reasoned_predictions: list[ReasonedPrediction[PredictionTypes]] | None,
        aggregated_tool_output: str | None,
    ) -> PredictionTypes:
        if self.aggregation_strategy in (AggregationStrategy.STACKING, AggregationStrategy.CONDITIONAL_STACKING):
            if reasoned_predictions is None and research is None:
                aggregated = self._pipeline.base_combine(predictions, question)
            else:
                aggregated = await self._pipeline.stack_predictions(
                    predictions,
                    question,
                    research=research,
                    reasoned_predictions=reasoned_predictions,
                    aggregated_tool_output=aggregated_tool_output,
                )
        else:
            aggregated = self._pipeline.simple_combine(predictions, question)
        # The one seam every aggregation path returns through, so the tail floor and marker see the published CDF.
        if isinstance(aggregated, NumericDistribution):
            qid = question.id_of_question
            single_projection = self._single_projection.pop(qid, None) if qid is not None else None
            floored = repair_published_numeric(aggregated, question, single_projection=single_projection)
            if floored.actions:
                logger.info(format_numeric_repair_marker(qid, floored.actions))
            if qid is not None and single_projection is not None and single_projection.comment_note():
                self._comment_notes.setdefault(qid, []).append(single_projection.comment_note())
            method = NUMERIC_COMBINE_METHOD_UNRECORDED
            if question.id_of_question is not None:
                method = self._pipeline.numeric_combine_methods.pop(question.id_of_question, method)
            logger.info(
                format_numeric_aggregate_marker(
                    question_id=question.id_of_question,
                    qtype=numeric_qtype(numeric_view(question)),
                    cdf_size=floored.cdf_size,
                    out_of_range=floored.published,
                    out_of_range_raw=floored.raw,
                    tail_floor=floored.floor,
                    method=method,
                )
            )
            return floored.distribution
        return aggregated

    def _pull_research_chart(self, qid: int | None) -> str | None:
        """Pop the time-series-anchor chart image for this qid from the provider's
        per-session cache and return the base64 PNG (or None).

        Popping keeps the provider cache from growing across a batch; the returned
        value is handed straight down the fan-out. The chart-flag gate short-circuits
        the read when the feature is off (the default in prod), so a stale entry from
        an earlier flag-on run is never attached. matplotlib is NOT on the import path
        the module-level ``_session_charts`` import creates: it lives behind
        ``ts_chart``, which ``timeseries_anchor`` imports inside its own render guard,
        so a prod ``uv sync --no-dev`` install imports this fine.
        """
        if qid is None or not env_flag_enabled(TS_ANCHOR_CHART_ENABLED_ENV):
            return None
        return _session_charts.pop(qid, None)

    async def _run_forecast_on_binary(
        self,
        question: BinaryQuestion,
        research: str,
        llm_to_use: GeneralLlm | None = None,
        chart_b64: str | None = None,
        *,
        peer_images: tuple[ImageView, ...] = (),
    ) -> ReasonedPrediction[float]:
        return await run_binary_forecast(
            question,
            research,
            llm_to_use or self.get_llm("default", "llm"),
            self.get_llm("parser", "llm"),
            chart_b64=chart_b64,
            peer_images=peer_images,
        )

    async def _run_forecast_on_multiple_choice(
        self,
        question: MultipleChoiceQuestion,
        research: str,
        llm_to_use: GeneralLlm | None = None,
        chart_b64: str | None = None,
        *,
        peer_images: tuple[ImageView, ...] = (),
    ) -> ReasonedPrediction[PredictedOptionList]:
        return await run_mc_forecast(
            question,
            research,
            llm_to_use or self.get_llm("default", "llm"),
            self.get_llm("parser", "llm"),
            chart_b64=chart_b64,
            peer_images=peer_images,
        )

    async def _run_forecast_on_numeric(
        self,
        question: NumericQuestion,
        research: str,
        llm_to_use: GeneralLlm | None = None,
        chart_b64: str | None = None,
        *,
        peer_images: tuple[ImageView, ...] = (),
    ) -> ReasonedPrediction[NumericDistribution]:
        prediction, discrete_vote = await run_numeric_forecast(
            question,
            research,
            llm_to_use or self.get_llm("default", "llm"),
            self.get_llm("parser", "llm"),
            chart_b64=chart_b64,
            peer_images=peer_images,
        )
        qid = question.id_of_question
        if qid is not None and discrete_vote is not None:
            self._pipeline.discrete_integer_votes[qid].append(discrete_vote)
        return prediction

    async def _run_forecast_on_date(
        self,
        question: DateQuestion,
        research: str,
        llm_to_use: GeneralLlm | None = None,
        chart_b64: str | None = None,
        *,
        peer_images: tuple[ImageView, ...] = (),
    ) -> ReasonedPrediction[NumericDistribution]:
        """The date runner on the epoch-seconds axis; no discrete-integer vote, since snapping there is meaningless."""
        return await run_date_forecast(
            question,
            research,
            llm_to_use or self.get_llm("default", "llm"),
            self.get_llm("parser", "llm"),
            chart_b64=chart_b64,
            peer_images=peer_images,
        )
