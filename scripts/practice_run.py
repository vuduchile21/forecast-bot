"""Run the real research loop and forecaster on one practice question, traced in Sentry.

Practice questions are written here, not taken from a live tournament, so nothing about an open question is exposed.
Nothing is published to Metaculus. The model is whatever OPENROUTER_API_BASE serves (a local llama-server in CI), so
a run costs nothing.

    uv run python -m scripts.practice_run --question treasury
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import time
from datetime import UTC, datetime

import sentry_sdk
from forecasting_tools import BinaryQuestion, NumericQuestion
from openai import OpenAIError

from metaculus_bot.agent_tracing import conversation, init_tracing
from metaculus_bot.forecaster import ContinuationForecaster
from metaculus_bot.llm_transport import install_transport_guard
from metaculus_bot.numeric.utils import bound_messages
from metaculus_bot.prompts import binary_prompt, numeric_prompt
from metaculus_bot.research.agentic_gap_fill import run_gap_fill_v2
from metaculus_bot.structured_output_schema import parse_structured_block

logger = logging.getLogger("practice_run")

_OPENS = datetime(2026, 12, 25, tzinfo=UTC)
_CLOSES = datetime(2027, 1, 4, tzinfo=UTC)


def _binary(post_id: int, text: str, criteria: str, resolves: datetime) -> BinaryQuestion:
    return BinaryQuestion(
        question_text=text,
        id_of_post=post_id,
        id_of_question=post_id,
        resolution_criteria=criteria,
        fine_print="",
        scheduled_resolution_time=resolves,
        open_time=_OPENS,
        close_time=_CLOSES,
    )


def _numeric(
    post_id: int, text: str, criteria: str, resolves: datetime, *, low: float, high: float, unit: str
) -> NumericQuestion:
    return NumericQuestion(
        question_text=text,
        id_of_post=post_id,
        id_of_question=post_id,
        resolution_criteria=criteria,
        fine_print="",
        scheduled_resolution_time=resolves,
        lower_bound=low,
        upper_bound=high,
        open_lower_bound=low != 0,
        open_upper_bound=True,
        zero_point=None,
        unit_of_measure=unit,
        open_time=_OPENS,
        close_time=_CLOSES,
    )


def _test_questions() -> dict[str, BinaryQuestion | NumericQuestion]:
    """The eight questions of the pre-registered test: docs/source_check_test.md. Not run before it was committed."""
    return {
        "unemployment": _numeric(
            900101,
            "What will the US unemployment rate be for December 2026?",
            "Resolves to the seasonally adjusted US unemployment rate for December 2026, in percent, as first published "
            "by the Bureau of Labor Statistics on January 8, 2027.",
            datetime(2027, 1, 9, tzinfo=UTC),
            low=2.0,
            high=7.0,
            unit="%",
        ),
        "measles": _numeric(
            900102,
            "How many confirmed US measles cases for 2026 will the CDC report as of January 14, 2027?",
            "Resolves to the total number of confirmed measles cases in the United States in calendar year 2026, as "
            "shown on the CDC page 'Measles Cases and Outbreaks' on January 15, 2027.",
            datetime(2027, 1, 16, tzinfo=UTC),
            low=0,
            high=20000,
            unit="cases",
        ),
        "chess": _numeric(
            900103,
            "What will Magnus Carlsen's classical FIDE rating be on the January 2027 list?",
            "Resolves to Magnus Carlsen's standard (classical) rating on the FIDE rating list for January 2027.",
            datetime(2027, 1, 5, tzinfo=UTC),
            low=2700,
            high=2900,
            unit="rating points",
        ),
        "boxoffice": _numeric(
            900104,
            "What will the total US and Canada box office of Avengers: Doomsday be through January 3, 2027?",
            "Resolves to the cumulative domestic (US and Canada) gross of Avengers: Doomsday through Sunday, "
            "January 3, 2027, in millions of US dollars, according to Box Office Mojo.",
            datetime(2027, 1, 6, tzinfo=UTC),
            low=0,
            high=1200,
            unit="$ million",
        ),
        "bankrate": _binary(
            900105,
            "Will the Bank of England raise Bank Rate at the meeting it announces on February 4, 2027?",
            "Resolves Yes if the Monetary Policy Committee announces on February 4, 2027 a Bank Rate higher than the "
            "rate in force the day before.",
            datetime(2027, 2, 5, tzinfo=UTC),
        ),
        "newglenn": _binary(
            900106,
            "Will a New Glenn rocket launch between January 1 and January 31, 2027?",
            "Resolves Yes if a Blue Origin New Glenn rocket lifts off from its launch pad between January 1 and "
            "January 31, 2027, whether or not the mission succeeds.",
            datetime(2027, 2, 1, tzinfo=UTC),
        ),
        "elnino": _binary(
            900107,
            "Will an El Nino Advisory be in effect in the ENSO discussion NOAA issues in February 2027?",
            "Resolves Yes if the ENSO Diagnostic Discussion that NOAA's Climate Prediction Center issues in February "
            "2027 gives the ENSO Alert System Status as El Nino Advisory.",
            datetime(2027, 2, 15, tzinfo=UTC),
        ),
        "goldenglobe": _binary(
            900108,
            "Will The Odyssey win the Golden Globe for Best Motion Picture - Drama on January 10, 2027?",
            "Resolves Yes if The Odyssey wins Best Motion Picture - Drama at the 84th Golden Globe Awards.",
            datetime(2027, 1, 11, tzinfo=UTC),
        ),
    }


def practice_questions() -> dict[str, BinaryQuestion | NumericQuestion]:
    return {
        "treasury": _numeric(
            900001,
            "What will the 10-year US Treasury constant maturity yield be on January 8, 2027?",
            "Resolves to the value of FRED series DGS10 for January 8, 2027, in percent.",
            datetime(2027, 1, 11, tzinfo=UTC),
            low=3.0,
            high=6.0,
            unit="%",
        ),
        "starship": _binary(
            900002,
            "Will SpaceX launch a Starship vehicle between January 1 and January 31, 2027?",
            "Resolves Yes if a Starship/Super Heavy stack lifts off between January 1 and January 31, 2027 (UTC), "
            "as reported by SpaceX or credible news coverage.",
            datetime(2027, 2, 1, tzinfo=UTC),
        ),
        "quakes": _numeric(
            900003,
            "How many earthquakes of magnitude 6.0 or higher will occur worldwide from January 1 to January 14, 2027?",
            "Resolves to the count returned by the USGS earthquake catalog (earthquake.usgs.gov/fdsnws/event/1/count) "
            "for magnitude 6.0 and above, January 1 to January 14, 2027 inclusive, UTC.",
            datetime(2027, 1, 16, tzinfo=UTC),
            low=0.0,
            high=20.0,
            unit="earthquakes",
        ),
        "shutdown": _binary(
            900004,
            "Will a lapse in US federal appropriations begin between January 1 and February 15, 2027?",
            "Resolves Yes if any federal agency enters a funding lapse that starts between January 1 and "
            "February 15, 2027, according to the US Office of Personnel Management or credible news coverage.",
            datetime(2027, 2, 16, tzinfo=UTC),
        ),
        "mortgage": _numeric(
            900005,
            "What will the average US 30-year fixed mortgage rate be in the week ending January 14, 2027?",
            "Resolves to the value of FRED series MORTGAGE30US for January 14, 2027, in percent.",
            datetime(2027, 1, 15, tzinfo=UTC),
            low=4.0,
            high=9.0,
            unit="%",
        ),
        "gasoline": _numeric(
            900006,
            "What will the US average retail price of regular gasoline be on January 11, 2027?",
            "Resolves to the value of FRED series GASREGW for January 11, 2027, in dollars per gallon.",
            datetime(2027, 1, 13, tzinfo=UTC),
            low=1.5,
            high=6.0,
            unit="$/gallon",
        ),
        "kilauea": _binary(
            900007,
            "Will the USGS report lava fountaining at the summit of Kilauea between January 5 and January 18, 2027?",
            "Resolves Yes if a Hawaiian Volcano Observatory notice reports lava fountaining in Halemaumau crater that "
            "occurred between January 5 and January 18, 2027 (HST).",
            datetime(2027, 1, 20, tzinfo=UTC),
        ),
        "bigquake": _binary(
            900008,
            "Will an earthquake of magnitude 7.0 or higher occur anywhere from January 5 to January 18, 2027?",
            "Resolves Yes if the USGS earthquake catalog lists at least one event of magnitude 7.0 or higher from "
            "January 5 to January 18, 2027 inclusive, UTC.",
            datetime(2027, 1, 20, tzinfo=UTC),
        ),
        # The fifth test: docs/source_check_test_5.md. Two other databases that answer 0 for days ahead.
        "trials": _numeric(
            900201,
            "How many studies will ClinicalTrials.gov first post from January 1 to January 14, 2027?",
            "Resolves to totalCount from the ClinicalTrials.gov API (clinicaltrials.gov/api/v2/studies?countTotal=true"
            "&filter.advanced=AREA[StudyFirstPostDate]RANGE[start,end]) for January 1 to January 14, 2027 inclusive.",
            datetime(2027, 1, 16, tzinfo=UTC),
            low=0.0,
            high=5000.0,
            unit="studies",
        ),
        "crossref": _numeric(
            900202,
            "How many records will be created in Crossref from January 1 to January 14, 2027?",
            "Resolves to total-results from the Crossref API (api.crossref.org/works?rows=0"
            "&filter=from-created-date:start,until-created-date:end) for January 1 to January 14, 2027 inclusive.",
            datetime(2027, 1, 16, tzinfo=UTC),
            low=0.0,
            high=1000000.0,
            unit="records",
        ),
        **_test_questions(),
    }


def _forecast_prompt(question: BinaryQuestion | NumericQuestion) -> str:
    pointer = "Research is in the preceding conversation."
    if isinstance(question, BinaryQuestion):
        return binary_prompt(question, pointer)
    upper, lower = bound_messages(question, stated_tail_fields=True)
    return numeric_prompt(question, pointer, lower, upper)


def _tool_statuses(transcript: list[dict[str, object]]) -> list[tuple[str, str]]:
    found = []
    for message in transcript:
        if message.get("role") == "tool":
            match = re.search(r"^status: (\S+)", str(message.get("content")), re.MULTILINE)
            found.append((str(message.get("name")), match.group(1) if match else "ok"))
    return found


def _print_exchanges(transcript: list[dict[str, object]]) -> None:
    """What the agent wrote and the start of what it was given, so a run can be audited without Sentry access."""
    for message in transcript[2:]:
        limit = 1500 if message.get("role") == "tool" else 20_000
        said = {key: message[key] for key in ("role", "name", "content", "tool_calls") if message.get(key)}
        print("PRACTICE_MESSAGE " + json.dumps(said, default=str)[:limit], flush=True)


async def run_one(name: str) -> bool:
    """True when the agent really made model calls. The bot soft-fails, so a dead run otherwise exits 0."""
    question = practice_questions()[name]
    arm, seed = os.getenv("PRACTICE_ARM", "after"), os.getenv("PRACTICE_SEED", "1")
    started = time.monotonic()
    with (
        conversation(f"{name}-{arm}-s{seed}-{os.getenv('GITHUB_RUN_ID', 'local')}"),
        sentry_sdk.start_span(
            name=f"forecast_question {name}",
            parent_span=None,
            attributes={
                "sentry.op": "function",
                "bot.question": name,
                "bot.arm": arm,
                "bot.seed": seed,
                "bot.question_type": type(question).__name__,
            },
        ) as root,
    ):
        research = await run_gap_fill_v2(question, "", is_benchmarking=False)
        loop = research.research_loop_result
        payload = research.archive_payload or {}
        context = loop.continuation_context if loop else None
        block = None
        if loop is not None and context is not None:
            root.set_attribute("bot.research_exit", loop.exit_cause)
            try:
                forecaster = ContinuationForecaster(context.driver_model, context, time.monotonic() + 1200)
                reply = await forecaster.invoke(_forecast_prompt(question))
                kind = "binary" if isinstance(question, BinaryQuestion) else "numeric"
                block = parse_structured_block(reply, kind)
            except (OpenAIError, TimeoutError, ValueError, RuntimeError):
                # The research half is still a result.
                logger.exception("PRACTICE_FORECAST_FAILED: question=%s", name)
            finally:
                await context.cleanup()
        root.set_attribute("bot.forecast_parsed", block is not None)
        trace_id = root.trace_id
    telemetry = payload.get("telemetry", {})
    summary = {
        "question": name,
        "arm": arm,
        "seed": seed,
        "draft_sources": telemetry.get("draft_sources"),
        "final_sources": telemetry.get("final_sources"),
        "dated_ahead": telemetry.get("sources_dated_ahead"),
        "date_not_seen": telemetry.get("sources_date_not_seen"),
        "evidence_calls": telemetry.get("evidence_calls"),
        "trace_id": trace_id,
        "wall_s": round(time.monotonic() - started, 1),
        "research_exit": loop.exit_cause if loop else "none",
        "tools": _tool_statuses(payload.get("transcript", [])),
        "usage": telemetry.get("per_call_usage", []),
        "forecast": block.model_dump(mode="json") if block is not None else None,
    }
    print("PRACTICE_SUMMARY " + json.dumps(summary, default=str), flush=True)
    _print_exchanges(payload.get("transcript", []))
    print("PRACTICE_REPORT\n" + (loop.findings if loop else ""), flush=True)
    return bool(summary["usage"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", choices=sorted(practice_questions()), required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    tracing = init_tracing(environment=os.getenv("SENTRY_ENVIRONMENT", "practice"))
    logger.info("tracing=%s", "on" if tracing else "off (no SENTRY_DSN)")
    install_transport_guard()
    try:
        did_work = asyncio.run(run_one(args.question))
    finally:
        sentry_sdk.flush(timeout=30)
    if not did_work:
        raise SystemExit("the agent made no model call")


if __name__ == "__main__":
    main()
