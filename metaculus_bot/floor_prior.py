"""The deterministic last-resort forecast (chair decision 5; 03a 3.6).

Posted only when even the one-call FLOOR forecast failed (key at $0, provider down) or the final
validator could not repair a forecast. Behind ``FLOOR_POST_PRIOR`` (default on). It carries no
information, so it usually scores below the field; it exists so a question is never left blank
when the plan says never skip.

- binary: 0.30 (about 70% of tournament binaries resolve No)
- multiple choice: uniform
- numeric / discrete / date: a smooth CDF across the range, server-legal, with the 0.05 tail
  beyond each open bound that the quant core's legalizer would give a flat model
"""

from __future__ import annotations

import numpy as np
from forecasting_tools import (
    BinaryQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    PredictedOption,
    PredictedOptionList,
    ReasonedPrediction,
)
from forecasting_tools.data_models.data_organizer import PredictionTypes
from forecasting_tools.data_models.questions import DateQuestion, NumericQuestion

from metaculus_bot.constants import FLOOR_BINARY_PRIOR, FLOOR_POST_PRIOR_ENV, env_flag_enabled
from metaculus_bot.numeric.date_axis import numeric_view
from metaculus_bot.numeric.grid_distribution import distribution_from_grid_cdf
from metaculus_bot.quant.core import legalize_cdf

PRIOR_MODEL_LABEL = "floor/prior"
PRIOR_OPEN_TAIL = 0.05


def floor_prior_enabled() -> bool:
    return env_flag_enabled(FLOOR_POST_PRIOR_ENV, default=True)


def prior_value(question: MetaculusQuestion) -> PredictionTypes:
    if isinstance(question, BinaryQuestion):
        return FLOOR_BINARY_PRIOR
    if isinstance(question, MultipleChoiceQuestion):
        n = len(question.options)
        return PredictedOptionList(
            predicted_options=[PredictedOption(option_name=o, probability=1.0 / n) for o in question.options]
        )
    if isinstance(question, (NumericQuestion, DateQuestion)):
        view = numeric_view(question)
        size = int(view.cdf_size)
        raw = np.linspace(0.0, 1.0, size)
        cdf = legalize_cdf(
            raw,
            open_lower=bool(view.open_lower_bound),
            open_upper=bool(view.open_upper_bound),
            tail_floor=PRIOR_OPEN_TAIL,
        )
        return distribution_from_grid_cdf(view, cdf)
    raise TypeError(f"no prior for {type(question).__name__}")


def prior_prediction(question: MetaculusQuestion, why: str) -> ReasonedPrediction[PredictionTypes]:
    reasoning = (
        f"Model: {PRIOR_MODEL_LABEL}\n\n"
        "Fallback forecast: no model forecast could be produced in time "
        f"({why}). This is a fixed, uninformed prior, posted so the question is not left blank."
    )
    return ReasonedPrediction[PredictionTypes](prediction_value=prior_value(question), reasoning=reasoning)
