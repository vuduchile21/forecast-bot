"""The private comment for a quant-only (or quant-led) forecast (03c C5 template).

Rendered only from fields the quant module computed: nothing is paraphrased by an LLM, so the
comment is truthful by construction. It is the prediction's reasoning, which ft's comment builder
publishes under FORECASTS; the first line is the ``Model: quant/<class>`` attribution prefix that
``performance_analysis.parsing`` reads.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _fmt(x: Any) -> str:
    if isinstance(x, float):
        return f"{x:.6g}"
    return str(x)


def render_quant_comment(fields: Mapping[str, Any], checklist: str | None) -> str:
    f = dict(fields)
    lines = [
        f"Model: quant/{f['series_class']}",
        "",
        f"*Method*: statistical series model (no LLM ensemble{f.get('method_note', '')})",
        "",
        "## Data",
        f"- Series: {f['series_id']} from {f['source_url']}",
        (
            f"- Last observation: {_fmt(f['last_value'])} {f['units']} at {f['last_obs_utc']} "
            f"(fetched {f['fetched_utc']}); {f['n_obs']} observations used, window {f['window_start']} "
            f"to {f['window_end']}"
        ),
        f"- Resolution reading: {f['resolution_reading']}; horizon {f['horizon_days']:.1f} days ({f['horizon_steps']})",
        "",
        "## Model",
        f"- {f['model_line']}",
    ]
    if f.get("quantiles"):
        q = f["quantiles"]
        lines.append(
            "- Quantiles (question units): " + " ".join(f"p{round(k * 100)}={_fmt(v)}" for k, v in sorted(q.items()))
        )
    if f.get("binary_line"):
        lines.append(f"- {f['binary_line']}")
    lines += [
        "",
        "## Adjustments",
        "- LLM event adjustment: none (no event calendar in v1)",
        f"- Fallbacks taken: {f.get('fallbacks') or 'none'}",
    ]
    if checklist:
        lines += ["", "## Resolution checklist", checklist]
    return "\n".join(lines)
