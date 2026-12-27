"""The file the post tells people to copy."""

import importlib.util
import re
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

_PATH = Path(__file__).parents[1] / "examples" / "lookup_check.py"
_SPEC = importlib.util.spec_from_file_location("lookup_check", _PATH)
lookup_check = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lookup_check)

TODAY = date(2026, 12, 26)
USGS = "https://earthquake.usgs.gov/fdsnws/event/1/count?starttime={}&endtime={}"


@pytest.mark.parametrize(
    ("start", "end", "result", "status", "warned"),
    [
        ("2027-01-01", "2027-01-14", "0", "empty", True),
        ("2027-01-01", "2027-01-14", 0, "empty", True),
        ("2026-12-01", "2027-01-14", "3", "ok", True),
        ("2027-01-01", "2027-01-14", "x" * 500, "ok", True),
        ("2026-01-01", "2026-01-14", "5", "ok", False),
        ("2026-12-01", "2026-12-27", "4", "ok", False),
    ],
)
def test_check_dates(start, end, result, status, warned):
    got, text = lookup_check.check_dates(USGS.format(start, end), result, TODAY)
    assert got == status
    assert text.endswith(str(result))
    assert ("has not happened yet" in text) is warned


@pytest.mark.parametrize(("status", "failed"), [("ok", False), ("empty", True)])
def test_the_span_turns_red_only_when_the_lookup_said_nothing(status, failed):
    seen = {}
    span = SimpleNamespace(set_attribute=seen.__setitem__, status="ok")
    lookup_check.record_tool_outcome(span, status=status)
    assert (span.status == "error") is failed
    assert seen.get("error.type") == (status if failed else None)


def test_the_warning_is_the_one_that_was_tested():
    """The copy in examples/ and the bot's own fetch tool say the same thing."""
    bot = (Path(__file__).parents[1] / "metaculus_bot/research/agentic/tools.py").read_text()
    _, text = lookup_check.check_dates(USGS.format("2027-01-01", "2027-01-14"), "0", TODAY)
    for part in (
        "so some or all of that period has not happened yet",
        "is not evidence about those days",
        "Ask for past periods to get a base rate.",
    ):
        assert part in text
        assert part in re.sub(r'"\s*\n\s*f?"', "", bot)
