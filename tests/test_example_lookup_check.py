"""The file the post tells people to copy."""

import importlib.util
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
        ("2026-12-01", "2027-01-14", "3", "ok", True),
        ("2027-01-01", "2027-01-14", "x" * 500, "ok", True),
        ("2026-01-01", "2026-01-14", "5", "ok", False),
        ("2026-12-01", "2026-12-27", "4", "ok", False),
    ],
)
def test_check_dates(start, end, result, status, warned):
    got, text = lookup_check.check_dates(USGS.format(start, end), result, TODAY)
    assert got == status
    assert text.endswith(result)
    assert ("hasn't happened yet" in text) is warned


@pytest.mark.parametrize(("status", "failed"), [("ok", False), ("empty", True)])
def test_the_span_turns_red_only_when_the_lookup_said_nothing(status, failed):
    seen = {}
    span = SimpleNamespace(set_attribute=seen.__setitem__, status="ok")
    lookup_check.record_tool_outcome(span, status=status)
    assert (span.status == "error") is failed
    assert seen.get("error.type") == (status if failed else None)
