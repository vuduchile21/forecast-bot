"""Season end-date validation (chair decisions 14 and 16; QA1-02, QA1-03, QA3-M2).

The seasonal slug and its end date are repo variables. Left stale (the fall values kept into spring),
two things go wrong silently: the poll lists an empty tournament, and the cost governor reads
``days_left == 0`` and spends the whole balance over the handful of questions open right now.

``season_end_status`` classifies the resolved (slug, end date) pair:

- ``ok``: parseable, not in the past, and consistent with the season and year the slug names.
- ``missing``: no end date, or one that is not an ISO date.
- ``passed``: the end date is before today (UTC).
- ``mismatch``: the slug names a season/year whose window does not contain the end date
  (for example ``spring-futureeval-2027`` with the fall end ``2027-01-06``).

Anything but ``ok`` is "stale": the governor then paces over a full assumed season and caps the tier
at LEAN, and the forecast loop opens an alert issue. Stdlib only, so the loop can run it directly:

    python -m metaculus_bot.season_check <slug> <end-date>    # prints the status, exit 0
"""

from __future__ import annotations

import re
import sys
from datetime import UTC, date, datetime

SEASON_OK = "ok"
SEASON_MISSING = "missing"
SEASON_PASSED = "passed"
SEASON_MISMATCH = "mismatch"

_YEAR_RE = re.compile(r"(?<!\d)(20\d{2})(?!\d)")


def _season_window(season: str, year: int) -> tuple[date, date] | None:
    """The span a season's LAST forecasting day may plausibly fall in, for a slug naming ``year``."""
    if season == "spring":
        return date(year, 3, 1), date(year, 8, 31)
    if season == "summer":
        return date(year, 6, 1), date(year, 11, 30)
    if season in ("fall", "autumn"):
        return date(year, 9, 1), date(year + 1, 3, 31)
    if season == "winter":
        return date(year - 1, 12, 1), date(year, 5, 31)
    return None


def slug_matches_end(slug: str | None, end: date) -> bool:
    """False only when the slug names a year (and season) that the end date cannot belong to."""
    if not slug:
        return True
    lowered = slug.lower()
    years = [int(y) for y in _YEAR_RE.findall(lowered)]
    if not years:
        return True
    year = years[-1]
    for season in ("spring", "summer", "fall", "autumn", "winter"):
        if season in lowered:
            window = _season_window(season, year)
            assert window is not None
            return window[0] <= end <= window[1]
    return end.year in (year, year + 1)


def parse_end(end_raw: str | None) -> date | None:
    if not end_raw or not end_raw.strip():
        return None
    try:
        return date.fromisoformat(end_raw.strip())
    except ValueError:
        return None


def season_end_status(slug: str | None, end_raw: str | None, today: date | None = None) -> str:
    end = parse_end(end_raw)
    if end is None:
        return SEASON_MISSING
    today = today or datetime.now(UTC).date()
    if end < today:
        return SEASON_PASSED
    if not slug_matches_end(slug, end):
        return SEASON_MISMATCH
    return SEASON_OK


def main(argv: list[str]) -> int:
    slug = argv[1] if len(argv) > 1 else ""
    end_raw = argv[2] if len(argv) > 2 else ""
    print(season_end_status(slug, end_raw))  # noqa: T201  # the forecast loop reads this from stdout
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
