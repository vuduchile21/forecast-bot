"""Final-QA fix 1: degraded forecasting opens an alert issue, one open issue per condition.

Before: GOV_CREDIT_EXHAUSTED, FLOOR_PRIOR_POSTED, a run full of FLOOR forecasts and the donated balance
under its floor reached the owner only as a ``::warning`` in a log nobody reads. Now the run-log scanner
turns each into an alert line, and the loop's ``alert`` keeps one open issue per condition with one
comment per dedup key, across runs.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.loop_bash_harness import REPO, gh_calls, loop_script, run_bash

sys.path.insert(0, str(REPO / ".github" / "scripts"))

from loop_alerts import main as alerts_main
from loop_alerts import scan_run

NOW = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)
P = "2027-01-10 12:00:00,000 - metaculus_bot.forecaster - WARNING - "


def _conds(alerts: list[tuple[str, str, str]]) -> list[str]:
    return [a[0] for a in alerts]


class TestScanRun:
    def test_a_clean_run_raises_nothing(self) -> None:
        lines = [P + "PUBLISH_STATUS: post=1 question=2 forecast=ok comment=ok"]
        assert scan_run(lines, "tournament", floor_threshold=2, now=NOW) == []

    def test_credit_exhaustion_alerts(self) -> None:
        lines = [P + "GOV_CREDIT_EXHAUSTED: reason=credit_failure; every later question this run uses the FLOOR tier"]
        alerts = scan_run(lines, "tournament", floor_threshold=2, now=NOW)
        assert _conds(alerts) == ["gov-credit-exhausted"]
        assert alerts[0][1] == "gov-credit-exhausted-20270110", "one comment per condition per day"

    def test_the_prior_posted_alerts_with_a_count_only(self) -> None:
        """QA6 m2: the public issue never names a question that got the (public) fixed prior."""
        lines = [P + "FLOOR_PRIOR_POSTED: question=7 reason=x", P + "FLOOR_PRIOR_POSTED: question=5 reason=y"]
        alerts = scan_run(lines, "tournament", floor_threshold=2, now=NOW)
        assert _conds(alerts) == ["floor-prior-posted"]
        _cond, key, msg = alerts[0]
        assert "2 question(s)" in msg
        assert not any(i in key + msg for i in ("=5", "=7", " 5,", "5,7"))

    @pytest.mark.parametrize(("n", "alerted"), [(2, False), (3, True)])
    def test_floor_forecasts_alert_only_above_the_threshold(self, n: int, alerted: bool) -> None:
        lines = [P + f"FLOOR_FORECAST: question={q} reason=time_budget_thin" for q in range(n)]
        lines += [P + "FLOOR_FORECAST: question=0 reason=again"]  # one question counted once
        alerts = scan_run(lines, "tournament", floor_threshold=2, now=NOW)
        assert ("floor-forecasts" in _conds(alerts)) is alerted

    def test_the_donated_balance_under_its_floor_alerts(self) -> None:
        lines = [P + "CREDIT_FLOOR_BREACH: key=donated remaining=12.00 floor=100.00 — donated OpenRouter ..."]
        alerts = scan_run(lines, "tournament", floor_threshold=2, now=NOW)
        assert _conds(alerts) == ["credit-floor"]
        assert "12.00" not in alerts[0][2], "the alert is value-free"

    def test_no_alert_carries_a_value_or_re_forecast_advice(self) -> None:
        lines = [
            P + "GOV_CREDIT_EXHAUSTED: reason=credit_failure; every later question this run uses the FLOOR tier",
            P + "FLOOR_PRIOR_POSTED: question=7 reason=x p=0.61",
            *(P + f"FLOOR_FORECAST: question={q} reason=r" for q in range(5)),
            P + "NEVER_SKIP_LATE: post=17 question=7 stage=aggregation error=ValueError action=floor",
        ]
        for _cond, _key, msg in scan_run(lines, "tournament", floor_threshold=2, now=NOW):
            assert "0.61" not in msg
            assert "--force-posts" not in msg
            assert "re-forecast" not in msg.lower()


class TestLateLayerAlertNamesTheAction:
    """Final-QA minor: the NEVER_SKIP_LATE alert says what was actually posted."""

    @pytest.mark.parametrize(
        ("action", "says"),
        [
            ("floor", "floor forecast was posted"),
            ("prior", "prior"),
            ("prior_disabled", "NOTHING was posted"),
            ("none_no_time", "NOTHING was posted"),
        ],
    )
    def test_each_action(self, action: str, says: str) -> None:
        lines = [P + f"NEVER_SKIP_LATE: post=17 question=7 stage=aggregation error=ValueError action={action}"]
        alerts = scan_run(lines, "tournament", floor_threshold=2, now=NOW)
        assert _conds(alerts) == ["never-skip-late"]
        assert says in alerts[0][2]

    def test_the_last_line_per_post_wins(self) -> None:
        # The layer logs action=floor, then action=prior when the floor rung failed.
        lines = [
            P + "NEVER_SKIP_LATE: post=17 question=7 stage=aggregation error=ValueError action=floor",
            P + "NEVER_SKIP_LATE: post=17 question=7 stage=aggregation error=ValueError action=prior_disabled",
        ]
        alerts = scan_run(lines, "tournament", floor_threshold=2, now=NOW)
        assert len(alerts) == 1
        assert "NOTHING was posted" in alerts[0][2]


def test_the_cli_prints_tab_separated_lines(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "run.log"
    log.write_text(P + "FLOOR_PRIOR_POSTED: question=7 reason=x\n")
    assert alerts_main(["scan-run", "--log", str(log), "--mode", "tournament"]) == 0
    cond, _key, msg = capsys.readouterr().out.strip().split("\t")
    assert cond == "floor-prior-posted"
    assert "7" not in msg
    assert msg


def test_the_loop_feeds_every_bot_run_log_to_the_scanner() -> None:
    script = loop_script()
    run_bot = script[script.index("run_bot() {") :]
    assert 'loop_alerts.py scan-run --log "$log"' in run_bot
    assert "alert_lines <" in run_bot


class TestOneOpenIssuePerCondition:
    """The bash ``alert`` itself, against a fake gh."""

    def test_no_open_issue_creates_one_titled_by_condition(self, tmp_path: Path) -> None:
        run_bash(tmp_path, 'alert "k1" "msg one" gov-credit-exhausted', functions=("alert",))
        creates = [c for c in gh_calls(tmp_path) if c.startswith("issue create")]
        assert len(creates) == 1
        assert "--title forecast-loop alert: gov-credit-exhausted" in creates[0]
        assert "<!-- alert-key: k1 -->" in creates[0]

    def test_an_open_issue_for_the_condition_gets_a_comment_not_a_new_issue(self, tmp_path: Path) -> None:
        (tmp_path / "issues.json").write_text(
            json.dumps(
                [
                    {"number": 4, "title": "forecast-loop alert"},
                    {"number": 9, "title": "forecast-loop alert: gov-credit-exhausted"},
                ]
            )
        )
        (tmp_path / "issue_9.json").write_text(json.dumps({"body": "old <!-- alert-key: k0 -->", "comments": []}))
        run_bash(tmp_path, 'alert "k1" "msg" gov-credit-exhausted', functions=("alert",))
        calls = gh_calls(tmp_path)
        assert not [c for c in calls if c.startswith("issue create")]
        assert [c for c in calls if c.startswith("issue comment 9 ")]

    def test_a_key_already_on_the_issue_is_not_commented_again_next_run(self, tmp_path: Path) -> None:
        (tmp_path / "issues.json").write_text(json.dumps([{"number": 9, "title": "forecast-loop alert: credit-floor"}]))
        (tmp_path / "issue_9.json").write_text(
            json.dumps({"body": "x", "comments": [{"body": "y\n<!-- alert-key: credit-floor-20270110 -->"}]})
        )
        run_bash(tmp_path, 'alert "credit-floor-20270110" "msg" credit-floor', functions=("alert",))
        calls = gh_calls(tmp_path)
        assert not [c for c in calls if c.startswith(("issue create", "issue comment"))]

    def test_another_conditions_issue_does_not_absorb_this_one(self, tmp_path: Path) -> None:
        (tmp_path / "issues.json").write_text(json.dumps([{"number": 9, "title": "forecast-loop alert: credit-floor"}]))
        run_bash(tmp_path, 'alert "k" "msg" floor-prior-posted', functions=("alert",))
        creates = [c for c in gh_calls(tmp_path) if c.startswith("issue create")]
        assert len(creates) == 1
        assert "floor-prior-posted" in creates[0]

    def test_one_key_alerts_once_per_run(self, tmp_path: Path) -> None:
        run_bash(tmp_path, 'alert "k" "m" c\nalert "k" "m" c', functions=("alert",))
        assert len([c for c in gh_calls(tmp_path) if c.startswith("issue create")]) == 1

    def test_scanner_lines_reach_alert(self, tmp_path: Path) -> None:
        log = tmp_path / "run.log"
        log.write_text(P + "FLOOR_PRIOR_POSTED: question=7 reason=x\n")
        body = (
            f'alert_lines < <(python3 {REPO}/.github/scripts/loop_alerts.py scan-run --log "{log}" '
            "--mode tournament --floor-threshold 2)"
        )
        run_bash(tmp_path, body, functions=("alert", "alert_lines"))
        creates = [c for c in gh_calls(tmp_path) if c.startswith("issue create")]
        assert len(creates) == 1
        assert "forecast-loop alert: floor-prior-posted" in creates[0]
