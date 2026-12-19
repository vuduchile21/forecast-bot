"""Final-QA fix 5: the loop's ``choose_mode`` runs ONE mode per poll, least recently run first, and re-polls
at once when another mode's batch had to wait. Runs the workflow's own bash function on a real plan file."""

from __future__ import annotations

import json
from pathlib import Path

from tests.loop_bash_harness import run_bash


def _plan(tmp_path: Path, **modes: list[int]) -> Path:
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "modes": {
                    m: {
                        "next_batch": ids,
                        "next_batch_safe": 0,
                        "deferred_to_next_poll": [],
                        "abandoned": [],
                        "unknown_alert": [],
                        "closing_soon_unforecast": [],
                    }
                    for m, ids in modes.items()
                }
            }
        )
    )
    return plan


def _choose(tmp_path: Path, plan: Path, last: dict[str, int]) -> dict[str, str]:
    cache = tmp_path / "cache"
    cache.mkdir(exist_ok=True)
    for mode, epoch in last.items():
        (cache / f"last_run_{mode}").write_text(str(epoch))
    out = run_bash(
        tmp_path,
        'more_waiting=false\nchoose_mode\necho "chosen=$chosen batch=$chosen_batch more=$more_waiting"',
        functions=("alert", "choose_mode"),
        env={"PLAN": str(plan), "CACHE_DIR": str(cache)},
    )
    return dict(kv.split("=", 1) for kv in out.split())


def test_the_least_recently_run_mode_goes_and_the_other_triggers_a_repoll(tmp_path: Path) -> None:
    plan = _plan(tmp_path, tournament=[1, 2], minibench=[3])
    got = _choose(tmp_path, plan, {"tournament": 200, "minibench": 100})
    assert got == {"chosen": "minibench", "batch": "3", "more": "true"}


def test_order_flips_with_the_last_run(tmp_path: Path) -> None:
    plan = _plan(tmp_path, tournament=[1, 2], minibench=[3])
    got = _choose(tmp_path, plan, {"tournament": 100, "minibench": 200})
    assert got == {"chosen": "tournament", "batch": "1,2", "more": "true"}


def test_one_mode_with_work_does_not_spin(tmp_path: Path) -> None:
    plan = _plan(tmp_path, tournament=[1], minibench=[])
    assert _choose(tmp_path, plan, {})["more"] == "false"


def _plan_with_closes(tmp_path: Path, **modes: tuple[list[int], str | None]) -> Path:
    plan = _plan(tmp_path, **{m: ids for m, (ids, _close) in modes.items()})
    data = json.loads(plan.read_text())
    for m, (_ids, close) in modes.items():
        data["modes"][m]["next_close"] = close
    plan.write_text(json.dumps(data))
    return plan


def test_qa5_n08_the_most_urgent_batch_goes_whatever_its_mode(tmp_path: Path) -> None:
    """One global urgency queue: MiniBench's post closing first beats a seasonal batch, even if seasonal ran last."""
    plan = _plan_with_closes(
        tmp_path,
        tournament=([1, 2], "2027-01-10T15:00:00+00:00"),
        minibench=([3], "2027-01-10T13:00:00+00:00"),
    )
    got = _choose(tmp_path, plan, {"tournament": 100, "minibench": 200})
    assert got == {"chosen": "minibench", "batch": "3", "more": "true"}
    plan = _plan_with_closes(
        tmp_path,
        tournament=([1, 2], "2027-01-10T12:30:00+00:00"),
        minibench=([3], "2027-01-10T13:00:00+00:00"),
    )
    assert _choose(tmp_path, plan, {"tournament": 300, "minibench": 100})["chosen"] == "tournament"


def test_qa5_n08_a_batch_without_a_close_time_goes_last(tmp_path: Path) -> None:
    plan = _plan_with_closes(tmp_path, tournament=([1], None), minibench=([3], "2099-01-01T00:00:00+00:00"))
    assert _choose(tmp_path, plan, {"tournament": 0, "minibench": 999})["chosen"] == "minibench"
