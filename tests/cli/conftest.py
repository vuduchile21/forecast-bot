"""QA5 N-14 / QA1-06 residual: --mode mantic is hard-disabled (it spends personal keys by design), so the tests of
its CLI wiring no longer run. tests/test_qa5r2_n14_donated_key_only.py checks that it refuses to start."""

from __future__ import annotations

import pytest

# tests that drive cli.main / _configure_process in --mode mantic
_MANTIC_RUNS: dict[str, tuple[str, ...]] = {
    "test_cli_mantic.py": (
        "TestManticClientWiring",
        "test_mantic_mode_",
        "[mantic]",
        "test_the_flag_reaches_the_filter_through_main",
    ),
    "test_cli_persisted_state.py": ("test_a_mantic_run_",),
    "test_cli_season_guards.py": ("TestCliManticStaleSlugExit",),
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    skip = pytest.mark.skip(reason="--mode mantic is hard-disabled in this fork (QA5 N-14)")
    for item in items:
        if any(marker in item.nodeid for marker in _MANTIC_RUNS.get(item.path.name, ())):
            item.add_marker(skip)
