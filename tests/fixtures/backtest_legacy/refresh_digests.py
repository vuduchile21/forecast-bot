"""Refresh the legacy backtest fixtures' prompt digests after a production-prompt change (edges-2).

The fixtures save each call's prompt SHA-256; the backtest refuses to reuse a saved call whose prompt changed,
which is right for a real run dir. The fixture runs exercise the reuse machinery, so after an intended prompt
change their digests are re-derived with the runner's own request builders and swapped in place. Replies,
scores and every other field are unchanged. Run from the repo root: uv run python <this file>.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from metaculus_bot.backtest.experiments.cross_pollination import CROSS_POLLINATION
from metaculus_bot.backtest.experiments.prompt_trim import PROMPT_TRIM
from metaculus_bot.backtest.legacy import convert_legacy_run
from metaculus_bot.backtest.manifest import build_contexts, load_manifest
from metaculus_bot.backtest.models import CHEAP_MODELS
from metaculus_bot.backtest.run_dir import load_rows, row_key
from metaculus_bot.backtest.runner import ArmSkip, _parents, _request, message_sha256

FIXTURE = Path("tests/fixtures/backtest_legacy")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "converted"
        convert_legacy_run(FIXTURE / "cross_pollination_main", FIXTURE / "prompt_trim_trimmed", out)
        manifest = load_manifest(out / "manifest.json")
        contexts = {c.entry.question_id: c for c in build_contexts(manifest, Path(manifest.archive_dir))}
        rows = {row_key(row): row for row in load_rows(out / "calls.jsonl")}
        arms = {arm.name: arm for exp in (CROSS_POLLINATION, PROMPT_TRIM) for arm in exp.arms}
        models = {m.label: m for m in CHEAP_MODELS}
        swap: dict[str, str] = {}
        for key, row in rows.items():
            arm, model = arms.get(key.arm), models.get(key.model)
            if arm is None or model is None or not row.prompt_sha256:
                continue
            context = contexts[key.question_id]
            parents = _parents(context, arm, key.draw, list(models.values()), saved=rows)
            request = _request(context, arm, model, key.draw, parents=parents)
            if isinstance(request, ArmSkip):
                continue
            new = message_sha256(request.messages)
            if new != row.prompt_sha256:
                swap[row.prompt_sha256] = new
    changed = 0
    for path in FIXTURE.glob("*/calls.jsonl"):
        text = path.read_text()
        updated = text
        for old, new in swap.items():
            updated = updated.replace(old, new)
        if updated != text:
            path.write_text(updated)
            changed += 1
    print(f"digests swapped: {len(swap)}; files rewritten: {changed}")  # noqa: T201


if __name__ == "__main__":
    main()
