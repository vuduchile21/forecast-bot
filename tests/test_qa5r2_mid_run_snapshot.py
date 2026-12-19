"""QA5 N-05 round 2: the encrypted pending-comment and publication state is snapshotted after each batch.

Runs the loop's own ``snapshot_cache`` function (cut from the workflow) and the real encrypt/decrypt scripts with
real openssl and tar. The final encrypt is then made to fail with a real filesystem error (its temp path is a
directory), and the blob the save step uploads must still be the last batch's snapshot.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.loop_bash_harness import REPO, bash_function

KEY = "test-passphrase-not-a-secret"

pytestmark = pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl not installed")


def _layout(tmp_path: Path) -> Path:
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "scripts").symlink_to(REPO / ".github" / "scripts")
    return tmp_path


def _env(root: Path, **extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "FORECAST_CACHE_KEY"}
    env.update({"RUNNER_TEMP": str(root), "CACHE_DIR": ".forecast_cache", **extra})
    return env


def _bash(root: Path, body: str, **extra: str) -> subprocess.CompletedProcess[str]:
    script = bash_function("snapshot_cache") + "\n" + body
    return subprocess.run(
        ["bash", "-c", script],
        cwd=root,
        env=_env(root, **extra),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _decrypt(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", ".github/scripts/cache_decrypt.sh"],
        cwd=root,
        env=_env(root, FORECAST_CACHE_KEY=KEY),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_a_failed_final_encrypt_still_leaves_the_last_batch_snapshot(tmp_path: Path) -> None:
    root = _layout(tmp_path)
    cache = root / ".forecast_cache"
    (cache / "explanations").mkdir(parents=True)
    (cache / "explanations" / "11001_1001.md").write_text("queued comment")
    (cache / "question_state.json").write_text('{"1001": {"state": "comment_pending"}}')
    r = _bash(root, "snapshot_cache", CACHE_KEY_FOR_SNAPSHOT=KEY)
    assert r.returncode == 0, r.stderr
    assert (root / ".forecast_cache.tar.enc").stat().st_size > 0

    # The final always() encrypt then hits a real write error: a file-size limit (EFBIG / SIGXFSZ) on a cache that
    # has grown past it with incompressible data.
    (cache / "late.bin").write_bytes(os.urandom(256 * 1024))
    final = subprocess.run(
        ["bash", "-c", "ulimit -f 64; bash .github/scripts/cache_encrypt.sh"],
        cwd=root,
        env=_env(root, FORECAST_CACHE_KEY=KEY, GITHUB_OUTPUT=str(root / "out.txt")),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert final.returncode != 0, "the size limit must make the final encrypt fail"
    assert "ready=true" in (root / "out.txt").read_text(), "the save step still has a blob to upload"
    shutil.rmtree(cache)
    assert _decrypt(root).returncode == 0, "the kept blob is the last good, authenticated snapshot"
    assert (root / ".forecast_cache/question_state.json").read_text() == '{"1001": {"state": "comment_pending"}}'
    assert (root / ".forecast_cache/explanations/11001_1001.md").read_text() == "queued comment"
    assert not (root / ".forecast_cache/late.bin").exists()


def test_a_snapshot_without_the_key_keeps_the_previous_snapshot(tmp_path: Path) -> None:
    root = _layout(tmp_path)
    cache = root / ".forecast_cache"
    cache.mkdir()
    (cache / "question_state.json").write_text('{"1001": {"state": "unknown"}}')
    assert _bash(root, "snapshot_cache", CACHE_KEY_FOR_SNAPSHOT=KEY).returncode == 0
    before = (root / ".forecast_cache.tar.enc").read_bytes()
    (cache / "question_state.json").write_text('{"1001": {"state": "accepted"}}')
    r = _bash(root, "snapshot_cache", CACHE_KEY_FOR_SNAPSHOT="")
    assert "snapshot failed" in r.stdout
    assert (root / ".forecast_cache.tar.enc").read_bytes() == before, "the last good snapshot is never removed"
