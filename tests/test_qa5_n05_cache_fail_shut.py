"""QA5 N-05: the private cache fails SHUT and is authenticated (encrypt-then-MAC).

Runs the workflow's own encrypt and decrypt scripts with real openssl and a real tar archive in a scratch
checkout layout, then corrupts the blob on disk.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.loop_bash_harness import LOOP, REPO

KEY = "test-passphrase-not-a-secret"

pytestmark = pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl not installed")


def _layout(tmp_path: Path) -> Path:
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "scripts").symlink_to(REPO / ".github" / "scripts")
    return tmp_path


def _run(root: Path, script: str, **env: str) -> subprocess.CompletedProcess[str]:
    full = {k: v for k, v in os.environ.items() if k != "FORECAST_CACHE_KEY"}
    full.update({"RUNNER_TEMP": str(root), "GITHUB_OUTPUT": str(root / "out.txt"), **env})
    return subprocess.run(
        ["bash", f".github/scripts/{script}"],
        cwd=root,
        env=full,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _sealed(root: Path) -> Path:
    cache = root / ".forecast_cache" / "explanations"
    cache.mkdir(parents=True)
    (cache / "11001_1001.md").write_text("queued comment")
    assert _run(root, "cache_encrypt.sh", FORECAST_CACHE_KEY=KEY).returncode == 0
    shutil.rmtree(root / ".forecast_cache")
    return root / ".forecast_cache.tar.enc"


def test_round_trip(tmp_path: Path) -> None:
    root = _layout(tmp_path)
    _sealed(root)
    r = _run(root, "cache_decrypt.sh", FORECAST_CACHE_KEY=KEY)
    assert r.returncode == 0, r.stderr
    assert (root / ".forecast_cache/explanations/11001_1001.md").read_text() == "queued comment"


def test_a_flipped_byte_fails_startup(tmp_path: Path) -> None:
    root = _layout(tmp_path)
    blob = _sealed(root)
    data = bytearray(blob.read_bytes())
    data[40] ^= 0x01
    blob.write_bytes(bytes(data))
    r = _run(root, "cache_decrypt.sh", FORECAST_CACHE_KEY=KEY)
    assert r.returncode == 1
    assert "not forecasting" in r.stdout


def test_a_truncated_or_pre_mac_blob_fails_startup(tmp_path: Path) -> None:
    root = _layout(tmp_path)
    blob = _sealed(root)
    blob.write_bytes(blob.read_bytes()[:-32])  # what an unauthenticated (pre-N-05) blob looks like
    assert _run(root, "cache_decrypt.sh", FORECAST_CACHE_KEY=KEY).returncode == 1


def test_the_wrong_key_fails_startup(tmp_path: Path) -> None:
    root = _layout(tmp_path)
    _sealed(root)
    assert _run(root, "cache_decrypt.sh", FORECAST_CACHE_KEY="other").returncode == 1


def test_a_missing_key_fails_startup_and_the_save(tmp_path: Path) -> None:
    root = _layout(tmp_path)
    (root / ".forecast_cache").mkdir()
    assert _run(root, "cache_decrypt.sh").returncode == 1
    assert _run(root, "cache_encrypt.sh").returncode == 1
    assert not (root / ".forecast_cache.tar.enc").exists()


def test_the_reset_variable_starts_empty_on_purpose(tmp_path: Path) -> None:
    root = _layout(tmp_path)
    blob = _sealed(root)
    blob.write_bytes(b"garbage" * 20)
    r = _run(root, "cache_decrypt.sh", FORECAST_CACHE_KEY=KEY, FORECAST_CACHE_RESET="true")
    assert r.returncode == 0
    assert not (root / ".forecast_cache").exists()


def test_no_cache_yet_is_fine(tmp_path: Path) -> None:
    assert _run(_layout(tmp_path), "cache_decrypt.sh", FORECAST_CACHE_KEY=KEY).returncode == 0


def test_the_loop_runs_the_scripts_and_alerts_on_a_legacy_remainder() -> None:
    text = LOOP.read_text()
    assert "run: bash .github/scripts/cache_decrypt.sh" in text
    assert "LEGACY_CACHES_LEFT" in text
    assert "legacy-plaintext-cache" in text


def test_a_tampered_tag_alone_fails_startup(tmp_path: Path) -> None:
    """The ciphertext still decrypts; only the MAC can catch this (an unauthenticated mode would not)."""
    root = _layout(tmp_path)
    blob = _sealed(root)
    data = bytearray(blob.read_bytes())
    data[-1] ^= 0x01
    blob.write_bytes(bytes(data))
    assert _run(root, "cache_decrypt.sh", FORECAST_CACHE_KEY=KEY).returncode == 1
