"""QA5 N-19: the model-probe cache is bound to a non-secret key fingerprint and the season.

Real cache file in a temp dir; the probe transport is a recording stub that answers "served". A cached result is
reused only for the same key and season; a rotated key or a new season probes again. The key never hits disk.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from metaculus_bot import model_probe

MODELS = ["openrouter/openai/gpt-test"]


def _poster(calls: list[str]) -> model_probe.Poster:
    def post(url: str, body: Mapping[str, Any], headers: Mapping[str, str], timeout_s: float) -> tuple[int, str]:
        calls.append(str(body.get("model")))
        return 200, '{"choices": [{"message": {"content": "ok"}}]}'

    return post


def _probe(path: Path, calls: list[str], key: str, season: str) -> None:
    model_probe.probe_models(
        MODELS, api_key=key, poster=_poster(calls), cache_path=path, clock=lambda: 1000.0, season=season
    )


def test_same_key_and_season_reuse_the_cache(tmp_path: Path) -> None:
    calls: list[str] = []
    path = tmp_path / "model_probe.json"
    _probe(path, calls, "sk-one", "spring-2027")
    _probe(path, calls, "sk-one", "spring-2027")
    assert len(calls) == 1


def test_a_rotated_key_probes_again(tmp_path: Path) -> None:
    calls: list[str] = []
    path = tmp_path / "model_probe.json"
    _probe(path, calls, "sk-one", "spring-2027")
    _probe(path, calls, "sk-two", "spring-2027")
    assert len(calls) == 2


def test_a_new_season_probes_again(tmp_path: Path) -> None:
    calls: list[str] = []
    path = tmp_path / "model_probe.json"
    _probe(path, calls, "sk-one", "spring-2027")
    _probe(path, calls, "sk-one", "summer-2027")
    assert len(calls) == 2


def test_the_key_itself_is_never_written(tmp_path: Path) -> None:
    path = tmp_path / "model_probe.json"
    _probe(path, [], "sk-secret-value", "spring-2027")
    text = path.read_text()
    assert "sk-secret-value" not in text
    assert "key=" in text


def test_a_legacy_unbound_cache_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "model_probe.json"
    path.write_text('{"checked_at": 1000.0, "statuses": {"openai/gpt-test": "served"}}')
    calls: list[str] = []
    _probe(path, calls, "sk-one", "spring-2027")
    assert len(calls) == 1
