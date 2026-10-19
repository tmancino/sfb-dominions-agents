"""Tests for replay-artifact upload at end of Tiberius training.

Replays are the rollout substrate; this verifies they land as MLflow run
artifacts with a complete manifest, capped to the newest N files.
Real MLflow file:// store (no mocks per lab policy).
"""
from __future__ import annotations

import json
import time

import pytest

mlflow = pytest.importorskip("mlflow")
pytest.importorskip("torch")

from sfb.agents.tiberius.train import _log_replay_artifacts  # noqa: E402


def test_replay_artifacts_capped_with_full_manifest(tmp_path):
    replay_dir = tmp_path / "replays"
    replay_dir.mkdir()
    for i in range(3):
        (replay_dir / f"game_ep{i:06d}.jsonl").write_text('{"event": %d}\n' % i)
        time.sleep(0.01)  # distinct mtimes so "newest" is deterministic

    mlflow.set_tracking_uri(f"file://{tmp_path}/mlruns")
    mlflow.set_experiment("replay-artifact-test")
    with mlflow.start_run() as run:
        _log_replay_artifacts(replay_dir, max_files=2)
        run_id = run.info.run_id

    names = {a.path.split("/")[-1]
             for a in mlflow.MlflowClient().list_artifacts(run_id, "replays")}
    # newest 2 of 3 uploaded + manifest; oldest not uploaded
    assert "replay_manifest.json" in names
    assert "game_ep000001.jsonl" in names
    assert "game_ep000002.jsonl" in names
    assert "game_ep000000.jsonl" not in names

    manifest = json.loads((replay_dir / "replay_manifest.json").read_text())
    assert manifest["count"] == 3
    assert manifest["uploaded"] == 2
    assert len(manifest["files"]) == 3  # manifest lists ALL files


def test_replay_artifacts_empty_dir_is_noop(tmp_path):
    replay_dir = tmp_path / "empty"
    replay_dir.mkdir()
    mlflow.set_tracking_uri(f"file://{tmp_path}/mlruns")
    mlflow.set_experiment("replay-artifact-test")
    with mlflow.start_run() as run:
        _log_replay_artifacts(replay_dir)
        run_id = run.info.run_id
    assert mlflow.MlflowClient().list_artifacts(run_id, "replays") == []


def test_replay_artifacts_never_raises_without_run(tmp_path):
    replay_dir = tmp_path / "replays"
    replay_dir.mkdir()
    (replay_dir / "a.jsonl").write_text("{}\n")
    mlflow.set_tracking_uri("badscheme://nowhere")
    _log_replay_artifacts(replay_dir)  # must swallow, not raise
