"""Regression tests for the fire-head pretrainer schema fix (2026-05-27).

fire_pretrain used to hard-code obs_dim=168; fire_trainer was writing
182-dim obs vectors. The mismatch caused load_jsonl to skip every row.
These tests pin the auto-detect behavior so the bug can't return silently.
"""
from __future__ import annotations

import json

import numpy as np
import pytest


class TestFirePretrainObsDimFlexibility:
    @pytest.mark.parametrize("obs_dim", [168, 182, 187, 190, 199])
    def test_load_jsonl_accepts_any_obs_dim(self, obs_dim, tmp_path):
        from sfb.agents.tiberius.fire_pretrain import load_jsonl

        path = tmp_path / f"fire_obsdim_{obs_dim}.jsonl"
        with open(path, "w") as f:
            for i in range(20):
                row = {
                    "obs": list(np.random.randn(obs_dim).astype(float)),
                    "optimal_intensity": i % 6,
                    "urgency": 0.5,
                }
                f.write(json.dumps(row) + "\n")

        observations, labels, _ = load_jsonl(str(path))
        assert observations.shape == (20, obs_dim), (
            f"Expected obs width {obs_dim}, got {observations.shape}"
        )
        assert labels.shape == (20,)

    def test_load_jsonl_rejects_inconsistent_widths(self, tmp_path):
        from sfb.agents.tiberius.fire_pretrain import load_jsonl

        path = tmp_path / "fire_mixed.jsonl"
        with open(path, "w") as f:
            # First row locks obs_dim = 182
            for _ in range(5):
                f.write(json.dumps({
                    "obs": [0.0] * 182,
                    "optimal_intensity": 0,
                }) + "\n")
            # Wrong-width rows are skipped
            for _ in range(10):
                f.write(json.dumps({
                    "obs": [0.0] * 168,
                    "optimal_intensity": 1,
                }) + "\n")

        observations, labels, _ = load_jsonl(str(path))
        assert observations.shape == (5, 182)
        assert (labels == 0).all()

    def test_load_jsonl_empty_raises(self, tmp_path):
        from sfb.agents.tiberius.fire_pretrain import load_jsonl

        path = tmp_path / "fire_empty.jsonl"
        path.write_text("")
        with pytest.raises(ValueError, match="No valid training samples"):
            load_jsonl(str(path))

    def test_train_fire_head_runs_at_runtime_obs_dim(self, tmp_path):
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("PyTorch not installed")

        from sfb.agents.tiberius.fire_pretrain import train_fire_head

        # Build synthetic data at 182 dims (current _OBS_DIM in fire_trainer).
        data_path = tmp_path / "fire_182.jsonl"
        with open(data_path, "w") as f:
            for i in range(80):
                row = {
                    "obs": list(np.random.randn(182).astype(float)),
                    "optimal_intensity": i % 6,
                    "urgency": 0.4 + 0.1 * (i % 6),
                }
                f.write(json.dumps(row) + "\n")

        out = tmp_path / "fire_182.pt"
        result = train_fire_head(
            data_path=str(data_path),
            epochs=1,
            batch_size=16,
            output_path=str(out),
        )
        assert result["test_accuracy"] >= 0.0
        assert out.exists()

        import torch
        ckpt = torch.load(out, map_location="cpu", weights_only=False)
        assert ckpt["obs_dim"] == 182, (
            f"Checkpoint obs_dim should reflect data width, got {ckpt['obs_dim']}"
        )
