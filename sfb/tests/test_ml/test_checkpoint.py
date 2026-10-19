"""Tests for CheckpointManager — save, load, engine fingerprint."""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from sfb.ml.checkpoint import CheckpointManager
from sfb.ml.config import TrainingConfig
from sfb.ml.policy import SFBPolicyNetwork


@pytest.fixture
def tmp_checkpoint_dir(tmp_path):
    """Temporary directory for checkpoint files."""
    return tmp_path / "checkpoints"


@pytest.fixture
def policy():
    return SFBPolicyNetwork(obs_dim=72, n_actions=24, hidden_sizes=(64, 32))


@pytest.fixture
def optimizer(policy):
    return torch.optim.Adam(policy.parameters(), lr=3e-4)


@pytest.fixture
def config():
    return TrainingConfig(hidden_sizes=(64, 32))


class TestCheckpointSave:
    """Saving creates expected files."""

    def test_save_creates_checkpoint_file(self, tmp_checkpoint_dir, policy, optimizer, config):
        manager = CheckpointManager(
            output_dir=str(tmp_checkpoint_dir), experiment_name="test_run"
        )
        path = manager.save(
            policy=policy,
            optimizer=optimizer,
            config=config,
            metrics={"total_timesteps": 100},
            step=100,
        )
        assert path.exists()
        assert path.name == "test_run_step100.pt"

    def test_save_creates_latest_file(self, tmp_checkpoint_dir, policy, optimizer, config):
        manager = CheckpointManager(
            output_dir=str(tmp_checkpoint_dir), experiment_name="test_run"
        )
        manager.save(policy=policy, optimizer=optimizer, config=config, metrics={}, step=50)
        latest = tmp_checkpoint_dir / "test_run_latest.pt"
        assert latest.exists()

    def test_save_creates_json_metadata(self, tmp_checkpoint_dir, policy, optimizer, config):
        manager = CheckpointManager(
            output_dir=str(tmp_checkpoint_dir), experiment_name="test_run"
        )
        manager.save(policy=policy, optimizer=optimizer, config=config, metrics={}, step=200)
        meta_path = tmp_checkpoint_dir / "test_run_step200.json"
        assert meta_path.exists()
        meta = json.loads(meta_path.read_text())
        assert meta["step"] == 200
        assert "engine_fingerprint" in meta
        assert "config" in meta

    def test_save_with_extra_data(self, tmp_checkpoint_dir, policy, optimizer, config):
        manager = CheckpointManager(
            output_dir=str(tmp_checkpoint_dir), experiment_name="test_run"
        )
        path = manager.save(
            policy=policy,
            optimizer=optimizer,
            config=config,
            metrics={},
            step=10,
            extra={"custom_key": "custom_value"},
        )
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        assert checkpoint["extra"]["custom_key"] == "custom_value"


class TestCheckpointLoad:
    """Loading restores model weights and metadata."""

    def test_load_restores_weights_exactly(self, tmp_checkpoint_dir, policy, optimizer, config):
        manager = CheckpointManager(
            output_dir=str(tmp_checkpoint_dir), experiment_name="test_run"
        )
        # Save original weights
        path = manager.save(policy=policy, optimizer=optimizer, config=config, metrics={}, step=1)
        original_weights = {k: v.clone() for k, v in policy.state_dict().items()}

        # Mutate weights
        with torch.no_grad():
            for param in policy.parameters():
                param.add_(torch.randn_like(param) * 10.0)

        # Verify weights changed
        for key in original_weights:
            assert not torch.equal(policy.state_dict()[key], original_weights[key])

        # Load checkpoint and restore
        checkpoint = manager.load(str(path))
        policy.load_state_dict(checkpoint["policy_state_dict"])

        # Verify weights restored
        for key in original_weights:
            assert torch.equal(policy.state_dict()[key], original_weights[key])

    def test_load_contains_engine_fingerprint(self, tmp_checkpoint_dir, policy, optimizer, config):
        manager = CheckpointManager(
            output_dir=str(tmp_checkpoint_dir), experiment_name="test_run"
        )
        path = manager.save(policy=policy, optimizer=optimizer, config=config, metrics={}, step=5)
        checkpoint = manager.load(str(path))
        assert "engine_fingerprint" in checkpoint
        fp = checkpoint["engine_fingerprint"]
        assert "engine_version" in fp
        assert "rules_hashes" in fp
        assert "git_commit" in fp

    def test_load_contains_config(self, tmp_checkpoint_dir, policy, optimizer, config):
        manager = CheckpointManager(
            output_dir=str(tmp_checkpoint_dir), experiment_name="test_run"
        )
        path = manager.save(policy=policy, optimizer=optimizer, config=config, metrics={}, step=5)
        checkpoint = manager.load(str(path))
        assert "config" in checkpoint
        restored = TrainingConfig.from_dict(checkpoint["config"])
        assert restored.hidden_sizes == (64, 32)

    def test_load_contains_optimizer_state(self, tmp_checkpoint_dir, policy, optimizer, config):
        manager = CheckpointManager(
            output_dir=str(tmp_checkpoint_dir), experiment_name="test_run"
        )
        path = manager.save(policy=policy, optimizer=optimizer, config=config, metrics={}, step=5)
        checkpoint = manager.load(str(path))
        assert "optimizer_state_dict" in checkpoint

    def test_load_nonexistent_raises(self, tmp_checkpoint_dir):
        manager = CheckpointManager(output_dir=str(tmp_checkpoint_dir))
        with pytest.raises(FileNotFoundError):
            manager.load(str(tmp_checkpoint_dir / "nonexistent.pt"))

    def test_load_has_timestamp(self, tmp_checkpoint_dir, policy, optimizer, config):
        manager = CheckpointManager(
            output_dir=str(tmp_checkpoint_dir), experiment_name="test_run"
        )
        path = manager.save(policy=policy, optimizer=optimizer, config=config, metrics={}, step=1)
        checkpoint = manager.load(str(path))
        assert "timestamp" in checkpoint
        assert "torch_version" in checkpoint

    def test_load_has_step(self, tmp_checkpoint_dir, policy, optimizer, config):
        manager = CheckpointManager(
            output_dir=str(tmp_checkpoint_dir), experiment_name="test_run"
        )
        path = manager.save(policy=policy, optimizer=optimizer, config=config, metrics={}, step=42)
        checkpoint = manager.load(str(path))
        assert checkpoint["step"] == 42


class TestCheckpointListing:
    """list_checkpoints and get_latest."""

    def test_list_empty_dir(self, tmp_checkpoint_dir):
        manager = CheckpointManager(output_dir=str(tmp_checkpoint_dir))
        assert manager.list_checkpoints() == []

    def test_list_after_saves(self, tmp_checkpoint_dir, policy, optimizer, config):
        manager = CheckpointManager(
            output_dir=str(tmp_checkpoint_dir), experiment_name="test_run"
        )
        manager.save(policy=policy, optimizer=optimizer, config=config, metrics={}, step=10)
        manager.save(policy=policy, optimizer=optimizer, config=config, metrics={}, step=20)
        checkpoints = manager.list_checkpoints()
        assert len(checkpoints) == 2

    def test_get_latest(self, tmp_checkpoint_dir, policy, optimizer, config):
        manager = CheckpointManager(
            output_dir=str(tmp_checkpoint_dir), experiment_name="test_run"
        )
        manager.save(policy=policy, optimizer=optimizer, config=config, metrics={}, step=10)
        latest = manager.get_latest()
        assert latest is not None
        assert latest.name == "test_run_latest.pt"

    def test_get_latest_no_checkpoints(self, tmp_checkpoint_dir):
        manager = CheckpointManager(
            output_dir=str(tmp_checkpoint_dir), experiment_name="test_run"
        )
        assert manager.get_latest() is None
