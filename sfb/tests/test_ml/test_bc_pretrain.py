"""Tests for Behavioral Cloning pre-training (sfb.ml.bc_pretrain)."""
from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
from sfb.ml.base_config import BaseTrainingConfig
from sfb.ml.bc_pretrain import (
    BCDemoDataset,
    BCTrainResult,
    _aggressive_action,
    collect_demonstrations,
    load_demonstrations,
    pretrain_bc,
    save_demonstrations,
    train_bc,
)

# Canonical training dims — the PADDED action space (policies emit logits
# over the padded space, so test masks must match), not _RL_ACTION_COUNT.
N_ACTIONS = BaseTrainingConfig().n_actions
OBS_DIM = BaseTrainingConfig().obs_dim


def _random_obs_dict(legal_indices: list[int] | None = None) -> dict[str, np.ndarray]:
    obs = np.random.randn(OBS_DIM).astype(np.float32)
    mask = np.zeros(N_ACTIONS, dtype=np.int8)
    if legal_indices is None:
        legal_indices = [0, 2, 5]
    for i in legal_indices:
        mask[i] = 1
    return {"observation": obs, "action_mask": mask}


def _make_dataset(n: int = 200) -> BCDemoDataset:
    obs = np.random.randn(n, OBS_DIM).astype(np.float32)
    masks = np.ones((n, N_ACTIONS), dtype=bool)
    actions = np.random.randint(0, N_ACTIONS, size=n)
    return BCDemoDataset(obs, masks, actions)


# ─────────────────────────────────────────────────────────────────────────────
# BCDemoDataset
# ─────────────────────────────────────────────────────────────────────────────


class TestBCDemoDataset:
    def test_len(self):
        ds = _make_dataset(50)
        assert len(ds) == 50

    def test_getitem_shapes(self):
        ds = _make_dataset(10)
        obs, mask, action = ds[0]
        assert obs.shape == (OBS_DIM,)
        assert mask.shape == (N_ACTIONS,)
        assert action.shape == ()

    def test_dtypes(self):
        ds = _make_dataset(10)
        obs, mask, action = ds[0]
        assert obs.dtype == torch.float32
        assert mask.dtype == torch.bool
        assert action.dtype == torch.long


# ─────────────────────────────────────────────────────────────────────────────
# _aggressive_action
# ─────────────────────────────────────────────────────────────────────────────


class TestAggressiveAction:
    def test_returns_legal_action(self):
        obs_dict = _random_obs_dict([3, 7, 12])
        action = _aggressive_action(obs_dict)
        mask = obs_dict["action_mask"]
        assert mask[action] == 1

    def test_no_mask_returns_zero(self):
        obs_dict = {"observation": np.zeros(OBS_DIM, dtype=np.float32)}
        action = _aggressive_action(obs_dict)
        assert action == 0

    def test_all_legal_returns_valid(self):
        obs_dict = _random_obs_dict(list(range(N_ACTIONS)))
        action = _aggressive_action(obs_dict)
        assert 0 <= action < N_ACTIONS

    def test_single_legal_action(self):
        obs_dict = _random_obs_dict([5])
        action = _aggressive_action(obs_dict)
        assert action == 5


# ─────────────────────────────────────────────────────────────────────────────
# train_bc
# ─────────────────────────────────────────────────────────────────────────────


class TestTrainBC:
    def test_returns_policy_and_result(self):
        ds = _make_dataset(100)
        policy, result = train_bc(
            dataset=ds,
            obs_dim=OBS_DIM,
            n_actions=N_ACTIONS,
            n_epochs=2,
            batch_size=32,
        )
        assert policy is not None
        assert isinstance(result, BCTrainResult)

    def test_result_fields_populated(self):
        ds = _make_dataset(100)
        _, result = train_bc(
            dataset=ds,
            obs_dim=OBS_DIM,
            n_actions=N_ACTIONS,
            n_epochs=3,
            batch_size=32,
        )
        assert result.n_samples == 100
        assert len(result.train_losses) <= 3
        assert len(result.val_accuracies) == len(result.train_losses)
        assert 0.0 <= result.best_val_accuracy <= 1.0

    def test_early_stop_on_target(self):
        ds = _make_dataset(100)
        _, result = train_bc(
            dataset=ds,
            obs_dim=OBS_DIM,
            n_actions=N_ACTIONS,
            n_epochs=100,
            early_stop_accuracy=0.0,  # trigger immediately
        )
        assert result.n_epochs_trained == 1

    def test_policy_output_shape(self):
        ds = _make_dataset(50)
        policy, _ = train_bc(
            dataset=ds,
            obs_dim=OBS_DIM,
            n_actions=N_ACTIONS,
            n_epochs=1,
        )
        obs = torch.zeros(4, OBS_DIM)
        mask = torch.ones(4, N_ACTIONS, dtype=torch.bool)
        logits, value = policy(obs, mask)
        assert logits.shape == (4, N_ACTIONS)
        assert value.shape == (4,)


# ─────────────────────────────────────────────────────────────────────────────
# save_demonstrations / load_demonstrations
# ─────────────────────────────────────────────────────────────────────────────


class TestDemoJSONL:
    def _make_arrays(self, n: int = 50):
        obs = np.random.randn(n, OBS_DIM).astype(np.float32)
        masks = np.ones((n, N_ACTIONS), dtype=bool)
        acts = np.random.randint(0, N_ACTIONS, size=n)
        return obs, masks, acts

    def test_roundtrip(self):
        obs, masks, acts = self._make_arrays(100)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demos.jsonl"
            save_demonstrations(path, obs, masks, acts)
            obs2, masks2, acts2 = load_demonstrations(path)

        assert obs2.shape == obs.shape
        assert masks2.shape == masks.shape
        assert acts2.shape == acts.shape
        np.testing.assert_allclose(obs2, obs, rtol=1e-5)
        np.testing.assert_array_equal(acts2, acts)

    def test_metadata_written(self):
        obs, masks, acts = self._make_arrays(10)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demos.jsonl"
            save_demonstrations(path, obs, masks, acts, metadata={"n_games": 5})
            lines = path.read_text().splitlines()
        import json
        first = json.loads(lines[0])
        assert "_metadata" in first
        assert first["_metadata"]["n_games"] == 5

    def test_load_missing_raises(self):
        with pytest.raises(FileNotFoundError):
            load_demonstrations("/nonexistent/demos.jsonl")

    def test_load_skips_malformed_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demos.jsonl"
            import json
            good = {"obs": [0.0] * OBS_DIM, "action_mask": [1] * N_ACTIONS, "action": 3}
            path.write_text("not-json\n" + json.dumps(good) + "\n")
            obs2, masks2, acts2 = load_demonstrations(path)
        assert len(acts2) == 1
        assert acts2[0] == 3


# ─────────────────────────────────────────────────────────────────────────────
# keep_every subsampling
# ─────────────────────────────────────────────────────────────────────────────


class TestKeepEvery:
    def test_keep_every_1_keeps_all(self):
        """keep_every=1 (default) records every step."""
        fake_env = _make_fake_env(n_steps=20)
        with patch("sfb.api.pettingzoo_env.SFBEnv", return_value=fake_env):
            obs, masks, acts = collect_demonstrations(n_games=1, keep_every=1)
        assert len(acts) == 20

    def test_keep_every_reduces_samples(self):
        """keep_every=5 records roughly 1/5 of steps."""
        fake_env = _make_fake_env(n_steps=20)
        with patch("sfb.api.pettingzoo_env.SFBEnv", return_value=fake_env):
            obs, masks, acts = collect_demonstrations(n_games=1, keep_every=5)
        assert len(acts) == 4  # steps 0, 5, 10, 15

    def test_keep_every_actions_still_legal(self):
        """Subsampled actions must index into a legal slot (mask=1)."""
        fake_env = _make_fake_env(n_steps=30)
        with patch("sfb.api.pettingzoo_env.SFBEnv", return_value=fake_env):
            obs, masks, acts = collect_demonstrations(n_games=1, keep_every=3)
        for mask, action in zip(masks, acts):
            assert mask[action], f"Illegal action {action} recorded"


# ─────────────────────────────────────────────────────────────────────────────
# pretrain_bc (integration — mocks env to avoid heavy deps in CI)
# ─────────────────────────────────────────────────────────────────────────────


def _make_fake_env(n_steps: int = 10):
    """SFBEnv stub that yields n_steps then terminates."""
    from sfb.api.pettingzoo_env import _OBS_DIM_1V1, _RL_NUM_ACTIONS

    env = MagicMock()
    # agents list: non-empty for n_steps, then empty
    call_count = {"v": 0}

    env.agents = ["ship_0", "ship_1"]
    # Real dicts, not MagicMock attrs: collect_demonstrations' _game_over()
    # checks terminations/truncations explicitly, and MagicMock.get() returns
    # a truthy mock — which would end the fake game at step zero.
    env.terminations = {"ship_0": False, "ship_1": False}
    env.truncations = {"ship_0": False, "ship_1": False}

    obs_dict = {
        "observation": np.zeros(_OBS_DIM_1V1, dtype=np.float32),
        "action_mask": np.ones(_RL_NUM_ACTIONS, dtype=np.int8),
    }
    env.observe.return_value = obs_dict

    def fake_step(action):
        call_count["v"] += 1
        if call_count["v"] >= n_steps:
            env.agents = []
            env.terminations = {"ship_0": True, "ship_1": True}
            env.truncations = {"ship_0": True, "ship_1": True}

    env.step.side_effect = fake_step
    env.reset.return_value = None
    env.close.return_value = None
    return env


class TestPretrainBC:
    def test_saves_checkpoint(self):
        """pretrain_bc writes a valid .pt file."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bc_pretrain.pt"

            fake_env = _make_fake_env(n_steps=20)
            # Patch at the import site inside collect_demonstrations
            with patch("sfb.api.pettingzoo_env.SFBEnv", return_value=fake_env):
                pretrain_bc(
                    output_path=out,
                    n_games=2,
                    n_epochs=2,
                    batch_size=8,
                )

            assert out.exists()
            ckpt = torch.load(out, map_location="cpu", weights_only=False)
            assert "policy_state_dict" in ckpt
            assert "bc_metadata" in ckpt
            assert ckpt["bc_metadata"]["n_games"] == 2
            assert ckpt["bc_metadata"]["teacher"] == "aggressive"

    def test_checkpoint_loadable_by_policy(self):
        """Saved weights can be loaded into a fresh SFBPolicyNetwork."""
        from sfb.agents.tiberius.policy import SFBPolicyNetwork

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bc_pretrain.pt"

            fake_env = _make_fake_env(n_steps=20)
            with patch("sfb.api.pettingzoo_env.SFBEnv", return_value=fake_env):
                pretrain_bc(
                    output_path=out,
                    n_games=2,
                    obs_dim=OBS_DIM,
                    n_actions=N_ACTIONS,
                    n_epochs=1,
                    batch_size=8,
                )

            ckpt = torch.load(out, map_location="cpu", weights_only=False)
            policy = SFBPolicyNetwork(obs_dim=OBS_DIM, n_actions=N_ACTIONS)
            policy.load_state_dict(ckpt["policy_state_dict"])

            obs = torch.zeros(1, OBS_DIM)
            mask = torch.ones(1, N_ACTIONS, dtype=torch.bool)
            logits, _ = policy(obs, mask)
            assert logits.shape == (1, N_ACTIONS)


# ─────────────────────────────────────────────────────────────────────────────
# _load_bc_checkpoint (train.py helper)
# ─────────────────────────────────────────────────────────────────────────────


class TestLoadBCCheckpoint:
    def test_loads_matching_checkpoint(self):
        from sfb.agents.tiberius.policy import SFBPolicyNetwork
        from sfb.agents.tiberius.train import _load_bc_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bc.pt"

            # Save a minimal BC checkpoint
            policy_src = SFBPolicyNetwork(obs_dim=OBS_DIM, n_actions=N_ACTIONS)
            torch.save(
                {
                    "policy_state_dict": policy_src.state_dict(),
                    "config": {"obs_dim": OBS_DIM, "n_actions": N_ACTIONS},
                    "bc_metadata": {"n_games": 5},
                    "metrics": {"bc_best_val_accuracy": 0.75},
                },
                out,
            )

            policy_dst = SFBPolicyNetwork(obs_dim=OBS_DIM, n_actions=N_ACTIONS)
            _load_bc_checkpoint(policy_dst, str(out))

            # Weights must match
            for (k1, v1), (k2, v2) in zip(
                policy_src.state_dict().items(), policy_dst.state_dict().items()
            ):
                assert torch.allclose(v1, v2), f"Mismatch in {k1}"

    def test_obs_dim_growth_zero_pads_first_layer(self, caplog):
        """Loading a smaller-obs-dim checkpoint into a larger-obs-dim
        policy zero-pads the first Linear's input axis (commit e49d04751).

        Preserves trained signal on the original dims, leaves the new dims
        at zero so the loaded policy behaves identically to the saved
        checkpoint at step 0 and learns the new dims through subsequent
        gradient steps. Replaces the prior "skip-on-mismatch" behavior
        which broke v17→v18 warm-starts when force-re-engage obs slots
        were added.
        """
        from sfb.agents.tiberius.policy import SFBPolicyNetwork
        from sfb.agents.tiberius.train import _load_bc_checkpoint

        small_dim = 64
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bc_small.pt"
            policy_src = SFBPolicyNetwork(obs_dim=small_dim, n_actions=N_ACTIONS)
            src_sd = policy_src.state_dict()
            torch.save(
                {
                    "policy_state_dict": src_sd,
                    "config": {"obs_dim": small_dim},
                    "bc_metadata": {},
                    "metrics": {},
                },
                out,
            )

            policy_dst = SFBPolicyNetwork(obs_dim=OBS_DIM, n_actions=N_ACTIONS)
            _load_bc_checkpoint(policy_dst, str(out))
            dst_sd = policy_dst.state_dict()

            # Contract: shared.0.weight first `small_dim` cols match the
            # checkpoint exactly; remaining cols (small_dim..OBS_DIM) are 0.
            assert torch.allclose(
                dst_sd["shared.0.weight"][:, :small_dim],
                src_sd["shared.0.weight"],
            ), "first small_dim cols of shared.0.weight must match checkpoint"
            assert torch.allclose(
                dst_sd["shared.0.weight"][:, small_dim:],
                torch.zeros_like(dst_sd["shared.0.weight"][:, small_dim:]),
            ), "padded cols must be zero (untrained on new dims)"

            # Layers downstream of the first Linear are not on the obs axis,
            # so they should load verbatim.
            for key in src_sd:
                if key == "shared.0.weight":
                    continue
                assert torch.allclose(dst_sd[key], src_sd[key]), (
                    f"{key} should load unchanged across obs_dim growth"
                )

    def test_skips_missing_file(self):
        from sfb.agents.tiberius.policy import SFBPolicyNetwork
        from sfb.agents.tiberius.train import _load_bc_checkpoint

        policy = SFBPolicyNetwork(obs_dim=OBS_DIM, n_actions=N_ACTIONS)
        original_sd = {k: v.clone() for k, v in policy.state_dict().items()}
        _load_bc_checkpoint(policy, "/nonexistent/path/bc.pt")
        for k, v in policy.state_dict().items():
            assert torch.allclose(v, original_sd[k])
