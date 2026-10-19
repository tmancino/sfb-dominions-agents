"""Tests for PPOTrainer — GAE, update step, loss components."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sfb.ml.config import TrainingConfig
from sfb.ml.policy import SFBPolicyNetwork
from sfb.ml.ppo import PPOTrainer, TrainingMetrics


def _make_obs(val: float = 0.0) -> np.ndarray:
    return np.full(72, val, dtype=np.float32)


def _make_mask(legal: list[int] | None = None) -> np.ndarray:
    mask = np.zeros(24, dtype=bool)
    for i in (legal or [0, 1, 2]):
        mask[i] = True
    return mask


def _fill_trainer(trainer: PPOTrainer, n_steps: int = 32) -> None:
    """Collect n_steps of synthetic transitions into the trainer's buffer."""
    for i in range(n_steps):
        obs = _make_obs(float(i))
        mask = _make_mask([0, 1, 2, 3])
        action, log_prob, value = trainer.collect_step(obs, mask)
        reward = 0.1 * (i % 5)
        done = (i == n_steps - 1)
        trainer.store_transition(obs, action, log_prob, value, reward, done, mask)


def _fill_extreme(trainer: PPOTrainer, n_steps: int = 64) -> None:
    """Fill the buffer with huge per-step penalties — mimics a non-terminating
    (circling) game whose accumulated return reaches the −73k scale that
    collapsed v25."""
    for i in range(n_steps):
        obs = _make_obs(float(i % 7))
        mask = _make_mask([0, 1, 2, 3])
        action, log_prob, value = trainer.collect_step(obs, mask)
        done = (i == n_steps - 1)
        trainer.store_transition(obs, action, log_prob, value, -5000.0, done, mask)


class TestValueTargetClip:
    """value_target_clip bounds the value regression target (v25 collapse fix)."""

    def test_default_off_and_in_to_dict(self):
        cfg = TrainingConfig()
        assert cfg.value_target_clip is None
        assert cfg.to_dict()["value_target_clip"] is None

    def test_clip_bounds_value_loss_under_extreme_returns(self):
        torch.manual_seed(0)
        pol_a = SFBPolicyNetwork(obs_dim=72, n_actions=24)
        ta = PPOTrainer(pol_a, TrainingConfig(n_epochs=1, batch_size=32,
                                              value_target_clip=None))
        _fill_extreme(ta)
        unclipped = ta.update(_make_obs(0.0))["value_loss"]

        torch.manual_seed(0)
        pol_b = SFBPolicyNetwork(obs_dim=72, n_actions=24)
        tb = PPOTrainer(pol_b, TrainingConfig(n_epochs=1, batch_size=32,
                                              value_target_clip=2000.0))
        _fill_extreme(tb)
        clipped = tb.update(_make_obs(0.0))["value_loss"]

        # The extreme un-clipped return explodes the value loss; the clip keeps
        # it bounded near the clip scale (orders of magnitude smaller).
        assert clipped < unclipped
        assert clipped < (2000.0 ** 2)


class TestTrainingMetrics:
    """TrainingMetrics serialization."""

    def test_to_dict_empty(self):
        m = TrainingMetrics()
        d = m.to_dict()
        assert d["total_timesteps"] == 0
        assert d["mean_episode_reward"] == 0.0

    def test_to_dict_with_data(self):
        m = TrainingMetrics()
        m.total_timesteps = 100
        m.episode_rewards = [1.0, 2.0, 3.0]
        d = m.to_dict()
        assert d["total_timesteps"] == 100
        assert d["mean_episode_reward"] == pytest.approx(2.0)


class TestPPOTrainerInit:
    """PPOTrainer initialization."""

    def test_creates_with_defaults(self):
        policy = SFBPolicyNetwork()
        config = TrainingConfig()
        trainer = PPOTrainer(policy, config)
        assert trainer.policy is policy
        assert trainer.config is config
        assert len(trainer.buffer) == 0

    def test_creates_with_custom_config(self):
        policy = SFBPolicyNetwork()
        config = TrainingConfig(learning_rate=1e-3, n_epochs=2, batch_size=16)
        trainer = PPOTrainer(policy, config)
        assert trainer.config.learning_rate == 1e-3
        assert trainer.config.n_epochs == 2


class TestCollectStep:
    """collect_step returns valid action and value."""

    def test_collect_step_returns_tuple(self):
        policy = SFBPolicyNetwork()
        config = TrainingConfig()
        trainer = PPOTrainer(policy, config)
        obs = _make_obs()
        action, log_prob, value = trainer.collect_step(obs)
        assert isinstance(action, int)
        assert 0 <= action < 24
        assert isinstance(log_prob, float)
        assert isinstance(value, float)

    def test_collect_step_with_mask(self):
        policy = SFBPolicyNetwork()
        config = TrainingConfig()
        trainer = PPOTrainer(policy, config)
        obs = _make_obs()
        mask = _make_mask([5])  # Only action 5 legal
        action, _, _ = trainer.collect_step(obs, mask)
        assert action == 5


class TestStoreTransition:
    """store_transition tracks episodes and timesteps."""

    def test_store_increments_timesteps(self):
        policy = SFBPolicyNetwork()
        trainer = PPOTrainer(policy, TrainingConfig())
        trainer.store_transition(_make_obs(), 0, -0.5, 1.0, 0.1, False)
        assert trainer.metrics.total_timesteps == 1
        assert len(trainer.buffer) == 1

    def test_done_records_episode(self):
        policy = SFBPolicyNetwork()
        trainer = PPOTrainer(policy, TrainingConfig())
        trainer.store_transition(_make_obs(), 0, -0.5, 1.0, 0.5, False)
        trainer.store_transition(_make_obs(), 1, -0.3, 1.0, 0.5, True)
        assert trainer.metrics.total_episodes == 1
        assert len(trainer.metrics.episode_rewards) == 1
        assert trainer.metrics.episode_rewards[0] == pytest.approx(1.0)
        assert trainer.metrics.episode_lengths[0] == 2


class TestPPOUpdate:
    """PPO update step produces finite losses."""

    def test_empty_buffer_returns_empty(self):
        policy = SFBPolicyNetwork()
        trainer = PPOTrainer(policy, TrainingConfig())
        result = trainer.update(_make_obs())
        assert result == {}

    def test_single_update_step(self):
        policy = SFBPolicyNetwork()
        config = TrainingConfig(n_epochs=1, batch_size=16)
        trainer = PPOTrainer(policy, config)
        _fill_trainer(trainer, n_steps=32)

        losses = trainer.update(_make_obs())
        assert "policy_loss" in losses
        assert "value_loss" in losses
        assert "entropy" in losses
        assert "clip_fraction" in losses
        assert "approx_kl" in losses
        assert "explained_variance" in losses

    def test_losses_are_finite(self):
        policy = SFBPolicyNetwork()
        config = TrainingConfig(n_epochs=2, batch_size=16)
        trainer = PPOTrainer(policy, config)
        _fill_trainer(trainer, n_steps=32)

        losses = trainer.update(_make_obs())
        for key, val in losses.items():
            assert np.isfinite(val), f"{key} is not finite: {val}"

    def test_update_clears_buffer(self):
        policy = SFBPolicyNetwork()
        config = TrainingConfig(n_epochs=1, batch_size=16)
        trainer = PPOTrainer(policy, config)
        _fill_trainer(trainer, n_steps=32)
        assert len(trainer.buffer) == 32

        trainer.update(_make_obs())
        assert len(trainer.buffer) == 0

    def test_update_increments_total_updates(self):
        policy = SFBPolicyNetwork()
        config = TrainingConfig(n_epochs=1, batch_size=16)
        trainer = PPOTrainer(policy, config)
        _fill_trainer(trainer, n_steps=32)

        trainer.update(_make_obs())
        assert trainer.metrics.total_updates == 1

    def test_multiple_updates(self):
        """Two consecutive update cycles both succeed."""
        policy = SFBPolicyNetwork()
        config = TrainingConfig(n_epochs=1, batch_size=16)
        trainer = PPOTrainer(policy, config)

        # First rollout + update
        _fill_trainer(trainer, n_steps=32)
        losses1 = trainer.update(_make_obs())
        assert losses1 != {}

        # Second rollout + update
        _fill_trainer(trainer, n_steps=32)
        losses2 = trainer.update(_make_obs())
        assert losses2 != {}
        assert trainer.metrics.total_updates == 2

    def test_policy_loss_is_reasonable(self):
        """Policy loss should not be extremely large."""
        policy = SFBPolicyNetwork()
        config = TrainingConfig(n_epochs=1, batch_size=32)
        trainer = PPOTrainer(policy, config)
        _fill_trainer(trainer, n_steps=64)

        losses = trainer.update(_make_obs())
        # Policy loss should be moderate (not exploding)
        assert abs(losses["policy_loss"]) < 100.0

    def test_entropy_is_positive(self):
        """Entropy should be positive for a non-degenerate policy."""
        policy = SFBPolicyNetwork()
        config = TrainingConfig(n_epochs=1, batch_size=16)
        trainer = PPOTrainer(policy, config)
        _fill_trainer(trainer, n_steps=32)

        losses = trainer.update(_make_obs())
        assert losses["entropy"] > 0


class TestGetMetrics:
    """get_metrics returns a valid dict."""

    def test_get_metrics_structure(self):
        policy = SFBPolicyNetwork()
        trainer = PPOTrainer(policy, TrainingConfig())
        metrics = trainer.get_metrics()
        assert "total_timesteps" in metrics
        assert "total_updates" in metrics
        assert "mean_episode_reward" in metrics
