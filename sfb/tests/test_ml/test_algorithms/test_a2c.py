"""Tests for A2C (Advantage Actor-Critic) algorithm."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
import torch
from sfb.ml.algorithms.a2c import A2CAlgorithm, A2CConfig

OBS_DIM = 32
N_ACTIONS = 8
ROLLOUT_STEPS = 16  # small for fast tests


def _make_config(**overrides) -> A2CConfig:
    defaults = dict(
        obs_dim=OBS_DIM,
        n_actions=N_ACTIONS,
        hidden_sizes=(32, 16),
        lr=7e-4,
        gamma=0.99,
        gae_lambda=0.95,
        value_coef=0.5,
        entropy_coef=0.01,
        rollout_steps=ROLLOUT_STEPS,
        batch_size=8,
        seed=0,
    )
    defaults.update(overrides)
    return A2CConfig(**defaults)


def _make_algo(**overrides) -> A2CAlgorithm:
    return A2CAlgorithm(config=_make_config(**overrides))


def _random_obs() -> np.ndarray:
    return np.random.randn(OBS_DIM).astype(np.float32)


def _random_mask(legal: list[int] | None = None) -> np.ndarray:
    mask = np.zeros(N_ACTIONS, dtype=bool)
    for i in (legal or [0, 2, 5]):
        mask[i] = True
    return mask


def _run_n_steps(algo: A2CAlgorithm, n: int, mask: np.ndarray | None = None) -> list[dict]:
    """Run n environment steps and collect all non-empty update metric dicts."""
    if mask is None:
        mask = np.ones(N_ACTIONS, dtype=bool)
    all_metrics = []
    for i in range(n):
        obs = _random_obs()
        action = algo.select_action(obs, mask)
        reward = float(np.random.randn())
        next_obs = _random_obs()
        done = i % 25 == 24
        algo.store_transition(obs, action, reward, next_obs, done, mask, mask)
        m = algo.update()
        if m:
            all_metrics.append(m)
    return all_metrics


# ─────────────────────────────────────────────────────────────────────────────
# Initialization
# ─────────────────────────────────────────────────────────────────────────────


class TestA2CInit:
    def test_creates_with_defaults(self):
        algo = _make_algo()
        assert algo.name == "a2c"

    def test_policy_created(self):
        algo = _make_algo()
        assert algo.policy is not None

    def test_initial_steps_zero(self):
        algo = _make_algo()
        assert algo.total_steps == 0

    def test_initial_updates_zero(self):
        algo = _make_algo()
        assert algo.total_updates == 0


# ─────────────────────────────────────────────────────────────────────────────
# select_action
# ─────────────────────────────────────────────────────────────────────────────


class TestA2CSelectAction:
    def test_returns_legal_action(self):
        algo = _make_algo()
        mask = _random_mask([1, 4, 7])
        obs = _random_obs()
        for _ in range(20):
            action = algo.select_action(obs, mask)
            assert mask[action], f"Illegal action {action} returned"

    def test_legal_mask_respected_single_action(self):
        algo = _make_algo()
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[5] = True
        obs = _random_obs()
        for _ in range(10):
            assert algo.select_action(obs, mask) == 5


# ─────────────────────────────────────────────────────────────────────────────
# update
# ─────────────────────────────────────────────────────────────────────────────


class TestA2CUpdate:
    def test_noop_before_rollout_steps_full(self):
        algo = _make_algo(rollout_steps=ROLLOUT_STEPS)
        mask = np.ones(N_ACTIONS, dtype=bool)
        # Collect fewer steps than rollout_steps
        for i in range(ROLLOUT_STEPS - 1):
            obs = _random_obs()
            action = algo.select_action(obs, mask)
            algo.store_transition(obs, action, 0.0, _random_obs(), False, mask, mask)
            metrics = algo.update()
            assert metrics == {}, f"Expected no-op at step {i}, got {metrics}"
        assert algo.total_updates == 0

    def test_returns_dict_when_full(self):
        algo = _make_algo()
        all_metrics = _run_n_steps(algo, ROLLOUT_STEPS)
        assert len(all_metrics) >= 1
        assert all_metrics[-1] != {}

    def test_dict_has_expected_keys(self):
        algo = _make_algo()
        all_metrics = _run_n_steps(algo, ROLLOUT_STEPS)
        metrics = all_metrics[-1]
        for key in ("policy_loss", "value_loss", "entropy"):
            assert key in metrics, f"Missing metric key: {key}"

    def test_losses_are_finite(self):
        algo = _make_algo()
        all_metrics = _run_n_steps(algo, ROLLOUT_STEPS)
        metrics = all_metrics[-1]
        for k, v in metrics.items():
            assert np.isfinite(v), f"Non-finite metric {k}={v}"

    def test_buffer_cleared_after_update(self):
        algo = _make_algo()
        _run_n_steps(algo, ROLLOUT_STEPS)
        assert len(algo.buffer) == 0

    def test_multiple_rollouts_increment_total_updates(self):
        algo = _make_algo()
        # Run 3 full rollouts
        _run_n_steps(algo, ROLLOUT_STEPS * 3)
        assert algo.total_updates == 3


# ─────────────────────────────────────────────────────────────────────────────
# save / load
# ─────────────────────────────────────────────────────────────────────────────


class TestA2CSaveLoad:
    def test_save_creates_file(self):
        algo = _make_algo()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "a2c.pt")
            algo.save(path)
            assert Path(path).exists()

    def test_load_restores_weights(self):
        algo_src = _make_algo()
        _run_n_steps(algo_src, ROLLOUT_STEPS * 2)

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "a2c.pt")
            algo_src.save(path)

            algo_dst = _make_algo()
            algo_dst.load(path)

        for p_src, p_dst in zip(
            algo_src.policy.parameters(), algo_dst.policy.parameters()
        ):
            assert torch.allclose(p_src, p_dst)


# ─────────────────────────────────────────────────────────────────────────────
# Integration
# ─────────────────────────────────────────────────────────────────────────────


class TestA2CIntegration:
    def test_200_steps_no_error(self):
        algo = _make_algo()
        _run_n_steps(algo, 200)
        assert algo.total_steps == 200

    def test_a2c_runs_without_clipping(self):
        """A2C uses no clipping — verify it completes several rollouts cleanly."""
        algo = _make_algo(rollout_steps=ROLLOUT_STEPS)
        all_metrics = _run_n_steps(algo, ROLLOUT_STEPS * 5)
        # Should have produced 5 updates
        assert algo.total_updates == 5
        # No metric should have a 'clip_fraction' key (that's a PPO metric)
        for m in all_metrics:
            assert "clip_fraction" not in m, "A2C should not report clip_fraction"
