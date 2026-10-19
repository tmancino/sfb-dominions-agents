"""Tests for REINFORCE algorithm."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
import torch
from sfb.ml.algorithms.reinforce import REINFORCEAlgorithm, REINFORCEConfig

OBS_DIM = 32
N_ACTIONS = 8


def _make_config(**overrides) -> REINFORCEConfig:
    defaults = dict(
        obs_dim=OBS_DIM,
        n_actions=N_ACTIONS,
        hidden_sizes=(32, 16),
        lr=1e-3,
        gamma=0.99,
        entropy_coef=0.01,
        use_baseline=True,
        seed=0,
    )
    defaults.update(overrides)
    return REINFORCEConfig(**defaults)


def _make_algo(**overrides) -> REINFORCEAlgorithm:
    return REINFORCEAlgorithm(config=_make_config(**overrides))


def _random_obs() -> np.ndarray:
    return np.random.randn(OBS_DIM).astype(np.float32)


def _random_mask(legal: list[int] | None = None) -> np.ndarray:
    mask = np.zeros(N_ACTIONS, dtype=bool)
    for i in (legal or [0, 2, 5]):
        mask[i] = True
    return mask


def _run_episode(
    algo: REINFORCEAlgorithm,
    n_steps: int = 10,
    mask: np.ndarray | None = None,
    done_at_end: bool = True,
) -> dict:
    """Run a short episode and return the metrics from the final update."""
    if mask is None:
        mask = np.ones(N_ACTIONS, dtype=bool)
    metrics: dict = {}
    for i in range(n_steps):
        obs = _random_obs()
        action = algo.select_action(obs, mask)
        reward = float(np.random.randn())
        next_obs = _random_obs()
        done = done_at_end and (i == n_steps - 1)
        algo.store_transition(obs, action, reward, next_obs, done, mask, mask)
        m = algo.update()
        if m:
            metrics = m
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Initialization
# ─────────────────────────────────────────────────────────────────────────────


class TestREINFORCEInit:
    def test_creates_with_defaults(self):
        algo = _make_algo()
        assert algo.name == "reinforce"

    def test_initial_steps_zero(self):
        algo = _make_algo()
        assert algo.total_steps == 0

    def test_initial_updates_zero(self):
        algo = _make_algo()
        assert algo.total_updates == 0

    def test_actor_created(self):
        algo = _make_algo()
        assert algo.actor is not None

    def test_episode_buffer_empty(self):
        algo = _make_algo()
        assert len(algo._reward_buf) == 0
        assert not algo._episode_done


# ─────────────────────────────────────────────────────────────────────────────
# select_action
# ─────────────────────────────────────────────────────────────────────────────


class TestREINFORCESelectAction:
    def test_returns_legal_action(self):
        algo = _make_algo()
        mask = _random_mask([1, 4, 7])
        obs = _random_obs()
        for _ in range(20):
            action = algo.select_action(obs, mask)
            assert mask[action], f"Illegal action {action} returned"

    def test_single_legal_action_always_returned(self):
        algo = _make_algo()
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[3] = True
        obs = _random_obs()
        for _ in range(10):
            assert algo.select_action(obs, mask) == 3

    def test_eval_mode_deterministic(self):
        algo = _make_algo()
        algo.set_eval_mode()
        mask = np.ones(N_ACTIONS, dtype=bool)
        obs = _random_obs()
        actions = {algo.select_action(obs, mask) for _ in range(20)}
        assert len(actions) == 1

    def test_train_mode_can_explore(self):
        algo = _make_algo()
        algo.set_train_mode()
        mask = np.ones(N_ACTIONS, dtype=bool)
        obs = _random_obs()
        actions = {algo.select_action(obs, mask) for _ in range(100)}
        assert len(actions) > 1


# ─────────────────────────────────────────────────────────────────────────────
# update
# ─────────────────────────────────────────────────────────────────────────────


class TestREINFORCEUpdate:
    def test_noop_before_episode_done(self):
        algo = _make_algo()
        mask = np.ones(N_ACTIONS, dtype=bool)
        # Store transitions but never set done=True
        for _ in range(5):
            obs = _random_obs()
            action = algo.select_action(obs, mask)
            algo.store_transition(obs, action, 1.0, _random_obs(), False, mask, mask)
            metrics = algo.update()
            assert metrics == {}
        assert algo.total_updates == 0

    def test_returns_metrics_after_done(self):
        algo = _make_algo()
        metrics = _run_episode(algo, n_steps=5, done_at_end=True)
        assert metrics != {}

    def test_metrics_have_right_keys(self):
        algo = _make_algo()
        metrics = _run_episode(algo, n_steps=5, done_at_end=True)
        for key in ("policy_loss", "entropy", "mean_return"):
            assert key in metrics, f"Missing metric key: {key}"

    def test_losses_are_finite(self):
        algo = _make_algo()
        metrics = _run_episode(algo, n_steps=5, done_at_end=True)
        for k, v in metrics.items():
            assert np.isfinite(v), f"Non-finite metric {k}={v}"

    def test_episode_buffer_cleared_after_update(self):
        algo = _make_algo()
        _run_episode(algo, n_steps=5, done_at_end=True)
        # After update, buffer must be empty and episode_done reset
        assert len(algo._reward_buf) == 0
        assert not algo._episode_done

    def test_multiple_episodes_increment_total_updates(self):
        algo = _make_algo()
        for _ in range(3):
            _run_episode(algo, n_steps=5, done_at_end=True)
        assert algo.total_updates == 3


# ─────────────────────────────────────────────────────────────────────────────
# save / load
# ─────────────────────────────────────────────────────────────────────────────


class TestREINFORCESaveLoad:
    def test_save_creates_file(self):
        algo = _make_algo()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "reinforce.pt")
            algo.save(path)
            assert Path(path).exists()

    def test_load_restores_weights(self):
        algo_src = _make_algo()
        # Run a few episodes to update weights
        for _ in range(3):
            _run_episode(algo_src, n_steps=5, done_at_end=True)

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "reinforce.pt")
            algo_src.save(path)

            algo_dst = _make_algo()
            algo_dst.load(path)

        for p_src, p_dst in zip(algo_src.actor.parameters(), algo_dst.actor.parameters()):
            assert torch.allclose(p_src, p_dst)


# ─────────────────────────────────────────────────────────────────────────────
# Integration
# ─────────────────────────────────────────────────────────────────────────────


class TestREINFORCEIntegration:
    def test_100_steps_no_error(self):
        algo = _make_algo()
        mask = np.ones(N_ACTIONS, dtype=bool)
        episode_len = 10
        for i in range(100):
            obs = _random_obs()
            action = algo.select_action(obs, mask)
            reward = float(np.random.randn())
            next_obs = _random_obs()
            done = (i + 1) % episode_len == 0
            algo.store_transition(obs, action, reward, next_obs, done, mask, mask)
            algo.update()

        assert algo.total_steps == 100

    def test_total_steps_tracked_correctly(self):
        algo = _make_algo()
        mask = np.ones(N_ACTIONS, dtype=bool)
        n = 37
        for i in range(n):
            obs = _random_obs()
            action = algo.select_action(obs, mask)
            done = (i == n - 1)
            algo.store_transition(obs, action, 0.0, _random_obs(), done, mask, mask)
            algo.update()

        assert algo.total_steps == n
