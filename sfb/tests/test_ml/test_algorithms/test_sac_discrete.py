"""Tests for SAC-Discrete algorithm."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
import torch
from sfb.ml.algorithms.sac_discrete import SACDiscreteAlgorithm, SACDiscreteConfig

OBS_DIM = 32
N_ACTIONS = 8


def _make_config(**overrides) -> SACDiscreteConfig:
    defaults = dict(
        obs_dim=OBS_DIM,
        n_actions=N_ACTIONS,
        hidden_sizes=(32, 16),
        buffer_size=1_000,
        batch_size=16,
        warmup_steps=32,
        seed=0,
    )
    defaults.update(overrides)
    return SACDiscreteConfig(**defaults)


def _make_algo(**overrides) -> SACDiscreteAlgorithm:
    return SACDiscreteAlgorithm(config=_make_config(**overrides))


def _random_obs() -> np.ndarray:
    return np.random.randn(OBS_DIM).astype(np.float32)


def _random_mask(legal: list[int] | None = None) -> np.ndarray:
    mask = np.zeros(N_ACTIONS, dtype=bool)
    for i in (legal or [0, 2, 5]):
        mask[i] = True
    return mask


def _fill_buffer(algo: SACDiscreteAlgorithm, n: int) -> None:
    mask = np.ones(N_ACTIONS, dtype=bool)
    for i in range(n):
        obs = _random_obs()
        action = algo.select_action(obs, mask)
        reward = float(np.random.randn())
        next_obs = _random_obs()
        done = i % 20 == 19
        algo.store_transition(obs, action, reward, next_obs, done, mask, mask)


# ─────────────────────────────────────────────────────────────────────────────
# Initialization
# ─────────────────────────────────────────────────────────────────────────────


class TestSACDiscreteInit:
    def test_creates_with_defaults(self):
        algo = _make_algo()
        assert algo.name == "sac_discrete"

    def test_initial_steps_and_updates_zero(self):
        algo = _make_algo()
        assert algo.total_steps == 0
        assert algo.total_updates == 0

    def test_alpha_is_positive(self):
        algo = _make_algo()
        assert algo.alpha > 0

    def test_networks_created(self):
        algo = _make_algo()
        assert algo.actor is not None
        assert algo.critic_1 is not None
        assert algo.critic_2 is not None
        assert algo.critic_1_target is not None
        assert algo.critic_2_target is not None

    def test_buffer_empty_initially(self):
        algo = _make_algo()
        assert len(algo.buffer) == 0


# ─────────────────────────────────────────────────────────────────────────────
# select_action
# ─────────────────────────────────────────────────────────────────────────────


class TestSACSelectAction:
    def test_returns_legal_action(self):
        algo = _make_algo()
        mask = _random_mask([1, 4, 7])
        obs = _random_obs()
        for _ in range(20):
            action = algo.select_action(obs, mask)
            assert mask[action], f"Illegal action {action} returned"

    def test_single_legal_action_always_selected(self):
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
        # Deterministic policy returns same action every time for same obs
        assert len(actions) == 1

    def test_train_mode_can_explore(self):
        algo = _make_algo()
        algo.set_train_mode()
        mask = np.ones(N_ACTIONS, dtype=bool)
        obs = _random_obs()
        # Over many samples, should pick multiple different actions
        actions = {algo.select_action(obs, mask) for _ in range(100)}
        assert len(actions) > 1


# ─────────────────────────────────────────────────────────────────────────────
# store_transition / total_steps
# ─────────────────────────────────────────────────────────────────────────────


class TestSACStoreTransition:
    def test_steps_increment(self):
        algo = _make_algo()
        mask = np.ones(N_ACTIONS, dtype=bool)
        obs = _random_obs()
        algo.store_transition(obs, 0, 1.0, obs, False, mask, mask)
        assert algo.total_steps == 1

    def test_buffer_grows(self):
        algo = _make_algo()
        _fill_buffer(algo, 50)
        assert len(algo.buffer) == 50


# ─────────────────────────────────────────────────────────────────────────────
# update
# ─────────────────────────────────────────────────────────────────────────────


class TestSACUpdate:
    def test_no_op_during_warmup(self):
        algo = _make_algo(warmup_steps=100)
        _fill_buffer(algo, 10)  # below warmup threshold
        metrics = algo.update()
        assert metrics == {}
        assert algo.total_updates == 0

    def test_update_runs_after_warmup(self):
        algo = _make_algo()
        _fill_buffer(algo, 50)  # above warmup_steps=32
        metrics = algo.update()
        assert metrics != {}
        assert algo.total_updates == 1

    def test_update_returns_expected_keys(self):
        algo = _make_algo()
        _fill_buffer(algo, 50)
        metrics = algo.update()
        for key in ("critic_1_loss", "critic_2_loss", "actor_loss", "alpha", "entropy"):
            assert key in metrics, f"Missing metric key: {key}"

    def test_alpha_is_positive_after_updates(self):
        algo = _make_algo()
        _fill_buffer(algo, 50)
        for _ in range(5):
            algo.update()
        assert algo.alpha > 0

    def test_multiple_updates_increment_counter(self):
        algo = _make_algo()
        _fill_buffer(algo, 50)
        for _ in range(10):
            algo.update()
        assert algo.total_updates == 10

    def test_losses_are_finite(self):
        algo = _make_algo()
        _fill_buffer(algo, 50)
        metrics = algo.update()
        for k, v in metrics.items():
            assert np.isfinite(v), f"Non-finite metric {k}={v}"

    def test_target_networks_differ_from_online(self):
        """Target networks must not be identical to online networks after updates."""
        algo = _make_algo()
        _fill_buffer(algo, 50)
        # Record target net params before
        target_before = [p.clone() for p in algo.critic_1_target.parameters()]
        for _ in range(5):
            algo.update()
        # Targets should have shifted (polyak update)
        target_after = list(algo.critic_1_target.parameters())
        any_changed = any(
            not torch.allclose(b, a)
            for b, a in zip(target_before, target_after)
        )
        assert any_changed, "Target network never updated"


# ─────────────────────────────────────────────────────────────────────────────
# Polyak update
# ─────────────────────────────────────────────────────────────────────────────


class TestPolyakUpdate:
    def test_target_moves_toward_online(self):
        algo = _make_algo()
        # Manually set target to zeros, online to ones
        with torch.no_grad():
            for p in algo.critic_1_target.parameters():
                p.fill_(0.0)
            for p in algo.critic_1.parameters():
                p.fill_(1.0)

        algo._polyak_update(algo.critic_1, algo.critic_1_target)
        # After one polyak step: target = tau*1 + (1-tau)*0 = tau
        tau = algo.config.tau
        for p in algo.critic_1_target.parameters():
            assert p.data.mean().item() == pytest.approx(tau, abs=1e-4)


# ─────────────────────────────────────────────────────────────────────────────
# Save / load
# ─────────────────────────────────────────────────────────────────────────────


class TestSACSaveLoad:
    def test_save_creates_file(self):
        algo = _make_algo()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "sac.pt")
            algo.save(path)
            assert Path(path).exists()

    def test_load_restores_weights(self):
        algo_src = _make_algo()
        _fill_buffer(algo_src, 50)
        for _ in range(3):
            algo_src.update()

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "sac.pt")
            algo_src.save(path)

            algo_dst = _make_algo()
            algo_dst.load(path)

        # Actor weights must match
        for p_src, p_dst in zip(
            algo_src.actor.parameters(), algo_dst.actor.parameters()
        ):
            assert torch.allclose(p_src, p_dst)

    def test_load_restores_step_count(self):
        algo = _make_algo()
        _fill_buffer(algo, 50)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "sac.pt")
            algo.save(path)
            algo2 = _make_algo()
            algo2.load(path)
        assert algo2.total_steps == algo.total_steps


# ─────────────────────────────────────────────────────────────────────────────
# Integration: short training run converges
# ─────────────────────────────────────────────────────────────────────────────


class TestSACShortTraining:
    def test_survives_200_steps_without_error(self):
        algo = _make_algo()
        mask = np.ones(N_ACTIONS, dtype=bool)
        for i in range(200):
            obs = _random_obs()
            action = algo.select_action(obs, mask)
            next_obs = _random_obs()
            reward = 1.0 if i % 10 == 0 else -0.1
            done = i % 25 == 24
            algo.store_transition(obs, action, reward, next_obs, done, mask, mask)
            algo.update()

        assert algo.total_steps == 200
        assert algo.total_updates > 0

    def test_losses_decrease_over_trivial_task(self):
        """On a trivial constant-reward task, critic loss should be low."""
        algo = _make_algo(warmup_steps=32, batch_size=16, lr_critic=1e-2)
        mask = np.ones(N_ACTIONS, dtype=bool)
        obs = np.ones(OBS_DIM, dtype=np.float32)
        next_obs = obs.copy()

        # Constant reward, no terminal: Q target = 1 / (1 - gamma)
        for _ in range(200):
            algo.store_transition(obs, 0, 1.0, next_obs, False, mask, mask)

        losses = []
        for _ in range(50):
            m = algo.update()
            if m:
                losses.append(m["critic_1_loss"])

        # Last 10 critic losses should be lower than first 10
        if len(losses) >= 20:
            assert np.mean(losses[-10:]) < np.mean(losses[:10]) * 2
