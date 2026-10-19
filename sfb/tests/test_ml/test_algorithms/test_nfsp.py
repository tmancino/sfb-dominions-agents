"""Tests for NFSP (Neural Fictitious Self-Play) algorithm."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
import torch
from sfb.ml.algorithms.nfsp import NFSPAlgorithm, NFSPConfig, SLBuffer

OBS_DIM = 16
N_ACTIONS = 6


def _make_config(**overrides) -> NFSPConfig:
    defaults = dict(
        obs_dim=OBS_DIM,
        n_actions=N_ACTIONS,
        hidden_sizes=(32, 16),
        rl_buffer_size=500,
        sl_buffer_size=1_000,
        rl_batch_size=16,
        sl_batch_size=16,
        rl_warmup_steps=32,
        sl_warmup_steps=32,
        seed=0,
    )
    defaults.update(overrides)
    return NFSPConfig(**defaults)


def _make_algo(**overrides) -> NFSPAlgorithm:
    return NFSPAlgorithm(config=_make_config(**overrides))


def _random_obs() -> np.ndarray:
    return np.random.randn(OBS_DIM).astype(np.float32)


def _random_mask(legal: list[int] | None = None) -> np.ndarray:
    mask = np.zeros(N_ACTIONS, dtype=bool)
    for i in (legal or [1, 3, 5]):
        mask[i] = True
    return mask


def _all_mask() -> np.ndarray:
    return np.ones(N_ACTIONS, dtype=bool)


def _fill_rl_buffer(algo: NFSPAlgorithm, n: int) -> None:
    """Fill only the RL buffer — forces anticipation=1.0 so _use_br is always True."""
    mask = _all_mask()
    orig = algo.config.anticipation
    # Temporarily force BR mode so sl_buffer also fills
    algo.config = NFSPConfig(
        **{**algo.config.__dict__, "anticipation": 1.0}
    )
    for i in range(n):
        obs = _random_obs()
        action = algo.select_action(obs, mask)
        next_obs = _random_obs()
        reward = float(np.random.randn())
        done = i % 20 == 19
        algo.store_transition(obs, action, reward, next_obs, done, mask, mask)
    # Restore
    algo.config = NFSPConfig(
        **{**algo.config.__dict__, "anticipation": orig}
    )


def _fill_buffers(algo: NFSPAlgorithm, n: int) -> None:
    """Fill both RL and SL buffers by forcing anticipation=1.0."""
    _fill_rl_buffer(algo, n)


# ─────────────────────────────────────────────────────────────────────────────
# TestSLBuffer
# ─────────────────────────────────────────────────────────────────────────────


class TestSLBuffer:
    def test_empty_buffer_len_zero(self):
        buf = SLBuffer(capacity=100, obs_dim=OBS_DIM)
        assert len(buf) == 0

    def test_len_grows_with_additions(self):
        buf = SLBuffer(capacity=100, obs_dim=OBS_DIM)
        for i in range(10):
            buf.add(np.zeros(OBS_DIM, dtype=np.float32), i % N_ACTIONS)
        assert len(buf) == 10

    def test_len_capped_at_capacity(self):
        capacity = 5
        buf = SLBuffer(capacity=capacity, obs_dim=OBS_DIM)
        for i in range(20):
            buf.add(np.zeros(OBS_DIM, dtype=np.float32), 0)
        assert len(buf) == capacity

    def test_sample_returns_correct_shapes(self):
        buf = SLBuffer(capacity=100, obs_dim=OBS_DIM)
        for i in range(50):
            buf.add(np.random.randn(OBS_DIM).astype(np.float32), i % N_ACTIONS)
        batch = buf.sample(16)
        assert batch["obs"].shape == (16, OBS_DIM)
        assert batch["actions"].shape == (16,)

    def test_sample_raises_if_too_few(self):
        buf = SLBuffer(capacity=100, obs_dim=OBS_DIM)
        buf.add(np.zeros(OBS_DIM, dtype=np.float32), 0)
        with pytest.raises(ValueError):
            buf.sample(10)

    def test_is_ready_works(self):
        buf = SLBuffer(capacity=100, obs_dim=OBS_DIM)
        assert not buf.is_ready(1)
        buf.add(np.zeros(OBS_DIM, dtype=np.float32), 0)
        assert buf.is_ready(1)
        assert not buf.is_ready(2)


# ─────────────────────────────────────────────────────────────────────────────
# TestNFSPInit
# ─────────────────────────────────────────────────────────────────────────────


class TestNFSPInit:
    def test_creates_with_defaults(self):
        algo = _make_algo()
        assert algo.name == "nfsp"

    def test_initial_steps_and_updates_zero(self):
        algo = _make_algo()
        assert algo.total_steps == 0
        assert algo.total_updates == 0

    def test_networks_created(self):
        algo = _make_algo()
        assert algo.br_net is not None
        assert algo.as_net is not None
        assert algo.br_target is not None

    def test_buffers_created(self):
        algo = _make_algo()
        assert algo.rl_buffer is not None
        assert algo.sl_buffer is not None
        assert len(algo.rl_buffer) == 0
        assert len(algo.sl_buffer) == 0


# ─────────────────────────────────────────────────────────────────────────────
# TestNFSPSelectAction
# ─────────────────────────────────────────────────────────────────────────────


class TestNFSPSelectAction:
    def test_always_returns_legal_action(self):
        algo = _make_algo()
        mask = _random_mask([1, 3, 5])
        obs = _random_obs()
        for _ in range(50):
            action = algo.select_action(obs, mask)
            assert mask[action], f"Illegal action {action} returned"

    def test_single_legal_action_always_returned(self):
        algo = _make_algo()
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[2] = True
        obs = _random_obs()
        for _ in range(20):
            assert algo.select_action(obs, mask) == 2

    def test_eval_mode_deterministic(self):
        algo = _make_algo()
        algo.set_eval_mode()
        mask = _all_mask()
        obs = _random_obs()
        actions = {algo.select_action(obs, mask) for _ in range(20)}
        assert len(actions) == 1, "Eval mode must be deterministic"

    def test_sometimes_uses_br_policy(self):
        """With anticipation=0.5, both BR and AS paths should trigger over 200 calls."""
        algo = _make_algo(anticipation=0.5)
        mask = _all_mask()
        obs = _random_obs()
        br_used = 0
        as_used = 0
        for _ in range(200):
            algo.select_action(obs, mask)
            if algo._use_br:
                br_used += 1
            else:
                as_used += 1
        assert br_used > 0, "BR policy never selected"
        assert as_used > 0, "AS policy never selected"


# ─────────────────────────────────────────────────────────────────────────────
# TestNFSPStoreTransition
# ─────────────────────────────────────────────────────────────────────────────


class TestNFSPStoreTransition:
    def test_total_steps_increments(self):
        algo = _make_algo()
        mask = _all_mask()
        obs = _random_obs()
        algo.select_action(obs, mask)
        algo.store_transition(obs, 0, 1.0, obs, False, mask, mask)
        assert algo.total_steps == 1

    def test_rl_buffer_grows_every_step(self):
        algo = _make_algo()
        mask = _all_mask()
        for i in range(10):
            obs = _random_obs()
            algo.select_action(obs, mask)
            algo.store_transition(obs, 0, 0.0, obs, False, mask, mask)
        assert len(algo.rl_buffer) == 10

    def test_sl_buffer_grows_on_br_steps(self):
        """With anticipation=1.0, every step is BR — sl_buffer should fill."""
        algo = _make_algo(anticipation=1.0)
        mask = _all_mask()
        N = 20
        for _ in range(N):
            obs = _random_obs()
            algo.select_action(obs, mask)
            algo.store_transition(obs, 0, 0.0, obs, False, mask, mask)
        assert len(algo.sl_buffer) == N

    def test_sl_buffer_does_not_grow_on_as_steps(self):
        """With anticipation=0.0, every step is AS — sl_buffer stays empty."""
        algo = _make_algo(anticipation=0.0)
        mask = _all_mask()
        for _ in range(20):
            obs = _random_obs()
            algo.select_action(obs, mask)
            algo.store_transition(obs, 0, 0.0, obs, False, mask, mask)
        assert len(algo.sl_buffer) == 0


# ─────────────────────────────────────────────────────────────────────────────
# TestNFSPUpdate
# ─────────────────────────────────────────────────────────────────────────────


class TestNFSPUpdate:
    def test_no_op_during_warmup(self):
        algo = _make_algo(rl_warmup_steps=100, sl_warmup_steps=100)
        mask = _all_mask()
        # Fill 10 steps — well below warmup
        for _ in range(10):
            obs = _random_obs()
            algo.select_action(obs, mask)
            algo.store_transition(obs, 0, 0.0, obs, False, mask, mask)
        metrics = algo.update()
        assert metrics == {}
        assert algo.total_updates == 0

    def test_after_warmup_returns_metrics(self):
        algo = _make_algo(anticipation=1.0)
        _fill_buffers(algo, 50)  # above warmup=32
        metrics = algo.update()
        assert metrics != {}
        # At least one of the losses should be present
        assert "br_loss" in metrics or "as_loss" in metrics

    def test_returned_values_are_finite(self):
        algo = _make_algo(anticipation=1.0)
        _fill_buffers(algo, 50)
        metrics = algo.update()
        for k, v in metrics.items():
            assert np.isfinite(v), f"Non-finite metric {k}={v}"

    def test_total_updates_increments_after_update(self):
        algo = _make_algo(anticipation=1.0)
        _fill_buffers(algo, 50)
        algo.update()
        assert algo.total_updates == 1

    def test_br_target_gets_hard_copied(self):
        """With rl_target_update_freq=1, after every BR update target equals online."""
        algo = _make_algo(anticipation=1.0, rl_target_update_freq=1)
        _fill_buffers(algo, 50)
        algo.update()
        # After update with freq=1, the target should have been copied from online
        for p_online, p_target in zip(algo.br_net.parameters(), algo.br_target.parameters()):
            assert torch.allclose(p_online, p_target), "br_target not hard-copied from br_net"


# ─────────────────────────────────────────────────────────────────────────────
# TestNFSPSaveLoad
# ─────────────────────────────────────────────────────────────────────────────


class TestNFSPSaveLoad:
    def test_save_creates_file(self):
        algo = _make_algo()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "nfsp.pt")
            algo.save(path)
            assert Path(path).exists()

    def test_load_restores_br_net_weights(self):
        algo_src = _make_algo(anticipation=1.0)
        _fill_buffers(algo_src, 50)
        for _ in range(3):
            algo_src.update()

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "nfsp.pt")
            algo_src.save(path)
            algo_dst = _make_algo()
            algo_dst.load(path)

        for p_src, p_dst in zip(
            algo_src.br_net.parameters(), algo_dst.br_net.parameters()
        ):
            assert torch.allclose(p_src, p_dst), "br_net weights not restored"

    def test_load_restores_as_net_weights(self):
        algo_src = _make_algo(anticipation=1.0)
        _fill_buffers(algo_src, 50)
        for _ in range(3):
            algo_src.update()

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "nfsp.pt")
            algo_src.save(path)
            algo_dst = _make_algo()
            algo_dst.load(path)

        for p_src, p_dst in zip(
            algo_src.as_net.parameters(), algo_dst.as_net.parameters()
        ):
            assert torch.allclose(p_src, p_dst), "as_net weights not restored"


# ─────────────────────────────────────────────────────────────────────────────
# TestNFSPIntegration
# ─────────────────────────────────────────────────────────────────────────────


class TestNFSPIntegration:
    def test_200_steps_no_error(self):
        """200 steps with both warmups triggered — no exception."""
        algo = _make_algo(anticipation=1.0)
        mask = _all_mask()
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

    def test_pure_average_strategy_anticipation_zero(self):
        """anticipation=0.0 → pure AS mode: sl_buffer never fills, br updates skip."""
        algo = _make_algo(anticipation=0.0)
        mask = _all_mask()
        for _ in range(50):
            obs = _random_obs()
            algo.select_action(obs, mask)
            algo.store_transition(obs, 0, 0.0, obs, False, mask, mask)
        # SL buffer should be empty — no BR steps ever happened
        assert len(algo.sl_buffer) == 0
        # AS update should be a no-op (sl_buffer never filled)
        metrics = algo.update()
        assert "as_loss" not in metrics

    def test_pure_br_strategy_anticipation_one(self):
        """anticipation=1.0 → pure BR mode: sl_buffer fills, both updates run."""
        algo = _make_algo(anticipation=1.0)
        mask = _all_mask()
        for _ in range(50):
            obs = _random_obs()
            algo.select_action(obs, mask)
            algo.store_transition(obs, 0, 0.0, obs, False, mask, mask)
        # SL buffer should have grown
        assert len(algo.sl_buffer) > 0
        # After warmup, both updates should run
        metrics = algo.update()
        assert "br_loss" in metrics
        assert "as_loss" in metrics
