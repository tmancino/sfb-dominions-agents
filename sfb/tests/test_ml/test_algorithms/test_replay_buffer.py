"""Tests for the shared off-policy replay buffer."""
from __future__ import annotations

import numpy as np
import pytest
from sfb.ml.replay_buffer import ReplayBuffer

OBS_DIM = 16
N_ACTIONS = 8
CAPACITY = 100


def _make_buf(cap: int = CAPACITY) -> ReplayBuffer:
    return ReplayBuffer(capacity=cap, obs_dim=OBS_DIM, n_actions=N_ACTIONS)


def _add_n(buf: ReplayBuffer, n: int, done_at: int | None = None) -> None:
    for i in range(n):
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.ones(N_ACTIONS, dtype=bool)
        buf.add(obs, i % N_ACTIONS, float(i), obs, i == done_at, mask, mask)


class TestReplayBufferBasics:
    def test_empty_buffer_len_zero(self):
        buf = _make_buf()
        assert len(buf) == 0

    def test_len_grows_with_additions(self):
        buf = _make_buf()
        _add_n(buf, 50)
        assert len(buf) == 50

    def test_len_capped_at_capacity(self):
        buf = _make_buf(cap=30)
        _add_n(buf, 60)  # double the capacity
        assert len(buf) == 30

    def test_is_ready_below_threshold(self):
        buf = _make_buf()
        _add_n(buf, 10)
        assert not buf.is_ready(50)

    def test_is_ready_above_threshold(self):
        buf = _make_buf()
        _add_n(buf, 60)
        assert buf.is_ready(50)

    def test_repr_contains_size(self):
        buf = _make_buf()
        _add_n(buf, 10)
        assert "10/" in repr(buf)


class TestReplayBufferSampling:
    def test_sample_returns_correct_shapes(self):
        buf = _make_buf()
        _add_n(buf, 80)
        batch = buf.sample(batch_size=32)
        assert batch["obs"].shape == (32, OBS_DIM)
        assert batch["next_obs"].shape == (32, OBS_DIM)
        assert batch["actions"].shape == (32,)
        assert batch["rewards"].shape == (32,)
        assert batch["dones"].shape == (32,)
        assert batch["masks"].shape == (32, N_ACTIONS)
        assert batch["next_masks"].shape == (32, N_ACTIONS)

    def test_sample_raises_if_too_few_transitions(self):
        buf = _make_buf()
        _add_n(buf, 10)
        with pytest.raises(ValueError, match="Buffer has"):
            buf.sample(batch_size=50)

    def test_sample_actions_within_range(self):
        buf = _make_buf()
        _add_n(buf, 80)
        batch = buf.sample(32)
        assert (batch["actions"] >= 0).all()
        assert (batch["actions"] < N_ACTIONS).all()

    def test_done_flag_stored_correctly(self):
        buf = _make_buf()
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        mask = np.ones(N_ACTIONS, dtype=bool)
        buf.add(obs, 0, 1.0, obs, True, mask, mask)  # done=True
        buf.add(obs, 0, 0.0, obs, False, mask, mask)  # done=False
        # Sample both — can't guarantee which we get, but done values
        # should be exactly 0.0 or 1.0
        for _ in range(20):
            batch = buf.sample(1)
            assert batch["dones"][0] in (0.0, 1.0)

    def test_circular_overwrite_preserves_size(self):
        buf = _make_buf(cap=10)
        _add_n(buf, 25)  # way over capacity
        assert len(buf) == 10

    def test_oldest_data_overwritten(self):
        buf = _make_buf(cap=5)
        # Fill with reward=0
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        mask = np.ones(N_ACTIONS, dtype=bool)
        for _ in range(5):
            buf.add(obs, 0, 0.0, obs, False, mask, mask)
        # Overwrite all with reward=99
        for _ in range(5):
            buf.add(obs, 0, 99.0, obs, False, mask, mask)
        batch = buf.sample(5)
        assert (batch["rewards"] == 99.0).all()


class TestReplayBufferTensors:
    def test_to_tensors_returns_dict_of_tensors(self):
        torch = pytest.importorskip("torch")
        buf = _make_buf()
        _add_n(buf, 80)
        tensors = buf.to_tensors(torch.device("cpu"), batch_size=16)
        assert tensors["obs"].shape == (16, OBS_DIM)
        assert tensors["obs"].dtype == torch.float32
        assert tensors["actions"].dtype == torch.long
        assert tensors["masks"].dtype == torch.bool

    def test_to_tensors_raises_if_too_few(self):
        torch = pytest.importorskip("torch")
        buf = _make_buf()
        _add_n(buf, 5)
        with pytest.raises(ValueError):
            buf.to_tensors(torch.device("cpu"), batch_size=50)
