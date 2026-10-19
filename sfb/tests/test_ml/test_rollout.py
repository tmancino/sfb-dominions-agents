"""Tests for RolloutBuffer — add, clear, to_tensors, GAE computation."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sfb.ml.rollout import RolloutBuffer


def _make_obs(val: float = 0.0) -> np.ndarray:
    """Create a 72-dim observation vector."""
    return np.full(72, val, dtype=np.float32)


def _make_mask(legal: list[int] | None = None) -> np.ndarray:
    """Create an action mask with given legal indices."""
    mask = np.zeros(24, dtype=bool)
    if legal:
        for i in legal:
            mask[i] = True
    else:
        mask[0] = True
    return mask


class TestRolloutBufferBasics:
    """Basic add/clear/len operations."""

    def test_empty_buffer(self):
        buf = RolloutBuffer()
        assert len(buf) == 0

    def test_add_increases_length(self):
        buf = RolloutBuffer()
        buf.add(
            obs=_make_obs(),
            action=0,
            log_prob=-0.5,
            value=1.0,
            reward=0.1,
            done=False,
        )
        assert len(buf) == 1

    def test_add_multiple(self):
        buf = RolloutBuffer()
        for i in range(10):
            buf.add(
                obs=_make_obs(float(i)),
                action=i % 24,
                log_prob=-0.3,
                value=float(i),
                reward=0.1 * i,
                done=(i == 9),
            )
        assert len(buf) == 10

    def test_clear_resets(self):
        buf = RolloutBuffer()
        for _ in range(5):
            buf.add(
                obs=_make_obs(),
                action=0,
                log_prob=-0.5,
                value=1.0,
                reward=0.1,
                done=False,
            )
        assert len(buf) == 5
        buf.clear()
        assert len(buf) == 0
        assert buf.observations == []
        assert buf.actions == []
        assert buf.action_masks == []

    def test_add_with_action_mask(self):
        buf = RolloutBuffer()
        mask = _make_mask([0, 5, 10])
        buf.add(
            obs=_make_obs(),
            action=5,
            log_prob=-0.2,
            value=1.0,
            reward=0.0,
            done=False,
            action_mask=mask,
        )
        assert len(buf.action_masks) == 1
        np.testing.assert_array_equal(buf.action_masks[0], mask)

    def test_add_without_action_mask(self):
        buf = RolloutBuffer()
        buf.add(
            obs=_make_obs(),
            action=0,
            log_prob=-0.5,
            value=1.0,
            reward=0.1,
            done=False,
            action_mask=None,
        )
        assert len(buf.action_masks) == 0


class TestToTensors:
    """to_tensors() produces correct shapes and dtypes."""

    def _fill_buffer(self, n: int = 8, with_masks: bool = True) -> RolloutBuffer:
        buf = RolloutBuffer()
        for i in range(n):
            mask = _make_mask([i % 24]) if with_masks else None
            buf.add(
                obs=_make_obs(float(i)),
                action=i % 24,
                log_prob=-0.5,
                value=float(i),
                reward=0.1 * i,
                done=(i == n - 1),
                action_mask=mask,
            )
        return buf

    def test_tensor_shapes(self):
        buf = self._fill_buffer(8)
        tensors = buf.to_tensors()
        assert tensors["observations"].shape == (8, 72)
        assert tensors["actions"].shape == (8,)
        assert tensors["log_probs"].shape == (8,)
        assert tensors["values"].shape == (8,)
        assert tensors["rewards"].shape == (8,)
        assert tensors["dones"].shape == (8,)
        assert tensors["action_masks"].shape == (8, 24)

    def test_tensor_dtypes(self):
        buf = self._fill_buffer(4)
        tensors = buf.to_tensors()
        assert tensors["observations"].dtype == torch.float32
        assert tensors["actions"].dtype == torch.long
        assert tensors["log_probs"].dtype == torch.float32
        assert tensors["values"].dtype == torch.float32
        assert tensors["rewards"].dtype == torch.float32
        assert tensors["dones"].dtype == torch.float32
        assert tensors["action_masks"].dtype == torch.bool

    def test_no_action_masks_key(self):
        """If no masks were added, action_masks key is absent."""
        buf = self._fill_buffer(4, with_masks=False)
        tensors = buf.to_tensors()
        assert "action_masks" not in tensors

    def test_tensor_values_match_input(self):
        buf = RolloutBuffer()
        obs = _make_obs(3.14)
        buf.add(obs=obs, action=7, log_prob=-1.2, value=2.5, reward=0.3, done=True)
        tensors = buf.to_tensors()
        np.testing.assert_allclose(tensors["observations"][0].numpy(), obs, atol=1e-6)
        assert tensors["actions"][0].item() == 7
        assert tensors["log_probs"][0].item() == pytest.approx(-1.2, abs=1e-6)
        assert tensors["values"][0].item() == pytest.approx(2.5, abs=1e-6)
        assert tensors["rewards"][0].item() == pytest.approx(0.3, abs=1e-6)
        assert tensors["dones"][0].item() == pytest.approx(1.0)  # True -> 1.0


class TestGAEComputation:
    """compute_returns_and_advantages produces correct shapes and reasonable values."""

    def test_gae_shapes(self):
        buf = RolloutBuffer()
        for i in range(16):
            buf.add(
                obs=_make_obs(),
                action=0,
                log_prob=-0.5,
                value=1.0,
                reward=0.1,
                done=False,
            )
        returns, advantages = buf.compute_returns_and_advantages(last_value=1.0)
        assert returns.shape == (16,)
        assert advantages.shape == (16,)
        assert returns.dtype == np.float32
        assert advantages.dtype == np.float32

    def test_gae_terminal_episode(self):
        """Terminal episode: last done=True, bootstrap from 0 effectively."""
        buf = RolloutBuffer()
        # 3-step episode with done at the end
        buf.add(obs=_make_obs(), action=0, log_prob=-0.5, value=0.0, reward=1.0, done=False)
        buf.add(obs=_make_obs(), action=0, log_prob=-0.5, value=0.0, reward=1.0, done=False)
        buf.add(obs=_make_obs(), action=0, log_prob=-0.5, value=0.0, reward=1.0, done=True)

        returns, advantages = buf.compute_returns_and_advantages(last_value=0.0, gamma=0.99, gae_lambda=1.0)
        # With lambda=1 and values=0, advantages = discounted returns
        # Step 2 (done): advantage = reward_2 + 0 - 0 = 1.0
        # Step 1: advantage = reward_1 + gamma*V(2) - V(1) + gamma*lambda*(1-done_1)*adv_2
        #        = 1.0 + 0 - 0 + 0.99*1.0*1.0 = 1.99
        assert returns.shape == (3,)
        assert advantages[2] == pytest.approx(1.0, abs=1e-5)
        assert advantages[1] == pytest.approx(1.99, abs=1e-4)

    def test_returns_equal_advantages_plus_values(self):
        """Returns = advantages + values by definition."""
        buf = RolloutBuffer()
        values = [1.0, 2.0, 3.0, 4.0]
        for i, v in enumerate(values):
            buf.add(
                obs=_make_obs(),
                action=0,
                log_prob=-0.5,
                value=v,
                reward=0.5,
                done=False,
            )
        returns, advantages = buf.compute_returns_and_advantages(last_value=5.0)
        values_arr = np.array(values, dtype=np.float32)
        np.testing.assert_allclose(returns, advantages + values_arr, atol=1e-5)

    def test_gae_all_zeros(self):
        """All-zero rewards and values produce near-zero advantages."""
        buf = RolloutBuffer()
        for _ in range(5):
            buf.add(
                obs=_make_obs(),
                action=0,
                log_prob=-0.5,
                value=0.0,
                reward=0.0,
                done=False,
            )
        returns, advantages = buf.compute_returns_and_advantages(last_value=0.0)
        np.testing.assert_allclose(advantages, 0.0, atol=1e-7)
        np.testing.assert_allclose(returns, 0.0, atol=1e-7)
