"""Tests for reward wiring: delta computation, reset, and non-zero rewards.

Tests the SingleAgentWrapper reward delta fix (Problem 1) and verifies
that rewards are properly computed as per-step deltas rather than
ever-growing cumulative totals.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from sfb.ml.env_wrapper import SingleAgentWrapper


def _make_mock_env(agents=None, cumulative_rewards=None):
    """Create a mock SFBEnv with controllable cumulative_rewards."""
    env = MagicMock()
    agents = agents or ["ship_a", "ship_b"]
    env.agents = agents
    env.agent_selection = agents[0]
    env._cumulative_rewards = dict(cumulative_rewards or {a: 0.0 for a in agents})
    env.terminations = {a: False for a in agents}
    env.truncations = {a: False for a in agents}

    # observe returns valid obs dict
    obs = np.zeros(150, dtype=np.float32)
    mask = np.ones(33, dtype=np.float32)
    env.observe.return_value = {"observation": obs, "action_mask": mask}

    return env


def _make_config(**overrides):
    """Create a minimal TrainingConfig."""
    from sfb.ml.config import TrainingConfig
    defaults = {
        "scenario": "cadet_duel",
        "obs_dim": 150,
        "n_actions": 33,
    }
    defaults.update(overrides)
    return TrainingConfig(**defaults)


class TestRewardDeltaComputation:
    """Problem 1: Verify reward delta (not cumulative) is returned."""

    def test_first_step_reward_equals_cumulative(self):
        """On first step, delta == cumulative since prev is 0."""
        config = _make_config()
        wrapper = SingleAgentWrapper(config)
        env = _make_mock_env()
        wrapper._env = env
        wrapper._learning_agent = "ship_a"
        wrapper._opponent_agents = ["ship_b"]
        wrapper._prev_cumulative_reward = 0.0

        # After step, cumulative is 0.5
        env._cumulative_rewards["ship_a"] = 0.5
        # Make agent_selection point to learning agent so step is taken
        env.agent_selection = "ship_a"

        _, reward, _, _, _ = wrapper.step(0)
        assert reward == pytest.approx(0.5)

    def test_second_step_returns_delta_not_cumulative(self):
        """Second step returns only the NEW reward, not the total."""
        config = _make_config()
        wrapper = SingleAgentWrapper(config)
        env = _make_mock_env()
        wrapper._env = env
        wrapper._learning_agent = "ship_a"
        wrapper._opponent_agents = ["ship_b"]
        wrapper._prev_cumulative_reward = 0.0

        # Step 1: cumulative goes to 0.5
        env._cumulative_rewards["ship_a"] = 0.5
        env.agent_selection = "ship_a"
        _, r1, _, _, _ = wrapper.step(0)
        assert r1 == pytest.approx(0.5)

        # Step 2: cumulative goes to 0.8 (delta = 0.3)
        env._cumulative_rewards["ship_a"] = 0.8
        env.agent_selection = "ship_a"
        _, r2, _, _, _ = wrapper.step(0)
        assert r2 == pytest.approx(0.3)

    def test_many_steps_return_correct_deltas(self):
        """Verify deltas across multiple steps with varying reward sizes."""
        config = _make_config()
        wrapper = SingleAgentWrapper(config)
        env = _make_mock_env()
        wrapper._env = env
        wrapper._learning_agent = "ship_a"
        wrapper._opponent_agents = ["ship_b"]
        wrapper._prev_cumulative_reward = 0.0

        cumulative_values = [0.1, 0.1, 0.4, 0.4, 1.0]
        expected_deltas = [0.1, 0.0, 0.3, 0.0, 0.6]

        for cum_val, expected in zip(cumulative_values, expected_deltas):
            env._cumulative_rewards["ship_a"] = cum_val
            env.agent_selection = "ship_a"
            _, reward, _, _, _ = wrapper.step(0)
            assert reward == pytest.approx(expected), (
                f"Expected delta {expected} but got {reward} "
                f"(cumulative={cum_val})"
            )

    def test_negative_delta_works(self):
        """Negative reward deltas (penalties) are computed correctly."""
        config = _make_config()
        wrapper = SingleAgentWrapper(config)
        env = _make_mock_env()
        wrapper._env = env
        wrapper._learning_agent = "ship_a"
        wrapper._opponent_agents = ["ship_b"]
        wrapper._prev_cumulative_reward = 0.0

        # Step 1: +0.5
        env._cumulative_rewards["ship_a"] = 0.5
        env.agent_selection = "ship_a"
        _, r1, _, _, _ = wrapper.step(0)
        assert r1 == pytest.approx(0.5)

        # Step 2: cumulative drops to 0.3 (delta = -0.2, e.g. penalty)
        env._cumulative_rewards["ship_a"] = 0.3
        env.agent_selection = "ship_a"
        _, r2, _, _, _ = wrapper.step(0)
        assert r2 == pytest.approx(-0.2)


class TestRewardResetOnEpisode:
    """Verify _prev_cumulative_reward resets properly on reset()."""

    def test_prev_cumulative_resets_on_init(self):
        """_prev_cumulative_reward is 0 after construction."""
        config = _make_config()
        wrapper = SingleAgentWrapper(config)
        assert wrapper._prev_cumulative_reward == 0.0

    @patch("sfb.ml.env_wrapper.SingleAgentWrapper._create_env")
    def test_prev_cumulative_resets_on_reset(self, mock_create):
        """_prev_cumulative_reward resets to 0 on each reset() call."""
        config = _make_config()
        wrapper = SingleAgentWrapper(config)
        env = _make_mock_env()
        wrapper._env = env
        wrapper._learning_agent = "ship_a"
        wrapper._opponent_agents = ["ship_b"]

        # Simulate some accumulated state
        wrapper._prev_cumulative_reward = 5.0
        wrapper._episode_reward = 10.0

        # Reset should clear it
        wrapper.reset()
        assert wrapper._prev_cumulative_reward == 0.0
        assert wrapper._episode_reward == 0.0

    @patch("sfb.ml.env_wrapper.SingleAgentWrapper._create_env")
    def test_rewards_correct_after_reset(self, mock_create):
        """After reset, first step reward is not polluted by prior episode."""
        config = _make_config()
        wrapper = SingleAgentWrapper(config)
        env = _make_mock_env()
        wrapper._env = env
        wrapper._learning_agent = "ship_a"
        wrapper._opponent_agents = ["ship_b"]

        # Episode 1: accumulate some rewards
        env._cumulative_rewards["ship_a"] = 1.0
        env.agent_selection = "ship_a"
        _, r1, _, _, _ = wrapper.step(0)
        assert r1 == pytest.approx(1.0)

        env._cumulative_rewards["ship_a"] = 2.0
        env.agent_selection = "ship_a"
        _, r2, _, _, _ = wrapper.step(0)
        assert r2 == pytest.approx(1.0)

        # Reset
        wrapper.reset()

        # Episode 2: cumulative starts fresh at 0.3
        env._cumulative_rewards["ship_a"] = 0.3
        env.agent_selection = "ship_a"
        _, r3, _, _, _ = wrapper.step(0)
        assert r3 == pytest.approx(0.3), (
            "After reset, reward should be delta from 0, not from prior episode"
        )


class TestEpisodeRewardAccumulation:
    """Verify episode_reward in info tracks correctly."""

    def test_episode_reward_tracks_sum_of_deltas(self):
        """info['episode_reward'] should be the sum of per-step deltas."""
        config = _make_config()
        wrapper = SingleAgentWrapper(config)
        env = _make_mock_env()
        wrapper._env = env
        wrapper._learning_agent = "ship_a"
        wrapper._opponent_agents = ["ship_b"]
        wrapper._prev_cumulative_reward = 0.0

        env.agent_selection = "ship_a"

        # Step 1: cum=0.2, delta=0.2
        env._cumulative_rewards["ship_a"] = 0.2
        _, _, _, _, info1 = wrapper.step(0)
        assert info1["episode_reward"] == pytest.approx(0.2)

        # Step 2: cum=0.5, delta=0.3
        env._cumulative_rewards["ship_a"] = 0.5
        _, _, _, _, info2 = wrapper.step(0)
        assert info2["episode_reward"] == pytest.approx(0.5)

        # Step 3: cum=0.5, delta=0.0
        env._cumulative_rewards["ship_a"] = 0.5
        _, _, _, _, info3 = wrapper.step(0)
        assert info3["episode_reward"] == pytest.approx(0.5)


class TestRewardsNonZeroAfterEvents:
    """Verify rewards are non-zero when events occur (basic sanity)."""

    def test_nonzero_reward_after_positive_cumulative(self):
        """If cumulative reward increases, step reward should be positive."""
        config = _make_config()
        wrapper = SingleAgentWrapper(config)
        env = _make_mock_env()
        wrapper._env = env
        wrapper._learning_agent = "ship_a"
        wrapper._opponent_agents = ["ship_b"]
        wrapper._prev_cumulative_reward = 0.0

        env.agent_selection = "ship_a"
        env._cumulative_rewards["ship_a"] = 0.05  # small reward from event
        _, reward, _, _, _ = wrapper.step(0)
        assert reward > 0.0, "Reward should be positive after positive cumulative change"

    def test_zero_reward_when_no_change(self):
        """If cumulative doesn't change between steps, reward is 0."""
        config = _make_config()
        wrapper = SingleAgentWrapper(config)
        env = _make_mock_env()
        wrapper._env = env
        wrapper._learning_agent = "ship_a"
        wrapper._opponent_agents = ["ship_b"]
        wrapper._prev_cumulative_reward = 0.0

        env.agent_selection = "ship_a"

        # Step 1: some reward
        env._cumulative_rewards["ship_a"] = 0.1
        wrapper.step(0)

        # Step 2: no change
        env._cumulative_rewards["ship_a"] = 0.1
        _, reward, _, _, _ = wrapper.step(0)
        assert reward == pytest.approx(0.0)

    def test_done_step_returns_zero_reward(self):
        """When game is already done, step returns 0 reward."""
        config = _make_config()
        wrapper = SingleAgentWrapper(config)
        env = _make_mock_env()
        wrapper._env = env
        wrapper._learning_agent = "ship_a"
        wrapper._opponent_agents = ["ship_b"]

        # Mark as terminated
        env.terminations["ship_a"] = True
        _, reward, done, _, _ = wrapper.step(0)
        assert done is True
        assert reward == 0.0
