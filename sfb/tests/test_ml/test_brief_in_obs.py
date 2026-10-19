"""Task #48 integration: PreTurnCycle output reaches the PPO obs vector.

This is the load-bearing test for the bridge-crew → PPO conduit. If these
fail the channel is broken and the env's brief slots stay zero regardless
of what the specialists produce.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pettingzoo")  # Skip whole module if PettingZoo isn't installed.

from sfb.api.pettingzoo_env import _BRIEF_VEC_DIM, _OBS_DIM_1V1, _OBS_DIM_1V1_WITH_BRIEF, SFBEnv


def _step_until_first_obs(env: SFBEnv) -> tuple[str, dict]:
    """Advance the env until the first agent has a real observation."""
    env.reset(seed=42)
    # Pump the engine a few times so state_snapshot fires and ships exist.
    for _ in range(5):
        agent = env.agent_selection
        if agent and env._state is not None and env._state.ships.get(agent):
            return agent, env.observe(agent)
        env.step(0)  # no-op; engine still ticks
    agent = env.agent_selection
    return agent, env.observe(agent)


class TestObsDimChangesWithFlag:
    """obs vector length must reflect brief_conditioning_enabled."""

    def test_obs_dim_baseline_when_disabled(self):
        env = SFBEnv(scenario_id="1", max_turns=4)
        assert env._obs_dim == _OBS_DIM_1V1  # 187
        env.reset(seed=1)
        # observe() should return a vector of length _OBS_DIM_1V1
        agent, obs_dict = _step_until_first_obs(env)
        assert obs_dict["observation"].shape == (_OBS_DIM_1V1,)
        env.close()

    def test_obs_dim_grows_when_enabled(self):
        env = SFBEnv(scenario_id="1", max_turns=4, brief_conditioning_enabled=True)
        assert env._obs_dim == _OBS_DIM_1V1_WITH_BRIEF  # 251
        env.reset(seed=1)
        agent, obs_dict = _step_until_first_obs(env)
        assert obs_dict["observation"].shape == (_OBS_DIM_1V1_WITH_BRIEF,)
        env.close()


class TestBriefVectorIsNonZeroOnceCycleRuns:
    """The last 64 dims of obs must become non-zero after the brief cycle fires."""

    def test_brief_slot_starts_zero_then_fills(self):
        env = SFBEnv(scenario_id="1", max_turns=4, brief_conditioning_enabled=True)
        env.reset(seed=42)
        # First observe() call should trigger the brief cycle for turn 1.
        agent, obs_dict = _step_until_first_obs(env)
        obs = obs_dict["observation"]
        brief_slot = obs[-_BRIEF_VEC_DIM:]
        # After the first observe(), the brief must be set for `agent`.
        assert env._current_briefs.get(agent) is not None, (
            "Brief was not set after first observe() — bridge crew didn't run"
        )
        # And at least some brief vector elements must be non-zero.
        assert np.any(brief_slot != 0.0), (
            "Brief slot is all zeros after cycle ran — vectorize_brief produced no signal"
        )
        env.close()

    def test_last_brief_turn_watermark_updates(self):
        env = SFBEnv(scenario_id="1", max_turns=4, brief_conditioning_enabled=True)
        env.reset(seed=42)
        agent, _ = _step_until_first_obs(env)
        # After first observe at turn 1, watermark should be >= 1.
        assert env._last_brief_turn.get(agent, 0) >= 1
        env.close()


class TestBriefDisabledDoesNotRunCycle:
    """When the flag is off, no bridge-crew cycle should fire."""

    def test_no_cycle_when_disabled(self):
        env = SFBEnv(scenario_id="1", max_turns=4, brief_conditioning_enabled=False)
        env.reset(seed=42)
        agent, _ = _step_until_first_obs(env)
        # No briefs set, no watermark advanced.
        assert env._current_briefs == {}
        assert env._last_brief_turn == {}
        env.close()


class TestResetClearsBriefState:
    """reset() must wipe brief tracking so consecutive episodes are independent."""

    def test_reset_clears_briefs_and_watermarks(self):
        env = SFBEnv(scenario_id="1", max_turns=4, brief_conditioning_enabled=True)
        env.reset(seed=42)
        _step_until_first_obs(env)
        # Confirm some state accumulated.
        assert env._last_brief_turn  # non-empty
        # Reset and verify clean slate.
        env.reset(seed=43)
        assert env._current_briefs == {}
        assert env._last_brief_turn == {}
        assert env._initial_range is None
        env.close()
