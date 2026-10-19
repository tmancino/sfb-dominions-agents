"""End-to-end smoke tests for the ML training pipeline.

Validates that the PettingZoo env + PPO trainer can actually run:
- Both agents take turns
- Game clock advances past Turn 1 Impulse 0
- Actions beyond SUBMIT_EAF become legal
- PPO training loop completes at least 1 update
"""
from __future__ import annotations

import pytest

try:
    from sfb.api.pettingzoo_env import SFBEnv
    from sfb.protocol.game_protocol import (
        ActionType,  # noqa: F401 (availability probe / optional-dep guard)
    )

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

pytestmark = pytest.mark.skipif(not HAS_DEPS, reason="pettingzoo/gymnasium not installed")


def _step_env(env, max_steps: int = 50):
    """Step through env up to max_steps, yielding (agent, obs, action) each step."""
    for _ in range(max_steps):
        agent = env.agent_selection
        if all(env.terminations.get(a, False) or env.truncations.get(a, False)
               for a in env.agents):
            break

        if env.terminations.get(agent, False) or env.truncations.get(agent, False):
            env.step(0)
            continue

        obs = env.observe(agent)
        mask = obs["action_mask"]
        legal = [i for i, v in enumerate(mask) if v]
        action = legal[0] if legal else 0

        yield agent, obs, action
        env.step(action)


class TestPettingZooBothAgentsAct:
    """Verify both agents alternate and game progresses."""

    def test_both_agents_get_turns(self):
        """Both agents must receive at least one turn in 50 steps."""
        env = SFBEnv(scenario_id="1", max_turns=5)
        env.reset()

        agents_acted = set()
        for agent, _obs, _action in _step_env(env, 50):
            agents_acted.add(agent)

        env.close()
        assert len(agents_acted) >= 2, (
            f"Only {agents_acted} acted — expected both agents to take turns"
        )

    def test_clock_advances_past_impulse_zero(self):
        """Game clock must advance beyond Turn 1 Impulse 0 within 100 steps."""
        env = SFBEnv(scenario_id="1", max_turns=5)
        env.reset()

        max_turn = 0
        max_impulse = 0

        for _agent, _obs, _action in _step_env(env, 100):
            if env._state:
                t = env._state.clock.turn
                imp = env._state.clock.impulse
                if t > max_turn or (t == max_turn and imp > max_impulse):
                    max_turn = t
                    max_impulse = imp

        env.close()
        assert max_turn > 1 or max_impulse > 0, (
            f"Clock stuck at Turn {max_turn} Impulse {max_impulse} — "
            "game never advanced past initial state"
        )

    def test_actions_beyond_eaf_become_legal(self):
        """After EAF submission, other action types should become legal."""
        env = SFBEnv(scenario_id="1", max_turns=5)
        env.reset()

        seen_action_indices = set()

        for _agent, obs, _action in _step_env(env, 100):
            mask = obs["action_mask"]
            for idx, v in enumerate(mask):
                if v:
                    seen_action_indices.add(idx)

        env.close()

        # EAF templates occupy RL indices _RL_EAF_START.._RL_EAF_END
        from sfb.api.pettingzoo_env import _RL_EAF_END, _RL_EAF_START
        eaf_indices = set(range(_RL_EAF_START, _RL_EAF_END))
        non_eaf = seen_action_indices - eaf_indices
        assert len(non_eaf) > 0, (
            f"Only SUBMIT_EAF was ever legal — no other actions seen. "
            f"Seen indices: {seen_action_indices}"
        )


class TestPettingZooNoHang:
    """Verify the env doesn't hang or deadlock."""

    def test_200_steps_no_hang(self):
        """Run 200 steps without hanging (implicit timeout from pytest)."""
        env = SFBEnv(scenario_id="1", max_turns=3)
        env.reset()

        steps = 0
        for _agent, _obs, _action in _step_env(env, 200):
            steps += 1

        env.close()
        assert steps > 0, "No steps taken"


class TestSingleAgentWrapper:
    """Smoke test for the SingleAgentWrapper used by PPO training."""

    def test_wrapper_reset_and_step(self):
        """SingleAgentWrapper should reset and step without errors."""
        from sfb.ml.config import TrainingConfig
        from sfb.ml.env_wrapper import SingleAgentWrapper

        config = TrainingConfig(scenario="1", max_turns=3)
        wrapper = SingleAgentWrapper(config)
        obs, mask = wrapper.reset()

        assert obs.shape == (config.obs_dim,), f"Expected obs shape ({config.obs_dim},), got {obs.shape}"
        assert mask.shape[0] == config.n_actions

        # Step 20 times
        steps = 0
        for _ in range(20):
            legal = [i for i, v in enumerate(mask) if v]
            action = legal[0] if legal else 0
            obs, reward, done, truncated, info = wrapper.step(action)
            steps += 1
            mask = info.get("action_mask", mask)
            if done or truncated:
                break

        wrapper.close()
        assert steps > 0


class TestRewardSignalFlows:
    """Verify that the reward pipeline produces non-zero values."""

    def test_rewards_nonzero_within_50_steps(self):
        """At least some rewards should be non-zero within 50 steps."""
        import numpy as np
        from sfb.ml.config import TrainingConfig
        from sfb.ml.env_wrapper import SingleAgentWrapper

        config = TrainingConfig(scenario="1", max_turns=5, normalize_obs=False)
        wrapper = SingleAgentWrapper(config)
        obs, mask = wrapper.reset()

        rewards = []
        for _ in range(50):
            legal = np.where(mask)[0]
            action = int(np.random.choice(legal)) if len(legal) > 0 else 0
            obs, reward, done, trunc, info = wrapper.step(action)
            mask = info.get("action_mask", mask)
            rewards.append(reward)
            if done or trunc:
                obs, mask = wrapper.reset()

        wrapper.close()
        non_zero = [r for r in rewards if r != 0.0]
        assert len(non_zero) > 0, (
            "All 50 step rewards were zero — reward pipeline not flowing"
        )

    def test_approach_shaping_provides_gradient(self):
        """Approach shaping (time penalty + range closing) should provide gradient."""
        import numpy as np
        from sfb.ml.config import TrainingConfig
        from sfb.ml.env_wrapper import SingleAgentWrapper

        config = TrainingConfig(scenario="1", max_turns=3, normalize_obs=False)
        wrapper = SingleAgentWrapper(config)
        obs, mask = wrapper.reset()

        has_negative = False
        for _ in range(30):
            legal = np.where(mask)[0]
            action = int(np.random.choice(legal)) if len(legal) > 0 else 0
            obs, reward, done, trunc, info = wrapper.step(action)
            mask = info.get("action_mask", mask)
            if reward < 0:
                has_negative = True
            if reward > 0:
                pass
            if done or trunc:
                break

        wrapper.close()
        # Time penalty ensures at least negative rewards
        assert has_negative, "Expected negative rewards from time penalty"


class TestPPOTrainingSmoke:
    """Smoke test for PPO training loop via SingleAgentWrapper."""

    def test_ppo_collect_and_update(self):
        """Collect a rollout and perform a PPO update."""
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("PyTorch not installed")

        from sfb.ml.config import TrainingConfig
        from sfb.ml.env_wrapper import SingleAgentWrapper
        from sfb.ml.policy import SFBPolicyNetwork
        from sfb.ml.ppo import PPOTrainer

        config = TrainingConfig(scenario="1", max_turns=3, rollout_steps=32, batch_size=16)
        policy = SFBPolicyNetwork(
            obs_dim=config.obs_dim,
            n_actions=config.n_actions,
            hidden_sizes=config.hidden_sizes,
        )
        trainer = PPOTrainer(policy, config)
        wrapper = SingleAgentWrapper(config)

        obs, mask = wrapper.reset()
        collected = 0

        for _ in range(config.rollout_steps):
            action, log_prob, value = trainer.collect_step(obs, mask)
            next_obs, reward, done, truncated, info = wrapper.step(action)
            trainer.store_transition(obs, action, log_prob, value, reward, done or truncated, mask)
            collected += 1

            obs = next_obs
            mask = info.get("action_mask", mask)
            if done or truncated:
                obs, mask = wrapper.reset()

        # Perform PPO update
        update_metrics = trainer.update(obs)
        wrapper.close()

        assert collected == config.rollout_steps, f"Expected {config.rollout_steps} steps, got {collected}"
        assert update_metrics is not None, "Update returned no metrics"
        assert "policy_loss" in update_metrics, f"Missing policy_loss in metrics: {update_metrics.keys()}"
