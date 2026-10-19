"""Tests for AlphaZero-style MCTS (sfb.ml.mcts)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

pytest.importorskip("torch")


# ─────────────────────────────────────────────────────────────────────────────
# Constants matching SFB runtime
# ─────────────────────────────────────────────────────────────────────────────
from sfb.ml.base_config import _RL_ACTION_COUNT, BaseTrainingConfig
from sfb.ml.mcts import MCTS, MCTSNode

N_ACTIONS = _RL_ACTION_COUNT  # 47
OBS_DIM = BaseTrainingConfig().obs_dim  # 182


# ─────────────────────────────────────────────────────────────────────────────
# Minimal policy stub
# ─────────────────────────────────────────────────────────────────────────────


def _make_policy(n_actions: int = N_ACTIONS, obs_dim: int = OBS_DIM):
    """Tiny SFBPolicyNetwork-compatible stub (returns uniform logits + fixed value)."""
    from sfb.ml.policy import SFBPolicyNetwork

    policy = SFBPolicyNetwork(obs_dim=obs_dim, n_actions=n_actions, hidden_sizes=(32,))
    policy.eval()
    return policy


def _random_mask(legal_indices: list[int] | None = None) -> np.ndarray:
    mask = np.zeros(N_ACTIONS, dtype=np.int8)
    for i in (legal_indices or [0, 2, 5]):
        mask[i] = 1
    return mask


def _random_obs() -> np.ndarray:
    return np.random.randn(OBS_DIM).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# MCTSNode
# ─────────────────────────────────────────────────────────────────────────────


class TestMCTSNode:
    def test_is_leaf_before_expand(self):
        node = MCTSNode(parent=None, action=None, prior=1.0)
        assert node.is_leaf()

    def test_expand_creates_children_for_legal_actions(self):
        node = MCTSNode(parent=None, action=None, prior=1.0)
        priors = np.zeros(N_ACTIONS, dtype=np.float32)
        priors[0] = 0.5
        priors[2] = 0.3
        priors[5] = 0.2
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[[0, 2, 5]] = True
        node.expand(priors, mask)

        assert not node.is_leaf()
        assert set(node.children.keys()) == {0, 2, 5}

    def test_expand_ignores_illegal_actions(self):
        node = MCTSNode(parent=None, action=None, prior=1.0)
        priors = np.ones(N_ACTIONS, dtype=np.float32) / N_ACTIONS
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[3] = True  # only action 3 is legal
        node.expand(priors, mask)
        assert list(node.children.keys()) == [3]

    def test_backup_increments_visit_count(self):
        root = MCTSNode(parent=None, action=None, prior=1.0)
        child = MCTSNode(parent=root, action=0, prior=0.5)
        root.children[0] = child

        child.backup(1.0)
        assert child.N == 1
        assert child.Q == pytest.approx(1.0)

    def test_backup_propagates_to_parent(self):
        root = MCTSNode(parent=None, action=None, prior=1.0)
        root.N = 1  # simulate root already visited once (W=0 still)
        child = MCTSNode(parent=root, action=0, prior=0.5)
        root.children[0] = child

        child.backup(2.0)
        assert root.N == 2
        # root.W = 0 + 2.0 = 2.0, root.Q = 2.0 / 2 = 1.0
        assert root.Q == pytest.approx(1.0)

    def test_backup_multiple_updates_q_correctly(self):
        node = MCTSNode(parent=None, action=None, prior=0.4)
        node.backup(1.0)
        node.backup(3.0)
        assert node.N == 2
        assert node.Q == pytest.approx(2.0)

    def test_puct_score_with_zero_visits(self):
        root = MCTSNode(parent=None, action=None, prior=1.0)
        root.N = 10
        child = MCTSNode(parent=root, action=0, prior=0.5)
        # Q=0 (unvisited), exploration = c * P * sqrt(10) / 1
        score = child.puct_score(parent_N=10, c_puct=1.0)
        expected = 0.0 + 1.0 * 0.5 * (10 ** 0.5) / 1.0
        assert score == pytest.approx(expected)

    def test_puct_score_visited_child_lower_exploration(self):
        root = MCTSNode(parent=None, action=None, prior=1.0)
        root.N = 10
        child = MCTSNode(parent=root, action=0, prior=0.5)
        child.N = 5
        child.W = 2.5
        child.Q = 0.5
        score = child.puct_score(parent_N=10, c_puct=1.0)
        expected = 0.5 + 1.0 * 0.5 * (10 ** 0.5) / 6.0
        assert score == pytest.approx(expected)

    def test_best_child_selects_highest_puct(self):
        root = MCTSNode(parent=None, action=None, prior=1.0)
        root.N = 4
        low = MCTSNode(parent=root, action=0, prior=0.1)
        low.N = 3
        high = MCTSNode(parent=root, action=1, prior=0.9)
        root.children = {0: low, 1: high}

        best = root.best_child(c_puct=1.5)
        assert best.action == 1

    def test_visit_counts_vector(self):
        root = MCTSNode(parent=None, action=None, prior=1.0)
        root.N = 1
        priors = np.ones(N_ACTIONS, dtype=np.float32) / N_ACTIONS
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[[0, 5, 10]] = True
        root.expand(priors, mask)

        root.children[0].N = 7
        root.children[5].N = 3
        # action 10 stays at N=0

        counts = root.visit_counts(N_ACTIONS)
        assert counts[0] == 7
        assert counts[5] == 3
        assert counts[10] == 0
        assert counts[1] == 0


# ─────────────────────────────────────────────────────────────────────────────
# MCTS.search
# ─────────────────────────────────────────────────────────────────────────────


def _make_fake_wrapper(n_steps: int = 5, obs_dim: int = OBS_DIM, n_actions: int = N_ACTIONS):
    """SingleAgentWrapper stub: step() returns random obs, reward, done=False until n_steps."""
    wrapper = MagicMock()
    step_count = {"v": 0}

    def fake_step(action):
        step_count["v"] += 1
        obs = np.random.randn(obs_dim).astype(np.float32)
        mask = np.ones(n_actions, dtype=np.int8)
        reward = 0.1
        done = step_count["v"] >= n_steps
        info = {"action_mask": mask}
        return obs, reward, done, False, info

    wrapper.step.side_effect = fake_step
    # Expose needed attributes for deepcopy compatibility
    wrapper.config = MagicMock()
    wrapper.config.obs_dim = obs_dim
    wrapper.config.n_actions = n_actions
    return wrapper


class TestMCTSSearch:
    def test_returns_array_of_correct_shape(self):
        policy = _make_policy()
        wrapper = _make_fake_wrapper()
        mcts = MCTS(c_puct=1.5, gamma=0.99)
        obs = _random_obs()
        mask = _random_mask([0, 2, 5])

        counts = mcts.search(policy, wrapper, obs, mask, n_sims=5)
        assert counts.shape == (N_ACTIONS,)

    def test_only_legal_actions_get_visits(self):
        policy = _make_policy()
        wrapper = _make_fake_wrapper()
        mcts = MCTS(c_puct=1.5, gamma=0.99)
        obs = _random_obs()
        legal = [0, 2, 5]
        mask = _random_mask(legal)

        counts = mcts.search(policy, wrapper, obs, mask, n_sims=10)
        for a in range(N_ACTIONS):
            if a not in legal:
                assert counts[a] == 0, f"Illegal action {a} got visits"

    def test_total_visits_equals_n_sims(self):
        policy = _make_policy()
        wrapper = _make_fake_wrapper()
        mcts = MCTS(c_puct=1.5, gamma=0.99)
        obs = _random_obs()
        mask = _random_mask([0, 1, 2, 3])

        n_sims = 20
        counts = mcts.search(policy, wrapper, obs, mask, n_sims=n_sims)
        assert int(counts.sum()) == n_sims

    def test_single_legal_action_gets_all_visits(self):
        policy = _make_policy()
        wrapper = _make_fake_wrapper()
        mcts = MCTS(c_puct=1.5, gamma=0.99)
        obs = _random_obs()
        mask = _random_mask([7])

        counts = mcts.search(policy, wrapper, obs, mask, n_sims=10)
        assert counts[7] == 10

    def test_zero_sims_returns_empty_counts(self):
        policy = _make_policy()
        wrapper = _make_fake_wrapper()
        mcts = MCTS()
        obs = _random_obs()
        mask = _random_mask([0, 1])

        counts = mcts.search(policy, wrapper, obs, mask, n_sims=0)
        assert counts.sum() == 0

    def test_deepcopy_failure_degrades_gracefully(self):
        """If deepcopy raises, MCTS must not crash — visits still distributed."""
        policy = _make_policy()
        wrapper = _make_fake_wrapper()
        mcts = MCTS()
        obs = _random_obs()
        mask = _random_mask([0, 1, 2])

        with patch("copy.deepcopy", side_effect=RuntimeError("deepcopy fail")):
            counts = mcts.search(policy, wrapper, obs, mask, n_sims=5)

        assert counts.shape == (N_ACTIONS,)
        # some visits still recorded (backup with prior fallback)
        assert counts.sum() > 0


# ─────────────────────────────────────────────────────────────────────────────
# MCTS.get_action
# ─────────────────────────────────────────────────────────────────────────────


class TestMCTSGetAction:
    def test_greedy_returns_most_visited(self):
        mcts = MCTS()
        counts = np.zeros(N_ACTIONS, dtype=np.float32)
        counts[3] = 10.0
        counts[7] = 5.0
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[[3, 7]] = True

        action = mcts.get_action(counts, mask, greedy=True)
        assert action == 3

    def test_returns_legal_action(self):
        mcts = MCTS()
        counts = np.zeros(N_ACTIONS, dtype=np.float32)
        counts[4] = 8.0
        counts[9] = 2.0
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[[4, 9]] = True

        for _ in range(20):
            action = mcts.get_action(counts, mask)
            assert mask[action], f"Illegal action {action} sampled"

    def test_zero_counts_falls_back_to_legal(self):
        mcts = MCTS()
        counts = np.zeros(N_ACTIONS, dtype=np.float32)
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[5] = True

        action = mcts.get_action(counts, mask, greedy=True)
        assert action == 5

    def test_temperature_zero_is_greedy(self):
        mcts = MCTS(temperature=0.001)
        counts = np.zeros(N_ACTIONS, dtype=np.float32)
        counts[12] = 100.0
        counts[0] = 1.0
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[[0, 12]] = True

        for _ in range(10):
            assert mcts.get_action(counts, mask) == 12


# ─────────────────────────────────────────────────────────────────────────────
# MCTS.target_distribution
# ─────────────────────────────────────────────────────────────────────────────


class TestMCTSTargetDistribution:
    def test_sums_to_one(self):
        mcts = MCTS()
        counts = np.array([0, 5, 3, 0, 2] + [0] * (N_ACTIONS - 5), dtype=np.float32)
        mask = counts > 0

        dist = mcts.target_distribution(counts, mask)
        assert dist.sum() == pytest.approx(1.0, abs=1e-5)

    def test_illegal_actions_are_zero(self):
        mcts = MCTS()
        counts = np.ones(N_ACTIONS, dtype=np.float32)
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[[1, 3]] = True

        dist = mcts.target_distribution(counts, mask)
        for a in range(N_ACTIONS):
            if not mask[a]:
                assert dist[a] == 0.0

    def test_uniform_counts_give_uniform_dist(self):
        mcts = MCTS()
        counts = np.ones(N_ACTIONS, dtype=np.float32)
        mask = np.ones(N_ACTIONS, dtype=bool)

        dist = mcts.target_distribution(counts, mask)
        expected = 1.0 / N_ACTIONS
        for p in dist:
            assert p == pytest.approx(expected, abs=1e-5)

    def test_temperature_flattens_distribution(self):
        mcts_hot = MCTS(temperature=2.0)
        mcts_cold = MCTS(temperature=0.5)
        counts = np.zeros(N_ACTIONS, dtype=np.float32)
        counts[0] = 10.0
        counts[1] = 2.0
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[[0, 1]] = True

        dist_hot = mcts_hot.target_distribution(counts, mask)
        dist_cold = mcts_cold.target_distribution(counts, mask)

        # Higher temperature → more uniform (smaller ratio between actions)
        assert dist_hot[0] / dist_hot[1] < dist_cold[0] / dist_cold[1]


# ─────────────────────────────────────────────────────────────────────────────
# Deeper search: caching, tree reuse, two-player sign flip
# ─────────────────────────────────────────────────────────────────────────────


def _make_deterministic_wrapper(
    n_steps_to_done: int = 100,
    n_actions: int = N_ACTIONS,
    obs_dim: int = OBS_DIM,
    reward_per_step: float = 0.1,
):
    """Wrapper stub whose deepcopy returns a fresh independent stub.

    Tracks a shared step counter via a list (mutable, survives deepcopy
    because MagicMock deepcopy returns a new MagicMock that shares the same
    side_effect closure). We use a class-based stub for predictability.
    """
    class _Stub:
        def __init__(self, counter_ref):
            self._counter = counter_ref  # shared list across forks
            self.config = MagicMock()
            self.config.obs_dim = obs_dim
            self.config.n_actions = n_actions

        def step(self, action):
            self._counter[0] += 1
            obs = np.zeros(obs_dim, dtype=np.float32)
            mask = np.ones(n_actions, dtype=np.int8)
            done = self._counter[0] >= n_steps_to_done
            return obs, reward_per_step, done, False, {"action_mask": mask}

        def __deepcopy__(self, memo):
            # Independent counter per fork — simulates real env semantics
            return _Stub([0])

    return _Stub([0])


class TestMCTSDepthAndCaching:
    """Depth-N descent + per-node env caching."""

    def test_default_max_depth_is_three(self):
        mcts = MCTS()
        assert mcts.max_depth == 3

    def test_max_depth_clamped_to_one_minimum(self):
        mcts = MCTS(max_depth=0)
        assert mcts.max_depth == 1

    def test_depth_one_matches_legacy_behavior(self):
        """max_depth=1 should produce only root + 1-level children (no grandchildren)."""
        policy = _make_policy()
        wrapper = _make_deterministic_wrapper(n_steps_to_done=100)
        mcts = MCTS(c_puct=1.5, gamma=0.99, max_depth=1)
        obs = _random_obs()
        mask = _random_mask([0, 2, 5])

        mcts.search(policy, wrapper, obs, mask, n_sims=10)
        root = mcts._root
        # No grandchildren should exist (children were expanded as frontier leaves)
        for child in root.children.values():
            assert len(child.children) == 0, "Depth-1 must not create grandchildren"

    def test_depth_three_creates_grandchildren(self):
        """With enough sims, depth-3 should expand at least one grandchild."""
        policy = _make_policy()
        wrapper = _make_deterministic_wrapper(n_steps_to_done=100)
        mcts = MCTS(c_puct=2.0, gamma=0.99, max_depth=3)
        obs = _random_obs()
        mask = _random_mask([0, 2, 5])

        mcts.search(policy, wrapper, obs, mask, n_sims=30)
        root = mcts._root
        any_grandchild = any(
            len(child.children) > 0 for child in root.children.values()
        )
        assert any_grandchild, "Depth-3 should produce some grandchildren after 30 sims"

    def test_expanded_child_caches_forked_env(self):
        """Once a child is expanded, its forked_env is non-None."""
        policy = _make_policy()
        wrapper = _make_deterministic_wrapper(n_steps_to_done=100)
        mcts = MCTS(max_depth=2)
        obs = _random_obs()
        mask = _random_mask([0, 2])

        mcts.search(policy, wrapper, obs, mask, n_sims=8)
        root = mcts._root
        for child in root.children.values():
            if child.N > 0:
                assert child.forked_env is not None, "Visited child must cache its env"

    def test_terminal_node_does_not_expand(self):
        """When env returns done=True, the leaf must not get children."""
        policy = _make_policy()
        # Terminate after 1 step from root
        wrapper = _make_deterministic_wrapper(n_steps_to_done=1)
        mcts = MCTS(max_depth=3)
        obs = _random_obs()
        mask = _random_mask([0, 1, 2])

        mcts.search(policy, wrapper, obs, mask, n_sims=10)
        root = mcts._root
        for child in root.children.values():
            if child.is_terminal:
                assert len(child.children) == 0


class TestMCTSTreeReuse:
    """commit_action() preserves the chosen child's subtree."""

    def test_commit_action_advances_root_to_child(self):
        policy = _make_policy()
        wrapper = _make_deterministic_wrapper()
        mcts = MCTS(max_depth=3, reuse_tree=True)
        obs = _random_obs()
        mask = _random_mask([0, 2, 5])

        mcts.search(policy, wrapper, obs, mask, n_sims=10)
        old_root = mcts._root
        # Pick any expanded child
        chosen = next(a for a, c in old_root.children.items() if c.is_expanded)

        mcts.commit_action(chosen)
        new_root = mcts._root
        assert new_root is old_root.children[chosen]
        assert new_root.parent is None
        assert new_root.action is None
        assert new_root.step_reward == 0.0

    def test_commit_action_discards_when_reuse_disabled(self):
        policy = _make_policy()
        wrapper = _make_deterministic_wrapper()
        mcts = MCTS(max_depth=3, reuse_tree=False)
        obs = _random_obs()
        mask = _random_mask([0, 2])

        mcts.search(policy, wrapper, obs, mask, n_sims=5)
        assert mcts._root is not None
        mcts.commit_action(0)
        assert mcts._root is None

    def test_commit_unvisited_action_drops_tree(self):
        """Committing to an action whose child never got expanded must reset."""
        policy = _make_policy()
        wrapper = _make_deterministic_wrapper()
        mcts = MCTS(max_depth=3, reuse_tree=True)
        obs = _random_obs()
        mask = _random_mask([0, 2, 5])

        mcts.search(policy, wrapper, obs, mask, n_sims=3)
        # Use an action that's legal but extremely unlikely to be expanded with only 3 sims
        # Find the child with N=0 (or just use an action outside the mask)
        unvisited = 7  # not in legal mask
        mcts.commit_action(unvisited)
        assert mcts._root is None

    def test_reuse_preserves_visit_counts(self):
        """The subtree's N/W/Q should survive commit_action."""
        policy = _make_policy()
        wrapper = _make_deterministic_wrapper()
        mcts = MCTS(max_depth=3, reuse_tree=True)
        obs = _random_obs()
        mask = _random_mask([0, 2, 5])

        mcts.search(policy, wrapper, obs, mask, n_sims=20)
        old_root = mcts._root
        chosen = max(old_root.children, key=lambda a: old_root.children[a].N)
        chosen_N = old_root.children[chosen].N

        mcts.commit_action(chosen)
        assert mcts._root.N == chosen_N

    def test_reset_clears_tree(self):
        policy = _make_policy()
        wrapper = _make_deterministic_wrapper()
        mcts = MCTS()
        obs = _random_obs()
        mask = _random_mask([0, 1])

        mcts.search(policy, wrapper, obs, mask, n_sims=5)
        assert mcts._root is not None
        mcts.reset()
        assert mcts._root is None


class TestMCTSTwoPlayerSignFlip:
    """two_player_alternate=True negates value at each ply on backup."""

    def test_default_is_single_agent(self):
        mcts = MCTS()
        assert mcts.two_player_alternate is False

    def test_single_agent_backup_no_sign_flip(self):
        """SingleAgentWrapper: child.Q and parent.Q should have the same sign
        for positive reward + positive value."""
        mcts = MCTS(
            c_puct=1.5, gamma=1.0, max_depth=2, two_player_alternate=False,
        )
        # Manually construct a 2-deep path and back up
        root = MCTSNode(parent=None, action=None, prior=1.0)
        root.is_expanded = True
        child = MCTSNode(parent=root, action=0, prior=1.0)
        child.step_reward = 1.0  # positive reward
        child.is_expanded = True
        root.children[0] = child
        grandchild = MCTSNode(parent=child, action=1, prior=1.0)
        grandchild.step_reward = 2.0
        child.children[1] = grandchild

        mcts._backup_path([root, child, grandchild], leaf_value=3.0)

        # grandchild G = 3.0
        # child G = 2.0 + 1.0 * 3.0 = 5.0 (no flip)
        # root G = 1.0 + 1.0 * 5.0 = 6.0 (no flip)
        assert grandchild.Q == pytest.approx(3.0)
        assert child.Q == pytest.approx(5.0)
        assert root.Q == pytest.approx(6.0)

    def test_two_player_backup_flips_sign_each_ply(self):
        mcts = MCTS(
            c_puct=1.5, gamma=1.0, max_depth=2, two_player_alternate=True,
        )
        root = MCTSNode(parent=None, action=None, prior=1.0)
        root.is_expanded = True
        child = MCTSNode(parent=root, action=0, prior=1.0)
        child.step_reward = 1.0
        child.is_expanded = True
        root.children[0] = child
        grandchild = MCTSNode(parent=child, action=1, prior=1.0)
        grandchild.step_reward = 2.0
        child.children[1] = grandchild

        mcts._backup_path([root, child, grandchild], leaf_value=3.0)

        # grandchild G = 3.0 (leaf perspective)
        # child G = 2.0 + 1.0 * (-3.0) = -1.0 (flip on the way up)
        # root  G = 1.0 + 1.0 * (-(-1.0)) = 1.0 + 1.0 = 2.0 (flip again)
        assert grandchild.Q == pytest.approx(3.0)
        assert child.Q == pytest.approx(-1.0)
        assert root.Q == pytest.approx(2.0)


# ─────────────────────────────────────────────────────────────────────────────
# PPOTrainer MCTS distillation integration
# ─────────────────────────────────────────────────────────────────────────────


class TestPPOTrainerMCTSDistillation:
    """Verify the distillation loss path in PPOTrainer."""

    def _make_trainer(self):
        from sfb.ml.config import TrainingConfig
        from sfb.ml.policy import SFBPolicyNetwork
        from sfb.ml.ppo import PPOTrainer

        policy = SFBPolicyNetwork(obs_dim=72, n_actions=24, hidden_sizes=(32,))
        config = TrainingConfig()
        return PPOTrainer(policy, config, mcts_distill_coeff=0.5)

    def test_update_without_mcts_targets_succeeds(self):
        trainer = self._make_trainer()
        obs = np.random.randn(72).astype(np.float32)
        mask = np.ones(24, dtype=bool)

        for i in range(32):
            action, log_prob, value = trainer.collect_step(obs, mask)
            trainer.store_transition(obs, action, log_prob, value, 0.1, i == 31, mask)

        metrics = trainer.update(obs)
        assert "policy_loss" in metrics
        assert metrics["mcts_distill_loss"] == 0.0

    def test_update_with_mcts_targets_adds_distill_loss(self):
        trainer = self._make_trainer()
        obs = np.random.randn(72).astype(np.float32)
        mask = np.ones(24, dtype=bool)

        for i in range(32):
            action, log_prob, value = trainer.collect_step(obs, mask)
            trainer.store_transition(obs, action, log_prob, value, 0.1, i == 31, mask)
            # Inject uniform MCTS target
            target = np.ones(24, dtype=np.float32) / 24
            trainer.store_mcts_target(target)

        metrics = trainer.update(obs)
        assert metrics["mcts_distill_loss"] > 0.0

    def test_mcts_targets_cleared_after_update(self):
        trainer = self._make_trainer()
        obs = np.random.randn(72).astype(np.float32)
        mask = np.ones(24, dtype=bool)

        for i in range(16):
            action, log_prob, value = trainer.collect_step(obs, mask)
            trainer.store_transition(obs, action, log_prob, value, 0.0, i == 15, mask)
            trainer.store_mcts_target(np.ones(24) / 24)

        trainer.update(obs)
        assert len(trainer._mcts_targets) == 0

    def test_mcts_target_count_mismatch_skips_distillation(self):
        """If #targets != #transitions, distillation is silently skipped."""
        trainer = self._make_trainer()
        obs = np.random.randn(72).astype(np.float32)
        mask = np.ones(24, dtype=bool)

        for i in range(32):
            action, log_prob, value = trainer.collect_step(obs, mask)
            trainer.store_transition(obs, action, log_prob, value, 0.0, i == 31, mask)

        # Only store half the targets
        for _ in range(16):
            trainer.store_mcts_target(np.ones(24) / 24)

        metrics = trainer.update(obs)
        assert metrics["mcts_distill_loss"] == 0.0
