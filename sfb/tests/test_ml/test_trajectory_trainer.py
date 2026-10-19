"""Tests for trajectory training data generator."""
from __future__ import annotations

import random

import pytest
from sfb.ml.engagement_solver import (
    evaluate_position,
    make_fed_ca,
    make_klingon_d7,
)
from sfb.ml.movement_trainer import (
    Episode,
    TrainingStep,
)
from sfb.ml.trajectory_trainer import (
    POLICIES,
    PREDICTION_HORIZONS,
    _pick_action,
    _select_policy,
    build_trajectory_input,
    extract_trajectory_pairs,
    run_trajectory_episode,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_training_step(
    own_q: int = 10,
    own_r: int = 10,
    own_facing: int = 0,
    own_speed: int = 12,
    turn_mode_counter: int = 0,
    sideslip_counter: int = 0,
    turn_mode_required: int = 2,
    enemy_q: int = 15,
    enemy_r: int = 15,
    enemy_facing: int = 3,
    range_before: int = 5,
    net_internal_before: float = 10.0,
    our_alpha_before: float = 20.0,
    enemy_alpha_before: float = 15.0,
    action: str = "MOVE_FORWARD",
    geometry_delta: float = 0.5,
) -> TrainingStep:
    """Build a TrainingStep with reasonable defaults for testing."""
    return TrainingStep(
        own_q=own_q, own_r=own_r, own_facing=own_facing, own_speed=own_speed,
        turn_mode_counter=turn_mode_counter, sideslip_counter=sideslip_counter,
        turn_mode_required=turn_mode_required,
        enemy_q=enemy_q, enemy_r=enemy_r, enemy_facing=enemy_facing,
        range_before=range_before, net_internal_before=net_internal_before,
        our_alpha_before=our_alpha_before, enemy_alpha_before=enemy_alpha_before,
        action=action, legal_actions=["MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT"],
        range_after=range_before, net_internal_after=net_internal_before + geometry_delta,
        our_alpha_after=our_alpha_before, enemy_alpha_after=enemy_alpha_before,
        geometry_delta=geometry_delta,
        optimal_net_internal=net_internal_before + 5.0,
        gap_to_optimal=5.0 - geometry_delta,
        is_best_move=True, best_action=action,
    )


def _make_episode_with_steps(n_steps: int, episode_id: int = 0) -> Episode:
    """Create an Episode with n_steps steps that have distinct positions.

    Each step advances own_q by 1 so that trajectory deltas are predictable.
    """
    steps = []
    for i in range(n_steps):
        steps.append(_make_training_step(
            own_q=10 + i,
            own_r=10 + (i % 3),
            own_facing=i % 6,
        ))
    return Episode(
        episode_id=episode_id,
        own_ship_type="fed",
        enemy_ship_type="d7",
        own_meta={}, enemy_meta={},
        steps=steps,
        total_geometry_delta=sum(s.geometry_delta for s in steps),
        final_gap_to_optimal=0.0,
        n_steps=n_steps,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBuildTrajectoryInputFromStep:
    """Test the trainer's build_trajectory_input (from TrainingStep)."""

    def test_build_trajectory_input_from_step(self):
        """Build from a TrainingStep — should produce 28-dim float list."""
        step = _make_training_step()
        vec = build_trajectory_input(step)

        assert isinstance(vec, list)
        assert len(vec) == 28, f"Expected 28 dims, got {len(vec)}"
        for i, v in enumerate(vec):
            assert isinstance(v, float), f"Dim {i} is {type(v)}, expected float"


class TestExtractTrajectoryPairs:
    """Test trajectory pair extraction from episodes."""

    def test_extract_trajectory_pairs_basic(self):
        """Episode with 20 steps — pairs exist for steps with sufficient lookahead."""
        episode = _make_episode_with_steps(20)
        pairs = extract_trajectory_pairs(episode)

        # max_horizon = 16, so steps 0..3 have enough lookahead (i + 16 < 20)
        # i + 16 < 20  =>  i < 4  =>  indices 0, 1, 2, 3  =>  4 pairs
        assert len(pairs) == 4, f"Expected 4 pairs, got {len(pairs)}"

    def test_extract_empty_episode(self):
        """Episode with 0 steps produces empty pairs."""
        episode = Episode(
            episode_id=0, own_ship_type="fed", enemy_ship_type="d7",
            own_meta={}, enemy_meta={},
            steps=[], total_geometry_delta=0.0,
            final_gap_to_optimal=0.0, n_steps=0,
        )
        pairs = extract_trajectory_pairs(episode)
        assert pairs == []

    def test_extract_short_episode(self):
        """Episode with 3 steps — too short for any horizon K=4."""
        episode = _make_episode_with_steps(3)
        pairs = extract_trajectory_pairs(episode)
        assert pairs == [], f"Expected no pairs from 3-step episode, got {len(pairs)}"

    def test_target_format(self):
        """Each pair should have 'input' (28 floats) and 'targets' dict with keys '4','8','12','16'."""
        episode = _make_episode_with_steps(20)
        pairs = extract_trajectory_pairs(episode)

        assert len(pairs) > 0
        pair = pairs[0]

        assert "input" in pair
        assert "targets" in pair
        assert len(pair["input"]) == 28

        targets = pair["targets"]
        for k_str in ["4", "8", "12", "16"]:
            assert k_str in targets, f"Missing target for horizon {k_str}"
            t = targets[k_str]
            assert "dq" in t
            assert "dr" in t
            assert "facing" in t

    def test_target_delta_computation(self):
        """With known step positions, verify dq/dr are future - current."""
        episode = _make_episode_with_steps(20)
        pairs = extract_trajectory_pairs(episode)

        pair = pairs[0]
        step_0 = episode.steps[0]

        for k in PREDICTION_HORIZONS:
            future_step = episode.steps[k]
            expected_dq = future_step.own_q - step_0.own_q
            expected_dr = future_step.own_r - step_0.own_r

            target = pair["targets"][str(k)]
            assert target["dq"] == expected_dq, (
                f"Horizon {k}: expected dq={expected_dq}, got {target['dq']}"
            )
            assert target["dr"] == expected_dr, (
                f"Horizon {k}: expected dr={expected_dr}, got {target['dr']}"
            )
            assert target["facing"] == future_step.own_facing


class TestPickAction:
    """Test _pick_action with different policies."""

    @pytest.fixture
    def engagement_setup(self):
        """Set up ships and mover for action picking tests."""
        from sfb.ml.movement_trainer import MoverState, legal_moves
        own = make_fed_ca(q=15, r=15, facing=0)
        enemy = make_klingon_d7(q=20, r=15, facing=3)
        mover = MoverState(
            q=15, r=15, facing=0, speed=12,
            turn_mode_counter=0, sideslip_counter=0,
            turn_mode_letter="B",
        )
        ev = evaluate_position(own, enemy, mover.q, mover.r, mover.facing)
        legal = legal_moves(mover, het_available=True)
        return own, enemy, mover, ev.net_internal, legal

    def test_pick_action_greedy(self, engagement_setup):
        """Greedy policy should return a legal action string."""
        own, enemy, mover, net_before, legal = engagement_setup
        rng = random.Random(42)
        action = _pick_action("greedy", legal, own, enemy, mover, net_before, rng)
        assert action in legal, f"Greedy action '{action}' not in legal moves"

    def test_pick_action_random(self, engagement_setup):
        """Random policy should return a legal action string."""
        own, enemy, mover, net_before, legal = engagement_setup
        rng = random.Random(42)
        action = _pick_action("random", legal, own, enemy, mover, net_before, rng)
        assert action in legal, f"Random action '{action}' not in legal moves"


class TestRunTrajectoryEpisode:
    """Test the trajectory episode runner."""

    def test_run_trajectory_episode_produces_steps(self):
        """Running a trajectory episode should produce TrainingSteps."""
        rng = random.Random(42)
        episode = run_trajectory_episode(episode_id=0, policy="greedy", max_steps=32, rng=rng)

        assert isinstance(episode, Episode)
        assert episode.n_steps == len(episode.steps)
        assert episode.n_steps > 0, "Episode should have at least 1 step"

        for step in episode.steps:
            assert isinstance(step, TrainingStep)
            assert step.action in step.legal_actions


class TestPolicyDistribution:
    """Test that the policy selection follows expected distribution."""

    def test_policy_distribution(self):
        """Generate 1000 policy selections and verify approximate distribution."""
        rng = random.Random(42)
        counts = {p: 0 for p in POLICIES}
        n = 1000

        for _ in range(n):
            policy = _select_policy(rng)
            counts[policy] += 1

        # Expected: greedy ~60%, second_best ~20%, random ~10%, defensive ~10%
        # Allow generous tolerance for statistical variation
        assert counts["greedy"] > n * 0.45, (
            f"Greedy too low: {counts['greedy']}/{n} = {counts['greedy']/n:.1%}"
        )
        assert counts["greedy"] < n * 0.75, (
            f"Greedy too high: {counts['greedy']}/{n} = {counts['greedy']/n:.1%}"
        )
        assert counts["second_best"] > n * 0.10, (
            f"Second_best too low: {counts['second_best']}/{n}"
        )
        assert counts["random"] > n * 0.02, (
            f"Random too low: {counts['random']}/{n}"
        )
        assert counts["defensive"] > n * 0.02, (
            f"Defensive too low: {counts['defensive']}/{n}"
        )

        # All policies should appear
        for p in POLICIES:
            assert counts[p] > 0, f"Policy '{p}' never selected in {n} trials"
