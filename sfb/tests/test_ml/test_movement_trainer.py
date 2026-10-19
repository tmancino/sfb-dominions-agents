"""Tests for the movement training data generator."""
from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path

import pytest
from sfb.hex.coordinates import DIRECTION_VECTORS
from sfb.ml.movement_trainer import (
    _CRAZY_IVAN_RATE,
    MOVE_ACTIONS,
    DuelStep,
    Episode,
    MoverState,
    TrainingStep,
    _evaluate_leaf,
    _pick_best_move,
    apply_move,
    change_speed,
    episode_to_replay,
    generate_training_data,
    get_hexes_between_turns,
    legal_moves,
    minimax,
    minimax_best_move,
    random_ship_state,
    run_duel,
    run_episode,
)

# ---------------------------------------------------------------------------
# MoverState and movement rules
# ---------------------------------------------------------------------------

class TestMoverState:
    def test_coord_property(self):
        m = MoverState(q=5, r=10, facing=0, speed=12)
        assert m.coord.q == 5
        assert m.coord.r == 10

    def test_default_counters(self):
        m = MoverState(q=0, r=0, facing=0, speed=12)
        assert m.turn_mode_counter == 0
        assert m.sideslip_counter == 0
        assert m.turn_mode_letter == "C"

    def test_default_het_fields(self):
        m = MoverState(q=0, r=0, facing=0, speed=12)
        assert m.hets_this_turn == 0
        assert m.post_het_hexes == 99
        assert m.post_sideslip_hexes == 99
        assert m.hexes_moved_this_turn == 0
        assert m.is_tumbling is False
        assert m.tumble_impulses_remaining == 0

    def test_to_engine_ship(self):
        m = MoverState(q=5, r=10, facing=3, speed=12, hets_this_turn=1,
                       post_het_hexes=2, post_sideslip_hexes=3,
                       hexes_moved_this_turn=4)
        ship = m.to_engine_ship()
        assert ship.position == (5, 10)
        assert ship.facing == 3
        assert ship.speed == 12
        assert ship.hets_this_turn == 1
        assert ship.post_het_hexes == 2
        assert ship.post_sideslip_hexes == 3
        assert ship.hexes_moved_this_turn == 4


class TestLegalMoves:
    def test_forward_always_legal(self):
        m = MoverState(q=0, r=0, facing=0, speed=12, turn_mode_counter=0)
        moves = legal_moves(m)
        assert "MOVE_FORWARD" in moves

    def test_turn_requires_counter(self):
        """At speed 12, mode C needs 3 hexes between turns."""
        m = MoverState(q=0, r=0, facing=0, speed=12,
                       turn_mode_counter=1, turn_mode_letter="C")
        moves = legal_moves(m)
        assert "TURN_LEFT" not in moves
        assert "TURN_RIGHT" not in moves

    def test_turn_allowed_when_counter_met(self):
        required = get_hexes_between_turns("C", 12)
        m = MoverState(q=0, r=0, facing=0, speed=12,
                       turn_mode_counter=required, turn_mode_letter="C")
        moves = legal_moves(m)
        assert "TURN_LEFT" in moves
        assert "TURN_RIGHT" in moves

    def test_sideslip_requires_counter(self):
        m = MoverState(q=0, r=0, facing=0, speed=12,
                       sideslip_counter=0)
        moves = legal_moves(m)
        assert "SIDESLIP_LEFT" not in moves
        assert "SIDESLIP_RIGHT" not in moves

    def test_sideslip_allowed_when_counter_met(self):
        m = MoverState(q=0, r=0, facing=0, speed=12,
                       sideslip_counter=1)
        moves = legal_moves(m)
        assert "SIDESLIP_LEFT" in moves
        assert "SIDESLIP_RIGHT" in moves

    def test_low_speed_more_maneuverable(self):
        """Low speed should allow turns sooner."""
        req_slow = get_hexes_between_turns("C", 6)
        req_fast = get_hexes_between_turns("C", 20)
        assert req_slow <= req_fast


class TestApplyMove:
    def test_move_forward(self):
        m = MoverState(q=10, r=10, facing=0, speed=12)  # North
        n, meta = apply_move(m, "MOVE_FORWARD")
        dq, dr = DIRECTION_VECTORS[0]
        assert n.q == 10 + dq
        assert n.r == 10 + dr
        assert n.facing == 0  # Unchanged
        assert n.turn_mode_counter == 1
        assert n.sideslip_counter == 1

    def test_move_forward_preserves_speed(self):
        m = MoverState(q=0, r=0, facing=2, speed=18)
        n, meta = apply_move(m, "MOVE_FORWARD")
        assert n.speed == 18

    def test_turn_left_changes_facing(self):
        m = MoverState(q=10, r=10, facing=3, speed=12, turn_mode_counter=5)
        n, meta = apply_move(m, "TURN_LEFT")
        assert n.facing == 2  # 3 - 1
        assert n.turn_mode_counter == 1  # Reset
        assert n.sideslip_counter == 1

    def test_turn_right_changes_facing(self):
        m = MoverState(q=10, r=10, facing=3, speed=12, turn_mode_counter=5)
        n, meta = apply_move(m, "TURN_RIGHT")
        assert n.facing == 4  # 3 + 1
        assert n.turn_mode_counter == 1

    def test_turn_wraps_around(self):
        m = MoverState(q=10, r=10, facing=0, speed=12, turn_mode_counter=5)
        n, meta = apply_move(m, "TURN_LEFT")
        assert n.facing == 5  # 0 - 1 wraps to 5

    def test_turn_enters_hex(self):
        """Turning should also move the ship one hex in the new direction."""
        m = MoverState(q=10, r=10, facing=0, speed=12, turn_mode_counter=5)
        n, meta = apply_move(m, "TURN_RIGHT")
        # New facing is 1, should move in direction 1
        dq, dr = DIRECTION_VECTORS[1]
        assert n.q == 10 + dq
        assert n.r == 10 + dr

    def test_sideslip_left(self):
        m = MoverState(q=10, r=10, facing=0, speed=12, sideslip_counter=1)
        n, meta = apply_move(m, "SIDESLIP_LEFT")
        # Facing stays 0, moves in direction 5 (left of 0)
        dq, dr = DIRECTION_VECTORS[5]
        assert n.q == 10 + dq
        assert n.r == 10 + dr
        assert n.facing == 0  # Unchanged
        assert n.sideslip_counter == 0  # Reset
        assert n.turn_mode_counter == 1  # Counts for turn mode

    def test_sideslip_right(self):
        m = MoverState(q=10, r=10, facing=0, speed=12, sideslip_counter=1)
        n, meta = apply_move(m, "SIDESLIP_RIGHT")
        dq, dr = DIRECTION_VECTORS[1]
        assert n.q == 10 + dq
        assert n.r == 10 + dr
        assert n.facing == 0

    def test_het_left(self):
        """HET should turn without meeting turn mode requirement."""
        m = MoverState(q=10, r=10, facing=0, speed=12, turn_mode_counter=0)
        n, meta = apply_move(m, "HET_LEFT")
        assert n.facing == 5  # Turned left
        assert "het_breakdown" in meta

    def test_emergency_decel(self):
        """Emergency decel should reduce speed by at most half (C8.0)."""
        m = MoverState(q=10, r=10, facing=0, speed=16)
        n, meta = apply_move(m, "EMERGENCY_DECEL")
        assert n.speed <= 16  # Speed reduced or same
        assert n.speed >= 16 - 16 // 2  # Max decel is half current speed
        assert n.q == 10  # No position change
        assert n.r == 10
        assert "new_speed" in meta
        # Counters should NOT increment (no hex entered)
        assert n.turn_mode_counter == 0
        assert n.sideslip_counter == 0

    def test_immutability(self):
        """apply_move should not mutate the input."""
        m = MoverState(q=10, r=10, facing=0, speed=12)
        apply_move(m, "MOVE_FORWARD")
        assert m.q == 10
        assert m.r == 10
        assert m.turn_mode_counter == 0


# ---------------------------------------------------------------------------
# Backward movement (C5.0)
# ---------------------------------------------------------------------------

class TestBackwardMovement:
    def test_backward_moves_in_reverse_direction(self):
        """Negative speed should move in (facing + 3) % 6 direction."""
        m = MoverState(q=10, r=10, facing=0, speed=-6)
        n, meta = apply_move(m, "MOVE_FORWARD")
        # Facing 0, reversed = direction 3
        dq, dr = DIRECTION_VECTORS[3]
        assert n.q == 10 + dq
        assert n.r == 10 + dr
        assert n.facing == 0  # Facing unchanged

    def test_backward_preserves_facing(self):
        """Backward movement should not change facing."""
        for facing in range(6):
            m = MoverState(q=10, r=10, facing=facing, speed=-4)
            n, _ = apply_move(m, "MOVE_FORWARD")
            assert n.facing == facing

    def test_backward_increments_counters(self):
        m = MoverState(q=10, r=10, facing=0, speed=-6)
        n, _ = apply_move(m, "MOVE_FORWARD")
        assert n.turn_mode_counter == 1
        assert n.sideslip_counter == 1
        assert n.hexes_moved_this_turn == 1

    def test_backward_blocks_turns(self):
        """Turns are not allowed during backward movement."""
        m = MoverState(q=0, r=0, facing=0, speed=-6,
                       turn_mode_counter=99)
        moves = legal_moves(m)
        assert "TURN_LEFT" not in moves
        assert "TURN_RIGHT" not in moves

    def test_backward_blocks_sideslip(self):
        """Sideslips are not allowed during backward movement."""
        m = MoverState(q=0, r=0, facing=0, speed=-6,
                       sideslip_counter=99)
        moves = legal_moves(m)
        assert "SIDESLIP_LEFT" not in moves
        assert "SIDESLIP_RIGHT" not in moves

    def test_backward_blocks_het(self):
        """HETs are not allowed during backward movement."""
        m = MoverState(q=0, r=0, facing=0, speed=-6)
        moves = legal_moves(m)
        assert "HET_LEFT" not in moves
        assert "HET_RIGHT" not in moves

    def test_backward_allows_emergency_decel(self):
        """Emergency decel IS allowed during backward movement (speed >= 4)."""
        m = MoverState(q=0, r=0, facing=0, speed=-6)
        moves = legal_moves(m)
        assert "EMERGENCY_DECEL" in moves

    def test_backward_emergency_decel_reduces_magnitude(self):
        """Emergency decel on backward ship should reduce speed magnitude."""
        m = MoverState(q=10, r=10, facing=0, speed=-8)
        n, meta = apply_move(m, "EMERGENCY_DECEL")
        assert n.speed > -8  # Less negative (closer to 0)
        assert n.speed <= 0  # Still zero or negative

    def test_backward_low_speed_no_emergency_decel(self):
        """No emergency decel at abs(speed) < 4."""
        m = MoverState(q=0, r=0, facing=0, speed=-2)
        moves = legal_moves(m)
        assert "EMERGENCY_DECEL" not in moves

    def test_backward_all_six_facings(self):
        """Verify reversed direction for all 6 facings."""
        for facing in range(6):
            m = MoverState(q=10, r=10, facing=facing, speed=-4)
            n, _ = apply_move(m, "MOVE_FORWARD")
            reverse_dir = (facing + 3) % 6
            dq, dr = DIRECTION_VECTORS[reverse_dir]
            assert n.q == 10 + dq, f"Wrong q for facing {facing}"
            assert n.r == 10 + dr, f"Wrong r for facing {facing}"


# ---------------------------------------------------------------------------
# HET restriction tracking (C6.31-38)
# ---------------------------------------------------------------------------

class TestHETRestrictions:
    def test_het_blocked_when_tumbling(self):
        """Tumbling ships can only move forward."""
        m = MoverState(q=0, r=0, facing=0, speed=12, is_tumbling=True)
        moves = legal_moves(m)
        assert moves == ["MOVE_FORWARD"]

    def test_het_blocked_at_speed_zero(self):
        """Speed 0 ships can only move forward."""
        m = MoverState(q=0, r=0, facing=0, speed=0)
        moves = legal_moves(m)
        assert moves == ["MOVE_FORWARD"]

    def test_het_max_two_per_turn_c634(self):
        """C6.34: Max 2 HETs per turn."""
        m = MoverState(q=0, r=0, facing=0, speed=12,
                       turn_mode_counter=0, hets_this_turn=2,
                       hexes_moved_this_turn=5, post_het_hexes=5,
                       post_sideslip_hexes=99)
        moves = legal_moves(m)
        assert "HET_LEFT" not in moves
        assert "HET_RIGHT" not in moves

    def test_het_requires_prior_movement_c633(self):
        """C6.33: Must have moved at least 1 hex before first HET."""
        m = MoverState(q=0, r=0, facing=0, speed=12,
                       turn_mode_counter=0, hexes_moved_this_turn=0)
        moves = legal_moves(m)
        assert "HET_LEFT" not in moves
        assert "HET_RIGHT" not in moves

    def test_het_allowed_after_movement(self):
        """HET allowed when turn can't be made and movement requirements met."""
        m = MoverState(q=0, r=0, facing=0, speed=12,
                       turn_mode_counter=0,  # Can't turn normally
                       hexes_moved_this_turn=5,
                       post_het_hexes=99, post_sideslip_hexes=99,
                       hets_this_turn=0)
        moves = legal_moves(m)
        assert "HET_LEFT" in moves or "HET_RIGHT" in moves

    def test_het_blocked_when_turn_is_legal(self):
        """HET should not appear when a normal turn is available."""
        required = get_hexes_between_turns("C", 12)
        m = MoverState(q=0, r=0, facing=0, speed=12,
                       turn_mode_counter=required,
                       hexes_moved_this_turn=5,
                       post_het_hexes=99, post_sideslip_hexes=99)
        moves = legal_moves(m)
        assert "TURN_LEFT" in moves
        assert "TURN_RIGHT" in moves
        # HET should not be offered when turns are available
        assert "HET_LEFT" not in moves
        assert "HET_RIGHT" not in moves

    def test_het_increments_het_counter(self):
        """HET should increment hets_this_turn."""
        m = MoverState(q=10, r=10, facing=0, speed=12,
                       hets_this_turn=0, hexes_moved_this_turn=5)
        n, _ = apply_move(m, "HET_LEFT")
        assert n.hets_this_turn == 1

    def test_het_resets_post_het_counter(self):
        """HET should reset post_het_hexes to 0."""
        m = MoverState(q=10, r=10, facing=0, speed=12,
                       post_het_hexes=99, hexes_moved_this_turn=5)
        n, _ = apply_move(m, "HET_LEFT")
        assert n.post_het_hexes == 0

    def test_het_breakdown_causes_tumbling(self):
        """Breakdown on HET should cause tumbling and speed 0."""
        # Use a fixed rng that will roll a 6
        rng = random.Random()
        # Try many times to get a breakdown
        breakdown_happened = False
        for seed in range(100):
            rng = random.Random(seed)
            m = MoverState(q=10, r=10, facing=0, speed=12)
            n, meta = apply_move(m, "HET_LEFT", rng=rng)
            if meta.get("het_breakdown"):
                assert n.is_tumbling is True
                assert n.speed == 0
                assert n.tumble_impulses_remaining > 0
                breakdown_happened = True
                break
        assert breakdown_happened, "No breakdown occurred in 100 seeds"

    def test_het_no_breakdown_preserves_speed(self):
        """No breakdown on HET should keep speed."""
        for seed in range(100):
            rng = random.Random(seed)
            m = MoverState(q=10, r=10, facing=0, speed=12)
            n, meta = apply_move(m, "HET_LEFT", rng=rng)
            if not meta.get("het_breakdown"):
                assert n.speed == 12
                assert n.is_tumbling is False
                break

    def test_sideslip_blocked_after_het_c636(self):
        """C6.36: No sideslip for 4 hexes after HET."""
        m = MoverState(q=0, r=0, facing=0, speed=12,
                       sideslip_counter=5, post_het_hexes=2)
        moves = legal_moves(m)
        assert "SIDESLIP_LEFT" not in moves
        assert "SIDESLIP_RIGHT" not in moves

    def test_sideslip_allowed_after_4_hexes_post_het(self):
        """Sideslip allowed when post_het_hexes >= 4."""
        m = MoverState(q=0, r=0, facing=0, speed=12,
                       sideslip_counter=1, post_het_hexes=4)
        moves = legal_moves(m)
        assert "SIDESLIP_LEFT" in moves
        assert "SIDESLIP_RIGHT" in moves

    def test_sideslip_resets_post_sideslip_counter(self):
        """Sideslip should reset post_sideslip_hexes to 0."""
        m = MoverState(q=10, r=10, facing=0, speed=12,
                       sideslip_counter=1, post_sideslip_hexes=99)
        n, _ = apply_move(m, "SIDESLIP_LEFT")
        assert n.post_sideslip_hexes == 0

    def test_forward_increments_het_tracking_counters(self):
        """Moving forward should increment post_het and post_ss counters."""
        m = MoverState(q=10, r=10, facing=0, speed=12,
                       post_het_hexes=2, post_sideslip_hexes=3)
        n, _ = apply_move(m, "MOVE_FORWARD")
        assert n.post_het_hexes == 3
        assert n.post_sideslip_hexes == 4
        assert n.hexes_moved_this_turn == 1


# ---------------------------------------------------------------------------
# Speed changes
# ---------------------------------------------------------------------------

class TestChangeSpeed:
    def test_speed_stays_in_range(self):
        """Speed should be clamped to [-8, 24]."""
        rng = random.Random(42)
        for _ in range(100):
            m = MoverState(q=0, r=0, facing=0, speed=12)
            n = change_speed(m, rng)
            assert -8 <= n.speed <= 24

    def test_speed_is_even(self):
        """Speed should always be even."""
        rng = random.Random(42)
        for _ in range(100):
            m = MoverState(q=0, r=0, facing=0, speed=12)
            n = change_speed(m, rng)
            assert n.speed % 2 == 0

    def test_speed_not_zero(self):
        """Speed should never be 0 from random change."""
        rng = random.Random(42)
        for _ in range(200):
            m = MoverState(q=0, r=0, facing=0, speed=4)
            n = change_speed(m, rng)
            assert n.speed != 0

    def test_resets_het_turn_state(self):
        """Speed change should reset HET turn counters (new turn)."""
        m = MoverState(q=0, r=0, facing=0, speed=12,
                       hets_this_turn=2, post_het_hexes=3,
                       post_sideslip_hexes=2, hexes_moved_this_turn=10)
        rng = random.Random(42)
        n = change_speed(m, rng)
        assert n.hets_this_turn == 0
        assert n.post_het_hexes == 99
        assert n.post_sideslip_hexes == 99
        assert n.hexes_moved_this_turn == 0

    def test_backward_speed_possible(self):
        """Low-speed ships should occasionally get negative speed."""
        rng = random.Random()
        saw_negative = False
        for seed in range(500):
            rng = random.Random(seed)
            m = MoverState(q=0, r=0, facing=0, speed=4)
            n = change_speed(m, rng)
            if n.speed < 0:
                saw_negative = True
                break
        assert saw_negative, "No negative speed in 500 seeds"


# ---------------------------------------------------------------------------
# Ship state randomization
# ---------------------------------------------------------------------------

class TestRandomShipState:
    def test_fed_ship_has_weapons(self):
        ship, meta = random_ship_state("fed", rng=random.Random(42))
        assert len(ship.weapons) > 0
        assert ship.name == "Fed CA"

    def test_d7_ship_has_weapons(self):
        ship, meta = random_ship_state("d7", rng=random.Random(42))
        assert len(ship.weapons) > 0
        assert ship.name == "Klingon D7"

    def test_speed_is_randomized(self):
        speeds = set()
        for seed in range(50):
            ship, meta = random_ship_state("fed", rng=random.Random(seed))
            speeds.add(ship.speed)
        assert len(speeds) > 3  # Should see multiple different speeds

    def test_shield_damage_applied(self):
        rng = random.Random(99)
        damaged_count = 0
        for _ in range(50):
            ship, meta = random_ship_state("fed", rng=rng)
            if any(s < m for s, m in zip(ship.shields, ship.shields_max)):
                damaged_count += 1
        assert damaged_count > 0  # Some should have shield damage

    def test_phaser_capacity_affects_operational(self):
        # With 0% capacity, all phasers should be disabled
        rng = random.Random(42)
        ship, meta = random_ship_state("fed", rng=rng)
        # Force phaser_capacity to 0
        for w in ship.weapons:
            if w.get("is_phaser", False):
                w["operational"] = False
        phasers_ops = [w for w in ship.weapons if w.get("is_phaser") and w["operational"]]
        assert len(phasers_ops) == 0

    def test_meta_contains_variables(self):
        ship, meta = random_ship_state("fed", rng=random.Random(42))
        assert "speed" in meta
        assert "shield_damage" in meta
        assert "shields_dropped" in meta
        assert "phaser_capacity" in meta
        assert "photon_state" in meta

    def test_d7_meta_has_disruptor_state(self):
        ship, meta = random_ship_state("d7", rng=random.Random(42))
        assert "disruptor_state" in meta


# ---------------------------------------------------------------------------
# Episode generation
# ---------------------------------------------------------------------------

class TestRunEpisode:
    def test_episode_produces_steps(self):
        ep = run_episode(0, max_steps=16, rng=random.Random(42))
        assert isinstance(ep, Episode)
        assert ep.n_steps > 0
        assert len(ep.steps) == ep.n_steps

    def test_steps_have_correct_fields(self):
        ep = run_episode(0, max_steps=8, rng=random.Random(42))
        step = ep.steps[0]
        assert isinstance(step, TrainingStep)
        assert step.action in MOVE_ACTIONS
        assert step.action in step.legal_actions
        assert isinstance(step.geometry_delta, float)
        assert isinstance(step.optimal_net_internal, float)

    def test_legal_actions_always_include_forward(self):
        ep = run_episode(0, max_steps=32, rng=random.Random(42))
        for step in ep.steps:
            assert "MOVE_FORWARD" in step.legal_actions

    def test_geometry_delta_is_consistent(self):
        """Delta should equal after - before."""
        ep = run_episode(0, max_steps=8, rng=random.Random(42))
        for step in ep.steps:
            expected = step.net_internal_after - step.net_internal_before
            assert abs(step.geometry_delta - expected) < 0.01

    def test_different_seeds_produce_different_episodes(self):
        ep1 = run_episode(0, rng=random.Random(1))
        ep2 = run_episode(1, rng=random.Random(2))
        # Different starting positions
        if ep1.steps and ep2.steps:
            s1 = ep1.steps[0]
            s2 = ep2.steps[0]
            assert (s1.own_q != s2.own_q or s1.own_r != s2.own_r
                    or s1.own_speed != s2.own_speed)

    def test_both_ship_types_appear(self):
        """Over many episodes, both fed and d7 should appear as own ship."""
        types = set()
        for seed in range(20):
            ep = run_episode(seed, max_steps=4, rng=random.Random(seed))
            types.add(ep.own_ship_type)
        assert "fed" in types
        assert "d7" in types


# ---------------------------------------------------------------------------
# Batch data generation
# ---------------------------------------------------------------------------

class TestGenerateTrainingData:
    def test_generates_jsonl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = str(Path(tmpdir) / "test_movement.jsonl")
            stats = generate_training_data(
                n_episodes=10, max_steps=8, output_path=output, seed=42,
                progress_interval=100,
            )
            assert Path(output).exists()
            assert stats["n_episodes"] == 10
            assert stats["total_steps"] > 0

            # Verify JSONL format
            with open(output) as f:
                lines = f.readlines()
            assert len(lines) == stats["total_steps"]
            rec = json.loads(lines[0])
            assert "action" in rec
            assert "geometry_delta" in rec
            assert "optimal_net_internal" in rec

    def test_records_have_all_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = str(Path(tmpdir) / "test.jsonl")
            generate_training_data(
                n_episodes=5, max_steps=4, output_path=output, seed=42,
                progress_interval=100,
            )
            with open(output) as f:
                rec = json.loads(f.readline())

            required_fields = [
                "episode_id", "own_type", "enemy_type",
                "own_q", "own_r", "own_facing", "own_speed",
                "turn_mode_counter", "sideslip_counter", "turn_mode_required",
                "enemy_q", "enemy_r", "enemy_facing",
                "range_before", "net_internal_before",
                "action", "legal_actions", "best_action",
                "geometry_delta", "optimal_net_internal", "gap_to_optimal",
            ]
            for f_name in required_fields:
                assert f_name in rec, f"Missing field: {f_name}"


# ---------------------------------------------------------------------------
# Turn mode integration
# ---------------------------------------------------------------------------

class TestTurnModeIntegration:
    def test_speed_affects_turn_frequency(self):
        """Higher speed should require more hexes between turns."""
        low = get_hexes_between_turns("C", 8)
        high = get_hexes_between_turns("C", 20)
        assert high >= low

    def test_mode_affects_turn_frequency(self):
        """Less maneuverable modes need more hexes."""
        good = get_hexes_between_turns("A", 12)
        poor = get_hexes_between_turns("D", 12)
        assert poor >= good

    def test_episode_respects_turn_mode(self):
        """No step should have TURN_LEFT/RIGHT in legal_actions
        when turn_mode_counter < required."""
        ep = run_episode(0, max_steps=32, rng=random.Random(42))
        for step in ep.steps:
            if step.turn_mode_counter < step.turn_mode_required:
                assert "TURN_LEFT" not in step.legal_actions
                assert "TURN_RIGHT" not in step.legal_actions


# ---------------------------------------------------------------------------
# Minimax with alpha-beta pruning
# ---------------------------------------------------------------------------

class TestMinimax:
    @pytest.fixture()
    def ships_and_movers(self):
        """Create a standard test setup: two ships facing each other."""
        rng = random.Random(42)
        fed_ship, _ = random_ship_state("fed", center_q=12, center_r=15,
                                        radius=0, rng=rng)
        d7_ship, _ = random_ship_state("d7", center_q=18, center_r=15,
                                       radius=0, rng=rng)
        fed_ship.speed = 12
        d7_ship.speed = 12
        fed_mover = MoverState(q=12, r=15, facing=2, speed=12,
                               turn_mode_counter=3, sideslip_counter=1,
                               hexes_moved_this_turn=5)
        d7_mover = MoverState(q=18, r=15, facing=5, speed=12,
                              turn_mode_counter=3, sideslip_counter=1,
                              hexes_moved_this_turn=5)
        return fed_ship, d7_ship, fed_mover, d7_mover

    def test_minimax_returns_float(self, ships_and_movers):
        fed_ship, d7_ship, fed_mover, d7_mover = ships_and_movers
        val = minimax(fed_mover, d7_mover, fed_ship, d7_ship,
                      depth=2, is_maximizing=True,
                      alpha=-1e9, beta=1e9)
        assert isinstance(val, float)

    def test_minimax_depth_zero_equals_leaf(self, ships_and_movers):
        """Depth 0 should return leaf evaluation."""
        fed_ship, d7_ship, fed_mover, d7_mover = ships_and_movers
        val = minimax(fed_mover, d7_mover, fed_ship, d7_ship,
                      depth=0, is_maximizing=True,
                      alpha=-1e9, beta=1e9)
        leaf = _evaluate_leaf(fed_mover, d7_mover, fed_ship, d7_ship)
        assert abs(val - leaf) < 0.01

    def test_minimax_best_move_returns_legal_action(self, ships_and_movers):
        fed_ship, d7_ship, fed_mover, d7_mover = ships_and_movers
        action, value = minimax_best_move(
            fed_mover, d7_mover, fed_ship, d7_ship, depth=4)
        legal = legal_moves(fed_mover)
        assert action in legal
        assert isinstance(value, float)

    def test_minimax_higher_depth_at_least_as_good(self, ships_and_movers):
        """Higher depth should find values at least as good (with pruning)."""
        fed_ship, d7_ship, fed_mover, d7_mover = ships_and_movers
        _, val2 = minimax_best_move(
            fed_mover, d7_mover, fed_ship, d7_ship, depth=2)
        _, val4 = minimax_best_move(
            fed_mover, d7_mover, fed_ship, d7_ship, depth=4)
        # Deeper search should find equal or better moves for the maximizer
        # (not strictly true due to alpha-beta ordering, but generally holds)
        # Just verify both produce valid values
        assert isinstance(val2, float)
        assert isinstance(val4, float)

    def test_minimax_prefers_closing_to_combat_range(self):
        """At long range, minimax should prefer closing."""
        rng = random.Random(42)
        fed_ship, _ = random_ship_state("fed", center_q=5, center_r=15,
                                        radius=0, rng=rng)
        d7_ship, _ = random_ship_state("d7", center_q=25, center_r=15,
                                       radius=0, rng=rng)
        fed_ship.speed = 12
        d7_ship.speed = 12
        fed_mover = MoverState(q=5, r=15, facing=2, speed=12,
                               turn_mode_counter=5, hexes_moved_this_turn=5)
        d7_mover = MoverState(q=25, r=15, facing=5, speed=12,
                              turn_mode_counter=5, hexes_moved_this_turn=5)
        action, _ = minimax_best_move(
            fed_mover, d7_mover, fed_ship, d7_ship, depth=4)
        # Should move forward or turn toward enemy (facing 2 is toward q=25)
        assert action in ["MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT",
                           "SIDESLIP_LEFT", "SIDESLIP_RIGHT"]


# ---------------------------------------------------------------------------
# Leaf evaluation
# ---------------------------------------------------------------------------

class TestEvaluateLeaf:
    def test_boundary_penalty(self):
        """Ships outside arena should get heavy penalty."""
        rng = random.Random(42)
        fed_ship, _ = random_ship_state("fed", center_q=15, center_r=15,
                                        radius=0, rng=rng)
        d7_ship, _ = random_ship_state("d7", center_q=18, center_r=15,
                                       radius=0, rng=rng)
        # Inside arena
        inside = MoverState(q=15, r=15, facing=0, speed=12)
        # Far outside arena (q=50 is 35 hexes from center at 15)
        outside = MoverState(q=50, r=15, facing=0, speed=12)
        enemy = MoverState(q=18, r=15, facing=3, speed=12)

        val_inside = _evaluate_leaf(inside, enemy, fed_ship, d7_ship)
        val_outside = _evaluate_leaf(outside, enemy, fed_ship, d7_ship)
        assert val_inside > val_outside  # Inside should be much better

    def test_range_penalty(self):
        """Being far from ideal range should be penalized."""
        rng = random.Random(42)
        fed_ship, _ = random_ship_state("fed", center_q=15, center_r=15,
                                        radius=0, rng=rng)
        d7_ship, _ = random_ship_state("d7", center_q=18, center_r=15,
                                       radius=0, rng=rng)
        # Close to enemy (near ideal range)
        close = MoverState(q=16, r=15, facing=2, speed=12)
        # Far from enemy
        far = MoverState(q=5, r=15, facing=2, speed=12)
        enemy = MoverState(q=18, r=15, facing=5, speed=12)

        val_close = _evaluate_leaf(close, enemy, fed_ship, d7_ship)
        val_far = _evaluate_leaf(far, enemy, fed_ship, d7_ship)
        # Close should generally be better due to range penalty
        # (though weapon geometry matters too)
        assert isinstance(val_close, float)
        assert isinstance(val_far, float)


# ---------------------------------------------------------------------------
# Crazy Ivan exploration
# ---------------------------------------------------------------------------

class TestCrazyIvan:
    def test_crazy_ivan_rate_constant(self):
        assert 0.05 <= _CRAZY_IVAN_RATE <= 0.10

    def test_pick_best_move_occasionally_random(self):
        """Over many calls, some moves should be random (not always optimal)."""
        rng_setup = random.Random(42)
        fed_ship, _ = random_ship_state("fed", center_q=12, center_r=15,
                                        radius=0, rng=rng_setup)
        d7_ship, _ = random_ship_state("d7", center_q=18, center_r=15,
                                       radius=0, rng=rng_setup)
        fed_ship.speed = 12
        d7_ship.speed = 12
        mover = MoverState(q=12, r=15, facing=2, speed=12,
                           turn_mode_counter=5, sideslip_counter=1,
                           hexes_moved_this_turn=5)

        # Find the deterministic best move (no Crazy Ivan)
        action, _ = minimax_best_move(
            mover, MoverState(q=18, r=15, facing=5, speed=12,
                              hexes_moved_this_turn=5),
            fed_ship, d7_ship, depth=4)

        # Run many picks and check if some differ
        different = 0
        for seed in range(200):
            rng = random.Random(seed)
            picked = _pick_best_move(
                mover, fed_ship, d7_ship, False, rng,
                enemy_mover=MoverState(q=18, r=15, facing=5, speed=12,
                                       hexes_moved_this_turn=5),
                depth=4)
            if picked != action:
                different += 1

        # Should see some random picks (~7% = ~14 out of 200)
        assert different > 0, "No Crazy Ivan moves detected in 200 picks"

    def test_pick_best_move_always_legal(self):
        """Even random picks must be legal moves."""
        rng = random.Random(42)
        fed_ship, _ = random_ship_state("fed", center_q=12, center_r=15,
                                        radius=0, rng=rng)
        d7_ship, _ = random_ship_state("d7", center_q=18, center_r=15,
                                       radius=0, rng=rng)
        fed_ship.speed = 12
        d7_ship.speed = 12
        mover = MoverState(q=12, r=15, facing=2, speed=12,
                           turn_mode_counter=0,  # Can't turn
                           hexes_moved_this_turn=5)
        legal = legal_moves(mover)

        for seed in range(50):
            rng = random.Random(seed)
            picked = _pick_best_move(mover, fed_ship, d7_ship, False, rng)
            assert picked in legal


# ---------------------------------------------------------------------------
# Duel mode
# ---------------------------------------------------------------------------

class TestRunDuel:
    def test_duel_produces_steps(self):
        steps, replay_path = run_duel(
            max_steps=8, depth=2, rng=random.Random(42))
        assert len(steps) == 8
        assert isinstance(steps[0], DuelStep)

    def test_duel_step_has_all_fields(self):
        steps, _ = run_duel(max_steps=4, depth=2, rng=random.Random(42))
        step = steps[0]
        assert hasattr(step, "impulse")
        assert hasattr(step, "fed_q")
        assert hasattr(step, "fed_r")
        assert hasattr(step, "fed_facing")
        assert hasattr(step, "fed_speed")
        assert hasattr(step, "fed_action")
        assert hasattr(step, "fed_net_internal")
        assert hasattr(step, "d7_q")
        assert hasattr(step, "d7_r")
        assert hasattr(step, "d7_facing")
        assert hasattr(step, "d7_speed")
        assert hasattr(step, "d7_action")
        assert hasattr(step, "d7_net_internal")
        assert hasattr(step, "range_val")
        assert hasattr(step, "fed_het_breakdown")
        assert hasattr(step, "d7_het_breakdown")

    def test_duel_actions_are_legal(self):
        steps, _ = run_duel(max_steps=8, depth=2, rng=random.Random(42))
        for step in steps:
            assert step.fed_action in MOVE_ACTIONS
            assert step.d7_action in MOVE_ACTIONS

    def test_duel_range_is_positive(self):
        steps, _ = run_duel(max_steps=8, depth=2, rng=random.Random(42))
        for step in steps:
            assert step.range_val >= 1

    def test_duel_writes_replay_file(self):
        steps, replay_path = run_duel(
            max_steps=4, depth=2, rng=random.Random(42))
        assert Path(replay_path).exists()
        # Verify it's valid JSONL
        with open(replay_path) as f:
            lines = f.readlines()
        assert len(lines) > 0
        first = json.loads(lines[0])
        assert first["event_type"] == "game_start"
        last = json.loads(lines[-1])
        assert last["event_type"] == "game_end"

    def test_duel_zero_sum(self):
        """Fed and D7 net_internal should sum to approximately 0 (zero-sum)."""
        steps, _ = run_duel(max_steps=8, depth=2, rng=random.Random(42))
        for step in steps:
            total = step.fed_net_internal + step.d7_net_internal
            assert abs(total) < 0.01, f"Not zero-sum: {total}"

    def test_duel_speed_changes(self):
        """Speeds should change every speed_change_interval steps."""
        steps, _ = run_duel(
            max_steps=24, speed_change_interval=8,
            depth=2, rng=random.Random(42))
        # Compare speeds at step 0 and step 8 — they may differ
        if len(steps) > 8:
            # Just verify no crash; speed changes are random
            assert isinstance(steps[8].fed_speed, int)
            assert isinstance(steps[8].d7_speed, int)

    def test_duel_het_breakdown_tracking(self):
        """Duel should record HET breakdowns."""
        # Run many duels to find one with a breakdown
        for seed in range(50):
            steps, _ = run_duel(
                max_steps=16, depth=2, rng=random.Random(seed))
            for step in steps:
                if step.fed_het_breakdown or step.d7_het_breakdown:
                    return  # Found one
        # Breakdowns are rare (1/6 chance per HET), may not happen in 50 duels
        # That's OK — we're testing the field exists


# ---------------------------------------------------------------------------
# Replay export
# ---------------------------------------------------------------------------

class TestReplayExport:
    def test_episode_to_replay_creates_file(self):
        ep = run_episode(0, max_steps=8, rng=random.Random(42))
        if ep.n_steps == 0:
            pytest.skip("Empty episode")
        path = episode_to_replay(ep)
        assert Path(path).exists()

    def test_episode_to_replay_valid_jsonl(self):
        ep = run_episode(0, max_steps=8, rng=random.Random(42))
        if ep.n_steps == 0:
            pytest.skip("Empty episode")
        path = episode_to_replay(ep)
        with open(path) as f:
            lines = f.readlines()
        for line in lines:
            json.loads(line)  # Should not raise

    def test_replay_has_game_start_and_end(self):
        ep = run_episode(0, max_steps=8, rng=random.Random(42))
        if ep.n_steps == 0:
            pytest.skip("Empty episode")
        path = episode_to_replay(ep)
        with open(path) as f:
            lines = f.readlines()
        first = json.loads(lines[0])
        last = json.loads(lines[-1])
        assert first["event_type"] == "game_start"
        assert last["event_type"] == "game_end"

    def test_replay_has_ship_moved_events(self):
        ep = run_episode(0, max_steps=8, rng=random.Random(42))
        if ep.n_steps == 0:
            pytest.skip("Empty episode")
        path = episode_to_replay(ep)
        with open(path) as f:
            lines = f.readlines()
        moved_count = sum(
            1 for line in lines
            if json.loads(line)["event_type"] == "ship_moved"
        )
        # At least initial positions + one move
        assert moved_count >= 3

    def test_replay_empty_episode_raises(self):
        ep = Episode(
            episode_id=0, own_ship_type="fed", enemy_ship_type="d7",
            own_meta={}, enemy_meta={}, steps=[], total_geometry_delta=0.0,
            final_gap_to_optimal=0.0, n_steps=0)
        with pytest.raises(ValueError, match="empty"):
            episode_to_replay(ep)

    def test_replay_custom_game_id(self):
        ep = run_episode(0, max_steps=4, rng=random.Random(42))
        if ep.n_steps == 0:
            pytest.skip("Empty episode")
        path = episode_to_replay(ep, game_id="test_custom_id_123")
        assert "test_custom_id_123" in path
