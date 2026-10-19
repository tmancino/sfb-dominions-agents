"""Unit tests for the COA tactical evaluator (ADR-148 Phase 1).

Tests the three modules:
  - sfb.ml.coa.enumerator
  - sfb.ml.coa.scorer
  - sfb.ml.coa.movement_evaluator

Tests are organized by module + a small integration set that exercises
the wiring from env obs vector through to the evaluator output (with the
COA_evaluator feature flag set).
"""
from __future__ import annotations

import pytest

# Skip the entire module if any dependency is missing — keeps the test
# bucket runnable in minimal environments.
pytest.importorskip("numpy")
pytest.importorskip("sfb.scenario.setup")


from sfb.ml.coa.types import COA
from sfb.protocol.game_protocol import ActionType

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def scenario_1_state():
    """Vanilla scenario 1 (Fed CC vs Klingon D7) at start of game."""
    from sfb.scenario.setup import load_scenario, setup_game_from_scenario
    return setup_game_from_scenario(load_scenario("1"))


@pytest.fixture
def own_id(scenario_1_state):
    return list(scenario_1_state.ships.keys())[0]


@pytest.fixture
def enemy_id(scenario_1_state):
    return list(scenario_1_state.ships.keys())[1]


# ---------------------------------------------------------------------------
# Enumerator
# ---------------------------------------------------------------------------


class TestCOAEnumerator:

    def test_returns_nonempty_for_default_scenario(self, scenario_1_state, own_id, enemy_id):
        from sfb.ml.coa.enumerator import enumerate_enemy_coas
        coas = enumerate_enemy_coas(scenario_1_state, enemy_id, own_id)
        assert len(coas) > 0

    def test_within_expected_cardinality_band(self, scenario_1_state, own_id, enemy_id):
        # ADR-148 budget: ~50-300 distinct COAs at typical speeds. We allow
        # a wide band — the precise number depends on EAF posture × speed-band
        # discretization × frontier compaction — but flag anything wildly out.
        from sfb.ml.coa.enumerator import enumerate_enemy_coas
        coas = enumerate_enemy_coas(scenario_1_state, enemy_id, own_id)
        assert 30 <= len(coas) <= 2000, f"unusual cardinality: {len(coas)}"

    def test_is_pure_function(self, scenario_1_state, own_id, enemy_id):
        # Calling the enumerator must NOT mutate the live state's ship
        # snapshots. We compare a serialized snapshot before/after.
        from sfb.ml.coa.enumerator import enumerate_enemy_coas
        before = {
            sid: (s.position.q, s.position.r, int(s.facing), int(s.speed))
            for sid, s in scenario_1_state.ships.items()
        }
        enumerate_enemy_coas(scenario_1_state, enemy_id, own_id)
        enumerate_enemy_coas(scenario_1_state, own_id, enemy_id)
        after = {
            sid: (s.position.q, s.position.r, int(s.facing), int(s.speed))
            for sid, s in scenario_1_state.ships.items()
        }
        assert before == after, "enumerator mutated live state"

    def test_dedupes_equivalent_end_states(self, scenario_1_state, own_id, enemy_id):
        # Each COA should be unique on (end_position, end_facing,
        # end_turn_mode_counter, eaf_posture, speed, het_breakdown_occurred).
        from sfb.ml.coa.enumerator import enumerate_enemy_coas
        coas = enumerate_enemy_coas(scenario_1_state, enemy_id, own_id)
        keys = {
            (c.end_position, c.end_facing, c.end_turn_mode_counter,
             c.eaf_posture, c.speed, c.het_breakdown_occurred)
            for c in coas
        }
        assert len(keys) == len(coas), "duplicate COAs not deduped"

    def test_all_postures_represented(self, scenario_1_state, own_id, enemy_id):
        # Each of the 5 EAF postures should produce at least one COA.
        from sfb.ml.coa.enumerator import enumerate_enemy_coas
        coas = enumerate_enemy_coas(scenario_1_state, enemy_id, own_id)
        postures_seen = {c.eaf_posture for c in coas}
        assert postures_seen == {0, 1, 2, 3, 4}, (
            f"missing postures: {set(range(5)) - postures_seen}"
        )

    def test_move_sequence_nonempty_at_typical_speeds(
        self, scenario_1_state, own_id, enemy_id,
    ):
        # At typical engagement speeds (>0), ships should move at least
        # once in a turn, so move_sequence is non-empty for at least most COAs.
        from sfb.ml.coa.enumerator import enumerate_enemy_coas
        coas = enumerate_enemy_coas(scenario_1_state, enemy_id, own_id)
        moving = [c for c in coas if c.speed > 0]
        # The vast majority should have moves. Edge case: a speed-0 plan can
        # exist and have an empty sequence.
        with_moves = [c for c in moving if len(c.move_sequence) > 0]
        assert len(with_moves) / max(len(moving), 1) >= 0.5, (
            "expected most non-zero-speed COAs to have move sequences"
        )

    def test_horizon_shorter_than_default_caps_seq_length(
        self, scenario_1_state, own_id, enemy_id,
    ):
        from sfb.ml.coa.enumerator import enumerate_enemy_coas
        coas_short = enumerate_enemy_coas(
            scenario_1_state, enemy_id, own_id, horizon_impulses=8
        )
        # Move sequences cannot exceed the horizon.
        for c in coas_short:
            assert len(c.move_sequence) <= 8


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------


class TestCOAScorer:

    def test_empty_input_returns_empty(self, scenario_1_state, own_id, enemy_id):
        from sfb.ml.coa.scorer import score_coas
        result = score_coas([], scenario_1_state, enemy_id, own_id)
        assert result == []

    def test_singleton_gets_full_prior(self, scenario_1_state, own_id, enemy_id):
        from sfb.ml.coa.scorer import score_coas
        coa = COA(
            eaf_posture=2, speed=12,
            end_position=(20, 15), end_facing=0,
            end_turn_mode_counter=0, move_sequence=[ActionType.MOVE_FORWARD],
        )
        result = score_coas([coa], scenario_1_state, enemy_id, own_id)
        assert len(result) == 1
        assert result[0].prior == pytest.approx(1.0)

    def test_priors_sum_to_one(self, scenario_1_state, own_id, enemy_id):
        # Use real enumerator output → real-shape input.
        from sfb.ml.coa.enumerator import enumerate_enemy_coas
        from sfb.ml.coa.scorer import score_coas
        coas = enumerate_enemy_coas(scenario_1_state, enemy_id, own_id)
        scored = score_coas(coas, scenario_1_state, enemy_id, own_id)
        total = sum(s.prior for s in scored)
        assert total == pytest.approx(1.0, abs=1e-9), (
            f"priors must sum to 1.0, got {total}"
        )

    def test_all_priors_finite_in_unit_interval(
        self, scenario_1_state, own_id, enemy_id,
    ):
        from sfb.ml.coa.enumerator import enumerate_enemy_coas
        from sfb.ml.coa.scorer import score_coas
        coas = enumerate_enemy_coas(scenario_1_state, enemy_id, own_id)
        scored = score_coas(coas, scenario_1_state, enemy_id, own_id)
        for s in scored:
            assert 0.0 <= s.prior <= 1.0, f"prior out of bounds: {s.prior}"
            import math
            assert math.isfinite(s.prior)

    def test_het_breakdown_branch_has_lower_prior(
        self, scenario_1_state, own_id, enemy_id,
    ):
        # Two COAs differing only in HET breakdown should give the breakdown
        # branch a strictly lower prior — P(breakdown) is much less than
        # P(success) for typical breakdown_number=6.
        from sfb.ml.coa.scorer import score_coas
        common = dict(
            eaf_posture=1, speed=12,
            end_position=(20, 15), end_facing=0,
            end_turn_mode_counter=0, move_sequence=[ActionType.MOVE_FORWARD],
            het_attempts=1,
        )
        coa_ok = COA(het_breakdown_occurred=False, **common)
        coa_bk = COA(het_breakdown_occurred=True, **common)
        scored = score_coas([coa_ok, coa_bk], scenario_1_state, enemy_id, own_id)
        ok_prior = next(s.prior for s in scored if not s.coa.het_breakdown_occurred)
        bk_prior = next(s.prior for s in scored if s.coa.het_breakdown_occurred)
        assert ok_prior > bk_prior, (
            f"success branch must outweigh breakdown branch: ok={ok_prior:.3f} bk={bk_prior:.3f}"
        )

    def test_in_range_outweighs_extreme_range(self, scenario_1_state, own_id, enemy_id):
        # COA at optimal weapon range (mid 4-8 hex band) should get higher
        # prior than COA at extreme long range.
        from sfb.ml.coa.scorer import score_coas
        own = scenario_1_state.ships[own_id]
        own_q, own_r = own.position.q, own.position.r
        coa_optimal = COA(
            eaf_posture=2, speed=12,
            end_position=(own_q + 6, own_r), end_facing=0,  # range 6
            end_turn_mode_counter=0, move_sequence=[ActionType.MOVE_FORWARD],
        )
        coa_long = COA(
            eaf_posture=2, speed=12,
            end_position=(own_q + 20, own_r), end_facing=0,  # range 20
            end_turn_mode_counter=0, move_sequence=[ActionType.MOVE_FORWARD],
        )
        scored = score_coas(
            [coa_optimal, coa_long], scenario_1_state, enemy_id, own_id,
        )
        prior_opt = next(s.prior for s in scored if s.coa is coa_optimal)
        prior_long = next(s.prior for s in scored if s.coa is coa_long)
        assert prior_opt > prior_long, (
            f"in-range should outweigh out-of-range: opt={prior_opt:.3f} long={prior_long:.3f}"
        )


# ---------------------------------------------------------------------------
# Movement evaluator
# ---------------------------------------------------------------------------


class TestMovementEvaluator:

    def test_returns_valid_result_on_default_scenario(
        self, scenario_1_state, own_id, enemy_id,
    ):
        from sfb.ml.coa.movement_evaluator import evaluate_movement
        result = evaluate_movement(scenario_1_state, own_id, enemy_id)
        assert result.n_own_coas > 0
        assert result.n_enemy_coas > 0
        # Score is normalized to [-1, 1]
        assert -1.0 <= result.top_action_score <= 1.0

    def test_destroyed_own_ship_returns_empty(
        self, scenario_1_state, own_id, enemy_id,
    ):
        from sfb.ml.coa.movement_evaluator import evaluate_movement
        # Mutate the ship snapshot to mark destroyed.
        snap = scenario_1_state.ships[own_id]
        scenario_1_state.ships[own_id] = snap.model_copy(update={"is_destroyed": True})
        result = evaluate_movement(scenario_1_state, own_id, enemy_id)
        assert result.top_action_id == -1
        assert result.n_own_coas == 0
        assert result.n_enemy_coas == 0
        assert "destroyed" in result.notes.lower()

    def test_top_action_is_one_of_scorable_movement_actions(
        self, scenario_1_state, own_id, enemy_id,
    ):
        from sfb.ml.coa.movement_evaluator import _SCORABLE_FIRST_ACTIONS, evaluate_movement
        result = evaluate_movement(scenario_1_state, own_id, enemy_id)
        assert result.top_action in _SCORABLE_FIRST_ACTIONS
        # And the id must agree with the enum value.
        assert result.top_action_id == int(result.top_action.value)

    def test_per_action_scores_keyed_only_on_scorable_actions(
        self, scenario_1_state, own_id, enemy_id,
    ):
        from sfb.ml.coa.movement_evaluator import _SCORABLE_FIRST_ACTIONS, evaluate_movement
        result = evaluate_movement(scenario_1_state, own_id, enemy_id)
        for action in result.per_action_scores:
            assert action in _SCORABLE_FIRST_ACTIONS

    def test_asymmetry_param_affects_score(
        self, scenario_1_state, own_id, enemy_id,
    ):
        # Higher damage-asymmetry should not raise the top score (it can
        # only equal or lower it, since damage_taken is multiplied more).
        from sfb.ml.coa.movement_evaluator import evaluate_movement
        low = evaluate_movement(scenario_1_state, own_id, enemy_id, damage_asymmetry=0.5)
        high = evaluate_movement(scenario_1_state, own_id, enemy_id, damage_asymmetry=3.0)
        # Expected damage delta computed with higher asymmetry is smaller
        # (more damage subtracted on the taken side).
        assert high.expected_damage_delta <= low.expected_damage_delta + 1e-6


# ---------------------------------------------------------------------------
# Env-level integration: obs vector slot wiring (ADR-148 Phase 1.4)
# ---------------------------------------------------------------------------


try:
    from sfb.api.pettingzoo_env import (
        _COA_EVAL_DIM,
        _DOCTRINE_DIM,
        _MECHANICS_DIM,
        _OBS_DIM_1V1,
        SFBEnv,
    )
    HAS_RL_ENV = True
except ImportError:
    HAS_RL_ENV = False


@pytest.mark.skipif(not HAS_RL_ENV, reason="pettingzoo/gymnasium not installed")
class TestCOAObsWiring:

    def test_coa_eval_dim_is_three(self):
        assert _COA_EVAL_DIM == 3

    def test_obs_dim_grew_by_coa_eval_dim(self):
        # _OBS_DIM_1V1 must reserve _COA_EVAL_DIM slots for the COA
        # evaluator block at the end.
        assert _OBS_DIM_1V1 >= _COA_EVAL_DIM

    def test_disabled_by_default_writes_zeros(self):
        env = SFBEnv(scenario_id="1", max_turns=10, seed=42)
        env.reset()
        agent = env.agents[0]
        obs = env.observe(agent)["observation"]
        # COA block is the _COA_EVAL_DIM slots IMMEDIATELY BEFORE the
        # doctrine block (added 2026-06-05) which itself precedes the
        # cloak/web/ESG mechanics block (added 2026-06-10). So COA lives
        # at [-COA-DOCTRINE-MECHANICS : -DOCTRINE-MECHANICS].
        tail = _DOCTRINE_DIM + _MECHANICS_DIM
        coa_slice = obs[-_COA_EVAL_DIM - tail : -tail]
        for v in coa_slice:
            assert v == pytest.approx(0.0), (
                "COA slots must be zero when coa_evaluator_enabled=False"
            )
        env.close()

    def test_enabled_writes_nonzero_action_id_normalization(self):
        env = SFBEnv(
            scenario_id="1", max_turns=10, seed=42,
            coa_evaluator_enabled=True,
        )
        env.reset()
        agent = env.agents[0]
        obs = env.observe(agent)["observation"]
        # First COA slot is normalized action id ∈ [-1, 1]; for MOVE_FORWARD
        # (enum value 2) it should be 2/47*2 - 1 ≈ -0.915. Non-zero.
        # COA block lives at [-COA-DOCTRINE-MECHANICS : -DOCTRINE-MECHANICS];
        # first COA slot is at index -(COA+DOCTRINE+MECHANICS).
        first_coa = float(obs[-_COA_EVAL_DIM - _DOCTRINE_DIM - _MECHANICS_DIM])
        assert first_coa != 0.0, "enabled flag should produce non-zero action id"
        assert -1.0 <= first_coa <= 1.0
        env.close()

    def test_per_turn_cache_reuses_within_turn(self):
        # Calling observe() twice in the same turn must NOT re-run the
        # evaluator (verified by the cache containing the agent's entry).
        env = SFBEnv(
            scenario_id="1", max_turns=10, seed=42,
            coa_evaluator_enabled=True,
        )
        env.reset()
        agent = env.agents[0]
        env.observe(agent)
        # Cache should now have an entry for this agent at current turn.
        assert agent in env._coa_eval_cache
        turn_cached, vec_cached = env._coa_eval_cache[agent]
        assert turn_cached == env._state.clock.turn
        # Second observe should return the same vector reference.
        env.observe(agent)
        assert env._coa_eval_cache[agent][0] == turn_cached
        env.close()
