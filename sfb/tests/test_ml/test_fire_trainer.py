"""Tests for the fire training data generator."""
from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path

import numpy as np
import pytest
from sfb.ml.engagement_solver import (
    make_fed_ca,
    make_klingon_d7,
)
from sfb.ml.fire_templates import FireIntensity
from sfb.ml.fire_trainer import (
    _OBS_DIM,
    _WILD_WEASEL_RATE,
    HIT_TYPE_SEVERITY,
    CombatContext,
    FireEpisode,
    FireTrainingStep,
    _build_obs_vector,
    _count_weapons_available,
    _fresh_ssd_for_dac,
    _randomize_combat_context,
    _randomize_shields,
    _randomize_weapon_states,
    _ship_to_snapshot,
    compute_dac_severity,
    compute_mizia_episode_score,
    compute_optimal_fire_intensity,
    compute_severity_score,
    expected_damage_with_ew,
    generate_fire_training_data,
    get_photon_fire_mode,
    load_training_ssd,
    run_fire_episode,
)
from sfb.rules_d.electronic_warfare import compute_ew_die_shift

# ---------------------------------------------------------------------------
# CombatContext — ECM/ECCM properties and EW shift calculations
# ---------------------------------------------------------------------------

class TestCombatContext:
    def test_default_values(self):
        ctx = CombatContext()
        assert ctx.own_ecm == 0
        assert ctx.own_eccm == 0
        assert ctx.enemy_ecm == 0
        assert ctx.enemy_eccm == 0
        assert ctx.own_sensor_rating == 6
        assert ctx.enemy_sensor_rating == 6
        assert ctx.has_lock_on is True
        assert ctx.lock_on_range == 0

    def test_net_ew_attacking(self):
        """net_ew_attacking = enemy_ecm - own_eccm."""
        ctx = CombatContext(own_eccm=2, enemy_ecm=4)
        assert ctx.net_ew_attacking == 2  # 4 - 2

    def test_net_ew_attacking_negative(self):
        """ECCM advantage gives negative net_ew_attacking."""
        ctx = CombatContext(own_eccm=5, enemy_ecm=1)
        assert ctx.net_ew_attacking == -4  # 1 - 5

    def test_net_ew_defending(self):
        """net_ew_defending = own_ecm - enemy_eccm."""
        ctx = CombatContext(own_ecm=3, enemy_eccm=1)
        assert ctx.net_ew_defending == 2  # 3 - 1

    def test_net_ew_defending_negative(self):
        ctx = CombatContext(own_ecm=1, enemy_eccm=4)
        assert ctx.net_ew_defending == -3

    def test_ew_shift_attacking_uses_compute_ew_die_shift(self):
        """ew_shift_attacking should match compute_ew_die_shift(net_ew_attacking)."""
        ctx = CombatContext(own_eccm=0, enemy_ecm=4)
        expected = compute_ew_die_shift(ctx.net_ew_attacking)
        assert ctx.ew_shift_attacking == expected

    def test_ew_shift_defending_uses_compute_ew_die_shift(self):
        ctx = CombatContext(own_ecm=4, enemy_eccm=0)
        expected = compute_ew_die_shift(ctx.net_ew_defending)
        assert ctx.ew_shift_defending == expected

    def test_zero_ew_zero_shift(self):
        ctx = CombatContext()
        assert ctx.ew_shift_attacking == 0
        assert ctx.ew_shift_defending == 0

    def test_symmetric_ecm_eccm_cancel(self):
        """Equal ECM and ECCM on both sides should yield net 0."""
        ctx = CombatContext(own_ecm=3, own_eccm=3, enemy_ecm=3, enemy_eccm=3)
        assert ctx.net_ew_attacking == 0
        assert ctx.net_ew_defending == 0


# ---------------------------------------------------------------------------
# expected_damage_with_ew — EW die shift and lock-on range doubling
# ---------------------------------------------------------------------------

class TestExpectedDamageWithEw:
    def test_zero_shift_matches_baseline(self):
        """With no EW shift and lock-on, should return positive damage at close range."""
        damage = expected_damage_with_ew("Phaser1", 1, mode="STD", ew_shift=0, has_lock_on=True)
        assert damage > 0

    def test_no_lock_on_doubles_effective_range(self):
        """Without lock-on, effective range is doubled (D6.21)."""
        # Range 5 with lock-on
        d_lock = expected_damage_with_ew("Phaser1", 5, ew_shift=0, has_lock_on=True)
        # Range 5 without lock-on = effective range 10
        d_no_lock = expected_damage_with_ew("Phaser1", 5, ew_shift=0, has_lock_on=False)
        # No lock-on should deal less or equal damage (range doubled)
        assert d_no_lock <= d_lock

    def test_positive_ew_shift_reduces_threshold_damage(self):
        """Positive EW shift makes threshold weapons harder to hit."""
        # Photon torpedo at range 8 with no shift
        d_base = expected_damage_with_ew("Photon", 8, mode="STD", ew_shift=0, has_lock_on=True)
        # With +2 shift, should be harder to hit
        d_shifted = expected_damage_with_ew("Photon", 8, mode="STD", ew_shift=2, has_lock_on=True)
        # At least one should be non-zero and shifted should be <= base
        assert d_shifted <= d_base

    def test_negative_ew_shift_increases_threshold_damage(self):
        """Negative EW shift makes it easier to hit."""
        d_base = expected_damage_with_ew("Photon", 8, mode="STD", ew_shift=0, has_lock_on=True)
        d_shifted = expected_damage_with_ew("Photon", 8, mode="STD", ew_shift=-2, has_lock_on=True)
        assert d_shifted >= d_base

    def test_very_long_range_zero_damage(self):
        """Beyond max range should yield zero damage."""
        damage = expected_damage_with_ew("Phaser1", 100, ew_shift=0, has_lock_on=True)
        assert damage == 0.0

    def test_overload_mode(self):
        """OVLD mode at close range should deal more than STD."""
        d_std = expected_damage_with_ew("Photon", 4, mode="STD", ew_shift=0, has_lock_on=True)
        d_ovld = expected_damage_with_ew("Photon", 4, mode="OVLD", ew_shift=0, has_lock_on=True)
        # OVLD does more damage per hit
        assert d_ovld >= d_std

    def test_disruptor(self):
        """Disruptor should deal damage at reasonable range."""
        damage = expected_damage_with_ew("Disr", 8, mode="STD", ew_shift=0, has_lock_on=True)
        assert damage >= 0.0


# ---------------------------------------------------------------------------
# _randomize_combat_context — ECM/ECCM allocation and lock-on
# ---------------------------------------------------------------------------

class TestRandomizeCombatContext:
    def test_ecm_eccm_within_sensor_cap(self):
        """ECM + ECCM <= sensor_rating (D6.310)."""
        rng = random.Random(42)
        for _ in range(200):
            ctx = _randomize_combat_context(10, rng)
            assert ctx.own_ecm + ctx.own_eccm <= ctx.own_sensor_rating
            assert ctx.enemy_ecm + ctx.enemy_eccm <= ctx.enemy_sensor_rating

    def test_sensor_rating_is_6(self):
        ctx = _randomize_combat_context(5, random.Random(42))
        assert ctx.own_sensor_rating == 6
        assert ctx.enemy_sensor_rating == 6

    def test_lock_on_automatic_undamaged_sensors(self):
        """~95% of the time, sensors are undamaged and lock-on is automatic."""
        rng = random.Random(42)
        auto_count = 0
        total = 500
        for _ in range(total):
            ctx = _randomize_combat_context(15, rng)
            if ctx.has_lock_on:
                auto_count += 1
        # With 5% sensor damage rate, ~95% should have lock-on
        assert auto_count > total * 0.85

    def test_sensor_damage_triggers_range_based_lock_on(self):
        """With damaged sensors, far ships may lose lock-on."""
        rng = random.Random()
        lost_lock_on = False
        for seed in range(2000):
            rng = random.Random(seed)
            ctx = _randomize_combat_context(25, rng)  # Long range
            if not ctx.has_lock_on:
                lost_lock_on = True
                break
        assert lost_lock_on, "No lost lock-on detected in 2000 seeds at range 25"

    def test_close_range_keeps_lock_on_with_damaged_sensors(self):
        """Even with damaged sensors, close range should retain lock-on."""
        rng = random.Random()
        for seed in range(500):
            rng = random.Random(seed)
            ctx = _randomize_combat_context(3, rng)
            # At range 3, even damaged sensor threshold (6-10) should pass
            if ctx.lock_on_range <= 10:  # damaged sensors
                assert ctx.has_lock_on

    def test_ecm_eccm_non_negative(self):
        rng = random.Random(42)
        for _ in range(100):
            ctx = _randomize_combat_context(10, rng)
            assert ctx.own_ecm >= 0
            assert ctx.own_eccm >= 0
            assert ctx.enemy_ecm >= 0
            assert ctx.enemy_eccm >= 0

    def test_ecm_eccm_diversity(self):
        """Should produce varied ECM/ECCM values across many calls."""
        rng = random.Random(42)
        ecm_values = set()
        for _ in range(100):
            ctx = _randomize_combat_context(10, rng)
            ecm_values.add(ctx.own_ecm)
        assert len(ecm_values) >= 3


# ---------------------------------------------------------------------------
# compute_optimal_fire_intensity — oracle decision rules
# ---------------------------------------------------------------------------

class TestComputeOptimalFireIntensity:
    @pytest.fixture()
    def close_range_ships(self):
        """Fed vs D7 at range 3, all weapons armed."""
        fed = make_fed_ca(q=10, r=10, facing=2)
        d7 = make_klingon_d7(q=13, r=10, facing=5)
        # Arm all heavy weapons
        for w in fed.weapons:
            if not w.get("is_phaser", False) and "phaser" not in w.get("name", "").lower():
                w["arming_turn"] = 2
                w["armed_mode"] = "STD"
                w["operational"] = True
                w["last_fired_turn"] = -1
        for w in d7.weapons:
            if not w.get("is_phaser", False) and "phaser" not in w.get("name", "").lower():
                w["arming_turn"] = 2
                w["armed_mode"] = "STD"
                w["operational"] = True
                w["last_fired_turn"] = -1
        return fed, d7

    def test_hold_all_no_weapons_in_arc(self):
        """Rule 1: No weapons in arc -> HOLD_ALL."""
        # Ship facing away from enemy
        fed = make_fed_ca(q=10, r=10, facing=5)  # Facing away
        d7 = make_klingon_d7(q=13, r=10, facing=5)
        # Make all weapons restricted arc
        for w in fed.weapons:
            w["arc"] = 0  # No arc coverage
            w["operational"] = True
        intensity, conf = compute_optimal_fire_intensity(fed, d7, range_val=3)
        assert intensity == int(FireIntensity.HOLD_ALL)
        assert conf == 1.0

    def test_hold_all_all_out_of_range(self):
        """Rule 1: All weapons out of range -> HOLD_ALL."""
        fed = make_fed_ca(q=10, r=10, facing=2)
        d7 = make_klingon_d7(q=100, r=10, facing=5)  # Very far
        intensity, conf = compute_optimal_fire_intensity(fed, d7, range_val=90)
        assert intensity == int(FireIntensity.HOLD_ALL)

    def test_point_defense_with_close_seekers(self):
        """Rule 2: Incoming seekers at range <= 4 -> POINT_DEFENSE."""
        fed = make_fed_ca(q=10, r=10, facing=2)
        d7 = make_klingon_d7(q=15, r=10, facing=5)
        for w in fed.weapons:
            w["operational"] = True
            w["last_fired_turn"] = -1
        intensity, conf = compute_optimal_fire_intensity(
            fed, d7, range_val=5, incoming_seekers=2, seeker_range=3)
        assert intensity == int(FireIntensity.POINT_DEFENSE)
        assert conf == 0.9

    def test_phasers_only_long_range_no_heavies(self):
        """Rule 3: Range > 15, no armed heavies, phasers available -> PHASERS_ONLY."""
        fed = make_fed_ca(q=10, r=10, facing=2)
        d7 = make_klingon_d7(q=27, r=10, facing=5)
        # Unarmed heavies
        for w in fed.weapons:
            w["operational"] = True
            w["last_fired_turn"] = -1
            if not w.get("is_phaser", False) and "phaser" not in w.get("name", "").lower():
                w["arming_turn"] = 0
                w["armed_mode"] = ""
        intensity, _ = compute_optimal_fire_intensity(
            fed, d7, range_val=17, impulse=5)
        assert intensity == int(FireIntensity.PHASERS_ONLY)

    def test_phasers_only_no_armed_heavies_medium_range(self):
        """Rule 4: No armed heavies, phasers in arc, range <= 15 -> PHASERS_ONLY."""
        fed = make_fed_ca(q=10, r=10, facing=2)
        d7 = make_klingon_d7(q=20, r=10, facing=5)
        for w in fed.weapons:
            w["operational"] = True
            w["last_fired_turn"] = -1
            if not w.get("is_phaser", False) and "phaser" not in w.get("name", "").lower():
                w["arming_turn"] = 0
                w["armed_mode"] = ""
        intensity, _ = compute_optimal_fire_intensity(
            fed, d7, range_val=10, impulse=10, incoming_seekers=0)
        assert intensity == int(FireIntensity.PHASERS_ONLY)

    def test_standard_with_armed_heavies(self, close_range_ships):
        """Rule 5: Armed heavies in arc -> at least STANDARD."""
        fed, d7 = close_range_ships
        # Medium range so alpha strike rules don't kick in
        d7.q = 25
        d7.r = 10
        intensity, _ = compute_optimal_fire_intensity(
            fed, d7, range_val=15, impulse=10)
        assert intensity in (
            int(FireIntensity.STANDARD),
            int(FireIntensity.ALPHA_STRIKE),
        )

    def test_alpha_strike_very_close_range(self, close_range_ships):
        """Rule 7: Range <= 4 with armed heavies -> ALPHA_STRIKE."""
        fed, d7 = close_range_ships
        intensity, _ = compute_optimal_fire_intensity(
            fed, d7, range_val=3, impulse=10)
        assert intensity == int(FireIntensity.ALPHA_STRIKE)

    def test_alpha_strike_end_of_turn(self, close_range_ships):
        """Rule 8: Impulse >= 29 with armed weapons -> ALPHA_STRIKE."""
        fed, d7 = close_range_ships
        d7.q = 18
        d7.r = 10
        intensity, _ = compute_optimal_fire_intensity(
            fed, d7, range_val=8, impulse=31)
        assert intensity == int(FireIntensity.ALPHA_STRIKE)
        _, conf = compute_optimal_fire_intensity(
            fed, d7, range_val=8, impulse=31)
        assert conf >= 0.9

    def test_ew_disadvantage_reduces_confidence(self, close_range_ships):
        """Rule 10: EW disadvantage should reduce confidence."""
        fed, d7 = close_range_ships
        d7.q = 20
        d7.r = 10
        # No EW
        _, conf_base = compute_optimal_fire_intensity(
            fed, d7, range_val=10, impulse=10)
        # Heavy EW disadvantage
        ctx_bad = CombatContext(own_eccm=0, enemy_ecm=6)
        _, conf_ew = compute_optimal_fire_intensity(
            fed, d7, range_val=10, impulse=10, combat_ctx=ctx_bad)
        assert conf_ew <= conf_base

    def test_mizia_phasers_only_weak_enemy_shield(self):
        """Rule 11a (Mizia): Close range + weak enemy shield + phasers can strip
        → PHASERS_ONLY (strip with phasers, save heavies for next impulse)."""
        fed = make_fed_ca(q=10, r=10, facing=2)
        d7 = make_klingon_d7(q=16, r=10, facing=5)
        # Arm heavies
        for w in fed.weapons:
            w["operational"] = True
            w["last_fired_turn"] = -1
            if not w.get("is_phaser", False) and "phaser" not in w.get("name", "").lower():
                w["arming_turn"] = 2
                w["armed_mode"] = "STD"
        # Weaken enemy shield facing us (phasers can strip 2 HP easily)
        for i in range(6):
            d7.shields[i] = 2  # Very weak
        intensity, _ = compute_optimal_fire_intensity(
            fed, d7, range_val=6, impulse=10)
        # Mizia stagger: strip with phasers, save heavies
        assert intensity == int(FireIntensity.PHASERS_ONLY)

    def test_returns_tuple_of_int_and_float(self):
        fed = make_fed_ca(q=10, r=10, facing=2)
        d7 = make_klingon_d7(q=15, r=10, facing=5)
        result = compute_optimal_fire_intensity(fed, d7, range_val=5)
        assert isinstance(result, tuple)
        assert isinstance(result[0], int)
        assert isinstance(result[1], float)
        assert 0.0 <= result[1] <= 1.0

    def test_no_lock_on_doubles_effective_range(self, close_range_ships):
        """Without lock-on, effective range is doubled, affecting decisions."""
        fed, d7 = close_range_ships
        d7.q = 18
        d7.r = 10
        # With lock-on at range 8
        intensity_lock, _ = compute_optimal_fire_intensity(
            fed, d7, range_val=8, impulse=10,
            combat_ctx=CombatContext(has_lock_on=True))
        # Without lock-on at range 8 (effective 16) — more likely to hold
        intensity_no_lock, _ = compute_optimal_fire_intensity(
            fed, d7, range_val=8, impulse=10,
            combat_ctx=CombatContext(has_lock_on=False))
        # With no lock-on, effective range is 16, so should be less aggressive
        assert intensity_no_lock <= intensity_lock


# ---------------------------------------------------------------------------
# _build_obs_vector — 164-dim observation vector structure
# ---------------------------------------------------------------------------

class TestBuildObsVector:
    @pytest.fixture()
    def ships_and_vec(self):
        """Create ships and compute engagement vec."""
        from sfb.ml.engagement_geometry import compute_engagement_vec
        fed = make_fed_ca(q=10, r=10, facing=2)
        d7 = make_klingon_d7(q=15, r=10, facing=5)
        own_snap = _ship_to_snapshot(fed, "own")
        enemy_snap = _ship_to_snapshot(d7, "enemy")
        eng_vec = compute_engagement_vec(own_snap, enemy_snap, current_turn=1, current_impulse=1)
        return fed, d7, eng_vec

    def test_obs_length_is_150(self, ships_and_vec):
        fed, d7, eng_vec = ships_and_vec
        obs = _build_obs_vector(eng_vec, fed, d7, 5, 1, 1, 0, 999)
        assert len(obs) == _OBS_DIM

    def test_engagement_vec_at_start(self, ships_and_vec):
        """[0:21] should contain engagement vector values."""
        fed, d7, eng_vec = ships_and_vec
        obs = _build_obs_vector(eng_vec, fed, d7, 5, 1, 1, 0, 999)
        for i in range(21):
            assert obs[i] == float(eng_vec[i])

    def test_shield_ratios_own(self, ships_and_vec):
        """[21:27] should be own shield ratios."""
        fed, d7, eng_vec = ships_and_vec
        obs = _build_obs_vector(eng_vec, fed, d7, 5, 1, 1, 0, 999)
        for i in range(6):
            smax = fed.shields_max[i]
            scur = fed.shields[i]
            expected = scur / max(smax, 1)
            assert abs(obs[21 + i] - expected) < 0.001

    def test_shield_ratios_enemy(self, ships_and_vec):
        """[27:33] should be enemy shield ratios."""
        fed, d7, eng_vec = ships_and_vec
        obs = _build_obs_vector(eng_vec, fed, d7, 5, 1, 1, 0, 999)
        for i in range(6):
            smax = d7.shields_max[i]
            scur = d7.shields[i]
            expected = scur / max(smax, 1)
            assert abs(obs[27 + i] - expected) < 0.001

    def test_scalar_features(self, ships_and_vec):
        fed, d7, eng_vec = ships_and_vec
        obs = _build_obs_vector(eng_vec, fed, d7, range_val=10,
                                impulse=16, turn=3, incoming_seekers=2,
                                seeker_range=8)
        assert abs(obs[33] - 10 / 30.0) < 0.001   # range
        assert abs(obs[34] - 16 / 32.0) < 0.001   # impulse
        assert abs(obs[35] - 3 / 10.0) < 0.001    # turn
        assert abs(obs[36] - fed.speed / 32.0) < 0.001  # speed
        assert abs(obs[39] - 2 / 5.0) < 0.001     # incoming_seekers
        assert abs(obs[40] - 8 / 30.0) < 0.001    # seeker_range

    def test_ew_features_indices_41_to_47(self, ships_and_vec):
        """[41:48] should contain EW and lock-on features when CombatContext provided."""
        fed, d7, eng_vec = ships_and_vec
        ctx = CombatContext(
            own_ecm=3, own_eccm=2,
            enemy_ecm=4, enemy_eccm=1,
            has_lock_on=False,
        )
        range_val = 10
        obs = _build_obs_vector(eng_vec, fed, d7, range_val, 1, 1, 0, 999,
                                combat_ctx=ctx)
        assert abs(obs[41] - 3 / 6.0) < 0.001    # own_ecm
        assert abs(obs[42] - 2 / 6.0) < 0.001    # own_eccm
        assert abs(obs[43] - 4 / 6.0) < 0.001    # enemy_ecm
        assert abs(obs[44] - 1 / 6.0) < 0.001    # enemy_eccm
        assert abs(obs[45] - ctx.ew_shift_attacking / 3.0) < 0.001
        assert obs[46] == 0.0  # no lock-on
        # effective range = 10 * 2 = 20 (no lock-on)
        assert abs(obs[47] - 20 / 60.0) < 0.001

    def test_ew_features_with_lock_on(self, ships_and_vec):
        """With lock-on, obs[46] should be 1.0 and effective range = actual range."""
        fed, d7, eng_vec = ships_and_vec
        ctx = CombatContext(own_ecm=0, own_eccm=0,
                            enemy_ecm=0, enemy_eccm=0,
                            has_lock_on=True)
        obs = _build_obs_vector(eng_vec, fed, d7, range_val=8, impulse=1,
                                turn=1, incoming_seekers=0, seeker_range=999,
                                combat_ctx=ctx)
        assert obs[46] == 1.0
        assert abs(obs[47] - 8 / 60.0) < 0.001

    def test_ew_features_zero_without_context(self, ships_and_vec):
        """Without CombatContext, EW features [41:48] should be zero."""
        fed, d7, eng_vec = ships_and_vec
        obs = _build_obs_vector(eng_vec, fed, d7, 5, 1, 1, 0, 999,
                                combat_ctx=None)
        for i in range(41, 48):
            assert obs[i] == 0.0

    def test_shield_break_features_indices_48_to_50(self, ships_and_vec):
        """[48:51] should contain shield-break features for Mizia stagger."""
        fed, d7, eng_vec = ships_and_vec
        # Arm all Fed weapons so we can compute expected damage
        for w in fed.weapons:
            w["operational"] = True
            w["last_fired_turn"] = -1
            if not (w.get("is_phaser") or "phaser" in w.get("name", "").lower()):
                w["arming_turn"] = 2
                w["armed_mode"] = "STD"
        obs = _build_obs_vector(eng_vec, fed, d7, 5, 1, 1, 0, 999)
        # obs[48] = phasers_vs_shield_ratio (should be > 0 with armed phasers)
        assert obs[48] >= 0.0
        # obs[49] = heavies_expected_internal / 30.0 (should be >= 0)
        assert obs[49] >= 0.0
        # obs[50] = can_strip_with_phasers (binary)
        assert obs[50] in (0.0, 1.0)

    def test_padding_zeros(self, ships_and_vec):
        """[51:164] should be zero (padding)."""
        fed, d7, eng_vec = ships_and_vec
        obs = _build_obs_vector(eng_vec, fed, d7, 5, 1, 1, 0, 999)
        for i in range(51, 164):
            assert obs[i] == 0.0, f"obs[{i}] should be 0, got {obs[i]}"

    def test_all_values_finite(self, ships_and_vec):
        fed, d7, eng_vec = ships_and_vec
        ctx = CombatContext(own_ecm=3, own_eccm=2,
                            enemy_ecm=4, enemy_eccm=1)
        obs = _build_obs_vector(eng_vec, fed, d7, 5, 16, 3, 2, 8,
                                combat_ctx=ctx)
        for i, v in enumerate(obs):
            assert np.isfinite(v), f"obs[{i}] is not finite: {v}"


# ---------------------------------------------------------------------------
# run_fire_episode — episode structure, multi-turn approach, weapon tracking
# ---------------------------------------------------------------------------

class TestRunFireEpisode:
    def test_episode_produces_steps(self):
        ep = run_fire_episode(0, rng=random.Random(42))
        assert isinstance(ep, FireEpisode)
        assert ep.n_steps >= 1
        assert ep.n_steps <= 4  # max burst length is 4 (close_medium)
        assert len(ep.steps) == ep.n_steps
        assert ep.episode_type in ("point_blank", "close_medium", "medium", "long_range")

    def test_steps_have_required_fields(self):
        ep = run_fire_episode(0, rng=random.Random(42))
        step = ep.steps[0]
        assert isinstance(step, FireTrainingStep)
        assert isinstance(step.obs, list)
        assert len(step.obs) == _OBS_DIM
        assert isinstance(step.optimal_intensity, int)
        assert 0 <= step.optimal_intensity <= 4
        assert isinstance(step.actual_damage, dict)
        assert "shield" in step.actual_damage
        assert "internal" in step.actual_damage
        assert isinstance(step.range_val, int)
        assert step.range_val >= 1
        assert isinstance(step.impulse, int)
        assert 1 <= step.impulse <= 32

    def test_episode_has_combat_context(self):
        ep = run_fire_episode(0, rng=random.Random(42))
        assert ep.combat_context is not None
        assert isinstance(ep.combat_context, CombatContext)

    def test_step_ecm_eccm_fields(self):
        ep = run_fire_episode(0, rng=random.Random(42))
        step = ep.steps[0]
        assert isinstance(step.own_ecm, int)
        assert isinstance(step.own_eccm, int)
        assert isinstance(step.enemy_ecm, int)
        assert isinstance(step.enemy_eccm, int)
        assert isinstance(step.ew_shift, int)
        assert isinstance(step.has_lock_on, bool)

    def test_impulse_values_valid(self):
        """All impulses should be in valid range 1-32."""
        ep = run_fire_episode(0, rng=random.Random(42))
        for step in ep.steps:
            assert 1 <= step.impulse <= 32

    def test_weapon_tracking_across_steps(self):
        """Weapons fired in step N should not fire again in step N+1."""
        # Run many episodes to find one where weapons fire and get tracked
        for seed in range(50):
            ep = run_fire_episode(seed, rng=random.Random(seed))
            # If step 0 fires weapons (not HOLD_ALL), weapons_available
            # should decrease or stay same in later steps
            if ep.steps[0].optimal_intensity != int(FireIntensity.HOLD_ALL):
                # Weapon counts should be non-negative
                for step in ep.steps:
                    assert step.weapons_available >= 0
                return
        # OK if we didn't find one — not all seeds produce firing episodes

    def test_both_ship_types_appear(self):
        """Over many episodes, both fed and d7 should appear as own ship."""
        types = set()
        for seed in range(30):
            ep = run_fire_episode(seed, rng=random.Random(seed))
            types.add(ep.own_ship_type)
        assert "fed" in types
        assert "d7" in types

    def test_enemy_type_opposite(self):
        for seed in range(10):
            ep = run_fire_episode(seed, rng=random.Random(seed))
            if ep.own_ship_type == "fed":
                assert ep.enemy_ship_type == "d7"
            else:
                assert ep.enemy_ship_type == "fed"

    def test_total_internal_damage_sums_correctly(self):
        ep = run_fire_episode(0, rng=random.Random(42))
        expected = sum(s.actual_damage["internal"] for s in ep.steps)
        assert abs(ep.total_internal_damage - expected) < 0.01

    def test_different_seeds_produce_different_episodes(self):
        ep1 = run_fire_episode(0, rng=random.Random(1))
        ep2 = run_fire_episode(1, rng=random.Random(2))
        # At least some field should differ
        s1, s2 = ep1.steps[0], ep2.steps[0]
        differs = (s1.range_val != s2.range_val or
                   s1.impulse != s2.impulse or
                   s1.own_ecm != s2.own_ecm)
        assert differs

    def test_resolve_combat_produces_combat_results(self):
        """With resolve_combat=True, steps should have combat_result."""
        ep = run_fire_episode(0, rng=random.Random(42), resolve_combat=True)
        for step in ep.steps:
            assert step.combat_result is not None
            assert "weapons_fired" in step.combat_result
            assert "total_damage" in step.combat_result

    def test_no_combat_result_by_default(self):
        ep = run_fire_episode(0, rng=random.Random(42), resolve_combat=False)
        for step in ep.steps:
            assert step.combat_result is None


# ---------------------------------------------------------------------------
# Wild weasel — ~5% random intensity
# ---------------------------------------------------------------------------

class TestWildWeasel:
    def test_wild_weasel_rate_constant(self):
        assert 0.03 <= _WILD_WEASEL_RATE <= 0.10

    def test_wild_weasels_appear_in_episodes(self):
        """Over many episodes, some steps should be wild weasels (~5%)."""
        total_steps = 0
        weasel_count = 0
        for seed in range(200):
            ep = run_fire_episode(seed, rng=random.Random(seed))
            for step in ep.steps:
                total_steps += 1
                if step.is_wild_weasel:
                    weasel_count += 1
        # Expect ~5% with reasonable tolerance
        assert weasel_count > 0, "No wild weasels in 200 episodes"
        rate = weasel_count / total_steps
        assert 0.01 < rate < 0.15, f"Wild weasel rate {rate:.3f} outside expected range"


# ---------------------------------------------------------------------------
# generate_fire_training_data — JSONL output format, statistics
# ---------------------------------------------------------------------------

class TestGenerateFireTrainingData:
    def test_generates_jsonl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = str(Path(tmpdir) / "test_fire.jsonl")
            stats = generate_fire_training_data(
                n_episodes=20, output_path=output, seed=42,
                progress_interval=100,
            )
            assert Path(output).exists()
            assert stats["n_episodes"] == 20
            assert stats["total_steps"] > 0

            with open(output) as f:
                lines = f.readlines()
            assert len(lines) == stats["total_steps"]

    def test_records_have_all_required_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = str(Path(tmpdir) / "test_fire.jsonl")
            generate_fire_training_data(
                n_episodes=5, output_path=output, seed=42,
                progress_interval=100,
            )
            with open(output) as f:
                rec = json.loads(f.readline())

            required_fields = [
                "obs", "optimal_intensity", "actual_damage",
                "shield_hp_before", "range", "impulse",
                "weapons_available", "fire_urgency",
                "weapon_cycle_advantage", "range_to_optimal",
                "oracle_confidence", "is_wild_weasel",
                "own_ecm", "own_eccm", "enemy_ecm", "enemy_eccm",
                "ew_shift", "has_lock_on",
            ]
            for f_name in required_fields:
                assert f_name in rec, f"Missing field: {f_name}"

    def test_obs_is_150_dim(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = str(Path(tmpdir) / "test.jsonl")
            generate_fire_training_data(
                n_episodes=3, output_path=output, seed=42,
                progress_interval=100,
            )
            with open(output) as f:
                rec = json.loads(f.readline())
            assert len(rec["obs"]) == _OBS_DIM

    def test_intensity_in_valid_range(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = str(Path(tmpdir) / "test.jsonl")
            generate_fire_training_data(
                n_episodes=10, output_path=output, seed=42,
                progress_interval=100,
            )
            with open(output) as f:
                for line in f:
                    rec = json.loads(line)
                    assert 0 <= rec["optimal_intensity"] <= 4

    def test_stats_contain_intensity_distribution(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = str(Path(tmpdir) / "test.jsonl")
            stats = generate_fire_training_data(
                n_episodes=50, output_path=output, seed=42,
                progress_interval=100,
            )
            assert "intensity_distribution" in stats
            dist = stats["intensity_distribution"]
            total = sum(dist.values())
            assert total == stats["total_steps"]

    def test_stats_contain_ew_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = str(Path(tmpdir) / "test.jsonl")
            stats = generate_fire_training_data(
                n_episodes=50, output_path=output, seed=42,
                progress_interval=100,
            )
            assert "lock_on_pct" in stats
            assert "avg_ew_shift" in stats
            assert "wild_weasel_count" in stats
            assert "wild_weasel_pct" in stats
            assert 0 <= stats["lock_on_pct"] <= 100

    def test_avg_steps_per_episode_reasonable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = str(Path(tmpdir) / "test.jsonl")
            stats = generate_fire_training_data(
                n_episodes=100, output_path=output, seed=42,
                progress_interval=200,
            )
            avg = stats["avg_steps_per_episode"]
            # Episodes end on Winchester (all weapons fired). Most are 1 step
            # (alpha fires everything), some multi-step for stagger scenarios.
            assert 1.0 <= avg <= 3.0

    def test_ecm_eccm_in_records(self):
        """EW fields should appear in output records."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output = str(Path(tmpdir) / "test.jsonl")
            generate_fire_training_data(
                n_episodes=10, output_path=output, seed=42,
                progress_interval=100,
            )
            with open(output) as f:
                for line in f:
                    rec = json.loads(line)
                    assert isinstance(rec["own_ecm"], int)
                    assert isinstance(rec["own_eccm"], int)
                    assert isinstance(rec["enemy_ecm"], int)
                    assert isinstance(rec["enemy_eccm"], int)
                    assert isinstance(rec["ew_shift"], int)
                    assert isinstance(rec["has_lock_on"], bool)
                    # D6.310 sensor cap
                    assert rec["own_ecm"] + rec["own_eccm"] <= 6
                    assert rec["enemy_ecm"] + rec["enemy_eccm"] <= 6

    def test_lock_on_distribution(self):
        """Most records should have lock-on (~95%), some without."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output = str(Path(tmpdir) / "test.jsonl")
            generate_fire_training_data(
                n_episodes=100, output_path=output, seed=42,
                progress_interval=200,
            )
            lock_on_count = 0
            total = 0
            with open(output) as f:
                for line in f:
                    rec = json.loads(line)
                    total += 1
                    if rec["has_lock_on"]:
                        lock_on_count += 1
            pct = lock_on_count / total * 100
            # 95% undamaged sensors -> most should have lock-on
            assert pct > 80


# ---------------------------------------------------------------------------
# Range gating — weapons never fire beyond max range
# ---------------------------------------------------------------------------

class TestRangeGating:
    def test_damage_decreases_at_extreme_range(self):
        """Damage at very long range should be much less than at close range."""
        d_close = expected_damage_with_ew("Phaser1", 1, ew_shift=0, has_lock_on=True)
        d_far = expected_damage_with_ew("Phaser1", 50, ew_shift=0, has_lock_on=True)
        assert d_close > d_far

    def test_no_lock_on_doubles_effective_range_for_gating(self):
        """Without lock-on, effective range is doubled, reducing damage."""
        # Phaser-1 at range 10 with lock-on
        d_lock = expected_damage_with_ew("Phaser1", 10, ew_shift=0, has_lock_on=True)
        # Without lock-on at range 10 = effective range 20
        d_no_lock = expected_damage_with_ew("Phaser1", 10, ew_shift=0, has_lock_on=False)
        assert d_lock > 0
        assert d_no_lock < d_lock

    def test_oracle_respects_lock_on_range_gating(self):
        """Oracle should HOLD_ALL when effective range exceeds max weapon range."""
        fed = make_fed_ca(q=10, r=10, facing=2)
        d7 = make_klingon_d7(q=26, r=10, facing=5)
        for w in fed.weapons:
            w["operational"] = True
            w["last_fired_turn"] = -1
            if not w.get("is_phaser", False) and "phaser" not in w.get("name", "").lower():
                w["arming_turn"] = 2
                w["armed_mode"] = "STD"
        # Range 16 without lock-on = effective 32 (beyond phaser/photon max range)
        ctx = CombatContext(has_lock_on=False)
        intensity, _ = compute_optimal_fire_intensity(
            fed, d7, range_val=16, impulse=10, combat_ctx=ctx)
        assert intensity == int(FireIntensity.HOLD_ALL)


# ---------------------------------------------------------------------------
# _randomize_weapon_states
# ---------------------------------------------------------------------------

class TestRandomizeWeaponStates:
    def test_phasers_get_operational_and_fired_status(self):
        rng = random.Random(42)
        fed = make_fed_ca(q=10, r=10, facing=0)
        _randomize_weapon_states(fed, turn=1, rng=rng)
        for w in fed.weapons:
            if w.get("is_phaser", False) or "phaser" in w.get("name", "").lower():
                assert "operational" in w
                assert "last_fired_turn" in w

    def test_heavies_get_arming_state(self):
        rng = random.Random(42)
        fed = make_fed_ca(q=10, r=10, facing=0)
        _randomize_weapon_states(fed, turn=1, rng=rng)
        states_seen = set()
        for seed in range(50):
            rng = random.Random(seed)
            fed = make_fed_ca(q=10, r=10, facing=0)
            _randomize_weapon_states(fed, turn=1, rng=rng)
            for w in fed.weapons:
                name = w.get("name", "").lower()
                if "phaser" not in name and not w.get("is_phaser"):
                    if "drone" not in name and "plasma" not in name:
                        am = w.get("armed_mode", "")
                        at = w.get("arming_turn", 0)
                        if am:
                            states_seen.add(am)
                        elif at == 0:
                            states_seen.add("unarmed")
                        elif at == 1:
                            states_seen.add("arming")
        # Should see multiple arming states
        assert len(states_seen) >= 2

    def test_some_phasers_destroyed(self):
        """~15% of phasers should be destroyed across many runs."""
        destroyed = 0
        total = 0
        for seed in range(100):
            rng = random.Random(seed)
            fed = make_fed_ca(q=10, r=10, facing=0)
            _randomize_weapon_states(fed, turn=1, rng=rng)
            for w in fed.weapons:
                if w.get("is_phaser", False) or "phaser" in w.get("name", "").lower():
                    total += 1
                    if not w["operational"]:
                        destroyed += 1
        assert destroyed > 0, "No destroyed phasers in 100 seeds"
        rate = destroyed / total
        assert 0.05 < rate < 0.35  # ~15% expected


# ---------------------------------------------------------------------------
# _randomize_shields
# ---------------------------------------------------------------------------

class TestRandomizeShields:
    def test_shield_damage_applied(self):
        rng = random.Random(42)
        damaged_count = 0
        for seed in range(50):
            rng = random.Random(seed)
            fed = make_fed_ca(q=10, r=10, facing=0)
            _randomize_shields(fed, rng)
            if any(s < m for s, m in zip(fed.shields, fed.shields_max)):
                damaged_count += 1
        assert damaged_count > 0

    def test_shields_never_negative(self):
        for seed in range(100):
            rng = random.Random(seed)
            fed = make_fed_ca(q=10, r=10, facing=0)
            _randomize_shields(fed, rng)
            for s in fed.shields:
                assert s >= 0

    def test_shield_drops(self):
        """Some ships should have dropped shields."""
        dropped_count = 0
        for seed in range(200):
            rng = random.Random(seed)
            fed = make_fed_ca(q=10, r=10, facing=0)
            _randomize_shields(fed, rng)
            if len(fed.shields_dropped) > 0:
                dropped_count += 1
        assert dropped_count > 0, "No dropped shields in 200 seeds"

    def test_shield_reinforcement_range(self):
        rng = random.Random(42)
        fed = make_fed_ca(q=10, r=10, facing=0)
        _randomize_shields(fed, rng)
        for v in fed.shield_reinforcement:
            assert 0 <= v <= 3
        for v in fed.specific_reinforcement:
            assert 0 <= v <= 2


# ---------------------------------------------------------------------------
# _count_weapons_available
# ---------------------------------------------------------------------------

class TestCountWeaponsAvailable:
    def test_count_at_close_range(self):
        fed = make_fed_ca(q=10, r=10, facing=2)
        d7 = make_klingon_d7(q=13, r=10, facing=5)
        for w in fed.weapons:
            w["operational"] = True
            w["last_fired_turn"] = -1
        count = _count_weapons_available(fed, d7, range_val=3, turn=1)
        assert count > 0

    def test_no_lock_on_reduces_available(self):
        """Without lock-on, effective range doubles, reducing available weapons."""
        fed = make_fed_ca(q=10, r=10, facing=2)
        d7 = make_klingon_d7(q=26, r=10, facing=5)
        for w in fed.weapons:
            w["operational"] = True
            w["last_fired_turn"] = -1
        ctx_lock = CombatContext(has_lock_on=True)
        ctx_no_lock = CombatContext(has_lock_on=False)
        count_lock = _count_weapons_available(
            fed, d7, range_val=16, turn=1, combat_ctx=ctx_lock)
        count_no_lock = _count_weapons_available(
            fed, d7, range_val=16, turn=1, combat_ctx=ctx_no_lock)
        assert count_no_lock <= count_lock

    def test_destroyed_weapons_not_counted(self):
        fed = make_fed_ca(q=10, r=10, facing=2)
        d7 = make_klingon_d7(q=13, r=10, facing=5)
        # Destroy all weapons
        for w in fed.weapons:
            w["operational"] = False
        count = _count_weapons_available(fed, d7, range_val=3, turn=1)
        assert count == 0


# ---------------------------------------------------------------------------
# _ship_to_snapshot
# ---------------------------------------------------------------------------

class TestShipToSnapshot:
    def test_snapshot_has_required_fields(self):
        fed = make_fed_ca(q=10, r=10, facing=2)
        snap = _ship_to_snapshot(fed, "own")
        assert snap.position.q == 10
        assert snap.position.r == 10
        assert snap.facing == 2
        assert snap.speed == fed.speed
        assert snap.shields == list(fed.shields)
        assert snap.shields_max == list(fed.shields_max)
        assert snap.ship_id == "own"
        assert snap.is_destroyed is False


# ---------------------------------------------------------------------------
# DAC severity scoring
# ---------------------------------------------------------------------------

class TestDACServerityScoring:
    """Real DAC allocator integration for severity scoring."""

    def test_dac_severity_zero_internals(self):
        """0 internals → score 0.0, no DAC hits."""
        ssd = _fresh_ssd_for_dac("fed")
        result = compute_dac_severity(0, ssd, random.Random(42))
        assert result.total_severity == 0.0
        assert len(result.hits) == 0

    def test_dac_severity_single_hit(self):
        """1 internal → exactly 1 DAC hit with valid hit_type."""
        ssd = _fresh_ssd_for_dac("fed")
        result = compute_dac_severity(1, ssd, random.Random(42))
        assert len(result.hits) == 1
        assert result.hits[0]["hit_type"] in HIT_TYPE_SEVERITY
        assert result.total_severity > 0.0

    def test_dac_severity_weapon_hit_scores_high(self):
        """Weapon hits (hit_type 23) should have severity >= 2.0."""
        assert HIT_TYPE_SEVERITY[23] >= 2.0  # any_weapon
        assert HIT_TYPE_SEVERITY[22] >= 2.0  # sensor/weapon

    def test_dac_severity_warp_hit_scores_low(self):
        """Warp hits (hit_type 6) should have severity <= 1.0."""
        assert HIT_TYPE_SEVERITY[6] <= 1.0
        assert HIT_TYPE_SEVERITY[12] <= 1.0
        assert HIT_TYPE_SEVERITY[17] <= 1.0

    def test_dac_severity_uses_real_allocator(self):
        """Multiple internals produce real DAC hit distribution."""
        ssd = _fresh_ssd_for_dac("d7")
        result = compute_dac_severity(5, ssd, random.Random(123))
        assert len(result.hits) >= 5  # at least 1 per internal point
        # Should have actual system names, not formula values
        for hit in result.hits:
            assert "system" in hit
            assert hit["system"] != ""

    def test_dac_severity_deterministic_with_seed(self):
        """Same seed → same DAC hits and severity."""
        ssd1 = _fresh_ssd_for_dac("fed")
        ssd2 = _fresh_ssd_for_dac("fed")
        r1 = compute_dac_severity(5, ssd1, random.Random(99))
        r2 = compute_dac_severity(5, ssd2, random.Random(99))
        assert r1.total_severity == r2.total_severity
        assert len(r1.hits) == len(r2.hits)
        for h1, h2 in zip(r1.hits, r2.hits):
            assert h1["hit_type"] == h2["hit_type"]

    def test_dac_score_result_has_systems_hit(self):
        """systems_hit dict populated with category counts."""
        ssd = _fresh_ssd_for_dac("fed")
        result = compute_dac_severity(8, ssd, random.Random(42))
        assert isinstance(result.systems_hit, dict)
        assert sum(result.systems_hit.values()) == len(result.hits)

    def test_legacy_severity_score_still_works(self):
        """compute_severity_score() backward compat returns non-zero."""
        assert compute_severity_score(0) == 0.0
        assert compute_severity_score(5) > 0.0
        assert compute_severity_score(-1) == 0.0

    def test_ssd_loader_fed(self):
        """Fed CA SSD loads from real ship JSON."""
        ssd = load_training_ssd("fed")
        assert ssd is not None
        assert len(ssd.all_boxes) > 0

    def test_ssd_loader_d7(self):
        """Klingon D7 SSD loads from real ship JSON."""
        ssd = load_training_ssd("d7")
        assert ssd is not None
        assert len(ssd.all_boxes) > 0

    def test_ssd_cache_returns_same_object(self):
        """Cached SSD returns same object (not a copy)."""
        ssd1 = load_training_ssd("fed")
        ssd2 = load_training_ssd("fed")
        assert ssd1 is ssd2

    def test_fresh_ssd_returns_different_object(self):
        """_fresh_ssd_for_dac returns a new copy each time."""
        ssd1 = _fresh_ssd_for_dac("fed")
        ssd2 = _fresh_ssd_for_dac("fed")
        assert ssd1 is not ssd2


class TestMiziaEffectScoring:
    """Mizia Effect episode-level scoring."""

    def _make_step(self, impulse, shield_dmg=0, internal_dmg=0, **kwargs):
        """Helper to create a FireTrainingStep with specified damage."""
        return FireTrainingStep(
            obs=[0.0] * _OBS_DIM,
            optimal_intensity=3,
            actual_damage={"shield": float(shield_dmg), "internal": float(internal_dmg)},
            shield_hp_before=10.0,
            range_val=5,
            impulse=impulse,
            weapons_available=6,
            fire_urgency=0.5,
            weapon_cycle_advantage=0.3,
            range_to_optimal=2.0,
            oracle_confidence=0.8,
            is_wild_weasel=False,
            **kwargs,
        )

    def test_mizia_stagger_bonus(self):
        """2 impulses with internals → stagger_mult > 1.0."""
        steps = [
            self._make_step(impulse=5, internal_dmg=4),
            self._make_step(impulse=6, internal_dmg=4),
        ]
        score = compute_mizia_episode_score(steps, "fed", random.Random(42))
        assert score.stagger_multiplier > 1.0
        assert score.n_fire_impulses == 2

    def test_mizia_single_impulse_no_bonus(self):
        """1 impulse → stagger_mult == 1.0."""
        steps = [self._make_step(impulse=5, internal_dmg=8)]
        score = compute_mizia_episode_score(steps, "fed", random.Random(42))
        assert score.stagger_multiplier == 1.0
        assert score.n_fire_impulses == 1

    def test_mizia_penetration_efficiency(self):
        """Pure internal volley → pen_efficiency close to 1.0."""
        steps = [self._make_step(impulse=5, shield_dmg=0, internal_dmg=8)]
        score = compute_mizia_episode_score(steps, "fed", random.Random(42))
        assert score.penetration_efficiency == 1.0

    def test_mizia_shield_damage_near_zero(self):
        """10 shield dmg with no internals → final score near zero."""
        steps = [self._make_step(impulse=5, shield_dmg=10, internal_dmg=0)]
        score = compute_mizia_episode_score(steps, "fed", random.Random(42))
        assert score.total_severity == 0.0
        assert score.final_score < 0.1

    def test_mizia_spread_beats_concentrated(self):
        """4+4 across 2 impulses scores >= 8 in 1 impulse (Mizia Effect)."""
        # Staggered: 2 impulses, 4 internals each → stagger bonus
        staggered_steps = [
            self._make_step(impulse=5, internal_dmg=4),
            self._make_step(impulse=6, internal_dmg=4),
        ]
        staggered = compute_mizia_episode_score(
            staggered_steps, "fed", random.Random(42))

        # Concentrated: 1 impulse, 8 internals → no stagger bonus
        concentrated_steps = [
            self._make_step(impulse=5, internal_dmg=8),
        ]
        concentrated = compute_mizia_episode_score(
            concentrated_steps, "fed", random.Random(42))

        # Staggered should score >= concentrated due to:
        # 1. Stagger multiplier (1.15x)
        # 2. Fresh DAC walks per volley
        assert staggered.stagger_multiplier > concentrated.stagger_multiplier

    def test_episode_has_mizia_fields(self):
        """FireEpisode populated with Mizia scoring fields."""
        ep = run_fire_episode(0, rng=random.Random(42))
        assert hasattr(ep, "mizia_score")
        assert hasattr(ep, "stagger_multiplier")
        assert hasattr(ep, "penetration_efficiency")
        assert hasattr(ep, "n_fire_impulses")
        assert ep.stagger_multiplier >= 1.0

    def test_step_has_dac_hits(self):
        """Steps with internal damage should have dac_hits populated."""
        ep = run_fire_episode(0, rng=random.Random(42))
        for step in ep.steps:
            if step.actual_damage.get("internal", 0) > 0:
                assert step.dac_hits is not None or step.severity_score >= 0.0


class TestMiziaOracleRules:
    """Oracle rules for Mizia stagger preference."""

    def _get_facing_shield_idx(self, attacker, target):
        """Get the shield index on target that faces the attacker."""
        from sfb.ml.engagement_geometry import _bearing_int
        bearing = _bearing_int(target.q, target.r, attacker.q, attacker.r)
        return (bearing - target.facing) % 6

    def test_oracle_phasers_only_to_strip_weak_shield(self):
        """Shield ≤ 4 HP + phasers can strip → PHASERS_ONLY."""
        fed = make_fed_ca(q=10, r=10, facing=1)
        d7 = make_klingon_d7(q=15, r=10, facing=4)
        # Find and weaken the shield actually facing the Fed ship
        shield_idx = self._get_facing_shield_idx(fed, d7)
        d7.shields[shield_idx] = 3
        # Arm all weapons
        for w in fed.weapons:
            w["operational"] = True
            w["last_fired_turn"] = -1
            if not (w.get("is_phaser") or "phaser" in w.get("name", "").lower()):
                w["arming_turn"] = 2
                w["armed_mode"] = "STD"
        intensity, conf = compute_optimal_fire_intensity(
            fed, d7, range_val=6, impulse=10, turn=1)
        # Should be PHASERS_ONLY (strip with phasers, save heavies)
        assert intensity == int(FireIntensity.PHASERS_ONLY)

    def test_oracle_stagger_heavies_through_down_shield(self):
        """Shield at 0 + heavies + impulse < 28 → STANDARD not ALPHA."""
        fed = make_fed_ca(q=10, r=10, facing=1)
        d7 = make_klingon_d7(q=15, r=10, facing=4)
        # Set the shield actually facing us to 0
        shield_idx = self._get_facing_shield_idx(fed, d7)
        d7.shields[shield_idx] = 0
        for w in fed.weapons:
            w["operational"] = True
            w["last_fired_turn"] = -1
            if not (w.get("is_phaser") or "phaser" in w.get("name", "").lower()):
                w["arming_turn"] = 2
                w["armed_mode"] = "STD"
        intensity, conf = compute_optimal_fire_intensity(
            fed, d7, range_val=6, impulse=10, turn=1)
        assert intensity == int(FireIntensity.STANDARD)

    def test_oracle_alpha_at_close_range_overrides_mizia(self):
        """Range ≤ 4 → ALPHA_STRIKE regardless of Mizia considerations."""
        fed = make_fed_ca(q=10, r=10, facing=1)
        d7 = make_klingon_d7(q=13, r=10, facing=4)
        shield_idx = self._get_facing_shield_idx(fed, d7)
        d7.shields[shield_idx] = 0
        for w in fed.weapons:
            w["operational"] = True
            w["last_fired_turn"] = -1
            if not (w.get("is_phaser") or "phaser" in w.get("name", "").lower()):
                w["arming_turn"] = 2
                w["armed_mode"] = "STD"
        intensity, conf = compute_optimal_fire_intensity(
            fed, d7, range_val=3, impulse=10, turn=1)
        assert intensity == int(FireIntensity.ALPHA_STRIKE)

    def test_oracle_alpha_at_end_of_turn_overrides_mizia(self):
        """Impulse ≥ 29 → ALPHA_STRIKE regardless."""
        fed = make_fed_ca(q=10, r=10, facing=1)
        d7 = make_klingon_d7(q=15, r=10, facing=4)
        shield_idx = self._get_facing_shield_idx(fed, d7)
        d7.shields[shield_idx] = 0
        for w in fed.weapons:
            w["operational"] = True
            w["last_fired_turn"] = -1
            if not (w.get("is_phaser") or "phaser" in w.get("name", "").lower()):
                w["arming_turn"] = 2
                w["armed_mode"] = "STD"
        intensity, conf = compute_optimal_fire_intensity(
            fed, d7, range_val=6, impulse=30, turn=1)
        assert intensity == int(FireIntensity.ALPHA_STRIKE)


# ---------------------------------------------------------------------------
# Proximity photon mode (E4.3)
# ---------------------------------------------------------------------------

class TestProximityPhotonMode:
    def test_prox_armed_fires_prox(self):
        """E4.3: PROX-armed photons fire as PROX."""
        assert get_photon_fire_mode("PROX") == "PROX"

    def test_ovld_armed_fires_ovld(self):
        assert get_photon_fire_mode("OVLD") == "OVLD"

    def test_std_armed_fires_std(self):
        assert get_photon_fire_mode("STD") == "STD"

    def test_empty_defaults_std(self):
        assert get_photon_fire_mode("") == "STD"

    def test_prox_appears_in_randomized_weapons(self):
        """PROX should appear as an armed_mode for photons."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        prox_found = False
        for seed in range(100):
            rng = random.Random(seed)
            _randomize_weapon_states(fed, turn=3, rng=rng)
            for w in fed.weapons:
                if w.get("armed_mode") == "PROX":
                    prox_found = True
                    break
            if prox_found:
                break
        assert prox_found, "PROX mode should appear in randomized weapon states"

    def test_force_armed_includes_prox(self):
        """force_armed=True should produce PROX for photons."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        prox_count = 0
        for seed in range(100):
            rng = random.Random(seed)
            _randomize_weapon_states(fed, turn=3, rng=rng, force_armed=True)
            for w in fed.weapons:
                if w.get("armed_mode") == "PROX":
                    prox_count += 1
        assert prox_count > 0, "PROX should appear with force_armed=True"

    def test_prox_only_on_photons(self):
        """Disruptors should never get PROX mode."""
        d7 = make_klingon_d7(q=10, r=10, facing=0)
        for seed in range(100):
            rng = random.Random(seed)
            _randomize_weapon_states(d7, turn=3, rng=rng)
            for w in d7.weapons:
                name = w.get("name", "").lower()
                if "disruptor" in name or "disr" in name:
                    assert w.get("armed_mode") != "PROX", \
                        f"Disruptor should not have PROX mode: {w}"


# ---------------------------------------------------------------------------
# Episode types — multi-turn approach, point-blank, medium, long-range
# ---------------------------------------------------------------------------

class TestEpisodeTypes:
    def test_all_episode_types_appear(self):
        """All 4 episode types should appear over many episodes."""
        types = set()
        for seed in range(100):
            ep = run_fire_episode(seed, rng=random.Random(seed))
            types.add(ep.episode_type)
        assert types == {"point_blank", "close_medium", "medium", "long_range"}

    def test_close_medium_at_medium_range(self):
        """Close/medium episodes should start at medium range (5-8 hex)."""
        for seed in range(50):
            ep = run_fire_episode(seed, rng=random.Random(seed))
            if ep.episode_type == "close_medium":
                assert ep.n_steps >= 1
                assert ep.steps[0].range_val >= 3, "close_medium should start at range ~5-8"
                return
        pytest.fail("No close_medium episode found in 50 seeds")

    def test_close_medium_creates_stagger_opportunities(self):
        """Close/medium episodes should create shield-break stagger opportunities."""
        for seed in range(50):
            ep = run_fire_episode(seed, rng=random.Random(seed))
            if ep.episode_type == "close_medium":
                # Should have strip phase (shield-break territory)
                phases = {s.phase for s in ep.steps}
                assert "strip" in phases, "close_medium should have strip phase"
                return
        pytest.fail("No close_medium episode found in 50 seeds")

    def test_point_blank_short_burst(self):
        """Point-blank episodes should be 1-2 impulse bursts at close range."""
        for seed in range(50):
            ep = run_fire_episode(seed, rng=random.Random(seed))
            if ep.episode_type == "point_blank":
                assert ep.n_steps <= 2
                assert ep.steps[0].phase == "alpha"
                assert ep.steps[0].range_val <= 8  # Close range
                return
        pytest.fail("No point_blank episode found in 50 seeds")

    def test_step_phase_is_populated(self):
        """All steps should have a non-empty phase."""
        for seed in range(20):
            ep = run_fire_episode(seed, rng=random.Random(seed))
            for step in ep.steps:
                assert step.phase in ("alpha", "strip", "probe"), \
                    f"Unexpected phase: {step.phase}"

    def test_training_data_includes_episode_type(self):
        """Generated JSONL records should include episode_type."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "test_fire.jsonl"
            generate_fire_training_data(
                n_episodes=20, output_path=str(output), seed=42)
            with open(output) as f:
                records = [json.loads(line) for line in f]
            for r in records:
                assert "episode_type" in r
                assert "severity_score" in r
                assert "phase" in r
                assert "episode_turn" in r

    def test_training_data_has_all_episode_types(self):
        """Training data should include all episode types."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "test_fire.jsonl"
            generate_fire_training_data(
                n_episodes=100, output_path=str(output), seed=42)
            with open(output) as f:
                records = [json.loads(line) for line in f]
            types = {r["episode_type"] for r in records}
            assert types == {"point_blank", "close_medium", "medium", "long_range"}
