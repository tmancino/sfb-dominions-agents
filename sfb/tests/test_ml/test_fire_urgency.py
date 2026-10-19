"""Tests for fire urgency gradient system (Phase 3).

Covers compute_fire_urgency(), urgency_to_fire_mode(), FireTrainingStep
urgency fields, and obs vector trajectory/urgency dimensions.
"""
from __future__ import annotations

import numpy as np
import pytest
from sfb.ml.engagement_geometry import compute_engagement_vec
from sfb.ml.engagement_solver import (
    ShipState,
    make_fed_ca,
    make_klingon_d7,
)
from sfb.ml.fire_templates import FireIntensity
from sfb.ml.fire_trainer import (
    FireTrainingStep,
    _build_obs_vector,
    _ship_to_snapshot,
    compute_fire_urgency,
    compute_optimal_fire_intensity,
    urgency_to_fire_mode,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ships(range_val: int = 5):
    """Create Fed CA and Klingon D7 at specified range, facing each other."""
    own = make_fed_ca(q=10, r=10, facing=0)
    enemy = make_klingon_d7(q=10 + range_val, r=10, facing=3)
    return own, enemy


def _engagement_vec(own: ShipState, enemy: ShipState,
                    turn: int = 1, impulse: int = 1) -> np.ndarray:
    """Build engagement vector from ShipState pair."""
    own_snap = _ship_to_snapshot(own, "own")
    enemy_snap = _ship_to_snapshot(enemy, "enemy")
    return compute_engagement_vec(own_snap, enemy_snap, turn, impulse)


# ---------------------------------------------------------------------------
# 1. test_urgency_monotonicity_impulse
# ---------------------------------------------------------------------------

def test_urgency_monotonicity_impulse():
    """Increasing impulse → time pressure T increases → urgency generally increases."""
    own, enemy = _make_ships(range_val=5)

    u5, c5 = compute_fire_urgency(own, enemy, range_val=5, impulse=5)
    u25, c25 = compute_fire_urgency(own, enemy, range_val=5, impulse=25)
    u31, c31 = compute_fire_urgency(own, enemy, range_val=5, impulse=31)

    # T component should strictly increase with impulse
    assert c5["T"] < c25["T"] < c31["T"], (
        f"T should increase with impulse: T@5={c5['T']}, T@25={c25['T']}, T@31={c31['T']}"
    )
    # Overall urgency should generally increase (T has 0.30 weight)
    assert u5 < u31, f"Urgency at impulse 5 ({u5}) should be less than at impulse 31 ({u31})"


# ---------------------------------------------------------------------------
# 2. test_urgency_range_peak
# ---------------------------------------------------------------------------

def test_urgency_range_peak():
    """Urgency R component should be highest at optimal range (Gaussian peak)."""
    own = make_fed_ca(q=10, r=10, facing=0)

    # Get the optimal range by computing urgency at a reference point
    enemy_ref = make_klingon_d7(q=15, r=10, facing=3)
    _, c_ref = compute_fire_urgency(own, enemy_ref, range_val=5, impulse=16)

    # The R component uses a Gaussian centered on optimal_range.
    # Test at range 3 (close), range 5 (likely near optimal), range 20 (far).
    enemy_3 = make_klingon_d7(q=13, r=10, facing=3)
    enemy_20 = make_klingon_d7(q=30, r=10, facing=3)

    _, c3 = compute_fire_urgency(own, enemy_3, range_val=3, impulse=16)
    _, c5 = compute_fire_urgency(own, enemy_ref, range_val=5, impulse=16)
    _, c20 = compute_fire_urgency(own, enemy_20, range_val=20, impulse=16)

    # R at far range should be lower than R at close/optimal range
    assert c20["R"] < c5["R"], (
        f"R at range 20 ({c20['R']}) should be less than R at range 5 ({c5['R']})"
    )
    # R at range 20 should be notably lower than near-optimal
    assert c20["R"] < 0.5, f"R at range 20 should be well below peak: {c20['R']}"


# ---------------------------------------------------------------------------
# 3. test_urgency_shield_spike
# ---------------------------------------------------------------------------

def test_urgency_shield_spike():
    """Dropped enemy shield → S component = 1.0 (max vulnerability)."""
    own = make_fed_ca(q=10, r=10, facing=0)

    # Enemy with full shields
    enemy_full = make_klingon_d7(q=15, r=10, facing=3)
    _, c_full = compute_fire_urgency(own, enemy_full, range_val=5, impulse=16)

    # Enemy with shield 3 dropped (the one facing us when enemy faces=3, we're behind)
    # When own is at q=10 facing=0 and enemy at q=15 facing=3, the bearing from
    # enemy to own determines which shield we face. Drop all shields for certainty.
    enemy_dropped = make_klingon_d7(q=15, r=10, facing=3,
                                     shields_dropped={0, 1, 2, 3, 4, 5})
    _, c_dropped = compute_fire_urgency(own, enemy_dropped, range_val=5, impulse=16)

    assert c_dropped["S"] == 1.0, f"S should be 1.0 when shield is dropped: {c_dropped['S']}"
    assert c_dropped["S"] > c_full["S"], (
        f"S with dropped shield ({c_dropped['S']}) should exceed full shields ({c_full['S']})"
    )


# ---------------------------------------------------------------------------
# 4. test_urgency_trajectory_hold
# ---------------------------------------------------------------------------

def test_urgency_trajectory_hold():
    """Trajectory predicting closer approach in future → A=-0.3 (suppress urgency)."""
    own, enemy = _make_ships(range_val=12)

    traj = {
        "closest_range": 3,
        "closest_impulse": 18,  # 18 - 10 = 8 impulses away (>4)
        "pulling_away": False,
        "confidence": 0.8,
    }
    urgency, components = compute_fire_urgency(
        own, enemy, range_val=12, impulse=10, trajectory_prediction=traj
    )

    assert components["A"] == -0.3, (
        f"A should be -0.3 when better position coming: {components['A']}"
    )
    assert components["predicted_closest_range"] == 3.0
    assert components["predicted_closest_impulse"] == 18


# ---------------------------------------------------------------------------
# 5. test_urgency_trajectory_fire_now
# ---------------------------------------------------------------------------

def test_urgency_trajectory_fire_now():
    """Trajectory predicting pulling_away → A=+0.2 (fire now or miss)."""
    own, enemy = _make_ships(range_val=8)

    traj = {
        "closest_range": 8,
        "closest_impulse": 16,
        "pulling_away": True,
        "confidence": 0.7,
    }
    urgency, components = compute_fire_urgency(
        own, enemy, range_val=8, impulse=16, trajectory_prediction=traj
    )

    assert components["A"] == 0.2, (
        f"A should be +0.2 when target pulling away: {components['A']}"
    )


# ---------------------------------------------------------------------------
# 6. test_urgency_no_trajectory_neutral
# ---------------------------------------------------------------------------

def test_urgency_no_trajectory_neutral():
    """No trajectory_prediction → A=0.0 (neutral fallback)."""
    own, enemy = _make_ships(range_val=5)

    urgency, components = compute_fire_urgency(
        own, enemy, range_val=5, impulse=16, trajectory_prediction=None
    )

    assert components["A"] == 0.0, f"A should be 0.0 without trajectory: {components['A']}"


# ---------------------------------------------------------------------------
# 7. test_urgency_range_0_to_1
# ---------------------------------------------------------------------------

def test_urgency_range_0_to_1():
    """Urgency is always clamped to [0.0, 1.0] regardless of component values."""
    own, enemy = _make_ships(range_val=5)

    # Test with various configurations to cover extreme ranges
    for impulse in [1, 16, 32]:
        for range_val in [1, 5, 10, 25]:
            enemy_r = make_klingon_d7(q=10 + range_val, r=10, facing=3)
            urgency, _ = compute_fire_urgency(
                own, enemy_r, range_val=range_val, impulse=impulse
            )
            assert 0.0 <= urgency <= 1.0, (
                f"Urgency {urgency} out of [0,1] at impulse={impulse}, range={range_val}"
            )

    # Test with strong positive trajectory modifier (+0.2)
    traj_fire = {"pulling_away": True, "confidence": 1.0,
                 "closest_range": 5, "closest_impulse": 16}
    urgency, _ = compute_fire_urgency(
        own, enemy, range_val=5, impulse=31, trajectory_prediction=traj_fire
    )
    assert 0.0 <= urgency <= 1.0, f"Urgency {urgency} out of [0,1] with positive A"

    # Test with strong negative trajectory modifier (-0.3)
    traj_hold = {"pulling_away": False, "confidence": 1.0,
                 "closest_range": 2, "closest_impulse": 20}
    urgency, _ = compute_fire_urgency(
        own, enemy, range_val=15, impulse=1, trajectory_prediction=traj_hold
    )
    assert 0.0 <= urgency <= 1.0, f"Urgency {urgency} out of [0,1] with negative A"


# ---------------------------------------------------------------------------
# 8. test_urgency_components_returned
# ---------------------------------------------------------------------------

def test_urgency_components_returned():
    """Components dict has required keys T, R, S, W, A."""
    own, enemy = _make_ships(range_val=5)
    urgency, components = compute_fire_urgency(own, enemy, range_val=5, impulse=16)

    for key in ["T", "R", "S", "W", "A"]:
        assert key in components, f"Missing component key: {key}"
        assert isinstance(components[key], float), (
            f"Component {key} should be float, got {type(components[key])}"
        )

    # Also check trajectory metadata keys
    assert "predicted_closest_range" in components
    assert "predicted_closest_impulse" in components
    assert "trajectory_confidence" in components


# ---------------------------------------------------------------------------
# 9. test_urgency_to_fire_mode_thresholds
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("urgency,expected_mode", [
    (0.0, int(FireIntensity.HOLD_ALL)),
    (0.10, int(FireIntensity.HOLD_ALL)),
    (0.14, int(FireIntensity.HOLD_ALL)),
    (0.15, int(FireIntensity.PHASERS_ONLY)),
    (0.25, int(FireIntensity.PHASERS_ONLY)),
    (0.34, int(FireIntensity.PHASERS_ONLY)),
    (0.35, int(FireIntensity.STANDARD)),
    (0.50, int(FireIntensity.STANDARD)),
    (0.64, int(FireIntensity.STANDARD)),
    (0.65, int(FireIntensity.ALPHA_STRIKE)),
    (0.80, int(FireIntensity.ALPHA_STRIKE)),
    (1.0, int(FireIntensity.ALPHA_STRIKE)),
])
def test_urgency_to_fire_mode_thresholds(urgency, expected_mode):
    """Urgency thresholds map to correct discrete fire modes."""
    result = urgency_to_fire_mode(urgency)
    assert result == expected_mode, (
        f"urgency={urgency} → expected mode {expected_mode}, got {result}"
    )


# ---------------------------------------------------------------------------
# 10. test_urgency_to_fire_mode_point_defense
# ---------------------------------------------------------------------------

def test_urgency_to_fire_mode_point_defense():
    """Incoming seekers at close range → POINT_DEFENSE regardless of urgency."""
    for urgency in [0.0, 0.1, 0.3, 0.5, 0.8, 1.0]:
        result = urgency_to_fire_mode(urgency, incoming_seekers=2, seeker_range=3)
        assert result == int(FireIntensity.POINT_DEFENSE), (
            f"urgency={urgency} with incoming seekers should be POINT_DEFENSE, got {result}"
        )

    # Seekers beyond range 4 should NOT trigger point defense
    result_far = urgency_to_fire_mode(0.1, incoming_seekers=2, seeker_range=10)
    assert result_far != int(FireIntensity.POINT_DEFENSE), (
        "Seekers at range 10 should not trigger POINT_DEFENSE"
    )

    # No seekers should NOT trigger point defense
    result_none = urgency_to_fire_mode(0.5, incoming_seekers=0, seeker_range=2)
    assert result_none != int(FireIntensity.POINT_DEFENSE), (
        "No incoming seekers should not trigger POINT_DEFENSE"
    )


# ---------------------------------------------------------------------------
# 11. test_urgency_backward_compat
# ---------------------------------------------------------------------------

def test_urgency_backward_compat():
    """Both compute_fire_urgency and compute_optimal_fire_intensity accept same inputs."""
    own, enemy = _make_ships(range_val=5)

    urgency, components = compute_fire_urgency(
        own, enemy, range_val=5, impulse=16, turn=1,
        incoming_seekers=0, seeker_range=999,
    )
    intensity, confidence = compute_optimal_fire_intensity(
        own, enemy, range_val=5, impulse=16, turn=1,
        incoming_seekers=0, seeker_range=999,
    )

    # Both should return valid results (they don't need to agree)
    assert 0.0 <= urgency <= 1.0
    assert isinstance(components, dict)
    assert intensity in range(5)  # 0-4
    assert 0.0 <= confidence <= 1.0


# ---------------------------------------------------------------------------
# 12. test_fire_training_step_urgency_fields
# ---------------------------------------------------------------------------

def test_fire_training_step_urgency_fields():
    """FireTrainingStep has urgency fields with correct defaults."""
    step = FireTrainingStep(
        obs=[0.0] * 164,
        optimal_intensity=2,
        actual_damage={"shield": 10.0, "internal": 0.0},
        shield_hp_before=24.0,
        range_val=5,
        impulse=16,
        weapons_available=6,
        fire_urgency=0.0,
        weapon_cycle_advantage=0.0,
        range_to_optimal=0.0,
        oracle_confidence=0.7,
        is_wild_weasel=False,
    )

    # Default urgency fields
    assert step.urgency == 0.0
    assert step.urgency_components is None
    assert step.predicted_range_closest == 0.0
    assert step.predicted_impulse_closest == 0

    # Now create with urgency fields populated
    step_with_urgency = FireTrainingStep(
        obs=[0.0] * 164,
        optimal_intensity=3,
        actual_damage={"shield": 5.0, "internal": 12.0},
        shield_hp_before=5.0,
        range_val=3,
        impulse=28,
        weapons_available=8,
        fire_urgency=0.85,
        weapon_cycle_advantage=1.2,
        range_to_optimal=0.5,
        oracle_confidence=0.9,
        is_wild_weasel=False,
        urgency=0.82,
        urgency_components={"T": 0.85, "R": 0.9, "S": 1.0, "W": 0.6, "A": 0.2},
        predicted_range_closest=2.0,
        predicted_impulse_closest=30,
    )
    assert step_with_urgency.urgency == 0.82
    assert step_with_urgency.urgency_components["T"] == 0.85
    assert step_with_urgency.predicted_range_closest == 2.0
    assert step_with_urgency.predicted_impulse_closest == 30


# ---------------------------------------------------------------------------
# 13. test_obs_vector_urgency_dims
# ---------------------------------------------------------------------------

def test_obs_vector_urgency_dims():
    """obs[66] = urgency, obs[67:71] = T, R, S, W components."""
    own, enemy = _make_ships(range_val=5)
    eng_vec = _engagement_vec(own, enemy)

    urgency = 0.75
    components = {"T": 0.8, "R": 0.9, "S": 0.5, "W": 0.6, "A": 0.1}

    obs = _build_obs_vector(
        eng_vec, own, enemy,
        range_val=5, impulse=16, turn=1,
        incoming_seekers=0, seeker_range=999,
        urgency=urgency,
        urgency_components=components,
    )

    from sfb.agents.tiberius.fire_trainer import _OBS_DIM
    assert len(obs) == _OBS_DIM
    assert obs[66] == pytest.approx(0.75), f"obs[66] should be urgency: {obs[66]}"
    assert obs[67] == pytest.approx(0.8), f"obs[67] should be T: {obs[67]}"
    assert obs[68] == pytest.approx(0.9), f"obs[68] should be R: {obs[68]}"
    assert obs[69] == pytest.approx(0.5), f"obs[69] should be S: {obs[69]}"
    assert obs[70] == pytest.approx(0.6), f"obs[70] should be W: {obs[70]}"


# ---------------------------------------------------------------------------
# 14. test_obs_vector_trajectory_dims
# ---------------------------------------------------------------------------

def test_obs_vector_trajectory_dims():
    """obs[51:66] populated from trajectory_prediction dict."""
    own, enemy = _make_ships(range_val=8)
    eng_vec = _engagement_vec(own, enemy)

    traj = {
        "predicted_ranges": [7.0, 5.0, 4.0, 6.0],
        "predicted_facings": [3, 2, 1, 0],
        "closest_range": 4.0,
        "closest_impulse": 20,
        "confidence": 0.85,
    }

    obs = _build_obs_vector(
        eng_vec, own, enemy,
        range_val=8, impulse=12, turn=1,
        incoming_seekers=0, seeker_range=999,
        trajectory_prediction=traj,
    )

    # [51:55] predicted ranges / 30.0
    assert obs[51] == pytest.approx(7.0 / 30.0)
    assert obs[52] == pytest.approx(5.0 / 30.0)
    assert obs[53] == pytest.approx(4.0 / 30.0)
    assert obs[54] == pytest.approx(6.0 / 30.0)

    # [55:59] delta range (predicted - current) / 15.0
    assert obs[55] == pytest.approx((7.0 - 8) / 15.0)
    assert obs[56] == pytest.approx((5.0 - 8) / 15.0)
    assert obs[57] == pytest.approx((4.0 - 8) / 15.0)
    assert obs[58] == pytest.approx((6.0 - 8) / 15.0)

    # [59:63] predicted enemy facings / 5.0
    assert obs[59] == pytest.approx(3 / 5.0)
    assert obs[60] == pytest.approx(2 / 5.0)
    assert obs[61] == pytest.approx(1 / 5.0)
    assert obs[62] == pytest.approx(0 / 5.0)

    # [63] closest approach range / 30.0
    assert obs[63] == pytest.approx(4.0 / 30.0)
    # [64] closest approach impulse / 32.0
    assert obs[64] == pytest.approx(20 / 32.0)
    # [65] trajectory confidence
    assert obs[65] == pytest.approx(0.85)


# ---------------------------------------------------------------------------
# 15. test_obs_vector_backward_compat
# ---------------------------------------------------------------------------

def test_obs_vector_backward_compat():
    """Without urgency/trajectory params, dims 51-70 are all 0.0."""
    own, enemy = _make_ships(range_val=5)
    eng_vec = _engagement_vec(own, enemy)

    obs = _build_obs_vector(
        eng_vec, own, enemy,
        range_val=5, impulse=16, turn=1,
        incoming_seekers=0, seeker_range=999,
        # No trajectory_prediction, no urgency, no urgency_components
    )

    from sfb.agents.tiberius.fire_trainer import _OBS_DIM
    assert len(obs) == _OBS_DIM
    for i in range(51, 71):
        assert obs[i] == 0.0, f"obs[{i}] should be 0.0 without urgency/trajectory, got {obs[i]}"
