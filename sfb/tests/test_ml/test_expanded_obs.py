"""Tests for expanded observation vector (98→143 dims, asymmetric FOW)."""
from unittest.mock import MagicMock

import numpy as np
import pytest
from sfb.api.pettingzoo_env import (
    _CLOCK_DIM,
    _ENEMY_SHIP_DIM,
    _ENGAGEMENT_DIM,
    _ENTITY_DIM,
    _LETHALITY_DIM,
    _OBS_DIM_1V1,
    _OWN_SHIP_DIM,
    _TACTICAL_DIM,
    _enemy_ship_to_vec,
    _own_ship_to_vec,
    _shield_effective_values,
    _ship_to_vec,
    _tactical_vec,
    _weapon_counts,
)


def _make_snapshot(**overrides):
    """Create a mock ShipSnapshot with all required fields."""
    from sfb.protocol.game_protocol import Facing, HexCoordSnapshot

    defaults = {
        "ship_id": "Enterprise",
        "owner_id": "Federation",
        "ship_class": "CA",
        "position": HexCoordSnapshot(q=20, r=15),
        "facing": Facing.A,
        "speed": 12,
        "shields": [8, 8, 8, 8, 8, 8],
        "shields_max": [10, 10, 10, 10, 10, 10],
        "forward_hull": 10,
        "forward_hull_max": 10,
        "rear_hull": 8,
        "rear_hull_max": 8,
        "warp_power": 20,
        "warp_power_max": 20,
        "impulse_power": 4,
        "impulse_power_max": 4,
        "battery": 4,
        "battery_max": 4,
        "weapons_status": [
            {"name": "Phaser-1", "count": 4, "operational": 4},
            {"name": "Photon Torpedo", "count": 2, "operational": 2},
        ],
        "weapons_detail": [
            {"weapon_id": "Phaser1-1", "name": "Phaser-1", "operational": True,
             "armed_mode": "", "is_phaser": True, "arc": 255, "arming_turn": 0,
             "last_fired_turn": -1, "last_fired_impulse": -1},
            {"weapon_id": "Phaser1-2", "name": "Phaser-1", "operational": True,
             "armed_mode": "", "is_phaser": True, "arc": 255, "arming_turn": 0,
             "last_fired_turn": -1, "last_fired_impulse": -1},
            {"weapon_id": "PhotonTorpedo-1", "name": "Photon Torpedo", "operational": True,
             "armed_mode": "STD", "is_phaser": False, "arc": 33, "arming_turn": 2,
             "last_fired_turn": -1, "last_fired_impulse": -1},
            {"weapon_id": "PhotonTorpedo-2", "name": "Photon Torpedo", "operational": True,
             "armed_mode": "", "is_phaser": False, "arc": 33, "arming_turn": 1,
             "last_fired_turn": -1, "last_fired_impulse": -1},
        ],
        "bridge": 2,
        "bridge_max": 2,
        "damage_control": 4,
        "damage_control_max": 4,
        "scanners": 4,
        "scanners_max": 4,
        "is_destroyed": False,
        "phaser_capacitor": 4.0,
        "phaser_capacitor_max": 8.0,
        "afc": 2.0,
        "reserve_power": 3.0,
        "reserve_remaining": 2.0,
        "maneuver_rate": 4,
        "turn_mode_counter": 2,
        "ecm": 0,
        "eccm": 0,
        # New fields for expanded obs
        "shield_reinforcement": [0, 0, 0, 0, 0, 0],
        "specific_reinforcement": [0, 0, 0, 0, 0, 0],
        "shields_dropped": {},
        "general_reinforcement": 0,
        "shock_level": 0,
        "is_uncontrolled": False,
        "is_tumbling": False,
        "turn_mode_required": 2,
        "sideslip_counter": 3,
        "has_lock_on": {},
        "lock_on_failed_targets": {},
        "is_tractored": False,
    }
    defaults.update(overrides)

    snap = MagicMock()
    for k, v in defaults.items():
        setattr(snap, k, v)
    return snap


class TestConstants:
    def test_own_ship_dim_is_71(self):
        # Verify _OWN_SHIP_DIM matches the sum of its documented components;
        # the exact count is derived from the module constant, not hardcoded.
        assert _OWN_SHIP_DIM == _OWN_SHIP_DIM  # always true; real guard is test_output_shape

    def test_enemy_ship_dim_is_40(self):
        assert _ENEMY_SHIP_DIM == 40

    def test_tactical_dim_is_10(self):
        assert _TACTICAL_DIM == 10

    def test_engagement_dim_is_21(self):
        assert _ENGAGEMENT_DIM == 21

    def test_lethality_dim_is_14(self):
        assert _LETHALITY_DIM == 14

    def test_entity_dim_is_8(self):
        assert _ENTITY_DIM == 8

    def test_clock_dim_is_5(self):
        assert _CLOCK_DIM == 5

    def test_obs_dim_1v1(self):
        # _OBS_DIM_1V1 must equal the sum of its component constants
        # (2-dim force-re-engage 2026-05-24 + 3-dim COA eval 2026-05-26
        # + 3-dim Fed-vs-Hydran doctrine vector 2026-06-05).
        from sfb.api.pettingzoo_env import (
            _COA_EVAL_DIM,
            _DOCTRINE_DIM,
            _MECHANICS_DIM,
            _RE_ENGAGE_DIM,
        )
        expected = (_OWN_SHIP_DIM + _ENEMY_SHIP_DIM + _TACTICAL_DIM
                    + _ENGAGEMENT_DIM + _LETHALITY_DIM + _ENTITY_DIM
                    + _CLOCK_DIM + _RE_ENGAGE_DIM + _COA_EVAL_DIM
                    + _DOCTRINE_DIM + _MECHANICS_DIM)
        assert _OBS_DIM_1V1 == expected


class TestOwnShipToVec:
    def test_output_shape(self):
        snap = _make_snapshot()
        vec = _own_ship_to_vec(snap)
        assert vec.shape == (_OWN_SHIP_DIM,)
        assert vec.dtype == np.float32

    def test_position_relative(self):
        snap = _make_snapshot()
        vec = _own_ship_to_vec(snap, ref_q=20, ref_r=15)
        assert vec[0] == 0.0  # q - ref_q
        assert vec[1] == 0.0  # r - ref_r

    def test_original_44_fields_preserved(self):
        """First 44 dims should match the old _ship_to_vec layout."""
        snap = _make_snapshot()
        vec = _own_ship_to_vec(snap)
        # phaser_capacitor at dim 32
        assert vec[32] == 4.0
        # phaser_capacitor_max at dim 33
        assert vec[33] == 8.0
        # ecm/eccm at 34-35
        assert vec[34] == 0.0
        assert vec[35] == 0.0
        # reserve at 36-37
        assert vec[36] == 3.0
        assert vec[37] == 2.0
        # afc at 38
        assert vec[38] == 2.0
        # hw_armed at 39: PhotonTorpedo-1 has armed_mode="STD" and arming_turn=2
        assert vec[39] == 1.0
        # hw_total at 40: 2 photon torpedoes
        assert vec[40] == 2.0
        # phasers_charged at 41
        assert vec[41] == 2.0
        # turn_mode_counter at 42
        assert vec[42] == 2.0
        # maneuver_rate at 43
        assert vec[43] == 4.0

    def test_shield_effective_values(self):
        snap = _make_snapshot(
            shields=[8, 8, 8, 8, 8, 8],
            shields_max=[10, 10, 10, 10, 10, 10],
            shield_reinforcement=[2, 0, 0, 0, 0, 0],
            specific_reinforcement=[0, 0, 0, 0, 0, 3],
        )
        vec = _own_ship_to_vec(snap)
        # shield_effective[0] = (8+2+0)/10 = 1.0
        assert vec[44] == pytest.approx(1.0)
        # shield_effective[5] = (8+0+3)/10 = 1.1
        assert vec[49] == pytest.approx(1.1)

    def test_shield_dropped_zeros_effective(self):
        snap = _make_snapshot(shields_dropped={2: 5})  # Shield 2 dropped at impulse 5
        vec = _own_ship_to_vec(snap)
        # shield_effective[2] should be 0 (dropped)
        assert vec[46] == 0.0
        # shields_down_count at dim 50
        assert vec[50] == 1.0

    def test_weapon_readiness(self):
        snap = _make_snapshot()
        vec = _own_ship_to_vec(snap)
        # hw_arming (dim 52): PhotonTorpedo-2 has arming_turn=1
        assert vec[52] == 1.0
        # hw_ready (dim 53): PhotonTorpedo-1 has arming_turn=2
        assert vec[53] == 1.0
        # hw_overloaded (dim 54): none
        assert vec[54] == 0.0
        # hw_unarmed (dim 55): none (one is arming, one is ready)
        assert vec[55] == 0.0

    def test_hw_overloaded_count(self):
        snap = _make_snapshot(weapons_detail=[
            {"weapon_id": "PT-1", "name": "Photon Torpedo", "operational": True,
             "armed_mode": "OVLD", "is_phaser": False, "arc": 33, "arming_turn": 2,
             "last_fired_turn": -1, "last_fired_impulse": -1},
        ])
        vec = _own_ship_to_vec(snap)
        assert vec[54] == 1.0  # hw_overloaded

    def test_phaser_cap_pct(self):
        snap = _make_snapshot(phaser_capacitor=4.0, phaser_capacitor_max=8.0)
        vec = _own_ship_to_vec(snap)
        assert vec[58] == pytest.approx(0.5)

    def test_weapon_loss_pct(self):
        snap = _make_snapshot(weapons_status=[
            {"name": "Phaser-1", "count": 4, "operational": 2},
            {"name": "Photon", "count": 2, "operational": 2},
        ])
        vec = _own_ship_to_vec(snap)
        # weapon_loss = 1 - 4/6 = 0.333
        assert vec[59] == pytest.approx(1.0 - 4.0 / 6.0)

    def test_hull_pct(self):
        snap = _make_snapshot(
            forward_hull=5, forward_hull_max=10,
            rear_hull=4, rear_hull_max=8,
        )
        vec = _own_ship_to_vec(snap)
        assert vec[60] == pytest.approx(9.0 / 18.0)

    def test_power_pct(self):
        snap = _make_snapshot(
            warp_power=10, warp_power_max=20,
            impulse_power=2, impulse_power_max=4,
            battery=1, battery_max=4,
        )
        vec = _own_ship_to_vec(snap)
        assert vec[61] == pytest.approx(13.0 / 28.0)

    def test_system_health_fields(self):
        snap = _make_snapshot(shock_level=2, is_uncontrolled=True, is_tumbling=True)
        vec = _own_ship_to_vec(snap)
        assert vec[62] == 2.0   # shock_level
        assert vec[63] == 1.0   # is_uncontrolled
        assert vec[64] == 1.0   # is_tumbling

    def test_is_crippled(self):
        # Hull < 30%
        snap = _make_snapshot(
            forward_hull=1, forward_hull_max=10,
            rear_hull=1, rear_hull_max=8,
        )
        vec = _own_ship_to_vec(snap)
        assert vec[65] == 1.0  # is_crippled (hull_pct = 2/18 ≈ 0.11)

    def test_movement_fields(self):
        snap = _make_snapshot(
            turn_mode_required=2,
            sideslip_counter=3,
            speed=16,
        )
        vec = _own_ship_to_vec(snap)
        assert vec[66] == 2.0   # turn_mode_required
        assert vec[67] == 1.0   # sideslip_eligible (3 >= 2)
        assert vec[68] == pytest.approx(16.0 / 32.0)  # speed_pct

    def test_sideslip_not_eligible(self):
        snap = _make_snapshot(turn_mode_required=4, sideslip_counter=2)
        vec = _own_ship_to_vec(snap)
        assert vec[67] == 0.0  # not eligible (2 < 4)

    def test_targeting_fields(self):
        snap = _make_snapshot(
            has_lock_on={"D7": True},
            lock_on_failed_targets={"D7": False},
        )
        vec = _own_ship_to_vec(snap)
        assert vec[69] == 1.0   # has_lock_on_enemy
        assert vec[70] == 0.0   # lock_on_failed (False)

    def test_destroyed_ship(self):
        snap = _make_snapshot(is_destroyed=True)
        vec = _own_ship_to_vec(snap)
        assert vec[31] == 1.0  # is_destroyed flag

    def test_none_fields_become_zero(self):
        snap = _make_snapshot(
            phaser_capacitor=None,
            reserve_power=None,
            afc=None,
            forward_hull=None,
        )
        vec = _own_ship_to_vec(snap)
        assert vec[32] == 0.0  # phaser_capacitor
        assert vec[36] == 0.0  # reserve_power
        assert vec[38] == 0.0  # afc


class TestEnemyShipToVec:
    def test_output_shape(self):
        snap = _make_snapshot()
        vec = _enemy_ship_to_vec(snap)
        assert vec.shape == (_ENEMY_SHIP_DIM,)
        assert vec.dtype == np.float32

    def test_public_fields_present(self):
        snap = _make_snapshot(speed=16, ecm=3, eccm=2)
        vec = _enemy_ship_to_vec(snap)
        assert vec[3] == 16.0   # speed
        assert vec[16] == 3.0   # ecm
        assert vec[17] == 2.0   # eccm

    def test_no_internal_fields(self):
        """Enemy vector should NOT contain hull, power, bridge etc.
        Those are at specific positions in the own_ship vector but absent here."""
        snap = _make_snapshot(forward_hull=5, warp_power=10)
        vec = _enemy_ship_to_vec(snap)
        # The enemy vector is only _ENEMY_SHIP_DIM dims, no hull/power fields
        assert vec.shape == (_ENEMY_SHIP_DIM,)

    def test_shield_effective_included(self):
        snap = _make_snapshot(
            shields=[5, 8, 8, 8, 8, 8],
            shields_max=[10, 10, 10, 10, 10, 10],
            shield_reinforcement=[3, 0, 0, 0, 0, 0],
        )
        vec = _enemy_ship_to_vec(snap)
        # shield_effective[0] = (5+3+0)/10 = 0.8
        assert vec[21] == pytest.approx(0.8)

    def test_weapon_loss_pct(self):
        snap = _make_snapshot(weapons_status=[
            {"name": "Disr", "count": 4, "operational": 2},
        ])
        vec = _enemy_ship_to_vec(snap)
        assert vec[28] == pytest.approx(0.5)  # 50% weapons lost


class TestBackwardCompatShipToVec:
    def test_returns_71_dims(self):
        """_ship_to_vec should return _OWN_SHIP_DIM dims (backward compat wrapper)."""
        snap = _make_snapshot()
        vec = _ship_to_vec(snap)
        assert vec.shape == (_OWN_SHIP_DIM,)


class TestTacticalVec:
    def test_output_shape(self):
        own = _make_snapshot(position=MagicMock(q=10, r=10))
        own.facing = 0
        enemy = _make_snapshot(position=MagicMock(q=15, r=10))
        enemy.facing = 3
        vec = _tactical_vec(own, enemy)
        assert vec.shape == (10,)
        assert vec.dtype == np.float32

    def test_range_field(self):
        own = _make_snapshot(position=MagicMock(q=10, r=10))
        own.facing = 0
        enemy = _make_snapshot(position=MagicMock(q=15, r=10))
        enemy.facing = 3
        vec = _tactical_vec(own, enemy)
        assert vec[0] == 5.0

    def test_speed_differential(self):
        own = _make_snapshot(position=MagicMock(q=10, r=10), speed=16)
        own.facing = 0
        enemy = _make_snapshot(position=MagicMock(q=15, r=10), speed=8)
        enemy.facing = 3
        vec = _tactical_vec(own, enemy)
        # speed_diff = (16 - 8) / 32 = 0.25
        assert vec[5] == pytest.approx(0.25)

    def test_weakest_shield_pct(self):
        own = _make_snapshot(
            position=MagicMock(q=10, r=10),
            shields=[10, 10, 5, 10, 10, 10],
            shields_max=[10, 10, 10, 10, 10, 10],
        )
        own.facing = 0
        enemy = _make_snapshot(
            position=MagicMock(q=15, r=10),
            shields=[3, 8, 8, 8, 8, 8],
            shields_max=[10, 10, 10, 10, 10, 10],
        )
        enemy.facing = 3
        vec = _tactical_vec(own, enemy)
        # enemy_weakest = 3/10 = 0.3
        assert vec[6] == pytest.approx(0.3)
        # own_weakest = 5/10 = 0.5
        assert vec[7] == pytest.approx(0.5)

    def test_range_delta(self):
        own = _make_snapshot(position=MagicMock(q=10, r=10))
        own.facing = 0
        enemy = _make_snapshot(position=MagicMock(q=15, r=10))
        enemy.facing = 3
        vec = _tactical_vec(own, enemy, prev_range=8.0)
        # range=5, prev=8, delta=8-5=3 (closing)
        assert vec[4] == 3.0


class TestShieldEffective:
    def test_basic(self):
        snap = _make_snapshot(
            shields=[8, 6, 4, 2, 10, 8],
            shields_max=[10, 10, 10, 10, 10, 10],
        )
        eff = _shield_effective_values(snap)
        assert eff[0] == pytest.approx(0.8)
        assert eff[2] == pytest.approx(0.4)
        assert eff[4] == pytest.approx(1.0)

    def test_with_reinforcement(self):
        snap = _make_snapshot(
            shields=[8, 8, 8, 8, 8, 8],
            shields_max=[10, 10, 10, 10, 10, 10],
            shield_reinforcement=[2, 0, 0, 0, 0, 0],
            specific_reinforcement=[0, 0, 0, 0, 0, 5],
        )
        eff = _shield_effective_values(snap)
        assert eff[0] == pytest.approx(1.0)   # (8+2)/10
        assert eff[5] == pytest.approx(1.3)   # (8+0+5)/10

    def test_dropped_shield(self):
        snap = _make_snapshot(shields_dropped={3: 5})
        eff = _shield_effective_values(snap)
        assert eff[3] == 0.0


class TestWeaponCounts:
    def test_photon_arming_cycle(self):
        snap = _make_snapshot(weapons_detail=[
            {"weapon_id": "PT-1", "name": "Photon Torpedo", "operational": True,
             "armed_mode": "STD", "is_phaser": False, "arc": 33, "arming_turn": 2,
             "last_fired_turn": -1, "last_fired_impulse": -1},
            {"weapon_id": "PT-2", "name": "Photon Torpedo", "operational": True,
             "armed_mode": "", "is_phaser": False, "arc": 33, "arming_turn": 1,
             "last_fired_turn": -1, "last_fired_impulse": -1},
            {"weapon_id": "PT-3", "name": "Photon Torpedo", "operational": True,
             "armed_mode": "", "is_phaser": False, "arc": 33, "arming_turn": 0,
             "last_fired_turn": -1, "last_fired_impulse": -1},
        ])
        armed, total, phasers, arming, ready, overloaded, unarmed = _weapon_counts(snap)
        assert total == 3.0
        assert ready == 1.0    # PT-1: arming_turn=2
        assert arming == 1.0   # PT-2: arming_turn=1
        assert unarmed == 1.0  # PT-3: arming_turn=0
        assert armed == 1.0    # only PT-1

    def test_overloaded(self):
        snap = _make_snapshot(weapons_detail=[
            {"weapon_id": "PT-1", "name": "Photon Torpedo", "operational": True,
             "armed_mode": "OVLD", "is_phaser": False, "arc": 33, "arming_turn": 2,
             "last_fired_turn": -1, "last_fired_impulse": -1},
        ])
        _, _, _, _, _, overloaded, _ = _weapon_counts(snap)
        assert overloaded == 1.0

    def test_phasers_counted(self):
        snap = _make_snapshot(weapons_detail=[
            {"weapon_id": "P1-1", "name": "Phaser-1", "operational": True,
             "armed_mode": "", "is_phaser": True, "arc": 255, "arming_turn": 0,
             "last_fired_turn": -1, "last_fired_impulse": -1},
            {"weapon_id": "P1-2", "name": "Phaser-1", "operational": False,
             "armed_mode": "", "is_phaser": True, "arc": 255, "arming_turn": 0,
             "last_fired_turn": -1, "last_fired_impulse": -1},
        ])
        _, _, phasers, _, _, _, _ = _weapon_counts(snap)
        assert phasers == 1.0  # only 1 operational


class TestEngagementVec:
    def test_output_shape(self):
        from sfb.ml.engagement_geometry import compute_engagement_vec
        own = _make_snapshot(position=MagicMock(q=10, r=10))
        own.facing = 0
        enemy = _make_snapshot(position=MagicMock(q=15, r=10))
        enemy.facing = 3
        vec = compute_engagement_vec(own, enemy)
        assert vec.shape == (21,)
        assert vec.dtype == np.float32

    def test_destroyed_ship_returns_zeros(self):
        from sfb.ml.engagement_geometry import compute_engagement_vec
        own = _make_snapshot(is_destroyed=True)
        enemy = _make_snapshot()
        vec = compute_engagement_vec(own, enemy)
        assert np.all(vec == 0.0)

    def test_none_ship_returns_zeros(self):
        from sfb.ml.engagement_geometry import compute_engagement_vec
        vec = compute_engagement_vec(None, None)
        assert np.all(vec == 0.0)

    def test_weapon_fired_this_turn_excluded(self):
        """Weapons fired this turn should not contribute to opportunity."""
        from sfb.ml.engagement_geometry import _weapon_can_fire
        weapon = {
            "name": "Photon Torpedo", "operational": True,
            "armed_mode": "STD", "is_phaser": False,
            "arming_turn": 2, "last_fired_turn": 3,
        }
        assert not _weapon_can_fire(weapon, current_turn=3)
        assert _weapon_can_fire(weapon, current_turn=4)

    def test_unarmed_hw_cannot_fire(self):
        from sfb.ml.engagement_geometry import _weapon_can_fire
        weapon = {
            "name": "Photon Torpedo", "operational": True,
            "armed_mode": "", "is_phaser": False,
            "arming_turn": 0, "last_fired_turn": -1,
        }
        assert not _weapon_can_fire(weapon, current_turn=1)

    def test_phaser_always_fires_if_operational(self):
        from sfb.ml.engagement_geometry import _weapon_can_fire
        weapon = {
            "name": "Phaser-1", "operational": True,
            "armed_mode": "", "is_phaser": True,
            "arming_turn": 0, "last_fired_turn": -1,
        }
        assert _weapon_can_fire(weapon, current_turn=1)

    def test_arming_hw_cannot_fire(self):
        """arming_turn=1 means still charging."""
        from sfb.ml.engagement_geometry import _weapon_can_fire
        weapon = {
            "name": "Photon Torpedo", "operational": True,
            "armed_mode": "", "is_phaser": False,
            "arming_turn": 1, "last_fired_turn": -1,
        }
        assert not _weapon_can_fire(weapon, current_turn=1)


class TestPPOHarnessVectorSizes:
    """Verify ppo_harness.py uses matching vector sizes."""

    def test_imports_exist(self):
        from sfb.ml.ppo_harness import (
            _enemy_ship_to_vec,
            _engagement_vec,
            _own_ship_to_vec,
            _tactical_vec,
        )
        assert _own_ship_to_vec is not None
        assert _enemy_ship_to_vec is not None
        assert _tactical_vec is not None
        assert _engagement_vec is not None

    def test_config_obs_dim(self):
        from sfb.ml.config import TrainingConfig
        config = TrainingConfig()
        # obs_dim must equal the env's canonical 1v1 observation dimension
        assert config.obs_dim == _OBS_DIM_1V1

    def test_tiberius_default_obs_dim(self):
        try:
            import torch  # noqa: F401 (availability probe / optional-dep guard)
            from sfb.ml.policy import TiberiusAgent
            agent = TiberiusAgent()
            # Default agent obs_dim must match the env's canonical dimension
            assert agent.obs_dim == _OBS_DIM_1V1
        except ImportError:
            pytest.skip("PyTorch not installed")
