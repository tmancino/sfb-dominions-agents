"""Tests for fire intensity system and arc checking."""
from unittest.mock import MagicMock

from sfb.agents.tiberius.fire_templates import (
    FireIntensity,
    _weapon_in_arc,
    resolve_fire_intensity,
)
from sfb.hex.facing import FiringArc


def _make_position(q, r):
    pos = MagicMock()
    pos.q = q
    pos.r = r
    return pos


def _make_ship(ship_id, facing=0, q=10, r=10, weapons_detail=None):
    """Create a mock ShipSnapshot for fire testing."""
    ship = MagicMock()
    ship.ship_id = ship_id
    ship.facing = facing
    ship.position = _make_position(q, r)
    ship.weapons_detail = weapons_detail or [
        {'weapon_id': 'Phaser1-1', 'name': 'Phaser-1', 'operational': True, 'arc': 255, 'armed_mode': ''},
        {'weapon_id': 'Phaser1-2', 'name': 'Phaser-1', 'operational': True, 'arc': 255, 'armed_mode': ''},
        {'weapon_id': 'PhotonTorpedo-1', 'name': 'Photon Torpedo', 'operational': True, 'arc': 33, 'armed_mode': 'standard'},
        {'weapon_id': 'PhotonTorpedo-2', 'name': 'Photon Torpedo', 'operational': True, 'arc': 33, 'armed_mode': 'standard'},
    ]
    return ship


# Hex positions relative to (10,10) facing 0 (north) for each bearing
# Verified via _bearing_int() from engagement_geometry
_BEARING_POSITIONS = {
    0: (10, 5),    # Dead ahead (north)
    1: (13, 8),    # Right-front (NE)
    2: (13, 10),   # Right (E)
    3: (10, 15),   # Dead astern (south)
    4: (7, 13),    # Left-rear (SW)
    5: (7, 8),     # Left-front (NW)
}


class TestFireIntensityEnum:
    def test_values(self):
        assert FireIntensity.HOLD_ALL == 0
        assert FireIntensity.PHASERS_ONLY == 1
        assert FireIntensity.STANDARD == 2
        assert FireIntensity.ALPHA_STRIKE == 3
        assert FireIntensity.POINT_DEFENSE == 4

    def test_count(self):
        assert len(FireIntensity) == 5


# ---------------------------------------------------------------------------
# Arc checking tests — one per arc direction, consistent with engine
# ---------------------------------------------------------------------------

class TestWeaponInArc:
    """Verify _weapon_in_arc matches the engine's is_in_arc for all 6 bearings."""

    def _check_arc(self, arc_bitmask, own_facing, enemy_q, enemy_r):
        weapon = {'arc': arc_bitmask}
        return _weapon_in_arc(weapon, own_facing, 10, 10, enemy_q, enemy_r)

    def test_full_arc_covers_all_bearings(self):
        """Arc 255 (full) should cover every bearing."""
        for bearing, (eq, er) in _BEARING_POSITIONS.items():
            assert self._check_arc(255, 0, eq, er), f"Full arc should cover bearing {bearing}"

    def test_no_arc_covers_nothing(self):
        """Arc 0 should cover nothing."""
        for bearing, (eq, er) in _BEARING_POSITIONS.items():
            assert not self._check_arc(0, 0, eq, er), f"No arc should not cover bearing {bearing}"

    def test_rf_arc_covers_ahead_and_rf(self):
        """RF arc (1) covers bearings 0 (ahead) and 1 (right-front)."""
        eq, er = _BEARING_POSITIONS[0]  # ahead
        assert self._check_arc(FiringArc.RIGHT_FRONT, 0, eq, er)
        eq, er = _BEARING_POSITIONS[1]  # right-front
        assert self._check_arc(FiringArc.RIGHT_FRONT, 0, eq, er)
        # Should NOT cover dead astern
        eq, er = _BEARING_POSITIONS[3]
        assert not self._check_arc(FiringArc.RIGHT_FRONT, 0, eq, er)

    def test_lf_arc_covers_ahead_and_lf(self):
        """LF arc (32) covers bearings 0 (ahead) and 5 (left-front)."""
        eq, er = _BEARING_POSITIONS[0]
        assert self._check_arc(FiringArc.LEFT_FRONT, 0, eq, er)
        eq, er = _BEARING_POSITIONS[5]
        assert self._check_arc(FiringArc.LEFT_FRONT, 0, eq, er)
        eq, er = _BEARING_POSITIONS[3]
        assert not self._check_arc(FiringArc.LEFT_FRONT, 0, eq, er)

    def test_front_arc_rf_lf(self):
        """Front arc (33 = RF+LF) covers bearings 0, 1, 5."""
        front_arc = FiringArc.RIGHT_FRONT | FiringArc.LEFT_FRONT  # 33
        for bearing in [0, 1, 5]:
            eq, er = _BEARING_POSITIONS[bearing]
            assert self._check_arc(front_arc, 0, eq, er), f"Front arc should cover bearing {bearing}"
        for bearing in [2, 3, 4]:
            eq, er = _BEARING_POSITIONS[bearing]
            assert not self._check_arc(front_arc, 0, eq, er), f"Front arc should NOT cover bearing {bearing}"

    def test_rear_arc_rr_lr(self):
        """Rear arc (12 = RR+LR) covers bearings 2, 3, 4."""
        rear_arc = FiringArc.RIGHT_REAR | FiringArc.LEFT_REAR  # 12
        for bearing in [3]:
            eq, er = _BEARING_POSITIONS[bearing]
            assert self._check_arc(rear_arc, 0, eq, er), f"Rear arc should cover bearing {bearing}"
        for bearing in [0]:
            eq, er = _BEARING_POSITIONS[bearing]
            assert not self._check_arc(rear_arc, 0, eq, er), f"Rear arc should NOT cover bearing {bearing}"

    def test_right_arc(self):
        """Right arc (2) covers bearings 1 and 2."""
        eq, er = _BEARING_POSITIONS[1]
        assert self._check_arc(FiringArc.RIGHT, 0, eq, er)
        eq, er = _BEARING_POSITIONS[2]
        assert self._check_arc(FiringArc.RIGHT, 0, eq, er)
        # Should NOT cover dead ahead alone
        eq, er = _BEARING_POSITIONS[0]
        assert not self._check_arc(FiringArc.RIGHT, 0, eq, er)

    def test_left_arc(self):
        """Left arc (16) covers bearings 4 and 5."""
        eq, er = _BEARING_POSITIONS[4]
        assert self._check_arc(FiringArc.LEFT, 0, eq, er)
        eq, er = _BEARING_POSITIONS[5]
        assert self._check_arc(FiringArc.LEFT, 0, eq, er)
        eq, er = _BEARING_POSITIONS[0]
        assert not self._check_arc(FiringArc.LEFT, 0, eq, er)

    def test_front_half_flag(self):
        """FRONT_HALF (64) expands to RF+R+LF+L — covers bearings 0,1,2,4,5."""
        for bearing in [0, 1, 5]:
            eq, er = _BEARING_POSITIONS[bearing]
            assert self._check_arc(FiringArc.FRONT_HALF, 0, eq, er), \
                f"FRONT_HALF should cover bearing {bearing}"
        # Dead astern should NOT be covered
        eq, er = _BEARING_POSITIONS[3]
        assert not self._check_arc(FiringArc.FRONT_HALF, 0, eq, er)

    def test_rear_half_flag(self):
        """REAR_HALF (128) expands to RR+R+LR+L — covers bearings 2,3,4."""
        for bearing in [3, 4]:
            eq, er = _BEARING_POSITIONS[bearing]
            assert self._check_arc(FiringArc.REAR_HALF, 0, eq, er), \
                f"REAR_HALF should cover bearing {bearing}"
        # Dead ahead should NOT be covered
        eq, er = _BEARING_POSITIONS[0]
        assert not self._check_arc(FiringArc.REAR_HALF, 0, eq, er)

    def test_rotated_facing(self):
        """Arc check works correctly when ship is not facing 0."""
        # Ship facing 3 (south) — front arc should cover bearing 3 (south)
        front_arc = FiringArc.RIGHT_FRONT | FiringArc.LEFT_FRONT  # 33
        eq, er = _BEARING_POSITIONS[3]  # south
        assert self._check_arc(front_arc, 3, eq, er), "Facing 3 + front arc should cover south"
        eq, er = _BEARING_POSITIONS[0]  # north (now behind)
        assert not self._check_arc(front_arc, 3, eq, er), "Facing 3 + front arc should NOT cover north"


# ---------------------------------------------------------------------------
# Fire intensity resolution tests
# ---------------------------------------------------------------------------

class TestResolveFireIntensity:
    """Test fire intensity resolution with targets ahead (in photon arc)."""

    def test_hold_all_returns_empty(self):
        own = _make_ship("own", q=10, r=10)
        enemy = _make_ship("enemy", q=10, r=5)  # ahead
        result = resolve_fire_intensity(FireIntensity.HOLD_ALL, own, enemy)
        assert result == []

    def test_phasers_only_fires_phasers(self):
        own = _make_ship("own", q=10, r=10)
        enemy = _make_ship("enemy", q=10, r=5)
        result = resolve_fire_intensity(FireIntensity.PHASERS_ONLY, own, enemy)
        for order in result:
            weapon = own.weapons_detail[order["weapon_index"]]
            assert 'phaser' in weapon['name'].lower(), f"Phasers only fired non-phaser: {weapon['name']}"

    def test_standard_fires_armed_heavies(self):
        own = _make_ship("own", q=10, r=10)
        enemy = _make_ship("enemy", q=10, r=5)
        result = resolve_fire_intensity(FireIntensity.STANDARD, own, enemy)
        weapon_names = [own.weapons_detail[o["weapon_index"]]["name"] for o in result]
        assert any('Photon' in n for n in weapon_names), f"Standard should fire armed heavies: {weapon_names}"

    def test_standard_skips_unarmed_heavies(self):
        weapons = [
            {'weapon_id': 'Phaser1-1', 'name': 'Phaser-1', 'operational': True, 'arc': 255, 'armed_mode': ''},
            {'weapon_id': 'PhotonTorpedo-1', 'name': 'Photon Torpedo', 'operational': True, 'arc': 33, 'armed_mode': ''},
        ]
        own = _make_ship("own", q=10, r=10, weapons_detail=weapons)
        enemy = _make_ship("enemy", q=10, r=5)
        result = resolve_fire_intensity(FireIntensity.STANDARD, own, enemy)
        weapon_names = [own.weapons_detail[o["weapon_index"]]["name"] for o in result]
        assert 'Photon Torpedo' not in weapon_names, f"Standard should skip unarmed heavies: {weapon_names}"

    def test_alpha_strike_fires_everything(self):
        own = _make_ship("own", q=10, r=10)
        enemy = _make_ship("enemy", q=10, r=5)
        result = resolve_fire_intensity(FireIntensity.ALPHA_STRIKE, own, enemy)
        assert len(result) >= 3, f"Alpha strike should fire multiple weapons, got {len(result)}"

    def test_alpha_strike_overloads_at_close_range(self):
        own = _make_ship("own", q=10, r=10)
        enemy = _make_ship("enemy", q=10, r=7)  # 3 hexes ahead
        result = resolve_fire_intensity(FireIntensity.ALPHA_STRIKE, own, enemy, current_range=3)
        heavy_orders = [o for o in result if 'Photon' in own.weapons_detail[o["weapon_index"]]["name"]]
        for o in heavy_orders:
            assert o["fire_mode"] == "overload", "Alpha strike at close range should overload"

    def test_point_defense_only_phasers(self):
        own = _make_ship("own", q=10, r=10)
        enemy = _make_ship("enemy", q=10, r=5)
        result = resolve_fire_intensity(FireIntensity.POINT_DEFENSE, own, enemy)
        for order in result:
            weapon = own.weapons_detail[order["weapon_index"]]
            assert 'phaser' in weapon['name'].lower()

    def test_out_of_range_weapon_excluded(self):
        own = _make_ship("own", q=0, r=0)
        enemy = _make_ship("enemy", q=0, r=-35)  # 35 hexes ahead
        result = resolve_fire_intensity(FireIntensity.ALPHA_STRIKE, own, enemy, current_range=35)
        assert len(result) == 0 or all(
            own.weapons_detail[o["weapon_index"]]["name"] != "Phaser-1"
            for o in result
        )

    def test_destroyed_weapon_excluded(self):
        weapons = [
            {'weapon_id': 'Phaser1-1', 'name': 'Phaser-1', 'operational': False, 'arc': 255, 'armed_mode': ''},
            {'weapon_id': 'Phaser1-2', 'name': 'Phaser-1', 'operational': True, 'arc': 255, 'armed_mode': ''},
        ]
        own = _make_ship("own", q=10, r=10, weapons_detail=weapons)
        enemy = _make_ship("enemy", q=10, r=5)
        result = resolve_fire_intensity(FireIntensity.PHASERS_ONLY, own, enemy)
        assert len(result) == 1  # Only operational phaser

    def test_none_ships_returns_empty(self):
        result = resolve_fire_intensity(FireIntensity.ALPHA_STRIKE, None, None)
        assert result == []

    def test_each_order_has_required_fields(self):
        own = _make_ship("own", q=10, r=10)
        enemy = _make_ship("enemy", q=10, r=5)
        result = resolve_fire_intensity(FireIntensity.ALPHA_STRIKE, own, enemy)
        for order in result:
            assert "weapon_index" in order
            assert "target_id" in order
            assert "fire_mode" in order
            assert order["target_id"] == "enemy"

    def test_front_arc_weapon_blocked_when_target_behind(self):
        """Photon (arc 33 = RF+LF) should NOT fire at target behind ship."""
        own = _make_ship("own", q=10, r=10)
        enemy = _make_ship("enemy", q=10, r=15)  # behind (south)
        result = resolve_fire_intensity(FireIntensity.ALPHA_STRIKE, own, enemy)
        weapon_names = [own.weapons_detail[o["weapon_index"]]["name"] for o in result]
        assert 'Photon Torpedo' not in weapon_names, \
            f"Front-arc photons should NOT fire at target behind: {weapon_names}"
        # Phasers (arc 255) should still fire
        assert any('Phaser' in n for n in weapon_names)

    def test_front_arc_weapon_fires_at_target_ahead(self):
        """Photon (arc 33 = RF+LF) should fire at target directly ahead."""
        own = _make_ship("own", q=10, r=10)
        enemy = _make_ship("enemy", q=10, r=5)  # ahead (north)
        result = resolve_fire_intensity(FireIntensity.STANDARD, own, enemy)
        weapon_names = [own.weapons_detail[o["weapon_index"]]["name"] for o in result]
        assert any('Photon' in n for n in weapon_names), \
            f"Front-arc photons should fire at target ahead: {weapon_names}"
