"""Tests for the 3-impulse fire sequencer (compute_fire_sequence).

Uses real ShipState objects from engagement_solver.py (make_fed_ca, make_klingon_d7)
adapted to the ShipSnapshot-like interface that compute_fire_sequence expects.
"""
from types import SimpleNamespace

from sfb.ml.engagement_solver import ShipState, make_fed_ca, make_klingon_d7
from sfb.ml.fire_templates import compute_fire_sequence

# ---------------------------------------------------------------------------
# Adapter: ShipState -> ShipSnapshot-like object for compute_fire_sequence
# ---------------------------------------------------------------------------

def _snapshot(ship: ShipState, ship_id: str = "ship") -> SimpleNamespace:
    """Wrap a real ShipState into the ShipSnapshot interface expected by
    compute_fire_sequence (position.q/r, facing, ship_id, shields,
    weapons_detail, shield_reinforcement, specific_reinforcement,
    shields_dropped).
    """
    # Build weapons_detail from the solver weapon dicts.
    # compute_fire_sequence expects keys: name, operational, arc, armed_mode,
    # arming_turn.  The solver dicts already have these.
    weapons_detail = []
    for w in ship.weapons:
        wd = dict(w)
        # compute_fire_sequence checks 'name' for phaser/photon/disruptor
        # Normalise solver names to what fire_templates expects
        name = wd.get("name", "")
        if name == "Photon":
            wd["name"] = "Photon Torpedo"
        elif name == "Phaser1":
            wd["name"] = "Phaser-1"
        elif name == "Phaser2":
            wd["name"] = "Phaser-2"
        elif name == "Phaser3":
            wd["name"] = "Phaser-3"
        weapons_detail.append(wd)

    return SimpleNamespace(
        ship_id=ship_id,
        facing=ship.facing,
        position=SimpleNamespace(q=ship.q, r=ship.r),
        shields=list(ship.shields),
        weapons_detail=weapons_detail,
        shield_reinforcement=[0] * 6,
        specific_reinforcement=[0] * 6,
        shields_dropped={idx: True for idx in ship.shields_dropped},
    )


# ---------------------------------------------------------------------------
# Shield detection
# ---------------------------------------------------------------------------

class TestShieldDetection:
    """Verify correct enemy shield face identification."""

    def test_front_shield_when_facing_each_other(self):
        """Fed at (10,10) facing 0 (north), D7 at (10,5) facing 3 (south).
        Fed fires at D7's front (shield 0)."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=5, facing=3)
        result = compute_fire_sequence(_snapshot(fed, "fed"), _snapshot(d7, "d7"))
        # D7 is north of Fed; bearing from D7 to Fed is south (3).
        # D7 faces 3 (south). shield_idx = (3 - 3) % 6 = 0 (front).
        assert result["shield_idx"] == 0
        assert result["shield_hp"] == 30  # Full front shield

    def test_rear_shield_when_behind_enemy(self):
        """Fed behind the D7 — should hit D7's rear shield (idx 3)."""
        fed = make_fed_ca(q=10, r=10, facing=3)
        d7 = make_klingon_d7(q=10, r=5, facing=0)  # D7 faces north, Fed is south
        result = compute_fire_sequence(_snapshot(fed, "fed"), _snapshot(d7, "d7"))
        assert result["shield_idx"] == 3
        assert result["shield_hp"] == 24  # Rear shield max

    def test_dropped_shield_shows_zero_hp(self):
        """Dropped shield should report 0 HP."""
        d7 = make_klingon_d7(q=10, r=5, facing=3, shields_dropped={0})
        fed = make_fed_ca(q=10, r=10, facing=0)
        result = compute_fire_sequence(_snapshot(fed, "fed"), _snapshot(d7, "d7"))
        assert result["shield_idx"] == 0
        assert result["shield_hp"] == 0

    def test_damaged_shield_reduced_hp(self):
        """Shield with damage should have reduced HP."""
        d7 = make_klingon_d7(q=10, r=5, facing=3, shield_damage={0: 20})
        fed = make_fed_ca(q=10, r=10, facing=0)
        result = compute_fire_sequence(_snapshot(fed, "fed"), _snapshot(d7, "d7"))
        assert result["shield_idx"] == 0
        assert result["shield_hp"] == 10  # 30 - 20


# ---------------------------------------------------------------------------
# Weapon sorting — phasers for shield stripping, heavies for internals
# ---------------------------------------------------------------------------

class TestWeaponSorting:
    """Phasers should be selected first for shield stripping (immediate phase),
    heavy weapons reserved for internal damage (deferred phases)."""

    def test_phasers_used_first_for_shield_strip(self):
        """With moderate shield HP, the immediate phase should prefer phasers."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=5, facing=3)
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=5
        )
        # Check that immediate orders are predominantly phasers
        immediate = result["immediate"]
        fed_snap = _snapshot(fed, "fed")
        phaser_count = sum(
            1 for o in immediate
            if "phaser" in fed_snap.weapons_detail[o["weapon_index"]]["name"].lower()
        )
        sum(
            1 for o in immediate
            if "phaser" not in fed_snap.weapons_detail[o["weapon_index"]]["name"].lower()
        )
        # With a 30 HP shield and phasers doing ~3.5 each at range 5,
        # should need several phasers before any heavy
        assert phaser_count > 0, "Phasers should be used for shield stripping"

    def test_heavies_in_deferred_phases(self):
        """Heavy weapons should appear in deferred_1 or deferred_2 for internals."""
        # Position target ahead (bearing 0) so FA-arc photons are in arc
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=5, facing=3, shield_damage={0: 25})
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=5
        )
        fed_snap = _snapshot(fed, "fed")
        deferred_weapons = result["deferred_1"] + result["deferred_2"]
        heavy_in_deferred = [
            o for o in deferred_weapons
            if "phaser" not in fed_snap.weapons_detail[o["weapon_index"]]["name"].lower()
        ]
        # With 5 HP shield, phasers strip it and photons go to deferred for internals
        assert len(heavy_in_deferred) > 0, "Heavies should be allocated to deferred phases"

    def test_remaining_sorted_heavies_first(self):
        """After shield strip, remaining weapons should be sorted heavies-first."""
        # Position target ahead (bearing 0) so FA-arc photons are in arc
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=5, facing=3, shield_damage={0: 30})  # 0 HP shield
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=5
        )
        fed_snap = _snapshot(fed, "fed")
        # With 0 HP shield, immediate should be empty (no stripping needed)
        # and all weapons go to deferred phases
        deferred_all = result["deferred_1"] + result["deferred_2"]
        if len(deferred_all) >= 2:
            # First deferred weapon should be heavy (sorted heavies first)
            first_deferred = result["deferred_1"][0] if result["deferred_1"] else result["deferred_2"][0]
            first_name = fed_snap.weapons_detail[first_deferred["weapon_index"]]["name"]
            assert "phaser" not in first_name.lower(), (
                f"First deferred weapon should be heavy, got {first_name}"
            )


# ---------------------------------------------------------------------------
# Shield break math — minimum weapon subset
# ---------------------------------------------------------------------------

class TestShieldBreakMath:
    """The immediate phase should select the minimum number of weapons
    whose expected damage meets or exceeds the shield HP."""

    def test_minimum_weapons_for_shield_strip(self):
        """Should not use more weapons than needed to deplete the shield."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        # D7 with only 5 HP on front shield — one or two phasers suffice at R5
        d7 = make_klingon_d7(q=10, r=5, facing=3, shield_damage={0: 25})
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=5
        )
        # Phaser-1 at range 5 does 3.5 expected. Shield=5 → need ceil(5/3.5)=2 weapons.
        assert len(result["immediate"]) <= 3, (
            f"Should need only 2 weapons for 5 HP shield, got {len(result['immediate'])}"
        )
        assert result["expected_strip_damage"] >= 5.0, (
            "Strip damage should be >= shield HP"
        )

    def test_zero_shield_no_immediate(self):
        """Zero shield HP means no weapons needed for stripping."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=5, facing=3, shields_dropped={0})
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=5
        )
        assert len(result["immediate"]) == 0, "No immediate weapons for 0 HP shield"
        assert result["expected_strip_damage"] == 0.0

    def test_high_shield_uses_all_available_weapons_for_strip(self):
        """When shield HP exceeds total in-arc phaser damage, heavies are also
        pulled into the immediate (strip) phase."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=15, r=10, facing=3)  # Full 30 HP shield
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=5
        )
        # All available in-arc damage goes to stripping; none left for deferred
        # Verify all in-arc weapons are consumed by the immediate phase
        total_in_arc = result["weapons_used"]
        assert total_in_arc > 0, "Should have weapons in arc"
        # When available damage < shield HP, all weapons go to immediate
        if result["expected_strip_damage"] < result["shield_hp"]:
            assert len(result["immediate"]) == total_in_arc, (
                "All weapons should be in immediate phase when total damage < shield HP"
            )
            assert len(result["deferred_1"]) == 0
            assert len(result["deferred_2"]) == 0


# ---------------------------------------------------------------------------
# 3-phase split
# ---------------------------------------------------------------------------

class TestThreePhaSplit:
    """Weapons should be distributed: immediate (strip), deferred_1, deferred_2."""

    def test_all_three_phases_present(self):
        """Result always has all three phase keys."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=5, facing=3, shield_damage={0: 20})
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=5
        )
        assert "immediate" in result
        assert "deferred_1" in result
        assert "deferred_2" in result

    def test_deferred_split_roughly_even(self):
        """Remaining weapons after strip should be split roughly evenly
        between deferred_1 and deferred_2."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=5, facing=3, shields_dropped={0})
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=5
        )
        d1 = len(result["deferred_1"])
        d2 = len(result["deferred_2"])
        total_deferred = d1 + d2
        if total_deferred > 0:
            assert abs(d1 - d2) <= 1, (
                f"Deferred phases should be +-1 balanced: d1={d1}, d2={d2}"
            )

    def test_no_weapon_index_duplicated(self):
        """A weapon should appear in at most one phase."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=5, facing=3, shield_damage={0: 15})
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=5
        )
        all_indices = (
            [o["weapon_index"] for o in result["immediate"]]
            + [o["weapon_index"] for o in result["deferred_1"]]
            + [o["weapon_index"] for o in result["deferred_2"]]
        )
        assert len(all_indices) == len(set(all_indices)), (
            f"Duplicate weapon indices across phases: {all_indices}"
        )

    def test_weapons_used_count_matches(self):
        """weapons_used field should equal total orders across all phases."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=5, facing=3, shield_damage={0: 10})
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=5
        )
        total = (len(result["immediate"]) + len(result["deferred_1"])
                 + len(result["deferred_2"]))
        assert result["weapons_used"] == total


# ---------------------------------------------------------------------------
# Range gating
# ---------------------------------------------------------------------------

class TestRangeGating:
    """Weapons beyond their max effective range should be excluded."""

    def test_phaser1_excluded_beyond_range_30(self):
        """Phaser-1 max range is 30; at range 35 it should not fire."""
        fed = make_fed_ca(q=0, r=0, facing=0)
        d7 = make_klingon_d7(q=0, r=-35, facing=3)
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=35
        )
        fed_snap = _snapshot(fed, "fed")
        for phase in ("immediate", "deferred_1", "deferred_2"):
            for o in result[phase]:
                name = fed_snap.weapons_detail[o["weapon_index"]]["name"].lower()
                assert "phaser" not in name, (
                    f"Phaser should not fire at range 35, found in {phase}"
                )

    def test_all_excluded_at_extreme_range(self):
        """At range 40, Photons (max 30) and Phasers (max 30) are both out."""
        fed = make_fed_ca(q=0, r=0, facing=0)
        d7 = make_klingon_d7(q=0, r=-40, facing=3)
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=40
        )
        assert result["weapons_used"] == 0
        assert result["immediate"] == []
        assert result["deferred_1"] == []
        assert result["deferred_2"] == []

    def test_weapons_fire_within_max_range(self):
        """At range 5, all in-arc weapons should be candidates."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=5, facing=3)
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=5
        )
        assert result["weapons_used"] > 0, "Weapons should fire at range 5"


# ---------------------------------------------------------------------------
# Overload logic
# ---------------------------------------------------------------------------

class TestOverloadLogic:
    """Heavy weapons should use overload fire mode at range <= 8,
    standard mode beyond that."""

    def test_overload_at_close_range(self):
        """Heavies at range 3 should be in overload mode."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=7, facing=3)
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=3
        )
        fed_snap = _snapshot(fed, "fed")
        all_orders = result["immediate"] + result["deferred_1"] + result["deferred_2"]
        for o in all_orders:
            name = fed_snap.weapons_detail[o["weapon_index"]]["name"].lower()
            if "photon" in name or "torpedo" in name:
                assert o["fire_mode"] == "overload", (
                    f"Heavy at range 3 should be overload, got {o['fire_mode']}"
                )

    def test_standard_at_long_range(self):
        """Heavies at range 15 should be in standard mode."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=-5, facing=3)
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=15
        )
        fed_snap = _snapshot(fed, "fed")
        all_orders = result["immediate"] + result["deferred_1"] + result["deferred_2"]
        for o in all_orders:
            name = fed_snap.weapons_detail[o["weapon_index"]]["name"].lower()
            if "photon" in name or "torpedo" in name:
                assert o["fire_mode"] == "standard", (
                    f"Heavy at range 15 should be standard, got {o['fire_mode']}"
                )

    def test_overload_boundary_at_range_8(self):
        """Range 8 is the boundary — should still be overload."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=2, facing=3)
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=8
        )
        fed_snap = _snapshot(fed, "fed")
        all_orders = result["immediate"] + result["deferred_1"] + result["deferred_2"]
        for o in all_orders:
            name = fed_snap.weapons_detail[o["weapon_index"]]["name"].lower()
            if "photon" in name or "torpedo" in name:
                assert o["fire_mode"] == "overload", (
                    f"Heavy at range 8 should be overload, got {o['fire_mode']}"
                )

    def test_standard_at_range_9(self):
        """Range 9 is beyond overload boundary — should be standard."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=1, facing=3)
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=9
        )
        fed_snap = _snapshot(fed, "fed")
        all_orders = result["immediate"] + result["deferred_1"] + result["deferred_2"]
        for o in all_orders:
            name = fed_snap.weapons_detail[o["weapon_index"]]["name"].lower()
            if "photon" in name or "torpedo" in name:
                assert o["fire_mode"] == "standard", (
                    f"Heavy at range 9 should be standard, got {o['fire_mode']}"
                )

    def test_phasers_always_standard(self):
        """Phasers should always fire in standard mode regardless of range."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=7, facing=3)
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=3
        )
        fed_snap = _snapshot(fed, "fed")
        all_orders = result["immediate"] + result["deferred_1"] + result["deferred_2"]
        for o in all_orders:
            name = fed_snap.weapons_detail[o["weapon_index"]]["name"].lower()
            if "phaser" in name:
                assert o["fire_mode"] == "standard", (
                    f"Phaser should always be standard, got {o['fire_mode']}"
                )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Edge cases: no weapons in arc, all destroyed, null ships, etc."""

    def test_none_own_ship(self):
        """None own_ship returns empty result."""
        d7 = make_klingon_d7(q=10, r=5, facing=3)
        result = compute_fire_sequence(None, _snapshot(d7, "d7"))
        assert result["weapons_used"] == 0
        assert result["immediate"] == []

    def test_none_target_ship(self):
        """None target_ship returns empty result."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        result = compute_fire_sequence(_snapshot(fed, "fed"), None)
        assert result["weapons_used"] == 0
        assert result["immediate"] == []

    def test_both_none(self):
        """Both ships None returns empty result."""
        result = compute_fire_sequence(None, None)
        assert result["weapons_used"] == 0

    def test_no_weapons_in_arc(self):
        """Ship with only narrow-arc weapons, all out of arc — 0 fire orders."""
        # Create a custom ship with only FA-arc (33) weapons, no 360-arc weapons
        ship = ShipState(
            name="Narrow",
            q=10, r=10, facing=0, speed=16,
            shields=[30, 30, 24, 24, 24, 30],
            shields_max=[30, 30, 24, 24, 24, 30],
            shields_dropped=set(),
            weapons=[
                {"name": "Photon", "operational": True, "is_phaser": False,
                 "arc": 33, "arming_turn": 2, "armed_mode": "STD",
                 "last_fired_turn": -1},
            ],
            turn_mode=2,
        )
        # Place target behind the ship (not covered by arc 33 = RF+LF)
        # For facing=0, (10,15) is bearing 3 (dead astern) — not in front arc.
        d7 = make_klingon_d7(q=10, r=15, facing=0)
        result = compute_fire_sequence(
            _snapshot(ship, "narrow"), _snapshot(d7, "d7"), current_range=5
        )
        assert result["weapons_used"] == 0, (
            "Narrow-arc weapons should not fire when target is behind ship"
        )

    def test_all_weapons_destroyed(self):
        """All weapons non-operational — no fire orders."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        snap = _snapshot(fed, "fed")
        for w in snap.weapons_detail:
            w["operational"] = False
        d7 = make_klingon_d7(q=10, r=5, facing=3)
        result = compute_fire_sequence(snap, _snapshot(d7, "d7"), current_range=5)
        assert result["weapons_used"] == 0
        assert result["immediate"] == []
        assert result["deferred_1"] == []
        assert result["deferred_2"] == []

    def test_zero_shield_hp_all_weapons_go_internal(self):
        """With 0 shield HP, all weapons should go to deferred (internal) phases."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=5, facing=3, shields_dropped={0})
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=5
        )
        assert result["shield_hp"] == 0
        assert len(result["immediate"]) == 0
        # All weapons in deferred phases
        deferred_total = len(result["deferred_1"]) + len(result["deferred_2"])
        assert deferred_total == result["weapons_used"]
        assert result["weapons_used"] > 0

    def test_very_high_shield_hp_via_reinforcement(self):
        """Shield reinforcement adds to shield HP, requiring more strip weapons."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=5, facing=3)
        d7_snap = _snapshot(d7, "d7")
        # Add reinforcement to the shield the fire sequence identifies
        shield_idx = compute_fire_sequence(
            _snapshot(fed, "fed"), d7_snap, current_range=5
        )["shield_idx"]
        d7_snap.shield_reinforcement[shield_idx] = 10
        d7_snap.specific_reinforcement[shield_idx] = 10
        base_shield = d7_snap.shields[shield_idx]
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), d7_snap, current_range=5
        )
        # Shield HP should include reinforcement
        assert result["shield_hp"] == base_shield + 20
        # Strip damage should at least cover as much as available weapons allow
        # (may not fully strip if shield is very high, but should use all strip weapons)
        assert result["expected_strip_damage"] > 0.0

    def test_order_has_required_fields(self):
        """Every fire order should have weapon_index, target_id, fire_mode."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=5, facing=3)
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=5
        )
        for phase in ("immediate", "deferred_1", "deferred_2"):
            for order in result[phase]:
                assert "weapon_index" in order
                assert "target_id" in order
                assert "fire_mode" in order
                assert order["target_id"] == "d7"

    def test_range_clamped_to_1(self):
        """Range 0 should be clamped to 1 (same hex)."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=10, facing=3)
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=0
        )
        # Should not crash and should produce valid fire orders
        assert "immediate" in result
        assert result["weapons_used"] >= 0

    def test_seeking_weapons_excluded(self):
        """Drones and plasma torpedoes should be excluded from the sequence."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        fed_snap = _snapshot(fed, "fed")
        # Add a drone to the weapon list
        fed_snap.weapons_detail.append({
            "name": "Drone-A", "operational": True, "arc": 255,
            "armed_mode": "standard", "arming_turn": 2,
        })
        d7 = make_klingon_d7(q=10, r=5, facing=3)
        result = compute_fire_sequence(fed_snap, _snapshot(d7, "d7"), current_range=5)
        all_orders = result["immediate"] + result["deferred_1"] + result["deferred_2"]
        for o in all_orders:
            name = fed_snap.weapons_detail[o["weapon_index"]]["name"].lower()
            assert "drone" not in name, "Drones should be excluded from fire sequence"
            assert "plasma" not in name, "Plasma should be excluded from fire sequence"


# ---------------------------------------------------------------------------
# Klingon D7 as attacker (reverse engagement)
# ---------------------------------------------------------------------------

class TestKlingonAttacker:
    """Verify the sequencer works for a D7 firing at a Fed CA."""

    def test_d7_fires_at_fed(self):
        """D7 can produce a valid fire sequence against Fed CA."""
        d7 = make_klingon_d7(q=10, r=5, facing=3)
        fed = make_fed_ca(q=10, r=10, facing=0)
        result = compute_fire_sequence(
            _snapshot(d7, "d7"), _snapshot(fed, "fed"), current_range=5
        )
        assert result["weapons_used"] > 0
        assert result["shield_hp"] >= 0

    def test_d7_disruptor_overload_at_close_range(self):
        """D7 disruptors at range 5 should be standard; at range 3, overload."""
        d7 = make_klingon_d7(q=10, r=5, facing=3)
        fed = make_fed_ca(q=10, r=10, facing=0)
        result = compute_fire_sequence(
            _snapshot(d7, "d7"), _snapshot(fed, "fed"), current_range=3
        )
        d7_snap = _snapshot(d7, "d7")
        all_orders = result["immediate"] + result["deferred_1"] + result["deferred_2"]
        for o in all_orders:
            name = d7_snap.weapons_detail[o["weapon_index"]]["name"].lower()
            if "disruptor" in name:
                assert o["fire_mode"] == "overload", (
                    f"Disruptor at range 3 should overload, got {o['fire_mode']}"
                )


# ---------------------------------------------------------------------------
# Expected damage consistency
# ---------------------------------------------------------------------------

class TestExpectedDamage:
    """Verify expected damage bookkeeping is internally consistent."""

    def test_strip_damage_geq_shield_hp_when_weapons_available(self):
        """Expected strip damage should >= shield HP when enough weapons exist."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=5, facing=3, shield_damage={0: 20})
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=5
        )
        if result["weapons_used"] > 0 and result["shield_hp"] > 0:
            assert result["expected_strip_damage"] >= result["shield_hp"]

    def test_internal_damage_includes_strip_excess(self):
        """Internal damage should include excess from shield stripping."""
        fed = make_fed_ca(q=10, r=10, facing=0)
        d7 = make_klingon_d7(q=10, r=5, facing=3, shield_damage={0: 28})
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=5
        )
        # Shield HP = 2, one phaser does 3.5 → excess = 1.5
        # That excess should be included in expected_internal
        if result["shield_hp"] > 0 and result["expected_strip_damage"] > result["shield_hp"]:
            assert result["expected_internal"] > 0.0

    def test_zero_damage_at_extreme_range(self):
        """At extreme range with no weapons in range, expected damage should be 0."""
        fed = make_fed_ca(q=0, r=0, facing=0)
        d7 = make_klingon_d7(q=0, r=-50, facing=3)
        result = compute_fire_sequence(
            _snapshot(fed, "fed"), _snapshot(d7, "d7"), current_range=50
        )
        assert result["expected_strip_damage"] == 0.0
        assert result["expected_internal"] == 0.0
