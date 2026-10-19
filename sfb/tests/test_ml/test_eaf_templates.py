"""Tests for EAF posture system (5 postures replacing 25 templates)."""
from unittest.mock import MagicMock

from sfb.ml.eaf_templates import (
    EAF_TEMPLATE_BY_NAME,
    EAF_TEMPLATES,
    N_POSTURES,
    POSTURE_NAMES,
    Posture,
    resolve_posture,
    resolve_template,
)


def _make_ship_snapshot(**overrides):
    """Create a mock ShipSnapshot with typical CA values."""
    defaults = {
        'warp_power': 20,
        'impulse_power': 4,
        'apr_power': 4,
        'battery': 4,
        'size_class': 3,
        'movement_cost': 1.0,
        'shield_cost_full': 2.0,
        'shield_cost_min': 1.0,
        'weapons_detail': [
            {'weapon_id': 'Phaser1-1', 'name': 'Phaser-1', 'operational': True, 'arc': 255, 'armed_mode': ''},
            {'weapon_id': 'Phaser1-2', 'name': 'Phaser-1', 'operational': True, 'arc': 255, 'armed_mode': ''},
            {'weapon_id': 'Phaser1-3', 'name': 'Phaser-1', 'operational': True, 'arc': 255, 'armed_mode': ''},
            {'weapon_id': 'Phaser1-4', 'name': 'Phaser-1', 'operational': True, 'arc': 255, 'armed_mode': ''},
            {'weapon_id': 'PhotonTorpedo-1', 'name': 'Photon Torpedo', 'operational': True, 'arc': 33, 'armed_mode': ''},
            {'weapon_id': 'PhotonTorpedo-2', 'name': 'Photon Torpedo', 'operational': True, 'arc': 33, 'armed_mode': ''},
        ],
    }
    defaults.update(overrides)
    ship = MagicMock()
    for k, v in defaults.items():
        setattr(ship, k, v)
    return ship


class TestPostureDefinitions:
    """Test posture definitions and structure."""

    def test_posture_count(self):
        assert len(EAF_TEMPLATES) == 5
        assert N_POSTURES == 5

    def test_posture_enum(self):
        assert Posture.ALPHA_STRIKE == 0
        assert Posture.AGGRESSIVE == 1
        assert Posture.BALANCED == 2
        assert Posture.DEFENSIVE == 3
        assert Posture.EVASIVE == 4

    def test_unique_names(self):
        names = [t.name for t in EAF_TEMPLATES]
        assert len(names) == len(set(names))

    def test_posture_names_list(self):
        assert len(POSTURE_NAMES) == 5
        assert POSTURE_NAMES[0] == "alpha_strike"
        assert POSTURE_NAMES[2] == "balanced"

    def test_lookup_by_name(self):
        assert "balanced" in EAF_TEMPLATE_BY_NAME
        assert EAF_TEMPLATE_BY_NAME["balanced"].name == "balanced"

    def test_speed_fractions_valid(self):
        for t in EAF_TEMPLATES:
            assert 0.0 <= t.speed_fraction <= 1.0, f"{t.name}: speed_fraction={t.speed_fraction}"

    def test_shields_priority_valid(self):
        valid = {"full", "partial", "none"}
        for t in EAF_TEMPLATES:
            assert t.shields_priority in valid, f"{t.name}: shields_priority={t.shields_priority}"

    def test_weapons_priority_valid(self):
        valid = {"all+overload", "all+half_overload", "all", "phasers_only", "none"}
        for t in EAF_TEMPLATES:
            assert t.weapons_priority in valid, f"{t.name}: weapons_priority={t.weapons_priority}"


class TestResolvePosture:
    """Test posture resolution into valid EAF allocations."""

    def test_every_posture_produces_valid_allocation(self):
        """Every posture should produce a valid allocation for a Fed CA."""
        ship = _make_ship_snapshot()
        for template in EAF_TEMPLATES:
            result = resolve_posture(template, ship)
            assert "allocations" in result, f"{template.name}: missing 'allocations' key"
            alloc = result["allocations"]
            assert isinstance(alloc, dict)
            assert "LifeSup" in alloc
            assert alloc["LifeSup"] >= 1

    def test_every_posture_valid_for_d7(self):
        """Every posture should also work for a Klingon D7."""
        ship = _make_ship_snapshot(
            warp_power=18,
            impulse_power=4,
            apr_power=0,
            battery=4,
            size_class=3,
            weapons_detail=[
                {'weapon_id': 'Disruptor-1', 'name': 'Disruptor', 'operational': True, 'arc': 33, 'armed_mode': ''},
                {'weapon_id': 'Disruptor-2', 'name': 'Disruptor', 'operational': True, 'arc': 33, 'armed_mode': ''},
                {'weapon_id': 'Phaser2-1', 'name': 'Phaser-2', 'operational': True, 'arc': 255, 'armed_mode': ''},
                {'weapon_id': 'Phaser2-2', 'name': 'Phaser-2', 'operational': True, 'arc': 255, 'armed_mode': ''},
            ],
        )
        for template in EAF_TEMPLATES:
            result = resolve_posture(template, ship)
            assert "allocations" in result

    def test_total_allocation_within_budget(self):
        """Total power allocated must not exceed total available."""
        ship = _make_ship_snapshot()
        base_power = 20 + 4 + 4  # warp + impulse + apr = 28
        for template in EAF_TEMPLATES:
            result = resolve_posture(template, ship)
            alloc = result["allocations"]
            # BttyDisch is a power SOURCE, not a spend — exclude from usage sum
            btty_disch = alloc.get("BttyDisch", 0)
            total_spend = sum(
                v for k, v in alloc.items()
                if isinstance(v, (int, float)) and k != "BttyDisch"
            )
            total_power = base_power + btty_disch
            assert total_spend <= total_power, (
                f"{template.name}: spent {total_spend} > {total_power} available "
                f"(btty_disch={btty_disch})"
            )

    def test_no_negative_allocations(self):
        """No allocation value should be negative."""
        ship = _make_ship_snapshot()
        for template in EAF_TEMPLATES:
            result = resolve_posture(template, ship)
            for key, val in result["allocations"].items():
                if isinstance(val, str):
                    continue  # Fuse type declarations (STD/PROX) are strings
                assert val >= 0, f"{template.name}: {key}={val} is negative"

    def test_zero_power_ship(self):
        """Ship with no power should produce minimal allocation."""
        ship = _make_ship_snapshot(warp_power=0, impulse_power=0, apr_power=0, battery=0)
        result = resolve_posture(EAF_TEMPLATES[0], ship)
        assert "allocations" in result

    def test_alpha_strike_arms_heavy_weapons_overloaded(self):
        """Alpha strike should arm heavy weapons with overload cost (4)."""
        ship = _make_ship_snapshot()
        template = EAF_TEMPLATE_BY_NAME["alpha_strike"]
        result = resolve_posture(template, ship)
        alloc = result["allocations"]
        hw_keys = [k for k in alloc if k.startswith("HW_") and "_fuse" not in k]
        assert len(hw_keys) > 0, f"Alpha strike should arm heavy weapons: {alloc}"
        # Photon overload costs 4 each
        for k in hw_keys:
            if 'photon' in k.lower():
                assert alloc[k] == 4, f"Alpha strike photon should cost 4 (overload): {k}={alloc[k]}"

    def test_aggressive_arms_weapons_standard(self):
        """Aggressive should arm all weapons at standard cost."""
        ship = _make_ship_snapshot()
        template = EAF_TEMPLATE_BY_NAME["aggressive"]
        result = resolve_posture(template, ship)
        alloc = result["allocations"]
        has_weapon_energy = alloc.get("PhaserCap", 0) > 0 or any(
            k.startswith("HW_") for k in alloc
        )
        assert has_weapon_energy, f"Aggressive should arm weapons: {alloc}"

    def test_balanced_has_full_shields(self):
        """Balanced should activate full shields."""
        ship = _make_ship_snapshot()
        template = EAF_TEMPLATE_BY_NAME["balanced"]
        result = resolve_posture(template, ship)
        alloc = result["allocations"]
        assert alloc.get("ActivateShields", 0) >= 2, "Balanced should have full shields"

    def test_defensive_phasers_only(self):
        """Defensive should arm phasers but not heavy weapons."""
        ship = _make_ship_snapshot()
        template = EAF_TEMPLATE_BY_NAME["defensive"]
        result = resolve_posture(template, ship)
        alloc = result["allocations"]
        hw_keys = [k for k in alloc if k.startswith("HW_")]
        assert len(hw_keys) == 0, f"Defensive should NOT arm heavy weapons: {alloc}"
        assert alloc.get("PhaserCap", 0) > 0, "Defensive should arm phasers"

    def test_evasive_no_weapons(self):
        """Evasive should not arm any weapons."""
        ship = _make_ship_snapshot()
        template = EAF_TEMPLATE_BY_NAME["evasive"]
        result = resolve_posture(template, ship)
        alloc = result["allocations"]
        assert alloc.get("PhaserCap", 0) == 0, "Evasive should not arm phasers"
        hw_keys = [k for k in alloc if k.startswith("HW_")]
        assert len(hw_keys) == 0, f"Evasive should NOT arm heavy weapons: {alloc}"
        assert alloc.get("AFC", 0) == 0, "Evasive should not have fire control"

    def test_evasive_high_speed(self):
        """Evasive should allocate high speed."""
        ship = _make_ship_snapshot()
        balanced_result = resolve_posture(EAF_TEMPLATE_BY_NAME["balanced"], ship)
        evasive_result = resolve_posture(EAF_TEMPLATE_BY_NAME["evasive"], ship)
        assert evasive_result["allocations"]["Movement"] > balanced_result["allocations"]["Movement"]

    def test_backward_compat_resolve_template(self):
        """resolve_template() should be an alias for resolve_posture()."""
        ship = _make_ship_snapshot()
        for template in EAF_TEMPLATES:
            assert resolve_template(template, ship) == resolve_posture(template, ship)

    def test_full_shields_postures_reserve_general_reinf(self):
        """Every shields_priority='full' posture must reserve >=2 GeneralReinf.

        Without a pre-allocated GeneralReinf pool, the action mask zeroes all
        REINFORCE_SHIELD_n RL slots (energy_budget.reinf_remaining == 0), making
        the entire shield-ops segment policy-dead: 12k+ PASS_SHIELD_OPS vs 0
        REINFORCE_SHIELD in v20 iter_004 replays. Reserving 2pt before movement
        makes REINFORCE_SHIELD reachable from every posture so the policy can
        use it situationally.
        """
        ship = _make_ship_snapshot()  # Fed CA: ~28pt base + 4 battery
        for template in EAF_TEMPLATES:
            if template.shields_priority != "full":
                continue
            result = resolve_posture(template, ship)
            alloc = result["allocations"]
            assert alloc.get("GeneralReinf", 0) >= 2, (
                f"{template.name}: GeneralReinf={alloc.get('GeneralReinf', 0)} "
                f"(expected >=2 to make REINFORCE_SHIELD_n reachable). "
                f"Full alloc: {alloc}"
            )

    def test_general_reinf_reserved_before_movement(self):
        """Reservation must come from movement, not from weapons/shields.

        Regression guard: if a future refactor re-orders allocation so that
        movement consumes the pool before GeneralReinf gets its 2pt cut, the
        shield-ops action space goes dead again. This test pins the priority
        order — reserving 2pt of GR should reduce movement by ~2pt, not weapons.
        """
        ship = _make_ship_snapshot()
        balanced = EAF_TEMPLATE_BY_NAME["balanced"]
        result = resolve_posture(balanced, ship)
        alloc = result["allocations"]
        # GR is reserved
        assert alloc.get("GeneralReinf", 0) >= 2
        # Weapons priority is "all" — phasers + heavies still funded
        assert alloc.get("PhaserCap", 0) > 0, "Balanced must still arm phasers"
        hw_keys = [k for k in alloc if k.startswith("HW_") and not k.endswith("_fuse")]
        assert len(hw_keys) > 0, "Balanced must still arm heavy weapons"

    def test_balanced_reserves_power(self):
        """BALANCED must reserve >=2 ReservePower so 6E3 (H7.132) fires.

        Parallel of the GeneralReinf fix: handle_reserve_power_delayed
        immediately skips ships where budget.reserve_remaining <= 0, which
        is sourced from EAF allocations["ReservePower"]. With 0 reserved,
        the handler emits zero reserve_power_deployed events even though
        the SoP iterates 6E3 197 times per 3 games (commit 1624ca688).

        BALANCED is the natural slot — phasers + armed HW + adequate
        shields leaves room for a small reactive pool. Per H7.132 the
        reserve can be deployed mid-impulse for shield reinf, tractor
        beams, or weapon charging — exactly the defensive/reactive uses
        a balanced posture wants available.
        """
        ship = _make_ship_snapshot()
        template = EAF_TEMPLATE_BY_NAME["balanced"]
        result = resolve_posture(template, ship)
        alloc = result["allocations"]
        assert alloc.get("ReservePower", 0) >= 2, (
            f"balanced: ReservePower={alloc.get('ReservePower', 0)} "
            f"(expected >=2 so 6E3 handler fires). Full alloc: {alloc}"
        )

    def test_defensive_reserves_power(self):
        """DEFENSIVE must reserve >=2 ReservePower for emergency reinforcement.

        Defensive doctrine: hold heavies, max shield wall, prepare for
        counter-attack. H7.132 reserve_power deployed at 6E3 for shield
        reinforcement and weapon charging is exactly what defensive needs
        to react to incoming fire. Allocate slightly more than balanced
        (3pt) since defensive routes all leftover to GR anyway and a
        deeper reactive pool matters more here.
        """
        ship = _make_ship_snapshot()
        template = EAF_TEMPLATE_BY_NAME["defensive"]
        result = resolve_posture(template, ship)
        alloc = result["allocations"]
        assert alloc.get("ReservePower", 0) >= 2, (
            f"defensive: ReservePower={alloc.get('ReservePower', 0)} "
            f"(expected >=2 for emergency reinf). Full alloc: {alloc}"
        )

    def test_offensive_postures_skip_reserve_power(self):
        """ALPHA_STRIKE / AGGRESSIVE / EVASIVE must NOT reserve power.

        - alpha_strike / aggressive: all-in offensive postures — reserve
          power is dead weight that could have armed another weapon or
          bought a hex of movement.
        - evasive: already routes all leftover to GeneralReinf (no
          weapon spend); ReservePower would just steal from movement,
          which is the posture's entire point.

        Only BALANCED and DEFENSIVE reserve power.
        """
        ship = _make_ship_snapshot()
        for name in ("alpha_strike", "aggressive", "evasive"):
            template = EAF_TEMPLATE_BY_NAME[name]
            result = resolve_posture(template, ship)
            alloc = result["allocations"]
            assert alloc.get("ReservePower", 0) == 0, (
                f"{name}: ReservePower={alloc.get('ReservePower', 0)} "
                f"(expected 0 — offensive/evasive postures should not "
                f"reserve power). Full alloc: {alloc}"
            )


class TestFireTemplateSystem:
    """Tests for fire_templates.py."""
    pass  # Separate test file
