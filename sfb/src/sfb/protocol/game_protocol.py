"""SFB Protocol Layer -- Shared contract between engine and all consumers.

All models are Pydantic v2 BaseModel for serialization, validation, and JSON Schema generation.
Rule references follow the Captain's Master Rulebook (2012) section numbering.
"""
from __future__ import annotations

import base64
import time
from enum import Enum, IntEnum, auto
from typing import Optional

from pydantic import BaseModel, Field, field_serializer, model_validator

# Field names whose direct attribute assignment goes through the mutation
# guard. Construction (``ShipSnapshot(...)``) and ``model_copy(update=...)``
# bypass ``__setattr__`` in Pydantic v2 and are therefore unaffected — only
# external ``ship.facing = X`` writes from scripts/agents/tests are checked.
#
# This set grows one field at a time as each guard is rolled out:
#   - facing            (C3.0 turn rules)
#   - position          (C1.0 movement)
#   - speed             (C2.0 speed determination)
#   - is_destroyed      (D21.0 catastrophic damage)
#   - turn_mode_counter (C3.0 hexes-since-last-turn)
#   - sideslip_counter  (C4.32 hexes-since-last-sideslip)
#   - hets_this_turn    (C6.34 HETs cap per turn)
#   - shields           (D3.0 — list. Wrapped in GuardedList so item-level
#                        writes (shields[i] = X, .append, .pop, etc.) ALSO
#                        go through check_authorized.)
#   - phaser_capacitor  (E2.0 — float, drains on fire, charges in EAF)
_SHIP_SNAPSHOT_GUARDED_FIELDS: frozenset[str] = frozenset({
    "facing", "position", "speed", "is_destroyed",
    "turn_mode_counter", "sideslip_counter", "hets_this_turn",
    "shields", "phaser_capacitor",
})


class TurnPhase(IntEnum):
    """Sequence of Play phases per B2.0 HOW TO PLAY."""
    ENERGY_ALLOCATION = 1      # B3.0
    SPEED_DETERMINATION = 2    # B2.0 step 2
    SENSOR_LOCKON = 3          # D6.1 Sensors
    INITIAL_ACTIVITY = 4       # B2.0 step 4
    IMPULSE_PROCEDURE = 5      # B2.0 step 5 (32 impulses)
    FINAL_ACTIVITY = 6         # B2.0 step 6
    RECORD_KEEPING = 7         # B2.0 step 7
    SELF_DESTRUCTION = 8       # D5.1 Self-Destruction (phase 3 in sequence)


class ImpulseSubPhase(IntEnum):
    """Sub-phases within each impulse per B2.0."""
    MOVEMENT = 1               # C1.0 Movement
    ACTIVITY = 2               # Various activities
    DIRECT_FIRE = 3            # E0.0 Direct-Fire Weapons
    POST_COMBAT = 4            # D0.0 Combat resolution


class ActionType(Enum):
    """All possible player actions. Section references in comments."""
    # Energy Allocation (B3.0, H0.0)
    SUBMIT_EAF = auto()
    # Movement (C0.0)
    MOVE_FORWARD = auto()       # C1.1
    MOVE_BACKWARD = auto()      # C1.1 Reverse movement (speed must be 0)
    BREAK_TO_ZERO = auto()      # C3.5 Initiate reversal — costs breaking energy from EAF
    TURN_LEFT = auto()          # C3.0 Turning
    TURN_RIGHT = auto()         # C3.0 Turning
    SIDESLIP_LEFT = auto()      # C4.0 Sideslip
    SIDESLIP_RIGHT = auto()     # C4.0 Sideslip
    HIGH_ENERGY_TURN = auto()   # C6.0 High Energy Turns
    EMERGENCY_DECEL = auto()    # C8.0 Emergency Deceleration
    ZERO_ENERGY_TURN = auto()   # C5.13 Zero-energy turn (impulse 32 only)
    HOLD_POSITION = auto()      # C1.0 Decline optional movement sub-step
    # Combat (D0.0, E0.0)
    FIRE_WEAPON = auto()        # E0.0 Direct-Fire Weapons
    HOLD_FIRE = auto()          # Tactical choice
    SUBMIT_FIRE_DECISIONS = auto()  # Compound: all weapon fire orders for one ship
    # Seeking Weapons (F0.0)
    LAUNCH_DRONE = auto()       # FD0.0 Drones
    LAUNCH_PLASMA = auto()      # FP0.0 Plasma Torpedoes
    ASSIGN_RELOAD = auto()      # FD2.42/FP10.3 Reload Assignment (Initial Activity)
    # Ship Systems (G0.0)
    REINFORCE_SHIELD = auto()   # D3.0 Shields
    DROP_SHIELD = auto()        # D3.0 Shields
    RAISE_SHIELD = auto()       # D3.0 Shields
    ACTIVATE_TRACTOR = auto()   # G7.0 Tractor Beams
    USE_TRANSPORTER = auto()    # G8.0 Transporters
    # Damage Allocation (D4.0)
    SELECT_DAC_HIT = auto()     # D4.0 Damage Allocation
    # Shuttle Operations (G9.0)
    LAUNCH_SHUTTLE = auto()     # G9.0 Shuttle Operations
    # Probes (G5.0)
    LAUNCH_PROBE = auto()       # G5.0 Probe Launch
    # Wild Weasels (J3.0)
    LAUNCH_WILD_WEASEL = auto() # J3.0 Wild Weasel Launch
    # Boarding Parties (D7.0)
    INITIATE_BOARDING = auto()  # D7.0 Boarding Party Operations
    # Damage Control (D9.0)
    ATTEMPT_REPAIR = auto()     # D9.0 Damage Control
    # Chaff (D11.0)
    DEPLOY_CHAFF = auto()       # D11.0 Chaff Countermeasures
    # Catastrophic (D21.0)
    LAUNCH_ESCAPE_PODS = auto() # D21.0 Catastrophic Damage Evacuation
    # Anti-Drone Fire (F2.41, 6D3)
    FIRE_ADD = auto()               # F2.41 Fire ADD at drone (reactive or 6D3)
    FIRE_PHASER_AT_DRONE = auto()   # F2.41 Fire phaser at drone (6D3)
    FIRE_PHASER_AT_PLASMA = auto()  # FP4.0 Fire phaser at incoming plasma (6D3 / 6A3.03)
    HOLD_ANTIDRONE = auto()         # Decline anti-drone fire opportunity
    # Reserve Power (H7.0)
    ALLOCATE_RESERVE_DELAYED = auto()  # H7.132 Delayed reserve allocation (6E3)
    RESERVE_SHIELD_REINF = auto()      # H7.134 Reserve → shield reinforcement (per-hit)
    # Descriptive pass/decline actions for optional phases
    PASS = auto()                      # Generic pass — no action this decision point
    PASS_SHIELD_OPS = auto()           # D3.5 Decline shield operations (no reinforce/drop/raise)
    PASS_FIRE_CONTROL = auto()         # D6.6 Decline fire control mode change
    PASS_EMERGENCY_DECEL = auto()      # C8.0 Decline emergency deceleration
    # Cloaking Device (G13.0) — Romulan/Orion only
    ACTIVATE_CLOAK = auto()            # G13.14 Activate cloaking device (begins fade-in)
    DEACTIVATE_CLOAK = auto()          # G13.15 Deactivate cloaking device (begins fade-out)
    PASS_CLOAK = auto()                # Decline cloak operations this impulse
    # Expanding Sphere Generator (G23.0) — Lyran/LDR/WYN/Orion only
    ACTIVATE_ESG = auto()              # G23.31 Announce ESG release (fires 4 impulses later)
    DEACTIVATE_ESG = auto()            # G23.47 Voluntarily drop an active ESG field
    # Tholian Web Caster (E12.0/G10.0) — Tholian only
    CAST_WEB = auto()                  # E12.42 Fire web caster at a line of target hexes (6D3.02)


class UnitType(IntEnum):
    """Unit categories per A3.23.

    'The term "unit" includes ships, seeking weapons, and shuttlecraft.'

    Maps to SFBOL ExpendableType.java constants:
        DRONE=1, PLASMA=2, SHUTTLE=3, TBOMB=4, MINE=5, OTHER=6
    Extended with SHIP (default) and FIGHTER for completeness.
    """
    SHIP = 0        # Starships (default)
    DRONE = 1       # Drones / seeking weapons (FD0.0)
    PLASMA = 2      # Plasma torpedoes (FP0.0)
    SHUTTLE = 3     # Shuttlecraft (G9.0)
    FIGHTER = 4     # Fighters and PFs (J0.0)
    MINE = 5        # T-bombs and mines (M0.0)
    PROBE = 6       # Probes (G5.0)
    WILD_WEASEL = 7 # Wild weasel decoys (J3.0)


class BoxStatus(IntEnum):
    """System box status values -- maps to SSD.java constants (lines 241-246)."""
    UNDEFINED = -1       # SSDBox_Undefined
    UNDAMAGED = 1        # SSDBox_Undamaged
    DESTROYED = 2        # SSDBox_Destroyed
    REPAIRED_AS = 3      # SSDBox_RepairedAs
    SELECTED = 4         # SSDBox_Selected
    UNUSED_REFIT = 5     # SSDBox_UnusedRefit


class FiringArc(IntEnum):
    """Firing arc bitmask values -- maps to SSD.java constants (lines 247-286).
    Per D2.0 FIRING ARCS. Combine with bitwise OR for composite arcs."""
    NO_ARC = 0
    RIGHT_FRONT = 1          # RF
    RIGHT = 2                # R
    RIGHT_REAR = 4           # RR
    LEFT_REAR = 8            # LR
    LEFT = 16                # L
    LEFT_FRONT = 32          # LF
    FRONT_HALF = 64          # FH (special)
    REAR_HALF = 128          # RH (special)
    # Composite arcs (pre-computed)
    FRONT = 33               # RF + LF  (SSD.java line 279: FRONT_ARC = 33)
    FRONT_EXTENDED = 51      # RF + LF + R + L
    REAR = 12                # RR + LR  (SSD.java line 281: REAR_ARC = 12)
    REAR_EXTENDED = 30       # RR + LR + R + L
    RIGHT_SIDE = 7           # RF + R + RR
    LEFT_SIDE = 56           # LF + L + LR
    FULL = 255               # All arcs


class Facing(IntEnum):
    """Ship facing directions on hex grid. 6 facings, A-F.
    Per C1.2 FACING. A=North, proceeding clockwise."""
    A = 0  # North
    B = 1  # Northeast
    C = 2  # Southeast
    D = 3  # South
    E = 4  # Southwest
    F = 5  # Northwest


class GameClock(BaseModel):
    """Current position in the Sequence of Play. Per B2.0."""
    turn: int = Field(ge=1, description="Current turn number (1-indexed)")
    impulse: int = Field(default=0, ge=0, le=32, description="Current impulse (0=pre-impulse phase, 1-32)")
    phase: TurnPhase = Field(default=TurnPhase.ENERGY_ALLOCATION)
    sub_phase: Optional[ImpulseSubPhase] = Field(default=None, description="Set during impulse procedure")


class HexCoordSnapshot(BaseModel):
    """Hex coordinate for serialization."""
    q: int
    r: int


class ShipSnapshot(BaseModel):
    """Serialized ship state for protocol exchange.

    Covers all unit types per A3.23: ships, seeking weapons, shuttles, etc.
    The unit_type field distinguishes them (defaults to SHIP).

    Mutation guard
    --------------
    ``__setattr__`` is overridden to call ``mutation_guard.check_authorized``
    for any field listed in ``_SHIP_SNAPSHOT_GUARDED_FIELDS`` (currently just
    ``facing``, expanding to position/speed/shields/etc.). Direct attribute
    writes from scripts/agents/tests are checked; in WARN mode the write
    still succeeds and the violation is logged, in STRICT mode the write
    raises ``MutationGuardViolation``.

    Pydantic v2 ``__init__`` and ``model_copy(update=...)`` set fields via
    ``object.__setattr__`` and bypass our override entirely — the engine's
    write-back path (``state.ships[id] = snap.model_copy(update={...})``)
    is unaffected without any wrapping needed.

    See ``sfb.engine.mutation_guard`` for the ``engine_authorized()`` /
    ``bootstrap_authorized()`` context managers that grant permission.
    """

    ship_id: str
    owner_id: str
    ship_class: str
    faction: str = ""
    counter_type: str = ""
    unit_type: UnitType = Field(default=UnitType.SHIP, description="Unit category per A3.23")
    display_name: str = Field(default="", description="Custom display name; defaults to ship_id if empty")
    position: HexCoordSnapshot
    facing: Facing
    speed: int = Field(ge=0, le=64)
    effective_speed: int = Field(default=0, ge=0, description="Effective speed (C2.43): practical + erratic + terrain")
    maneuver_rate: int = Field(default=0, ge=0, description="Maneuver rate (C2.43): practical + HET/braking/tactical/erratic")
    pseudo_speed: int = Field(default=0, ge=0, description="Pseudo speed (C2.43): for combined/towed units")

    # Shields: current / max per shield 1-6
    shields: list[int] = Field(default_factory=lambda: [0]*6, description="Current shield strength, indices 0-5")
    shields_max: list[int] = Field(default_factory=lambda: [0]*6, description="Maximum shield strength")
    # Shield power mode for this turn (derived from EAF ActivateShields allocation)
    # 'full' = full power (SSD max), 'min' = minimum (capped at 5 each), 'none' = unpowered
    shield_mode: str = Field(default="full", description="Shield power level: full | min | none")

    # Hull (None = fog-of-war hidden from enemy)
    forward_hull: int | None = Field(default=0, description="Forward hull boxes remaining (None=hidden)")
    forward_hull_max: int | None = Field(default=0, description="Forward hull boxes total (None=hidden)")
    rear_hull: int | None = Field(default=0, description="Rear hull boxes remaining (None=hidden)")
    rear_hull_max: int | None = Field(default=0, description="Rear hull boxes total (None=hidden)")

    # Power systems (None = fog-of-war hidden from enemy)
    warp_power: int | None = Field(default=0, description="Warp engine boxes remaining (None=hidden)")
    warp_power_max: int | None = Field(default=0, description="Warp engine boxes total (None=hidden)")
    impulse_power: int | None = Field(default=0, description="Impulse engine boxes remaining (None=hidden)")
    impulse_power_max: int | None = Field(default=0, description="Impulse engine boxes total (None=hidden)")
    apr_power: int | None = Field(default=0, description="APR (reactor) boxes remaining (None=hidden)")
    apr_power_max: int | None = Field(default=0, description="APR (reactor) boxes total (None=hidden)")
    battery: int | None = Field(default=0, description="Battery boxes remaining (None=hidden)")
    battery_max: int | None = Field(default=0, description="Battery boxes total (None=hidden)")

    # Phaser capacitor pool (E2.0) (None = fog-of-war hidden from enemy)
    phaser_capacitor: float | None = Field(default=0.0, description="Current phaser capacitor charge (None=hidden)")
    phaser_capacitor_max: float | None = Field(default=0.0, description="Maximum phaser capacitor capacity (None=hidden)")

    # Fire control (D6.6) — budget-derived, own ship only (None = hidden from enemy)
    afc: float | None = Field(default=0.0, description="Active fire control energy allocated this turn (D6.631, None=hidden)")

    # Reserve power (H7.0) — budget-derived, own ship only (None = hidden from enemy)
    reserve_power: float | None = Field(default=0.0, description="Reserve power allocated this turn (H7.0, None=hidden)")
    reserve_remaining: float | None = Field(default=0.0, description="Reserve power not yet spent mid-turn (None=hidden)")

    # Weapons
    weapons_status: list[dict] = Field(default_factory=list, description="Weapon systems [{name, count, operational}]")
    weapons_detail: list[dict] = Field(
        default_factory=list,
        description="Individual weapons [{weapon_id, name, designation, arc, operational, armed_mode, arming_turn, fuse_type}]. "
                    "fuse_type (E4.31): 'STD'|'PROX'|None — declared when torpedo is armed, locked until fired",
    )

    # Key systems (None = fog-of-war hidden from enemy)
    bridge: int | None = Field(default=0, description="Bridge boxes remaining (None=hidden)")
    bridge_max: int | None = Field(default=0, description="Bridge boxes total (None=hidden)")
    is_uncontrolled: bool = Field(default=False, description="G2.0: all bridge boxes destroyed")
    is_tractored: bool = Field(default=False, description="G7.9: ship held in tractor beam")
    tractored_by: str = Field(default="", description="G7.9: ship_id of tractor holder")
    center_hull: int = Field(default=0, description="G3.23: center hull boxes remaining")
    center_hull_max: int = Field(default=0, description="G3.23: center hull boxes total")
    damage_control: int | None = Field(default=0, description="Damage control boxes remaining (None=hidden)")
    damage_control_max: int | None = Field(default=0, description="Damage control boxes total (None=hidden)")
    dc_repair_points: int = Field(default=0, description="Total repair points from surviving DC boxes (sum of designations)")
    dc_repair_points_max: int = Field(default=0, description="Total repair points at full strength")
    scanners: int | None = Field(default=0, description="Scanner boxes remaining (None=hidden)")
    scanners_max: int | None = Field(default=0, description="Scanner boxes total (None=hidden)")
    scanner_rating: int = Field(default=0, description="Current scanner rating (highest surviving box designation)")
    scanner_rating_max: int = Field(default=0, description="Scanner rating at full strength")
    sensor_rating: int = Field(default=0, description="Current sensor rating (highest surviving sensor box designation)")
    sensor_rating_max: int = Field(default=0, description="Sensor rating at full strength")
    lab_count: int = Field(default=0, description="Lab boxes remaining")
    lab_count_max: int = Field(default=0, description="Lab boxes total")
    shuttle_bays: int = Field(default=0, description="Shuttle bays remaining")
    shuttle_bays_max: int = Field(default=0, description="Shuttle bays total")
    probe_launched: bool = Field(default=False, description="G5.0: Probe box has been used (one-shot)")
    shuttle_type: str = Field(default="admin", description="J3.0: Shuttle type (admin/wild_weasel) for shuttle units")

    # Shield reinforcement tracking (D3.0) -- temporary per-turn bonus
    shield_reinforcement: list[int] = Field(
        default_factory=lambda: [0]*6,
        description="Per-shield reinforcement from EAF (D3.0), cleared at turn end",
    )

    # Shield drop mechanics (D3.5) -- dropped shields must remain down 8 impulses minimum
    shields_dropped: dict[int, int] = Field(
        default_factory=dict,
        description="Maps shield face (0-5) to impulse number when dropped; empty = no drops",
    )

    # General Reinforcement (D3.0) -- pool that is LOST when any shield drops
    # Distinct from specific_reinforcement which is per-shield and persists
    general_reinforcement: int = Field(
        default=0,
        ge=0,
        description="General Reinforcement pool (D3.0); lost when any shield drops",
    )

    # Specific Reinforcement (D3.0) -- per-shield, persists even if general lost
    specific_reinforcement: list[int] = Field(
        default_factory=lambda: [0]*6,
        description="Per-shield specific reinforcement (D3.0); persists after general reinforcement lost",
    )

    # C6.0 Tumbling
    is_tumbling: bool = Field(default=False, description="C6.54: ship is tumbling from HET breakdown")
    tumble_heading: int | None = Field(default=None, description="C6.551: locked movement direction (0-5) during tumbling")

    # C3.5 Reverse movement — breaking and reversing
    speed_history: list[int] = Field(default_factory=list, description="Last ≤8 impulse speeds, oldest first (C12.371 for breaking cost)")
    reverse_movement: bool = Field(default=False, description="C3.5: persistent flag set on BREAK_TO_ZERO, cleared on forward movement")

    # Hard wall escape mechanics — tracking when ships are stuck at ±3 hex boundary
    consecutive_stuck_impulses: int = Field(default=0, description="Count of impulses in a row where movement was clamped at wall")
    last_allocated_breaking_speed: int = Field(default=0, description="Breaking speed allocated in last EAF phase (used for reward logic)")

    # Soft-edge anti-camping protocol — turn-level detector
    edge_stuck_counter: int = Field(default=0, description="End-of-turn counter: ticks +1 per turn the ship is in edge band AND not closing on any enemy. Resets on closure or leaving edge.")
    prev_min_enemy_range: int | None = Field(default=None, description="Min hex range to any live enemy at end of previous turn; used to detect closure for re-engage protocol")
    must_force_re_engage: bool = Field(default=False, description="When True, next-turn EAF mask requires breaking and next movement impulse forces a free HET toward map center")

    # Ship properties
    size_class: int = Field(default=3, description="Ship size class per B3.3 (1-5)")
    disruptor_max_range: int | None = Field(default=None, description="E3.32: Max effective disruptor range per Annex #8A (None = use size_class default)")

    # Ship costs (derived from size class and properties)
    movement_cost: float = Field(default=1.0, description="Energy cost per hex of movement (C2.0)")
    shield_cost_full: float = Field(default=0.0, description="Full shield activation cost")
    shield_cost_min: float = Field(default=0.0, description="Minimum shield activation cost (#5 only)")

    # Movement tracking
    turn_mode_counter: int = Field(default=0, description="Hexes moved since last turn (C3.0 turn mode)")
    turn_mode: str = Field(default="C", description="Turn mode letter (AA-F) per C3.0")
    turn_mode_required: int = Field(default=0, description="Hexes required between turns at current speed")
    sideslip_counter: int = Field(default=0, description="Hexes moved since last sideslip (C4.32, slip mode 1)")
    moves_this_impulse: int = Field(default=0, description="Movement actions executed this impulse (for legal action validation)")
    moved_this_turn: bool = Field(default=False, description="Whether ship has moved at all this turn (for C5.13 ZET eligibility)")

    # Electronic warfare (D6.32 — publicly announced during Sensor Lock-On)
    ecm: int = Field(default=0, description="ECM energy allocated (D6.32)")
    eccm: int = Field(default=0, description="ECCM energy allocated (D6.32)")
    allocated_breaking_speed: int = Field(default=0, description="Speed allocated for breaking this turn (C3.5). For BREAK_TO_ZERO action planning.")
    has_lock_on: dict[str, bool] = Field(default_factory=dict, description="Lock-on status per target ship_id (D6.11)")
    lock_on_failed_targets: dict[str, bool] = Field(default_factory=dict, description="D6.12: targets where lock-on failed this turn")

    # SSD box-level damage for visual rendering
    destroyed_boxes: list[int] = Field(default_factory=list, description="box_id indices of destroyed boxes on SSD")
    repaired_boxes: list[int] = Field(default_factory=list, description="box_id indices of repaired boxes on SSD")

    is_destroyed: bool = False
    # C7.0 — set once the ship completes a disengagement attempt (8 impulses
    # of speed advantage maintained without being fired upon). A disengaged
    # ship has left the battle: check_victory treats it like is_destroyed
    # for victory purposes, the action mask presents no actions, and fire
    # validation rejects it as a target. Distinct from is_destroyed so
    # post-game analysis can tell "killed" from "fled" — and so D5.0/D21.0
    # explosion damage doesn't fire on disengagement (the ship is gone,
    # not exploded).
    is_disengaged: bool = False

    # D7.0 Boarding parties
    boarding_parties: int = Field(default=0, description="Available boarding parties")
    boarding_parties_committed: int = Field(default=0, description="Boarding parties in operations")

    # D9.0 Damage control
    damage_control_rating: int = Field(default=0, description="Repair points per turn")

    # D11.0 Chaff
    chaff_remaining: int = Field(default=0, description="Chaff packs available")

    # D23.0 Shock
    shock_level: int = Field(default=0, description="Current shock level (0=none, 1-3=severity)")

    # D21.0 Catastrophic
    catastrophic_triggered: bool = Field(default=False, description="Ship has taken catastrophic damage")

    # D4.0 EMP System
    emp_disabled: bool = Field(default=False, description="D4.0: Ship affected by EMP (blocks fire control adjustments)")

    # D5.0 / D21.0 catastrophic-explosion strength. Populated at the moment a
    # ship's hull is depleted (action_system.py::_resolve_fire writes the
    # computed `cat_result.explosion_damage` here before the 6D5.01 / 6A3.07
    # segment handlers read it for proximity damage). Without this field the
    # D5.0 handler defaults to 0 and ships in the blast radius take no damage
    # despite the catastrophic_damage event reporting non-zero values
    # (replay ep000140_step48262, 2026-06-03).
    explosion_strength: int = Field(default=0, description="D5.0: catastrophic explosion strength used by 6D5.01 / 6A3.07")

    # G13.0 Cloaking Device — Romulan + Orion (G15.3). State machine:
    # off → fade_in → active → fade_out → off. While `cloak_state != "off"`
    # the ship cannot fire (G13.13) and cannot be tractored (G7.99).
    # Opponents lose lock-on once `cloak_state == "active"` (G13.32).
    cloak_state: str = Field(default="off", description="G13.0 cloak state: off | fade_in | active | fade_out")
    cloak_impulses: int = Field(default=0, description="G13.36: impulses elapsed in current cloak state")

    # G23.0 Expanding Sphere Generators — Lyran/LDR/WYN/Orion only.
    # One dict per ESG box on the SSD (G23.11); schema documented in
    # sfb.rules_g.esg. Empty list = ship has no ESGs.
    esg_systems: list[dict] = Field(
        default_factory=list,
        description="G23.0 ESG generators [{esg_id, operational, capacitor, "
                    "pending_release_g, pending_radius, pending_energy, "
                    "active, radius, strength, activated_g, activated_turn, "
                    "dropped_g}]",
    )
    cloak_just_decloaked_turn: int = Field(default=-1, description="G13.36: turn the ship decloaked; -1 = never")

    # E12.0 Web Casters — Tholian only. One dict per Web Caster SSD box
    # (E12.11, box kind 50); schema documented in sfb.rules_g.web.
    # Empty list = ship has no web casters.
    web_caster_systems: list[dict] = Field(
        default_factory=list,
        description="E12.0 web casters [{caster_id, operational, "
                    "stored_energy, fired_turn}]",
    )

    # Crew
    crew_units: int = Field(default=0, description="Total crew units")
    crew_casualties: int = Field(default=0, description="Crew units lost")

    # C8.0 / C6.0 Maneuverability and HET tracking
    turn_mode_type: int = Field(default=0, description="Ship maneuverability class per C8.0 (0=Normal, 1=X-Ship, 2=Nimble, 3=Freighter, 4=WynAux)")
    het_bonuses_left: int = Field(default=1, description="Remaining HET bonuses this turn")
    hets_this_turn: int = Field(default=0, description="C6.34: HETs performed this turn")
    post_het_hexes: int = Field(default=99, description="C6.36/C6.38: hexes moved since last HET (99 = no HET yet)")
    # C6.5 HET breakdown / first-HET bonus tracking (task #30):
    # surfaces ShipState fields so RL policies + LLM specialists can
    # reason about whether a HET will likely succeed (die >= breakdown_number
    # = breakdown; first HET of the game gets +1 to breakdown threshold).
    breakdown_number: int = Field(
        default=6,
        description="C6.5: die roll at or above which a HET causes warp breakdown",
    )
    first_het_ever: bool = Field(
        default=True,
        description="C6.52: True iff the ship has not yet performed any HET this game (first HET gets +1 bonus to breakdown_number)",
    )
    # Follow-up to task #30: surface the remaining C6.x precondition
    # state so RL/LLM policies see honest legality info. These fields
    # live on ShipState; before this change the snapshot defaulted them
    # and the C6.31 / C6.33 / C6.37 preconditions were invisible to
    # everything reading from the snapshot (action_mask, LLM specialists,
    # COA enumerator).
    post_sideslip_hexes: int = Field(
        default=99,
        description="C6.37: hexes moved since last sideslip (99 sentinel = no sideslip yet this turn). HET requires >=4.",
    )
    hexes_moved_this_turn: int = Field(
        default=0,
        description="C6.33: total hexes moved this turn. HET requires >=1 (cannot HET on first movement impulse).",
    )
    accelerated_this_impulse: bool = Field(
        default=False,
        description="C6.31: True iff a speed change took effect this impulse. HET is blocked on the acceleration impulse.",
    )

    # ─── Mutation guard hook ─────────────────────────────────────────
    # C3.0/C6.0 + future guards: direct attribute writes to fields listed in
    # _SHIP_SNAPSHOT_GUARDED_FIELDS go through check_authorized. Pydantic v2
    # __init__ / model_copy / model_validate all set fields via
    # object.__setattr__ and bypass this override — only literal
    # ``ship.<field> = value`` triggers the guard. This is intentional: the
    # engine constructs new snapshots via model_copy(update={...}) inside
    # authorized rule code, and that path stays fast.
    def __setattr__(self, name, value):
        if name in _SHIP_SNAPSHOT_GUARDED_FIELDS:
            from sfb.engine.mutation_guard import GuardedList, check_authorized
            check_authorized(name)
            # If the user passed a raw list for shields, wrap it back into
            # a GuardedList so item-level mutations remain caught.
            if name == "shields" and not isinstance(value, GuardedList):
                value = GuardedList(value, _guard_field_path="shields")
        super().__setattr__(name, value)

    # ─── shields list guard ──────────────────────────────────────────
    # D3.0 shields is a list. Item-level mutation (shields[i] = X) does
    # NOT go through __setattr__ above — it calls list.__setitem__ on
    # the contained list. We wrap the list in a GuardedList subclass
    # whose __setitem__ / append / extend / pop call
    # check_authorized("shields"). This validator runs at construction
    # AND after every validation pass.
    @model_validator(mode="after")
    def _wrap_shields_with_guard(self):
        from sfb.engine.mutation_guard import GuardedList
        if not isinstance(self.shields, GuardedList):
            # Use object.__setattr__ to bypass the scalar guard above —
            # this is the initial wrap, not a user write.
            object.__setattr__(
                self, "shields", GuardedList(self.shields, _guard_field_path="shields")
            )
        return self

    def model_copy(self, *, update=None, deep=False):
        """Override to re-wrap shields after copy.

        ``BaseModel.model_copy`` bypasses validators for performance — the
        new instance ends up with whatever was in ``update`` (potentially
        a raw list). We re-wrap shields so item-level writes on the copy
        still hit the guard. The wrap itself uses ``object.__setattr__``
        so it doesn't trigger a guard violation.
        """
        copied = super().model_copy(update=update, deep=deep)
        from sfb.engine.mutation_guard import GuardedList
        if not isinstance(copied.shields, GuardedList):
            object.__setattr__(
                copied,
                "shields",
                GuardedList(copied.shields, _guard_field_path="shields"),
            )
        return copied


class HexMapSnapshot(BaseModel):
    """Serialized hex map state."""
    width: int
    height: int
    origin_offset_q: int = Field(default=0, description="S1.43 floating map: cumulative column offset")
    origin_offset_r: int = Field(default=0, description="S1.43 floating map: cumulative row offset")
    ships: dict[str, HexCoordSnapshot] = Field(default_factory=dict)
    terrain: list[dict] = Field(default_factory=list)


class ScenarioSnapshot(BaseModel):
    """Serialized scenario metadata."""
    scenario_id: str
    name: str
    rulebook_ref: str = Field(default="", description="e.g. 'S1.0' for Cadet's Game")
    max_turns: int = Field(default=20)


class GameStateSnapshot(BaseModel):
    """Serializable game state -- the universal exchange format.
    This is the complete state needed to reconstruct a game at any point."""
    clock: GameClock
    ships: dict[str, ShipSnapshot]
    hex_map: HexMapSnapshot
    scenario: ScenarioSnapshot
    rng_state: Optional[bytes] = Field(default=None, description="Serialized RNG for replay")

    @field_serializer("rng_state")
    @classmethod
    def _serialize_rng_state(cls, v: bytes | None, _info: object) -> str | None:
        """Base64-encode rng_state bytes for JSON serialization."""
        if v is None:
            return None
        return base64.b64encode(v).decode("ascii")


class PlayerAction(BaseModel):
    """Universal action format submitted by any player type.
    All actions go through ActionValidator before affecting GameState."""
    player_id: str
    ship_id: str
    action_type: ActionType
    params: dict = Field(default_factory=dict, description="Action-specific parameters")
    timestamp: float = Field(default_factory=time.time)


class ActionSubmission(BaseModel):
    """What agents/UI submit via GameAPI.submit_action().

    The Judge validates that:
    - observation_id matches current_observation_id (prevents stale actions)
    - action_type is in legal_actions for this ship (right now)

    Pydantic validates the schema automatically.
    """
    observation_id: str = Field(
        description="Must match current_observation_id from the observation sent to agent"
    )
    player_id: str
    ship_id: str
    action_type: str  # String, Pydantic converts via validator
    params: dict = Field(default_factory=dict, description="Action-specific parameters")

    @property
    def action_enum(self) -> ActionType:
        """Convert string action_type to ActionType enum."""
        try:
            return ActionType[self.action_type]
        except KeyError:
            raise ValueError(f"Invalid action_type: {self.action_type}")


class GameEvent(BaseModel):
    """Universal event record for logging and replay.
    Every state change produces a GameEvent for the event log."""
    event_id: int
    clock: GameClock
    event_type: str = Field(description="e.g. 'weapon_fired', 'ship_moved', 'damage_applied'")
    source_ship_id: Optional[str] = None
    target_ship_id: Optional[str] = None
    data: dict = Field(default_factory=dict)
    dice_rolls: list[int] = Field(default_factory=list, description="All dice rolls consumed during this event")
    state_delta: dict = Field(default_factory=dict, description="Before/after for affected ship state")
    decision_id: Optional[str] = Field(default=None, description="Links to DecisionRecord for ML telemetry")


class TurnOrders(BaseModel):
    """Complete turn orders for one player/ship, SFB board-game style.

    Pre-loaded orders consumed by segment handlers during impulse execution.
    Supports both human-readable shorthand and JSON formats.
    """
    player_id: str
    ship_id: str = ""
    eaf: dict = Field(default_factory=dict, description="Energy allocation categories and amounts")
    speed_plot: list[list[int]] = Field(default_factory=list, description="[[speed, impulse]] speed change schedule")
    fire_plan: dict[str, list[dict]] = Field(
        default_factory=dict,
        description="impulse_str -> [{weapon, target, mode}] fire orders per impulse",
    )
    activity_plan: dict[str, list[dict]] = Field(
        default_factory=dict,
        description="impulse_str -> [{action, params}] activity orders per impulse",
    )
    movement_plan: dict[str, list[str]] = Field(
        default_factory=dict,
        description="impulse_str -> [action_names] movement orders per impulse",
    )


class EventSummary(BaseModel):
    """Enriched GameEvent with decision linkage and analysis data.

    Used in ResultsBatch to provide structured, enrichable event details.
    """
    event_id: int = 0
    clock: GameClock = Field(default_factory=lambda: GameClock(turn=1))
    event_type: str = ""
    source_ship_id: Optional[str] = None
    target_ship_id: Optional[str] = None
    data: dict = Field(default_factory=dict)
    segment_code: str = Field(default="", description="Segment code where event occurred")
    rule_refs: list[str] = Field(default_factory=list, description="Applicable rulebook references")
    dice_rolls: list[int] = Field(default_factory=list, description="Dice rolls consumed")
    dice_probabilities: dict = Field(default_factory=dict, description="P(hit), expected value, etc.")
    caused_by_decision_id: Optional[str] = Field(default=None, description="Decision emission that caused this event")


class StateDelta(BaseModel):
    """Per-ship state diff: {field: (before, after)} for changed fields."""
    ship_id: str
    changes: dict[str, list] = Field(
        default_factory=dict,
        description="Field name → [before_value, after_value]",
    )


class RewardSignal(BaseModel):
    """Immediate + shaped reward for RL consumers."""
    immediate: float = Field(default=0.0, description="Raw step reward")
    shaped: float = Field(default=0.0, description="Shaped composite reward")
    breakdown: dict[str, float] = Field(default_factory=dict, description="Per-component reward breakdown")
    feedback: Optional[dict] = Field(default=None, description="Full VerifiableFeedback as dict, at RICH+ depth")


class ResultsBatch(BaseModel):
    """Aggregated structured response: what happened since the player's last decision.

    Provides enriched events, state deltas, reward signals, and temporal bounds.
    This is the canonical 'what happened' response for AI/ML consumers.
    """
    player_id: str
    ship_id: str = ""
    decision_id: Optional[str] = Field(default=None, description="Decision emission this batch responds to")
    events: list[EventSummary] = Field(default_factory=list, description="Enriched events since last decision")
    state_deltas: list[StateDelta] = Field(default_factory=list, description="Per-ship state diffs")
    reward: RewardSignal = Field(default_factory=RewardSignal)
    clock_start: Optional[GameClock] = Field(default=None, description="Clock at batch start")
    clock_end: Optional[GameClock] = Field(default=None, description="Clock at batch end")
    upcoming_segment: str = Field(default="", description="Next segment code for context")


class Observation(BaseModel):
    """Fog-of-war filtered view for a specific player.
    This is what a player agent sees -- never the full GameState."""
    player_id: str
    visible_state: GameStateSnapshot
    legal_actions: list[ActionType]
    observation_id: str = Field(
        default_factory=lambda: f"obs-{int(time.time()*1000)}",
        description="Unique ID for this observation (for versioning/validation in action submission)"
    )
    phase_context: dict = Field(default_factory=dict, description="Phase-specific info for decision-making")
    segment_code: str = Field(default="", description="Current impulse segment code (e.g. '6D1.02')")
    emission: Optional[dict] = Field(default=None, description="Judge DecisionEmission as dict, if available")
    results: Optional[ResultsBatch] = Field(default=None, description="ResultsBatch from previous decision, if available")
