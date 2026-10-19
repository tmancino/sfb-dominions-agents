"""Ship state model -- complete state of a ship during gameplay.

Per R0.0 EMPIRES, BACKGROUND, AND STARSHIP DATA.
Includes position, movement, systems (SSD), energy, and damage history.

ShipState.damage_history persists across games for campaign carry-over.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from sfb.ship.ssd import SSDState


@dataclass
class ShipState:
    """Complete state of a single ship during gameplay.

    Attributes:
        ship_id: Unique identifier for this ship instance.
        owner_id: Player or AI owner identifier.
        ship_class: Ship class name (e.g., "CA", "DD", "DN").
        position: Hex coordinates as (q, r) tuple. Protocol layer handles
            HexCoord conversion.
        facing: Ship facing 0-5 for directions A-F per C1.2.
        speed: Current speed in hexes per turn.
        speed_plot: Planned speed changes as list of (speed, impulse) tuples.
            Maps to SpeedPlot.java SpeedImpulse entries.
        turn_mode_counter: Hexes moved since last turn, for turn mode tracking.
        turn_mode_type: Ship maneuverability type per C8.0.
            0=Normal, 1=X-Ship, 2=Nimble, 3=Freighter, 4=WynAux
            (from SpeedPlot.java constants).
        ssd: Ship System Display state with all system boxes.
        shields: Remaining strength for shields 1-6 per D3.0.
        is_destroyed: Whether the ship has been destroyed.
        damage_history: Persistent damage log for campaign carry-over.
        het_bonuses: Total HET bonuses per turn (1 normal, 2 nimble/X, 3 nimble+X or Orion X).
        het_bonuses_left: Remaining HET bonuses this turn.
        breakdown_number: Die roll at or above which HET causes warp engine breakdown.
            Stored as the low end of the breakdown range (e.g. 5 means "5-6").
            Default 6 per SFBShipGamePieceAttributes.java.
        ssd_notes: SSD miscellaneous notes (e.g. ["N"] for nimble, ["X"] for X-ship).
        race: Ship race/empire identifier (e.g. "FED", "ORION").
        moves_this_impulse: Count of moves executed this impulse.
        moved_this_turn: Whether the ship has moved at all this turn.
        total_moves_this_turn: Total movement actions this turn.
    """
    ship_id: str
    owner_id: str
    ship_class: str
    position: tuple[int, int] = (0, 0)
    facing: int = 0
    speed: int = 0
    speed_plot: list[tuple[int, int]] = field(default_factory=list)
    turn_mode_counter: int = 0
    turn_mode_type: int = 0
    ssd: SSDState = field(default_factory=SSDState)
    shields: list[int] = field(default_factory=lambda: [0, 0, 0, 0, 0, 0])
    is_destroyed: bool = False
    damage_history: list[dict] = field(default_factory=list)
    het_bonuses: int = 1
    het_bonuses_left: int = 1
    breakdown_number: int = 6
    ssd_notes: list[str] = field(default_factory=list)
    race: str = ""
    size_class: int = 3  # Ship size class per B3.3 (1-5, default 3=CA-class)
    disruptor_max_range: int | None = None  # E3.32: Max effective disruptor range per Annex #8A (None = use size_class default)
    sideslip_counter: int = 1  # Hexes moved since last sideslip (C4.32, starts satisfied)
    moves_this_impulse: int = 0
    moved_this_turn: bool = False
    total_moves_this_turn: int = 0
    # C6.0 HET tracking
    is_tumbling: bool = False  # C6.54: ship is tumbling from HET breakdown
    tumble_impulses_remaining: int = 0  # C6.55: impulses left in tumble
    tumble_heading: int | None = None  # C6.551: locked movement direction (0-5) during tumbling
    hets_this_turn: int = 0  # C6.34: HETs performed this turn
    first_het_ever: bool = True  # C6.52: first HET of the game gets +1 bonus
    post_het_hexes: int = 99  # C6.36/C6.38: hexes moved since last HET (99 = sentinel, no HET yet)
    post_sideslip_hexes: int = 99  # C6.37: hexes moved since last sideslip (99 = sentinel)
    hexes_moved_this_turn: int = 0  # total hexes moved this turn (for C6.33)
    first_move_impulse: int = 0  # C6.33: first impulse the ship moved this turn
    accelerated_this_impulse: bool = False  # C6.31: mid-turn speed change flag
    # D7.0 Boarding parties
    boarding_parties: int = 0  # Total boarding parties available
    boarding_parties_committed: int = 0  # Currently committed to boarding ops
    # D9.0 Damage control
    damage_control_rating: int = 4  # Repair points per turn (typical for CA/D7)
    damage_control_used: int = 0  # Repair points used this turn
    # D11.0 Chaff (fighters only)
    chaff_remaining: int = 0  # Chaff packs available
    # D12.0 Chain reactions tracking
    chain_reaction_pending: bool = False  # Armed ordnance needs chain check
    # D21.0 Catastrophic damage
    catastrophic_triggered: bool = False  # Ship has taken fatal damage
    # D23.0 Shock
    shock_level: int = 0  # Current shock level (0=none, 1-3=severity)
    crew_units: int = 0  # Total crew units (from master ship chart)
    crew_casualties: int = 0  # Crew units lost
    # G2.0 Control Systems
    is_uncontrolled: bool = False  # G2.0: True if all bridge boxes destroyed
    # G7.0 Tractor Beams
    is_tractored: bool = False      # G7.9: ship is held by a tractor beam
    tractored_by: str = ""          # G7.9: ship_id of the tractor holder
    tractor_energy: float = 0.0    # G7.41: energy allocated to tractoring this turn
    tractor_target: str = ""        # G7.41: ship_id being tractored by this ship

    # D4.0 EMP System — Electromagnetic Pulse damage effects
    emp_disabled: bool = False      # D4.0: Ship affected by EMP (blocks fire control adjustments)

    # C3.5 Reverse movement — breaking and reversing per C3.5
    speed_history: list[int] = field(default_factory=list)   # Last ≤8 impulse speeds, oldest first (C12.371)
    reverse_movement: bool = False   # Set on BREAK_TO_ZERO, cleared on forward movement (C3.5)

    # Hard wall escape mechanics — tracking when ships are stuck at ±3 hex boundary
    consecutive_stuck_impulses: int = 0  # Count of impulses in a row where movement was clamped
    last_allocated_breaking_speed: int = 0  # Breaking speed allocated in last EAF phase (used to detect if breaking was ordered)

    # Soft-edge anti-camping protocol — turn-level detector.
    # Ticks edge_stuck_counter at end-of-turn when ship is within
    # force_re_engage_edge_dist of any edge AND did not close on enemy.
    # When counter >= threshold, must_force_re_engage is set; the next-turn
    # EAF action mask requires breaking, and the next movement impulse
    # injects a free HET toward map center.
    edge_stuck_counter: int = 0
    prev_min_enemy_range: Optional[int] = None
    must_force_re_engage: bool = False

    # D3.0/D3.5 Shield mechanics — full drop/reinforcement tracking
    shields_dropped: dict[int, int] = field(
        default_factory=dict
    )  # Maps shield face (0-5) to impulse when dropped; empty = no drops
    general_reinforcement: int = 0  # Pool lost when any shield drops (D3.0)
    specific_reinforcement: list[int] = field(
        default_factory=lambda: [0, 0, 0, 0, 0, 0]
    )  # Per-shield reinforcement, persists after general lost
    # Shield power mode from EAF — affects combat resolution per D3.0
    # "full" = full power (SSD max), "min" = minimum (each shield capped at 5), "none" = unpowered (0 protection)
    shield_mode: str = "full"

    # G13.0 Cloaking Devices — Romulan + Orion (G15.3) faction-restricted.
    # State machine: off → fade_in (G13.36 fade period) → active → fade_out → off.
    # While `cloak_state != "off"` the ship cannot fire (G13.13) and cannot be
    # tractored (G7.99). Opponents lose lock-on once `cloak_state == "active"`
    # (G13.32). Energy cost: G13.23 (~2/turn for CC-class). Use
    # `is_cloak_capable()` to gate ACTIVATE_CLOAK availability by race.
    cloak_state: str = "off"  # "off" | "fade_in" | "active" | "fade_out"
    cloak_impulses: int = 0  # Impulses elapsed in current cloak state
    cloak_just_decloaked_turn: int = -1  # Turn ship decloaked; used for fade-out lock-on grace window

    @property
    def is_cloaked(self) -> bool:
        """G13.0: True iff cloak state is anything other than 'off'."""
        return self.cloak_state != "off"

    @property
    def is_fully_cloaked(self) -> bool:
        """G13.32/G13.36: True iff cloak is fully active (lock-on broken, cannot fire/be fired upon)."""
        return self.cloak_state == "active"

    def is_cloak_capable(self) -> bool:
        """G13.0/G15.3: Only Romulan and Orion ships have cloaking devices in tournament play.

        Race string is compared case-insensitively against the canonical lowercase
        faction tokens. Returns False for unknown / empty race.
        """
        r = (self.race or "").lower()
        return r in {"romulan", "orion"}

    @property
    def max_speed_past_8_impulses(self) -> int:
        """Max speed over last 8 impulses (C12.371). Returns 0 if no history."""
        return max(self.speed_history[-8:], default=0) if self.speed_history else 0

    def __post_init__(self) -> None:
        if not (0 <= self.facing <= 5):
            raise ValueError(
                f"Facing must be 0-5 (A-F per C1.2), got {self.facing}"
            )
        if len(self.shields) != 6:
            raise ValueError(
                f"Must have exactly 6 shields (per D3.0), got {len(self.shields)}"
            )
