"""System box model -- individual damageable system on a ship's SSD.

Maps to SystemBoxStatus.java in SFBOL codebase.
Per G0.0 SHIP'S SYSTEMS -- each system is a box on the SSD that can be damaged/destroyed.

Box types from SSD.java SSDBoxDef constants (lines 129-146):
  0=Misc, 1=DirectFireWeapon, 2=PlasmaWeapon, 3=DroneWeapon, 4=MissileWeapon,
  5=MovementWarp, 6=MovementImpulse, 7=NonMovementWarp, 8=NonMovementImpulse,
  9=OtherEnergy, 10=Shuttle, 11=Fighter, 12=ControlSpace, 13=PlasmaRackWeapon,
  14=LimitedDirectFireWeapon, 15=MassDriverWeapon, 16=PlasmaNonDirectFireWeapon

Box status from SSD.java (lines 241-246):
  -1=Undefined, 1=Undamaged, 2=Destroyed, 3=RepairedAs, 4=Selected, 5=UnusedRefit

Hit types from SSD.java (lines 168-240) -- e.g.:
  SHIELD_HIT=29, BRIDGE_BOX_HIT=1, SCANNER_BOX_HIT=3, DAMCON_BOX_HIT=4,
  AHULL_BOX_HIT=5, LWARP_BOX_HIT=6, FHULL_BOX_HIT=11, RWARP_BOX_HIT=12,
  EXCESS_DAMAGE_BOX_HIT=13, IMP_BOX_HIT=16, CWARP_BOX_HIT=17, BTTY_BOX_HIT=18,
  SENSOR_BOX_HIT=22, ANY_WEAPON_HIT=23, EMER_BRIDGE_BOX_HIT=26, ANY_BOX_HIT=34,
  PHASER3_BOX_HIT=35, ADD_BOX_HIT=38, PLASMA_R_BOX_HIT=42, PA_PANEL_HIT=52
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional


class BoxKind(IntEnum):
    """Box type constants from SSD.java SSDBoxDef (lines 129-146)."""
    MISC = 0
    DIRECT_FIRE_WEAPON = 1
    PLASMA_WEAPON = 2
    DRONE_WEAPON = 3
    MISSILE_WEAPON = 4
    MOVEMENT_WARP = 5
    MOVEMENT_IMPULSE = 6
    NON_MOVEMENT_WARP = 7
    NON_MOVEMENT_IMPULSE = 8
    OTHER_ENERGY = 9
    SHUTTLE = 10
    FIGHTER = 11
    CONTROL_SPACE = 12
    PLASMA_RACK_WEAPON = 13
    LIMITED_DIRECT_FIRE_WEAPON = 14
    MASS_DRIVER_WEAPON = 15
    PLASMA_NON_DIRECT_FIRE_WEAPON = 16


class BoxStatus(IntEnum):
    """Box status constants from SSD.java (lines 241-246)."""
    UNDEFINED = -1
    UNDAMAGED = 1
    DESTROYED = 2
    REPAIRED_AS = 3
    SELECTED = 4
    UNUSED_REFIT = 5


class HitType(IntEnum):
    """Hit type constants from SSD.java (lines 168-240)."""
    BRIDGE_BOX_HIT = 1
    SCANNER_BOX_HIT = 3
    DAMCON_BOX_HIT = 4
    AHULL_BOX_HIT = 5
    LWARP_BOX_HIT = 6
    FHULL_BOX_HIT = 11
    RWARP_BOX_HIT = 12
    EXCESS_DAMAGE_BOX_HIT = 13
    IMP_BOX_HIT = 16
    CWARP_BOX_HIT = 17
    BTTY_BOX_HIT = 18
    SENSOR_BOX_HIT = 22
    ANY_WEAPON_HIT = 23
    EMER_BRIDGE_BOX_HIT = 26
    SHIELD_HIT = 29
    ARMOR_HIT = 30
    DEGRADATION_HIT = 31
    ANY_BOX_HIT = 34
    PHASER3_BOX_HIT = 35
    ADD_BOX_HIT = 38
    PLASMA_R_BOX_HIT = 42
    PLASMA_S_BOX_HIT = 43
    PLASMA_G_BOX_HIT = 44
    PLASMA_F_BOX_HIT = 45
    PPD_BOX_HIT = 48
    PA_PANEL_HIT = 52
    G_RACK_BOX_HIT = 67
    SFG_HIT = 68
    BARRACK_HIT = 69
    HANGAR_BOX_HIT = 71
    TACHYON_MISSILE_BOX_HIT = 89
    A_BTTY_BOX_HIT = 96
    PA_DEGRADATION_BOX_HIT = 99
    SCOUNT_CHANNEL_HIT = 101
    JPR_BOX_HIT = 108
    TEM_BOX_HIT = 128
    AFD_BOX_HIT = 134
    FIGHTER_BOX_HIT = 150
    MISC_BOX_HIT = 151
    ADD6_BOX_HIT = 152
    ADD12_BOX_HIT = 153
    ADD30_BOX_HIT = 154
    MASS_DRIVER_I_BOX_HIT = 172
    MASS_DRIVER_III_BOX_HIT = 173
    DEATH_BOLT_RACK_BOX_HIT = 185
    LWARP_WBP_BOX_HIT = 189
    RWARP_WBP_BOX_HIT = 190
    CWARP_WBP_BOX_HIT = 191
    DELETE_BOX_HIT = 215
    IMP_TORP_L_BOX_HIT = 216
    IMP_TORP_M_BOX_HIT = 217
    IMP_TORP_H_BOX_HIT = 218
    IMP_TORP_SH_BOX_HIT = 219
    MASS_DRIVER_II_BOX_HIT = 236
    MASS_DRIVER_BOX_HIT = 245
    TACHYON_MISSILE_A_BOX_HIT = 255
    TACHYON_MISSILE_B_BOX_HIT = 256
    TACHYON_MISSILE_C_BOX_HIT = 257
    TACHYON_MISSILE_D_BOX_HIT = 258
    TACHYON_MISSILE_E_BOX_HIT = 259
    ADD_X_BOX_HIT = 269
    X_BTTY_BOX_HIT = 305
    X_AWR_BOX_HIT = 306
    X_APR_BOX_HIT = 307


class FiringArc(IntEnum):
    """Firing arc bitmask constants from SSD.java (lines 247-285)."""
    NO_ARC = 0
    RIGHT_FRONT_ARC = 1
    RIGHT_ARC = 2
    RIGHT_REAR_ARC = 4
    LEFT_REAR_ARC = 8
    LEFT_ARC = 16
    LEFT_FRONT_ARC = 32
    FRONT_HALF_ARC = 64
    REAR_HALF_ARC = 128
    RIGHT_PLASMA_ARC = 256
    LEFT_PLASMA_ARC = 512
    FRONT_PLASMA_ARC = 1024
    REAR_PLASMA_ARC = 2048
    RIGHT_REAR_PLASMA_ARC = 4096
    LEFT_REAR_PLASMA_ARC = 8192
    FRONT_HEX_ROW_ARC = 16384
    RIGHT_FRONT_HEX_ROW_ARC = 32768
    RIGHT_REAR_HEX_ROW_ARC = 65536
    REAR_HEX_ROW_ARC = 131072
    LEFT_REAR_HEX_ROW_ARC = 262144
    LEFT_FRONT_HEX_ROW_ARC = 524288
    MAULER_ARC = 0x100000
    MAULER_DIRECTED_LEFT_ARC = 0x200000
    MAULER_DIRECTED_RIGHT_ARC = 0x400000
    WING_RIGHT_ARC = 0x800000
    WING_LEFT_ARC = 0x1000000
    # Composite arcs
    FRONT_ARC = 33       # LEFT_FRONT | RIGHT_FRONT
    FRONT_EXTENDED_ARC = 51  # FRONT_ARC | LEFT_ARC | RIGHT_ARC ... partial
    REAR_ARC = 12        # RIGHT_REAR | LEFT_REAR
    REAR_EXTENDED_ARC = 30   # REAR_ARC | RIGHT_ARC | LEFT_ARC
    RIGHT_SIDE_ARC = 7   # RIGHT_FRONT | RIGHT | RIGHT_REAR
    LEFT_SIDE_ARC = 56   # LEFT_FRONT | LEFT | LEFT_REAR
    FULL_ARC = 255


# Weapon box kinds for queries
WEAPON_KINDS: frozenset[BoxKind] = frozenset({
    BoxKind.DIRECT_FIRE_WEAPON,
    BoxKind.PLASMA_WEAPON,
    BoxKind.DRONE_WEAPON,
    BoxKind.MISSILE_WEAPON,
    BoxKind.PLASMA_RACK_WEAPON,
    BoxKind.LIMITED_DIRECT_FIRE_WEAPON,
    BoxKind.MASS_DRIVER_WEAPON,
    BoxKind.PLASMA_NON_DIRECT_FIRE_WEAPON,
})

ENGINE_KINDS: frozenset[BoxKind] = frozenset({
    BoxKind.MOVEMENT_WARP,
    BoxKind.MOVEMENT_IMPULSE,
    BoxKind.NON_MOVEMENT_WARP,
    BoxKind.NON_MOVEMENT_IMPULSE,
})


@dataclass
class SystemBox:
    """A single damageable system box on a ship's SSD.

    Maps to SystemBoxStatus.java fields:
    - x, y (grid position on SSD image) -> box_id (abstract identifier)
    - kind -> kind (BoxKind int)
    - useArc -> firing_arc (bitmask)
    - designation -> designation (str label like "1", "L", "R")
    - status -> status (BoxStatus)
    - lastUsedTurn/lastUsedImpulse -> last_fired_turn/last_fired_impulse
    - lastUsedMode -> armed_mode
    """
    box_id: int
    kind: int
    kind_name: str
    hit_type: int
    category: Optional[int] = None
    firing_arc: int = FiringArc.NO_ARC
    designation: str = ""
    status: BoxStatus = BoxStatus.UNDAMAGED
    max_boxes: int = 1
    current_boxes: int = 1
    last_fired_turn: int = -1
    last_fired_impulse: int = -1
    armed_mode: Optional[str] = None
    arming_energy: int = 0          # Warp energy invested so far toward arming
    arming_turn: int = 0            # Current arming turn (0=unarmed, 1=turn 1 of 2, 2=armed)
    fuse_type: Optional[str] = None  # E4.31: 'STD'|'PROX'|None — declared during EAF arming

    def __post_init__(self) -> None:
        if self.category is None:
            self.category = self.kind

    def is_destroyed(self) -> bool:
        return self.status == BoxStatus.DESTROYED

    def is_operational(self) -> bool:
        return self.status == BoxStatus.UNDAMAGED or self.status == BoxStatus.REPAIRED_AS

    def damage(self) -> None:
        """Mark this box as destroyed. Per G0.0, a destroyed box cannot function."""
        self.status = BoxStatus.DESTROYED
        self.current_boxes = 0

    def repair(self) -> None:
        """Mark this box as repaired. Per G0.0, repaired boxes function at reduced capacity."""
        self.status = BoxStatus.REPAIRED_AS
        self.current_boxes = 1

    def record_firing(self, turn: int, impulse: int, mode: Optional[str] = None) -> None:
        """Record when this weapon was last fired. From SystemBoxStatus.java tracking.

        For heavy weapons (photons, disruptors, etc.), firing expends the charge —
        armed_mode resets to None and arming counters clear. Must re-arm next turn.
        Phasers have no arming state so are unaffected.
        """
        self.last_fired_turn = turn
        self.last_fired_impulse = impulse
        # Heavy weapons expend their charge when fired
        if self.armed_mode is not None:
            self.armed_mode = None
            self.arming_energy = 0
            self.arming_turn = 0

    def is_weapon(self) -> bool:
        return self.category in WEAPON_KINDS

    def is_engine(self) -> bool:
        return self.category in ENGINE_KINDS
