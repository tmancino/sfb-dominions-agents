"""Ship System Display (SSD) state model.

Per R0.8 HOW TO READ AN SSD. The SSD tracks all systems on a ship:
shields, weapons, engines, hull, and special systems.

Maps to SSD.java Box[] array and related structures.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sfb.ship.system_box import (
    ENGINE_KINDS,
    WEAPON_KINDS,
    BoxStatus,
    HitType,
    SystemBox,
)


@dataclass
class SSDState:
    """Complete SSD state -- all system boxes on a ship.

    The all_boxes list mirrors SSD.java's Box[] array, holding every
    damageable system on the ship's SSD.
    """
    all_boxes: list[SystemBox] = field(default_factory=list)

    def query_by_kind(self, kind: int) -> list[SystemBox]:
        """Return all boxes of a given BoxKind."""
        return [b for b in self.all_boxes if b.kind == kind]

    def query_by_hit_type(self, hit_type: int) -> list[SystemBox]:
        """Return all boxes matching a HitType constant."""
        return [b for b in self.all_boxes if b.hit_type == hit_type]

    def query_by_status(self, status: BoxStatus) -> list[SystemBox]:
        """Return all boxes with a given status."""
        return [b for b in self.all_boxes if b.status == status]

    def query_by_arc(self, arc_mask: int) -> list[SystemBox]:
        """Return all boxes whose firing arc overlaps the given bitmask."""
        return [b for b in self.all_boxes if b.firing_arc & arc_mask]

    def get_weapons(self) -> list[SystemBox]:
        """Return all weapon system boxes."""
        return [b for b in self.all_boxes if b.category in WEAPON_KINDS]

    def get_shields(self) -> list[SystemBox]:
        """Return all shield boxes (hit_type == SHIELD_HIT)."""
        return [
            b for b in self.all_boxes
            if b.hit_type == HitType.SHIELD_HIT
        ]

    def get_engines(self) -> list[SystemBox]:
        """Return all engine system boxes (warp + impulse)."""
        return [b for b in self.all_boxes if b.category in ENGINE_KINDS]

    def get_hull(self) -> list[SystemBox]:
        """Return all hull boxes (forward and aft hull)."""
        return [
            b for b in self.all_boxes
            if b.hit_type in (HitType.FHULL_BOX_HIT, HitType.AHULL_BOX_HIT)
        ]

    def count_destroyed(self) -> int:
        """Count destroyed boxes across all systems."""
        return sum(1 for b in self.all_boxes if b.status == BoxStatus.DESTROYED)

    def count_operational(self) -> int:
        """Count operational boxes (undamaged or repaired)."""
        return sum(1 for b in self.all_boxes if b.is_operational())
