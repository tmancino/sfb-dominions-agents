"""Ship definition loader -- loads ship definitions from extracted JSON files
into ShipState objects.

Loads from game-data/ships/{faction}/{ship_class}.json and converts
the extracted SSD box data into SystemBox/SSDState/ShipState instances.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from sfb.data.loader import _DATA_DIR, get_box_type, get_box_type_name
from sfb.ship.ship import ShipState
from sfb.ship.ssd import SSDState
from sfb.ship.system_box import HitType, SystemBox


def load_ship_definition(faction: str, ship_class: str) -> dict:
    """Load raw JSON from game-data/ships/{faction}/{ship_class}.json.

    Args:
        faction: Faction directory name (e.g. 'fed', 'klingon').
        ship_class: Ship class filename without extension (e.g. 'tcc', 'td7c').

    Returns:
        Parsed dictionary from the JSON file.

    Raises:
        FileNotFoundError: If the ship definition file doesn't exist.
    """
    # Scenarios name factions the way a person writes them ("Federation");
    # the data directories are lowercase short forms ("fed"). `sfb.data.loader`
    # was taught to bridge the two after every ship dealt from a human-written
    # scenario came out with 0 hull and 0 shields; this is the SECOND loader on
    # the same data and it was never taught the same thing. The miss is
    # invisible here because ActionResolver.get_or_create_ship_state catches
    # Exception and substitutes a bare ShipState, so a hollow ship reads as a
    # normal fallback rather than a failure. Imported lazily: ship_db imports
    # this module.
    from sfb.data.ship_db import _FACTION_NORMALIZE

    directory = _FACTION_NORMALIZE.get(faction, faction)
    filepath = _DATA_DIR / "ships" / directory / f"{ship_class}.json"
    if not filepath.exists() and directory != faction.lower():
        filepath = _DATA_DIR / "ships" / faction.lower() / f"{ship_class}.json"
    if not filepath.exists():
        raise FileNotFoundError(
            f"Ship definition not found: {faction}/{ship_class} "
            f"(looked at {filepath})"
        )
    with open(filepath) as f:
        return json.load(f)


def load_ship_from_definition(
    definition: dict,
    ship_id: str,
    owner_id: str,
    position: tuple[int, int] = (0, 0),
    facing: int = 0,
    speed: int = 0,
    loadout: Optional[str] = None,
) -> ShipState:
    """Create a ShipState from an extracted ship definition dict.

    Args:
        definition: Raw dict from a ship JSON file (with 'boxes', 'ship_class', etc.).
        ship_id: Unique identifier for this ship instance.
        owner_id: Player or AI owner identifier.
        position: Starting hex coordinates.
        facing: Starting facing (0-5).
        speed: Starting speed.
        loadout: Option-mount fitting-out preset name (Orion/WYN). ``None`` applies
            the default loadout. Ships without option mounts ignore it.

    Returns:
        Fully constructed ShipState with SSD populated from definition boxes.
    """
    ship_class = definition.get("ship_class", "unknown")
    boxes_data = definition.get("boxes", [])

    # Fitting-out: fill any Option-Mount hardpoints (Orion/WYN) with a real
    # weapon kind, then fail closed if any mount is still unresolved so a ship
    # can never silently deploy disarmed (the engine-invariant gate). Imported
    # lazily to avoid an engine/__init__ import cycle at module load.
    from sfb.engine import fitting_out
    boxes_data = fitting_out.fill_mount_boxes(boxes_data, loadout)
    fitting_out.validate_no_unfilled_mounts(
        boxes_data, ship_id=f"{definition.get('faction', '')}/{ship_class}"
    )

    system_boxes = []
    for idx, box_entry in enumerate(boxes_data):
        kind = box_entry["kind"]
        designation = box_entry.get("designation", "")
        kind_name = get_box_type_name(kind)

        # Resolve category from box_types.json type_of_box field.
        # This maps specific box type IDs (e.g. 109=Phaser-1) to their
        # category (e.g. 1=DIRECT_FIRE_WEAPON) so WEAPON_KINDS/ENGINE_KINDS work.
        box_type_def = get_box_type(kind)
        category = box_type_def.type_of_box if box_type_def is not None else 0

        system_box = SystemBox(
            box_id=idx,
            kind=kind,
            kind_name=kind_name,
            hit_type=box_entry.get("hit_type", 0),
            category=category,
            firing_arc=box_entry.get("firing_arc", 0),
            designation=designation,
            max_boxes=box_entry.get("max_boxes", 1),
            current_boxes=box_entry.get("max_boxes", 1),
        )
        system_boxes.append(system_box)

    ssd = SSDState(all_boxes=system_boxes)

    # Calculate initial shield strengths from shield boxes.
    # Shield boxes have hit_type == HitType.SHIELD_HIT (29) and
    # designation "1"-"6" corresponding to shields 1-6.
    shields = [0, 0, 0, 0, 0, 0]
    for box in system_boxes:
        if box.hit_type == HitType.SHIELD_HIT and box.designation in ("1", "2", "3", "4", "5", "6"):
            shield_idx = int(box.designation) - 1
            shields[shield_idx] += box.max_boxes

    # Extract properties
    props = definition.get("properties", {})
    try:
        size_class = int(props.get("size_class", 3))
    except (ValueError, TypeError):
        size_class = 3
    race = str(props.get("race", ""))

    # E3.32: Per-ship disruptor max range from Annex #8A (optional override)
    raw_dmr = props.get("disruptor_max_range")
    try:
        disruptor_max_range = int(raw_dmr) if raw_dmr is not None else None
    except (ValueError, TypeError):
        disruptor_max_range = None

    return ShipState(
        ship_id=ship_id,
        owner_id=owner_id,
        ship_class=ship_class,
        position=position,
        facing=facing,
        speed=speed,
        ssd=ssd,
        shields=shields,
        size_class=size_class,
        disruptor_max_range=disruptor_max_range,
        race=race,
    )


def load_ship(
    faction: str,
    ship_class: str,
    ship_id: str,
    owner_id: str,
    **kwargs: Any,
) -> ShipState:
    """Convenience: load a ship definition and create a ShipState in one call.

    Args:
        faction: Faction directory name.
        ship_class: Ship class filename without extension.
        ship_id: Unique identifier for this ship instance.
        owner_id: Player or AI owner identifier.
        **kwargs: Additional keyword arguments passed to load_ship_from_definition
            (position, facing, speed).

    Returns:
        Fully constructed ShipState.
    """
    definition = load_ship_definition(faction, ship_class)
    return load_ship_from_definition(definition, ship_id, owner_id, **kwargs)


def list_available_ships(data_dir: Optional[str] = None) -> list[dict]:
    """Scan game-data/ships/ directories for available ship definitions.

    Args:
        data_dir: Path to game-data directory. Defaults to project game-data/.

    Returns:
        List of dicts with keys: faction, ship_class, path.
    """
    ships_dir = Path(data_dir) / "ships" if data_dir else _DATA_DIR / "ships"
    result = []
    if not ships_dir.exists():
        return result

    for faction_dir in sorted(ships_dir.iterdir()):
        if faction_dir.is_dir():
            for ship_file in sorted(faction_dir.glob("*.json")):
                result.append({
                    "faction": faction_dir.name,
                    "ship_class": ship_file.stem,
                    "path": str(ship_file),
                })
    return result
