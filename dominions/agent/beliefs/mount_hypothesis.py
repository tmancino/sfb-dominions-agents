"""Opt-in nominal rider/mount expansion for explicit enemy hypotheses.

This is composition bookkeeping, not an observation decoder.  Callers must
surface the returned assumptions and unresolved cases to the decision record.
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

_COMPLEX_FLAGS = ("nofriders", "nofmounts", "coridermnr")


def _present(value) -> bool:
    """Interpret the public BaseU flag columns without treating blank as true."""
    if value in (None, "", 0, "0", False):
        return False
    try:
        return int(float(value)) != 0
    except (TypeError, ValueError):
        return True


def _complex(value, field: str) -> bool:
    """Only non-simple rider/mount rules block nominal one-to-one expansion."""
    if field == "coridermnr":
        return _present(value)
    if value in (None, "", 0, "0", False):
        return False
    try:
        return int(float(value)) > 1
    except (TypeError, ValueError):
        return True


def expand_nominal_mount_hypothesis(units, gamedata_db, *, synthetic_id_start=None):
    """Add nominal full-HP mounts implied by public ``BaseU.mountmnr``.

    ``units`` is an explicit, count-expanded hypothesis.  Existing records are
    copied unchanged.  For each rider with a simple public ``mountmnr`` and no
    already-linked explicit mount, one synthetic mount is appended.  The mount
    receives a unique ID, ``is_mount=True``, and ``rider_iid`` pointing exactly
    to the rider ID.  Its HP is the public base HP and is explicitly marked as
    an assumed full-HP nominal mount.

    No commander or soldier records are created.  Types with ``nofriders``,
    ``nofmounts`` or ``coridermnr`` on either side are left unchanged and
    reported in ``unresolved``.  This function is deliberately separate from
    fallback inference so callers must opt in and expose the assumption.
    """
    original = [dict(unit) for unit in units]
    if any("instance_id" not in unit or "type_id" not in unit for unit in original):
        raise ValueError("each unit requires instance_id and type_id")
    ids = [unit["instance_id"] for unit in original]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate unit instance_id")
    if any(type(i) is not int for i in ids):
        raise ValueError("unit instance_id must be an integer")
    next_id = (max(ids) + 1) if ids else 1
    if synthetic_id_start is not None:
        if type(synthetic_id_start) is not int:
            raise ValueError("synthetic_id_start must be an integer")
        next_id = max(next_id, synthetic_id_start)

    fields = "id,mountmnr,nofriders,nofmounts,coridermnr,hp"
    with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = {
            int(row[0]): dict(zip(("id", "mountmnr", "nofriders", "nofmounts", "coridermnr", "hp"), row))
            for row in db.execute(f"SELECT {fields} FROM BaseU")
        }

    linked_riders = {
        unit.get("rider_iid") for unit in original
        if unit.get("is_mount") is True and unit.get("rider_iid") is not None
    }
    result = list(original)
    unresolved = []
    added = []
    for rider in original:
        if rider.get("is_mount") is True:
            continue
        rider_id, rider_type = rider["instance_id"], rider["type_id"]
        info = rows.get(rider_type)
        if info is None:
            unresolved.append({"rider_iid": rider_id, "type_id": rider_type, "reason": "unknown_base_unit"})
            continue
        mount_raw = info["mountmnr"]
        if mount_raw in (None, "", 0, "0"):
            continue
        try:
            mount_type = int(float(mount_raw))
        except (TypeError, ValueError):
            unresolved.append({"rider_iid": rider_id, "type_id": rider_type, "reason": "invalid_mountmnr"})
            continue
        mount_info = rows.get(mount_type)
        if mount_info is None:
            unresolved.append({"rider_iid": rider_id, "type_id": rider_type, "mount_type_id": mount_type, "reason": "unknown_mount_type"})
            continue
        blocked = [flag for flag in _COMPLEX_FLAGS
                   if _complex(info[flag], flag) or _complex(mount_info[flag], flag)]
        if blocked:
            unresolved.append({"rider_iid": rider_id, "type_id": rider_type, "mount_type_id": mount_type, "reason": "complex_mount_rule", "flags": blocked})
            continue
        if rider_id in linked_riders:
            continue
        if mount_info["hp"] in (None, ""):
            unresolved.append({"rider_iid": rider_id, "type_id": rider_type, "mount_type_id": mount_type, "reason": "missing_mount_hp"})
            continue
        try:
            hp = float(mount_info["hp"])
        except (TypeError, ValueError):
            unresolved.append({"rider_iid": rider_id, "type_id": rider_type, "mount_type_id": mount_type, "reason": "invalid_mount_hp"})
            continue
        if hp <= 0 or not math.isfinite(hp):
            unresolved.append({"rider_iid": rider_id, "type_id": rider_type, "mount_type_id": mount_type, "reason": "nonpositive_mount_hp"})
            continue
        while next_id in ids:
            next_id += 1
        mount = {
            "instance_id": next_id,
            "type_id": mount_type,
            "current_hp": hp,
            "full_hp": hp,
            "is_commander": False,
            "is_mount": True,
            "rider_iid": rider_id,
            "nominal_mount": True,
            "nominal_mount_hp_basis": "public BaseU.hp; assumed full HP",
            "nominal_mount_assumption": "public BaseU.mountmnr; rider/mount link unobserved",
        }
        for key in ("turn", "nation", "province"):
            if key in rider:
                mount[key] = rider[key]
        result.append(mount)
        ids.append(next_id)
        added.append({"rider_iid": rider_id, "mount_iid": next_id, "mount_type_id": mount_type})
        next_id += 1
    return {"units": result, "added_mounts": added, "unresolved": unresolved,
            "assumptions": ["nominal mounts are opt-in hypotheses", "mount HP is assumed full from public BaseU.hp", "no extra soldier or commander records were added"]}
