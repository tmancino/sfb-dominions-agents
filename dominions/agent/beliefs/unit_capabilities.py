"""Lossless static unit/equipment input for experimental combat predictors.

Base stats are not effective battle stats. Keep effect arguments with their kind
and modifier mask; a raw argument is not universally damage. Instance state,
spells, leadership and deployment must be supplied separately by perception.
"""

import sqlite3
from pathlib import Path

TABLES = (
    "BaseU",
    "armors",
    "weapons",
    "protections_by_armor",
    "effects_weapons",
    "attributes_by_armor",
    "attributes_by_weapon",
)


def profile(database: Path | str, type_id: int) -> dict:
    """Read one static profile without inventing values for unresolved references.

    Values retain the source text representation, including exact 64-bit masks.
    An absent optional attribute row means no listed attribute; missing equipment
    or an effect referenced by ID is reported explicitly. Missing tables fail.
    """
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        db.row_factory = sqlite3.Row
        available = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        missing = set(TABLES) - available
        if missing:
            raise ValueError("missing capability tables: " + ", ".join(sorted(missing)))

        def rows(table, key, value):
            # Table and key are internal constants, never caller-supplied SQL.
            return [
                dict(r)
                for r in db.execute(f'SELECT * FROM "{table}" WHERE "{key}"=?', (str(value),))
            ]

        def one(table, key, value):
            found = rows(table, key, value)
            if len(found) > 1:
                raise ValueError(f"ambiguous capability reference {table}:{value}")
            return found[0] if found else None

        base = one("BaseU", "id", int(type_id))
        if base is None:
            raise ValueError(f"unknown unit {type_id}")
        result = dict(
            schema="static_unit_capabilities_v1",
            type_id=int(type_id),
            base=base,
            armor=[],
            weapons=[],
            missing_references=[],
        )
        for stem, limit, table, output in [
            ("armor", 4, "armors", "armor"),
            ("wpn", 7, "weapons", "weapons"),
        ]:
            for slot in range(1, limit + 1):
                ident = base.get(f"{stem}{slot}")
                if ident in (None, "", "0"):
                    continue
                record = one(table, "id", ident)
                item = dict(slot=slot, id=ident, record=record)
                if record is None:
                    result["missing_references"].append(f"{table}:{ident}")
                if table == "armors":
                    item["protection_zones"] = rows("protections_by_armor", "armor_number", ident)
                    item["attributes"] = rows("attributes_by_armor", "armor_number", ident)
                else:
                    item["attributes"] = rows("attributes_by_weapon", "weapon_number", ident)
                    effect_id = record.get("effect_record_id") if record else None
                    item["effect"] = (
                        one("effects_weapons", "record_id", effect_id) if effect_id else None
                    )
                    if record is not None and item["effect"] is None:
                        result["missing_references"].append(f"effects_weapons:{effect_id}")
                result[output].append(item)
        return result
