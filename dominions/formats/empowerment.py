"""Native paid Astral empowerment for a bare MA Ulm Master Smith.

Witnesses:
  * S1->S2, 30 pearls (6.37 UI + Mac host, 2026-09-13):
    /tmp/astra-empowerment-proof-20260913/empowerment-proof.json.
  * S0->S1->S2->S3, 50/30/45 pearls (native probe, 2026-09-15):
    experiments/2026-09-15-astral-access/.

Both agree with the public rule (dom6manual "Empowerment"): the FIRST level in
a path a unit does not have costs 50 gems; every later level costs 15 x the
target level. That first-level price is the whole reason MA Ulm was locked out
of Astral -- an ordinary Master Smith is F1/E2 with no Astral at all, and the
manual is equally explicit that path-boosting ITEMS "only work if the user's
skill in that path is at least 1", so no Starshine Skullcap or Coin of
Meteoritic Iron can open the path either.

The order encoding is commander-relative: +116 uint32 little-endian = the path
index (4 = Astral), +164 uint16 = 5 (empowerment). +120 stays zero, unlike a
ritual payment. The gems are debited straight from the nation's treasury echo.
Only Astral on a bare MA Ulm Master Smith is supported; other nations, casters
and paths are deliberately unverified and refused.
"""

import struct
from pathlib import Path

from dominions.formats import decode_2h as D
from dominions.formats import gem_treasury, stored_magic_paths, trn_commanders
from dominions.formats.trn_provinces import read_provinces

#: `set_map_order` argument for each path; only Astral has a native witness.
ASTRAL_PATH_INDEX = 4
#: Public rule, twice confirmed natively (see the module docstring).
FIRST_LEVEL_GEMS = 50
PER_LEVEL_GEMS = 15
#: Highest stored level this recipe has actually hosted. Golem needs S3.
MAX_VERIFIED_LEVEL = 3


def empowerment_cost(current_level: int) -> int:
    """Gems to raise a path from `current_level` to the next one."""
    if type(current_level) is not int or current_level < 0:
        raise ValueError("empowerment cost requires a current stored level")
    if current_level >= MAX_VERIFIED_LEVEL:
        raise ValueError(
            f"empowerment above stored level {MAX_VERIFIED_LEVEL} has no native witness")
    return FIRST_LEVEL_GEMS if current_level == 0 else PER_LEVEL_GEMS * (current_level + 1)


def empower_astral(data, turn_file, db, *, nation, commander_id):
    """Validate against current native paths and atomically reserve the quoted pearls.

    Return unsealed orders; the environment seals the final turn on submission.
    No cancellation/refund is inferred, and occupied orders are refused.
    """
    a, b = D.read_header(data), D.read_header(turn_file)
    if (a.game_id, a.turn) != (b.game_id, b.turn):
        raise ValueError("empowerment requires matching current game and turn")
    if nation != 60:
        raise ValueError("native empowerment recipe requires MA Ulm")
    records = D.unit_records(data, D.hp_by_type_from_db(Path(db)))
    owned = [r for r in records if r.instance_id == commander_id]
    if (
        len(owned) != 1
        or owned[0].nation != nation
        or owned[0].type_id != 325
        or owned[0].current_hp <= 0
    ):
        raise ValueError("empowerment requires a living owned Master Smith")
    commanders = [
        c
        for c in trn_commanders.read_commanders(data, db, records=records)
        if c.instance_id == commander_id and c.detail_offset is not None
    ]
    if len(commanders) != 1 or commanders[0].items:
        raise ValueError("native empowerment recipe requires a bare caster")
    at = commanders[0].detail_offset
    if any(data[at + 164 : at + 166]) or any(data[at + 116 : at + 128]):
        raise ValueError("empowerment requires a blank hold order")
    native = [
        c
        for c in trn_commanders.read_commanders(turn_file, db)
        if c.instance_id == commander_id and c.detail_offset is not None
    ]
    if len(native) != 1:
        raise ValueError("empowerment requires current native caster paths")
    paths = stored_magic_paths.read(turn_file, native[0].detail_offset, commander_id)
    cost = empowerment_cost(int(paths["S"]))
    provinces = [p for p in read_provinces(turn_file) if p.province_id == owned[0].province]
    if len(provinces) != 1 or provinces[0].owner != nation or not provinces[0].has_lab:
        raise ValueError("empowerment requires a currently owned laboratory")
    pearls = gem_treasury.read(data, nation)["astral"]
    if pearls < cost:
        raise ValueError(f"empowerment requires {cost} current astral pearls")
    out = bytearray(data)
    struct.pack_into("<I", out, at + 116, ASTRAL_PATH_INDEX)
    struct.pack_into("<H", out, at + 164, 5)
    struct.pack_into("<I", out, gem_treasury.locate(data, nation) + 16, pearls - cost)
    return bytes(out)
