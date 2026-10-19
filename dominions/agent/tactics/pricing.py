"""The engine's GOLD PRICE of a unit type, computed the way the game computes it.

`BaseU.basecost` at or above 10000 is not a price: it is a flag that says "price me by the
formula", and the remainder is only an adjustment. Ulm's Infantry (10 gold) and its Master
Smith (185 gold in the official manual) both read 10010. Read as "the remainder", every commander in the game cost
10 gold: the economy lane granted 30 gold for three Master Smiths and the treasury said the
gold was spent when it was not (smoke 2026-09-05, gold rising every turn).

Installed client 6.36 observations cover all 29 MA Ulm national recruitment
entries, including capital-only commanders. Exact-record measurements override
the approximate formula; changed records fall back to estimates. These values
are recruitment prices, never recurring upkeep.

The formula is the community's reverse-engineering in the Dominions 6 inspector
(larzm42/dom6inspector, `MUnit.autocalc`): leadership, magic paths, priest level and covert
skills each price a commander; the largest counts in full and the others by half; a troop
carries none of that; then the basecost remainder, sacred and slow-to-recruit multipliers,
and rounding to fives. Proven here on what the client itself wrote into recruit queues: a
Slinger at 7 and an Assassin at 80 (`formats/province_orders.py`, the cost echo)."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

_LEADERSHIP = {0: 10, 10: 15, 20: 20, 30: 20, 40: 30, 50: 30, 60: 30, 75: 30, 80: 60, 100: 60,
               120: 80, 150: 100, 160: 100, 200: 150}
_PATH1 = {1: 30, 2: 90, 3: 150, 4: 210, 5: 270}
_PATH2 = {1: 20, 2: 60, 3: 100, 4: 140, 5: 180}
_PRIEST = {1: 20, 2: 40, 3: 100, 4: 140}
_PATHS = ("F", "A", "W", "E", "S", "D", "N", "G", "B")
_MASK_BITS = {"F": 128, "A": 256, "W": 512, "E": 1024, "S": 2048, "D": 4096, "N": 8192, "G": 16384, "B": 32768}
FLAG = 10000


def _n(v) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def _round5(x: float) -> int:
    return 5 * int(x // 5)


def _round_if_needed(x: float) -> int:
    return _round5(x) if int(x) > 30 else int(x)


def _path_cost(levels: list[int]) -> float:
    ordered = sorted((v for v in levels if v > 0), reverse=True)
    cost = 0.0
    for i, v in enumerate(ordered):
        cost += (_PATH1 if i == 0 else _PATH2).get(min(v, 5), 0)
    return cost


def _random_combos(base: list[int], randoms: list[tuple[int, int]]) -> list[list[int]]:
    """Every path array a set of 100%-chance randoms can produce (`(mask, levels)` each)."""
    combos = [base]
    for mask, levels in randoms:
        nxt = []
        for arr in combos:
            for i, letter in enumerate(_PATHS):
                if mask & _MASK_BITS[letter]:
                    new = list(arr)
                    new[i] = new[i] + levels
                    nxt.append(new)
        combos = nxt or combos
    return combos


def gold_cost(rec: dict, is_commander: bool) -> int:
    """The price of one unit type from its BaseU row (`rec`, column -> value)."""
    base = _n(rec.get("basecost"))
    if base <= 9000:
        return _round_if_needed(base)
    ldr = 0.0
    if is_commander:
        ldr = float(_LEADERSHIP.get(_n(rec.get("leader")), 10))
        if _n(rec.get("inspirational")):
            ldr += 10 * _n(rec.get("inspirational"))
        if _n(rec.get("sailingshipsize")) > 0:
            ldr *= 1.5
    levels = [_n(rec.get(p)) for p in _PATHS]
    randoms = [(_n(rec.get(f"mask{i}")), _n(rec.get(f"nbr{i}")) or 1)
               for i in range(1, 7) if _n(rec.get(f"rand{i}")) == 100 and _n(rec.get(f"mask{i}"))]
    if randoms:
        costs = [_path_cost(c) for c in _random_combos(levels, randoms)]
        paths = 0.75 * max(costs) + 0.25 * min(costs)
    else:
        paths = _path_cost(levels)
    bonus = _n(rec.get("researchbonus"))
    if paths > 0 and bonus > 0:
        paths += bonus * 5
    if bonus < 0:
        paths -= 5
    if _n(rec.get("fixforgebonus")):
        paths += paths * _n(rec.get("fixforgebonus")) / 100
    priest = float(_PRIEST.get(min(_n(rec.get("H")), 4), 0)) if _n(rec.get("H")) else 0.0
    spy = (40 if _n(rec.get("spy")) > 0 else 0) + (40 if _n(rec.get("assassin")) > 0 else 0)
    if _n(rec.get("seduce")) > 0 or _n(rec.get("succubus")) > 0:
        spy += 60
    parts = sorted([ldr, paths, priest, float(spy)], reverse=True)
    cost = parts[0] + (parts[1] + parts[2] + parts[3]) / 2 if is_commander else 0.0
    special = 0
    if is_commander:
        special += 5 if _n(rec.get("stealthy")) > 0 else 0
        special += 50 if _n(rec.get("autohealer")) > 0 else 0
        special += 20 if _n(rec.get("autodishealer")) > 0 else 0
    gold = float(int(cost + special) + base - FLAG)
    slow = _n(rec.get("rt")) == 2 or _n(rec.get("slowrec"))
    if is_commander and slow and not _n(rec.get("noslowrec")):
        gold *= 0.9
    if _n(rec.get("holy")) > 0:
        gold *= 1.3
    if not is_commander:
        return _round_if_needed(gold)
    gold = _round5(gold * 1.4)
    if _n(rec.get("mountmnr")) > 0:
        gold = 5 * -(-(gold * 1.01) // 5)
    return int(gold)


# Keep the evidence with the correction rather than silently changing the formula.

_MEASUREMENTS = json.loads(Path(__file__).with_name("recruitment_prices.json").read_text())["entries"]
_MEASURED_RECRUITMENT = {row["record_sha256"]: row["gold"] for row in _MEASUREMENTS}


def recruitment_gold(rec: dict, is_commander: bool) -> int:
    """Measured recruitment gold for an exact record, otherwise a formula estimate."""
    identity = hashlib.sha256(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if identity in _MEASURED_RECRUITMENT:
        return _MEASURED_RECRUITMENT[identity]
    return gold_cost(rec, is_commander)


_PRICES: dict[str, dict[int, int]] = {}


def gold_costs(gamedata_db) -> dict[int, int]:
    """{type_id: gold} for every unit type in the game database, read once per path."""
    key = str(Path(gamedata_db))
    if key in _PRICES:
        return _PRICES[key]
    from dominions.agent.tactics.poptypes import all_commanders
    from dominions.formats.decode_2h import leader_types_from_db

    leaders = leader_types_from_db(gamedata_db) | set(all_commanders())
    con = sqlite3.connect(key)
    try:
        cols = [r[1] for r in con.execute("PRAGMA table_info(BaseU)")]
        quoted = ", ".join(f'"{c}"' for c in cols)
        out: dict[int, int] = {}
        for row in con.execute(f"SELECT {quoted} FROM BaseU"):
            rec = dict(zip(cols, row, strict=True))
            tid = _n(rec.get("id"))
            if tid:
                out[tid] = recruitment_gold(rec, tid in leaders)
    finally:
        con.close()
    _PRICES[key] = out
    return out


_MEASURED_COMMANDER_POINTS = {row["record_sha256"]: row["commander_points"]
                              for row in _MEASUREMENTS if "commander_points" in row}
_MEASURED_COMMANDER_POINTS.update({
    row["record_sha256"]: row["commander_points"]
    for row in json.loads(Path(__file__).with_name("commander_point_measurements.json").read_text())["entries"]
})


def commander_points(rec: dict) -> int | None:
    """Client-observed commander points for the exact public unit record."""
    identity = hashlib.sha256(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return _MEASURED_COMMANDER_POINTS.get(identity)


def commander_point_costs(gamedata_db) -> dict[int, int]:
    """Only measured costs; static rules cached by current database identity."""
    path = Path(gamedata_db).resolve()
    stat = path.stat()
    return dict(_commander_point_costs(str(path), stat.st_mtime_ns, stat.st_size))


from functools import lru_cache


@lru_cache(maxsize=4)
def _commander_point_costs(gamedata_db, mtime_ns, size) -> dict[int, int]:
    con = sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        out = {}
        for row in con.execute("SELECT * FROM BaseU"):
            rec = dict(row)
            cost = commander_points(rec)
            if cost is not None:
                out[int(rec["id"])] = cost
        return out
    finally:
        con.close()
