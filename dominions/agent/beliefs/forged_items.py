#!/usr/bin/env python3
"""`ForgedItems`: every item we ever forged, and where it ended up.

Plain English.  The nation spends gems forging magic items all game, and until
now nothing wrote down what was made or who ended up wearing it.  Answering
"did we ever forge the Earth Boots, and did anyone put them on?" meant reading
a whole campaign's `order_audit` by hand -- which is exactly how the Earth-4
god in `v12-round8/g003` went 125 turns without the one item that would have
taken him to Earth 5 before anyone noticed.

This tracker keeps a running LEDGER.  Every turn it rewrites one row per item
the nation has forged so far, so the newest turn's rows are always the complete,
current answer to "what have we made, and where is it now".

| field | source | status |
|---|---|---|
| `forge_turn` | the applied `forge_item` row in `order_audit` | DECODED (our own submitted order) |
| `item_id`, `item_name` | the order's args, name from gamedata `BaseI` | DECODED |
| `forger`, `forger_type`, `forger_name` | the order's commander, chassis from `belief_mage` + `BaseI`/`BaseU` | DECODED |
| `equipped_turn`, `equipped_to`, `equipped_slot` | the matching applied `equip_commander_item` / `equip_research_item` row | DECODED, FIFO-ATTRIBUTED (see below) |
| `in_treasury` | this turn's `item_treasury` observation | DECODED; NULL when the treasury did not decode |
| `status` | derived: `equipped`, `in_treasury`, or `unaccounted` | derived |

Two honest-failure rules, the ones this codebase already uses:

* The engine does not label WHICH copy of an item an equip order picked up.
  When two identical items were forged, the equips are attributed to the forges
  in order, oldest first.  That is stated in `basis` on every row and in
  `attribution`; it is an attribution rule, not a decoded fact.  An item with
  only one copy -- the gate-closing boosters this ledger was built for -- has no
  ambiguity at all.
* An order the orders file refused is `applied = 0` in `order_audit` and is NOT
  counted as a forge.  A refused forge never happened.

Only OUR nation is written: `order_audit` records only our own orders.
"""
from __future__ import annotations

import json
import sqlite3
from functools import lru_cache
from pathlib import Path

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.types import Observation

EQUIP_METHODS = ("equip_commander_item", "equip_research_item")


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@lru_cache(maxsize=4)
def item_names(gamedata_db: str) -> dict[int, str]:
    """`BaseI` id -> name.  The ledger must never print a bare number."""
    con = sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return {i: str(n) for i, n in
                ((_int(i), n) for i, n in con.execute("SELECT id, name FROM BaseI"))
                if i is not None}
    finally:
        con.close()


@lru_cache(maxsize=4)
def unit_names(gamedata_db: str) -> dict[int, str]:
    """`BaseU` id -> chassis name, for the forger and the wearer."""
    con = sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return {i: str(n) for i, n in
                ((_int(i), n) for i, n in con.execute("SELECT id, name FROM BaseU"))
                if i is not None}
    finally:
        con.close()


def _args(row) -> dict:
    raw = row.get("args")
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def forge_events(store: BeliefStore, turn: int) -> list[dict]:
    """Applied `forge_item` orders up to and including the previous turn, oldest first."""
    out = []
    for row in store.read("order_audit"):
        if row.get("method") != "forge_item" or row.get("applied") != 1:
            continue
        item = _int(_args(row).get("item_id"))
        forge_turn = _int(row.get("turn"))
        if item is None or forge_turn is None or forge_turn >= turn:
            continue
        out.append({"turn": forge_turn, "item_id": item,
                    "forger": _int(row.get("commander")), "lane": row.get("lane")})
    return sorted(out, key=lambda r: (r["turn"], r["item_id"], r["forger"] if r["forger"] is not None else -1))


def equip_events(store: BeliefStore, turn: int) -> list[dict]:
    """Applied equip orders up to and including the previous turn, oldest first."""
    out = []
    for row in store.read("order_audit"):
        if row.get("method") not in EQUIP_METHODS or row.get("applied") != 1:
            continue
        args = _args(row)
        item = _int(args.get("item_id"))
        equip_turn = _int(row.get("turn"))
        if item is None or equip_turn is None or equip_turn >= turn:
            continue
        out.append({"turn": equip_turn, "item_id": item,
                    "commander": _int(row.get("commander")),
                    "slot": _int(args.get("slot")), "method": row.get("method")})
    return sorted(out, key=lambda r: (r["turn"], r["item_id"],
                                      r["commander"] if r["commander"] is not None else -1))


def attribute(forges: list[dict], equips: list[dict]) -> list[dict]:
    """Match each forge to the earliest LATER equip of the same item, oldest first.

    The engine gives an equip order an item id, not a serial number, so two
    identical forged copies cannot be told apart.  Oldest-forge-to-earliest-equip
    is the attribution rule; it is exact whenever only one copy exists, and it is
    reported as an attribution everywhere it appears.
    """
    remaining = list(equips)
    result = []
    for forge in forges:
        match = next((e for e in remaining
                      if e["item_id"] == forge["item_id"] and e["turn"] > forge["turn"]), None)
        if match is not None:
            remaining.remove(match)
        result.append({**forge, "equip": match})
    return result


class ForgedItems:
    """Tracker: the forging ledger -- what we made, when, by whom, and who wears it."""

    name = "forged_items"
    version = 1
    # The ledger's own spine is `order_audit`, which is our own submitted orders
    # rather than a registry observable.  What it needs FROM the observation is
    # the own-unit block, to name the forger and the wearer.  The item treasury
    # is used when present and leaves `in_treasury` NULL when it is not.
    needs = ("unit.own",)

    tables = (
        TableSpec(
            "belief_forged_item",
            {
                "nation": "INTEGER",
                "forge_turn": "INTEGER",
                "item_id": "INTEGER",
                "item_name": "TEXT",
                "forger": "INTEGER",
                "forger_type": "INTEGER",
                "forger_name": "TEXT",
                "lane": "TEXT",
                "equipped_turn": "INTEGER",
                "equipped_to": "INTEGER",
                "equipped_to_type": "INTEGER",
                "equipped_to_name": "TEXT",
                "equipped_slot": "INTEGER",
                "equipped_province": "INTEGER",
                "in_treasury": "INTEGER",
                "status": "TEXT",
                "attribution": "TEXT",
            },
            key=("nation", "forge_turn", "item_id", "forger"),
            volatility={"equipped_turn": Volatility.SLOW.value,
                        "equipped_to": Volatility.SLOW.value,
                        "equipped_province": Volatility.FAST.value,
                        "in_treasury": Volatility.FAST.value,
                        "status": Volatility.SLOW.value},
        ),
    )

    def __init__(self, gamedata_db=None):
        if not gamedata_db:
            raise ValueError(
                "ForgedItems needs the gamedata oracle: a ledger row naming item 295 "
                "and nothing else cannot be read by a person")
        self.gamedata_db = str(gamedata_db)

    def update(self, obs: Observation, store: BeliefStore) -> None:
        if obs.nation_id is None:
            return
        items = item_names(self.gamedata_db)
        units = unit_names(self.gamedata_db)
        ledger = attribute(forge_events(store, obs.turn), equip_events(store, obs.turn))
        treasury = (obs.nation_state or {}).get("item_treasury") or {}
        treasury_current = (treasury.get("turn") == obs.turn
                            and isinstance(treasury.get("items"), list))
        held = list(treasury.get("items") or []) if treasury_current else []
        own = {_int(u.get("instance_id")): u for u in obs.units
               if u.get("nation") == obs.nation_id}
        rows = []
        for entry in ledger:
            equip = entry.get("equip")
            forger_unit = own.get(entry["forger"]) or {}
            wearer_unit = own.get(equip["commander"]) if equip else None
            wearer_unit = wearer_unit or {}
            in_treasury = None
            if treasury_current and equip is None:
                in_treasury = 1 if entry["item_id"] in held else 0
                if in_treasury:
                    held.remove(entry["item_id"])
            if equip is not None:
                status = "equipped"
            elif in_treasury == 1:
                status = "in_treasury"
            elif in_treasury == 0:
                # Forged, never equipped, and not in the current treasury: the
                # bearer died, the item was given away, or the treasury is not
                # the whole picture.  Say "unaccounted"; do not invent a holder.
                status = "unaccounted"
            else:
                status = "unknown"
            rows.append({
                "turn": obs.turn, "turn_seen": obs.turn, "confidence": 1.0,
                "basis": ("applied forge_item and equip orders from order_audit; "
                          "identical copies attributed oldest forge to earliest later equip"),
                "nation": int(obs.nation_id),
                "forge_turn": entry["turn"], "item_id": entry["item_id"],
                "item_name": items.get(entry["item_id"], ""),
                "forger": entry["forger"],
                "forger_type": _int(forger_unit.get("type_id")),
                "forger_name": units.get(_int(forger_unit.get("type_id")), ""),
                "lane": entry.get("lane"),
                "equipped_turn": equip["turn"] if equip else None,
                "equipped_to": equip["commander"] if equip else None,
                "equipped_to_type": _int(wearer_unit.get("type_id")) if equip else None,
                "equipped_to_name": units.get(_int(wearer_unit.get("type_id")), "") if equip else None,
                "equipped_slot": equip["slot"] if equip else None,
                "equipped_province": _int(wearer_unit.get("province")) if equip else None,
                "in_treasury": in_treasury,
                "status": status,
                "attribution": ("exact: one copy forged"
                                if sum(1 for e in ledger if e["item_id"] == entry["item_id"]) == 1
                                else "fifo: several identical copies forged"),
            })
        if rows:
            store.write("belief_forged_item", rows)
