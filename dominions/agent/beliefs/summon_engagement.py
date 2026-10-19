"""`SummonEngagement`: did the expensive summoned combatants actually FIGHT this turn?

Plain English. A Troll King costs 65 earth gems. A Golem costs 35 astral. An Iron Angel
costs 25 earth. They are bought to break armies. `belief_army_composition` (PR #1442) can
now say how many of each we own turn by turn -- and in `v12-round8` that count only ever
climbed: g003 went from one Troll King on turn 78 to seven by turn 125 with essentially no
losses over 47 turns. A standing count that never falls is the shape of a force that never
fights, but it is an INFERENCE, not a fact: the observation that proves it either way is
whether those specific bodies were in a battle and whether they were ever ordered at one.

This tracker writes that fact, one row per turn x summon type:

| column | the evidence behind it |
|---|---|
| `alive` | our own living commanders of this type in THIS turn's observation |
| `fought` | how many of them appear as a commander in a battle record decoded from this turn's `.trn` (`formats/trn_battles`, via `Observation.battles`). The host that produced this turn resolved LAST turn's orders, so this is last turn's fighting, observed |
| `attack_ordered` | how many were in an `attack_mission` for the previous turn -- an applied `move` onto a province we did not own, recorded only after a successful host (`agent/attack_feedback.record_submitted`) |
| `military_ordered` | how many carried ANY applied military-lane order last turn (`order_audit`) -- marching, mustering, releasing troops |
| `idle` | `alive` minus the union of the two ordered sets: bodies that stood at home with no military order at all |

`fought` and the two ordered counts describe last turn's orders against this turn's
report, so on the turn a summon first appears they are 0 by construction, not by defect.

**Which types count as a high-value summon** is read from the two catalogs the harness
already plans from, never hardcoded:

- `configs/combatant_packages.yaml` -- every package whose chassis is
  `acquisition: summon` and `summon_kind: commander` (Troll King 519, Golem 471,
  Iron Angel 1975 today).
- `configs/magic_strategy_graphs.yaml` -- every ritual node with
  `role: combatant_candidate` that names a `chassis_type`.

A node that names no chassis type (`death_bane_combatant` today) contributes nothing: the
catalog does not say which body it puts on the map, and a guess is not evidence. Adding a
summon to either catalog adds it here with no code change.
"""

from __future__ import annotations

import json
import sqlite3
from functools import lru_cache
from pathlib import Path

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.types import Observation

#: The ritual-catalog role that means "a body we summon to fight with", as opposed to
#: `summoned_troops` (a squad) or `thug` (a recruited chassis we equip).
COMBATANT_ROLE = "combatant_candidate"


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@lru_cache(maxsize=1)
def high_value_summons() -> dict[int, dict]:
    """`{unit type -> {"spell_id": ..., "sources": [...]}}` for every high-value summoned
    COMMANDER the two planning catalogs can produce.

    Both catalogs must load. An unreadable catalog raises rather than report a shorter
    list, because a missing type reads downstream as "that summon was never summoned"."""
    from dominions.agent.combatant_packages import load_catalog
    from dominions.agent.magic_strategy import load as load_graphs

    out: dict[int, dict] = {}

    def add(type_id, spell_id, source):
        type_id = _int(type_id)
        if type_id is None:
            return
        row = out.setdefault(type_id, {"spell_id": _int(spell_id), "sources": []})
        if row["spell_id"] is None:
            row["spell_id"] = _int(spell_id)
        if source not in row["sources"]:
            row["sources"].append(source)

    for name, package in load_catalog().items():
        chassis = package.get("chassis") or {}
        if (chassis.get("acquisition") == "summon"
                and chassis.get("summon_kind") == "commander"):
            add(chassis.get("type_id"), chassis.get("spell_id"), f"combatant_packages:{name}")
    for profile in load_graphs().get("profiles") or ():
        if profile.get("role") == COMBATANT_ROLE and profile.get("chassis_type") is not None:
            add(profile.get("chassis_type"), profile.get("spell_id"),
                f"magic_strategy_graphs:{profile.get('id')}")
    if not out:
        raise RuntimeError(
            "no high-value summoned commander in configs/combatant_packages.yaml or "
            "configs/magic_strategy_graphs.yaml: the engagement tracker would report an "
            "empty board rather than 'nothing was summoned'"
        )
    return out


@lru_cache(maxsize=4)
def type_names(gamedata_db: str) -> dict[int, str]:
    con = sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return {
            _int(i): n for i, n in con.execute("SELECT id, name FROM BaseU") if _int(i) is not None
        }
    finally:
        con.close()


def fought_this_turn(obs: Observation) -> set[int]:
    """Instance ids of OUR commanders that stood in a battle decoded from this turn's file.

    `Observation.battles` comes from `formats/trn_battles.find_battles`: the engine's own
    battle records, one commander block per participant with its instance id. This is a
    decoded fact about a fight that happened, not an inference from a changed count."""
    out: set[int] = set()
    for battle in obs.battles or ():
        for commander in battle.get("commanders") or ():
            iid = _int(commander.get("instance_id"))
            if iid is not None and commander.get("nation") == obs.nation_id:
                out.add(iid)
    return out


def attack_ordered_last_turn(store: BeliefStore, turn: int) -> set[int]:
    """Commanders the previous turn actually marched onto a province we did not own."""
    out: set[int] = set()
    for mission in store.read("attack_mission", turn=turn - 1):
        try:
            ids = json.loads(mission.get("commanders") or "[]")
        except (TypeError, ValueError):
            continue
        out.update(i for i in (_int(c) for c in ids) if i is not None)
    return out


def military_ordered_last_turn(store: BeliefStore, turn: int) -> set[int]:
    """Commanders that carried an APPLIED military-lane order on the previous turn.

    `order_audit` records every proposed order with the writer's own refusal; an order the
    orders file dropped is `applied = 0` and does not count as a deployment."""
    return {
        iid
        for row in store.read("order_audit", turn=turn - 1)
        if row.get("lane") == "military" and row.get("applied") == 1
        and (iid := _int(row.get("commander"))) is not None
    }


class SummonEngagement:
    """Tracker: per turn, per high-value summon type -- alive, ordered at an enemy, fought."""

    name = "summon_engagement"
    version = 1
    needs = ("unit.own",)

    tables = (
        TableSpec(
            "belief_summon_engagement",
            {
                "nation": "INTEGER",
                "unit_type": "INTEGER",
                "name": "TEXT",
                "spell_id": "INTEGER",
                "catalog": "TEXT",
                "alive": "INTEGER",
                "fought": "INTEGER",
                "attack_ordered": "INTEGER",
                "military_ordered": "INTEGER",
                "idle": "INTEGER",
                "alive_ids": "TEXT",
                "fought_ids": "TEXT",
                "ordered_ids": "TEXT",
                "idle_ids": "TEXT",
            },
            key=("nation", "unit_type"),
            volatility={
                "alive": Volatility.FAST.value,
                "fought": Volatility.FAST.value,
                "attack_ordered": Volatility.FAST.value,
                "military_ordered": Volatility.FAST.value,
                "idle": Volatility.FAST.value,
            },
        ),
    )

    def __init__(self, gamedata_db=None):
        if not gamedata_db:
            raise ValueError(
                "SummonEngagement needs the gamedata oracle for the unit-type names it "
                "reports; a row naming type 519 and nothing else is unreadable"
            )
        self.gamedata_db = str(gamedata_db)

    def update(self, obs: Observation, store: BeliefStore) -> None:
        if obs.nation_id is None:
            return
        catalog = high_value_summons()
        names = type_names(self.gamedata_db)
        alive: dict[int, set[int]] = {type_id: set() for type_id in catalog}
        for unit in obs.units:
            type_id = _int(unit.get("type_id"))
            if (unit.get("nation") != obs.nation_id or type_id not in alive
                    or not unit.get("is_commander") or unit.get("is_mount")):
                continue
            iid = _int(unit.get("instance_id"))
            if iid is not None:
                alive[type_id].add(iid)
        fought = fought_this_turn(obs)
        attacked = attack_ordered_last_turn(store, obs.turn)
        ordered = military_ordered_last_turn(store, obs.turn)
        basis = (
            "own living commanders of each catalogued summon chassis x this turn's decoded "
            "battle records (formats/trn_battles) x last turn's attack_mission and applied "
            "military-lane order_audit rows"
        )
        rows = []
        for type_id, meta in sorted(catalog.items()):
            ids = alive[type_id]
            engaged = ids & (attacked | ordered)
            rows.append({
                "turn": obs.turn,
                "turn_seen": obs.turn,
                "confidence": 1.0,
                "basis": basis,
                "nation": int(obs.nation_id),
                "unit_type": type_id,
                "name": names.get(type_id, ""),
                "spell_id": meta["spell_id"],
                "catalog": ",".join(meta["sources"]),
                "alive": len(ids),
                "fought": len(ids & fought),
                "attack_ordered": len(ids & attacked),
                "military_ordered": len(ids & ordered),
                "idle": len(ids - engaged),
                "alive_ids": json.dumps(sorted(ids)),
                "fought_ids": json.dumps(sorted(ids & fought)),
                "ordered_ids": json.dumps(sorted(engaged)),
                "idle_ids": json.dumps(sorted(ids - engaged)),
            })
        store.write("belief_summon_engagement", rows)
