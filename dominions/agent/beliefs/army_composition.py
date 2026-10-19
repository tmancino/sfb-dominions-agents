"""`ArmyComposition`: the whole nation's roster, counted by unit TYPE, every turn.

Plain English. Until now nothing in the harness could answer "how many Black Plate
Infantry do we own, in total, this turn?". `belief_mage` writes one row per individual
mage; `belief_national_garrison` describes a RIVAL's stack at one province after a
battle. Neither is the army. So a lane could not see its own force grow or shrink, and
the post-game report could not show what a game actually built.

This tracker writes the aggregate: one row per (unit type, role, source) per turn, with
the count of everything we own anywhere on the map.

- **role** -- `leader` (a commander: it takes orders and leads), `troop` (a soldier),
  `mount` (a commander's steed, counted so nothing silently disappears; a mount is not a
  soldier, and `agent/deployment.py` has always excluded it from the soldier count).
  The role comes from perception's own `is_commander`/`is_mount`, which are already the
  gamedata oracle's answer (`decode_2h.leader_types_from_db` plus the observed commander
  numbers), never a guess from a name.

- **source** -- how a body of this type can come to us, from the gamedata oracle only:

  | source | the oracle's evidence |
  |---|---|
  | `recruited` | the type is on our nation's own menu (`fort_troop_types_by_nation` / `fort_leader_types_by_nation` for OUR nation number) and no ritual summons it |
  | `summoned` | a ritual spell's own effect produces this type (`effects_spells.ritual = 1` with `effect_number` 1 = troops or 21 = commander, `raw_argument` = the type), and we cannot recruit it |
  | `ambiguous` | BOTH are true of the type -- the body in front of us could have come either way, and the observation does not say which |
  | `unattributed` | NEITHER -- a pretender, a hero, a mercenary company, a unit taken with a province. Real, ours, and of unknown provenance |

  A **mount is never bought on its own**: it arrives under whoever rides it, so no mount
  type is on any menu and no ritual names one, and asking the two tables about the mount
  itself always answered `unattributed`. The oracle does carry the link -- `BaseU.mountmnr`
  is the mount a rider type brings -- so a mount's source is its RIDERS' source: if any
  type that rides it is on our menu the mount came with a purchase. Measured 2026-09-18
  against the pulled `gamedata.sqlite3`: 112 mount types, exactly one (3519 Black Destrier,
  ridden by 69 Black Knight and 70 Black Lord, both Ulm's own) is recruitable for Ulm;
  no mount has both a recruitable and a summonable rider, and three mount types a ritual
  summons outright are still answered by the direct check.

  The `.trn` carries no origin field on a unit record: nothing in the observation says
  "this Vine Ogre was summoned". The evidence is therefore about the TYPE, from the
  rules, which is exactly how `agent/recruit_mix.summonable` already reads summons.
  Measured 2026-09-16 against the pulled `gamedata.sqlite3`: 387 unit types are the
  product of a ritual summon; across ALL nations exactly one national menu touches that
  set (nation 23, Oni Shugo 1276), and Ulm's own 24-type menu does not. So the split is
  exact for this agent, and `ambiguous` exists for the one nation where it would not be.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from functools import lru_cache
from pathlib import Path

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.types import Observation

#: `effects_spells.effect_number` for the two ritual effects that put a body on the map.
SUMMON_EFFECTS = (1, 21)


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@lru_cache(maxsize=4)
def summoned_types(gamedata_db: str) -> frozenset[int]:
    """Every unit type a RITUAL summon spell produces, from the oracle's own effect rows.

    An oracle without `effects_spells` cannot answer this; it raises rather than report
    an empty set, because "no summonable type" would silently label every summon
    `recruited` (fallbacks fail loud)."""
    con = sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        if not con.execute(
            "SELECT name FROM sqlite_master WHERE name = 'effects_spells'"
        ).fetchone():
            raise RuntimeError(
                f"{gamedata_db} has no effects_spells table: the summon oracle is absent "
                "(rebuild the gamedata artefact -- gamedata/build_db.py declares it)"
            )
        out = set()
        for effect, argument in con.execute(
            "SELECT e.effect_number, e.raw_argument FROM spells s "
            "JOIN effects_spells e ON e.record_id = s.effect_record_id WHERE e.ritual = '1'"
        ):
            if _int(effect) in SUMMON_EFFECTS and _int(argument):
                out.add(_int(argument))
        return frozenset(out)
    finally:
        con.close()


@lru_cache(maxsize=8)
def recruitable_types(gamedata_db: str, nation_id: int) -> frozenset[int]:
    """Every unit type this nation can BUY: its own national menu, the same two tables
    `agent/coordinator` already prices recruitment from.

    A conquered province's own population menu (`agent/tactics/poptypes`) is deliberately
    NOT unioned in. That table is the union over every population type on every map, and
    it carries garrison monsters -- twenty of which a ritual also summons -- so folding it
    in would call twenty real summons "ambiguous" for no gain: the `.2h` writer refuses
    province recruits, so no body can reach this army that way."""
    con = sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        out = set()
        for table in ("fort_troop_types_by_nation", "fort_leader_types_by_nation"):
            for (monster,) in con.execute(
                f"SELECT monster_number FROM {table} WHERE nation_number = ?", (str(nation_id),)
            ):
                if _int(monster):
                    out.add(_int(monster))
    finally:
        con.close()
    return frozenset(out)


@lru_cache(maxsize=4)
def riders_by_mount(gamedata_db: str) -> dict[int, frozenset[int]]:
    """For each mount type, every rider type that brings it (`BaseU.mountmnr`).

    A mount is bought with its rider, never on its own, so the mount's own provenance is
    the union of its riders': a Black Destrier under a Black Knight we bought was bought."""
    con = sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        out: dict[int, set[int]] = {}
        for rider, mount in con.execute(
            "SELECT id, mountmnr FROM BaseU WHERE mountmnr IS NOT NULL AND mountmnr != ''"
        ):
            if _int(rider) and _int(mount):
                out.setdefault(_int(mount), set()).add(_int(rider))
        return {mount: frozenset(riders) for mount, riders in out.items()}
    finally:
        con.close()


@lru_cache(maxsize=4)
def type_names(gamedata_db: str) -> dict[int, str]:
    con = sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return {
            _int(i): n for i, n in con.execute("SELECT id, name FROM BaseU") if _int(i) is not None
        }
    finally:
        con.close()


class ArmyComposition:
    """Tracker: our leaders and our soldiers, by type and count, recruited and summoned."""

    name = "army_composition"
    version = 1
    needs = ("unit.own",)

    tables = (
        TableSpec(
            "belief_army_composition",
            {
                "nation": "INTEGER",
                "unit_type": "INTEGER",
                "role": "TEXT",
                "source": "TEXT",
                "name": "TEXT",
                "count": "INTEGER",
            },
            key=("nation", "unit_type", "role", "source"),
            volatility={"count": Volatility.FAST.value},
        ),
    )

    def __init__(self, gamedata_db=None):
        if not gamedata_db:
            raise ValueError(
                "ArmyComposition needs the gamedata oracle: role and source are read from it, "
                "never guessed from a unit's name"
            )
        self.gamedata_db = str(gamedata_db)

    def _source(
        self,
        type_id: int,
        role: str,
        recruitable: frozenset[int],
        summoned: frozenset[int],
        riders: dict[int, frozenset[int]],
    ) -> str:
        can_buy, can_cast = type_id in recruitable, type_id in summoned
        if role == "mount":
            # A mount is not on any menu and no ritual names one: it arrives under its
            # rider, so the rider's provenance is the mount's.
            mine = riders.get(type_id, frozenset())
            can_buy = can_buy or bool(mine & recruitable)
            can_cast = can_cast or bool(mine & summoned)
        if can_buy and can_cast:
            return "ambiguous"
        if can_cast:
            return "summoned"
        if can_buy:
            return "recruited"
        return "unattributed"

    def update(self, obs: Observation, store: BeliefStore) -> None:
        if obs.nation_id is None:
            return
        summoned = summoned_types(self.gamedata_db)
        recruitable = recruitable_types(self.gamedata_db, int(obs.nation_id))
        riders = riders_by_mount(self.gamedata_db)
        names = type_names(self.gamedata_db)
        counts: Counter = Counter()
        for unit in obs.units:
            if unit.get("nation") != obs.nation_id:
                continue
            type_id = _int(unit.get("type_id"))
            if type_id is None:
                continue
            role = (
                "mount" if unit.get("is_mount")
                else "leader" if unit.get("is_commander")
                else "troop"
            )
            counts[(type_id, role, self._source(type_id, role, recruitable, summoned, riders))] += 1
        basis = (
            "own units (unit.own) x gamedata oracle: fort/poptype menus vs ritual summon "
            "effects, a mount read through its riders (BaseU.mountmnr)"
        )
        store.write(
            "belief_army_composition",
            [
                {
                    "turn": obs.turn,
                    "turn_seen": obs.turn,
                    "confidence": 1.0,
                    "basis": basis,
                    "nation": int(obs.nation_id),
                    "unit_type": type_id,
                    "role": role,
                    "source": source,
                    "name": names.get(type_id, ""),
                    "count": count,
                }
                for (type_id, role, source), count in sorted(counts.items())
            ],
        )
