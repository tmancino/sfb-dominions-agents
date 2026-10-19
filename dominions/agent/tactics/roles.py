"""What KIND of soldier is this? -- unit types to tactical ROLES, from the gamedata oracle.

Plain English. A playbook cannot say "put the archers behind the pikes" until something
knows which unit is an archer. This turns a `BaseU` id into a role name (`archer`,
`heavy_infantry`, `cavalry`, `chaff`, `giant`, `undead`, `summon`, `mage`, ...) using
public rules knowledge only: the unit's own stats and its weapons' ammunition.

The rules are DATA (`roles.toml`), not code: an ordered list of `[[role]]` entries, each
a name plus conditions on numeric or boolean unit fields. The first match wins, and the
last entry is the catch-all. That is what lets a genetic algorithm (or a human) add a
category -- "neutrals", "sacred elites", "flying summons" -- or move a threshold without
touching the tactician, and lets `Playbook` carry the role file's hash as part of its
identity so a changed taxonomy is a new coordinate, never a silent redefinition.

Fields a condition may name are the `BaseU` columns plus these derived ones:
  `type_id`      the public unit type, for narrowly tested specialist roles
  `ranged`       the unit carries a weapon with ammunition (a real missile weapon)
  `ammo`         that weapon's ammunition (0 when it has none)
  `is_summon`    the type is only ever summoned (`summon` non-zero) -- no recruit cost
  `is_commander` the type appears in a nation's fort-leader or pretender list. NOT the
                 `leader` column: that is 50 for most of the roster (plain infantry
                 included), so reading it as "leads troops" made every soldier a
                 commander. Same oracle `decode_2h.leader_types_from_db` uses.
  `armor_cost`   the resource cost of everything the type wears (`armors.rcost`), the
                 oracle's only measure of how heavily armoured it is -- the armour table
                 carries no protection value
  `gold`         `basecost` normalised (the engine's 10000-flag stripped, see attack_odds)
"""
from __future__ import annotations

import sqlite3
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROLES_TOML = Path(__file__).with_name("roles.toml")

#: The engine writes some costs with a 10000 flag (see `beliefs.attack_odds.unit_gold_cost`).
_COST_FLAG = 10000


class RoleRulesError(ValueError):
    """The role file names a field or an operator this classifier cannot evaluate."""


_OPS = {"gte": lambda a, b: a >= b, "lte": lambda a, b: a <= b, "gt": lambda a, b: a > b,
        "lt": lambda a, b: a < b, "eq": lambda a, b: a == b, "ne": lambda a, b: a != b,
        "truthy": lambda a, b: bool(a) == bool(b)}


@dataclass(frozen=True)
class RoleRule:
    name: str
    conditions: tuple[tuple[str, str, float], ...]      # (field, op, value)

    def matches(self, unit: dict) -> bool:
        for fld, op, value in self.conditions:
            if fld not in unit:
                raise RoleRulesError(f"role {self.name!r} names unit field {fld!r}, which the oracle does not provide")
            if op not in _OPS:
                raise RoleRulesError(f"role {self.name!r} uses operator {op!r}; known: {sorted(_OPS)}")
            if not _OPS[op](unit[fld], value):
                return False
        return True


def load_rules(path: Path = ROLES_TOML) -> tuple[RoleRule, ...]:
    doc = tomllib.loads(Path(path).read_text())
    rules = []
    for entry in doc.get("role", []):
        conds = tuple((c["field"], c.get("op", "gte"), c["value"]) for c in entry.get("when", []))
        rules.append(RoleRule(name=entry["name"], conditions=conds))
    if not rules:
        raise RoleRulesError(f"{path} defines no roles")
    if rules[-1].conditions:
        raise RoleRulesError(f"{path}: the last role must be the unconditional catch-all")
    return tuple(rules)


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def unit_facts(db_path: Path) -> dict[int, dict]:
    """`{type_id: {field: value}}` for every unit type, with the derived fields above."""
    con = sqlite3.connect(str(db_path))
    try:
        cols = [r[1] for r in con.execute("PRAGMA table_info(BaseU)")]
        ammo = {}
        try:
            for wid, a in con.execute("SELECT id, ammo FROM weapons"):
                ammo[str(wid)] = _num(a)
        except sqlite3.OperationalError:
            ammo = {}
        armour = {}
        try:
            for aid, rcost in con.execute("SELECT id, rcost FROM armors"):
                armour[str(aid)] = _num(rcost)
        except sqlite3.OperationalError:
            armour = {}
        leaders: set[str] = set()
        for table in ("fort_leader_types_by_nation", "pretender_types_by_nation"):
            try:
                leaders.update(str(m) for (m,) in con.execute(f"SELECT monster_number FROM {table}"))
            except sqlite3.OperationalError:
                continue
        from dominions.agent.tactics.pricing import gold_costs
        prices = gold_costs(db_path)
        out: dict[int, dict] = {}
        quoted = ", ".join(f'"{c}"' for c in cols)          # some columns are SQL keywords ("unique")
        for row in con.execute(f"SELECT {quoted} FROM BaseU"):
            rec = dict(zip(cols, row, strict=True))
            try:
                tid = int(rec["id"])
            except (TypeError, ValueError):
                continue
            facts = {k: _num(v) for k, v in rec.items() if k not in ("name", "id")}
            shots = max((ammo.get(str(rec.get(f"wpn{i}")), 0.0) for i in range(1, 8)), default=0.0)
            cost = _num(rec.get("basecost"))
            facts.update({
                "type_id": tid,
                "ammo": shots,
                "ranged": 1.0 if 0 < shots < 1000 else 0.0,      # >=1000 is a spell-like effect, not a bow
                "is_summon": 1.0 if _num(rec.get("summon")) else 0.0,
                "is_commander": 1.0 if str(rec.get("id")) in leaders else 0.0,
                "armor_cost": sum(armour.get(str(rec.get(f"armor{i}")), 0.0) for i in range(1, 5)),
                "gold": float(prices.get(tid, cost % _COST_FLAG if cost >= _COST_FLAG else cost)),
                "name": rec.get("name", ""),
            })
            out[tid] = facts
        return out
    finally:
        con.close()


#: `unit_facts` reads the whole BaseU table (0.9 s); a RoleBook was built EVERY TURN (profile
#: 2026-09-04: 8.4 s of a 21 s eight-turn game). The game database does not change within a
#: process, so the facts are read once per database path.
_FACTS: dict[str, dict] = {}


def _facts_cached(db_path: str) -> dict:
    if db_path not in _FACTS:
        _FACTS[db_path] = unit_facts(db_path)
    return _FACTS[db_path]


class RoleBook:
    """Unit type -> role name, by the rules in `roles.toml` and the gamedata oracle."""

    def __init__(self, db_path: Path, rules_path: Path = ROLES_TOML):
        self.rules = load_rules(rules_path)
        self.facts = _facts_cached(str(Path(db_path).resolve()))
        self.rules_path = Path(rules_path)
        self._cache: dict[int, str] = {}

    @property
    def role_names(self) -> tuple[str, ...]:
        return tuple(r.name for r in self.rules)

    def role(self, type_id: int) -> str:
        if type_id in self._cache:
            return self._cache[type_id]
        facts = self.facts.get(type_id)
        if facts is None:
            self._cache[type_id] = "unknown"          # a type the oracle does not carry: never guessed
            return "unknown"
        for rule in self.rules:
            if rule.matches(facts):
                self._cache[type_id] = rule.name
                return rule.name
        self._cache[type_id] = "unknown"
        return "unknown"

    def name(self, type_id: int) -> str:
        return str(self.facts.get(type_id, {}).get("name", type_id))

    def roles_of(self, counts: dict[int, int]) -> dict[str, int]:
        """`{type_id: n}` -> `{role: n}`."""
        out: dict[str, int] = {}
        for tid, n in counts.items():
            out[self.role(tid)] = out.get(self.role(tid), 0) + n
        return out
