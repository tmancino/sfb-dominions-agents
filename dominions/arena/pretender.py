#!/usr/bin/env python3
"""`PretenderSpec` -- a god written down: the format a skill, a tool, a Factory
game and an eval report all share (the harness addition decided 2026-09-02).

Plain-English intent: a pretender is the one big decision a player makes before
turn 1, and today it is a screen in the client. This module makes it a small
typed record instead: chassis, awakening, dominion, six scales, eight magic
paths, bless, a name, and WHERE THE IDEA CAME FROM (`rationale`: corpus
citations). A record can be proposed by a language model from the strategy
corpus, priced and checked before it is baked, rendered onto a captured god
file with the decoded writers, stamped with a content hash, and compared A/B on
the same Factory games. That is what makes a pretender a reproducible lever
rather than a memory of one game.

What is PROVEN and what is not (fail loud, never silently cook something else):
- **Cost model** -- read off the CLIENT'S OWN DESIGNER for each (era, nation)
  by `client/capture_pretender_costs.py` into `arena/pretender_costs/
  era<N>_<nation>.json` (`NationRules`): the forms that nation is offered and
  each one's point cost (the legal chassis pool -- MA Ulm gets ~60, not the 6
  gamedata calls national; the community table said Master Alchemist 90, the
  screen says 70), each scale's cost per click in BOTH directions up to where
  the client stops moving it (the nation's own limits: MA Ulm Order/Growth/
  Luck +-2, Productivity -1..+3, Magic +1/Drain 3; temperature REFUNDS 40 either
  way), dominion candle steps (7, 14, 21, 28), awakening (+150/+350) and the
  magic schedule (a new path costs the chassis's own price, then 8k per level
  k). What still comes from gamedata: a chassis's innate paths, base dominion
  (cross-checked against the grid's group) and new-path price. A nation with
  no captured file, or a chassis not in its file, is REFUSED -- never priced
  from a manual or a table. The ENGINE checks no budget on an uploaded god
  (measured 2026-09-02) and the client's Select Pretender list paints an
  illegal god red (`client/check_pretenders.py`): that list is the acceptance
  test of this model, and `validate()` is the only per-candidate gate.
  Heat/Cold refunds depend on the nation's preferred temperature, which is
  not modelled -- noted in `Validation.unverified`, not guessed.
- **Render = BUILD** -- writes EVERY field of the spec onto any captured
  newlords file (`samples/2h/newlords_*.2h`, DVC; a 6.36 file with no
  password) with `formats.pretender_design`'s writers: chassis (type id, hit
  points and current form from gamedata), the god's name (both inline copies,
  file rebuilt around them), awakening, all eight paths, all six scales,
  dominion, the bless-effect list (4-byte records + count), then reseals with
  `formats.seal_2h`. Proven byte-exact: building the Dragon captures from the
  Stag capture reproduces them (tests). Only the template's rolled AGE is
  kept (no gamedata source; the engine accepts it). Limits that remain: only
  two bless effects have known ids, the Glamour path is not one of the eight
  decoded bytes, and a template with a password is refused.
- **Injection into a game** -- NOT solved here. Measured 2026-09-02
  (six controlled runs + two controls): the engine never reads a god
  file dropped into a game directory; it auto-designs a god for a human seat
  at the first host and leaves the file untouched (an apparent success was
  the engine rolling a Stag by chance -- the no-file control rolled one too).
  A designed god reaches a game through the client's own upload path (the
  `dom6client:local` container) or through a still-undecoded write into
  `ftherlnd` -- a user decision, recorded in the plan; nothing in this module
  pretends otherwise.

Sign convention for `scales`: the spec names each axis by its FAVOURABLE
(left-hand) side -- `order`, `productivity`, `heat`, `growth`, `luck`,
`magic` -- and a positive value means that side (`magic: -3` is Drain 3,
`order: 3` is Order 3). The writer's byte is the negation (measured: negative
byte = the left-hand name, `pretender_design.SCALE_NAMES`).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dominions.formats import pretender_design as pd
from dominions.formats import seal_2h

#: The eight magic paths, in the writer's order.
PATHS: tuple[str, ...] = pd.MAGIC_PATH_NAMES
#: Scale axes by their favourable side; same order as the writer's six.
SCALES: tuple[str, ...] = ("order", "productivity", "heat", "growth", "luck", "magic")
_WRITER_AXIS: dict[str, str] = dict(zip(SCALES, pd.SCALE_NAMES_V2))
AWAKENINGS: tuple[str, ...] = ("awake", "dormant", "imprisoned")

#: Manual pp.32-36.
BASE_POINTS = 450        #: the designer opens with 450 minus the form's cost (measured 2026-09-02)
MAGIC_STEP = 8           #: level k in a path costs 8k (measured: 16, 24, 32 after the first level)
DOMINION_LIMIT = 10
#: gamedata's placeholder `basecost` for a unit that is not bought with gold --
#: for a pretender chassis it means "form cost not in this table".
UNKNOWN_FORM_COST = 9980    #: gamedata `basecost` >= this is a "no gold cost" placeholder, not a point cost
COSTS_DIR = Path(__file__).with_name("pretender_costs")
ERA_BY_PREFIX = {"early": 1, "mid": 2, "late": 3}
#: `BaseU` column -> spec path name (gamedata's one-letter path columns).
_PATH_COLUMNS = dict(zip(("F", "A", "W", "E", "S", "D", "N", "B"), PATHS))


class InvalidPretenderSpec(ValueError):
    """The spec breaks a rule the manual or gamedata makes checkable."""


@dataclass(frozen=True)
class PretenderSpec:
    nation: str                        #: `mid_ulm` -- the Factory's nation key
    chassis: str                       #: `BaseU.name`, e.g. "Great White Stag"
    awakening: str                     #: awake | dormant | imprisoned
    dominion: int                      #: candle count, 1..10
    scales: dict[str, int] = field(default_factory=dict)   #: favourable-side names, -3..3
    paths: dict[str, int] = field(default_factory=dict)    #: TOTAL level per path (innate included)
    bless: tuple[str, ...] = ()        #: effect names from `pretender_design.BLESS_EFFECT_NAMES`
    name: str = ""                     #: the god's in-game name, WRITTEN INTO THE FILE; at most pd.NAME_MAX
    rationale: tuple[str, ...] = ()    #: corpus citations, e.g. "yt:FhXTLkLub-s #44"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bless"] = list(self.bless)
        d["rationale"] = list(self.rationale)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict) -> PretenderSpec:
        return cls(nation=d["nation"], chassis=d["chassis"], awakening=d["awakening"],
                   dominion=int(d["dominion"]), scales=dict(d.get("scales", {})),
                   paths=dict(d.get("paths", {})), bless=tuple(d.get("bless", ())),
                   name=d.get("name", ""), rationale=tuple(d.get("rationale", ())))

    @classmethod
    def load(cls, path: Path) -> PretenderSpec:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def content_hash(self) -> str:
        """Hash of the DESIGN only (not name or rationale), so two specs that
        would bake the same god hash the same."""
        design = {"nation": self.nation, "chassis": self.chassis, "awakening": self.awakening,
                  "dominion": self.dominion, "scales": {k: self.scales.get(k, 0) for k in SCALES},
                  "paths": {k: self.paths.get(k, 0) for k in PATHS}, "bless": sorted(self.bless)}
        return hashlib.sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class ChassisData:
    """The per-chassis inputs of the cost model, from gamedata `BaseU`."""

    id: int
    name: str
    form_cost: int | None       #: gamedata's own number when it states one; else None (the rules file prices)
    base_dominion: int
    new_path_cost: int
    innate: dict[str, int]      #: path -> innate level (0 omitted)
    scale_shift: dict[str, int] = field(default_factory=dict)  #: axis -> gamedata `more<scale>` (0 omitted)


#: gamedata `BaseU` columns that shift a chassis's scale RANGE toward the named
#: side by one step each (measured 2026-09-02: the red Dragon, moreprod -1 /
#: moreheat +1, caps Productivity at 2 and reaches Heat 3 where the Stag, with
#: none, caps Productivity at 3 and Heat at 2 for the same nation).
_SHIFT_COLUMNS = {"order": "moreorder", "productivity": "moreprod", "heat": "moreheat",
                  "growth": "moregrowth", "luck": "moreluck", "magic": "moremagic"}


@dataclass(frozen=True)
class NationRules:
    """One (era, nation)'s design rules as the client's designer showed them
    (`client/capture_pretender_costs.py`). Sign convention as the spec's: a
    positive scale value is the favourable side."""

    era: int
    nation: str
    chassis: dict[str, int]                              #: form name -> point cost (the legal pool)
    dominion_group: dict[str, int]                       #: form name -> the grid's "Dominion N" group
    ambiguous: dict[str, tuple[int, ...]]                #: one name, several prices: not usable by name
    scale_cost: dict[str, tuple[tuple[int, ...], tuple[int, ...]]]  #: axis -> (per-click cost favourable, unfavourable)
    dominion_steps: tuple[int, ...]                      #: cost of the 1st, 2nd, ... candle above base
    awakening: dict[str, int]                            #: "dormant"/"imprisoned" -> points gained
    path_levels_after_first: tuple[int, ...]             #: measured cost of levels 2, 3, ... in a path
    source: str
    rules_form: str = ""                                 #: the (modifier-free) form the rules were clicked on
    chassis_ranges: dict[str, dict[str, tuple[int, int]]] = field(default_factory=dict)  #: measured per form

    def scale_range(self, axis: str, chassis: str | None = None,
                    chassis_shift: dict[str, int] | None = None) -> tuple[int, int]:
        """The range the client allows on this axis: the nation's own (clicked on
        a modifier-free form) for a form with no gamedata `more<scale>` on the
        axis, else the range MEASURED on that form. Measured 2026-09-02: a
        form's modifier does not simply add to the nation's (the Titan of the
        Forge, moreprod +1, still caps at Ulm's +3), so it is never predicted."""
        measured = self.chassis_ranges.get(chassis or "", {}).get(axis)
        if measured is not None:
            return measured
        if (chassis_shift or {}).get(axis, 0):
            raise InvalidPretenderSpec(
                f"{chassis!r} carries a gamedata scale modifier on {axis} and its range was not "
                f"measured by the capture -- run the capture again (it measures every such form)")
        fav, unfav = self.scale_cost[axis]
        return -len(unfav), len(fav)


def _default_gamedata() -> Path:
    from dominions.arena.game_factory import _gamedata_db
    return _gamedata_db()


def chassis_scale_shift(gamedata_db: Path, chassis: str) -> dict[str, int]:
    """`more<scale>` per axis for one chassis (spec sign convention: +1 moves
    the whole range one step toward the favourable-named side)."""
    con = _open(gamedata_db)
    try:
        rows = _pretender_rows(con, chassis, ", ".join(_SHIFT_COLUMNS.values()))
    finally:
        con.close()
    if not rows:
        raise InvalidPretenderSpec(f"{chassis!r} is not a pretender chassis in gamedata (no startdom)")
    if len(rows) > 1:
        raise InvalidPretenderSpec(f"{chassis!r} names {len(rows)} different pretender chassis in gamedata")
    return {axis: int(v) for axis, v in zip(_SHIFT_COLUMNS, rows[0][5:]) if str(v or "").strip() not in ("", "0")}


def era_of(nation: str) -> int:
    prefix = nation.split("_", 1)[0]
    if prefix not in ERA_BY_PREFIX:
        raise InvalidPretenderSpec(f"nation key {nation!r} does not start with early_/mid_/late_")
    return ERA_BY_PREFIX[prefix]


def nation_rules(nation: str, costs_dir: Path = COSTS_DIR, gamedata_db: Path | None = None) -> NationRules:
    """The captured rules for `nation` (its era is in the key), or a loud
    refusal naming the capture command -- never a manual's numbers."""
    era = era_of(nation)
    path = Path(costs_dir) / f"era{era}_{nation}.json"
    if not path.exists():
        raise InvalidPretenderSpec(
            f"no captured design rules for {nation!r} (era {era}): {path} is missing -- run "
            f"`python3 -m dominions.client.capture_pretender_costs --era {era} --nation {nation}`")
    return rules_from_capture(json.loads(path.read_text()), gamedata_db)


def rules_from_capture(doc: dict, gamedata_db: Path | None = None) -> NationRules:
    if doc.get("predicted"):
        raise InvalidPretenderSpec("a PREDICTED price table (arena/pretender_costs_predict.py) is a plan and a "
                                   "check, never the validator's input -- capture the nation off the client")
    """Turn a capture document into rules. A name the grid shows at two
    different prices (MA Ulm: "Asynja" 230 and 260) is two chassis a name
    cannot tell apart, so it is kept as AMBIGUOUS and refused by `cost()`;
    same-price namesakes (the four "Dragon"s, all 260) stay usable, since the
    rendered id's cost is the cost either way. A capture whose magic schedule
    is not 8k per level is refused, since the model assumes it."""
    chassis: dict[str, int] = {}
    group: dict[str, int] = {}
    prices: dict[str, set[int]] = {}
    for c in doc["chassis"]:
        name, cost = c["chassis"], int(c["form_cost"])
        prices.setdefault(name, set()).add(cost)
        chassis[name] = cost
        group[name] = int(c["dominion_group"])
    ambiguous = {n: tuple(sorted(p)) for n, p in prices.items() if len(p) > 1}
    for n in ambiguous:
        chassis.pop(n)
        group.pop(n)
    r = doc["rules"]
    levels = {tuple(v[1:]) for v in r["path_level_costs"].values()}
    if len(levels) != 1 or any(v != MAGIC_STEP * (k + 2) for k, v in enumerate(next(iter(levels)))):
        raise InvalidPretenderSpec(f"captured path schedule {r['path_level_costs']} is not 8k per level")
    form = doc["rules"].get("rules_form")
    if form is None:
        raise InvalidPretenderSpec("capture does not say which form its rules were clicked on (rules_form)")
    if form not in chassis:
        raise InvalidPretenderSpec(f"the rules form {form!r} is not in the capture's chassis list")
    db = gamedata_db if gamedata_db is not None else _default_gamedata()
    if chassis_scale_shift(db, form):
        raise InvalidPretenderSpec(f"the rules form {form!r} carries gamedata scale modifiers; the rules "
                                   "must be clicked on a modifier-free form")
    ranges = {name: {axis: (int(lo), int(hi)) for axis, (lo, hi) in axes.items()}
              for name, axes in doc.get("chassis_ranges", {}).items()}
    return NationRules(
        era=int(doc["era"]), nation=doc["nation"], chassis=chassis, dominion_group=group, ambiguous=ambiguous,
        rules_form=form, chassis_ranges=ranges,
        scale_cost={a: (tuple(v["favourable_click_costs"]), tuple(v["unfavourable_click_costs"]))
                    for a, v in r["scales"].items()},
        dominion_steps=tuple(r["dominion_step_costs"]),
        awakening={k: int(v) for k, v in r["awakening"].items()},
        path_levels_after_first=next(iter(levels)),
        source=f"{doc.get('source', 'capture')} {doc.get('captured', '')}".strip())


def _open(gamedata_db: Path) -> sqlite3.Connection:
    path = Path(gamedata_db)
    if not path.exists() or path.stat().st_size < 100_000:
        raise FileNotFoundError(f"gamedata database absent or an unpopulated stub: {path}")
    return sqlite3.connect(str(path))


def split_chassis(chassis: str) -> tuple[str, int | None]:
    """"Dragon#216" -> ("Dragon", 216): a namesake pinned to one gamedata id."""
    name, sep, id_ = chassis.partition("#")
    if not sep:
        return chassis, None
    if not id_.isdigit():
        raise InvalidPretenderSpec(f"chassis {chassis!r}: the part after '#' must be a gamedata id")
    return name, int(id_)


def _pretender_rows(con: sqlite3.Connection, chassis: str, cols: str) -> list:
    name, id_ = split_chassis(chassis)
    rows = con.execute(f"SELECT id, name, basecost, startdom, pathcost, {cols} FROM BaseU WHERE name = ?",
                       (name,)).fetchall()
    rows = [r for r in rows if str(r[3] or "").strip() not in ("", "0")]
    if id_ is not None:
        rows = [r for r in rows if int(r[0]) == id_]
    return rows


def chassis_data(gamedata_db: Path, chassis: str) -> ChassisData:
    """Look one pretender chassis up by `BaseU.name` ("Name#id" pins one of
    several namesakes). A unit with no starting dominion (`startdom`) is not a
    pretender chassis and is refused. The form cost is gamedata's when it
    states one, else None (the rules file prices)."""
    con = _open(gamedata_db)
    try:
        rows = _pretender_rows(con, chassis, ", ".join(_PATH_COLUMNS))
    finally:
        con.close()
    if not rows:
        raise InvalidPretenderSpec(f"{chassis!r} is not a pretender chassis in gamedata (no startdom)")
    if len(rows) > 1:
        # five different "Dragon"s with different innate paths and scale modifiers: a
        # name cannot say which one a capture measured or a render would bake
        raise InvalidPretenderSpec(
            f"{chassis!r} names {len(rows)} different pretender chassis in gamedata "
            f"(ids {[int(x[0]) for x in rows]}) -- not usable by name")
    r = rows[0]
    form = int(r[2])
    innate = {p: int(v) for p, v in zip(PATHS, r[5:]) if str(v or "").strip() not in ("", "0")}
    return ChassisData(id=int(r[0]), name=r[1], form_cost=None if form >= UNKNOWN_FORM_COST else form,
                       base_dominion=int(r[3]), new_path_cost=int(r[4] or 0), innate=innate,
                       scale_shift=chassis_scale_shift(gamedata_db, chassis))


def national_chassis(gamedata_db: Path, nation_id: int) -> set[str]:
    """Chassis names gamedata lists as this nation's own (national) pretenders.
    Generic chassis availability per nation is NOT in gamedata."""
    con = _open(gamedata_db)
    try:
        return {r[0] for r in con.execute(
            "SELECT b.name FROM pretender_types_by_nation p JOIN BaseU b ON CAST(b.id AS INTEGER) = CAST(p.monster_number AS INTEGER) "
            "WHERE p.nation_number = ?", (str(nation_id),))}
    finally:
        con.close()


@dataclass(frozen=True)
class CostBreakdown:
    form: int | None
    magic: int
    dominion: int
    scales: int                 #: net: clicks toward the favourable side cost, away refund
    budget: int                 #: 450 + awakening bonus
    bless_points: int           #: available, from paths
    total: int | None           #: None when the form cost is unknown
    remaining: int | None


def _magic_cost(added: int, new_path: bool, new_path_cost: int) -> int:
    if added <= 0:
        return 0
    cumulative = MAGIC_STEP * added * (added + 1) // 2      # 8 + 16 + ... + 8k
    if new_path:
        cumulative += new_path_cost - MAGIC_STEP            # the first level costs pathcost, not 8
    return cumulative


def _scale_cost(rules: NationRules, axis: str, value: int, ch: ChassisData) -> int:
    """Per-click costs as captured; the RANGE is the nation's shifted by the
    chassis. A shifted range keeps the same click prices (measured: the red
    Dragon's Heat 3 was a third -40 refund)."""
    lo, hi = rules.scale_range(axis, ch.name, ch.scale_shift)
    if not lo <= value <= hi:
        raise InvalidPretenderSpec(
            f"scale {axis}={value} is outside what the client allows {rules.nation} on "
            f"{ch.name!r}: {(lo, hi)}")
    fav, unfav = rules.scale_cost[axis]
    if value > 0:
        return sum((fav + fav[-1:] * 3)[:value])
    return sum((unfav + unfav[-1:] * 3)[:-value])


def cost(spec: PretenderSpec, gamedata_db: Path, rules: NationRules | None = None) -> CostBreakdown:
    """Price `spec` by the captured rules of its nation (loaded from
    `COSTS_DIR` unless given). Raises `InvalidPretenderSpec` for a chassis the
    nation is not offered, a scale outside the client's range, or more
    dominion/awakening than the capture priced."""
    rules = nation_rules(spec.nation) if rules is None else rules
    if spec.chassis in rules.ambiguous:
        raise InvalidPretenderSpec(
            f"{spec.chassis!r} names {len(rules.ambiguous[spec.chassis])} different forms "
            f"({rules.ambiguous[spec.chassis]} points) that a name cannot tell apart -- not usable")
    if spec.chassis not in rules.chassis:
        raise InvalidPretenderSpec(
            f"{spec.chassis!r} is not a form the client offers {rules.nation} "
            f"(captured pool of {len(rules.chassis)}; source: {rules.source})")
    ch = chassis_data(gamedata_db, spec.chassis)
    form = rules.chassis[spec.chassis]     # the screen's price; the dump's `basecost` lags the build (Draugadrott 150 vs 170)
    if rules.dominion_group[spec.chassis] != ch.base_dominion:
        raise InvalidPretenderSpec(
            f"gamedata gives {spec.chassis!r} base dominion {ch.base_dominion}, the grid "
            f"groups it under Dominion {rules.dominion_group[spec.chassis]}")
    magic = 0
    for p in PATHS:
        total = spec.paths.get(p, ch.innate.get(p, 0))
        innate = ch.innate.get(p, 0)
        magic += _magic_cost(total - innate, innate == 0, ch.new_path_cost)
    added_dom = spec.dominion - ch.base_dominion
    if added_dom > len(rules.dominion_steps):
        raise InvalidPretenderSpec(
            f"dominion {spec.dominion} is {added_dom} above base; the capture priced only "
            f"{len(rules.dominion_steps)} steps")
    dominion = sum(rules.dominion_steps[:added_dom]) if added_dom > 0 else 0
    scales = sum(_scale_cost(rules, s, spec.scales.get(s, 0), ch) for s in SCALES)
    if spec.awakening != "awake" and spec.awakening not in rules.awakening:
        raise InvalidPretenderSpec(f"awakening {spec.awakening!r} was not priced by the capture")
    budget = BASE_POINTS + (0 if spec.awakening == "awake" else rules.awakening[spec.awakening])
    bless_points = sum(max(0, spec.paths.get(p, ch.innate.get(p, 0)) - 1) for p in PATHS)
    total = form + magic + dominion + scales
    return CostBreakdown(form=form, magic=magic, dominion=dominion, scales=scales,
                         budget=budget, bless_points=bless_points, total=total,
                         remaining=budget - total)


#: What a bless effect COSTS, read off the client's own "Add Bless Effect" menu
#: (2026-09-15): the path level the menu's icon column demands, and the bless
#: points the design screen's "(N bless points left)" counter took for it.
#: A god's bless points are `sum(level - 1)` over its paths -- measured on the
#: capture design (Water 1 / Earth 3 / Astral 5 / Nature 2 showed 7, and the two
#: effects below left 1). Only measured effects appear; anything else is
#: reported as unverified rather than assumed free.
#:   name -> (required path, required level, bless points)
BLESS_REQUIREMENTS: dict[str, tuple[str, int, int]] = {
    "reinvigoration": ("earth", 2, 2),
    "far_caster": ("astral", 4, 4),
}


@dataclass(frozen=True)
class Validation:
    unverified: tuple[str, ...]     #: rules that exist but this code cannot check
    cost: CostBreakdown


def validate(spec: PretenderSpec, gamedata_db: Path, rules: NationRules | None = None) -> Validation:
    """Raise `InvalidPretenderSpec` on every checkable rule; return what
    could NOT be checked, named, so a caller never mistakes silence for proof."""
    problems: list[str] = []
    rules = nation_rules(spec.nation) if rules is None else rules
    if spec.awakening not in AWAKENINGS:
        problems.append(f"awakening must be one of {AWAKENINGS}, got {spec.awakening!r}")
    if not 1 <= spec.dominion <= DOMINION_LIMIT:
        problems.append(f"dominion {spec.dominion} outside 1..{DOMINION_LIMIT}")
    for axis, value in spec.scales.items():
        if axis not in SCALES:
            problems.append(f"unknown scale {axis!r} (known: {SCALES})")
    for path, level in spec.paths.items():
        if path not in PATHS:
            problems.append(f"unknown path {path!r} (known: {PATHS})")
        elif not 0 <= level <= 10:
            problems.append(f"path {path}={level} outside 0..10")
    # The name is written into the file, and the engine's field holds 35 characters.
    # An over-long name is not truncated -- it builds a god the engine refuses every
    # lab order. See pretender_design.NAME_MAX for the measurement.
    if len(spec.name) > pd.NAME_MAX:
        problems.append(
            f"name is {len(spec.name)} characters; the engine's field holds {pd.NAME_MAX} "
            "and a longer one builds a god that can never research, forge or cast "
            "(pretender_design.NAME_MAX). Name the god; describe it in `rationale`.")
    known_bless = set(pd.BLESS_EFFECT_NAMES.values())
    for b in spec.bless:
        if b not in known_bless:
            problems.append(f"bless effect {b!r} is not a decoded effect (known: {sorted(known_bless)})")
    if len(spec.bless) > 2:
        problems.append("more than TWO bless effects is not a decoded file shape "
                        "(zero, one and two are verified against the client's own saves)")
    if len(set(spec.bless)) != len(spec.bless):
        problems.append(f"the same bless effect twice: {spec.bless}")
    try:
        ch = chassis_data(gamedata_db, spec.chassis)
    except InvalidPretenderSpec as exc:
        problems.append(str(exc))
        ch = None
    if ch is not None:
        for p, innate in ch.innate.items():
            if p in spec.paths and spec.paths[p] < innate:
                problems.append(f"path {p}={spec.paths[p]} is below the chassis's innate {innate}")
        if spec.dominion < ch.base_dominion:
            problems.append(f"dominion {spec.dominion} is below the chassis's base {ch.base_dominion}")
    if problems:
        raise InvalidPretenderSpec("; ".join(problems))
    breakdown = cost(spec, gamedata_db, rules)
    unverified = []
    if breakdown.remaining < 0:
        raise InvalidPretenderSpec(
            f"over budget by {-breakdown.remaining} points ({breakdown.total} of {breakdown.budget})")
    if spec.bless:
        spent = 0
        for b in spec.bless:
            need = BLESS_REQUIREMENTS.get(b)
            if need is None:
                unverified.append(f"bless effect {b!r}: its path requirement and point cost are not measured")
                continue
            path, level, points = need
            spent += points
            have = spec.paths.get(path, ch.innate.get(path, 0) if ch else 0)
            if have < level:
                raise InvalidPretenderSpec(
                    f"bless effect {b!r} needs {path} {level}, this god has {path} {have}")
        if spent > breakdown.bless_points:
            raise InvalidPretenderSpec(
                f"bless effects {list(spec.bless)} cost {spent} bless points, "
                f"this god has {breakdown.bless_points}")
    return Validation(unverified=tuple(unverified), cost=breakdown)


def render(spec: PretenderSpec, template: bytes, gamedata_db: Path, *,
           age: int | None = None) -> bytes:
    """BUILD `spec` on any captured newlords `template` (a 6.36 file with no
    password) and reseal: chassis (id, hit points, current form from
    gamedata), name, awakening, all eight paths, all six scales, dominion,
    and the bless-effect list. Nothing about the template survives except
    its rolled age (pass `age` to set it) and the bytes no field owns.
    See the module docstring for what is measured and what is not."""
    ch = chassis_data(gamedata_db, spec.chassis)
    con = _open(gamedata_db)
    try:
        row = con.execute("SELECT hp, shapechange FROM BaseU WHERE CAST(id AS INTEGER) = ?",
                          (ch.id,)).fetchone()
    finally:
        con.close()
    hp = int(row[0])
    form = int(row[1]) if str(row[1] or "").strip() else ch.id
    data = pd.write_chassis_fields(template, ch.id, hp, form, age)
    data = pd.write_name(data, spec.name or pd.read_name_v2(template))
    data = pd.write_awakening_v2(data, spec.awakening)
    by_name = {v: k for k, v in pd.BLESS_EFFECT_NAMES.items()}
    data = pd.set_bless_effects(data, [by_name[b] for b in spec.bless])
    data = pd.write_magic_paths_both(
        data, {p: spec.paths.get(p, ch.innate.get(p, 0)) for p in PATHS})
    for axis in SCALES:
        data = pd.write_scale_v2(data, _WRITER_AXIS[axis], -spec.scales.get(axis, 0))
    data = pd.write_dominion_v2(data, spec.dominion)
    return seal_2h.seal(data)


def read_back(data: bytes, gamedata_db: Path) -> dict:
    """What a rendered file says, in spec terms -- the check a test makes."""
    names = pd.names_by_id_from_db(Path(gamedata_db))
    fields = pd.read_chassis_fields(data)
    raw_scales = pd.read_scales_v2(data)
    ids = pd.read_bless_effects(data)
    return {
        "chassis": names.get(fields["type_id"], fields["type_id"]),
        "hp": fields["hp"], "form": fields["form"], "age": fields["age"],
        "name": pd.read_name_v2(data),
        "awakening": pd.read_awakening_v2(data),
        "dominion": pd.read_dominion_v2(data),
        "paths": {p: v for p, v in pd.read_magic_paths(data).items() if v},
        "scales": {axis: -raw_scales[_WRITER_AXIS[axis]] for axis in SCALES
                   if raw_scales[_WRITER_AXIS[axis]]},
        "bless": [pd.BLESS_EFFECT_NAMES.get(i, i) for i in ids],
        "sealed": seal_2h.is_sealed(data),
    }
