"""CAMPAIGN AUTOPSY: one script, one finished game, the numbers a human autoresearch
round otherwise re-derives by hand every time with ad hoc sqlite queries.

Plain English: `harness_play.py` already writes everything -- a `beliefs.sqlite3` decision
ledger (one row per lane per turn, with the full pricing trace) and `.trn` turn snapshots
(`teacher_states/` or `review/`). This module turns those into the numbers that have
mattered every autopsy so far: our province count vs every rival's, over time; how many
distinct source provinces produced an executed attack each turn (a stand-in for "are we
running one army or several in parallel"); how many turns the military lane spent "holding"
vs "expanding"; gold/economy discipline; mages recruited; which rituals and summons were
actually cast (by real spell name, not id); fort construction; unrest/patrol activity;
attack-context troop stack sizes; how battle spellcasting is actually decided (a specific
spell vs the engine's own auto-cast); and ascension/throne progress. Nothing here is a new
belief or a new decision -- it is a report over what the game already recorded.

2026-09-16: every section below is read-only over `order_audit` / `belief_*` / `decision`,
the same tables used live all night to answer status questions by hand. Building this once
means the next autoresearch round gets the same numbers without re-deriving the queries.
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

#: Astral Projection and the price the scry gate applies to it
#: (agent/astral_scouting.py, configs/astral_scouting.yaml).
SCRY_SPELL_ID = 643
SCRY_GEM_COST = 2
SCRY_GEM_GOLD = 40.0
SCRY_INFO_SHARE = 0.08
SCRY_REPEAT_TURNS = 4


def _has_table(con: sqlite3.Connection, name: str) -> bool:
    """A `beliefs.sqlite3` from before a given feature landed simply lacks that table --
    every new section below checks this first and returns its empty shape rather than
    raising, so an older game's report is partial, not broken."""
    return con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def province_trend(game_dir: Path, nation_file: str = "mid_ulm") -> list[dict]:
    """Owner counts at every saved turn snapshot, `teacher_states/` first then `review/`."""
    from dominions.formats import trn_provinces

    game_dir = Path(game_dir)
    out = []
    for kind in ("teacher_states", "review"):
        base = game_dir / kind
        if not base.exists():
            continue
        turns = sorted((p for p in base.iterdir() if p.is_dir() and p.name.startswith("turn_")),
                      key=lambda p: int(p.name.split("_")[1]))
        for t in turns:
            f = t / f"{nation_file}.trn"
            if not f.exists():
                continue
            provs = trn_provinces.read_provinces(f.read_bytes())
            out.append({"source": kind, "turn": int(t.name.split("_")[1]),
                       "owners": dict(Counter(p.owner for p in provs))})
    out.sort(key=lambda r: r["turn"])
    return out


def belief_province_trend(beliefs_db: Path) -> list[dict]:
    """Same shape as `province_trend` (source, turn, owners), but from `belief_provinces`
    instead of archived `.trn` snapshots -- the fallback for `--mode training` runs, which
    write no `teacher_states/`/`review/` archives at all (every game this session ran
    tonight). `province_trend`'s archive-based numbers are more precise when they exist
    (a real per-province owner list, not an estimate); this is what is actually available
    for a headless training run, and it is what `summarize` falls back to when the archive
    trend comes back empty."""
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _has_table(con, "belief_provinces"):
            return []
        rows = con.execute(
            "SELECT turn, nation, count_est FROM belief_provinces ORDER BY turn"
        ).fetchall()
    finally:
        con.close()
    by_turn: dict[int, dict[int, float]] = {}
    for r in rows:
        by_turn.setdefault(r["turn"], {})[r["nation"]] = r["count_est"]
    return [{"source": "belief_provinces", "turn": t, "owners": owners}
            for t, owners in sorted(by_turn.items())]


def attack_throughput(beliefs_db: Path, nation_id: int) -> list[dict]:
    """Per turn: military stance, attacks applied, and how many DISTINCT source provinces
    those attacks marched from (>1 means parallel fronts actually happened that turn)."""
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT turn, stance, orders FROM decision WHERE lane='military' ORDER BY turn"
        ).fetchall()
    finally:
        con.close()
    out = []
    for row in rows:
        orders = json.loads(row["orders"] or "[]")
        moves = [o for o in orders if o.get("method") == "move"]
        # `move` orders carry the commander, not the source province directly here;
        # count distinct destinations as a lower bound on distinct fronts opened.
        destinations = {o["args"]["destination"] for o in moves if "destination" in o.get("args", {})}
        out.append({"turn": row["turn"], "stance": row["stance"],
                   "attacks_ordered": len(moves), "distinct_destinations": len(destinations)})
    return out


def recruit_provinces(beliefs_db: Path) -> list[int]:
    """Every province id the economy lane ever issued a `recruit` order for -- a game
    recruiting at one province the whole way through has a fort-count problem; one
    recruiting at many does not."""
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT orders FROM decision WHERE lane='economy'"
        ).fetchall()
    finally:
        con.close()
    provinces: set[int] = set()
    for row in rows:
        for o in json.loads(row["orders"] or "[]"):
            if o.get("method") == "recruit" and "province_id" in o.get("args", {}):
                provinces.add(int(o["args"]["province_id"]))
    return sorted(provinces)


def economy_trend(beliefs_db: Path) -> dict:
    """Gold/income series plus a spend-discipline verdict. The rule of thumb this repo has
    settled on tonight, from real play: healthy is a few thousand gold on hand at most,
    spent back down turn over turn; a runaway balance in the tens of thousands is the
    symptom that found the fort-siting and PD-floor bugs. `healthy` here is a heuristic
    flag (mean gold under the given ceiling AND falling more turns than it rises), not a
    game-rule threshold -- read the series if the verdict is borderline."""
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _has_table(con, "belief_treasury"):
            return {"series": [], "mean_gold": None, "spend_healthy": None}
        rows = con.execute(
            "SELECT turn, gold, income, gold_delta FROM belief_treasury ORDER BY turn"
        ).fetchall()
    finally:
        con.close()
    series = [dict(r) for r in rows]
    if not series:
        return {"series": [], "mean_gold": None, "spend_healthy": None}
    mean_gold = sum(r["gold"] for r in series) / len(series)
    falling_turns = sum(1 for r in series if (r["gold_delta"] or 0) <= 0)
    return {
        "series": series,
        "mean_gold": round(mean_gold, 2),
        "final_gold": series[-1]["gold"],
        "falling_turns": falling_turns,
        "rising_turns": len(series) - falling_turns,
        "spend_healthy": mean_gold < 2000 and falling_turns >= len(series) / 2,
    }


def mage_trend(beliefs_db: Path) -> list[dict]:
    """Mage count at every turn a snapshot exists -- growth here reflects both recruiting
    and summoning, so read alongside `rituals_cast` rather than as recruiting alone."""
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _has_table(con, "belief_mage"):
            return []
        rows = con.execute(
            "SELECT turn, COUNT(*) AS mages FROM belief_mage GROUP BY turn ORDER BY turn"
        ).fetchall()
    finally:
        con.close()
    return [dict(r) for r in rows]


def rituals_cast(beliefs_db: Path, gamedata_db: Path | None = None) -> list[dict]:
    """Every `cast_ritual` order the magic lane actually applied, grouped by spell and
    named from the real rules database when one is given -- an id alone (e.g. 1088) is not
    a report a person can read. Falls back to the bare id if `gamedata_db` is absent or the
    id is not in its `spells` table, rather than guessing a name."""
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    try:
        if not _has_table(con, "order_audit"):
            return []
        rows = con.execute(
            "SELECT args FROM order_audit WHERE lane='magic' AND method='cast_ritual'"
        ).fetchall()
    finally:
        con.close()
    counts: Counter[int] = Counter()
    for (args_json,) in rows:
        args = json.loads(args_json or "{}")
        spell_id = args.get("spell_id")
        if spell_id is not None:
            counts[int(spell_id)] += 1
    names: dict[int, str] = {}
    if gamedata_db is not None and Path(gamedata_db).exists():
        gcon = sqlite3.connect(f"file:{Path(gamedata_db)}?mode=ro", uri=True)
        try:
            for spell_id in counts:
                row = gcon.execute("SELECT name FROM spells WHERE id=?", (spell_id,)).fetchone()
                if row:
                    names[spell_id] = row[0]
        finally:
            gcon.close()
    return sorted(
        ({"spell_id": sid, "name": names.get(sid, f"spell {sid}"), "casts": n}
         for sid, n in counts.items()),
        key=lambda r: -r["casts"],
    )


def fort_activity(beliefs_db: Path) -> dict:
    """Fort `build` orders applied per turn -- the direct measure of the one-fort-per-turn
    bug PR #1416 fixed. `max_parallel` above 1 means multiple forts really did start in the
    same turn, not just multiple turns with one each."""
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _has_table(con, "order_audit"):
            return {"series": [], "total_builds": 0, "build_turns": 0, "max_parallel": 0}
        rows = con.execute(
            "SELECT turn, COUNT(*) AS builds FROM order_audit "
            "WHERE lane='economy' AND method='build' AND applied=1 GROUP BY turn ORDER BY turn"
        ).fetchall()
    finally:
        con.close()
    series = [dict(r) for r in rows]
    return {
        "series": series,
        "total_builds": sum(r["builds"] for r in series),
        "build_turns": len(series),
        "max_parallel": max((r["builds"] for r in series), default=0),
    }


def unrest_patrol_summary(beliefs_db: Path) -> dict:
    """How many province-turns were priced for patrol (PR #1415) vs actually patrolled, and
    the total population spent and income recovered -- the real cost/benefit of the lever,
    not just a fire count. A province-turn priced but declined is not a failure; most of
    them should be (unrest already at or below the natural-decay target)."""
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _has_table(con, "belief_unrest_patrol"):
            return {"province_turns_patrolled": 0, "province_turns_declined": 0,
                    "population_killed_total": 0, "income_recovered_total": 0}
        rows = con.execute(
            "SELECT patrolled, COUNT(*) AS n, "
            "SUM(population_killed) AS population_killed, "
            "SUM(income_recovered_per_turn) AS income_recovered "
            "FROM belief_unrest_patrol GROUP BY patrolled"
        ).fetchall()
    finally:
        con.close()
    by_patrolled = {int(r["patrolled"]): dict(r) for r in rows}
    patrolled = by_patrolled.get(1, {"n": 0, "population_killed": 0, "income_recovered": 0})
    declined = by_patrolled.get(0, {"n": 0})
    return {
        "province_turns_patrolled": patrolled["n"],
        "province_turns_declined": declined["n"],
        "population_killed_total": patrolled.get("population_killed") or 0,
        "income_recovered_total": round(patrolled.get("income_recovered") or 0, 2),
    }


def troop_strength_trend(beliefs_db: Path) -> list[dict]:
    """Stack size (`stack_n`) and value (`stack_gold`) for our own attack-option candidates
    over time -- the best available proxy for troop strength; this repo has no full-army
    census belief, only the stacks that were actually priced for an attack that turn, so a
    quiet turn with no attack considered will be absent here, not zero."""
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _has_table(con, "belief_attack_option"):
            return []
        rows = con.execute(
            "SELECT turn, MAX(stack_n) AS largest_stack, MAX(stack_gold) AS largest_stack_gold "
            "FROM belief_attack_option WHERE stack_n IS NOT NULL GROUP BY turn ORDER BY turn"
        ).fetchall()
    finally:
        con.close()
    return [dict(r) for r in rows]


def upkeep_burden(beliefs_db: Path, nation_id: int, gamedata_db: Path | None = None) -> dict:
    """What the standing army COSTS EVERY TURN, against what the nation earns that turn.

    Plain English: gold buys a soldier once and then pays him forever. Nothing in the
    harness has ever computed the forever part. `belief_treasury` holds gold, income and
    the net change; the recruiter prices a purchase and never its maintenance; the only
    upkeep-aware gate in the codebase (`agent/recruit_upkeep.research_capacity`) is wired
    to the magic lane alone and fires only off a native message that the engine sends
    AFTER the nation has already failed to pay. So "are we keeping more army than the
    empire earns" was unanswerable from a finished game. This answers it.

    Joins two tables every game already writes -- `belief_army_composition` (the whole
    roster, per turn, by type/role/source; landed 2026-09-16) and `belief_treasury` -- and
    prices each body by the Dom6 manual's p24 rule: recruitment gold / 15, or / 30 when the
    type is sacred or a slave (`agent/recruit_upkeep.half_upkeep_types`).

    What it is NOT: the engine's own rounded hosting charge. Mounts are excluded (a steed
    is not a second wage). `summoned` bodies are excluded -- a summon has no gold upkeep.
    An `unattributed` body (pretender, hero, mercenary, a unit taken with a province) IS
    counted at the standard rate and reported separately, because its real charge varies
    and pretending it is free would understate the burden. The result is therefore an
    ESTIMATE with a stated scope, not a decode; `priced_share` says how much of the roster
    the price list actually covered.
    """
    empty = {"series": [], "peak_ratio": None, "final_ratio": None,
             "insolvent_turns": 0, "first_insolvent_turn": None,
             "basis": "no roster or treasury evidence in this game"}
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _has_table(con, "belief_army_composition") or not _has_table(con, "belief_treasury"):
            return empty
        roster = con.execute(
            "SELECT turn, unit_type, role, source, SUM(count) AS n FROM belief_army_composition "
            "WHERE nation = ? AND role != 'mount' GROUP BY turn, unit_type, role, source",
            (nation_id,),
        ).fetchall()
        purse = {r["turn"]: r for r in con.execute(
            "SELECT turn, gold, income FROM belief_treasury")}
    finally:
        con.close()
    if not roster:
        return empty
    from dominions.agent.recruit_mix import unit_costs
    from dominions.agent.recruit_upkeep import half_upkeep_types

    half = half_upkeep_types(str(gamedata_db) if gamedata_db else None)
    if half is None:
        return {**empty, "basis": "no rules database: the sacred/slave half-rate is unknown, "
                                  "so no upkeep is reported rather than charged at a guessed rate"}
    prices = unit_costs(str(gamedata_db))
    per_turn: dict[int, dict] = {}
    for row in roster:
        turn = int(row["turn"])
        bucket = per_turn.setdefault(turn, {
            "turn": turn, "upkeep_gold": 0.0, "unattributed_upkeep_gold": 0.0,
            "bodies": 0, "priced_bodies": 0, "summoned_bodies": 0})
        n = int(row["n"] or 0)
        bucket["bodies"] += n
        if row["source"] == "summoned":
            bucket["summoned_bodies"] += n
            continue                      # a summon costs gems, never a wage
        gold = (prices.get(int(row["unit_type"])) or {}).get("gold")
        if gold is None:
            continue                      # unpriced type: counted in `bodies`, never guessed
        charge = float(gold) / (30.0 if int(row["unit_type"]) in half else 15.0) * n
        bucket["priced_bodies"] += n
        bucket["upkeep_gold"] += charge
        if row["source"] == "unattributed":
            bucket["unattributed_upkeep_gold"] += charge
    series = []
    for turn in sorted(per_turn):
        bucket = per_turn[turn]
        treasury = purse.get(turn)
        income = float(treasury["income"] or 0) if treasury is not None else None
        chargeable = bucket["bodies"] - bucket["summoned_bodies"]
        series.append({
            "turn": turn,
            "gold": treasury["gold"] if treasury is not None else None,
            "income": income,
            "upkeep_gold": round(bucket["upkeep_gold"], 1),
            "unattributed_upkeep_gold": round(bucket["unattributed_upkeep_gold"], 1),
            "upkeep_income_ratio": (round(bucket["upkeep_gold"] / income, 3)
                                    if income else None),
            "net_income_gold": round(income - bucket["upkeep_gold"], 1) if income is not None else None,
            "bodies": bucket["bodies"],
            "summoned_bodies": bucket["summoned_bodies"],
            "priced_share": (round(bucket["priced_bodies"] / chargeable, 3)
                             if chargeable else None),
        })
    ratios = [(r["turn"], r["upkeep_income_ratio"]) for r in series
              if r["upkeep_income_ratio"] is not None]
    insolvent = [turn for turn, ratio in ratios if ratio >= 1.0]
    return {
        "series": series,
        "peak_ratio": max((r for _, r in ratios), default=None),
        "peak_ratio_turn": max(ratios, key=lambda p: p[1])[0] if ratios else None,
        "final_ratio": ratios[-1][1] if ratios else None,
        "insolvent_turns": len(insolvent),
        "first_insolvent_turn": insolvent[0] if insolvent else None,
        "basis": "Dom6 manual p24 (recruitment gold / 15, / 30 sacred or slave) over "
                 "belief_army_composition; mounts and summons excluded; an estimate, "
                 "not the engine's rounded hosting charge",
    }


def combat_casting_summary(beliefs_db: Path) -> dict:
    """How battle spellcasting actually gets decided: the generic engine auto-cast order
    ("spells") vs anything more specific this repo scripted in. A lopsided count toward
    "spells" means combat magic is left to the engine's own AI, not chosen by the harness --
    real, worth knowing, not a bug by itself."""
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    try:
        if not _has_table(con, "order_audit"):
            return {"order_counts": {}, "total_battle_commander_orders": 0, "auto_cast_share": None}
        rows = con.execute(
            "SELECT args FROM order_audit WHERE lane='battle' AND method='script_commander'"
        ).fetchall()
    finally:
        con.close()
    orders: Counter[str] = Counter()
    for (args_json,) in rows:
        order = json.loads(args_json or "{}").get("order", "unknown")
        orders[order] += 1
    total = sum(orders.values())
    auto = orders.get("spells", 0)
    return {
        "order_counts": dict(orders),
        "total_battle_commander_orders": total,
        "auto_cast_share": round(auto / total, 3) if total else None,
    }


def siege_conduct(beliefs_db: Path) -> dict:
    """THE SIEGE LEDGER: how many turns we sat on an enemy fort, and what came of it.

    Plain English: taking the ground around an enemy fort does not take the fort. The wall
    has to be worn down first (Dom6 manual pp. 71-72: each turn the besiegers' reduction
    strength, the sum of each present unit's Strength SQUARED, is set against the
    defenders' repair strength, and only the difference comes off the wall), and only then
    can a commander be ordered to storm it. Those are two separate decisions the harness
    makes on two different turns, and until now nothing counted either of them.

    `agent/tactics/siege.py` prices exactly three outcomes per besieging commander and
    stamps each one into `order_audit.value_basis`, so they are readable back verbatim:

      * ``maintain siege: ...``      -- order code 0, we are wearing the wall down
      * ``storm: ...``               -- order code 31, the assault itself
      * ``hold breached fort: ...``  -- the wall IS down and the assault gates refused it

    The third one is the interesting number. A campaign with many maintain-siege turns and
    zero storms either never broke the wall or broke it and declined to walk in; the two
    read completely differently and only this split tells them apart.

    `siege_transit` (written by `agent/siege_transit.record`) gives the other half: which
    fort each reinforcement was aimed at, and on which turns, so a long siege is visible as
    a long siege rather than as a scatter of moves.

    NOT REPORTED, deliberately: the wall's remaining integrity. The manual is explicit that
    a besieger cannot see it ("There is no way for the besieger to know exactly how close a
    fortress is to being breached"), the harness only ever forms a hypothesis about it
    (`agent/siege_assessment.assess`, `configs/siege_policy.yaml:unknown_remaining_wall`),
    and no belief table stores one. Counting orders is what this data can actually support.
    """
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    empty = {"maintain_orders": 0, "maintain_turns": 0, "storm_orders": 0,
             "breached_but_not_stormed_orders": 0, "breached_but_not_stormed_turns": 0,
             "reinforcement_orders": 0, "objectives": [], "longest_siege_turns": 0}
    try:
        columns = ({r[1] for r in con.execute("PRAGMA table_info(order_audit)")}
                   if _has_table(con, "order_audit") else set())
        if "value_basis" not in columns:
            return empty
        priced = con.execute(
            "SELECT turn, value_basis FROM order_audit "
            "WHERE applied=1 AND value_basis IS NOT NULL"
        ).fetchall()
        transits = (
            con.execute("SELECT turn, detail FROM siege_transit").fetchall()
            if _has_table(con, "siege_transit") else []
        )
    finally:
        con.close()

    def _turns(prefix):
        return {r["turn"] for r in priced if r["value_basis"].startswith(prefix)}

    def _count(prefix):
        return sum(1 for r in priced if r["value_basis"].startswith(prefix))

    turns_by_objective: dict[int, set[int]] = {}
    for row in transits:
        try:
            objective = json.loads(row["detail"]).get("objective")
        except (json.JSONDecodeError, TypeError):
            continue
        if objective is None:
            continue
        turns_by_objective.setdefault(int(objective), set()).add(row["turn"])
    objectives = sorted(
        ({"province": pid, "reinforced_turns": len(turns), "first_turn": min(turns),
          "last_turn": max(turns)} for pid, turns in turns_by_objective.items()),
        key=lambda r: (-r["reinforced_turns"], r["province"]),
    )
    return {
        "maintain_orders": _count("maintain siege:"),
        "maintain_turns": len(_turns("maintain siege:")),
        "storm_orders": _count("storm:"),
        "breached_but_not_stormed_orders": _count("hold breached fort"),
        "breached_but_not_stormed_turns": len(_turns("hold breached fort")),
        "reinforcement_orders": _count("reinforce current siege"),
        "objectives": objectives,
        "longest_siege_turns": max((o["reinforced_turns"] for o in objectives), default=0),
    }


#: `belief_research` keeps one column per school, in the engine's own school order
#: (`formats/nation_orders.py:50`: 0 Conjuration .. 6 Blood), which is the order
#: `spells.school` is written in too.  Indexing this tuple is how a spell's school
#: number becomes the column to read; nothing here re-derives the order.
_RESEARCH_SCHOOL_COLUMNS = ("conjuration", "alteration", "evocation", "construction",
                            "enchantment", "thaumaturgy", "blood_magic")

#: `agent/deployment_planning.py:266` stamps this prefix on a priced option whose
#: proposed combat setup would not resolve, and `agent/combat_magic_plans.py:547`
#: supplies this exact tail when the option's scripted caster is not in the army the
#: deployment plan priced.  Counted here because it is the only place that failure is
#: recorded at all: the option is dropped whole, spell and attack together.
_SCRIPT_CASTER_ABSENT = "scripted caster is not in departing army"


def battle_spell_readiness(beliefs_db: Path, nation_id: int,
                           gamedata_db: Path | None = None) -> dict:
    """ARMED BUT NEVER FIRED: battle spells we researched, could cast, and never scripted.

    Plain English. Mid-game battles turn on whether the key research targets are in the
    fight -- a buff or a battlefield enchantment the other side has no answer to. Two
    separate things have to be true before one of ours can land: the SCHOOL has to be
    researched to the spell's level, and a living mage has to hold the required magic
    paths. This counts, per campaign turn, how often both were true for each combat
    objective MA Ulm declares (`configs/magic_research_agenda.yaml`, validated against the
    real rules database by `agent/magic_research_agenda.validate_combat_rules`), and sets
    that against how many times the harness actually chose that spell -- a `script_spell`
    order in `order_audit`.

    `combat_casting_summary` already reports the ratio of generic engine auto-cast orders
    to specific ones. It cannot say WHICH spell went unused, or for how many turns it was
    available, which is the only form of the question that names a research target.

    Two deliberate honesties:

    * `armed_turns` is a LOWER BOUND. `belief_mage.paths` is stored paths with
      "equipment modifiers excluded" (`agent/beliefs/mages.py`), so a Master Smith
      standing at Earth 3 only because of his Earth Boots is not counted here, while the
      live gate (`agent/combat_magic_plans.variants`, via `booster_pipeline`) does count
      him.
    * `times_scripted` counts only OUR choice. The engine's own battle AI casts whatever
      it likes under the generic `{"order": "spells"}` script, so a zero here means "we
      never picked it", never "it was never cast".

    `options_dropped_script_caster_absent` is the one recorded failure on the path from a
    plan to a script: the attack option carrying the spell plan is discarded whole,
    because the caster the plan was built for is not in the army the deployment planner
    priced. It is counted from the decision trace, per turn, so a campaign can show
    whether the circuit is dark for lack of a plan or because every plan dies here.
    """
    empty = {"nation": int(nation_id), "gamedata_present": False, "turns_recorded": 0,
             "spells": [], "armed_never_scripted": [], "script_spell_orders": 0,
             "generic_spell_scripts": 0, "options_dropped_script_caster_absent": 0,
             "turns_with_script_caster_absent": 0}
    if gamedata_db is None or not Path(gamedata_db).exists():
        return empty
    from dominions.agent import magic_research_agenda as agenda

    try:
        rules = agenda.validate_combat_rules(gamedata_db, int(nation_id))
    except (OSError, ValueError, sqlite3.Error):
        return empty
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not (_has_table(con, "belief_research") and _has_table(con, "belief_mage")):
            return empty
        levels = {r["turn"]: dict(r) for r in con.execute("SELECT * FROM belief_research")}
        paths: dict[int, list[dict]] = {}
        for turn, stored in con.execute("SELECT turn, paths FROM belief_mage"):
            paths.setdefault(turn, []).append(json.loads(stored or "{}"))
        scripted: Counter[int] = Counter()
        generic = 0
        if _has_table(con, "order_audit"):
            for method, args_json in con.execute(
                    "SELECT method, args FROM order_audit "
                    "WHERE method IN ('script_spell', 'script_commander')"):
                args = json.loads(args_json or "{}")
                if method == "script_spell" and args.get("spell_id") is not None:
                    scripted[int(args["spell_id"])] += 1
                elif method == "script_commander" and args.get("order") == "spells":
                    generic += 1
        dropped = dropped_turns = 0
        if _has_table(con, "decision"):
            for (trace,) in con.execute(
                    "SELECT trace FROM decision WHERE lane='military' AND trace LIKE ?",
                    (f"%{_SCRIPT_CASTER_ABSENT}%",)):
                hits = (trace or "").count(_SCRIPT_CASTER_ABSENT)
                dropped += hits
                dropped_turns += 1 if hits else 0
    finally:
        con.close()

    turns = sorted(set(levels) | set(paths))
    spells = []
    for rule in rules:
        column = (_RESEARCH_SCHOOL_COLUMNS[rule["school"]]
                  if 0 <= rule["school"] < len(_RESEARCH_SCHOOL_COLUMNS) else None)
        armed = [t for t in turns
                 if column is not None
                 and (levels.get(t, {}).get(column) or 0) >= rule["level"]
                 and any(all(mage.get(path, 0) >= need for path, need in rule["paths"].items())
                         for mage in paths.get(t, ()))]
        spells.append({
            "objective": rule["objective"], "spell_id": rule["spell_id"],
            "name": rule["name"], "school": rule["school"], "research_level": rule["level"],
            "paths": rule["paths"], "gem_cost": rule["gem_cost"],
            "armed_turns": len(armed), "first_armed_turn": armed[0] if armed else None,
            "times_scripted": scripted.get(rule["spell_id"], 0),
        })
    spells.sort(key=lambda s: (-s["armed_turns"], s["spell_id"]))
    return {
        "nation": int(nation_id), "gamedata_present": True, "turns_recorded": len(turns),
        "spells": spells,
        "armed_never_scripted": [s["name"] for s in spells
                                 if s["armed_turns"] and not s["times_scripted"]],
        "armed_turns_never_scripted": sum(s["armed_turns"] for s in spells
                                          if not s["times_scripted"]),
        "script_spell_orders": sum(scripted.values()),
        "generic_spell_scripts": generic,
        "options_dropped_script_caster_absent": dropped,
        "turns_with_script_caster_absent": dropped_turns,
        "basis": "belief_research levels and belief_mage stored paths (equipment excluded, "
                 "so armed_turns is a lower bound) against order_audit script_spell orders",
    }


def attrition_exchange(beliefs_db: Path) -> dict:
    """THE ATTRITION LEDGER: gold we lost in graded fights against gold they lost.

    `PlayOutcomes` already grades every fight it can pair with a decoded battle report and
    writes `belief_play_outcome.exchange` (their replacement gold lost minus ours) per
    fight. Nothing has ever read that column back: it was computed every game and aggregated
    nowhere, so no autopsy could answer "did we win the trade, or only the province". This
    totals it -- fights graded, gold lost on each side, the net, and how many of the graded
    fights we came out ahead in.

    Fights whose gold is unknown (a missing replacement price, a fog-limited report) are
    counted in `fights_graded` but carry no gold, and are reported separately as
    `fights_without_gold` rather than being silently read as zero loss.

    NOT NORMALISED BY ECONOMY SIZE, deliberately. The doctrine is that attrition is only
    meaningful relative to who can replace it faster, and this belief store holds our own
    income (`belief_treasury`) but not a rival's, so the ratio would need a nation-level
    standing row (`belief_standing`, which no coordinate currently runs). The raw two-sided
    totals are stated instead of a normaliser this data cannot support.
    """
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    empty = {"fights_graded": 0, "fights_without_gold": 0, "our_loss_gold": 0.0,
             "their_loss_gold": 0.0, "net_exchange_gold": 0.0, "fights_ahead_on_gold": 0,
             "provinces_taken": 0}
    try:
        if not _has_table(con, "belief_play_outcome"):
            return empty
        rows = con.execute(
            "SELECT our_loss_gold, their_loss_gold, exchange, taken FROM belief_play_outcome"
        ).fetchall()
    finally:
        con.close()
    if not rows:
        return empty
    priced = [r for r in rows if r["exchange"] is not None]
    return {
        "fights_graded": len(rows),
        "fights_without_gold": len(rows) - len(priced),
        "our_loss_gold": round(sum(r["our_loss_gold"] or 0.0 for r in priced), 1),
        "their_loss_gold": round(sum(r["their_loss_gold"] or 0.0 for r in priced), 1),
        "net_exchange_gold": round(sum(r["exchange"] for r in priced), 1),
        "fights_ahead_on_gold": sum(1 for r in priced if r["exchange"] > 0),
        "provinces_taken": sum(1 for r in rows if r["taken"]),
    }


def _support_density() -> int:
    """`soldiers_per_mage` as the live harness reads it (`configs/combat_support.yaml`).

    The LOOSE (early-game) number is used on purpose: `late_soldiers_per_mage` tightens the
    rule once research passes a school level this report cannot reconstruct per turn, so a
    shortfall flagged against 60 soldiers a mage is a shortfall under either rule, never an
    artefact of guessing the phase.
    """
    from omegaconf import OmegaConf

    policy = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs" / "combat_support.yaml")
    return int(policy.soldiers_per_mage)


def mage_commitment(beliefs_db: Path, nation_id: int) -> dict:
    """DID THE MAGES GO WITH THE ARMY? Troops committed against mages committed, per mission.

    Plain English: `configs/combat_support.yaml` says an army wants one mage per 60 soldiers
    (40 once research is deep), and `agent/mage_support.py` prices packages against exactly
    that rule. Nothing has ever checked what actually marched. Every ingredient is already
    stored -- `attack_mission` names the mission and its commanders, `belief_attack_option`
    carries the stack that went (`stack_n`, `stack_cmds`), `belief_mage` is the roster alive
    that turn, and `belief_army_composition` is the empire's living troop count -- and the
    three were never read together.

    The comparison is deliberately the same shape on both sides: the SHARE of the empire's
    living troops that went on this mission, against the SHARE of the empire's living mages
    that went with them. Two numbers on the same scale. They should track; a mission that
    sends 80% of the soldiers and 10% of the casters is under-supported by the harness's own
    density rule, and this reports it as a number instead of an impression.

    `density_short_missions` counts missions carrying fewer mages than `ceil(stack_n / 60)`.

    COUNTED AND WEIGHED. A headcount treats a 3-path Master Smith and a 13-path pretender as
    one mage each, so it cannot tell "we sent our few strongest" from "we sent filler and the
    strong ones stayed home". `mage_strength_commit_pct` repeats the same share weighted by
    `belief_mage.total_paths` -- the sum of a mage's path levels, which is the strength measure
    this repo already uses for the purpose (`agent/lanes/military.KEY_CASTER_PATHS` calls a
    caster irreplaceable at 5 path levels, "above anything this nation can recruit"). The two
    shares diverging says WHICH mages went, not just how many; `missions_a_key_caster_joined`
    out of `missions_with_a_key_caster_alive` answers the sharp version of the same question.

    HONEST LIMITS. `troops_alive` is `belief_army_composition`'s own same-turn estimate, and
    early in a game it can trail the marching stack, so a commitment share slightly above
    100% is that lag and not an error; it is reported raw rather than clipped. A mission
    whose stack was never priced into `belief_attack_option` has no troop share at all and is
    counted in `missions_without_stack` rather than read as zero.
    """
    from dominions.agent.lanes.military import KEY_CASTER_PATHS

    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    empty = {"missions": 0, "missions_without_stack": 0, "missions_without_a_mage": 0,
             "mean_troop_commit_pct": None, "mean_mage_commit_pct": None,
             "mean_mage_strength_commit_pct": None,
             "key_caster_path_levels": KEY_CASTER_PATHS,
             "missions_with_a_key_caster_alive": 0, "missions_a_key_caster_joined": 0,
             "density_soldiers_per_mage": None, "density_short_missions": 0, "per_mission": []}
    try:
        if not all(_has_table(con, t) for t in
                   ("attack_mission", "belief_attack_option", "belief_mage",
                    "belief_army_composition")):
            return empty
        missions = con.execute(
            "SELECT turn, target, commanders FROM attack_mission ORDER BY turn"
        ).fetchall()
        stacks = {
            (r["turn"], r["to_province"]): r for r in con.execute(
                # Several source provinces can offer the same target; ascending `stack_n`
                # means the last write wins, so the biggest priced force is the one kept.
                "SELECT turn, to_province, stack_n, stack_cmds FROM belief_attack_option "
                "WHERE stack_n IS NOT NULL ORDER BY stack_n"
            ).fetchall()
        }
        roster: dict[int, dict[int, int]] = {}
        for r in con.execute("SELECT turn, instance_id, total_paths FROM belief_mage"):
            roster.setdefault(r["turn"], {})[r["instance_id"]] = r["total_paths"] or 0
        troops: dict[int, int] = {}
        for r in con.execute(
            "SELECT turn, SUM(count) AS n FROM belief_army_composition "
            "WHERE nation = ? AND role = 'troop' GROUP BY turn", (nation_id,)
        ):
            troops[r["turn"]] = r["n"] or 0
    finally:
        con.close()
    if not missions:
        return empty
    density = _support_density()
    rows, no_stack, no_mage, short = [], 0, 0, 0
    key_missions = key_joined = 0
    for mission in missions:
        turn, target = mission["turn"], mission["target"]
        stack = stacks.get((turn, target))
        alive_mages = roster.get(turn, {})
        went = set(json.loads(mission["commanders"] or "[]"))
        if stack is not None:
            went |= set(json.loads(stack["stack_cmds"] or "[]"))
        on_mages = {i: s for i, s in alive_mages.items() if i in went}
        mages_on = len(on_mages)
        if not mages_on:
            no_mage += 1
        strength_alive = sum(alive_mages.values())
        strength_on = sum(on_mages.values())
        key_alive = sum(1 for s in alive_mages.values() if s >= KEY_CASTER_PATHS)
        key_on = sum(1 for s in on_mages.values() if s >= KEY_CASTER_PATHS)
        if key_alive:
            key_missions += 1
            key_joined += 1 if key_on else 0
        stack_n = stack["stack_n"] if stack is not None else None
        if stack_n is None:
            no_stack += 1
        elif mages_on < -(-stack_n // density):
            short += 1
        alive_troops = troops.get(turn)
        rows.append({
            "turn": turn, "target": target, "stack_n": stack_n,
            "troops_alive": alive_troops, "mages_on_mission": mages_on,
            "mages_alive": len(alive_mages),
            "mage_strength_on_mission": strength_on,
            "mage_strength_alive": strength_alive,
            "key_casters_on_mission": key_on, "key_casters_alive": key_alive,
            "troop_commit_pct": (round(100.0 * stack_n / alive_troops, 1)
                                 if stack_n is not None and alive_troops else None),
            "mage_commit_pct": (round(100.0 * mages_on / len(alive_mages), 1)
                                if alive_mages else None),
            "mage_strength_commit_pct": (round(100.0 * strength_on / strength_alive, 1)
                                         if strength_alive else None),
        })
    paired = [r for r in rows
              if r["troop_commit_pct"] is not None and r["mage_commit_pct"] is not None]

    def _mean(key):
        seen = [r[key] for r in paired if r[key] is not None]
        return round(sum(seen) / len(seen), 1) if seen else None

    return {
        "missions": len(rows),
        "missions_without_stack": no_stack,
        "missions_without_a_mage": no_mage,
        "mean_troop_commit_pct": _mean("troop_commit_pct"),
        "mean_mage_commit_pct": _mean("mage_commit_pct"),
        "mean_mage_strength_commit_pct": _mean("mage_strength_commit_pct"),
        "key_caster_path_levels": KEY_CASTER_PATHS,
        "missions_with_a_key_caster_alive": key_missions,
        "missions_a_key_caster_joined": key_joined,
        "density_soldiers_per_mage": density,
        "density_short_missions": short,
        "per_mission": rows,
    }


#: The user's standing early-expansion target for MA Ulm, set 2026-09-18: twenty provinces
#: held by turn twelve. It is a DIRECTIVE, not a measurement, and it is reported as one --
#: see `turn12_expansion` for the measured yardstick it is shown beside.
TURN12_GOAL_PROVINCES = 20
TURN12_GOAL_TURN = 12
TURN12_GOAL_SOURCE = ("user directive 2026-09-18: twenty provinces held by turn twelve is the "
                      "standing early-expansion target for MA Ulm")


def province_records(game_dir: Path, nation_file: str = "mid_ulm") -> int | None:
    """How many province records this board's `.trn` carries, or None if no `.trn` was kept.

    This is the number `agent/baseline_pace.cohort_for` matches a captured cohort on, and it
    is read the one honest way: out of an archived turn file with the same decoder
    `province_trend` uses. It is NOT the map file's province count -- Biddyn's `.map` lists
    90 and its `.trn` carries 91 -- so reading the map instead would miss the cohort and
    silently produce "no baseline" on a board the baseline covers.
    """
    from dominions.formats import trn_provinces

    game_dir = Path(game_dir)
    for kind in ("snapshots", "teacher_states", "review"):
        base = game_dir / kind
        if not base.exists():
            continue
        for turn_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            f = turn_dir / f"{nation_file}.trn"
            if f.exists():
                return len(trn_provinces.read_provinces(f.read_bytes()))
    return None


def turn12_expansion(beliefs_db: Path, nation_id: int, records: int | None = None) -> dict:
    """PROVINCES HELD AT TURN 12, against the user's goal AND against the measured baseline.

    Plain English: the user has set twenty provinces by turn twelve as the standing
    early-expansion target for MA Ulm, and asked for it in every game status check. This
    reports the real count out of `belief_provinces` and then holds it up against TWO
    separate yardsticks, kept apart on purpose:

      * `vs_goal` -- the user's stated 20-province target. A directive.
      * `vs_baseline_pace` -- what the engine's own AI actually held at turn 12 on THIS
        board, from `agent/baseline_pace.py` (the 91-record Biddyn cohort: 5-6 provinces,
        median 5, over four captured games). A measurement.

    They are not averaged and not reduced to one verdict, because they do not measure the
    same thing. The 20-province figure comes from a Dominions 5 single-player guide played
    against a weak AI; `documents/strategy-doctrine-gap-review-part2-2026-09-18.md` records
    that it has never been shown to transfer to this 90-province five-player map, where the
    engine AI itself reached only 5-6. Reporting both side by side is the whole point.

    NOT REACHED YET is reported, never interpolated. When the game has no turn-12 row the
    furthest turn it did reach at or before 12 is used, `reached_goal_turn` is False, and
    `turn_reported` says which turn the count belongs to.
    """
    from dominions.agent import baseline_pace

    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    empty = {
        "turn_reported": None, "reached_goal_turn": False, "provinces": None,
        "vs_goal": {"goal_provinces": TURN12_GOAL_PROVINCES, "goal_turn": TURN12_GOAL_TURN,
                    "met": None, "short_by": None, "pct_of_goal": None,
                    "source": TURN12_GOAL_SOURCE},
        "vs_baseline_pace": {"applicable": False,
                             "reason": "no province count was recorded for this nation"},
    }
    try:
        if not _has_table(con, "belief_provinces"):
            return empty
        rows = con.execute(
            "SELECT turn, count_est FROM belief_provinces "
            "WHERE nation = ? AND turn <= ? AND count_est IS NOT NULL ORDER BY turn",
            (nation_id, TURN12_GOAL_TURN)
        ).fetchall()
    finally:
        con.close()
    if not rows:
        return empty
    row = rows[-1]
    turn = int(row["turn"])
    held = int(round(row["count_est"]))
    pace = (baseline_pace.compare(turn, records, held, nation_id=nation_id)
            if records is not None else
            {"applicable": False,
             "reason": "no .trn was archived for this run, so the board's province-record "
                       "count is unknown and no cohort can be matched"})
    return {
        "turn_reported": turn,
        "reached_goal_turn": turn == TURN12_GOAL_TURN,
        "provinces": held,
        "vs_goal": {
            "goal_provinces": TURN12_GOAL_PROVINCES,
            "goal_turn": TURN12_GOAL_TURN,
            "met": held >= TURN12_GOAL_PROVINCES,
            "short_by": max(0, TURN12_GOAL_PROVINCES - held),
            "pct_of_goal": round(100.0 * held / TURN12_GOAL_PROVINCES, 1),
            "source": TURN12_GOAL_SOURCE,
        },
        "vs_baseline_pace": pace,
    }


def _nation_names(gamedata_db: Path | None, ids) -> dict[int, str]:
    """`{id -> "Abysia (78)"}` from the real rules database, or `{}` when none is given --
    the same "name beside the id" convention `agent/briefing.nation_name` uses. A missing
    database or a missing row leaves the caller with the bare id rather than a guess."""
    if gamedata_db is None or not Path(gamedata_db).exists():
        return {}
    con = sqlite3.connect(f"file:{Path(gamedata_db)}?mode=ro", uri=True)
    try:
        out = {}
        for nid in ids:
            row = con.execute("SELECT name FROM nations WHERE id=?", (int(nid),)).fetchone()
            if row:
                out[int(nid)] = f"{row[0]} ({int(nid)})"
        return out
    except sqlite3.Error:
        return {}
    finally:
        con.close()


def war_timeline(beliefs_db: Path, nation_id: int, gamedata_db: Path | None = None) -> dict:
    """THE WAR DIARY: when we attacked another nation, and when another nation took ground
    from us -- in turn order, per nation, from evidence every finished game already holds.

    Plain English. Asking "who were we at war with, and since when?" has meant reading the
    strategy lane's free-text route by eye. This reads the two tables that record a war
    ACTUALLY happening, not a war being decided:

    * `attack_mission` -- a mission is written only after a successful host, so a row whose
      `target_owner` is another nation is us really marching on that nation's province.
      `target_owner` 0 is the independents: expansion, not a war, and excluded.
    * `belief_province_owner` -- a province we held whose owner is a DIFFERENT nation on the
      next turn we observed it is ground that nation took from us. Both endpoints must be
      `known` (a fog estimate flipping is not a witness); the ones that are not are counted
      as `unconfirmed_losses` instead of being reported as attacks. A province falling back
      to owner 0 is counted in `losses_to_no_nation` and attributed to nobody.

    NOT REPORTED: "they attacked us and we held". That needs a battle at a province whose
    owner did not change, and the only table that could witness it, `belief_play_outcome`,
    is empty in every v12 game checked (2026-09-18) -- so this report states the fights it
    can see and does not infer the ones it cannot.

    This does NOT read `belief_war_status`: that tracker exists but is wired into no
    coordinate, so its table is absent from every game played so far.
    """
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        missions = con.execute(
            "SELECT turn, target, target_owner, parent_route FROM attack_mission ORDER BY turn"
        ).fetchall() if _has_table(con, "attack_mission") else []
        owners = con.execute(
            "SELECT turn, province, owner_est, known FROM belief_province_owner "
            "ORDER BY province, turn"
        ).fetchall() if _has_table(con, "belief_province_owner") else []
    finally:
        con.close()

    events: list[dict] = []
    for m in missions:
        owner = m["target_owner"]
        if owner is None or int(owner) in (0, int(nation_id)):
            continue
        events.append({"turn": m["turn"], "kind": "we_attacked", "nation": int(owner),
                       "province": m["target"], "route": m["parent_route"]})

    by_province: dict[int, list] = {}
    for row in owners:
        by_province.setdefault(row["province"], []).append(row)
    unconfirmed = 0
    losses_to_no_nation = 0
    for province, series in by_province.items():
        for held, after in zip(series, series[1:]):
            if held["owner_est"] != nation_id or after["owner_est"] == nation_id:
                continue
            if not (held["known"] and after["known"]):
                unconfirmed += 1
                continue
            if not after["owner_est"]:
                losses_to_no_nation += 1
                continue
            events.append({"turn": after["turn"], "kind": "they_took_province",
                           "nation": int(after["owner_est"]), "province": province,
                           "route": None})
    events.sort(key=lambda e: (e["turn"], e["kind"], e["province"]))

    names = _nation_names(gamedata_db, {e["nation"] for e in events})
    for e in events:
        e["nation_name"] = names.get(e["nation"], f"nation {e['nation']}")

    per_nation: dict[int, dict] = {}
    for e in events:
        row = per_nation.setdefault(e["nation"], {
            "nation": e["nation"], "nation_name": e["nation_name"],
            "we_attacked_turns": [], "they_took_turns": [],
            "provinces_we_attacked": [], "provinces_they_took": [],
        })
        if e["kind"] == "we_attacked":
            row["we_attacked_turns"].append(e["turn"])
            row["provinces_we_attacked"].append(e["province"])
        else:
            row["they_took_turns"].append(e["turn"])
            row["provinces_they_took"].append(e["province"])
    wars = []
    for row in per_nation.values():
        ours = row["we_attacked_turns"]
        theirs = row["they_took_turns"]
        first_by_us = min(ours) if ours else None
        first_by_them = min(theirs) if theirs else None
        opened = [t for t in (first_by_us, first_by_them) if t is not None]
        wars.append({
            **row,
            "first_turn": min(opened),
            "last_turn": max(ours + theirs),
            "first_blood": ("us" if first_by_them is None or
                            (first_by_us is not None and first_by_us < first_by_them)
                            else "them" if first_by_us is None or first_by_them < first_by_us
                            else "same_turn"),
            "attacks_by_us": len(ours),
            "provinces_lost_to_them": len(theirs),
        })
    wars.sort(key=lambda w: (w["first_turn"], w["nation"]))
    return {
        "nation": int(nation_id),
        "wars": wars,
        "events": events,
        "first_war_turn": wars[0]["first_turn"] if wars else None,
        "unconfirmed_losses": unconfirmed,
        "losses_to_no_nation": losses_to_no_nation,
    }


def global_enchantments(beliefs_db: Path, nation_id: int, gamedata_db: Path | None = None) -> dict:
    """WHAT GLOBALS ARE ACTUALLY UP -- read, not inferred from a cast order.

    Plain English. A `cast_ritual` order in `order_audit` says we PAID for a global. It does
    not say the global is running: the ritual can fail, be dispelled, or lose its caster. All
    night the honest answer was "cast, but I cannot confirm the effect". `belief_active_globals`
    (agent/beliefs/active_globals.py) now writes the world's own list every turn out of the
    turn file, so this reads it back:

    * `active_now` -- every global up on the last turn recorded, named from the real rules
      database, marked `ours` or not, with the turn we first saw it.
    * `readable` -- FALSE when that last turn's array could not be decoded. An empty
      `active_now` with `readable` false means "we could not see", NOT "nothing is up"; the
      two buy different decisions and `formats/trn_globals.py` keeps them apart on purpose.
    * `history` -- one row per distinct (spell, nation) ever seen up, with the turns it was
      seen. `turns_seen` counts SNAPSHOTS, not game turns: a tracker writes one row per turn
      it ran, so a game whose store has gaps shows fewer.
    * `unreadable_turns` -- the turns whose array the decoder refused. These are real
      refusals, not zeroes, and a campaign with many of them has a decode problem, not a
      quiet world.

    `duration_counter` is passed through verbatim and deliberately NOT converted to turns
    remaining: its meaning is unestablished (see the tracker's docstring and
    `formats/trn_globals.py`).

    A store written before this tracker was wired simply has no table, which is reported as
    `table_present: false` -- never as "no globals were up".
    """
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _has_table(con, "belief_active_globals"):
            return {"nation": int(nation_id), "table_present": False, "latest_turn": None,
                    "readable": None, "active_now": [], "history": [], "unreadable_turns": [],
                    "turns_recorded": 0}
        rows = [dict(r) for r in con.execute(
            "SELECT turn, slot, spell_id, enchantment, caster_id, nation, ours, "
            "duration_counter, first_seen_turn, readable, basis "
            "FROM belief_active_globals ORDER BY turn, slot")]
    finally:
        con.close()

    turns = sorted({r["turn"] for r in rows})
    unreadable = sorted({r["turn"] for r in rows if not r["readable"]})
    decoded = [r for r in rows if r["readable"]]

    names: dict[int, str] = {}
    if gamedata_db is not None and Path(gamedata_db).exists():
        gcon = sqlite3.connect(f"file:{Path(gamedata_db)}?mode=ro", uri=True)
        try:
            for spell_id in {r["spell_id"] for r in decoded if r["spell_id"] is not None}:
                row = gcon.execute("SELECT name FROM spells WHERE id=?", (int(spell_id),)).fetchone()
                if row:
                    names[int(spell_id)] = row[0]
        except sqlite3.Error:
            names = {}
        finally:
            gcon.close()
    nation_names = _nation_names(gamedata_db, {r["nation"] for r in decoded if r["nation"] is not None})

    def _label(row: dict) -> dict:
        spell_id = row["spell_id"]
        return {
            "spell_id": spell_id,
            "spell_name": names.get(spell_id, f"spell {spell_id}"),
            "nation": row["nation"],
            "nation_name": nation_names.get(row["nation"], f"nation {row['nation']}"),
            "ours": bool(row["ours"]),
        }

    latest = turns[-1] if turns else None
    latest_rows = [r for r in decoded if r["turn"] == latest]
    latest_readable = None if latest is None else latest not in unreadable
    active_now = [{
        **_label(r), "slot": r["slot"], "enchantment": r["enchantment"],
        "caster_id": r["caster_id"], "duration_counter": r["duration_counter"],
        "first_seen_turn": r["first_seen_turn"],
    } for r in latest_rows]

    history: dict[tuple, dict] = {}
    for r in decoded:
        key = (r["spell_id"], r["nation"])
        entry = history.setdefault(key, {**_label(r), "first_turn": r["turn"],
                                         "last_turn": r["turn"], "turns_seen": set()})
        entry["first_turn"] = min(entry["first_turn"], r["turn"])
        entry["last_turn"] = max(entry["last_turn"], r["turn"])
        entry["turns_seen"].add(r["turn"])
    ordered = []
    for entry in history.values():
        seen = sorted(entry.pop("turns_seen"))
        ordered.append({**entry, "turns_seen": len(seen), "turns": seen})
    ordered.sort(key=lambda e: (e["first_turn"], e["spell_id"] or 0))

    return {
        "nation": int(nation_id),
        "table_present": True,
        "turns_recorded": len(turns),
        "latest_turn": latest,
        "readable": latest_readable,
        "active_now": active_now,
        "active_now_count": len(active_now),
        "ours_active_now": [g for g in active_now if g["ours"]],
        "rivals_active_now": [g for g in active_now if not g["ours"]],
        "history": ordered,
        "unreadable_turns": unreadable,
        "unreadable_turn_count": len(unreadable),
    }


#: Kinds of `belief_relation` that stop us targeting a nation. The same tuple
#: `agent/decider.py` and `agent/campaign_focus.py` veto on, read once here so the
#: report and the policy can never drift apart.
PACT_KINDS = ("nap", "peace", "alliance", "ally")


def pact_cost(beliefs_db: Path, nation_id: int, gamedata_db: Path | None = None) -> dict:
    """WHAT THE NON-AGGRESSION PACT COST US -- the ground we priced and never took.

    Plain English. Once the engine confirms a pact (`agent/beliefs/peace_offers.py`
    writes `belief_relation` with `kind="nap"`), that nation disappears from our
    targeting for good: `agent/campaign_focus.py` drops every frontier province it
    owns out of `goals`, and `agent/decider.py` vetoes an elective war on it. Nothing
    in the harness ever revokes a pact or re-examines it, and nothing ever counted
    what the standing pact was costing.

    This counts it, out of the harness's OWN priced numbers -- no new model:

    * `belief_relation` gives the pact and the turn it started.
    * `belief_attack_option` rows against that nation on a later turn are attacks the
      odds model itself said were available and priced. Every one of them is an
      option the pact veto removed from `campaign_focus`.
    * `belief_province_value.value_gold` is what the harness says each of those
      provinces is worth, so the forgone value is quoted in the same currency every
      other decision in this codebase uses.
    * `attack_mission` after the pact turn is the control: did we march on that nation
      anyway? (A pact in our games is BINDING -- they are hosted without `--weakdiplo`
      or `--nodiplo`, so the engine's default applies: "Formal diplomacy is binding and
      non-aggression pacts cannot be broken without proper warning in advance", and
      "Non-aggression pact with this many turns notice before a war can start" makes
      the notice a per-pact number to be READ, never a constant to assume.)

    `undefended_option_turns` counts the strongest case only: an option whose priced
    defending stack is worth ZERO gold. That is a fact in the row, not a threshold.
    `high_confidence_option_turns` uses the repo's own attack floor
    (`agent/lanes/military.CONQUEST_PRIORITY_PWIN`, 0.80) rather than a new number.

    NOT REPORTED, deliberately: any claim that we SHOULD have broken the pact. The
    harness cannot break one -- only the "Propose a non-aggression pact" missive body
    was ever captured (`formats/diplomatic_missive.py`, "WHAT IS NOT DECODED"), so
    "Declare War" is an order we cannot write. This section measures the gap; it does
    not price a move we have no verb for.
    """
    from dominions.agent.lanes.military import CONQUEST_PRIORITY_PWIN

    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _has_table(con, "belief_relation"):
            return {"nation": int(nation_id), "pacts": [], "pact_count": 0,
                    "forgone_value_gold": 0.0, "reason": "no belief_relation table"}
        placeholders = ",".join("?" * len(PACT_KINDS))
        relations = con.execute(
            f"SELECT nation_a, nation_b, kind, since_turn, turn FROM belief_relation "
            f"WHERE kind IN ({placeholders}) ORDER BY turn", PACT_KINDS
        ).fetchall()
        options = con.execute(
            "SELECT turn, owner_est, to_province, p_win, exp_loss_gold, stack_gold "
            "FROM belief_attack_option ORDER BY turn"
        ).fetchall() if _has_table(con, "belief_attack_option") else []
        values = con.execute(
            "SELECT turn, province, value_gold FROM belief_province_value ORDER BY turn"
        ).fetchall() if _has_table(con, "belief_province_value") else []
        missions = con.execute(
            "SELECT turn, target_owner FROM attack_mission"
        ).fetchall() if _has_table(con, "attack_mission") else []
        # How far the GAME got, not how far the relation table got: a pact is written
        # once and the tracker does not restate it, so `MAX(turn)` over `belief_relation`
        # alone would report every pact as zero turns old.
        last_turn = max(
            (t for t in (
                con.execute("SELECT MAX(turn) FROM belief_relation").fetchone()[0],
                (con.execute("SELECT MAX(turn) FROM belief_province_owner").fetchone()[0]
                 if _has_table(con, "belief_province_owner") else None),
                (con.execute("SELECT MAX(turn) FROM belief_attack_option").fetchone()[0]
                 if _has_table(con, "belief_attack_option") else None),
            ) if t is not None), default=None)
    finally:
        con.close()

    # The pact partner, and the FIRST turn the pact was recorded -- a carried-forward
    # row restates the same pact, so the earliest `since_turn` is the one that binds.
    pacts: dict[int, dict] = {}
    for r in relations:
        pair = {int(r["nation_a"]), int(r["nation_b"])}
        if int(nation_id) not in pair:
            continue
        other = next(iter(pair - {int(nation_id)}), None)
        if other is None:
            continue
        since = r["since_turn"] if r["since_turn"] is not None else r["turn"]
        row = pacts.get(other)
        if row is None or since < row["since_turn"]:
            pacts[other] = {"nation": other, "kind": r["kind"], "since_turn": since}
    if not pacts:
        return {"nation": int(nation_id), "pacts": [], "pact_count": 0,
                "forgone_value_gold": 0.0, "reason": None}

    latest_value: dict[int, float] = {}
    for v in values:
        if v["value_gold"] is not None:
            latest_value[int(v["province"])] = float(v["value_gold"])
    attacked_after: dict[int, list[int]] = {}
    for m in missions:
        owner = m["target_owner"]
        if owner is None:
            continue
        attacked_after.setdefault(int(owner), []).append(int(m["turn"]))

    names = _nation_names(gamedata_db, set(pacts))
    out = []
    for nation, pact in sorted(pacts.items()):
        since = int(pact["since_turn"])
        mine = [o for o in options
                if o["owner_est"] is not None and int(o["owner_est"]) == nation
                and int(o["turn"]) >= since]
        provinces: dict[int, dict] = {}
        undefended = 0
        high_confidence = 0
        for o in mine:
            p_win = float(o["p_win"]) if o["p_win"] is not None else None
            stack = o["stack_gold"]
            if p_win is not None and p_win >= CONQUEST_PRIORITY_PWIN:
                high_confidence += 1
                if stack is not None and float(stack) == 0.0:
                    undefended += 1
            province = int(o["to_province"])
            row = provinces.setdefault(province, {
                "province": province, "option_turns": 0, "best_p_win": None,
                "min_exp_loss_gold": None,
                "value_gold": latest_value.get(province),
            })
            row["option_turns"] += 1
            if p_win is not None and (row["best_p_win"] is None or p_win > row["best_p_win"]):
                row["best_p_win"] = p_win
            loss = o["exp_loss_gold"]
            if loss is not None and (row["min_exp_loss_gold"] is None
                                     or float(loss) < row["min_exp_loss_gold"]):
                row["min_exp_loss_gold"] = float(loss)
        priced = [p for p in provinces.values()
                  if p["value_gold"] is not None
                  and p["best_p_win"] is not None
                  and p["best_p_win"] >= CONQUEST_PRIORITY_PWIN]
        out.append({
            "nation": nation,
            "nation_name": names.get(nation, f"nation {nation}"),
            "kind": pact["kind"],
            "since_turn": since,
            "turns_held": (int(last_turn) - since) if last_turn is not None else None,
            "option_turns": len(mine),
            "high_confidence_option_turns": high_confidence,
            "undefended_option_turns": undefended,
            "provinces": sorted(provinces.values(), key=lambda p: p["province"]),
            "forgone_value_gold": round(sum(p["value_gold"] for p in priced), 1),
            "attacks_by_us_after_pact": sum(1 for t in attacked_after.get(nation, ())
                                            if t >= since),
        })
    return {
        "nation": int(nation_id),
        "pacts": out,
        "pact_count": len(out),
        "forgone_value_gold": round(sum(p["forgone_value_gold"] for p in out), 1),
        "pacts_with_unpursued_ground": [p["nation"] for p in out
                                        if p["high_confidence_option_turns"]
                                        and not p["attacks_by_us_after_pact"]],
        "reason": None,
    }


def gem_idle_surplus(beliefs_db: Path) -> dict:
    """WHICH GEM PILE IS JUST SITTING THERE -- gained against spent, per path.

    Plain English. A gem stock that only ever goes up is an empire saving for nothing.
    `belief_gem_stock` records the stock of every path every turn, so every rise is a
    gem gained and every fall is a gem spent; comparing the two says outright whether a
    path has an outlet. `agent/gem_spend_contingency.py` does this arithmetic live for
    one turn to name a blocker -- this does it over the whole game so the hoard shows up
    in the same digest as everything else.

    `idle_tail_turns` is the stretch at the END of the game during which a path never
    fell once: the pile nobody was ever going to spend, measured rather than argued.
    """
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _has_table(con, "belief_gem_stock"):
            return {"paths": [], "final_total": 0, "never_spent_paths": [],
                    "reason": "no belief_gem_stock table"}
        rows = con.execute(
            "SELECT turn, path, stock FROM belief_gem_stock ORDER BY path, turn"
        ).fetchall()
    finally:
        con.close()

    series: dict[str, list[tuple[int, int]]] = {}
    for r in rows:
        if r["stock"] is None:
            continue
        series.setdefault(str(r["path"]), []).append((int(r["turn"]), int(r["stock"])))

    paths = []
    for path, points in sorted(series.items()):
        gained = spent = 0
        idle_tail = 0
        last_spend_turn = None
        for (_, before), (turn, after) in zip(points, points[1:]):
            delta = after - before
            if delta > 0:
                gained += delta
            elif delta < 0:
                spent += -delta
                last_spend_turn = turn
        final_turn = points[-1][0]
        if last_spend_turn is None:
            idle_tail = final_turn - points[0][0]
        else:
            idle_tail = final_turn - last_spend_turn
        paths.append({
            "path": path,
            "gained": gained,
            "spent": spent,
            "final_stock": points[-1][1],
            "peak_stock": max(s for _, s in points),
            "last_spend_turn": last_spend_turn,
            "idle_tail_turns": idle_tail,
        })
    return {
        "paths": paths,
        "final_total": sum(p["final_stock"] for p in paths),
        "total_gained": sum(p["gained"] for p in paths),
        "total_spent": sum(p["spent"] for p in paths),
        "never_spent_paths": [p["path"] for p in paths if p["spent"] == 0 and p["gained"]],
        "reason": None,
    }


#: The live forge/summon catalogue (`configs/combatant_packages.yaml`): every package
#: names a CHASSIS -- a recruited or summoned unit type, with the ritual that summons
#: it -- and the ITEM ids that turn that chassis into a fighting unit.  Reading it is
#: what lets this report tell a COMBAT forge from a research forge without a hardcoded
#: list: an item is a combat item because the pipeline's own catalogue asks for it.
def _combat_catalogue() -> tuple[dict[int, dict], set[int], dict[int, int | None]]:
    """(chassis by type id, every combat-package item id, every summon spell id -> chassis).

    BOTH ritual catalogues, because the magic lane reads both and they compete there
    (`agent/lanes/magic.py`): `configs/combatant_packages.yaml` carries the equipped
    combatants, `configs/magic_strategy_graphs.yaml` also carries the plain reinforcement
    summons (Clockwork Reinforcement, Mechanical Reinforcement) that have no chassis entry
    at all. A summon spell known to neither catalogue is not a summon as far as this
    report is concerned, and is left out rather than guessed at.
    """
    import yaml

    base = Path(__file__).resolve().parents[1] / "configs"
    chassis: dict[int, dict] = {}
    items: set[int] = set()
    summons: dict[int, int | None] = {}
    try:
        doc = yaml.safe_load((base / "combatant_packages.yaml").read_text()) or {}
    except (OSError, ValueError):
        doc = {}
    for name, package in sorted((doc.get("packages") or {}).items()):
        spec = (package or {}).get("chassis") or {}
        items.update(int(i) for i in ((package or {}).get("items") or ()))
        type_id = spec.get("type_id")
        if type_id is None:
            continue
        entry = chassis.setdefault(int(type_id), {
            "packages": [], "spell_id": spec.get("spell_id"),
            "acquisition": spec.get("acquisition"), "summon_kind": spec.get("summon_kind")})
        entry["packages"].append(name)
        if spec.get("acquisition") == "summon" and spec.get("spell_id") is not None:
            summons[int(spec["spell_id"])] = int(type_id)
    try:
        graphs = yaml.safe_load((base / "magic_strategy_graphs.yaml").read_text()) or {}
    except (OSError, ValueError):
        graphs = {}
    for group in graphs.values():
        for node in group if isinstance(group, list) else ():
            if not isinstance(node, dict) or node.get("acquisition") != "ritual":
                continue
            spell_id = node.get("spell_id")
            if spell_id is None or str(node.get("role", "")).startswith("global"):
                continue
            summons.setdefault(int(spell_id), node.get("chassis_type"))
    return chassis, items, {k: (int(v) if v is not None else None) for k, v in summons.items()}


def _fought_turns(con: sqlite3.Connection, type_ids: set[int]) -> dict[int, int]:
    """First turn each unit TYPE appears on OUR side of a recorded battle.

    `belief_battle.losses_by_type` is the engine's own replay roster, keyed by side
    (`attacker` / `defender` / `province_defence`) and then by type id.  Our side is
    named by `our_side`, so a type found under the OTHER side's roster is the enemy's
    unit of the same type and is not counted as ours.  A battle we only witnessed
    (`our_side` = `not_involved`) has no side of ours at all.
    """
    if not type_ids or not _has_table(con, "belief_battle"):
        return {}
    first: dict[int, int] = {}
    for turn, our_side, blob in con.execute(
            "SELECT turn, our_side, losses_by_type FROM belief_battle ORDER BY turn"):
        if our_side not in ("attacker", "defender"):
            continue
        try:
            rosters = json.loads(blob or "{}")
        except ValueError:
            continue
        roster = rosters.get(our_side) or {}
        for raw in roster:
            try:
                type_id = int(raw)
            except (TypeError, ValueError):
                continue
            if type_id in type_ids and type_id not in first:
                first[type_id] = int(turn)
    return first


def gem_combat_chain(beliefs_db: Path, nation_id: int,
                     gamedata_db: Path | None = None) -> dict:
    """WHAT THE GEMS ACTUALLY BOUGHT -- traced all the way to a battle.

    Plain English (user direction 2026-09-18: "maximizing our use of gems for forging AND
    summoning strong combatants and getting them into combat"). Gems leave the pile two
    ways, and both only pay off at the far end of the same five-step chain:

        gems SPENT -> a unit or item PRODUCED -> EQUIPPED -> MARCHED -> FOUGHT

    Every other gem report in this module stops at step one. `gem_idle_surplus` says the
    pile is not falling; `rituals_cast` says which spells went off. Neither can say that a
    Golem was summoned, armed with a Sword of Sharpness, and then stood in a lab province
    for six turns without ever marching -- which is what the two live v12-round21 games
    were doing on 2026-09-18. This walks both halves of the chain and names the step where
    the money stops turning into fighting, the same way a siege report names the wall.

    The forging half counts a forge as COMBAT work when the item is one the live combat
    package catalogue (`configs/combatant_packages.yaml`) asks for; everything else -- an
    Owl Quill, a Lightless Lantern -- is research or infrastructure work. That split is
    read from the catalogue, never from a list written here.

    The summoning half follows each summoned COMMANDER instance (`belief_mage`, the only
    per-instance commander record the belief store keeps) from the turn it first appears
    to its first equip (`belief_forged_item.equipped_to`), its first march order
    (`order_audit` move/sneak) and its first battle (`belief_battle.losses_by_type`).
    A summoned commander with no magic paths at all leaves no `belief_mage` row, so
    `commander_instances_untracked` says how many summoned leaders the type census saw
    that no instance row could be followed -- a stated blind spot, not a silent zero.

    `break_stage` is the FIRST step in the chain that produced nothing while the step
    before it produced something. It is a measurement, not a diagnosis: it says where the
    chain stops, and the reason still has to be read out of that step's own lane.
    """
    empty = {"nation": int(nation_id), "turns_recorded": 0, "forging": {}, "summoning": {},
             "reason": "no order_audit table"}
    chassis, combat_items, summon_spells = _combat_catalogue()
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _has_table(con, "order_audit"):
            return empty
        last_turn = con.execute("SELECT MAX(turn) FROM order_audit").fetchone()[0] or 0

        # ---- forging -------------------------------------------------------
        forged: Counter[int] = Counter()
        for (args_json,) in con.execute(
                "SELECT args FROM order_audit WHERE method='forge_item' AND applied=1"):
            item_id = json.loads(args_json or "{}").get("item_id")
            if item_id is not None:
                forged[int(item_id)] += 1
        ledger: list[sqlite3.Row] = []
        if _has_table(con, "belief_forged_item"):
            ledger_turn = con.execute("SELECT MAX(turn) FROM belief_forged_item").fetchone()[0]
            if ledger_turn is not None:
                ledger = con.execute(
                    "SELECT * FROM belief_forged_item WHERE turn=?", (ledger_turn,)).fetchall()

        # ---- summoning -----------------------------------------------------
        summon_casts: Counter[int] = Counter()
        for (args_json,) in con.execute(
                "SELECT args FROM order_audit WHERE method='cast_ritual' AND applied=1"):
            spell_id = json.loads(args_json or "{}").get("spell_id")
            if spell_id is not None:
                summon_casts[int(spell_id)] += 1
        produced: dict[int, dict] = {}
        if _has_table(con, "belief_army_composition"):
            for row in con.execute(
                    "SELECT turn, unit_type, role, name, count FROM belief_army_composition "
                    "WHERE source='summoned' AND nation=? ORDER BY turn", (int(nation_id),)):
                entry = produced.setdefault(int(row["unit_type"]), {
                    "unit_type": int(row["unit_type"]), "name": row["name"],
                    "role": row["role"], "first_turn": int(row["turn"]), "peak_count": 0})
                entry["peak_count"] = max(entry["peak_count"], int(row["count"] or 0))
        instances: dict[int, dict] = {}
        if _has_table(con, "belief_mage") and produced:
            marks = ",".join("?" * len(produced))
            for row in con.execute(
                    f"SELECT turn, instance_id, type_id, name FROM belief_mage "
                    f"WHERE type_id IN ({marks}) ORDER BY turn", tuple(sorted(produced))):
                entry = instances.setdefault(int(row["instance_id"]), {
                    "instance_id": int(row["instance_id"]), "type_id": int(row["type_id"]),
                    "name": row["name"], "arrived_turn": int(row["turn"]),
                    "equipped_turn": None, "first_march_turn": None, "fought_turn": None})
                entry["arrived_turn"] = min(entry["arrived_turn"], int(row["turn"]))
        for row in ledger:
            target = row["equipped_to"]
            if target is not None and int(target) in instances and row["equipped_turn"] is not None:
                entry = instances[int(target)]
                entry["equipped_turn"] = min(int(row["equipped_turn"]),
                                             entry["equipped_turn"] or int(row["equipped_turn"]))
        if instances:
            marks = ",".join("?" * len(instances))
            for turn, commander in con.execute(
                    f"SELECT turn, commander FROM order_audit WHERE applied=1 "
                    f"AND method IN ('move','sneak') AND commander IN ({marks})",
                    tuple(sorted(instances))):
                entry = instances[int(commander)]
                entry["first_march_turn"] = min(int(turn),
                                                entry["first_march_turn"] or int(turn))
        fought = _fought_turns(con, set(produced) | {int(r["equipped_to_type"]) for r in ledger
                                                     if r["equipped_to_type"] is not None})
    finally:
        con.close()

    for entry in instances.values():
        entry["fought_turn"] = fought.get(entry["type_id"])
        end = entry["fought_turn"] or entry["first_march_turn"] or last_turn
        entry["idle_turns_before_first_march"] = max(0, (entry["first_march_turn"] or last_turn)
                                                     - entry["arrived_turn"])
        entry["still_never_fought"] = entry["fought_turn"] is None
        del end

    names: dict[int, str] = {}
    if gamedata_db is not None and Path(gamedata_db).exists():
        gcon = sqlite3.connect(f"file:{Path(gamedata_db)}?mode=ro", uri=True)
        try:
            for item_id in forged:
                row = gcon.execute("SELECT name FROM BaseI WHERE id=?", (item_id,)).fetchone()
                if row:
                    names[item_id] = row[0]
        except sqlite3.Error:
            names = {}
        finally:
            gcon.close()

    equipped_by_item: Counter[int] = Counter()
    lag_by_item: dict[int, list[int]] = {}
    for row in ledger:
        item_id = int(row["item_id"]) if row["item_id"] is not None else None
        if item_id is None or row["equipped_turn"] is None or row["forge_turn"] is None:
            continue
        equipped_by_item[item_id] += 1
        lag_by_item.setdefault(item_id, []).append(int(row["equipped_turn"]) - int(row["forge_turn"]))
    items_report = []
    for item_id, count in sorted(forged.items(), key=lambda kv: (-kv[1], kv[0])):
        lags = sorted(lag_by_item.get(item_id, ()))
        items_report.append({
            "item_id": item_id, "name": names.get(item_id, f"item {item_id}"),
            "combat_package_item": item_id in combat_items, "forged": count,
            "equipped": equipped_by_item.get(item_id, 0),
            "median_equip_lag_turns": lags[len(lags) // 2] if lags else None})
    combat_forged = sum(r["forged"] for r in items_report if r["combat_package_item"])
    combat_equipped = sum(r["equipped"] for r in items_report if r["combat_package_item"])
    bearers = {int(r["equipped_to"]) for r in ledger
               if r["equipped_to"] is not None and r["item_id"] is not None
               and int(r["item_id"]) in combat_items}
    bearer_types = {int(r["equipped_to_type"]) for r in ledger
                    if r["equipped_to_type"] is not None and r["item_id"] is not None
                    and int(r["item_id"]) in combat_items}
    marched_bearers = {iid for iid in bearers
                       if instances.get(iid, {}).get("first_march_turn") is not None}
    forging = {
        "forge_orders": sum(forged.values()),
        "combat_item_forges": combat_forged,
        "other_item_forges": sum(forged.values()) - combat_forged,
        "combat_share": (round(combat_forged / sum(forged.values()), 3)
                         if forged else None),
        "items": items_report,
        "combat_items_equipped": combat_equipped,
        "combat_bearers": sorted(bearers),
        "combat_bearers_that_marched": sorted(marched_bearers),
        "combat_bearer_types_that_fought": sorted(t for t in bearer_types if t in fought),
        "chain": {"spent": combat_forged, "produced": combat_forged,
                  "equipped": combat_equipped, "marched": len(marched_bearers),
                  "fought": len([t for t in bearer_types if t in fought])},
    }
    forging["break_stage"] = _first_break(forging["chain"])

    casts_report = [{"spell_id": sid, "casts": n, "chassis_type": summon_spells[sid]}
                    for sid, n in sorted(summon_casts.items()) if sid in summon_spells]
    commander_instances = sorted(instances.values(), key=lambda e: e["arrived_turn"])
    leaders = {t for t, c in produced.items() if c["role"] == "leader"}
    tracked = {e["type_id"] for e in commander_instances}
    summoning = {
        "summon_casts": sum(r["casts"] for r in casts_report),
        "casts": casts_report,
        "never_cast_summons": sorted(sid for sid in summon_spells if sid not in summon_casts),
        "produced_types": sorted(produced.values(), key=lambda e: e["first_turn"]),
        "commander_instances": commander_instances,
        "commander_instances_untracked": sorted(leaders - tracked),
        "chain": {
            "spent": sum(r["casts"] for r in casts_report),
            "produced": sum(c["peak_count"] for c in produced.values()),
            "equipped": sum(1 for e in commander_instances if e["equipped_turn"] is not None),
            "marched": sum(1 for e in commander_instances if e["first_march_turn"] is not None),
            "fought": sum(1 for e in commander_instances if e["fought_turn"] is not None),
        },
    }
    summoning["break_stage"] = _first_break(summoning["chain"])
    return {
        "nation": int(nation_id), "turns_recorded": int(last_turn),
        "forging": forging, "summoning": summoning, "reason": None,
        "basis": "order_audit forge_item/cast_ritual x belief_forged_item x "
                 "belief_army_composition(source=summoned) x belief_mage x belief_battle "
                 "rosters; combat/research split read from configs/combatant_packages.yaml",
    }


#: The chain's steps, in the order the gems travel them.
_CHAIN_STAGES = ("spent", "produced", "equipped", "marched", "fought")


def _first_break(chain: dict) -> str | None:
    """The first step that produced nothing while the step before it produced something."""
    for before, after in zip(_CHAIN_STAGES, _CHAIN_STAGES[1:]):
        if chain.get(before) and not chain.get(after):
            return after
    return None


#: A global enchantment is its OWN spell class in the installed rules database, and
#: `rituals_cast` cannot tell one from a summon. Effect number 81 ("Enchant Battlefield |
#: Enchant World") on a `ritual` row is the global; a summon is effect 1 or 21 and a local
#: province enchantment (Astral Projection) is effect 82. Every v12 game so far cast
#: dozens of "rituals" and not one global, and nothing in this report could say so.
GLOBAL_ENCHANT_EFFECT = "81"

#: The gamedata path column order, and the `belief_gem_stock.path` letters.
_PATH_LETTERS = "FAWESDNGBH"

#: `agent/beliefs/research.SCHOOLS` -- the school index the `spells` table uses against the
#: column `belief_research` records it in. Kept as a literal so this read-only report never
#: imports the live agent package.
_SCHOOL_COLUMNS = {0: "conjuration", 1: "alteration", 2: "evocation", 3: "construction",
                   4: "enchantment", 5: "thaumaturgy", 6: "blood_magic"}

#: IDLE-GEM CEILING (doctrine, 2026-09-18): no more than this many gems of any one path
#: should sit idle mid-to-late game, UNLESS the empire is deliberately saving toward a
#: named global's real gem cost. Twenty is below the cheapest global in the installed
#: rules (50 gems), which is the point: any stock above it is either committed to a
#: named global or it is a hoard. This report MEASURES the ceiling; it does not enforce it.
IDLE_GEM_CEILING = 20


def global_enchantment_catalogue(gamedata_db: Path) -> list[dict]:
    """Every global enchantment in the installed rules, with its real cost and gates.

    Read from `effects_spells` rather than from `configs/global_rituals.yaml`: the config
    lists the four Earth globals somebody wrote down, and the question this report has to
    answer is whether ANY global in the game was ever reachable, including the ones nobody
    listed.
    """
    con = sqlite3.connect(f"file:{Path(gamedata_db)}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT s.id, s.name, s.school, s.researchlevel, s.path1, s.pathlevel1, "
            "       s.path2, s.pathlevel2, s.gemcost "
            "FROM spells s JOIN effects_spells e ON e.record_id = s.effect_record_id "
            "WHERE e.effect_number = ? AND e.ritual = '1'", (GLOBAL_ENCHANT_EFFECT,)
        ).fetchall()
    finally:
        con.close()
    out = []
    for sid, name, school, research, p1, l1, p2, l2, gems in rows:
        try:
            school, research, p1, l1, p2, l2, gems = (int(school), int(research), int(p1),
                                                      int(l1), int(p2), int(l2), int(gems))
        except (TypeError, ValueError):
            continue
        if not 0 <= p1 < len(_PATH_LETTERS):
            continue
        requires = {_PATH_LETTERS[p1]: l1}
        if 0 <= p2 < len(_PATH_LETTERS):
            requires[_PATH_LETTERS[p2]] = max(requires.get(_PATH_LETTERS[p2], 0), l2)
        out.append({"spell_id": int(sid), "name": str(name),
                    "school": school, "school_name": _SCHOOL_COLUMNS.get(school, str(school)),
                    "research_level": research, "requires": requires, "gem_cost": gems,
                    "gem_path": _PATH_LETTERS[p1]})
    return sorted(out, key=lambda r: (r["school"], r["research_level"], r["spell_id"]))


def _item_path_grants(gamedata_db: Path, item_ids: set[int]) -> dict[int, dict[str, int]]:
    """Path levels each forged item grants its bearer (`BaseI` path columns)."""
    if not item_ids:
        return {}
    con = sqlite3.connect(f"file:{Path(gamedata_db)}?mode=ro", uri=True)
    try:
        columns = ",".join(f'"{letter}"' for letter in _PATH_LETTERS if letter != "H")
        rows = con.execute(
            f"SELECT id,{columns} FROM BaseI WHERE id IN (%s)"
            % ",".join("?" * len(item_ids)), [str(i) for i in sorted(item_ids)]).fetchall()
    finally:
        con.close()
    grants: dict[int, dict[str, int]] = {}
    letters = [letter for letter in _PATH_LETTERS if letter != "H"]
    for row in rows:
        entry = {}
        for letter, raw in zip(letters, row[1:]):
            raw = str(raw or "").strip()
            if raw.lstrip("-").isdigit() and int(raw) > 0:
                entry[letter] = int(raw)
        if entry:
            grants[int(row[0])] = entry
    return grants


def _best_paths_at_last_turn(con: sqlite3.Connection, gamedata_db: Path | None) -> dict:
    """The highest STORED and highest EFFECTIVE level our empire held in each path.

    `belief_mage.paths` is stored paths with "equipment modifiers excluded"
    (`agent/beliefs/mages.py`), and the live selector prices a caster through
    `booster_pipeline.effective_magic_paths`, which DOES count a forged booster. Reporting
    only the stored number would have understated the empire by a level and hidden the one
    thing that matters here: whether any caster ever cleared a global's path bar.
    """
    stored: dict[int, dict[str, int]] = {}
    if _has_table(con, "belief_mage"):
        last = con.execute("SELECT MAX(turn) FROM belief_mage").fetchone()[0]
        if last is not None:
            for instance_id, raw in con.execute(
                    "SELECT instance_id, paths FROM belief_mage WHERE turn=?", (last,)):
                try:
                    paths = json.loads(raw or "{}")
                except json.JSONDecodeError:
                    continue
                stored[int(instance_id)] = {str(k): int(v) for k, v in paths.items()
                                            if isinstance(v, (int, float))}
    worn: dict[int, list[int]] = {}
    if _has_table(con, "belief_forged_item"):
        last = con.execute("SELECT MAX(turn) FROM belief_forged_item").fetchone()[0]
        if last is not None:
            for item_id, bearer in con.execute(
                    "SELECT item_id, equipped_to FROM belief_forged_item "
                    "WHERE turn=? AND status='equipped' AND equipped_to IS NOT NULL", (last,)):
                worn.setdefault(int(bearer), []).append(int(item_id))
    grants = (_item_path_grants(gamedata_db, {i for ids in worn.values() for i in ids})
              if gamedata_db is not None and Path(gamedata_db).exists() else {})
    best_stored: dict[str, int] = {}
    best_effective: dict[str, int] = {}
    for instance_id, paths in stored.items():
        effective = dict(paths)
        for item_id in worn.get(instance_id, ()):
            for letter, level in grants.get(item_id, {}).items():
                # A path-boosting item "only work[s] if the user's skill in that path is at
                # least 1" (dom6 manual) -- a booster never OPENS a path.
                if effective.get(letter, 0) >= 1:
                    effective[letter] = effective[letter] + level
        for letter, level in paths.items():
            best_stored[letter] = max(best_stored.get(letter, 0), level)
        for letter, level in effective.items():
            best_effective[letter] = max(best_effective.get(letter, 0), level)
    return {"best_stored": best_stored, "best_effective": best_effective,
            "casters": len(stored), "boosted_casters": len([c for c in worn if c in stored])}


def global_reachability(beliefs_db: Path, gamedata_db: Path | None = None, *,
                        idle_ceiling: int = IDLE_GEM_CEILING) -> dict:
    """COULD WE HAVE PUT A GLOBAL UP -- and if so, which wall stopped us anyway.

    `global_enchantments` above reads back what IS running. This asks the opposite
    question: of every global in the game, which ones were within reach, and of those,
    which were never cast.

    Plain English. A global enchantment is the one permanent, empire-wide spell in the
    game: cast it once and it keeps paying every turn until somebody dispels it. Three
    things all have to be true at the same moment before one can be cast -- the school
    researched to its level, a living mage holding the required path level, and the gems in
    the bank. `rituals_cast` counts summons and globals together, so a campaign that cast
    forty summons and zero globals read as a busy magic lane.

    This section separates them and, when a global was never cast, says WHICH of the three
    walls was standing, measured three ways:

    * `by_research` / `by_paths` / `by_gems` -- how many of the installed rules' globals
      each gate would have allowed at the END of the game. A global counted in
      `reachable_all_three` and still never cast is a DECISION gap; a global that clears
      research and gems but fails on paths is a CAPABILITY gap, and no amount of gem
      discipline will move it.
    * `refusals` -- the live selector's own stated reason per spell, read back from the
      `decision` trace (`agent/global_rituals.py` fills a refusal list and
      `agent/lanes/magic.py` traces it). Silence here means the selector never ran.
    * `idle_gem_ceiling` -- every path holding more than `idle_ceiling` gems at the end,
      set against the cheapest global that path could ever pay for. A path over the
      ceiling with NO global it could reach is a hoard with no global outlet; the
      ceiling is not the reason it did not cast.

    Everything is measured at the LAST recorded turn, deliberately: a game still running
    has not finished failing to cast, and an "ever reached" high-water mark across turns
    would credit a research level to a turn whose mage was already dead.
    """
    empty = {"globals_in_rules": 0, "globals_cast": [], "cast_count": 0,
             "by_research": [], "by_paths": [], "by_gems": [], "reachable_all_three": [],
             "reachable_never_cast": [], "already_up": [],
             "best_stored_paths": {}, "best_effective_paths": {}, "research_levels": {},
             "gem_stock": {}, "idle_gem_ceiling": [], "refusals": [], "verdict": [],
             "reason": "no rules database given; a global cannot be told from a summon"}
    if gamedata_db is None or not Path(gamedata_db).exists():
        return empty
    catalogue = global_enchantment_catalogue(gamedata_db)
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        research: dict[str, int] = {}
        if _has_table(con, "belief_research"):
            row = con.execute("SELECT * FROM belief_research WHERE turn="
                              "(SELECT MAX(turn) FROM belief_research)").fetchone()
            if row is not None:
                research = {column: int(row[column]) for column in _SCHOOL_COLUMNS.values()
                            if column in row.keys() and row[column] is not None}
        stock: dict[str, int] = {}
        if _has_table(con, "belief_gem_stock"):
            for row in con.execute("SELECT path, stock FROM belief_gem_stock WHERE turn="
                                   "(SELECT MAX(turn) FROM belief_gem_stock)"):
                if row["stock"] is not None:
                    stock[str(row["path"])] = int(row["stock"])
        paths = _best_paths_at_last_turn(con, gamedata_db)
        cast_ids: Counter[int] = Counter()
        if _has_table(con, "order_audit"):
            for (args_json,) in con.execute(
                    "SELECT args FROM order_audit WHERE method='cast_ritual'"):
                spell_id = json.loads(args_json or "{}").get("spell_id")
                if spell_id is not None:
                    cast_ids[int(spell_id)] += 1
        refusals: Counter[tuple] = Counter()
        if _has_table(con, "decision"):
            for (trace_json,) in con.execute(
                    "SELECT trace FROM decision WHERE trace LIKE '%global enchantment%'"):
                try:
                    steps = json.loads(trace_json or "[]")
                except json.JSONDecodeError:
                    continue
                for step in steps if isinstance(steps, list) else ():
                    if not isinstance(step, dict) or not str(
                            step.get("step", "")).startswith("global enchantment"):
                        continue
                    saw = step.get("saw") if isinstance(step.get("saw"), dict) else {}
                    refusals[(step.get("step"), saw.get("spell_id"),
                              str(step.get("concluded")))] += 1
        ours_up: set[int] = set()
        if _has_table(con, "belief_active_globals"):
            for (spell_id,) in con.execute(
                    "SELECT DISTINCT spell_id FROM belief_active_globals "
                    "WHERE ours=1 AND spell_id IS NOT NULL"):
                ours_up.add(int(spell_id))
    finally:
        con.close()

    names = {s["spell_id"]: s["name"] for s in catalogue}
    global_ids = set(names)
    cast_globals = sorted(gid for gid in cast_ids if gid in global_ids)
    #: A global we already paid for, or that the world's own array shows running under our
    #: flag, is NOT an unexplained miss and is NOT something to keep saving for -- the
    #: engine allows one copy. Kept separate from `reachable` so the reachability numbers
    #: stay a plain statement of what the gates allowed.
    already_up = set(cast_globals) | (ours_up & global_ids)

    effective = paths["best_effective"]
    by_research, by_paths, by_gems, reachable = [], [], [], []
    #: Globals the empire could legally cast the moment it had the gems -- the ONLY
    #: globals a "we are saving up" claim can honestly point at.
    blocked_only_on_gems = []
    for spell in catalogue:
        research_ok = research.get(spell["school_name"], -1) >= spell["research_level"]
        paths_ok = all(effective.get(letter, 0) >= level
                       for letter, level in spell["requires"].items())
        gems_ok = stock.get(spell["gem_path"], 0) >= spell["gem_cost"]
        if research_ok:
            by_research.append(spell["spell_id"])
        if paths_ok:
            by_paths.append(spell["spell_id"])
        if gems_ok:
            by_gems.append(spell["spell_id"])
        if research_ok and paths_ok and gems_ok:
            reachable.append(spell["spell_id"])
        elif research_ok and paths_ok and spell["spell_id"] not in already_up:
            blocked_only_on_gems.append(spell)
    reachable_never_cast = [gid for gid in reachable if gid not in already_up]

    ceiling = []
    for letter, held in sorted(stock.items()):
        if held <= int(idle_ceiling):
            continue
        payable = [s for s in catalogue if s["gem_path"] == letter]
        saving_targets = [s for s in blocked_only_on_gems if s["gem_path"] == letter]
        reachable_here = [s["spell_id"] for s in payable
                          if s["spell_id"] in reachable_never_cast]
        if reachable_here:
            verdict_line = ("a reachable global is affordable in this path and was not "
                            "cast: the ceiling is not what stopped it")
        elif saving_targets:
            verdict_line = ("saving is justified: this path is short of "
                            f"{min(s['gem_cost'] for s in saving_targets)} gems for "
                            + ", ".join(s["name"] for s in saving_targets))
        elif payable:
            verdict_line = ("a hoard with no global outlet: no global paid in this path "
                            "clears this game's research and caster paths at any stock")
        else:
            verdict_line = "no global of any school is paid in this path"
        ceiling.append({
            "path": letter, "stock": held, "ceiling": int(idle_ceiling),
            "over_ceiling_by": held - int(idle_ceiling),
            "cheapest_global_gems": min((s["gem_cost"] for s in payable), default=None),
            "globals_paid_in_this_path": len(payable),
            "reachable_globals_here": reachable_here,
            "saving_toward_a_global_would_justify": bool(saving_targets),
            "saving_targets": [{"spell_id": s["spell_id"], "name": s["name"],
                                "gem_cost": s["gem_cost"]} for s in saving_targets],
            "verdict": verdict_line,
        })

    verdict = []
    if not cast_globals:
        verdict.append(f"no global enchantment was ever cast; {len(catalogue)} exist in the "
                       f"installed rules")
    if not by_paths:
        verdict.append(
            "NOT ONE global in the game was path-reachable: the best effective paths this "
            f"empire ever fielded were {effective or 'unknown'}, and every global needs more. "
            "This is a caster-capability wall, not a gem-discipline or valuation one.")
    elif reachable_never_cast:
        verdict.append(
            "DECISION GAP, not a capability one: "
            + ", ".join(f"{names[gid]} ({gid})" for gid in reachable_never_cast)
            + " cleared research, caster paths AND gems at the last turn and was still not "
              "cast -- read `refusals` for the gate the live selector actually named.")
    elif not reachable:
        verdict.append("some globals cleared a gate but none cleared all three at the last turn")
    over = [row["path"] for row in ceiling]
    if over:
        verdict.append(
            f"paths over the {int(idle_ceiling)}-gem idle ceiling: " + ", ".join(over)
            + f"; the cheapest global in the rules costs "
              f"{min((s['gem_cost'] for s in catalogue), default=0)} gems, so a stock above "
              "the ceiling is either named against a specific global or it is a hoard")
    return {
        "globals_in_rules": len(catalogue),
        "globals_cast": [{"spell_id": gid, "name": names[gid], "casts": cast_ids[gid]}
                         for gid in cast_globals],
        "cast_count": sum(cast_ids[gid] for gid in cast_globals),
        "by_research": by_research,
        "by_paths": by_paths,
        "by_gems": by_gems,
        "reachable_all_three": reachable,
        "reachable_never_cast": reachable_never_cast,
        "already_up": sorted(already_up),
        "best_stored_paths": paths["best_stored"],
        "best_effective_paths": effective,
        "casters_counted": paths["casters"],
        "boosted_casters": paths["boosted_casters"],
        "research_levels": research,
        "gem_stock": stock,
        "idle_gem_ceiling": ceiling,
        "cheapest_global_gems": min((s["gem_cost"] for s in catalogue), default=None),
        "refusals": sorted(
            ({"step": step, "spell_id": spell_id, "name": names.get(spell_id),
              "reason": reason, "turns": count}
             for (step, spell_id, reason), count in refusals.items()),
            key=lambda r: -r["turns"]),
        "verdict": verdict,
        "reason": None,
    }


def scry_discipline(beliefs_db: Path) -> dict:
    """WHAT THE SCRYING COST -- and how much of it told us nothing new.

    Plain English. Astral Projection (spell 643, 2 astral pearls) lets one mage look at
    one province for ONE MONTH (game manual p.223); the cord it travels on can be
    detected and cut by an enemy Astral mage, so a look is never free. Three ways a look
    is wasted, counted here against what the game actually did:

    - REPEAT: we looked at the same province again within `interval` turns. The first
      live measurement (V12 `dominions_ulm_ma.199`) re-scried province 78 on every one
      of turns 120-126 and province 63 on 132, 133 and 134.
    - LOW VALUE: the province was not worth the pearls. One look resolves a border-
      information share (0.08) of the province's own `belief_province_value`; against 40
      gold a pearl the cut is 1,000 gold of province value.
    - ALREADY WATCHED: one of our own units stood in the province that turn, so the
      `sighting` ledger already held it -- we paid to see what we could see for free.

    The gate that refuses these lives in `agent/astral_scouting.py`; this counts them
    whether the gate is on or off, so a round can show the saving instead of asserting it.
    """
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _has_table(con, "order_audit"):
            return {"casts": 0, "reason": "no order_audit table"}
        rows = con.execute(
            "SELECT turn, args FROM order_audit "
            "WHERE method='cast_ritual' AND applied=1 ORDER BY turn"
        ).fetchall()
        values = {}
        if _has_table(con, "belief_province_value"):
            values = {(int(r["turn"]), int(r["province"])): float(r["value_gold"] or 0.0)
                      for r in con.execute(
                          "SELECT turn, province, value_gold FROM belief_province_value")
                      if r["province"] is not None}
        watched = set()
        if _has_table(con, "sighting"):
            watched = {(int(r["turn"]), int(r["province"]))
                       for r in con.execute(
                           "SELECT turn, province FROM sighting WHERE kind='own'")
                       if r["province"] is not None}
    finally:
        con.close()

    casts = []
    for r in rows:
        try:
            args = json.loads(r["args"] or "{}")
        except (json.JSONDecodeError, TypeError):
            continue
        if int(args.get("spell_id") or 0) != SCRY_SPELL_ID:
            continue
        target = args.get("target_province")
        if target is None:
            continue
        casts.append((int(r["turn"]), int(target)))
    if not casts:
        return {"casts": 0, "reason": None, "repeat_casts": 0, "low_value_casts": 0,
                "already_watched_casts": 0, "wasted_casts": 0, "wasted_pearls": 0,
                "max_casts_in_one_turn": 0, "busiest_turn": None, "repeat_targets": []}

    last_seen: dict[int, int] = {}
    repeats: dict[int, int] = {}
    repeat_n = low_value = watched_n = 0
    wasted_turns_targets = set()
    for turn, target in casts:
        previous = last_seen.get(target)
        if previous is not None and turn - previous < SCRY_REPEAT_TURNS:
            repeat_n += 1
            repeats[target] = repeats.get(target, 0) + 1
            wasted_turns_targets.add((turn, target))
        last_seen[target] = turn
        value = values.get((turn, target))
        if value is not None and value * SCRY_INFO_SHARE < SCRY_GEM_COST * SCRY_GEM_GOLD:
            low_value += 1
            wasted_turns_targets.add((turn, target))
        if (turn, target) in watched:
            watched_n += 1
            wasted_turns_targets.add((turn, target))
    per_turn: dict[int, int] = {}
    for turn, _ in casts:
        per_turn[turn] = per_turn.get(turn, 0) + 1
    busiest = max(per_turn, key=lambda t: (per_turn[t], t))
    return {
        "casts": len(casts),
        "distinct_targets": len({t for _, t in casts}),
        "repeat_casts": repeat_n,
        "repeat_window_turns": SCRY_REPEAT_TURNS,
        "repeat_targets": sorted(
            ({"province": p, "extra_looks": n} for p, n in repeats.items()),
            key=lambda d: -d["extra_looks"])[:10],
        "low_value_casts": low_value,
        "low_value_cut_gold": SCRY_GEM_COST * SCRY_GEM_GOLD / SCRY_INFO_SHARE,
        "already_watched_casts": watched_n,
        "wasted_casts": len(wasted_turns_targets),
        "wasted_pearls": len(wasted_turns_targets) * SCRY_GEM_COST,
        "pearls_spent": len(casts) * SCRY_GEM_COST,
        "max_casts_in_one_turn": per_turn[busiest],
        "busiest_turn": busiest,
        "reason": None,
    }


def _army_census(con: sqlite3.Connection, nation_id: int) -> dict[int, dict[tuple[int, str], dict]]:
    """{turn: {(unit_type, role): {name, count}}} -- `belief_army_composition` summed over
    the `source` column, which splits the same type across `recruited`/`summoned`/
    `unattributed` and would otherwise double-count a body that changed provenance."""
    if not _has_table(con, "belief_army_composition"):
        return {}
    out: dict[int, dict[tuple[int, str], dict]] = {}
    for turn, unit_type, role, name, count in con.execute(
        "SELECT turn, unit_type, role, name, count FROM belief_army_composition "
        "WHERE nation = ? ORDER BY turn", (nation_id,)
    ):
        cell = out.setdefault(int(turn), {}).setdefault(
            (int(unit_type), role), {"name": name or "", "count": 0})
        cell["count"] += int(count or 0)
        if not cell["name"]:
            cell["name"] = name or ""
    return out


def _recruit_arrivals(con: sqlite3.Connection) -> dict[int, Counter]:
    """{order turn: {unit_type: quantity}} from applied `economy/recruit` orders.

    Measured on v12-round21/g000: a recruit ordered on turn T is standing in the army
    census at turn T+1 (Master Smith 325: ordered T1 -> 1 body at T2; ordered T7 -> 2 at
    T8; T9 -> 3 at T10; T12 -> 4 at T13). So arrivals recorded against the ORDER turn are
    credited to the next census turn, which is how `army_losses` uses them."""
    if not _has_table(con, "order_audit"):
        return {}
    out: dict[int, Counter] = {}
    for turn, args_json in con.execute(
        "SELECT turn, args FROM order_audit WHERE method = 'recruit' AND applied = 1"
    ):
        try:
            args = json.loads(args_json or "{}")
            unit_id = int(args["unit_id"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
        try:
            quantity = int(args.get("quantity") or 1)
        except (TypeError, ValueError):
            quantity = 1
        out.setdefault(int(turn), Counter())[unit_id] += quantity
    return out


def _ritual_summon_products(gamedata_db: Path | None) -> dict[int, dict]:
    """{spell_id: {"name", "unit_types": set[int], "effects_count"}} for every RITUAL in the
    rules database whose effect puts units on the map (effect 1 = summon, 21 = commander).

    `effects_count` is the rules database's own body-count field and it is only sometimes a
    plain number: Golem Construction (1097) carries `1` and really does deliver one Golem,
    while Clockwork Horrors (1088) and Mechanical Men (1096) both carry `1013`, a coded
    value that scales with the caster's path and is NOT a count. So the count is passed
    through verbatim and labelled, never trusted as a batch size -- the measured census
    delta in `summons_ledger` is the real source for that."""
    if gamedata_db is None or not Path(gamedata_db).exists():
        return {}
    gd = sqlite3.connect(f"file:{Path(gamedata_db)}?mode=ro", uri=True)
    try:
        if not _has_table(gd, "effects_spells") or not _has_table(gd, "spells"):
            return {}
        produces: dict[int, dict] = {}
        for spell_id, name, count, effect, argument in gd.execute(
            "SELECT s.id, s.name, s.effects_count, e.effect_number, e.raw_argument FROM spells s "
            "JOIN effects_spells e ON e.record_id = s.effect_record_id WHERE e.ritual = '1'"
        ):
            try:
                if int(effect) not in (1, 21) or not int(argument):
                    continue
            except (TypeError, ValueError):
                continue
            try:
                effects_count = int(count)
            except (TypeError, ValueError):
                effects_count = None
            entry = produces.setdefault(int(spell_id), {
                "name": name or f"spell {spell_id}",
                "unit_types": set(),
                "effects_count": effects_count,
            })
            entry["unit_types"].add(int(argument))
    finally:
        gd.close()
    return produces


def _summon_windows(con: sqlite3.Connection, gamedata_db: Path | None) -> dict[int, set[int]]:
    """{cast turn: {unit_type a ritual cast that turn can put on the map}}.

    A ritual's body COUNT is not in the order (`cast_ritual` args carry only the spell and
    a target), so a summon cannot be netted off a census drop the way a recruit can. The
    types it could deliver are therefore only FLAGGED: a drop in one of them inside the
    same window is reported separately as uncertain, never counted as a confident loss."""
    if gamedata_db is None or not _has_table(con, "order_audit"):
        return {}
    produces = {sid: entry["unit_types"] for sid, entry in
                _ritual_summon_products(gamedata_db).items()}
    if not produces:
        return {}
    out: dict[int, set[int]] = {}
    for turn, args_json in con.execute(
        "SELECT turn, args FROM order_audit WHERE method = 'cast_ritual'"
    ):
        try:
            spell_id = int(json.loads(args_json or "{}")["spell_id"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
        if spell_id in produces:
            out.setdefault(int(turn), set()).update(produces[spell_id])
    return out


def army_losses(beliefs_db: Path, nation_id: int, gamedata_db: Path | None = None) -> dict:
    """WHAT WE LOST, by unit type, leaders included -- the ledger `belief_army_composition`
    has always implied but nobody computed.

    Plain English: the census says how many of each type we own each turn. Between two
    censuses a type can only go up by an arrival and down by a death (or a body leaving
    us -- a mercenary contract ending reads the same way, and is named below). So for
    every consecutive pair of census turns:

        lost = previous count + recruits that arrived - current count      (when positive)

    Netting the arrivals off is what separates "we actually had fewer than last turn" from
    "we just did not build more this turn", and it also catches a loss that a same-window
    recruit would otherwise HIDE (5 died, 5 arrived, the raw count never moved).

    Leaders are first-class here: `role` comes straight from the census (`leader` for a
    commander, `troop` for a soldier, `mount` for a commander's steed), so the report says
    "2 Master Smiths" as readily as "12 Infantry of Ulm".

    Two honest limits, both reported rather than papered over:
      * a ritual summon's body count is not in the order, so types a ritual could have
        delivered in the same window are listed under `uncertain_summon_window` instead of
        being counted (pass `gamedata_db` to get that flagging at all -- without it the
        report says so in `summon_cross_check`);
      * a mercenary company whose contract ends drops out of the census exactly like a
        casualty. It IS a loss of force, but not a death; `bid_mercenary` carries no unit
        type, so it cannot be split out."""
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    try:
        census = _army_census(con, nation_id)
        arrivals = _recruit_arrivals(con)
        summons = _summon_windows(con, gamedata_db)
    finally:
        con.close()
    if not census:
        return {"turns_covered": 0, "by_type": [], "by_role": {}, "total_lost": 0,
                "uncertain_summon_window": [], "summon_cross_check": gamedata_db is not None,
                "series": []}
    turns = sorted(census)
    names: dict[tuple[int, str], str] = {}
    lost: Counter = Counter()
    uncertain: Counter = Counter()
    series: list[dict] = []
    for previous, current in zip(turns, turns[1:], strict=False):
        window = range(previous, current)  # orders placed at T land in the census at T+1
        arrived: Counter = Counter()
        flagged: set[int] = set()
        for t in window:
            arrived.update(arrivals.get(t, Counter()))
            flagged.update(summons.get(t, set()))
        before, after = census[previous], census[current]
        turn_lost: Counter = Counter()
        for key in set(before) | set(after):
            unit_type, _role = key
            names.setdefault(key, (before.get(key) or after.get(key))["name"])
            gap = (before.get(key, {"count": 0})["count"] + arrived.get(unit_type, 0)
                   - after.get(key, {"count": 0})["count"])
            if gap <= 0:
                continue
            if unit_type in flagged:
                uncertain[key] += gap
            else:
                lost[key] += gap
                turn_lost[key] += gap
        if turn_lost:
            series.append({
                "from_turn": previous, "to_turn": current,
                "lost": sum(turn_lost.values()),
                "by_type": sorted(
                    ({"unit_type": t, "role": r, "name": names[(t, r)], "lost": n}
                     for (t, r), n in turn_lost.items()), key=lambda d: -d["lost"]),
            })
    by_role: dict[str, int] = {}
    for (_t, role), n in lost.items():
        by_role[role] = by_role.get(role, 0) + n
    return {
        "turns_covered": len(turns),
        "first_turn": turns[0],
        "last_turn": turns[-1],
        "by_type": sorted(
            ({"unit_type": t, "role": r, "name": names[(t, r)], "lost": n}
             for (t, r), n in lost.items()), key=lambda d: (-d["lost"], d["unit_type"])),
        "by_role": by_role,
        "total_lost": sum(lost.values()),
        "leaders_lost": by_role.get("leader", 0),
        "leaders_lost_by_type": sorted(
            ({"unit_type": t, "name": names[(t, r)], "lost": n}
             for (t, r), n in lost.items() if r == "leader"), key=lambda d: -d["lost"]),
        "uncertain_summon_window": sorted(
            ({"unit_type": t, "role": r, "name": names[(t, r)], "lost": n}
             for (t, r), n in uncertain.items()), key=lambda d: -d["lost"]),
        "summon_cross_check": gamedata_db is not None,
        "series": series,
    }


def _losses_across_games(per_game: list[dict]) -> list[dict]:
    """Every game's `army_losses.by_type` added up into one batch-wide ledger."""
    totals: Counter = Counter()
    names: dict[tuple[int, str], str] = {}
    for game in per_game:
        for entry in game.get("army_losses", {}).get("by_type", []):
            key = (entry["unit_type"], entry["role"])
            totals[key] += entry["lost"]
            names.setdefault(key, entry["name"])
    return sorted(
        ({"unit_type": t, "role": r, "name": names[(t, r)], "lost": n}
         for (t, r), n in totals.items()), key=lambda d: (-d["lost"], d["unit_type"]))


MAGIC_PATH_COLUMNS = (("F", "Fire"), ("A", "Air"), ("W", "Water"), ("E", "Earth"),
                      ("S", "Astral"), ("D", "Death"), ("N", "Nature"),
                      ("B", "Blood"), ("G", "Glamour"))


def _unit_magic_paths(gamedata_db: Path | None,
                      unit_types: Iterable[int]) -> dict[int, dict[str, int]]:
    """{unit_type: {"Earth": 3, "Glamour": 1}} from the rules database's own `BaseU` path
    columns -- the same table the ledger already reads names and ids from.

    Only the FIXED paths are reported. A unit whose record carries random picks (`rand1`
    /`nbr1` ...) rolls those per individual body, so no single number is true of the type,
    and inventing one would be worse than leaving it out."""
    if gamedata_db is None or not Path(gamedata_db).exists():
        return {}
    wanted = sorted({int(u) for u in unit_types})
    if not wanted:
        return {}
    gd = sqlite3.connect(f"file:{Path(gamedata_db)}?mode=ro", uri=True)
    try:
        if not _has_table(gd, "BaseU"):
            return {}
        columns = ", ".join(letter for letter, _name in MAGIC_PATH_COLUMNS)
        placeholders = ",".join("?" * len(wanted))
        rows = gd.execute(
            f"SELECT id, {columns} FROM BaseU WHERE id IN ({placeholders})", wanted).fetchall()
    finally:
        gd.close()
    out: dict[int, dict[str, int]] = {}
    for row in rows:
        paths: dict[str, int] = {}
        for (_letter, name), raw in zip(MAGIC_PATH_COLUMNS, row[1:], strict=True):
            try:
                level = int(raw)
            except (TypeError, ValueError):
                continue
            if level > 0:
                paths[name] = level
        out[int(row[0])] = paths
    return out


SUMMON_ARRIVAL_LAG = 1
"""Turns between a `cast_ritual` order and the bodies showing in the army census.

Measured on v12-round21/g000, the same way `_recruit_arrivals` measured the recruit lag:
Clockwork Horrors cast on turn 35 -> 15 bodies in the census at turn 36; cast on 39 (x3) ->
+45 at turn 40; Mechanical Men cast on 54 (x3) -> +45 at turn 55; Golem Construction cast on
47 -> 1 Golem at turn 48."""


def summons_ledger(beliefs_db: Path, nation_id: int, gamedata_db: Path | None = None) -> dict:
    """WHAT WE SUMMONED and what is still standing, per summon TYPE.

    Plain English: the magic lane spends gems on rituals, and each ritual drops a batch of
    bodies on the map. This answers the question the user asked -- "what summons do we
    have available?" -- by putting three real numbers side by side for every summoned unit
    type: the turns we cast the ritual that makes it, how many bodies each cast actually
    delivered, and how many are alive right now. The gap between the last two is what the
    war cost us in summons.

    Each row also carries the type's real MAGIC PATHS (`magic_paths`, and `magic_paths_text`
    for the report line), because "we have a Troll King" is worth much less than "we have a
    Troll King, Earth 3, Glamour 1" -- Earth 3 qualifies him for Curse of Stones (spell 815)
    and not for Earthquake or Legions of Steel, which both need Earth 4. Working out which
    spells a path level unlocks is `agent/magic_research_agenda.py`'s job, not this one; the
    ledger surfaces the real numbers a reader (or that module) needs.

    Why this is CLEANER than the general `army_losses` ledger: a recruited body can leave
    the census without dying (a mercenary contract ends and the company walks off), so that
    ledger has to hedge. A summoned body has no contract -- once it exists it belongs to us
    until it dies. So for summons, `produced - alive` really is "presumed dead", not
    "gone for some reason".

    Three honest limits, each reported rather than assumed away:
      * a cast's body count is NOT in the order and is NOT reliably in the rules database
        either (`spells.effects_count` is `1` for Golem Construction but the coded value
        `1013` for Clockwork Horrors and Mechanical Men, which scales with the caster's
        path). So the batch size here is MEASURED from the census jump in the arrival turn
        (`SUMMON_ARRIVAL_LAG` after the cast) and labelled `measured`; when no cast turn
        lines up with a census jump the entry is labelled `unmeasured` and the produced
        total says so;
      * a census rise in a summoned type OUTSIDE any arrival window is not credited to a
        cast -- it is reported as `unattributed_arrivals` (bodies that appeared for some
        other reason, e.g. a stack becoming visible), so it can never inflate "produced";
      * a type this nation both summons and recruits would mix the two; the summon-only
        rows of the census (`source`) are reported in `sources_seen` so that is visible.
    """
    beliefs_db = Path(beliefs_db)
    products = _ritual_summon_products(gamedata_db)
    con = sqlite3.connect(f"file:{beliefs_db}?mode=ro", uri=True)
    try:
        has_census = _has_table(con, "belief_army_composition")
        census: dict[int, dict[int, dict]] = {}
        if has_census:
            for turn, unit_type, role, source, name, count in con.execute(
                "SELECT turn, unit_type, role, source, name, count FROM belief_army_composition "
                "WHERE nation = ? ORDER BY turn", (nation_id,)
            ):
                cell = census.setdefault(int(turn), {}).setdefault(int(unit_type), {
                    "name": name or "", "role": role or "", "count": 0, "sources": set()})
                cell["count"] += int(count or 0)
                cell["sources"].add(source or "")
                if not cell["name"]:
                    cell["name"] = name or ""
        casts: dict[int, list[int]] = {}   # spell_id -> cast turns
        if _has_table(con, "order_audit"):
            for turn, args_json in con.execute(
                "SELECT turn, args FROM order_audit WHERE method = 'cast_ritual' AND applied = 1"
            ):
                try:
                    spell_id = int(json.loads(args_json or "{}")["spell_id"])
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
                casts.setdefault(spell_id, []).append(int(turn))
    finally:
        con.close()

    if not products:
        return {"by_type": [], "summon_types": 0, "total_produced": 0, "total_alive": 0,
                "total_presumed_dead": 0, "rules_db_available": gamedata_db is not None,
                "arrival_lag_turns": SUMMON_ARRIVAL_LAG,
                "reason": "no ritual summon rows -- pass gamedata_db with a `spells`/"
                          "`effects_spells` schema"}
    if not census:
        return {"by_type": [], "summon_types": 0, "total_produced": 0, "total_alive": 0,
                "total_presumed_dead": 0, "rules_db_available": True,
                "arrival_lag_turns": SUMMON_ARRIVAL_LAG,
                "reason": "no belief_army_composition rows for this nation"}

    # unit type -> the casts that can deliver it
    by_unit: dict[int, list[dict]] = {}
    for spell_id, entry in products.items():
        for turn in casts.get(spell_id, []):
            for unit_type in entry["unit_types"]:
                by_unit.setdefault(unit_type, []).append({
                    "spell_id": spell_id, "name": entry["name"], "turn": turn,
                    "effects_count": entry["effects_count"]})

    turns = sorted(census)
    last_turn = turns[-1]
    paths_by_type = _unit_magic_paths(gamedata_db, by_unit)
    rows: list[dict] = []
    for unit_type, cast_rows in sorted(by_unit.items()):
        cast_turns = sorted(r["turn"] for r in cast_rows)
        arrivals: Counter = Counter()
        for t in cast_turns:
            arrivals[t + SUMMON_ARRIVAL_LAG] += 1
        name, role, sources = "", "", set()
        produced = 0
        unattributed = 0
        drops = 0
        batches: list[dict] = []
        previous = 0
        for turn in turns:
            cell = census[turn].get(unit_type)
            count = cell["count"] if cell else 0
            if cell:
                name = name or cell["name"]
                role = role or cell["role"]
                sources |= cell["sources"]
            delta = count - previous
            previous = count
            if delta > 0 and turn in arrivals:
                produced += delta
                casts_here = arrivals[turn]
                batches.append({
                    "arrival_turn": turn, "cast_turn": turn - SUMMON_ARRIVAL_LAG,
                    "casts": casts_here, "bodies": delta,
                    "per_cast": round(delta / casts_here, 2)})
            elif delta > 0:
                unattributed += delta
            elif delta < 0:
                drops += -delta
        alive = census[last_turn].get(unit_type, {"count": 0})["count"]
        measured_casts = sum(b["casts"] for b in batches)
        per_cast = [b["per_cast"] for b in batches]
        spell_names = sorted({r["name"] for r in cast_rows})
        magic_paths = paths_by_type.get(unit_type, {})
        rows.append({
            "unit_type": unit_type,
            "name": name or f"unit {unit_type}",
            "role": role or "unknown",
            "magic_paths": magic_paths,
            "magic_paths_text": ", ".join(f"{p} {lvl}" for p, lvl in magic_paths.items()),
            "sources_seen": sorted(s for s in sources if s),
            "spells": spell_names,
            "spell_ids": sorted({r["spell_id"] for r in cast_rows}),
            "casts": len(cast_turns),
            "cast_turns": cast_turns,
            "casts_measured": measured_casts,
            "casts_unmeasured": len(cast_turns) - measured_casts,
            "batch_basis": ("measured" if measured_casts == len(cast_turns)
                            else "partly measured" if measured_casts else "unmeasured"),
            "measured_batches": batches,
            "batch_per_cast_min": min(per_cast) if per_cast else None,
            "batch_per_cast_max": max(per_cast) if per_cast else None,
            "batch_per_cast_mean": (round(sum(per_cast) / len(per_cast), 2)
                                    if per_cast else None),
            "rules_effects_count": sorted({r["effects_count"] for r in cast_rows
                                           if r["effects_count"] is not None}),
            "produced_measured": produced,
            "alive": alive,
            "alive_turn": last_turn,
            "presumed_dead": max(produced - alive, 0),
            "unexplained_surplus": max(alive - produced, 0),
            "unattributed_arrivals": unattributed,
            "census_drops": drops,
        })
    rows.sort(key=lambda r: (-r["alive"], -r["produced_measured"], r["unit_type"]))
    cast_but_never_seen = sorted(
        {products[sid]["name"] for sid in casts
         if sid in products and not any(
             any(census[t].get(u) for t in turns) for u in products[sid]["unit_types"])})
    return {
        "by_type": rows,
        "summon_types": len(rows),
        "total_casts": sum(r["casts"] for r in rows),
        "total_produced": sum(r["produced_measured"] for r in rows),
        "total_alive": sum(r["alive"] for r in rows),
        "total_presumed_dead": sum(r["presumed_dead"] for r in rows),
        "alive_turn": last_turn,
        "arrival_lag_turns": SUMMON_ARRIVAL_LAG,
        "rules_db_available": True,
        "fully_measured": all(r["batch_basis"] == "measured" for r in rows),
        "cast_but_never_seen": cast_but_never_seen,
        "reason": None,
    }


def summons_lines(ledger: dict) -> list[str]:
    """The ledger as the one-line-per-type sentences a person reads in a status card --
    "Clockwork Horror (982): 7 casts, turns 35-44, ~15/cast (measured), 109 produced,
    109 alive, 0 presumed dead", and, for a type with real magic paths,
    "Troll King (519): Earth 3, Glamour 1 -- 1 cast, turn 59, ...". A type with no fixed
    paths (the mindless constructs) simply carries no path clause."""
    lines: list[str] = []
    for r in ledger.get("by_type", []):
        turns = r["cast_turns"]
        span = (f"turn {turns[0]}" if len(set(turns)) == 1
                else f"turns {turns[0]}-{turns[-1]}")
        batch = (f"~{r['batch_per_cast_mean']}/cast ({r['batch_basis']})"
                 if r["batch_per_cast_mean"] is not None else "batch size unmeasured")
        paths = f"{r['magic_paths_text']} -- " if r.get("magic_paths_text") else ""
        line = (f"{r['name']} ({r['unit_type']}): {paths}{r['casts']} cast"
                f"{'' if r['casts'] == 1 else 's'}, {span}, {batch}, "
                f"{r['produced_measured']} produced, {r['alive']} alive, "
                f"{r['presumed_dead']} presumed dead")
        extra = []
        if r["unattributed_arrivals"]:
            extra.append(f"{r['unattributed_arrivals']} unattributed arrivals")
        if r["unexplained_surplus"]:
            extra.append(f"{r['unexplained_surplus']} alive beyond measured production")
        if extra:
            line += " [" + "; ".join(extra) + "]"
        lines.append(line)
    if not lines:
        lines.append(ledger.get("reason") or "no summons cast this game")
    return lines


def army_strength(beliefs_db: Path, nation_id: int, gamedata_db: Path | None = None) -> dict:
    """WHAT WE STILL HAVE, priced -- the standing army at the last census turn scored with
    the composite troop-strength number this repo already owns.

    Plain English: a headcount says 300 bodies; it does not say whether those are militia
    or Black Knights. `agent/recruit_mix.army_value` already prices an army the way the
    user asked for on 2026-09-05 -- gold plus resources plus recruit points plus gems, each
    weighted into one gold-equivalent (`COST_WEIGHTS`) -- and `agent/tactics/pricing`
    supplies the real per-type gold from the game's own database. This just points that
    scorer at the census instead of at a recruitment plan, and splits the answer by role so
    the leadership corps is visible next to the soldiers."""
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    try:
        census = _army_census(con, nation_id)
    finally:
        con.close()
    if not census:
        return {"turn": None, "by_role": {}, "total_units": 0, "total_composite": None,
                "total_gold": None, "priced": False,
                "basis": "no belief_army_composition rows for this nation"}
    turn = max(census)
    roster = census[turn]
    by_role: dict[str, dict] = {}
    for (unit_type, role), cell in roster.items():
        slot = by_role.setdefault(role, {"units": 0, "types": {}})
        slot["units"] += cell["count"]
        slot["types"][unit_type] = slot["types"].get(unit_type, 0) + cell["count"]
    if gamedata_db is None:
        for slot in by_role.values():
            slot.pop("types")
            slot["composite"] = None
            slot["gold"] = None
        return {"turn": turn, "by_role": by_role,
                "total_units": sum(s["units"] for s in by_role.values()),
                "total_composite": None, "total_gold": None, "priced": False,
                "basis": "headcount only: pass --gamedata to price the army"}
    from dominions.agent.recruit_mix import COST_WEIGHTS, army_value, unit_costs

    costs = unit_costs(str(gamedata_db))
    for slot in by_role.values():
        types = slot.pop("types")
        slot["composite"] = round(army_value(types, costs), 1)
        slot["gold"] = round(sum(n * costs.get(t, {}).get("gold", 0.0) for t, n in types.items()), 1)
    top = sorted(
        ({"unit_type": t, "role": r, "name": cell["name"], "count": cell["count"],
          "composite": round(cell["count"] * army_value({t: 1}, costs), 1)}
         for (t, r), cell in roster.items()), key=lambda d: -d["composite"])[:10]
    return {
        "turn": turn,
        "by_role": by_role,
        "total_units": sum(s["units"] for s in by_role.values()),
        "total_composite": round(sum(s["composite"] for s in by_role.values()), 1),
        "total_gold": round(sum(s["gold"] for s in by_role.values()), 1),
        "priced": True,
        "weights": dict(COST_WEIGHTS),
        "top_types_by_value": top,
        "basis": "belief_army_composition x recruit_mix.army_value (gold+resources+rp+gems)",
    }


def diplomatic_value(beliefs_db: Path, nation_id: int, gamedata_db: Path | None = None) -> dict:
    """WHO IS TURNING AGAINST US -- the Ally-to-Enemy score per nation at the last turn scored,
    with every factor that produced it and every factor that was not available.

    Plain English. `agent/beliefs/diplo_value.py` combines eleven real belief readings into one
    number per other nation, from -1.0 (enemy) through 0.0 (neutral, where every nation starts)
    to +1.0 (ally). This reads that table back: the standing of each nation now, how far each
    has moved since the first turn it was scored, and the individual factors, so the number is
    never a black box. Two factors a reader will look for are ALWAYS absent and say so in
    `unavailable`: another nation's army (we hold no unit census but our own) and another
    nation's treasury (private information in Dominions).

    A game played by a coordinate that does not carry `DiplomaticValue` has no table, and this
    reports that rather than an empty verdict."""
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _has_table(con, "belief_diplo_value"):
            return {"scored": False, "nations": [],
                    "basis": "no belief_diplo_value table: this game was played by a coordinate "
                             "that does not carry the DiplomaticValue tracker"}
        rows = [dict(r) for r in con.execute(
            "SELECT turn, nation, score, band, weight_used, factors, available, unavailable "
            "FROM belief_diplo_value ORDER BY turn")]
    finally:
        con.close()
    if not rows:
        return {"scored": False, "nations": [],
                "basis": "belief_diplo_value exists but holds no rows"}
    last_turn = max(r["turn"] for r in rows)
    first: dict[int, dict] = {}
    for r in rows:
        first.setdefault(int(r["nation"]), r)
    names = _nation_names(gamedata_db, {int(r["nation"]) for r in rows})
    nations = []
    for r in rows:
        if r["turn"] != last_turn:
            continue
        nation = int(r["nation"])
        try:
            factors = json.loads(r["factors"] or "{}")
        except (TypeError, ValueError):
            factors = {}
        opening = first[nation]
        nations.append({
            "nation": nation,
            "nation_name": names.get(nation, f"nation {nation}"),
            "score": r["score"],
            "band": r["band"],
            "score_at_first_reading": opening["score"],
            "first_reading_turn": opening["turn"],
            "moved": round(r["score"] - opening["score"], 4),
            "weight_used": r["weight_used"],
            "factors": factors,
            # The factors actually pushing toward ENEMY, worst first -- the sentence a
            # reader wants ("Eriu, because they hold our border and they are winning").
            "top_hostile_factors": [
                {"factor": k, "value": v["value"], "basis": v["basis"]}
                for k, v in sorted(factors.items(), key=lambda kv: kv[1]["value"] * kv[1]["weight"])
                if v["value"] < 0][:3],
            "available": (r["available"] or "").split(",") if r["available"] else [],
            "unavailable": (r["unavailable"] or "").split(",") if r["unavailable"] else [],
        })
    nations.sort(key=lambda n: n["score"])
    return {
        "scored": True,
        "turn": last_turn,
        "nations": nations,
        "most_hostile": nations[0]["nation_name"] if nations else None,
        "most_hostile_score": nations[0]["score"] if nations else None,
        "bands": dict(sorted(Counter(n["band"] for n in nations).items())),
        "basis": "belief_diplo_value (agent/beliefs/diplo_value.py); the WEIGHTS behind the "
                 "combination are a first cut -- arena/diplo_value_validate.py replays finished "
                 "games and checks the ranking against real war outbreaks",
    }


def ascension_trend(beliefs_db: Path, nation_id: int) -> list[dict]:
    """Our throne points/thrones held vs the best-placed rival, at every turn recorded --
    the actual win-condition race, which province count alone does not show (a province
    lead can still lose the ascension race, and vice versa)."""
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _has_table(con, "belief_ascension"):
            return []
        rows = con.execute(
            "SELECT turn, nation, points_held, thrones_held FROM belief_ascension ORDER BY turn"
        ).fetchall()
    finally:
        con.close()
    by_turn: dict[int, list[dict]] = {}
    for r in rows:
        by_turn.setdefault(r["turn"], []).append(dict(r))
    out = []
    for turn, nations in sorted(by_turn.items()):
        ours = next((n for n in nations if n["nation"] == nation_id), None)
        best_rival = max(
            (n for n in nations if n["nation"] != nation_id),
            key=lambda n: n["points_held"], default=None,
        )
        out.append({
            "turn": turn,
            "our_points": ours["points_held"] if ours else 0,
            "best_rival_points": best_rival["points_held"] if best_rival else 0,
            "best_rival_nation": best_rival["nation"] if best_rival else None,
        })
    return out


def dominion_war_pressure(beliefs_db: Path, nation_id: int,
                          gamedata_db: Path | None = None) -> dict:
    """DOES GOING TO WAR COST US CANDLES? -- the candle clock split by war turns and peace turns.

    Plain English. A nation in Dominions is eliminated the moment it holds no dominion
    anywhere, with no battle and no province lost: *"if a pretender has no friendly dominion
    on the map, he or she is eliminated from the game ... the Tinkerbell Effect"* (manual
    p.87), and the turn sequence lists it plainly at step 56, *"Players without any provinces
    or dominion are eliminated"*. The manual is equally plain that marching does not help:
    *"conquering provinces does not expand your dominion"* (p.82) -- dominion radiates only
    from the pretender, the capital, temples, the prophet and claimed thrones (p.83). So a
    war is spent entirely out of the military purse and returns nothing to the candle clock,
    while the gold it consumes is the same gold a 600-gold temple needs.

    That makes the split below the honest question to ask of a finished game, and it was
    asked by hand for the first time on `dominions_ulm_ma.199` (eliminated at engine turn
    141): our candles fell 8.9 a turn over the six peace turns recorded and 17.1 a turn over
    the fourteen war turns that followed, while the rival we fought climbed 14.7 then 24.5.
    This function measures that, so it is a tracked number in every game instead of one
    evening's hand-read.

    IT MEASURES, IT DOES NOT ATTRIBUTE. A war turn and a steeper decline sharing a window is
    a correlation; the same turns can carry an army's upkeep, a razed temple and a rival's
    new throne. `pre_war_decline_per_turn` is reported beside the war figure precisely so a
    collapse that was already under way before the first shot is visible as such.

    A WAR TURN IS A TURN WITH A WAR ON RECORD, NOT A TURN WITH A BATTLE IN IT. This used to
    count only `belief_war_status` rows whose `status` was `fighting`, and that was the wrong
    reading of that column: `status` answers "was there combat between this pair on the last
    played turn" -- a per-turn pulse -- while the war itself is the ROW, which stands for as
    long as the war does (see `agent/beliefs/war_status.py`). Measured across the 40 recorded
    games of v12 rounds 24-33: a `fighting` run has a median length of 1 turn while a pair's
    row-span has a median of 38, and the same pair resumed `fighting` after a gap 595 times
    with no peace ever recorded in between. Splitting on the pulse therefore filed most real
    war turns under PEACE and flattered the peace figure this function exists to compare
    against. Any `involves_us` row now counts, at any status; where the table is absent or
    empty the `war_timeline` events are used instead, so a game played before that tracker
    was wired still splits.
    """
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _has_table(con, "belief_dominion"):
            return {"nation": int(nation_id), "turns": 0, "basis": "no belief_dominion table"}
        candles = con.execute(
            "SELECT turn, nation, candles_total FROM belief_dominion ORDER BY turn"
        ).fetchall()
        war_rows = con.execute(
            "SELECT turn, nation_b, nation_a, status FROM belief_war_status WHERE involves_us=1"
        ).fetchall() if _has_table(con, "belief_war_status") else []
        projections = con.execute(
            "SELECT turn, linear_turns_to_zero FROM belief_dominion_projection "
            "WHERE nation=? ORDER BY turn", (nation_id,),
        ).fetchall() if _has_table(con, "belief_dominion_projection") else []
    finally:
        con.close()

    ours = {r["turn"]: r["candles_total"] for r in candles if r["nation"] == nation_id}
    if len(ours) < 2:
        return {"nation": int(nation_id), "turns": len(ours),
                "basis": "fewer than two turns of our own candles recorded"}
    rivals: dict[int, dict[int, int]] = {}
    for r in candles:
        if r["nation"] != nation_id:
            rivals.setdefault(int(r["nation"]), {})[r["turn"]] = r["candles_total"]

    war_turns = {int(r["turn"]) for r in war_rows}
    opponents = {int(r["nation_b"]) if int(r["nation_a"]) == int(nation_id) else int(r["nation_a"])
                 for r in war_rows}
    basis = "belief_war_status rows with involves_us=1, at any status (the row IS the war)"
    if not war_turns:
        timeline = war_timeline(beliefs_db, nation_id, gamedata_db)
        war_turns = {int(e["turn"]) for e in timeline.get("events", [])}
        opponents = {int(e["nation"]) for e in timeline.get("events", [])}
        basis = "war_timeline events (belief_war_status absent or empty)"

    first_war_turn = min(war_turns) if war_turns else None
    at_war, at_peace = [], []
    for before, after in zip(sorted(ours), sorted(ours)[1:]):
        if after != before + 1:
            continue                    # a gap in observation is not a turn's decline
        delta = ours[after] - ours[before]
        (at_war if after in war_turns else at_peace).append(delta)

    def _mean(series):
        return round(sum(series) / len(series), 2) if series else None

    # The chief rival's own clock over the same split: dominion is zero-sum per province
    # ("Only one nation can have dominion in a single province at a given time", p.83), so a
    # rival climbing while we fall is the shape the manual predicts, not a coincidence.
    rival_id = max(rivals, key=lambda n: max(rivals[n].values(), default=0)) if rivals else None
    rival_war, rival_peace = [], []
    if rival_id is not None:
        series = rivals[rival_id]
        for before, after in zip(sorted(series), sorted(series)[1:]):
            if after != before + 1:
                continue
            (rival_war if after in war_turns else rival_peace).append(series[after] - series[before])

    from dominions.agent.beliefs.dominion import DOMINION_DEATH_HORIZON
    alarm_turns = [int(r["turn"]) for r in projections
                   if type(r["linear_turns_to_zero"]) in (int, float)
                   and r["linear_turns_to_zero"] <= DOMINION_DEATH_HORIZON]
    first_alarm_turn = min(alarm_turns) if alarm_turns else None
    last_turn = max(ours)
    names = _nation_names(gamedata_db, opponents | ({rival_id} if rival_id is not None else set()))

    return {
        "nation": int(nation_id),
        "turns": len(ours),
        "basis": basis,
        "war_turns": len(at_war),
        "peace_turns": len(at_peace),
        "first_war_turn": first_war_turn,
        "opponents": sorted(opponents),
        "opponent_names": [names.get(n, f"nation {n}") for n in sorted(opponents)],
        "war_decline_per_turn": _mean(at_war),
        "peace_decline_per_turn": _mean(at_peace),
        # The same peace figure restricted to the turns BEFORE the first war turn: the one
        # number that separates "the war made it worse" from "it was already falling".
        "pre_war_decline_per_turn": _mean(
            [ours[t] - ours[t - 1] for t in sorted(ours)
             if t - 1 in ours and (first_war_turn is None or t < first_war_turn)]),
        "decline_ratio_war_over_peace": (
            round(_mean(at_war) / _mean(at_peace), 2)
            if at_war and at_peace and _mean(at_peace) not in (None, 0) else None),
        "chief_rival_nation": rival_id,
        "chief_rival_name": (names.get(rival_id, f"nation {rival_id}")
                             if rival_id is not None else None),
        "chief_rival_war_gain_per_turn": _mean(rival_war),
        "chief_rival_peace_gain_per_turn": _mean(rival_peace),
        "first_candles": ours[min(ours)],
        "final_candles": ours[last_turn],
        "first_collapse_alarm_turn": first_alarm_turn,
        # How many turns of warning the alarm gave before the last turn we recorded. A
        # positive number with a dominion_kill loss mode is warning that was not acted on.
        "alarm_warning_turns": (last_turn - first_alarm_turn) if first_alarm_turn is not None else None,
    }


def loss_mode(beliefs_db: Path, nation_id: int, why: str | None = None) -> dict:
    """How (if) this game ended badly for us: dominion collapse (candles hit 0, the nation's
    religion/spirit died), province elimination (0 provinces held, conquered off the map), a
    rival's throne capture (someone else won ascension while we were never eliminated
    ourselves), or a plain turn-cap truncation (no loss condition at all -- just ran out of
    turns, which is what every V12 game tonight has actually been). Cross-references the
    harness's own `why` string (from results.json / the completion JSON `harness_play.py`
    prints) against real final belief-store numbers, rather than parsing prose alone or
    guessing -- an elimination whose cause isn't confirmed by either final-provinces or
    final-dominion is reported as `eliminated_unknown_cause`, not silently assigned one."""
    con = sqlite3.connect(f"file:{Path(beliefs_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        prov_row = con.execute(
            "SELECT count_est FROM belief_provinces WHERE nation=? ORDER BY turn DESC LIMIT 1",
            (nation_id,),
        ).fetchone() if _has_table(con, "belief_provinces") else None
        dom_row = con.execute(
            "SELECT candles_total FROM belief_dominion WHERE nation=? ORDER BY turn DESC LIMIT 1",
            (nation_id,),
        ).fetchone() if _has_table(con, "belief_dominion") else None
        ascension_row = con.execute(
            "SELECT nation, points_held FROM belief_ascension "
            "WHERE turn=(SELECT MAX(turn) FROM belief_ascension) ORDER BY points_held DESC LIMIT 1"
        ).fetchone() if _has_table(con, "belief_ascension") else None
    finally:
        con.close()

    final_provinces = prov_row["count_est"] if prov_row else None
    final_dominion = dom_row["candles_total"] if dom_row else None
    winner_nation = ascension_row["nation"] if ascension_row else None
    eliminated = bool(why and "eliminated" in why)
    truncated = bool(why and "truncated" in why)

    if eliminated and final_provinces is not None and final_provinces <= 0:
        mode = "province_kill"
    elif eliminated and final_dominion is not None and final_dominion <= 0:
        mode = "dominion_kill"
    elif eliminated:
        mode = "eliminated_unknown_cause"
    elif winner_nation is not None and winner_nation != nation_id and not truncated and why:
        mode = "throne_capture"
    elif truncated:
        mode = "truncated"
    else:
        mode = "unknown"

    return {
        "mode": mode,
        "final_provinces": final_provinces,
        "final_dominion_candles": final_dominion,
        "ascension_winner_nation": winner_nation,
        "harness_why": why,
    }


#: Checkable claims from guides/MA-Ulm-guide.md's T1 priority table and TL;DR, each tied to
#: something this report can actually verify -- NOT the whole guide. A claim absent here
#: (e.g. "expand with Black Knights", "forge Dwarven Hammers") is not audited because this
#: report has no reliable, already-decoded signal for it yet -- silence, not a pass.
CORPUS_CLAIMS = (
    {
        "id": "drain_3",
        "citation": "Take Drain 3 -- Mastersmiths are unaffected, +1 MR to troops in dominion (guide sec 2, TL;DR #2)",
        "check": lambda s: s["pretender_scales"] is not None and s["pretender_scales"].get("magic", 0) <= -3,
        "fix": "Set the pretender's magic scale to -3 (Drain 3) or lower in the coordinate's pretender spec.",
    },
    {
        "id": "productivity_3",
        "citation": "Take Production 3 -- Ulm's +1 cap allows it, +45% resources (guide sec 2, TL;DR #9)",
        "check": lambda s: s["pretender_scales"] is not None and s["pretender_scales"].get("productivity", 0) >= 3,
        "fix": "Set the pretender's productivity scale to 3 or higher.",
    },
    {
        "id": "avoid_misfortune",
        "citation": "Order 1+ / avoid Misfortune, especially paired with Drain (guide sec 2, priority table + TL;DR #10)",
        "check": lambda s: s["pretender_scales"] is not None and s["pretender_scales"].get("order", 0) >= 0,
        "fix": "Raise the pretender's order scale to 0 or higher; never pair Drain with negative order.",
    },
    {
        "id": "forge_of_the_ancients",
        "citation": "Forge of the Ancients cast ASAP at Construction 6 -- Ulm's most impactful global (guide TL;DR #7)",
        "check": lambda s: any(r["spell_id"] == 1095 for r in s["rituals_cast"]),
        "fix": "Check agent/global_rituals.py's valuation for spell 1095 -- confirm Construction 6 is actually "
               "reached and the global-cast gate (active-globals decode, PR #1409) isn't refusing for an "
               "unrelated reason (e.g. no gem reserve, a contested slot).",
    },
    {
        "id": "riches_from_beneath",
        "citation": "Riches from Beneath at Enchantment 6 -- major gold boost (guide sec 7)",
        "check": lambda s: any(r["spell_id"] == 1199 for r in s["rituals_cast"]),
        "fix": "Same global-ritual valuation path as Forge of the Ancients -- confirm Enchantment 6 research "
               "and that the gem cost is actually affordable at the point in the game it becomes available.",
    },
    {
        "id": "iron_angels",
        "citation": "Iron Angels (Contact Iron Angel) are the late-game win condition (guide sec 1 + TL;DR #8)",
        "check": lambda s: any(r["spell_id"] == 455 for r in s["rituals_cast"]),
        "fix": "Known blocker as of tonight: Iron Angel needs a caster with Earth 5 + Astral 2, and the "
               "Earth-5 forging chain is unbuilt (see PR #1407's honest findings). Build that chain, or "
               "confirm the game simply never reached the required research/gem stockpile in time.",
    },
    {
        "id": "spend_resources_every_turn",
        "citation": "Spend all resources every turn -- never leave gold idle (guide sec 3 + TL;DR #9)",
        "check": lambda s: s["economy"].get("spend_healthy") is True,
        "fix": "See the `economy` section's series -- if mean gold is high and rising, check fort siting "
               "(agent/fort_investment.py) and recruit-queue saturation first; those are the two levers "
               "tonight's session found actually move this number.",
    },
)


def pretender_scales(coordinate_dir: Path) -> dict | None:
    """The pretender spec's declared scales for a coordinate -- read from the actual file
    a game was launched with, not re-derived from in-game data (scales are fixed at design
    time, not a belief). Returns None if the coordinate or its pretender spec is missing."""
    coordinate_dir = Path(coordinate_dir)
    harness_path = coordinate_dir / "harness.toml"
    if not harness_path.exists():
        return None
    import tomllib

    harness = tomllib.loads(harness_path.read_text())
    spec_rel = harness.get("pretender", {}).get("spec")
    if not spec_rel:
        return None
    spec_path = coordinate_dir / spec_rel
    if not spec_path.exists():
        return None
    return json.loads(spec_path.read_text()).get("scales")


def corpus_compliance(summary: dict, coordinate_dir: Path | None = None) -> list[dict]:
    """Did this game actually do what the strategy corpus (guides/MA-Ulm-guide.md) says
    MA Ulm should do? Each claim is checked against real data already in `summary` (plus
    the pretender's declared scales, read fresh from `coordinate_dir` if given) -- pass,
    fail with a citation and a concrete next step, or unknown if the input needed to check
    it (e.g. a coordinate directory for scales) was not supplied."""
    s = dict(summary)
    s.setdefault("pretender_scales", pretender_scales(coordinate_dir) if coordinate_dir else None)
    out = []
    for claim in CORPUS_CLAIMS:
        try:
            passed = claim["check"](s)
        except Exception as e:  # noqa: BLE001 -- a claim that can't be evaluated is "unknown", not a crash
            out.append({"id": claim["id"], "citation": claim["citation"], "status": "unknown",
                       "detail": f"could not evaluate: {e!r}", "fix": None})
            continue
        out.append({
            "id": claim["id"], "citation": claim["citation"],
            "status": "pass" if passed else "fail",
            "fix": None if passed else claim["fix"],
        })
    return out


def summarize(game_dir: Path, nation_id: int, nation_file: str = "mid_ulm",
              gamedata_db: Path | None = None, coordinate_dir: Path | None = None) -> dict:
    """One machine-readable digest for a single finished (or in-progress) game."""
    game_dir = Path(game_dir)
    beliefs_db = game_dir / "beliefs.sqlite3"
    trend = province_trend(game_dir, nation_file)
    province_source = "archive"
    if not trend and beliefs_db.exists():
        # `--mode training` (every game run tonight) writes no teacher_states/review
        # archives at all -- fall back to the belief store's own tracked estimate rather
        # than silently reporting zero provinces for the common case.
        trend = belief_province_trend(beliefs_db)
        province_source = "belief_provinces (estimate; no .trn archive for this run)"
    throughput = attack_throughput(beliefs_db, nation_id) if beliefs_db.exists() else []
    recruits = recruit_provinces(beliefs_db) if beliefs_db.exists() else []
    us_series = [{"turn": r["turn"], "ours": r["owners"].get(str(nation_id), r["owners"].get(nation_id, 0))}
                for r in trend]
    rival_peak: dict[int, int] = {}
    for r in trend:
        for owner, count in r["owners"].items():
            owner = int(owner)
            if owner in (0, nation_id):
                continue
            rival_peak[owner] = max(rival_peak.get(owner, 0), count)
    stance_counts = Counter(t["stance"] for t in throughput)
    multi_front_turns = sum(1 for t in throughput if t["distinct_destinations"] > 1)
    economy = economy_trend(beliefs_db) if beliefs_db.exists() else {}
    mages = mage_trend(beliefs_db) if beliefs_db.exists() else []
    rituals = rituals_cast(beliefs_db, gamedata_db) if beliefs_db.exists() else []
    forts = fort_activity(beliefs_db) if beliefs_db.exists() else {}
    unrest = unrest_patrol_summary(beliefs_db) if beliefs_db.exists() else {}
    troops = troop_strength_trend(beliefs_db) if beliefs_db.exists() else []
    losses = army_losses(beliefs_db, nation_id, gamedata_db) if beliefs_db.exists() else {}
    strength = army_strength(beliefs_db, nation_id, gamedata_db) if beliefs_db.exists() else {}
    summons = summons_ledger(beliefs_db, nation_id, gamedata_db) if beliefs_db.exists() else {}
    combat_casting = combat_casting_summary(beliefs_db) if beliefs_db.exists() else {}
    battle_spells = (battle_spell_readiness(beliefs_db, nation_id, gamedata_db)
                     if beliefs_db.exists() else {})
    upkeep = (upkeep_burden(beliefs_db, nation_id, gamedata_db)
              if beliefs_db.exists() else {})
    attrition = attrition_exchange(beliefs_db) if beliefs_db.exists() else {}
    sieges = siege_conduct(beliefs_db) if beliefs_db.exists() else {}
    mage_commit = mage_commitment(beliefs_db, nation_id) if beliefs_db.exists() else {}
    turn12 = (turn12_expansion(beliefs_db, nation_id, province_records(game_dir, nation_file))
              if beliefs_db.exists() else {})
    wars = war_timeline(beliefs_db, nation_id, gamedata_db) if beliefs_db.exists() else {}
    globals_up = (global_enchantments(beliefs_db, nation_id, gamedata_db)
                  if beliefs_db.exists() else {})
    pacts = pact_cost(beliefs_db, nation_id, gamedata_db) if beliefs_db.exists() else {}
    gems_idle = gem_idle_surplus(beliefs_db) if beliefs_db.exists() else {}
    gem_chain = (gem_combat_chain(beliefs_db, nation_id, gamedata_db)
                 if beliefs_db.exists() else {})
    scrying = scry_discipline(beliefs_db) if beliefs_db.exists() else {}
    globals_reach = (global_reachability(beliefs_db, gamedata_db)
                     if beliefs_db.exists() else {})
    ascension = ascension_trend(beliefs_db, nation_id) if beliefs_db.exists() else []
    diplomacy = (diplomatic_value(beliefs_db, nation_id, gamedata_db)
                 if beliefs_db.exists() else {})
    dominion_war = (dominion_war_pressure(beliefs_db, nation_id, gamedata_db)
                    if beliefs_db.exists() else {})
    summary_json = game_dir / "summary.json"
    why = None
    if summary_json.exists():
        try:
            why = json.loads(summary_json.read_text()).get("why")
        except (json.JSONDecodeError, OSError):
            why = None
    loss = loss_mode(beliefs_db, nation_id, why) if beliefs_db.exists() else {
        "mode": "unknown", "final_provinces": None, "final_dominion_candles": None,
        "ascension_winner_nation": None, "harness_why": why,
    }
    partial = {
        "economy": economy, "mage_series": mages, "rituals_cast": rituals,
    }
    compliance = corpus_compliance(partial, coordinate_dir)
    return {
        "game_dir": str(game_dir),
        "loss_mode": loss,
        "corpus_compliance": compliance,
        "corpus_compliance_failed": [c["id"] for c in compliance if c["status"] == "fail"],
        "province_source": province_source,
        "our_province_series": us_series,
        "our_peak_provinces": max((r["ours"] for r in us_series), default=0),
        "our_final_provinces": us_series[-1]["ours"] if us_series else None,
        "rival_peak_provinces": rival_peak,
        "recruit_provinces": recruits,
        "recruit_province_count": len(recruits),
        "military_stance_counts": dict(stance_counts),
        "multi_front_turns": multi_front_turns,
        "turns_recorded": len(throughput),
        "economy": economy,
        "mage_series": mages,
        "final_mage_count": mages[-1]["mages"] if mages else None,
        "rituals_cast": rituals,
        "forts": forts,
        "unrest_patrol": unrest,
        "troop_strength_series": troops,
        "peak_stack_gold": max((r["largest_stack_gold"] or 0 for r in troops), default=0),
        "army_losses": losses,
        "total_units_lost": losses.get("total_lost"),
        "leaders_lost": losses.get("leaders_lost"),
        "army_strength": strength,
        "summons_ledger": summons,
        "summons_lines": summons_lines(summons),
        "summons_alive": summons.get("total_alive"),
        "summons_produced": summons.get("total_produced"),
        "summons_presumed_dead": summons.get("total_presumed_dead"),
        "current_army_composite": strength.get("total_composite"),
        "current_army_units": strength.get("total_units"),
        "combat_casting": combat_casting,
        "battle_spell_readiness": battle_spells,
        "battle_spells_armed_never_scripted": battle_spells.get("armed_never_scripted"),
        "upkeep_burden": upkeep,
        "peak_upkeep_income_ratio": upkeep.get("peak_ratio"),
        "first_insolvent_turn": upkeep.get("first_insolvent_turn"),
        "attrition_exchange": attrition,
        "siege_conduct": sieges,
        "siege_storms_ordered": sieges.get("storm_orders"),
        "mage_commitment": mage_commit,
        "turn12_expansion": turn12,
        "war_timeline": wars,
        "global_enchantments": globals_up,
        "globals_active_final_turn": globals_up.get("active_now_count"),
        "pact_cost": pacts,
        "pact_forgone_value_gold": pacts.get("forgone_value_gold"),
        "gem_idle_surplus": gems_idle,
        "gems_never_spent_paths": gems_idle.get("never_spent_paths"),
        "gems_final_total": gems_idle.get("final_total"),
        "gem_combat_chain": gem_chain,
        "gem_forge_break_stage": (gem_chain.get("forging") or {}).get("break_stage"),
        "gem_summon_break_stage": (gem_chain.get("summoning") or {}).get("break_stage"),
        "gem_combat_item_share": (gem_chain.get("forging") or {}).get("combat_share"),
        "scry_discipline": scrying,
        "global_reachability": globals_reach,
        "globals_reachable_never_cast": globals_reach.get("reachable_never_cast") or [],
        "globals_cast_count": globals_reach.get("cast_count"),
        "scry_wasted_pearls": scrying.get("wasted_pearls"),
        "scry_max_casts_in_one_turn": scrying.get("max_casts_in_one_turn"),
        "ascension_series": ascension,
        "final_ascension_points": ascension[-1]["our_points"] if ascension else None,
        "final_best_rival_ascension_points": ascension[-1]["best_rival_points"] if ascension else None,
        "diplomatic_value": diplomacy,
        "most_hostile_nation": diplomacy.get("most_hostile"),
        "most_hostile_diplo_score": diplomacy.get("most_hostile_score"),
        "dominion_war_pressure": dominion_war,
        "dominion_war_decline_per_turn": dominion_war.get("war_decline_per_turn"),
        "dominion_pre_war_decline_per_turn": dominion_war.get("pre_war_decline_per_turn"),
        "dominion_alarm_warning_turns": dominion_war.get("alarm_warning_turns"),
    }


def compare(game_dirs: list[Path], nation_id: int, nation_file: str = "mid_ulm",
            gamedata_db: Path | None = None, coordinate_dir: Path | None = None) -> dict:
    """Aggregate `summarize` across a batch -- the before/after view an autoresearch round
    actually wants, instead of one game read by hand at a time."""
    per_game = [summarize(g, nation_id, nation_file, gamedata_db, coordinate_dir) for g in game_dirs]

    def _mean(key, default=0):
        vals = [g[key] for g in per_game if g.get(key) is not None]
        return round(sum(vals) / len(vals), 2) if vals else default

    loss_mode_counts = Counter(g["loss_mode"]["mode"] for g in per_game)
    return {
        "games": len(per_game),
        "loss_mode_counts": dict(loss_mode_counts),
        "mean_peak_provinces": _mean("our_peak_provinces"),
        "mean_recruit_provinces": _mean("recruit_province_count"),
        "mean_multi_front_turns": _mean("multi_front_turns"),
        "mean_final_mage_count": _mean("final_mage_count", None),
        "mean_final_ascension_points": _mean("final_ascension_points", None),
        "mean_total_units_lost": _mean("total_units_lost", None),
        "mean_leaders_lost": _mean("leaders_lost", None),
        "mean_current_army_composite": _mean("current_army_composite", None),
        "total_losses_by_type": _losses_across_games(per_game),
        "mean_summons_alive": _mean("summons_alive", None),
        "mean_summons_produced": _mean("summons_produced", None),
        "mean_summons_presumed_dead": _mean("summons_presumed_dead", None),
        "games_spend_healthy": sum(1 for g in per_game if g.get("economy", {}).get("spend_healthy")),
        "total_fort_builds": sum(g.get("forts", {}).get("total_builds", 0) for g in per_game),
        "total_siege_maintain_turns": sum(
            g.get("siege_conduct", {}).get("maintain_turns", 0) for g in per_game),
        "total_siege_storms": sum(
            g.get("siege_conduct", {}).get("storm_orders", 0) for g in per_game),
        "total_breached_but_not_stormed_turns": sum(
            g.get("siege_conduct", {}).get("breached_but_not_stormed_turns", 0) for g in per_game),
        "max_fort_parallel_any_game": max((g.get("forts", {}).get("max_parallel", 0) for g in per_game), default=0),
        "corpus_claims_failed_any_game": sorted({
            cid for g in per_game for cid in g.get("corpus_compliance_failed", [])
        }),
        "per_game": per_game,
    }


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("game_dirs", nargs="+", type=Path)
    p.add_argument("--nation-id", type=int, default=60)
    p.add_argument("--nation-file", default="mid_ulm")
    p.add_argument("--gamedata", type=Path, default=None,
                    help="gamedata.sqlite3, for real spell names in rituals_cast (falls back to bare ids if omitted)")
    p.add_argument("--coordinate-dir", type=Path, default=None,
                    help="the dot coordinate directory the games were launched from, for the "
                    "pretender-scale corpus-compliance checks (drain_3, productivity_3, avoid_misfortune)")
    args = p.parse_args(argv)
    out = compare(args.game_dirs, args.nation_id, args.nation_file, args.gamedata, args.coordinate_dir)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
