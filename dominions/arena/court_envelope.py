"""COMBAT ENVELOPE for a ritual-summoned force, measured by hosting real battles.

Plain English: somebody casts a ritual, a warband appears, and the planner has to answer
two questions before it marches -- "will it win?" and "if not, what is the cheapest thing
I can add until it does?".  This module answers both the only way we trust: it plants the
warband and an enemy garrison in a throwaway three-province arena, hosts the fight in the
real engine, and reads who died out of the resulting turn file.  Nothing here estimates a
battle; the engine fights it.

The first force it describes is the TROLL KING'S COURT (Conjuration 6, Earth 4, 65 Earth
gems, one mage-turn), whose native output was verified by `astra-studio` on 2026-09-13:
one Troll King (519) plus ten Trolls (518), five War Trolls (1037) and two Troll Moose
Knights (1086, each with an Armored Moose 3552 mount the engine creates itself).  Those
counts are also what the spell chain in `gamedata` says: 1033 -> 25 -> 60 -> 61.

WHAT IS MEASURED AND WHAT IS NOT
  * ATTACKER losses are verified: our own roster survives in our next turn file, so a unit
    that fought and is gone is a real death.  Note that `DuelResult` files those units
    under `our_unknown`, not `our_died` -- a caution meant for the enemy that silently
    reads as "no casualties" for us if it is taken at face value.
  * DEFENDER losses are NOT verified.  A beaten enemy leaves our sight entirely, so the
    engine's turn file cannot separate "killed" from "routed".  Rows therefore report
    `defender_removed` (dead OR routed), never "defender killed".
  * There is no RNG seed flag in the engine (see `game_factory`'s docstring), so repeats
    cannot be replayed.  Independence is bought instead by staging each defender rung from
    SEVERAL independently built source games and splitting the repeats across them; every
    row records which source game it came from.

This module deliberately owns no equip/cast machinery: `agent/magic.py`, the `booster_*`
modules, `ritual_quote*` and `combat_package_pipeline.py` belong to the same-turn
equip+cast lane and are read-only from here.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

#: The Court's ritual, as `gamedata.spells` records it (id 1033).
COURT_RITUAL = {
    "spell_id": 1033,
    "name": "Troll King's Court",
    "school": "Conjuration",
    "research_level": 6,
    "path": "E",
    "path_level": 4,
    "gems": 65,
    "gem_path": "E",
    "mage_turns": 1,
    "chain": [1033, 25, 60, 61],
}
#: The Court's leader; every fight marches under him.
COURT_LEADER = 519
#: The Court's troops, type -> n.  The two Armored Mooses (3552) are mounts the engine
#: creates with the knights; the arena refuses standalone mounts, so they are not listed.
COURT_TROOPS: tuple[tuple[int, int], ...] = ((518, 10), (1037, 5), (1086, 2))
#: A Troll King's leadership (BaseU.leader) -- the hard ceiling on any reinforcement.
COURT_LEADERSHIP = 50

#: Gold-bought reinforcement that can march with the Court: MA Ulm's line infantry.
ULM_INFANTRY = 67

#: Independent garrison composition family used for the defender ladder.  It is the second
#: most frequent modal type-set in this repo's own independent prior
#: (`agent/beliefs/priors/indep_prior_mid_ulm_te_referee_20.json`, 5,012 of 80,475 sightings):
#: {Archer, Heavy Infantry, Militia}.  The prior records type SETS, not ratios, so the split
#: below is a declared assumption, not a measurement.
INDEP_FAMILY = {"militia": 18, "heavy_infantry": 38, "archer": 17}
INDEP_SPLIT = {"militia": 0.5, "heavy_infantry": 0.3, "archer": 0.2}
#: Independent commander that holds the garrison.
INDEP_COMMANDER = 35

#: Garrison sizes at the prior's own quantiles (n = 80,475 god-view sightings).
INDEP_SIZE_QUANTILES = {"q10": 41, "q25": 57, "q50": 84, "q75": 145, "q90": 247, "q95": 344}

#: A NATIONAL-ARMY-SCALE rung: knights and heavy foot behind archers, the shape a defended
#: national province fields rather than a peasant garrison.  It is staged as independents
#: under an independent commander, so it is a national-scale COMPOSITION, not a live
#: national seat -- there is no AI nation deciding for it and no province-defense roll.
NATIONAL_SCALE = {"name": "nat_scale_knights",
                  "units": ((22, 20), (38, 40), (17, 20)),
                  "note": "national-army-scale composition (20 Knights, 40 Heavy Infantry, "
                          "20 Archers) fielded as independents; not a live national seat"}


def indep_mix(total: int) -> list[tuple[int, int]]:
    """Split `total` independents across the declared family, largest share absorbing the rest."""
    if type(total) is not int or total <= 0:
        raise ValueError("positive integer garrison size required")
    out: dict[int, int] = {}
    for key, share in sorted(INDEP_SPLIT.items(), key=lambda kv: -kv[1])[1:]:
        out[INDEP_FAMILY[key]] = max(1, round(total * share))
    lead = max(INDEP_SPLIT, key=INDEP_SPLIT.get)
    out[INDEP_FAMILY[lead]] = total - sum(out.values())
    if out[INDEP_FAMILY[lead]] <= 0:
        raise ValueError("garrison too small for the declared composition family")
    return sorted(out.items())


@dataclass(frozen=True)
class Attacker:
    """One attacker variant: what marches, and what it cost to put it there."""

    name: str
    court_casts: int                       #: how many times the Court ritual was cast
    extra_troops: tuple[tuple[int, int], ...] = ()   #: gold-bought types marching alongside
    note: str = ""

    @property
    def mix(self) -> list[tuple[int, int]]:
        counts: dict[int, int] = {}
        for tid, n in COURT_TROOPS:
            counts[tid] = counts.get(tid, 0) + n * self.court_casts
        for tid, n in self.extra_troops:
            counts[tid] = counts.get(tid, 0) + n
        return sorted(counts.items())

    @property
    def headcount(self) -> int:
        return sum(n for _, n in self.mix)

    def validate(self) -> None:
        if self.court_casts < 1:
            raise ValueError("an attacker variant must contain at least one Court cast")
        if self.headcount > COURT_LEADERSHIP:
            raise ValueError(
                f"{self.name}: {self.headcount} troops exceeds a Troll King's leadership "
                f"of {COURT_LEADERSHIP}"
            )
        if len(self.mix) > 5:
            raise ValueError(f"{self.name}: at most five squad slots are scriptable")


#: The reinforcement ladder.  Two currencies move independently: Earth gems + mage-turns
#: (another Court cast) and gold (national infantry that marches with it).
ATTACKERS: tuple[Attacker, ...] = (
    Attacker("court_x1", 1, note="the Court exactly as the verified native cast produced it"),
    Attacker("court_x1_ulm15", 1, ((ULM_INFANTRY, 15),), "one Court plus fifteen line infantry"),
    Attacker("court_x1_ulm30", 1, ((ULM_INFANTRY, 30),), "one Court plus thirty line infantry"),
    Attacker("court_x2", 2, (), "two Court casts, both warbands under one King"),
)


@dataclass(frozen=True)
class Defender:
    """One defender rung of the difficulty ladder."""

    name: str
    units: tuple[tuple[int, int], ...]
    leader: int = INDEP_COMMANDER
    nation: int | None = None
    province_defense: int | None = None
    note: str = ""


def indep_ladder() -> tuple[Defender, ...]:
    rungs = [
        Defender(
            f"indep_{key}",
            tuple(indep_mix(total)),
            note=(f"independent {{Archer, Heavy Infantry, Militia}} garrison of {total}, "
                  f"the {key} of the repo's independent prior (n=80475)"),
        )
        for key, total in INDEP_SIZE_QUANTILES.items()
    ]
    rungs.append(Defender(NATIONAL_SCALE["name"], NATIONAL_SCALE["units"],
                          note=NATIONAL_SCALE["note"]))
    return tuple(rungs)


DEFENDERS: tuple[Defender, ...] = indep_ladder()


# ---------------------------------------------------------------- pricing ------------------


def gold_prices(db: Path, type_ids, *, commanders=()) -> dict[int, int]:
    """Engine gold price per type, via the lab's own `agent/tactics/pricing` formula."""
    from dominions.agent.tactics import pricing

    con = sqlite3.connect(f"file:{Path(db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        out = {}
        for tid in sorted({int(t) for t in type_ids}):
            row = con.execute("SELECT * FROM BaseU WHERE id=?", (str(tid),)).fetchone()
            if row is None:
                raise ValueError(f"unit type {tid} is not in gamedata")
            out[tid] = pricing.gold_cost(dict(row), tid in set(commanders))
        return out
    finally:
        con.close()


def attacker_cost(attacker: Attacker, db: Path) -> dict:
    """What one attacker variant costs, in the three currencies that actually move."""
    extra = {tid: n for tid, n in attacker.extra_troops}
    prices = gold_prices(db, extra) if extra else {}
    gold = sum(prices[t] * n for t, n in extra.items())
    return {
        "gems": COURT_RITUAL["gems"] * attacker.court_casts,
        "gem_path": COURT_RITUAL["gem_path"],
        "mage_turns": COURT_RITUAL["mage_turns"] * attacker.court_casts,
        "gold": gold,
        "gold_detail": {str(t): {"n": n, "unit_gold": prices[t]} for t, n in extra.items()},
        "headcount": attacker.headcount,
        "basis": "gamedata spell 1033 gem cost; agent/tactics/pricing gold formula",
    }


# ---------------------------------------------------------------- statistics ---------------


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval -- honest at the small n a native battle budget affords."""
    if n <= 0:
        return (0.0, 1.0)
    p = wins / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def _mean_sd(values) -> tuple[float, float]:
    values = list(values)
    if not values:
        return (0.0, 0.0)
    m = sum(values) / len(values)
    if len(values) == 1:
        return (m, 0.0)
    var = sum((v - m) ** 2 for v in values) / (len(values) - 1)
    return (m, math.sqrt(var))


def summarize(rows, costs) -> list[dict]:
    """One machine-readable row per (attacker_variant, defender_variant) cell."""
    cells: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        cells.setdefault((row["attacker_variant"], row["defender_variant"]), []).append(row)
    out = []
    for (attacker, defender), got in sorted(cells.items()):
        usable = [r for r in got if r["fought"] is not None]
        n = len(usable)
        wins = sum(1 for r in usable if r["won"])
        lo, hi = wilson(wins, n)
        a_mean, a_sd = _mean_sd(r["attacker_died"] for r in usable)
        d_mean, d_sd = _mean_sd(r["defender_removed"] for r in usable)
        share_mean, share_sd = _mean_sd(r["attacker_loss_share"] for r in usable)
        cost = costs[attacker]
        out.append({
            "attacker_variant": attacker,
            "defender_variant": defender,
            "n": n,
            "errors": len(got) - n,
            "source_games": sorted({r["source_game"] for r in got}),
            "wins": wins,
            "losses": n - wins,
            "p_win": round(wins / n, 4) if n else None,
            "ci95": [round(lo, 4), round(hi, 4)],
            "attacker_fought_mean": round(_mean_sd(r["attacker_fought"] for r in usable)[0], 2),
            "attacker_loss_mean": round(a_mean, 2),
            "attacker_loss_std": round(a_sd, 2),
            "attacker_loss_share_mean": round(share_mean, 4),
            "attacker_loss_share_std": round(share_sd, 4),
            "defender_fought_mean": round(_mean_sd(r["defender_fought"] for r in usable)[0], 2),
            "defender_removed_mean": round(d_mean, 2),
            "defender_removed_std": round(d_sd, 2),
            "defender_removed_is_dead_or_routed": True,
            "gold_cost": cost["gold"],
            "gem_cost": cost["gems"],
            "gem_path": cost["gem_path"],
            "mage_turns": cost["mage_turns"],
        })
    return out


def cheapest_clearing(summary, defender_variant: str, threshold: float, costs,
                      *, weights=(1.0, 8.0, 40.0)) -> dict | None:
    """The cheapest attacker variant whose LOWER 95% bound clears `threshold`.

    Cheapness is a declared exchange rate, not a measured one: `weights` prices one gold,
    one gem and one mage-turn against each other so the variants can be ordered at all.
    """
    gold_w, gem_w, turn_w = weights
    clearing = [
        row for row in summary
        if row["defender_variant"] == defender_variant and row["n"] and row["ci95"][0] >= threshold
    ]
    if not clearing:
        return None
    def price(row):
        c = costs[row["attacker_variant"]]
        return gold_w * c["gold"] + gem_w * c["gems"] + turn_w * c["mage_turns"]
    best = min(clearing, key=price)
    return {"attacker_variant": best["attacker_variant"], "p_win": best["p_win"],
            "ci95": best["ci95"], "n": best["n"],
            "price_weights": {"gold": gold_w, "gem": gem_w, "mage_turn": turn_w},
            "weighted_price": price(best)}


# ---------------------------------------------------------------- the runner ---------------


def _row(attacker, defender, source, replicate, res, seconds) -> dict:
    """Flatten one `DuelResult` into the machine-readable schema, honestly labelled."""
    attacker_fought = sum(res.our_fought.values())
    # `DuelResult` is conservative for everyone: a unit that fought and is absent from the
    # turn file is "unknown", not dead.  That caution is right for the ENEMY (fog), and
    # wrong for US: there is no fog over our own army, so one of our units that fought and
    # is no longer on our own roster is dead.  Checked against the engine's own debug
    # reconciliation on an indep_q95 fight, 2026-09-14: the seven Trolls, one Moose Knight
    # and one Armored Moose the .trn called "unknown" are exactly the ones
    # `battle_labels.reconcile_persistent_casualties` marks dead from the battle log.
    attacker_died = sum(res.our_died.values()) + sum(res.our_unknown.values())
    defender_fought = sum(res.enemy_fought.values())
    # A beaten enemy leaves our sight: absent is dead-or-routed, never verified dead.
    defender_removed = sum(res.enemy_died.values()) + sum(res.enemy_unknown.values())
    hard_error = res.error if (res.error and not res.fought) else None
    return {
        "attacker_variant": attacker,
        "defender_variant": defender,
        "source_game": source,
        "replicate": replicate,
        "fought": res.fought if hard_error is None else None,
        "taken": res.taken,
        "won": bool(res.won) if res.won is not None else bool(res.taken),
        "won_basis": "inbox battle message" if res.won is not None else "province ownership",
        "attacker_fought": attacker_fought,
        "attacker_died": attacker_died,
        "attacker_loss_share": round(attacker_died / attacker_fought, 4) if attacker_fought else 0.0,
        "attacker_died_by_type": {
            str(k): res.our_died.get(k, 0) + res.our_unknown.get(k, 0)
            for k in set(res.our_died) | set(res.our_unknown)
        },
        "attacker_died_basis": "own-roster absence after the fight; no fog over our own army",
        "defender_fought": defender_fought,
        "defender_removed": defender_removed,
        "defender_survivors_unknown": bool(res.enemy_unknown),
        "error": res.error,
        "hard_error": hard_error,
        "seconds": round(seconds, 2),
    }


def run(root: Path, db: Path, binary: Path, *, attackers=ATTACKERS, defenders=DEFENDERS,
        repeats: int = 12, sources_per_defender: int = 2, server_port: int = 17500,
        debug_level: int = 0) -> dict:
    """Stage every defender rung and host every (attacker, defender) cell natively.

    `root` must be a PRIVATE directory: the game factory wipes and rebuilds each source
    save under it, and every map is written inside it too, so no shared save or map
    catalogue is touched.
    """
    from dominions.arena import game_factory as gf

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    # The arena's `stage` writes its map into the SHARED ~/.dominions6/maps by default; a
    # live game runs out of that same config tree, so point the catalogue at our own root.
    maps = root / "maps"
    maps.mkdir(parents=True, exist_ok=True)
    gf.DOM6_MAPS_DIR = maps

    from dominions.arena.battle_arena import FightSpec, Stack, fight, stage
    from dominions.gym.env import NativeEngine

    for attacker in attackers:
        attacker.validate()
    costs = {a.name: attacker_cost(a, db) for a in attackers}
    menu = {}
    for attacker in attackers:
        for tid, n in attacker.mix:
            menu[tid] = max(menu.get(tid, 0), n)
    engine = NativeEngine(install_dir=Path(binary).parent, binary=Path(binary).name,
                          debug_level=debug_level)
    manifest = {
        "schema": 1,
        "ritual": COURT_RITUAL,
        "court_leader": COURT_LEADER,
        "court_troops": [list(p) for p in COURT_TROOPS],
        "attackers": [{"name": a.name, "court_casts": a.court_casts,
                       "extra_troops": [list(p) for p in a.extra_troops],
                       "mix": [list(p) for p in a.mix], "headcount": a.headcount,
                       "note": a.note, "cost": costs[a.name]} for a in attackers],
        "defenders": [{"name": d.name, "units": [list(p) for p in d.units],
                       "leader": d.leader, "note": d.note} for d in defenders],
        "garrison_menu": {str(k): v for k, v in sorted(menu.items())},
        "repeats_per_cell": repeats,
        "sources_per_defender": sources_per_defender,
        "engine_sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
        "gamedata_sha256": hashlib.sha256(Path(db).read_bytes()).hexdigest(),
        "seeding": "the engine exposes no RNG seed; repeats are split across independently "
                   "built source games and are not replayable",
        "defender_losses": "dead OR routed; a beaten enemy leaves our sight and cannot be "
                           "separated into the two",
        "script": "every variant marches under the Troll King with the arena's default "
                  "line/attack-closest squad script and 'stay behind troops' for the leader",
    }
    (root / "scenario-inputs.json").write_text(json.dumps(manifest, indent=2))

    rows: list[dict] = []
    port = server_port
    for defender in defenders:
        for source_index in range(sources_per_defender):
            source = f"{defender.name}#{source_index}"
            game = stage(
                root / f"src_{defender.name}_{source_index}",
                f"tkc{abs(hash(source)) % 10**6}",
                Stack("court menu", sorted(menu.items()), leader=COURT_LEADER),
                Stack(defender.name, list(defender.units), leader=defender.leader),
                Path(db), engine=Path(binary), source_server_port=port,
            )
            port += 1
            for replicate in range(repeats // sources_per_defender):
                for attacker in attackers:
                    t0 = time.time()
                    res = fight(game, Path(db), engine,
                                FightSpec(mix=attacker.mix, leader_type=COURT_LEADER))
                    rows.append(_row(attacker.name, defender.name, source, replicate,
                                     res, time.time() - t0))
                    (root / "results.json").write_text(json.dumps(rows, indent=2))
    summary = summarize(rows, costs)
    out = {"manifest": manifest, "summary": summary, "rows": rows}
    (root / "scenario-summary.json").write_text(json.dumps(summary, indent=2))
    return out


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", required=True, type=Path, help="PRIVATE output directory")
    p.add_argument("--gamedata", required=True, type=Path)
    p.add_argument("--engine", required=True, type=Path)
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--sources", type=int, default=2)
    p.add_argument("--port", type=int, default=17500)
    p.add_argument("--defender", action="append", default=None,
                   help="restrict to these defender rungs (repeatable)")
    args = p.parse_args(argv)
    defenders = DEFENDERS
    if args.defender:
        wanted = set(args.defender)
        defenders = tuple(d for d in DEFENDERS if d.name in wanted)
        if not defenders:
            raise SystemExit(f"no defender rung matches {sorted(wanted)}")
    out = run(args.root, args.gamedata, args.engine, defenders=defenders,
              repeats=args.repeats, sources_per_defender=args.sources, server_port=args.port)
    print(json.dumps(out["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
