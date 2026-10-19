"""TACTIC ROBUSTNESS for the Troll King's Court combat envelope.

Plain English: `court_envelope.py`'s 1,792-fight study answered "does the Court beat this
garrison?" using ONE fixed tactic in every single fight -- default placement (x=0, y=0),
line formation, attack-closest-enemy for every squad, "stay behind troops" for the King.
That was flagged as a real, undisclosed methodology gap (dominions AGENT-BOARD id
1426af5d, self-filed after the user's review): the published p_win numbers describe the
Court under one specific playbook, not its ceiling or a representative tactical spread.

This module re-runs the SAME native battle primitive (`arena/battle_arena.fight`, the
engine hosts every battle -- nothing here is simulated) over a subset of the original
study chosen to matter for the go/no-go: the two rungs that failed or nearly failed the
p_win>=0.70 threshold (`indep_q90`, `indep_q95`, `nat_scale_knights`) plus one comfortable
rung as a control (`indep_q75`), for the attacker variant that produced the one failing
cell (`court_x1`) and the costed fix that was recommended for it (`court_x1_ulm15`). It
varies ONLY the tactic: squad formation and target-priority. Everything else -- the Court's
composition, the defender ladder, the pricing, the casualty convention -- is unchanged from
`court_envelope.py`, which this module imports rather than re-declaring.

WHAT THIS DOES NOT COVER (stated plainly, not swept under):
  * the leader's own order ("stay behind troops") is held fixed across every tactic --
    varying it is a separate, larger study;
  * placement (x/y) is held at the map default for every tactic -- flanking/kiting is not
    tested;
  * this is 4 of the original 7 defender rungs and 2 of the original 4 attacker variants,
    not a full re-run of the 28-cell matrix.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

from dominions.arena import court_envelope as ce


#: Formation and target-priority tactic variants (both from `formats.decode_2h`'s decoded
#: vocabulary; a value not in that table is refused by `DominionsEnv.script_squad` rather
#: than silently written as a code the engine ignores). The leader's own order and every
#: squad's placement are left at the arena's own default (x=0, y=0) in every row here.
@dataclass(frozen=True)
class Tactic:
    name: str
    formation: str = "line"
    order: str = "attack"
    target: str = "closest enemy"
    note: str = ""


TACTICS: tuple[Tactic, ...] = (
    Tactic("baseline_line_closest", "line", "attack", "closest enemy",
           "court_envelope.py's original, fixed, undisclosed default"),
    Tactic("box_closest", "box", "attack", "closest enemy",
           "tight/deep formation instead of a line -- changes AoE exposure"),
    Tactic("skirmish_closest", "skirmish", "attack", "closest enemy",
           "spread formation instead of a line -- changes AoE exposure the other way"),
    Tactic("line_focus_monsters", "line", "attack", "large enemy monsters",
           "line formation, but the Court's own squads are told to focus the enemy's "
           "biggest units first instead of whatever is nearest"),
)

#: The four rungs closest to the published go/no-go threshold, plus one comfortable
#: control. Names must match `court_envelope.DEFENDERS`.
ROBUSTNESS_DEFENDER_NAMES = ("indep_q75", "indep_q90", "indep_q95", "nat_scale_knights")
#: The baseline Court and the costed reinforcement fix -- the two variants the original
#: go/no-go verdict and its "cheapest fix" recommendation actually rest on.
ROBUSTNESS_ATTACKER_NAMES = ("court_x1", "court_x1_ulm15")

ROBUSTNESS_DEFENDERS: tuple[ce.Defender, ...] = tuple(
    d for d in ce.DEFENDERS if d.name in ROBUSTNESS_DEFENDER_NAMES
)
ROBUSTNESS_ATTACKERS: tuple[ce.Attacker, ...] = tuple(
    a for a in ce.ATTACKERS if a.name in ROBUSTNESS_ATTACKER_NAMES
)
assert len(ROBUSTNESS_DEFENDERS) == len(ROBUSTNESS_DEFENDER_NAMES), "a named rung is missing"
assert len(ROBUSTNESS_ATTACKERS) == len(ROBUSTNESS_ATTACKER_NAMES), "a named variant is missing"


def _row(tactic: str, attacker: str, defender: str, source: str, replicate: int,
         res, seconds: float) -> dict:
    """Same flattening as `court_envelope._row`, plus which tactic produced it."""
    base = ce._row(attacker, defender, source, replicate, res, seconds)
    base["tactic"] = tactic
    return base


def _fight_one(game_dir: str, db: str, binary_install_dir: str, binary_name: str,
                debug_level: int, mix, leader_type: int, formation: str, order: str,
                target: str) -> dict:
    """Top-level, picklable worker: one native battle in its own process."""
    from dominions.arena.battle_arena import FightSpec, fight
    from dominions.gym.env import NativeEngine

    engine = NativeEngine(install_dir=Path(binary_install_dir), binary=binary_name,
                          debug_level=debug_level)
    res = fight(Path(game_dir), Path(db), engine,
                FightSpec(mix=mix, leader_type=leader_type, formation=formation,
                          order=order, target=target))
    return {
        "fought": res.fought, "taken": res.taken, "won": res.won, "error": res.error,
        "our_fought": dict(res.our_fought), "our_died": dict(res.our_died),
        "our_unknown": dict(res.our_unknown), "enemy_fought": dict(res.enemy_fought),
        "enemy_died": dict(res.enemy_died), "enemy_unknown": dict(res.enemy_unknown),
    }


class _ResultShim:
    """Reconstruct the small subset of `DuelResult` `_row` reads, from a worker's dict."""

    def __init__(self, d: dict):
        self.fought, self.taken, self.won, self.error = d["fought"], d["taken"], d["won"], d["error"]
        self.our_fought, self.our_died, self.our_unknown = d["our_fought"], d["our_died"], d["our_unknown"]
        self.enemy_fought, self.enemy_died, self.enemy_unknown = (
            d["enemy_fought"], d["enemy_died"], d["enemy_unknown"])


def run(root: Path, db: Path, binary: Path, *, defenders=ROBUSTNESS_DEFENDERS,
        attackers=ROBUSTNESS_ATTACKERS, tactics=TACTICS, repeats: int = 32,
        sources_per_defender: int = 2, server_port: int = 17700, debug_level: int = 0,
        workers: int = 8) -> dict:
    """Stage each defender rung once (as `court_envelope.run` does), then fight every
    (tactic, attacker, defender) cell over those SAME source games, in parallel -- per
    `AGENTS.md`'s standing parallel-execution instruction, since fights are independent
    once a source game exists."""
    from dominions.arena import game_factory as gf

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    maps = root / "maps"
    maps.mkdir(parents=True, exist_ok=True)
    gf.DOM6_MAPS_DIR = maps

    from dominions.arena.battle_arena import Stack, stage

    for attacker in attackers:
        attacker.validate()
    costs = {a.name: ce.attacker_cost(a, db) for a in attackers}
    menu: dict[int, int] = {}
    for attacker in attackers:
        for tid, n in attacker.mix:
            menu[tid] = max(menu.get(tid, 0), n)

    manifest = {
        "schema": 1,
        "follow_on_of": "arena/court_envelope.py (PR #1389, id:909c5de1); board id 1426af5d",
        "ritual": ce.COURT_RITUAL,
        "court_leader": ce.COURT_LEADER,
        "tactics": [{"name": t.name, "formation": t.formation, "order": t.order,
                     "target": t.target, "note": t.note} for t in tactics],
        "attackers": [{"name": a.name, "mix": [list(p) for p in a.mix],
                       "headcount": a.headcount, "cost": costs[a.name]} for a in attackers],
        "defenders": [{"name": d.name, "units": [list(p) for p in d.units], "note": d.note}
                      for d in defenders],
        "repeats_per_cell": repeats,
        "sources_per_defender": sources_per_defender,
        "engine_sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
        "gamedata_sha256": hashlib.sha256(Path(db).read_bytes()).hexdigest(),
        "seeding": "no engine RNG seed exists; repeats split across independently built "
                   "source games, same convention as court_envelope.py",
        "leader_and_placement_held_fixed": "leader order 'stay behind troops', x=0, y=0 "
                                           "for every tactic row -- not varied here",
    }
    (root / "scenario-inputs.json").write_text(json.dumps(manifest, indent=2))

    # -- stage (serial: source-game creation is not safe to parallelize, NativeEngine's
    #    own docstring) --
    sources: list[tuple] = []  # (defender, source_label, game_dir)
    port = server_port
    for defender in defenders:
        for source_index in range(sources_per_defender):
            label = f"{defender.name}#{source_index}"
            game = stage(
                root / f"src_{defender.name}_{source_index}",
                f"tkr{abs(hash(label)) % 10**6}",
                Stack("court menu", sorted(menu.items()), leader=ce.COURT_LEADER),
                Stack(defender.name, list(defender.units), leader=defender.leader),
                Path(db), engine=Path(binary), source_server_port=port,
            )
            port += 1
            sources.append((defender, label, game))

    # -- fight (parallel across independent staged games) --
    install_dir, binary_name = str(Path(binary).parent), Path(binary).name
    jobs = []
    for defender, label, game in sources:
        for replicate in range(repeats // sources_per_defender):
            for attacker in attackers:
                for tactic in tactics:
                    jobs.append((tactic, attacker, defender, label, replicate, game))

    rows: list[dict] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for tactic, attacker, defender, label, replicate, game in jobs:
            t0 = time.time()
            fut = pool.submit(_fight_one, str(game), str(db), install_dir, binary_name,
                              debug_level, attacker.mix, ce.COURT_LEADER, tactic.formation,
                              tactic.order, tactic.target)
            futures[fut] = (tactic, attacker, defender, label, replicate, t0)
        for fut in concurrent.futures.as_completed(futures):
            tactic, attacker, defender, label, replicate, t0 = futures[fut]
            d = fut.result()
            res = _ResultShim(d)
            rows.append(_row(tactic.name, attacker.name, defender.name, label, replicate,
                             res, time.time() - t0))
            (root / "results.json").write_text(json.dumps(rows, indent=2))

    summary = summarize_by_tactic(rows, costs)
    out = {"manifest": manifest, "summary": summary, "rows": rows}
    (root / "scenario-summary.json").write_text(json.dumps(summary, indent=2))
    return out


def summarize_by_tactic(rows, costs) -> list[dict]:
    """One row per (tactic, attacker, defender) cell -- `court_envelope.summarize`,
    keyed one level deeper."""
    cells: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        cells.setdefault((row["tactic"], row["attacker_variant"], row["defender_variant"]),
                         []).append(row)
    out = []
    for (tactic, attacker, defender), got in sorted(cells.items()):
        one = ce.summarize(got, costs)
        assert len(one) == 1
        cell = one[0]
        cell["tactic"] = tactic
        out.append(cell)
    return out


def compare_to_baseline(summary) -> list[dict]:
    """For each (attacker, defender), how far the non-baseline tactics' p_win moved from
    `baseline_line_closest`, and whether the move crosses the published p_win>=0.70
    go/no-go threshold in either direction."""
    by_key: dict[tuple[str, str], dict[str, dict]] = {}
    for row in summary:
        by_key.setdefault((row["attacker_variant"], row["defender_variant"]), {})[row["tactic"]] = row
    out = []
    for (attacker, defender), by_tactic in sorted(by_key.items()):
        base = by_tactic.get("baseline_line_closest")
        if base is None or base["p_win"] is None:
            continue
        for tactic, row in sorted(by_tactic.items()):
            if tactic == "baseline_line_closest" or row["p_win"] is None:
                continue
            out.append({
                "attacker_variant": attacker,
                "defender_variant": defender,
                "tactic": tactic,
                "baseline_p_win": base["p_win"],
                "tactic_p_win": row["p_win"],
                "delta_p_win": round(row["p_win"] - base["p_win"], 4),
                "baseline_clears_0_70": base["ci95"][0] >= 0.70,
                "tactic_clears_0_70": row["ci95"][0] >= 0.70,
                "verdict_flips": (base["ci95"][0] >= 0.70) != (row["ci95"][0] >= 0.70),
            })
    return out


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", required=True, type=Path, help="PRIVATE output directory")
    p.add_argument("--gamedata", required=True, type=Path)
    p.add_argument("--engine", required=True, type=Path)
    p.add_argument("--repeats", type=int, default=32)
    p.add_argument("--sources", type=int, default=2)
    p.add_argument("--port", type=int, default=17700)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    out = run(args.root, args.gamedata, args.engine, repeats=args.repeats,
              sources_per_defender=args.sources, server_port=args.port, workers=args.workers)
    print(json.dumps(compare_to_baseline(out["summary"]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
