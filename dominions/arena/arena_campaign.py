"""A CAMPAIGN of arena fights: the catalogue of enemy stacks x Ulm's line-ups x positionings,
run over a process pool, every fight priced into one ledger and summarised to MLflow.

    python -m dominions.arena.arena_campaign --root <dir> --workers 8 [--quick]

Sweep 1 (user 2026-09-05): every opposing nation's fort troop types and one mixed stack at
10 / 20 / 40, the eight commonest independent poptypes at 10 / 20 / 40, six early summons;
Ulm's single-type stacks and five mixes; four positionings; two leaders. Magic (a mage in the
stack, blesses) is sweep 2.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dominions.arena import battle_arena as BA

NATIONS = {50: "arcoscephale", 51: "phlegra", 56: "pythium", 61: "marignon"}
SIZES = (10, 20, 40)
SUMMONS = {361: "vine_men", 284: "wolves", 303: "imps", 403: "horned_serpents", 2321: "clockwork_soldiers", 88: "fiend"}
MENU = [(67, 40), (68, 40), (79, 40), (80, 20), (417, 30), (69, 10), (749, 10), (2153, 20)]
MIXES = {"infantry": [(67, 20)], "infantry40": [(67, 40)], "plate": [(68, 20)], "plate40": [(68, 40)], "pike": [(79, 20)], "pike40": [(79, 40)],
         "plate_pike": [(80, 20)], "crossbow": [(417, 20)], "knights": [(69, 10)], "sappers": [(749, 10)], "war_dogs": [(2153, 20)],
         "inf_xbow": [(67, 20), (417, 10)], "plate_xbow": [(68, 20), (417, 10)], "pike_xbow": [(79, 20), (417, 10)],
         "plate_knights": [(68, 20), (69, 10)], "inf_sapper": [(67, 20), (749, 10)], "big_mix": [(67, 20), (68, 10), (417, 20), (69, 10)]}
POSITIONS = [("line", 0, "attack"), ("line", -1, "attack"), ("box", 0, "hold and attack"), ("double line", 0, "attack")]
LEADERS = [114, 70]


def catalogue(gamedata_db: Path, quick: bool = False) -> list[BA.Stack]:
    con = sqlite3.connect(gamedata_db)
    out: list[BA.Stack] = []
    for nid, nname in NATIONS.items():
        types = [int(r[0]) for r in con.execute("SELECT monster_number FROM fort_troop_types_by_nation WHERE nation_number = ?", (nid,))]
        for tid in types:
            for n in SIZES:
                out.append(BA.Stack(f"{nname}:{tid}x{n}", [(tid, n)]))
        share = max(1, 40 // max(1, len(types)))
        out.append(BA.Stack(f"{nname}:mixed40", [(tid, share) for tid in types]))
    rosters = json.loads((Path(gamedata_db).parent / "poptype_rosters.json").read_text())
    top = sorted(rosters.items(), key=lambda kv: -kv[1].get("n", 0))[:8]
    for key, r in top:
        troops = [t for t in r["troops"] if t][:3]
        for n in SIZES:
            each = max(1, n // len(troops))
            out.append(BA.Stack(f"indep:{key}x{n}", [(t, each) for t in troops], leader=(r.get("commanders") or [BA.INDEP_COMMANDER])[0]))
    for mid, name in SUMMONS.items():
        out.append(BA.Stack(f"summon:{name}x20", [(mid, 20 if mid not in (88, 2321) else 8)]))
    con.close()
    return out[:6] if quick else out


def fights_for() -> list[BA.FightSpec]:
    specs = []
    for mix in MIXES.values():
        for formation, y, order in POSITIONS:
            for leader in LEADERS:
                specs.append(BA.FightSpec(mix=mix, leader_type=leader, formation=formation, y=y, order=order))
    return specs


def run_enemy(args) -> list[dict]:
    root, gamedata_db, enemy_i, enemy_dict, specs, quick = args
    from dominions.agent.recruit_mix import unit_costs
    from dominions.gym import env as env_mod
    enemy = BA.Stack(**enemy_dict)
    name = f"ar{enemy_i:03d}"
    save_root = Path(root) / "games" / name          # its OWN save root: a build clears the root it is given
    shutil.rmtree(save_root, ignore_errors=True)
    rows = []
    try:
        game = BA.stage(save_root, name, BA.Stack("menu", MENU, leaders=[114, 70, 325, 1974]), enemy, Path(gamedata_db))
    except Exception as exc:  # noqa: BLE001 -- one enemy's build failing must not stop the sweep; it is recorded
        return [{"enemy": enemy.name, "error": f"stage: {str(exc)[:200]}"}]
    eng = env_mod.NativeEngine(install_dir=Path.home() / "AI/dominions6", binary="dom6_mac", debug_level=3)
    costs = unit_costs(Path(gamedata_db))
    import uuid
    attempt = Path(root) / "captures" / name / uuid.uuid4().hex
    for index, spec in enumerate(specs[:4] if quick else specs):
        res = BA.fight(game, Path(gamedata_db), eng, spec,
                       evidence_dir=attempt / f"fight_{index:04d}")
        rows.append(BA.record(Path(root) / "ledger.sqlite3", enemy, spec, res, costs))
    shutil.rmtree(save_root, ignore_errors=True)
    return rows


def completed_enemies(ledger: Path, specs: list[BA.FightSpec]) -> set[str]:
    """Require every requested distinct configuration, not a count of attempts."""
    if not specs or any(s.leader_y != 3 for s in specs):
        return set()  # historical ledger does not record commander y
    def key(mix, leader, order, target, formation, x, y, leader_order):
        return (tuple(sorted(tuple(p) for p in mix)), leader, order, target, formation, x, y, leader_order)
    required = {key(s.mix, s.leader_type, s.order, s.target, s.formation, s.x, s.y, s.leader_order)
                for s in specs}
    found = {}
    with sqlite3.connect(ledger) as con:
        rows = con.execute("SELECT enemy,mix,leader,order_,target,formation,x,y,leader_order FROM fights WHERE error IS NULL AND fought=1")
        for enemy, mix, *fields in rows:
            try:
                configuration = key(json.loads(mix), *fields)
            except (ValueError, TypeError):
                continue
            found.setdefault(enemy, set()).add(configuration)
    return {enemy for enemy, configurations in found.items() if required <= configurations}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gamedata", type=Path, default=Path(__file__).resolve().parents[1] / "gamedata" / "gamedata.sqlite3")
    a = ap.parse_args(argv)
    a.root.mkdir(parents=True, exist_ok=True)
    enemies = catalogue(a.gamedata, a.quick)
    specs = fights_for()
    if a.quick:
        specs = specs[:4]
    ledger = a.root / "ledger.sqlite3"
    if ledger.exists():                                  # resume: an enemy with every fight recorded is done
        done_names = completed_enemies(ledger, specs)
        enemies = [e for e in enemies if e.name not in done_names]
        print(f"resume: {len(done_names)} enemy stacks already complete", flush=True)
    print(f"campaign: {len(enemies)} enemy stacks x {len(specs)} fights = {len(enemies) * len(specs)}", flush=True)
    t0 = time.time()
    jobs = [(str(a.root), str(a.gamedata), i, {"name": e.name, "units": e.units, "leader": e.leader}, specs, a.quick) for i, e in enumerate(enemies)]
    done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for rows in pool.map(run_enemy, jobs):
            done += 1
            errs = sum(1 for r in rows if r.get("error"))
            print(json.dumps({"enemy": rows[0]["enemy"] if rows else "?", "fights": len(rows), "errors": errs, "done": done, "of": len(enemies),
                              "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
    print("campaign done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
