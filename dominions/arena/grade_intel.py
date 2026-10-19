#!/usr/bin/env python3
"""Grade an intelligence tracker against the god view by replaying lake games (documents/
agent-harness-loops.md section 4: every sub-agent is graded post-game by its own metric).
TRAINING SIDE ONLY: this reads the god view; nothing here runs at play.

For each held-out game and each turn: the player's view is SIMULATED from the god view --
owned provinces, the frontier (their neighbours from the map file), and for each frontier
independent province the two most numerous non-commander types by display name with exact
counts (the .trn rule, `formats/trn_garrisons.py`). The Staff (ledger + IndependentsModel)
runs on that Observation, and every `belief_indep` row is scored against the true garrison
of that turn: total error, relative error, type-set hit, by belief age and staleness.

Usage: python arena/grade_intel.py --prior <prior.json> --games 300 [--turns 60] [--run-name ...]
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sqlite3
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

LAKE = Path("<REDACTED_PATH>")
GAMEDATA = Path("<REDACTED_PATH>")
MAP = Path.home() / ".dominions6/maps/te_referee_20t/te_referee_20t.map"
SEAT = 60
AGE_BANDS = ((0, 0), (1, 3), (4, 10), (11, 30), (31, 999))


def adjacency(map_file: Path) -> dict[int, set[int]]:
    adj: dict[int, set[int]] = collections.defaultdict(set)
    for line in map_file.read_text(errors="replace").splitlines():
        if line.startswith("#neighbour"):
            _, a, b = line.split()[:3]
            adj[int(a)].add(int(b))
            adj[int(b)].add(int(a))
    return adj


def visible_lines(troops: collections.Counter, names: dict[int, str]) -> dict[int, int]:
    """The two lines the .trn shows: top-2 by display name, exact counts; keyed back to ONE type id per name."""
    by_name: dict[str, int] = collections.Counter()
    first_id: dict[str, int] = {}
    for tid, n in troops.items():
        nm = names.get(tid, str(tid))
        by_name[nm] += n
        first_id.setdefault(nm, tid)
    return {first_id[nm]: n for nm, n in by_name.most_common(2)}


def grade_game(args):
    game, turns, prior_path = args
    from dominions.agent.beliefs import BeliefStore, IndependentsModel, SightingLedger, Staff
    from dominions.agent.types import Observation
    names = {int(i): n for i, n in sqlite3.connect(str(GAMEDATA)).execute("select id,name from BaseU")}
    adj = adjacency(MAP)
    U = ds.dataset(LAKE / "dominions_units.parquet")
    P = ds.dataset(LAKE / "dominions_provinces.parquet")
    all_units = U.to_table(columns=["turn", "province", "type_id", "is_commander", "nation"],
                           filter=(pc.field("game_id") == game) & (pc.field("turn") <= turns)).to_pandas()
    units = all_units[all_units.nation == 0]
    provs = P.to_table(columns=["turn", "province_id", "owner"], filter=(pc.field("game_id") == game) & (pc.field("turn") <= turns)).to_pandas()
    model = IndependentsModel.from_files(prior_path, GAMEDATA)
    with tempfile.TemporaryDirectory() as td:
        store = BeliefStore(Path(td) / "b.sqlite3")
        staff = Staff([SightingLedger(), model])
        staff.attach(store)
        scores = []
        for turn, pt in provs.groupby("turn"):
            owners = dict(zip(pt.province_id, pt.owner))
            # the engine leaves the lowest-id province UNTAGGED (no record in the province
            # table; project_dominions_unit_array_corpses_and_owner_byte); such a province takes
            # the owner of whichever nation has the most units standing there this turn
            at = all_units[(all_units.turn == turn) & (all_units.nation > 0)]
            for p in set(adj) - set(owners):
                here = at[at.province == p]
                owners[p] = int(here.nation.value_counts().index[0]) if len(here) else 0
            owned = {p for p, o in owners.items() if o == SEAT}
            if not owned:
                break
            frontier = set().union(*(adj.get(o, set()) for o in owned)) - owned
            ut = units[units.turn == turn]
            truth: dict[int, collections.Counter] = {p: collections.Counter(g[~g.is_commander].type_id.tolist()) for p, g in ut.groupby("province")}
            truth_all: dict[int, int] = {p: len(g) for p, g in ut.groupby("province")}
            garrisons = {p: visible_lines(truth[p], names) for p in frontier if p in truth and truth[p]}
            visible = owned | frontier
            prov_rows = [{"province_id": p, "name": "", "original_name": "", "owner": owners[p] if p in visible else 0,
                          "has_fort": False, "has_lab": False, "defense": 0, "gem_income": 0, "x": 0, "y": 0,
                          "neighbours": sorted(adj.get(p, ()))} for p in owners]
            obs = Observation(turn=int(turn), nation_file="mid_ulm", nation_id=SEAT, provinces=prov_rows, garrisons=garrisons)
            staff.update(obs, store)
            for b in store.read("belief_indep", turn=int(turn)):
                p = b["province"]
                if not b["basis"].startswith("garrison@"):
                    scores.append({"game": game, "turn": int(turn), "province": p, "age": int(turn) - b["turn_seen"], "stale": b["stale"],
                                   "kind": "no_garrison", "true_empty": int(truth_all.get(p, 0) == 0)})
                    continue
                true_total = truth_all.get(p, 0)
                true_set = json.dumps(sorted({names.get(t, str(t)) for t in truth.get(p, {})}))
                scores.append({"game": game, "turn": int(turn), "province": p, "age": int(turn) - b["turn_seen"], "stale": b["stale"],
                               "kind": "garrison", "on_frontier": int(p in frontier), "owner_now": owners.get(p, 0),
                               "est_total": b["est_total"], "true_total": true_total, "visible_n": b["visible_n"],
                               "type_hit": int(b["est_types"] == true_set), "types_p": b["types_p"], "confidence": b["confidence"]})
        store.close()
    return scores


def summarise(scores: list[dict]) -> dict:
    out = {}
    empties = [s for s in scores if s["kind"] == "no_garrison" and not s["stale"]]
    if empties:
        out["no_garrison"] = {"n": len(empties), "true_empty": sum(s["true_empty"] for s in empties) / len(empties)}
    scores = [s for s in scores if s["kind"] == "garrison"]
    for lo, hi in AGE_BANDS:
        rows = [s for s in scores if lo <= s["age"] <= hi and not s["stale"]]
        if not rows:
            continue
        ae = [abs(s["est_total"] - s["true_total"]) for s in rows]
        naive = [abs(s["visible_n"] - s["true_total"]) for s in rows]
        rel = [abs(s["est_total"] - s["true_total"]) / max(1, s["true_total"]) for s in rows]
        band = f"age_{lo}_{hi}"
        out[band] = {"n": len(rows), "mae": sum(ae) / len(ae), "mae_naive": sum(naive) / len(naive),
                     "rel_p50": sorted(rel)[len(rel) // 2], "type_hit": sum(s["type_hit"] for s in rows) / len(rows),
                     "gone_indep": sum(1 for s in rows if s["owner_now"] != 0) / len(rows)}
    st = [s for s in scores if s["stale"]]
    out["stale"] = {"n": len(st), "mae": sum(abs(s["est_total"] - s["true_total"]) for s in st) / max(1, len(st))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", type=Path, required=True)
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--skip", type=int, default=800, help="hold out: skip the games the prior was built on")
    ap.add_argument("--turns", type=int, default=60)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--run-name", default="grade_intel_independents")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    games = pq.read_table(LAKE / "dominions_games.parquet", columns=["game_id", "campaign"]).to_pandas()
    games = games[games.campaign != "battles_night1"].game_id.tolist()
    random.Random(11).shuffle(games)
    games = games[a.skip:a.skip + a.games]
    sys.path.insert(0, "<REDACTED_PATH>")
    from scripts import te_mlflow
    prior = json.loads(a.prior.read_text())
    with te_mlflow.start_run(experiment="dominions-intel", run_name=a.run_name,
                             params={"games": len(games), "turns": a.turns, "prior_games": prior.get("games"),
                                     "prior_pairs": len(prior["by_visible"]), "tracker": "IndependentsModel", "seat": SEAT},
                             tags={"division": "dominions", "stage": "grade"}) as run:
        scores: list[dict] = []
        with Pool(a.workers) as pool:
            for i, rs in enumerate(pool.imap_unordered(grade_game, [(g, a.turns, str(a.prior)) for g in games], chunksize=2)):
                scores += rs
                if i % 25 == 0:
                    s = summarise(scores)
                    run.log_metrics({f"{b}.{k}": v for b, d in s.items() for k, v in d.items()}, step=i)
                    print(i, len(scores), json.dumps(s.get("age_0_0")), flush=True)
        summary = summarise(scores)
        run.log_metrics({f"{b}.{k}": v for b, d in summary.items() for k, v in d.items()}, step=len(games))
        out = a.out or Path(tempfile.gettempdir()) / f"{a.run_name}.json"
        out.write_text(json.dumps({"games": len(games), "summary": summary, "n_scores": len(scores)}, indent=1))
        run.log_artifact(str(out))
        print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
