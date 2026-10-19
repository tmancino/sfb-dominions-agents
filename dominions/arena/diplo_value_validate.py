#!/usr/bin/env python3
"""Does the diplomatic value score actually anticipate a war? -- replayed on finished games.

Plain English. `agent/beliefs/diplo_value.py` combines eleven real signals into one
Ally-to-Enemy number, and its weights are an honest first cut. This is the check that says
whether the ordering it produces is worth anything: replay a finished game turn by turn,
score every nation we are NOT yet fighting, and then look forward in the same game's own
record to see which of them really opened a war on us.

**Nothing is simulated and nothing is re-decided.** The replay runs the REAL tracker against
the game's REAL belief store: the only thing rebuilt is the `Observation` the tracker needs
for the map's neighbour graph, and that is read from the game's own `.map` file
(`formats/map_file.read_neighbours`) with the province owners taken from the store's own
`belief_province_owner` rows. A game whose store has no `belief_war_status` table cannot be
replayed (the tracker was not wired when it was played) and is reported as such, not scored.

**The outcome is the game's own record**, `belief_war_status`: the first turn after the
scoring turn at which a row for us and that nation reads `fighting` or `open`. A nation
already at war with us at the scoring turn is excluded -- predicting a war that has already
started is not a prediction.

The reported number is the rank statistic that answers the question directly: over every
(turn, nation) pair where we were at peace, how often did the nation that scored MORE
enemy-ward open a war before the one that scored less (ties counted a half). 0.50 is a coin
flip; below 0.50 means the score points the wrong way, which is a result too.

    python -m dominions.arena.diplo_value_validate GAME_DIR [GAME_DIR ...] --nation 60
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

from dominions.agent.beliefs import BeliefStore
from dominions.agent.beliefs.diplo_value import DiplomaticValue
from dominions.agent.types import Observation
from dominions.formats.map_file import read_neighbours

#: Turns ahead within which a war counts as "the score saw it coming". Ten turns is the
#: window a plan in this harness actually covers -- a war fifty turns later is not a thing
#: this turn's reading could reasonably have anticipated.
HORIZON = 10

OPEN_WAR = ("fighting", "open")


def _table(con: sqlite3.Connection, name: str) -> bool:
    return con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def _map_file(game_dir: Path) -> Path | None:
    maps = sorted((game_dir / "map").glob("*.map")) if (game_dir / "map").is_dir() else []
    return maps[0] if maps else None


def wars_against_us(beliefs_db: Path, nation_id: int) -> dict[int, int]:
    """`{nation -> the first turn a war with us reads open or fighting}`, from the game's own
    `belief_war_status`. A `quiet` row is not a war starting: it is the tracker saying the
    evidence is stale, which it refuses to call either way."""
    con = sqlite3.connect(f"file:{beliefs_db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _table(con, "belief_war_status"):
            return {}
        rows = con.execute(
            "SELECT turn, nation_a, nation_b, status FROM belief_war_status "
            "WHERE involves_us=1 AND status IN (?,?) ORDER BY turn", OPEN_WAR).fetchall()
    finally:
        con.close()
    first: dict[int, int] = {}
    for r in rows:
        other = r["nation_b"] if r["nation_a"] == nation_id else r["nation_a"]
        first.setdefault(int(other), int(r["turn"]))
    return first


def replay_scores(game_dir: Path, nation_id: int) -> dict[int, dict[int, dict]]:
    """`{turn -> {nation -> the row the REAL tracker wrote}}`, by running it over a writable
    copy of the game's finished store."""
    beliefs = game_dir / "beliefs.sqlite3"
    map_path = _map_file(game_dir)
    if map_path is None:
        raise SystemExit(f"{game_dir}: no .map file under map/ -- the neighbour graph is the "
                         "border factor's only real source, so the replay stops rather than "
                         "score without it")
    neighbours = read_neighbours(map_path)

    con = sqlite3.connect(f"file:{beliefs}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if not _table(con, "belief_war_status"):
            raise SystemExit(f"{game_dir}: no belief_war_status table -- this game was played "
                             "by a coordinate that did not carry WarStatus, so there is no war "
                             "record to score or to check against")
        owners: dict[int, list[dict]] = {}
        for r in con.execute("SELECT turn, province, owner_est FROM belief_province_owner"):
            owners.setdefault(int(r["turn"]), []).append(dict(r))
        # The real nations, taken from the table built out of the .trn's SCORE ROWS
        # (`belief_dominion`). `belief_provinces` would not do: its owners include the
        # engine's non-player holders (owner 4, "Special Monsters"), and scoring one of
        # those as a diplomatic partner would invent a relationship that does not exist.
        nations_seen = {int(r[0]) for r in con.execute(
            "SELECT DISTINCT nation FROM belief_dominion WHERE nation > 0")}
        turns = sorted(owners)
    finally:
        con.close()

    out: dict[int, dict[int, dict]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "beliefs.sqlite3"
        shutil.copy(beliefs, copy)
        store = BeliefStore(copy)
        store.register(DiplomaticValue.tables[0])
        tracker = DiplomaticValue()
        for turn in turns:
            provinces = [{"province_id": r["province"], "owner": r["owner_est"],
                          "neighbours": sorted(neighbours.get(r["province"], ()))}
                         for r in owners[turn]]
            obs = Observation(turn=turn, nation_file="", nation_id=nation_id,
                              provinces=provinces,
                              nation_scores={n: {} for n in nations_seen})
            tracker.update(obs, store)
            out[turn] = {r["nation"]: r for r in store.read("belief_diplo_value", turn=turn)}
        store.close()
    return out


def validate(game_dir: Path, nation_id: int) -> dict:
    scores = replay_scores(game_dir, nation_id)
    first_war = wars_against_us(game_dir / "beliefs.sqlite3", nation_id)
    pairs: list[dict] = []
    for turn, per_nation in sorted(scores.items()):
        for nation, row in per_nation.items():
            started = first_war.get(nation)
            if started is not None and started <= turn:
                continue                      # already fighting: nothing left to predict
            pairs.append({"turn": turn, "nation": nation, "score": row["score"],
                          "band": row["band"],
                          "war_within_horizon": int(started is not None
                                                    and turn < started <= turn + HORIZON)})
    # The rank statistic, computed within each turn: comparing a turn-3 score against a
    # turn-90 score would measure the game's drift, not the score's ordering.
    concordant = discordant = ties = 0
    for turn in {p["turn"] for p in pairs}:
        same = [p for p in pairs if p["turn"] == turn]
        hits = [p for p in same if p["war_within_horizon"]]
        misses = [p for p in same if not p["war_within_horizon"]]
        for h in hits:
            for m in misses:
                if h["score"] < m["score"]:
                    concordant += 1
                elif h["score"] > m["score"]:
                    discordant += 1
                else:
                    ties += 1
    comparisons = concordant + discordant + ties
    auc = (concordant + 0.5 * ties) / comparisons if comparisons else None
    by_band: dict[str, dict] = {}
    for p in pairs:
        cell = by_band.setdefault(p["band"], {"pairs": 0, "wars": 0})
        cell["pairs"] += 1
        cell["wars"] += p["war_within_horizon"]
    for cell in by_band.values():
        cell["war_rate"] = round(cell["wars"] / cell["pairs"], 4)
    return {
        "game": str(game_dir),
        "nation": nation_id,
        "turns_scored": len(scores),
        "peace_pairs": len(pairs),
        "wars_in_horizon": sum(p["war_within_horizon"] for p in pairs),
        "comparisons": comparisons,
        "rank_auc": round(auc, 4) if auc is not None else None,
        "horizon": HORIZON,
        "by_band": dict(sorted(by_band.items())),
        "first_war_turn_by_nation": first_war,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("game_dirs", nargs="+", type=Path)
    ap.add_argument("--nation", type=int, required=True)
    args = ap.parse_args(argv)
    results = [validate(Path(g), args.nation) for g in args.game_dirs]
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
