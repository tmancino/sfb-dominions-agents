"""AI BASELINE REPORT: turn by turn, what the ENGINE'S OWN AI did with a nation.

Plain English. Our harness plays MA Ulm and writes down every decision it made
(`beliefs.sqlite3`) plus a `.trn` snapshot per turn, and `arena/campaign_autopsy.py`
reports over that. None of it exists when the engine's AI plays the seat instead: an AI
nation has no decider, so no decision ledger is written, and the engine writes a `.trn`
turn file only for HUMAN seats, so there is no turn archive for that nation either. The
baseline therefore reads a DIFFERENT source -- the per-turn god-view capture
`arena/observe_ai.py` takes off the master file `ftherlnd` after every host, which is the
only record an AI seat leaves. Same game, same decoders, different door in.

That is why this module is separate from `campaign_autopsy`: same questions, an entirely
different evidence base, and mixing them would let a reader think a number came from a
decision when nobody decided anything.

What it answers, per turn, for one nation:
  * treasury (gold in hand) and income -- the spending-discipline pair. Income alone says
    what came in; only the treasury says whether it was spent or hoarded.
  * provinces, forts, labs, province defence -- where the money went on the map.
  * research and dominion.
  * army: total units, commanders, and how many of those commanders are MAGES (a magic
    path in gamedata) -- "mages recruited" as an actual count, not a guess.
  * arrivals: newly observed units per turn by type name, split into ON-ROSTER (a type
    this nation can recruit in a fort, per gamedata) and OFF-ROSTER (it cannot -- the
    candidate summons, mercenaries and captures). `observe_ai.label_transitions` is
    explicit that an appearance alone never proves a recruit or a summon, so this split
    is labelled a candidate and never called a cast ritual.

What it deliberately does NOT answer, and why (2026-09-16, measured):
  * RESEARCH PAST 6,553 POINTS. Measured here on the first real baseline batch
    (2026-09-16, `ai_baseline_ma_ulm_referee20` game 2): research climbed cleanly to 6,500
    by turn 168 and then read 105, 588, 317, 179 -- the stored field is a uint16 holding
    research x10 (`trn_nation.OFF_RESEARCH`), so it WRAPS at 6,553.5 points. Nothing here
    can unwrap it, because the wrap count is not stored. `summarize` therefore refuses to
    report a final research number past the wrap: it reports the last value before it and
    names the turn the wrap happened, rather than publishing 179 as if Ulm had forgotten
    everything it knew.
  * ACTIVE GLOBAL ENCHANTMENTS. `formats/trn_globals.py` decodes those from a player's
    `.trn`, anchored on the six bytes that close the mercenary auction table. Those six
    bytes occur exactly once in `ftherlnd` too -- but the array they open there is NOT the
    same array: the first record's index field reads 300, not 0, so the decoder refuses
    (`NoGlobalArray`). The master's global list, if it has one, is at an offset nobody has
    proven. `global_enchantments` therefore reports the refusal, never an empty list: a
    silent "none active" is exactly the failure `agent/global_rituals.py` was built to
    avoid.

Usage:
    python3 -m dominions.arena.ai_baseline <capture_dir> --nation-id 60 [--game 0]
where `<capture_dir>` is a runner job's `games/` directory (`capture: true`).
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

#: gamedata `BaseU` columns that hold a magic path level. A commander with any of these
#: above zero is a mage -- the same definition the recruitment code prices a mage by.
MAGIC_PATH_COLUMNS = ("F", "A", "W", "E", "S", "D", "N", "B")


class MissingCapture(FileNotFoundError):
    """No AI-play capture for this game -- fail loud rather than report zeroes."""


def _gamedata_db() -> Path:
    return Path(__file__).resolve().parents[1] / "gamedata" / "gamedata.sqlite3"


def unit_catalog(gamedata_db: Path | None = None) -> dict[int, dict]:
    """type id -> {name, is_mage, paths}. One query, read-only, no game state."""
    db = Path(gamedata_db) if gamedata_db else _gamedata_db()
    if not db.exists():
        raise MissingCapture(f"gamedata database not found: {db} (dvc pull it)")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = con.execute(
            f"SELECT id, name, {', '.join(MAGIC_PATH_COLUMNS)} FROM BaseU"
        ).fetchall()
    finally:
        con.close()
    out: dict[int, dict] = {}
    for row in rows:
        try:
            type_id = int(row[0])
        except (TypeError, ValueError):
            continue
        paths = {}
        for column, raw in zip(MAGIC_PATH_COLUMNS, row[2:]):
            try:
                level = int(raw)
            except (TypeError, ValueError):
                level = 0
            if level > 0:
                paths[column] = level
        out[type_id] = {"name": row[1], "is_mage": bool(paths), "paths": paths}
    return out


def recruitable_types(nation_id: int, gamedata_db: Path | None = None) -> set[int]:
    """Every unit type this nation can recruit in a fort (troops and leaders).

    An arrival of a type OUTSIDE this set was not a fort recruit -- it is a summon, a
    mercenary, a capture or a national special. The set is the honest boundary; it does
    not say which of those it was.
    """
    db = Path(gamedata_db) if gamedata_db else _gamedata_db()
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        out: set[int] = set()
        for table in ("fort_troop_types_by_nation", "fort_leader_types_by_nation"):
            for (monster,) in con.execute(
                f"SELECT monster_number FROM {table} WHERE nation_number = ?", (str(nation_id),)
            ):
                try:
                    out.add(int(monster))
                except (TypeError, ValueError):
                    continue
        return out
    finally:
        con.close()


def _capture(capture_dir: Path, game: int) -> dict:
    from dominions.arena import observe_ai

    capture_dir = Path(capture_dir)
    prefix = f"game{game:04d}"
    if not (capture_dir / f"{prefix}.nations.parquet").exists():
        raise MissingCapture(
            f"no AI-play capture at {capture_dir / (prefix + '.nations.parquet')}; "
            f"a baseline game must be run with the runner's `capture: true`"
        )
    return observe_ai.read_capture(capture_dir, prefix)


def _events(capture_dir: Path, game: int) -> list[dict]:
    path = Path(capture_dir) / f"game{game:04d}.events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def turn_trend(capture_dir: Path, nation_id: int, game: int = 0,
               gamedata_db: Path | None = None) -> list[dict]:
    """One row per captured turn: the economy, the map and the army, for `nation_id`."""
    tables = _capture(capture_dir, game)
    catalog = unit_catalog(gamedata_db)
    provinces_by_turn: dict[int, list[dict]] = {}
    for p in tables["provinces"]:
        provinces_by_turn.setdefault(p["turn"], []).append(p)
    units_by_turn: dict[int, list[dict]] = {}
    for u in tables["units"]:
        if u["nation"] == nation_id:
            units_by_turn.setdefault(u["turn"], []).append(u)

    rows = []
    for nation in sorted((n for n in tables["nations"] if n["nation"] == nation_id),
                         key=lambda n: n["turn"]):
        turn = nation["turn"]
        ours = [p for p in provinces_by_turn.get(turn, []) if p["owner"] == nation_id]
        units = units_by_turn.get(turn, [])
        commanders = [u for u in units if u["is_commander"]]
        mages = [u for u in commanders if catalog.get(u["type_id"], {}).get("is_mage")]
        rows.append({
            "turn": turn,
            # `gold` is absent from a capture written before 2026-09-16; None means
            # "this capture never recorded it", never "the treasury was empty".
            "gold": nation.get("gold"),
            "income": nation["income"],
            "provinces": nation["provinces"],
            "owned_province_records": len(ours),
            "forts": sum(1 for p in ours if p["has_fort"]),
            "labs": sum(1 for p in ours if p["has_lab"]),
            "province_defense": sum(p["defense"] for p in ours),
            "gem_income": nation["gem_income"],
            "research": nation["research"],
            "dominion": nation["dominion"],
            "units": len(units),
            "commanders": len(commanders),
            "mages": len(mages),
            "status": nation["status"],
        })
    return rows


def arrivals(capture_dir: Path, nation_id: int, game: int = 0,
             gamedata_db: Path | None = None) -> list[dict]:
    """Newly observed units per turn, named, and split on-roster vs off-roster.

    `observe_ai.label_transitions` emits `unit_appeared` with `action_label_verified:
    False` -- an appearance is not a proven recruit. This keeps that honesty: the row says
    what appeared and whether the nation could have recruited it, nothing more.
    """
    catalog = unit_catalog(gamedata_db)
    roster = recruitable_types(nation_id, gamedata_db)
    out = []
    for event in _events(capture_dir, game):
        if event.get("event") != "unit_appeared" or event.get("nation") != nation_id:
            continue
        type_id = event["detail"]
        entry = catalog.get(type_id, {})
        out.append({
            "turn": event["turn"], "type_id": type_id,
            "name": entry.get("name", f"unit_{type_id}"),
            "count": event["count"],
            "is_mage": bool(entry.get("is_mage")),
            "on_roster": type_id in roster,
            "arrival_cause": "unverified",
        })
    out.sort(key=lambda r: (r["turn"], r["name"]))
    return out


def global_enchantments(capture_dir: Path, game: int) -> dict:
    """Refused, with the reason -- see the module docstring. Never an empty list."""
    return {
        "available": False,
        "reason": "trn_globals is proven on a player .trn only; the same six-byte anchor "
                  "in the master ftherlnd does not open that array (measured 2026-09-16: "
                  "record 0 carries index 300, not 0), and an AI seat writes no .trn",
        "capture_dir": str(capture_dir), "game": game,
    }


#: The largest research total the stored uint16 (research x10) can hold, and the test for
#: a wrap -- both owned by `agent/research_state.py`, so the per-turn belief tracker and
#: this report answer the question the same way (see that module's docstring).
from dominions.agent.research_state import RESEARCH_FIELD_MAX, wrapped  # noqa: E402


def research_wrap(trend: list[dict]) -> dict:
    """Where the stored research field wrapped, and the last value that can be trusted.

    Research never falls in Dominions, so a fall in this field is the uint16 wrapping,
    not a loss. `final` is the last reading before that; `wrapped_at_turn` is None on a
    game that never got there.
    """
    last = None
    for row in trend:
        value = row["research"]
        if last is not None and wrapped(last["research"], value):
            return {"wrapped_at_turn": row["turn"], "final": last["research"],
                    "final_turn": last["turn"],
                    "note": f"stored field wraps above {RESEARCH_FIELD_MAX} research; "
                            f"the true total past this turn is not recoverable from state"}
        last = row
    return {"wrapped_at_turn": None,
            "final": trend[-1]["research"] if trend else None,
            "final_turn": trend[-1]["turn"] if trend else None, "note": None}


def summarize(capture_dir: Path, nation_id: int, game: int = 0,
              gamedata_db: Path | None = None) -> dict:
    """One machine-readable AI-baseline digest for a single captured game."""
    trend = turn_trend(capture_dir, nation_id, game, gamedata_db)
    got = arrivals(capture_dir, nation_id, game, gamedata_db)
    golds = [r["gold"] for r in trend if r["gold"] is not None]
    incomes = [r["income"] for r in trend if r["income"]]
    by_name: dict[str, int] = {}
    for row in got:
        by_name[row["name"]] = by_name.get(row["name"], 0) + row["count"]
    return {
        "capture_dir": str(capture_dir), "game": game, "nation_id": nation_id,
        "source": "observe_ai god-view capture of the master file; the seat was played by "
                  "the engine's AI, so there is no decision ledger and no .trn archive",
        "turns_captured": len(trend),
        "turn_trend": trend,
        "first_turn": trend[0]["turn"] if trend else None,
        "final_turn": trend[-1]["turn"] if trend else None,
        "peak_provinces": max((r["provinces"] for r in trend), default=0),
        "final_provinces": trend[-1]["provinces"] if trend else None,
        "peak_forts": max((r["forts"] for r in trend), default=0),
        "peak_mages": max((r["mages"] for r in trend), default=0),
        "research": research_wrap(trend),
        "final_research": research_wrap(trend)["final"],
        "gold": {
            "recorded": bool(golds),
            "mean": round(sum(golds) / len(golds), 1) if golds else None,
            "max": max(golds) if golds else None,
            "final": golds[-1] if golds else None,
            # Treasury measured in turns of income: the plain reading of hoarding. Above
            # about one turn of income means gold sat unspent.
            "mean_turns_of_income": round(
                sum(golds) / len(golds) / (sum(incomes) / len(incomes)), 2
            ) if golds and incomes else None,
        },
        "arrivals_by_type": dict(sorted(by_name.items(), key=lambda kv: -kv[1])),
        "arrivals_off_roster": sorted({r["name"] for r in got if not r["on_roster"]}),
        "mage_arrivals": sum(r["count"] for r in got if r["is_mage"]),
        "global_enchantments": global_enchantments(capture_dir, game),
    }


def compare(capture_dir: Path, nation_id: int, games: list[int],
            gamedata_db: Path | None = None) -> dict:
    """Aggregate `summarize` over a batch of baseline games from one runner job."""
    per_game = [summarize(capture_dir, nation_id, g, gamedata_db) for g in games]
    def mean(key):
        values = [g[key] for g in per_game if g[key] is not None]
        return round(sum(values) / len(values), 2) if values else None
    return {
        "capture_dir": str(capture_dir), "nation_id": nation_id, "games": len(per_game),
        "mean_peak_provinces": mean("peak_provinces"),
        "mean_final_provinces": mean("final_provinces"),
        "mean_peak_forts": mean("peak_forts"),
        "mean_peak_mages": mean("peak_mages"),
        "mean_final_research": mean("final_research"),
        "per_game": per_game,
    }


def discovered_games(capture_dir: Path) -> list[int]:
    """Every game index this capture directory actually holds tables for."""
    out = []
    for path in sorted(Path(capture_dir).glob("game*.nations.parquet")):
        out.append(int(path.name[len("game"):len("game") + 4]))
    return out


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("capture_dir", type=Path, help="a runner job's games/ directory")
    p.add_argument("--nation-id", type=int, default=60, help="60 = mid_ulm")
    p.add_argument("--game", type=int, action="append",
                   help="game index (repeatable); default every game found")
    p.add_argument("--gamedata-db", type=Path, default=None)
    p.add_argument("--trend-only", action="store_true",
                   help="print only the per-turn trend of the first selected game")
    args = p.parse_args(argv)
    games = args.game or discovered_games(args.capture_dir)
    if not games:
        raise MissingCapture(f"no captured games under {args.capture_dir}")
    if args.trend_only:
        print(json.dumps(turn_trend(args.capture_dir, args.nation_id, games[0],
                                    args.gamedata_db), indent=2))
        return 0
    print(json.dumps(compare(args.capture_dir, args.nation_id, games, args.gamedata_db),
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
