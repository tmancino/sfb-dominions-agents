"""Collect verified combat research pairs, with exclusions and exact deduplication."""

import argparse
import json
from collections import Counter
from pathlib import Path

from dominions.arena.combat_pairs import build
from dominions.formats.decode_2h import NotA2hFile


def collect(captures, gamedata_db, nation_file="mid_ulm", nation_id=60):
    rows = []
    excluded = []
    seen = set()
    duplicates = 0
    for capture in captures:
        try:
            pairs = build(capture, gamedata_db, nation_file, nation_id)
        except (ValueError, KeyError, OSError, NotA2hFile) as exc:
            excluded.append({"capture": str(capture), "reason": f"{type(exc).__name__}: {exc}"})
            continue
        for row in pairs:
            key = tuple(
                row[k]
                for k in (
                    "game_id",
                    "turn",
                    "nation",
                    "province",
                    "pre_sha256",
                    "orders_sha256",
                    "post_sha256",
                )
            )
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            rows.append({**row, "capture": str(capture)})
    games = Counter(str(r["game_id"]) for r in rows)
    return {
        "schema": 1,
        "rows": rows,
        "excluded_captures": excluded,
        "duplicates_removed": duplicates,
        "games": dict(games),
        "complete_force_matches": sum(
            bool(r.get("participation") and r["participation"].get("complete_force_match"))
            for r in rows
        ),
        "training_ready": False,
        "split_policy": "all trajectories sharing game_id must remain in one split",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--gamedata", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--nation-file", default="mid_ulm")
    parser.add_argument("--nation-id", default=60, type=int)
    args = parser.parse_args()
    result = collect(args.captures, args.gamedata, args.nation_file, args.nation_id)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))


if __name__ == "__main__":
    main()
