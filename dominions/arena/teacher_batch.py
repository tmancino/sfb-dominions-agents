"""Replay an explicit JSON list of learner-state paths as isolated teacher queries."""

import argparse
import hashlib
import json
from pathlib import Path

from dominions.arena.teacher_query import query


def unique_states(paths):
    seen = set()
    rows = []
    for path in paths:
        game = Path(path).resolve()
        digest = hashlib.sha256((game / "ftherlnd").read_bytes()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            rows.append({"game": str(game), "sha256": digest})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["inputs", "out", "engine", "gamedata"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--nation", type=int, required=True)
    parser.add_argument("--nation-file", required=True)
    parser.add_argument("--referee", type=int, required=True)
    args = parser.parse_args()
    states = unique_states(json.loads(args.inputs.read_text()))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "inputs.json").write_text(json.dumps(states, indent=2))
    results = []
    for i, state in enumerate(states):
        try:
            report = query(
                state["game"],
                args.out / f"q{i:04d}",
                args.engine,
                args.gamedata,
                nation=args.nation,
                nation_file=args.nation_file,
                referee=args.referee,
            )
            result = {
                **state,
                "advanced": report["advanced"],
                "pairs": len(report["pairs"]),
                "verified": sum(
                    bool(p["action"].get("execution_verified")) for p in report["pairs"]
                ),
            }
        except Exception as exc:
            result = {**state, "error": repr(exc)}
        results.append(result)
        temporary = args.out / "results.tmp"
        temporary.write_text(json.dumps(results, indent=2))
        temporary.replace(args.out / "results.json")
        print(json.dumps(result), flush=True)
    return 0 if all(r.get("advanced") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
