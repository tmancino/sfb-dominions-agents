"""Reproduce the offline Normal-AI score baseline with source hashes and held-out metrics."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dominions.arena.pd_prior_dataset import split_group
from dominions.arena.score_intel_baseline import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.lake
    games = pq.read_table(
        root / "dominions_games.parquet", columns=["game_id", "design_hash"]
    ).to_pylist()
    groups = {x["game_id"]: x["design_hash"] for x in games}
    rows = defaultdict(dict)
    for batch in pq.ParquetFile(root / "dominions_scores.parquet").iter_batches(
        batch_size=262144, columns=["game_id", "turn", "nation_name", "section", "value"]
    ):
        mask = pc.and_(
            pc.is_in(
                batch.column("turn"), value_set=pa.array([10, 20, 40, 60, 80, 100], type=pa.int32())
            ),
            pc.is_in(batch.column("section"), value_set=pa.array(["Provinces", "Army Size"])),
        )
        for r in batch.filter(mask).to_pylist():
            key = (r["game_id"], r["turn"], r["nation_name"])
            if r["section"] in rows[key]:
                raise ValueError(f"duplicate score {key}")
            rows[key][r["section"]] = r["value"]

    train = []
    test = []
    for (game, turn, nation), v in rows.items():
        if (
            nation == "Ulm"
            or v.get("Provinces", 0) <= 0
            or "Army Size" not in v
            or v["Army Size"] < 0
        ):
            continue
        target = train if split_group(groups[game]) == "train" else test
        target.append((f"{nation}|turn={turn}", v["Provinces"], v["Army Size"]))
    out = evaluate(train, test)
    out["scope"] = (
        "Legacy Normal AI score baseline; design-disjoint; not mobile troop count; no duplicate score keys found. Same map, correlated observations, native turn numbering unverified."
    )

    by_cell = {}
    for key in sorted({x[0] for x in test}):
        a = evaluate([x for x in train if x[0] == key], [x for x in test if x[0] == key])
        by_cell[key] = {k: v for k, v in a.items() if k != "ratio_quantiles"}
    out["conditional"] = by_cell
    out["sources"] = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ["dominions_games.parquet", "dominions_scores.parquet"]
    }
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in out.items() if k not in ["conditional", "ratio_quantiles"]}))


if __name__ == "__main__":
    main()
