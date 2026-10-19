"""Empirical income expectations from other games, balanced by source game.

Samples must carry an explicit label source (observed or estimated); the caller
owns label extraction. This module never reads hidden state from the live game.
"""

import math
import statistics
from collections import defaultdict


def fit(samples):
    groups = defaultdict(lambda: defaultdict(list))
    sources = set()
    games = set()
    for sample in samples:
        income = float(sample["income"])
        if not math.isfinite(income) or income < 0:
            raise ValueError("income labels must be finite and nonnegative")
        game = str(sample["game_id"])
        source = str(sample["label_source"])
        if not game or not source:
            raise ValueError("game identity and label source are required")
        sources.add(source)
        games.add(game)
        terrain = sample.get("terrain")
        keys = ["global"] + ([f"terrain:{terrain}"] if terrain is not None else [])
        for key in keys:
            groups[key][game].append(income)
    buckets = {}
    for key, by_game in groups.items():
        means = [statistics.mean(values) for values in by_game.values()]
        buckets[key] = {
            "mean": statistics.mean(means),
            "between_game_std": statistics.stdev(means) if len(means) > 1 else None,
            "games": len(means),
            "samples": sum(map(len, by_game.values())),
        }
    return {
        "schema": 1,
        "training_games": sorted(games),
        "label_sources": sorted(sources),
        "buckets": buckets,
    }


def estimate(prior, province, *, excluded_games=()):
    overlap = set(prior.get("training_games", ())) & set(excluded_games)
    if overlap:
        raise ValueError(f"income prior overlaps evaluation games: {sorted(overlap)}")
    buckets = prior.get("buckets", {})
    key = f"terrain:{province.get('terrain')}"
    bucket = buckets.get(key)
    if bucket is None:
        key, bucket = "global", buckets.get("global")
    if bucket is None:
        return None
    return {
        **bucket,
        "match": key,
        "label_sources": prior.get("label_sources", []),
        "training_games": prior.get("training_games", []),
    }
