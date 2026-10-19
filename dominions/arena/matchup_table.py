"""Experimental exact-context lookup of verified native combat outcomes.

Inputs must come from an evidence verifier. This reducer does not authenticate
its input or infer missing enemy information. Intervals describe stochastic
resolutions conditional on the supplied setup, never campaign generalization.
"""

from __future__ import annotations

import hashlib
import json
import math

REQUIRED = ("engine", "gamedata", "terrain", "attackers", "defenders", "deployment", "environment")


def context_key(context: dict) -> str:
    for key in REQUIRED:
        if key not in context or context[key] is None:
            raise ValueError(f"missing matchup context: {key}")
    # Lists remain ordered: squad placement/script sequence can change outcomes.
    encoded = json.dumps(context, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def estimate(rows, context: dict, *, threshold: float = 0.8) -> dict:
    """Aggregate exact matches, deduplicating resolutions and retaining failures.

    `clearance` only means the conditional Wilson lower bound exceeds threshold
    with no unresolved samples. It is not authorization to attack an intel target.
    Callers must separately establish that the context represents that target.
    """
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between zero and one")
    key = context_key(context)
    unique = {}
    for row in rows:
        if context_key(row["context"]) != key:
            continue
        rid = row["resolution_id"]
        if not isinstance(rid, str) or not rid:
            raise ValueError("missing resolution identity")
        group = row["source_group"]
        if not isinstance(group, str) or not group:
            raise ValueError("missing source group")
        if type(row["verified"]) is not bool or (
            row["won"] is not None and type(row["won"]) is not bool
        ):
            raise ValueError("invalid verification or outcome")
        value = (row["verified"], row["won"], group)
        if rid in unique and unique[rid] != value:
            raise ValueError(f"conflicting outcome for resolution {rid}")
        unique[rid] = value
    valid = [won for verified, won, _ in unique.values() if verified and won is not None]
    n = len(valid)
    wins = sum(valid)
    unresolved = len(unique) - n
    p = wins / n if n else None
    low = high = None
    if n:
        z = 1.959963984540054
        denominator = 1 + z * z / n
        center = (p + z * z / (2 * n)) / denominator
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
        low, high = max(0.0, center - half), min(1.0, center + half)
    return dict(
        schema="conditional_matchup_v1",
        context_key=key,
        attempts=len(unique),
        trials=n,
        wins=wins,
        unresolved=unresolved,
        source_groups=len({v[2] for v in unique.values()}),
        p_win=p,
        lower95=low,
        upper95=high,
        clearance=bool(n and not unresolved and low >= threshold),
        scope="exact setup only; enemy-intel uncertainty is not included",
    )
