"""Comparable marginal order values after recruitment feasibility changes."""

import json
from collections import Counter
from math import isfinite


def comparable_scores(alternatives):
    """Return gold-equivalent scores only when unknown contributions cancel.

    Identical unvalued orders shared by every alternative can be omitted from
    relative comparison. Different unknown orders or mixed value units prevent
    comparison; no headcount or fabricated zero substitutes for their value.
    """
    unknown = []
    scores = []
    for alternative in alternatives:
        missing = Counter()
        score = 0.0
        for order in alternative.orders:
            valuation = order.valuation
            if valuation is None:
                missing[
                    json.dumps([order.method, order.commander_iid, order.args], sort_keys=True)
                ] += 1
            elif valuation.unit != "gold-eq" or not isfinite(valuation.value):
                return None
            else:
                score += valuation.value
        unknown.append(missing)
        scores.append(score)
    if unknown and any(row != unknown[0] for row in unknown[1:]):
        return None
    return scores
