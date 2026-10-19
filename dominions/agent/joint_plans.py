"""Bounded joint selection of indivisible plans across all proposing lanes.

Values must share a declared objective; lane-local scores are not interchangeable.
A learned scorer can rank entire feasible bundles rather than individual bids.
"""

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class JointPlan:
    id: str
    value: float
    costs: dict[str, float] = field(default_factory=dict)
    exclusive: frozenset[str] = frozenset()


def select(plans, capacities, *, score=None, beam_width=128):
    """Return chosen IDs and search evidence; unknown capacity blocks spending.

    Exclusive keys represent mage turns, recruit slots, or conflicting strategic
    options. Beam pruning is approximate; full legality remains executor-owned.
    """
    if beam_width < 1:
        raise ValueError("beam_width must be positive")
    plans = sorted(plans, key=lambda p: p.id)
    if len({p.id for p in plans}) != len(plans):
        raise ValueError("plan IDs must be unique")
    for p in plans:
        if not math.isfinite(p.value) or any(
            not math.isfinite(c) or c < 0 for c in p.costs.values()
        ):
            raise ValueError("plan values and nonnegative costs must be finite")
    if any(v is not None and (not math.isfinite(v) or v < 0) for v in capacities.values()):
        raise ValueError("capacities must be nonnegative finite values or unknown")
    scorer = score or (lambda bundle: sum(p.value for p in bundle))

    def ranked(bundle):
        value = float(scorer(bundle))
        if not math.isfinite(value):
            raise ValueError("bundle scorer returned nonfinite value")
        return (-value, tuple(p.id for p in bundle))

    beam = [()]
    pruned = False
    for plan in plans:
        expanded = list(beam)
        for bundle in beam:
            used = {key for p in bundle for key in p.exclusive}
            if used & plan.exclusive:
                continue
            costs = dict(plan.costs)
            for p in bundle:
                for currency, amount in p.costs.items():
                    costs[currency] = costs.get(currency, 0) + amount
            if any(
                amount > 0 and (capacities.get(k) is None or amount > capacities[k])
                for k, amount in costs.items()
            ):
                continue
            expanded.append(bundle + (plan,))
        expanded.sort(key=ranked)
        pruned |= len(expanded) > beam_width
        beam = expanded[:beam_width]
    best = min(beam, key=ranked)
    return {
        "selected": [p.id for p in best],
        "value": -ranked(best)[0],
        "approximate": pruned,
        "beam_width": beam_width,
    }
