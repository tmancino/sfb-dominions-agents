"""Compare a current joint plan against replaceable preaching duties."""

from math import isfinite


def compare(turn, current_orders, movement_orders, *, evidence_turn, protected_ids):
    """Return a joint candidate and incremental value, never execute it.

    Caller must price and validate the exact deployment and mark required church
    duties protected. This compares supplied values, not combat calibration.
    Only preaching can be displaced; construction and other commitments remain.
    """
    if evidence_turn != turn or not movement_orders:
        return None
    ids = [o.commander_iid for o in movement_orders]
    if (
        None in ids
        or len(set(ids)) != len(ids)
        or set(ids) & set(protected_ids)
        or any(o.method != "move" for o in movement_orders)
    ):
        return None
    displaced = []
    for order in current_orders:
        if order.commander_iid not in ids:
            continue
        if order.method != "set_map_order" or order.args.get("order_code") != 6:
            return None
        displaced.append(order)
    if not displaced or len({o.commander_iid for o in displaced}) != len(displaced):
        return None
    valued = [*displaced, *movement_orders]
    if any(
        o.valuation is None or o.valuation.unit != "gold-eq" or not isfinite(o.valuation.value)
        for o in valued
    ):
        return None
    gain = sum(o.valuation.value for o in movement_orders) - sum(
        o.valuation.value for o in displaced
    )
    if gain <= 0:
        return None
    return {
        "orders": [o for o in current_orders if o.commander_iid not in ids] + list(movement_orders),
        "released_ids": sorted(o.commander_iid for o in displaced),
        "incremental_value": gain,
        "turn": turn,
        "requires_deployment_validation": True,
    }


def release_context(ctx, turn, commander_ids, *, evidence_turn, protected_ids):
    """Build an isolated lane-choice view for repricing a potential exchange.

    The caller must not execute this view until the complete joint plan wins
    comparison and passes deployment validation. Other lane commitments remain.
    Features/history are read-only shared inputs; lane choices and memory are copied.
    """
    from copy import deepcopy
    from dataclasses import replace

    from dominions.agent.types import Lane, LaneResult

    ids = set(commander_ids)
    if evidence_turn != turn or not ids or ids & set(protected_ids):
        return None
    church = ctx.lane_results.get(Lane.CHURCH)
    if church is None:
        return None
    orders = church.chosen_orders()
    selected = [o for o in orders if o.commander_iid in ids]
    if (
        set(o.commander_iid for o in selected) != ids
        or len(selected) != len(ids)
        or any(o.method != "set_map_order" or o.args.get("order_code") != 6 for o in selected)
    ):
        return None
    lanes = deepcopy(ctx.lane_results)
    lanes[Lane.CHURCH] = LaneResult(
        lane=Lane.CHURCH,
        decider=church.decider,
        orders=deepcopy([o for o in orders if o.commander_iid not in ids]),
        stance=church.stance,
        plan="candidate: retain church duties except explicitly repriced preaching",
    )
    return replace(
        ctx, lane_results=lanes, memory=deepcopy(ctx.memory), features=dict(ctx.features)
    )


def compare_joint(
    turn,
    current_church,
    current_military,
    candidate_church,
    candidate_military,
    *,
    evidence_turn,
    protected_ids,
):
    """Compare complete church/military plans without committing either.

    Only preaching may disappear from the church plan, and each released priest
    must have exactly one replacement march. Unchanged unknown orders cancel;
    different unpriced orders (including assembly) require valuation upstream.
    This is value comparison, not proof of deployment legality or calibrated odds.
    """
    from dominions.agent.economy_value import comparable_scores
    from dominions.agent.types import Alternative

    if evidence_turn != turn:
        return None
    removed = list(current_church)
    for order in candidate_church:
        if order not in removed:
            return None
        removed.remove(order)
    if not removed:
        return None
    released = [o.commander_iid for o in removed]
    if (
        None in released
        or len(set(released)) != len(released)
        or set(released) & set(protected_ids)
        or any(o.method != "set_map_order" or o.args.get("order_code") != 6 for o in removed)
    ):
        return None
    for cid in released:
        duties = [
            o
            for o in candidate_military
            if o.commander_iid == cid and o.method not in {"muster", "transfer"}
        ]
        if len(duties) != 1 or duties[0].method != "move":
            return None
    baseline = [*current_church, *current_military]
    candidate = [*candidate_church, *candidate_military]
    scores = comparable_scores([Alternative(orders=baseline), Alternative(orders=candidate)])
    if scores is None or not all(isfinite(s) for s in scores):
        return None
    gain = scores[1] - scores[0]
    if not isfinite(gain) or gain <= 0:
        return None
    return {
        "orders": candidate,
        "released_ids": sorted(released),
        "incremental_value": gain,
        "turn": turn,
        "requires_deployment_validation": True,
    }
