"""Recruit authorization against explicit, time-qualified local leadership budgets."""

from math import isfinite

# The only rejection this module makes that is not about local leadership.
MALFORMED_ORDER = "unknown recruitment location or invalid quantity"


def authorize(province, completion_turn, leaders, existing, recruits):
    """Inputs are explicit per-leader capacity maps and per-unit requirements.

    Leaders require current location, availability and verified ready_turn. New
    leaders additionally require accepted recruitment. Existing troops and queued
    obligations must all be included by the caller. Unknown requirements fail closed.
    Matching is deterministic backtracking with a bounded node budget; exhaustion
    rejects rather than guessing feasibility. No province-defense units belong here.
    """
    budgets = []
    identities = [leader.get("id") for leader in leaders]
    if None in identities or len(set(identities)) != len(identities):
        return {"allowed": False, "reason": "missing or duplicate leader identity"}
    for leader in leaders:
        if leader.get("province") != province or not leader.get("available"):
            continue
        ready = leader.get("ready_turn")
        if not isinstance(ready, int) or ready > completion_turn:
            continue
        if leader.get("planned") and not leader.get("accepted"):
            continue
        cap = leader.get("capacity")
        if not cap or any(
            not isinstance(v, (int, float)) or not isfinite(v) or v < 0 for v in cap.values()
        ):
            continue
        budgets.append(dict(cap))
    demands = list(existing) + list(recruits)
    for demand in demands:
        req = demand.get("requirements")
        if not req or any(
            not isinstance(v, (int, float)) or not isfinite(v) or v < 0 for v in req.values()
        ):
            return {"allowed": False, "reason": "unknown or invalid unit leadership requirements"}
    demands.sort(key=lambda d: (-len(d["requirements"]), -sum(d["requirements"].values())))
    nodes = 0
    stack = [(0, budgets)]
    ok = False
    while stack and nodes < 10000:
        index, state = stack.pop()
        nodes += 1
        if index == len(demands):
            ok = True
            break
        req = demands[index]["requirements"]
        seen = set()
        for i, cap in enumerate(state):
            signature = tuple(sorted(cap.items()))
            if signature in seen:
                continue
            seen.add(signature)
            if all(cap.get(k, 0) >= v for k, v in req.items()):
                updated = dict(cap)
                for k, v in req.items():
                    updated[k] = updated.get(k, 0) - v
                child = list(state)
                child[i] = updated
                stack.append((index + 1, child))
    return {
        "allowed": ok,
        "reason": "compatible local leadership available by completion"
        if ok
        else "leadership unavailable or feasibility search exhausted",
        "search_nodes": nodes,
    }


def authorize_orders(
    orders,
    *,
    capital,
    completion_turn,
    leaders,
    existing_by_province,
    requirements_by_type,
    commander_types,
):
    """Authorize whole province bundles; caller supplies accepted leader evidence.

    Returns rejected troop-order indices. Commander orders are retained so leader
    shortages can be repaired. Unknown queue duration/obligations must be resolved
    by the caller before using this result as execution authorization.
    """
    grouped = {}
    rejected = {}
    for index, order in enumerate(orders):
        if order.get("method") != "recruit":
            continue
        args = order.get("args") or {}
        tid = args.get("unit_id")
        if tid in commander_types:
            continue
        pid = args.get("province_id")
        if pid is None:
            pid = capital
        quantity = args.get("quantity", 1)
        if pid is None or type(quantity) is not int or quantity < 1:
            rejected[index] = MALFORMED_ORDER
            continue
        grouped.setdefault(pid, []).append((index, tid, quantity))
    for pid, bundle in grouped.items():
        demands = [
            {"requirements": requirements_by_type.get(tid)}
            for _, tid, q in bundle
            for _ in range(q)
        ]
        result = authorize(
            pid, completion_turn, leaders, existing_by_province.get(pid, []), demands
        )
        if not result["allowed"]:
            for index, _, _ in bundle:
                rejected[index] = result["reason"]
    return rejected
