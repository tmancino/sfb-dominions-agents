"""Pure province-wide assignment, deterministic value-first heuristic, not an optimizer.

Caller supplies current effective leadership budgets BY COMMANDER INSTANCE and
explicit per-troop resource requirements (e.g. ordinary, undead, magic, or multiple).
No special-unit classification or capacity is inferred from unit headcount/type.
Values must be finite nonnegative capability-aware marginal values, not predictions
produced here. Protected troops cannot change leaders; protected mounts protect riders.
This proposes assignments only: native writer acceptance and combat risk remain separate.
Caller MUST detach release_to_garrison_ids before applying transfers and marching;
otherwise the returned force is not the actual deployed force. Apply atomically.
"""

from collections import Counter, defaultdict
from math import isfinite

from dominions.formats.message_intel import held_fort


def _resources(value):
    if not isinstance(value, dict) or not value:
        return None
    try:
        result = {str(k): float(v) for k, v in value.items()}
    except (TypeError, ValueError):
        return None
    if any(not isfinite(v) or v < 0 for v in result.values()):
        return None
    return result


def plan_assignment(
    obs,
    province,
    commanders,
    led_squads,
    leadership,
    requirements,
    unit_values,
    protected_unit_ids=(),
    unavailable_commanders=(),
    unavailable_unit_ids=(),
):
    """Return exact assignment, paired force, capacity and exclusion evidence.

    `obs` is a current observation mapping or object. All IDs must be integers.
    Supply ALL selected marching commanders only after resolving current duties.
    A requirements mapping can explicitly contain zero for a known zero-cost unit;
    absent/empty requirements never silently classify a special unit as ordinary.
    Retains existing assignments on equal-value allocation when capacity permits.
    """
    get = obs.get if isinstance(obs, dict) else lambda k, default=None: getattr(obs, k, default)
    result = dict(
        turn=get("turn"),
        province=province,
        status="planned",
        method="deterministic supplied-value-first heuristic",
        assignments={},
        transfers=[],
        release_to_garrison_ids=[],
        priced_unit_ids=[],
        capacity_used={},
        capacity_remaining={},
        exclusions={},
        commander_exclusions={},
    )
    exclusions = result["exclusions"]
    rejected = result["commander_exclusions"]
    provinces = [p for p in get("provinces", []) if p.get("province_id") == province]
    nation = get("nation_id")
    if nation is None or len(provinces) != 1 or (
        provinces[0].get("owner") != nation and not held_fort(provinces[0], get("turn"))
    ):
        result["status"] = "ineligible province"
        return result
    all_units = get("units", [])
    counts = Counter(u.get("instance_id") for u in all_units)
    units = {u["instance_id"]: u for u in all_units if counts[u.get("instance_id")] == 1}
    for iid, n in counts.items():
        if n > 1:
            exclusions[iid] = "duplicate unit identity"
    selected = Counter(commanders)
    unavailable = set(unavailable_commanders)

    def eligible(u):
        return (
            u.get("nation") == nation
            and u.get("province") == province
            and isinstance(u.get("current_hp"), (int, float))
            and u["current_hp"] > 0
        )

    budgets = {}
    for cid, n in selected.items():
        u = units.get(cid)
        if n != 1:
            rejected[cid] = "duplicate selected commander"
        elif u is None or not u.get("is_commander") or not eligible(u) or cid in unavailable:
            rejected[cid] = "unavailable or invalid current commander"
        elif _resources(leadership.get(cid)) is None:
            rejected[cid] = "missing or invalid leadership budget"
        else:
            budgets[cid] = _resources(leadership[cid])
    if any(
        counts[u.get("instance_id")] > 1
        and eligible(u)
        and not u.get("is_commander")
        and not u.get("is_mount")
        for u in all_units
    ):
        for cid in budgets:
            rejected[cid] = "duplicate local troop prevents reliable capacity accounting"
    owners = defaultdict(set)
    for cid, squads in led_squads.items():
        for squad in squads:
            owners[squad].add(int(cid))
    paired = defaultdict(list)
    for iid, u in units.items():
        if u.get("is_mount"):
            rider = units.get(u.get("rider_iid"))
            if (
                eligible(u)
                and rider
                and eligible(rider)
                and not rider.get("is_mount")
            ):
                paired[rider["instance_id"]].append(iid)
            else:
                exclusions[iid] = "unresolved or ineligible rider pair"
    unavailable_units = set(unavailable_unit_ids)
    unavailable_units |= {r for r, mounts in paired.items() if unavailable_units.intersection(mounts)}
    protected = set(protected_unit_ids)
    protected |= {r for r, mounts in paired.items() if protected.intersection(mounts)}
    candidates = {}
    old = {}
    costs = {}
    for iid, u in units.items():
        if u.get("is_commander") or u.get("is_mount"):
            continue
        if not eligible(u):
            exclusions[iid] = "not alive friendly and present"
            continue
        squad = u.get("squad_id")
        owner_set = owners.get(squad, set()) if squad is not None else set()
        if squad is not None and (
            len(owner_set) != 1
            or not (units.get(next(iter(owner_set)), {}).get("is_commander"))
            or not eligible(units[next(iter(owner_set))])
        ):
            exclusions[iid] = "ambiguous or unresolved squad owner"
            # An ambiguous guard may occupy any selected leader: do not overallocate.
            for cid in owner_set.intersection(budgets):
                rejected[cid] = "unresolved existing troop capacity"
            continue
        old[iid] = next(iter(owner_set), None)
        costs[iid] = _resources(requirements.get(iid))
        if costs[iid] is None:
            exclusions[iid] = "missing or invalid leadership requirements"
            if old[iid] in budgets:
                rejected[old[iid]] = "unresolved existing troop capacity"
            continue
        candidates[iid] = u
    budgets = {cid: b for cid, b in budgets.items() if cid not in rejected}
    remaining = {cid: dict(b) for cid, b in budgets.items()}
    assignments = result["assignments"]

    def fits(cid, iid):
        return all(k in remaining[cid] and remaining[cid][k] >= v for k, v in costs[iid].items())

    def assign(cid, iid):
        assignments[iid] = cid
        for k, v in costs[iid].items():
            remaining[cid][k] -= v

    # Reserve protected members before assigning any movable soldier.
    for iid in sorted(candidates):
        if iid not in protected:
            continue
        cid = old[iid]
        if cid not in remaining:
            exclusions[iid] = "protected troop cannot transfer"
        elif iid in unavailable_units:
            rejected[cid] = "protected troop unavailable for this deployment"
        elif not fits(cid, iid):
            rejected[cid] = "protected troops exceed compatible capacity"
        else:
            assign(cid, iid)
    for cid in rejected:
        remaining.pop(cid, None)
    for iid, cid in list(assignments.items()):
        if cid not in remaining:
            del assignments[iid]
            exclusions[iid] = "recipient rejected by protected capacity"
    ranked = []
    for iid in candidates:
        if iid in protected:
            continue
        if iid in unavailable_units:
            exclusions[iid] = "unit unavailable for this deployment"
            continue
        value = unit_values.get(iid)
        if not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
            exclusions[iid] = "missing or invalid capability value"
        else:
            ranked.append((-value, old[iid] not in remaining, iid))
    for _, _, iid in sorted(ranked):
        recipients = [cid for cid in remaining if fits(cid, iid)]
        if not recipients:
            exclusions[iid] = "insufficient compatible capacity"
            continue
        # Preserve an existing feasible assignment. For new transfers, prefer
        # fewer existing squad slots so one additional group does not crowd a
        # commander already controlling several formations. This is a static
        # tie-break within supplied-value ranking, not a learned morale model.
        cid = min(recipients, key=lambda c: (c != old[iid], len(led_squads.get(c, [])), c))
        assign(cid, iid)
    groups = defaultdict(list)
    for iid, cid in assignments.items():
        if old[iid] != cid:
            groups[cid].append(iid)
    result["transfers"] = [
        dict(
            commander=cid,
            unit_ids=sorted(ids),
            mount_ids=sorted(m for iid in ids for m in paired[iid]),
        )
        for cid, ids in sorted(groups.items())
    ]
    result["priced_unit_ids"] = sorted(
        set(remaining) | set(assignments)
        | {m for iid in set(assignments) | set(remaining) for m in paired[iid]}
    )
    result["release_to_garrison_ids"] = sorted(
        iid for iid, cid in old.items() if cid in remaining and iid not in assignments
    )
    result["capacity_remaining"] = remaining
    result["capacity_used"] = {
        cid: {k: budgets[cid][k] - v for k, v in b.items()} for cid, b in remaining.items()
    }
    return result
