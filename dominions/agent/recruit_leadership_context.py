"""Build recruitment gate inputs from the current player state and order bundle."""

from collections import Counter, defaultdict


def current_inputs(obs, orders, *, capacities, requirements_by_type, ready_leaders=(), led_squads=None):
    """Capacities are current effective per-instance budgets supplied by caller.

    ready_leaders contains independently validated accepted completion evidence;
    merely proposing a recruit never supplies capacity. Explicit unknowns remain
    unknown. Province-defense values are never read or converted into units.
    """
    units = obs.units
    counts = Counter(u.get("instance_id") for u in units)
    commanders = {
        u["instance_id"]: u
        for u in units
        if u.get("is_commander")
        and u.get("nation") == obs.nation_id
        and u.get("current_hp", 0) > 0
        and counts[u.get("instance_id")] == 1
    }
    away = {
        o.get("commander_iid")
        for o in orders
        if o.get("method") in ("move", "sneak")
        and o.get("args", {}).get("destination")
        != commanders.get(o.get("commander_iid"), {}).get("province")
    }
    squad_owners = defaultdict(list)
    for cid, c in commanders.items():
        squads = (led_squads.get(cid, led_squads.get(str(cid), []))
                  if led_squads is not None else c.get("squads") or [])
        for sid in squads:
            squad_owners[(c.get("province"), sid)].append(cid)
    assigned = {
        u.get("instance_id"): squad_owners[(u.get("province"), u.get("squad_id"))][0]
        for u in units
        if u.get("squad_id") is not None
        and len(squad_owners[(u.get("province"), u.get("squad_id"))]) == 1
    }
    # The caller supplies accepted orders; failed transfers must not appear here.
    for order in orders:
        if order.get("method") == "release_troops":
            for iid in order.get("args", {}).get("unit_ids", []):
                assigned.pop(iid, None)
        if order.get("method") == "muster" and order.get("commander_iid") in commanders:
            for iid in order.get("args", {}).get("unit_ids", []):
                assigned[iid] = order["commander_iid"]
    owned = {
        p["province_id"]
        for p in obs.provinces
        if p.get("owner") == obs.nation_id and not p.get("untagged")
    }
    leaders = []
    existing = defaultdict(list)
    for u in units:
        if (
            u.get("nation") != obs.nation_id
            or u.get("current_hp", 0) <= 0
            or u.get("province") not in owned
        ):
            continue
        iid = u.get("instance_id")
        pid = u["province"]
        if iid is None or counts[iid] != 1:
            existing[pid].append({"requirements": None})
            continue
        if u.get("is_mount"):
            continue
        if u.get("is_commander"):
            leaders.append(
                dict(
                    id=iid,
                    province=pid,
                    available=iid not in away,
                    ready_turn=obs.turn,
                    capacity=capacities.get(iid),
                )
            )
        elif assigned.get(iid) not in away:
            existing[pid].append({"requirements": requirements_by_type.get(u["type_id"])})
    leaders.extend(ready_leaders)
    return leaders, dict(existing)
