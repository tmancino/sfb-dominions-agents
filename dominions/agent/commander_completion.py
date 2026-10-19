"""Local commander queue projection from explicit current point evidence.

This is a conditional forecast: caller must supply the current province pool,
remaining queued work, and real commander costs. Gold and troop recruitment
points are different resources. Unknown inputs never imply one-turn delivery.
"""

from math import ceil, isfinite


def completion_turns(turn, points_per_turn, remaining_points, *, carried_points=0):
    """Return absolute completion turns in queue order, or None if unknown.

    remaining_points includes existing queue work before newly proposed leaders.
    Use reduced remaining work or carried_points for the same earned points,
    never both. Carried points are a current province balance credited once to
    the final accepted queue. This projection assumes a constant local pool;
    refresh it from state every turn.
    """

    def number(value, positive=False):
        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and isfinite(value)
            and (value > 0 if positive else value >= 0)
        )

    if not isinstance(turn, int) or isinstance(turn, bool) or turn < 0:
        return None
    if not number(points_per_turn, positive=True):
        return None
    if not number(carried_points):
        return None
    work = list(remaining_points)
    if any(not number(value, positive=True) for value in work):
        return None
    total = 0
    result = []
    for value in work:
        total += value
        result.append(turn + max(1, ceil(max(0, total - carried_points) / points_per_turn)))
    return result


def unrest_blocked_provinces(obs):
    """Current observed recruitment prohibition; unknown unrest is not a zero claim."""
    return {
        p["province_id"]
        for p in getattr(obs, "provinces", ())
        if type(p.get("unrest")) in (int, float) and p["unrest"] >= 100
    }


def accepted_leaders(obs, orders, commander_types, evidence):
    """Project accepted new leaders using current, province-specific queue evidence.

    Each site provides points_per_turn and queued_remaining_points AFTER turn
    preparation, including an
    explicit empty list for an empty queue. Type rules provide points and capacity.
    Inputs are observations/rules supplied by the caller, never inferred from gold.
    Existing queued leaders are credited only with matching type/cost evidence.
    """
    if evidence.get("turn") != obs.turn:
        return []
    capital = (obs.nation_state or {}).get("capital_id")
    sites = evidence.get("sites", {})
    rules = evidence.get("types", {})
    grouped = {}
    for pid, site in sites.items():
        if site.get("queued_commander_types"):
            grouped[int(pid)] = []
    for index, order in enumerate(orders):
        if order.method != "recruit" or order.args.get("unit_id") not in commander_types:
            continue
        pid = order.args.get("province_id", capital)
        grouped.setdefault(pid, []).append((index, order))
    out = []
    blocked = unrest_blocked_provinces(obs)
    for pid, recruits in grouped.items():
        if pid in blocked:
            continue
        site = sites.get(pid, sites.get(str(pid), {}))
        work = site.get("queued_remaining_points")
        if not isinstance(work, list):
            continue
        queued_work = list(work)
        work = []
        projected = []
        # write_recruit prepends each commander order; last accepted order is first.
        for index, order in reversed(recruits):
            rule = rules.get(order.args["unit_id"], {})
            quantity = order.args.get("quantity", 1)
            if (
                not isinstance(quantity, int)
                or isinstance(quantity, bool)
                or not 0 < quantity <= 1000
            ):
                work = [None]
                break
            for item in range(quantity):
                work.append(rule.get("points"))
                projected.append((len(work) - 1, index, item, rule))
        work.extend(queued_work)
        queued_types = site.get("queued_commander_types", [])
        queued_start = len(work) - len(queued_work)
        if len(queued_types) == len(queued_work):
            for offset, tid in enumerate(queued_types):
                rule = rules.get(tid, {})
                if tid in commander_types and rule.get("points") == queued_work[offset]:
                    projected.append((queued_start + offset, "queued", offset, rule))
        turns = completion_turns(
            obs.turn,
            site.get("points_per_turn"),
            work,
            carried_points=site.get("carried_points", 0),
        )
        if turns is None:
            continue
        for position, index, item, rule in projected:
            out.append(
                dict(
                    id=f"recruit:{pid}:{index}:{item}",
                    province=pid,
                    available=True,
                    ready_turn=turns[position],
                    capacity=rule.get("capacity"),
                    planned=True,
                    accepted=True,
                )
            )
    return out
