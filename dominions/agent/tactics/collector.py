"""The COLLECTOR as a PLAYBOOK under the scoring contract (agent/value.py).

Plain English. Troops recruited in a conquered province stand there under nobody until a
commander arrives (user 2026-09-05). This playbook looks at every such province, and for
each one prices its options in the nation's one currency and picks the best:

  * SEND a leader: worth the troops it will lead (their composite cost, scaled by the
    strategy node's weight on `force`), landing when the leader arrives (discounted per
    turn of march), minus what the leader's own idle leadership is worth elsewhere;
  * ASK the fort for a new commander (the economy lane recruits one, or the province's own
    commander type on the spot): a fallback demand, with no completed-force credit until
    recruitment and arrival are committed;
  * LEAVE them: worth nothing.

Every option is a `Valuation` with its basis written down, so the ledger can show why one
leader walked and another stayed, and so the loop can weigh this playbook against any other.
The engine's rules the errand obeys are unchanged: one adjacent province per turn over own
land (`DominionsEnv.move`), the tactician musters on arrival, and the errand is remembered in
the battle lane's memory. What a dead commander's survivors do is NOT this module's business:
the engine puts them in the garrison; the env only keeps the orders file honest about it.
"""

from __future__ import annotations

from collections import Counter, deque

from dominions.agent import value as V
from dominions.agent.types import ProposedOrder, Reason

MIN_TROOPS = 4
#: What an idle leader's capacity is worth per troop it could lead where it stands -- the
#: opportunity cost of walking it away. Small on purpose: an idle leader leads nobody.
IDLE_LEADER_VALUE_PER_TROOP = 1.0


def _path(start: int, goal: int, adj: dict[int, list[int]], own: set[int]) -> list[int] | None:
    """Shortest path over OWN provinces (the goal may be any); None when unreachable."""
    if start == goal:
        return [start]
    prev = {start: None}
    q = deque([start])
    while q:
        cur = q.popleft()
        for nb in adj.get(cur, []):
            if nb in prev or (nb not in own and nb != goal):
                continue
            prev[nb] = cur
            if nb == goal:
                out, at = [], goal
                while at is not None:
                    out.append(at)
                    at = prev[at]
                return out[::-1]
            q.append(nb)
    return None


def collect(
    obs,
    ctx,
    *,
    min_troops: int = MIN_TROOPS,
    casters: set[int] | None = None,
    busy: set[int] | None = None,
) -> tuple[list[ProposedOrder], list[Reason], int]:
    """Move orders (each carrying its `Valuation`) for leaders sent to provinces with unled
    troops; the trace; and how many needs went to the fort (`leaders_wanted`, also written to
    the lane's memory with the provinces)."""
    from dominions.agent.types import Lane

    mem = ctx.remember(Lane.BATTLE)
    errands: dict[int, int] = dict(mem.get("collect") or {})
    led_squads = ctx.features.get("led_squads") or {}

    def squads_of(c):
        return led_squads.get(c["instance_id"], c.get("squads") or [])

    leadership: dict[int, int] = ctx.features.get("leadership") or {}
    orderable = ctx.features.get("orderable")
    casters, busy = set(casters or ()), set(busy or ())
    from dominions.agent.siege_reports import current

    reports = current(obs)
    active_sieges = {r['province'] for r in reports if r['phase'] != 'captured'}
    active_sieges -= {r['province'] for r in reports if r['phase'] == 'captured'}
    busy.update(iid for iid, transit in (ctx.features.get('siege_transit_arrivals') or {}).items()
                if transit.get('objective') in active_sieges)
    own = {p["province_id"] for p in obs.provinces if p.get("owner") == obs.nation_id}
    adj = {p["province_id"]: list(p.get("neighbours") or []) for p in obs.provinces}
    identities = Counter(u.get("instance_id") for u in obs.units)
    ambiguous = {
        u.get("province")
        for u in obs.units
        if u.get("nation") == obs.nation_id
        and (u.get("instance_id") is None or identities[u.get("instance_id")] != 1)
    }
    # Ambiguous local obligations invalidate both troop demand and spare
    # capacity at that site. Recompute from the next current observation.
    units = [
        u
        for u in obs.units
        if u.get("nation") == obs.nation_id
        and u.get("province") not in ambiguous
        and isinstance(u.get("current_hp"), (int, float))
        and u["current_hp"] > 0
    ]
    where = {u["instance_id"]: u["province"] for u in units}
    caster_squads = {
        (u["province"], sid)
        for u in units
        if u.get("is_commander") and u["instance_id"] in casters - busy
        for sid in squads_of(u)
    }
    led: dict[tuple[int, int], int] = {}
    free_units: dict[int, list[dict]] = {}
    for u in units:
        if u.get("is_commander") or u.get("is_mount"):
            continue
        if u.get("squad_id") is not None:
            key = (u["province"], u["squad_id"])
            led[key] = led.get(key, 0) + 1
        if u.get("squad_id") is None or (u["province"], u.get("squad_id")) in caster_squads:
            free_units.setdefault(u["province"], []).append(u)
    cmds = [
        u
        for u in units
        if u.get("is_commander") and (orderable is None or u["instance_id"] in orderable)
    ]
    from dominions.agent.movement import refusal

    provinces = {p["province_id"]: p for p in obs.provinces}
    by_id = {c["instance_id"]: c for c in cmds}

    def route(iid, target):
        commander = by_id.get(iid)
        if commander is None:
            return None
        squads = set(squads_of(commander))
        force = [commander] + [
            u
            for u in units
            if not u.get("is_commander")
            and u["province"] == commander["province"]
            and u.get("squad_id") in squads
        ]
        from dominions.agent.force_members import with_ridden_mounts

        force = with_ridden_mounts(force, units)
        eligible = {
            pid: [
                n
                for n in neighbours
                if n in provinces
                and not refusal(
                    force, provinces[pid], provinces[n], ctx.features.get("movement_traits") or {}
                )
            ]
            for pid, neighbours in adj.items()
        }
        return _path(commander["province"], target, eligible, own)

    typed = ctx.features.get("recruitment_leadership")
    if ctx.features.get("gamedata_db") is not None:
        from dominions.agent.recruit_leadership_evidence import build

        typed = build(obs, ctx)
    typed_caps = (typed.get("capacities") or {}) if typed and typed.get("turn") == obs.turn else {}
    typed_reqs = (
        (typed.get("requirements_by_type") or {}) if typed and typed.get("turn") == obs.turn else {}
    )

    def budget(c):
        if typed is None:
            return {"ordinary": max(0, leadership.get(c.get("type_id"), 0))}
        from dominions.agent.province_assignment import _resources

        return _resources(typed_caps.get(c["instance_id"])) or {}

    def take(c, candidates, limit=None, occupied=()):
        from dominions.agent.province_assignment import _resources

        remaining = dict(budget(c))

        def req(u):
            return (
                {"ordinary": 1} if typed is None else _resources(typed_reqs.get(u.get("type_id")))
            )

        for u in occupied:
            cost = req(u)
            if cost is None or any(k not in remaining or remaining[k] < v for k, v in cost.items()):
                return []
            for k, v in cost.items():
                remaining[k] -= v
        selected = []
        for u in sorted(
            candidates, key=lambda u: (-V.unit_value(ctx, u.get("type_id")), u["instance_id"])
        ):
            if limit is not None and len(selected) >= limit:
                break
            cost = req(u)
            if cost is None or any(k not in remaining or remaining[k] < v for k, v in cost.items()):
                continue
            selected.append(u)
            for k, v in cost.items():
                remaining[k] -= v
        return selected

    def collect_units(c, target, limit):
        occupied = [u for u in units
                    if not u.get("is_commander") and not u.get("is_mount")
                    and u["province"] == c["province"]
                    and u.get("squad_id") in squads_of(c)]
        return take(c, free_units.get(target, []), limit, occupied=occupied)

    def collect_cap(c, target, limit):
        return len(collect_units(c, target, limit))

    room_by_prov: dict[int, int] = {}
    for c in cmds:
        if c["instance_id"] in casters or c["instance_id"] in busy:
            continue
        if typed is None:
            leads = sum(led.get((c["province"], s), 0) for s in squads_of(c))
            room_by_prov[c["province"]] = room_by_prov.get(c["province"], 0) + max(
                0, leadership.get(c.get("type_id"), 0) - leads
            )
        else:
            occupied = [
                u
                for u in units
                if not u.get("is_commander")
                and not u.get("is_mount")
                and u["province"] == c["province"]
                and u.get("squad_id") in squads_of(c)
            ]
            covered = {
                u["instance_id"]
                for u in take(c, free_units.get(c["province"], []), occupied=occupied)
            }
            free_units[c["province"]] = [
                u for u in free_units.get(c["province"], []) if u["instance_id"] not in covered
            ]
    # a NEED: unled troops beyond the room of the commanders already there, valued in the
    # nation's currency (composite cost of the troops that would come under a leader)
    needs: dict[int, tuple[int, float]] = {}
    for p, us in free_units.items():
        n = len(us) - room_by_prov.get(p, 0)
        if p in own and n >= min_troops:
            worth = sum(
                V.unit_value(ctx, u.get("type_id"))
                for u in sorted(us, key=lambda u: -V.unit_value(ctx, u.get("type_id")))[:n]
            )
            needs[p] = (n, worth)
    trace: list[Reason] = []
    if ambiguous:
        trace.append(
            Reason(
                "ambiguous collection inventory",
                {"provinces": sorted(p for p in ambiguous if p is not None)},
                "collection capacity and demand withheld until unit identities are unique",
            )
        )
    orders: list[ProposedOrder] = []
    kept: dict[int, int] = {}
    for iid, target in errands.items():
        if iid not in where or iid in busy or iid in casters:
            continue
        if where[iid] == target or target not in needs:
            trace.append(
                Reason(
                    "errand done",
                    {"commander": iid, "target": target},
                    "arrived (the tactician musters here)"
                    if where[iid] == target
                    else "no longer needed",
                )
            )
            continue
        if (
            route(iid, target) is None
            or iid not in by_id
            or collect_cap(by_id[iid], target, needs[target][0]) == 0
        ):
            trace.append(
                Reason(
                    "errand unreachable",
                    {"commander": iid, "target": target},
                    "released reservation; no eligible route remains",
                )
            )
            continue
        kept[iid] = target
    idle = [
        c
        for c in cmds
        if c["instance_id"] not in busy
        and c["instance_id"] not in casters
        and c["instance_id"] not in kept
        and sum(budget(c).values()) >= min_troops
    ]
    for iid, target in list(kept.items()):
        if target not in needs:
            kept.pop(iid)
            continue
        n, worth = needs[target]
        commander = by_id[iid]
        chosen_units = collect_units(commander, target, n)
        reserved = len(chosen_units)
        if reserved == 0:
            kept.pop(iid)
            continue
        reserved_ids = {u["instance_id"] for u in chosen_units}
        free_units[target] = [
            u for u in free_units.get(target, []) if u["instance_id"] not in reserved_ids
        ]
        remaining = n - reserved
        if remaining >= min_troops:
            needs[target] = (
                remaining,
                sum(V.unit_value(ctx, u.get("type_id")) for u in free_units[target])
                if typed is not None
                else worth * remaining / n,
            )
        else:
            needs.pop(target, None)
    assigned: dict[int, int] = dict(kept)
    valuations: dict[int, V.Valuation] = {}
    wanted_at: dict[int, int] = {}
    for target, (n, worth) in sorted(needs.items(), key=lambda kv: -kv[1][1]):
        options: list[tuple[V.Valuation, dict | None, list[int] | None]] = []
        for c in idle:
            path = route(c["instance_id"], target)
            if path is None or len(path) < 2:
                continue
            cap = collect_cap(c, target, n)
            if cap == 0:
                continue
            share = cap / n
            idle_cost = IDLE_LEADER_VALUE_PER_TROOP * sum(budget(c).values())
            covered_worth = (
                sum(
                    V.unit_value(ctx, u.get("type_id"))
                    for u in collect_units(c, target, n)
                )
                if typed is not None
                else worth * share
            )
            val = V.value(
                ctx,
                covered_worth - idle_cost,
                "force",
                f"{cap} of {n} unled troops worth {worth:.0f} led in {len(path) - 1} turn(s) by {c['instance_id']}, "
                f"minus its idle capacity {idle_cost:.0f}",
                turns=len(path) - 1,
                changes={},
            )
            options.append((val, c, path))
        # A request has no selected commander, accepted funding or arrival route.
        # Preserve it as a fallback, but never value it as completed force.
        options.append(
            (
                V.value(
                    ctx,
                    0.0,
                    "force",
                    f"request leadership for {n} unled troops; recruitment and arrival uncommitted",
                ),
                None,
                None,
            )
        )
        options.append(
            (V.value(ctx, 0.0, "force", "leave them: nothing gained, nothing spent"), None, [])
        )
        best = max(options, key=lambda t: t[0].value)
        trace.append(
            Reason(
                "collector options",
                {"province": target, "troops": n, "worth": round(worth, 1)},
                [
                    (
                        o[0].value,
                        (o[1] or {}).get("instance_id", "fort" if o[2] is None else "leave"),
                    )
                    for o in options
                ][:6],
            )
        )
        val, c, path = best
        if c is not None:
            idle.remove(c)
            assigned[c["instance_id"]] = target
            valuations[c["instance_id"]] = val
            remaining = n - collect_cap(c, target, n)
            if remaining >= min_troops:
                wanted_at[target] = remaining
            trace.append(
                Reason(
                    "collect",
                    {
                        "commander": c["instance_id"],
                        "from": c["province"],
                        "to": target,
                        "troops": n,
                    },
                    {"path": path, "step": path[1], "valuation": val.as_dict()},
                )
            )
        elif path is None:
            wanted_at[target] = n
            trace.append(Reason("ask the fort", {"province": target, "troops": n}, val.as_dict()))
        else:
            trace.append(
                Reason("leave", {"province": target, "troops": n}, "no option worth the walk")
            )
    for iid, target in assigned.items():
        path = route(iid, target)
        if path and len(path) > 1:
            orders.append(
                ProposedOrder(
                    method="move",
                    commander_iid=iid,
                    args={"destination": int(path[1])},
                    valuation=valuations.get(iid),
                )
            )
    mem["collect"] = assigned
    mem["leaders_wanted"] = len(wanted_at)
    mem["leaders_wanted_at"] = wanted_at
    return orders, trace, len(wanted_at)
