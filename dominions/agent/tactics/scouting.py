"""SCOUTING -- a priced playbook: stealthy commanders sneak toward the intel side's best
knowledge gap (agent/beliefs/gaps.py), one step a turn, and the lane asks for another scout
when the gaps left unassigned are worth more than a scout costs.

User 2026-09-05: "the scout should be assigned to move toward the current best opportunity to
resolve those holes while sneaking ... every turn while the agent harness evaluates the various
requests including recruiting more scouts." Every order carries a Valuation of kind
`knowledge` (the scoring contract), so a scout's step competes with everything else on the
same ledger; the demand goes through the allocator like any lane's.
"""

from __future__ import annotations

from dominions.agent import value as V
from dominions.agent.beliefs.gaps import distances_from
from dominions.agent.types import ProposedOrder

#: Levers. A scout is asked for while fewer than this many stealthy commanders serve, and the
#: best unassigned gap is worth at least PAYBACK x the scout's gold.
# The live lane has no fixed empire-wide cap.  An explicit cap remains
# available to callers running a constrained experiment.
SCOUTS_MAX = None
SCOUT_PAYBACK = 3.0
#: Applied recruit orders a cheaper source gets to prove it delivers before the playbook stops
#: believing it and goes back to the fort's own type (`scout_source`).
SITE_DELIVERY_PATIENCE = 3


def delivery_record(store, unit_id: int) -> tuple[bool, int]:
    """(one has ever stood in our own army, applied recruit orders we issued for this type).

    The engine drops an order it cannot run WITHOUT SAYING SO, so "the writer accepted it" is
    not evidence a unit was bought (`feedback_dominions_engine_drops_bad_2h_silently`). The
    only honest postcondition of a recruit order is the unit itself, and
    `belief_army_composition` counts our own units by type every turn.

    Measured over the 37-game v12 corpus (2026-09-17): 689 applied recruit orders for the
    35-gold province Scout (426) produced a scout in ONE game of seventeen, while every game
    that kept asking its own fort for MA Ulm's 80-gold Spy (1591) had Spies standing. In
    `v12-round12/g001` the cheaper source was chosen on turn 4 and asked 70 times; the nation
    held no scout at all from turn 61 to turn 173, and never saw two of the map's four thrones.
    """
    import json

    if store is None:
        return True, 0                       # no ledger: no evidence, so nothing is refused
    asks = 0
    for row in store.read("order_audit"):
        if row.get("method") != "recruit" or row.get("applied") != 1:
            continue
        try:
            args = json.loads(row.get("args") or "{}")
        except (TypeError, ValueError):
            continue
        if int(args.get("unit_id") or 0) == int(unit_id):
            asks += int(args.get("quantity") or 1)
    arrived = any(
        int(row.get("unit_type") or 0) == int(unit_id) and int(row.get("count") or 0) > 0
        for row in store.read("belief_army_composition")
    )
    return arrived, asks


def idle_hide_orders(obs, scout_type, current_orders):
    """Explicit standing order for unassigned dedicated scouts.

    Use the recruitment-selected scout type, not every stealthy mage or god.
    Call with accepted map orders; those take precedence, including construction.
    """
    if not scout_type:
        return []
    assigned = {o.commander_iid for o in current_orders if o.commander_iid is not None}
    return [
        ProposedOrder(
            method="set_map_order",
            commander_iid=u["instance_id"],
            args={"order_code": 74, "arg": 0},
        )
        for u in scouts_of(obs, {int(scout_type[0])})
        if u["instance_id"] not in assigned and not u.get("is_pretender")
    ]


def fort_scout_type(con, nation_id: int, gamedata_db) -> tuple[int, float] | None:
    """The cheapest stealthy commander this nation's own forts recruit, at the ENGINE's price.

    A `basecost` at or above 10000 is a "price me by the formula" flag, never a price
    (agent/tactics/pricing.py). Reading the remainder called Ulm's 80-gold Spy a 10-gold
    unit in 86 of the 91 nations that field a stealthy fort leader, and ordering the
    candidates by the raw flag picked the wrong unit for 5 of them -- four of those
    (Shaman/Monk/Friar/Troubadour, `basecost` under 10000) then read as 9,970-9,990 gold,
    so the payback test could never pass and the nation never scouted at all.
    """
    from dominions.agent.tactics.pricing import gold_costs

    prices = gold_costs(gamedata_db)
    priced = []
    for (unit_id,) in con.execute(
        "SELECT b.id FROM fort_leader_types_by_nation f JOIN BaseU b ON b.id = f.monster_number "
        "WHERE f.nation_number = ? AND b.stealthy IS NOT NULL AND b.stealthy != ''",
        (nation_id,),
    ):
        try:
            uid = int(unit_id)
        except (TypeError, ValueError):
            continue  # a malformed id is skipped, never guessed at
        if uid in prices:
            priced.append((float(prices[uid]), uid))
    if not priced:
        return None
    gold, uid = min(priced)
    return (uid, gold)


def scout_source(
    fort_type: tuple[int, float] | None,
    capital_id: int | None,
    province_commanders: dict,
    stealthy_types: set[int],
    *,
    store=None,
    refusals: list | None = None,
) -> tuple[tuple[int, float] | None, list[int]]:
    """(scout_type, sites) -- ANY stealthy commander we can actually buy, not only the fort's.

    User 2026-09-16: "a scout can be any Indy with a stealth ability". A conquered province
    recruits its own people's commanders (agent/tactics/poptypes.py), and the verified rosters
    include the 35-gold Scout (426) -- cheaper than most nations' own stealthy fort leader
    (Ulm's Spy is 80) and, because every province holds its own commander-point queue, an
    extra scout a turn rather than one more bid for the capital's single slot.

    Only VERIFIED province commander types reach here (`province_commanders`); an unverified
    id killed the host. `sites` is empty when the fort's own type is the cheapest, which
    leaves the demand exactly as it was.

    CHEAPER IS NOT BOUGHT. A price is a proposal; a unit standing in our army is the purchase.
    A province type that has been asked for `SITE_DELIVERY_PATIENCE` times and has never once
    arrived (`delivery_record`) is refused here and the fort's own type is used instead, so a
    source that does not deliver can no longer retire the one that does. The refusal is
    recorded in `refusals` -- it is never silent -- and it is only taken when there IS a fort
    type to fall back on: refusing the only source we have would buy nothing.
    """
    sites_of: dict[int, set[int]] = {}
    prices: dict[int, float] = {}
    for pid, offers in (province_commanders or {}).items():
        for uid, gold in offers or ():
            if int(uid) not in stealthy_types:
                continue
            sites_of.setdefault(int(uid), set()).add(int(pid))
            prices[int(uid)] = float(gold)
    if fort_type is not None:
        # The fort's own price is the national recruitment menu's; a province offering the
        # same type only adds a queue, never a cheaper one.
        prices[int(fort_type[0])] = float(fort_type[1])
    if not prices:
        return None, []
    fort_uid = int(fort_type[0]) if fort_type is not None else None
    uid = fort_uid
    for candidate in sorted(prices, key=lambda u: (prices[u], u)):
        if candidate == fort_uid or fort_uid is None:
            uid = candidate                  # the fort's own type, or the only source there is
            break
        arrived, asks = delivery_record(store, candidate)
        if arrived or asks < SITE_DELIVERY_PATIENCE:
            uid = candidate
            break
        if refusals is not None:
            refusals.append({
                "unit_id": candidate,
                "gold": prices[candidate],
                "applied_recruit_orders": asks,
                "sites": sorted(sites_of.get(candidate, set())),
                "fallback_unit_id": fort_uid,
                "why": f"type {candidate} was recruited {asks} time(s) at province sites and not "
                       f"one has ever stood in our army; the fort's own type {fort_uid} is asked "
                       "for instead",
            })
    sites = sorted(sites_of.get(uid, set()))
    if sites and fort_type is not None and int(fort_type[0]) == uid and capital_id is not None:
        sites = sorted(set(sites) | {int(capital_id)})
    return (uid, prices[uid]), sites


def scouts_of(obs, stealthy_types: set[int], pretender_types: set[int] | None = None) -> list[dict]:
    """Our stealthy commanders (a Spy, a Scout) -- never the god."""
    return [
        u
        for u in obs.units
        if u.get("nation") == obs.nation_id
        and u.get("is_commander")
        and (u.get("current_hp", 1) or 0) > 0
        and not u.get("is_pretender")
        and int(u.get("type_id") or 0) in stealthy_types
        and int(u.get("type_id") or 0) not in (pretender_types or set())
    ]


def reach(scout, start, back, neighbours, provinces, budget, nation) -> int:
    """The FARTHEST province on the shortest path to the gap this scout can pay for this turn.

    Plain English: the route is already known -- `back` is the hop distance to the gap from
    every province -- and a scout is not limited to one province a turn. It has a map-move
    allowance in points, and each province it crosses costs it half a step out and half a
    step in (`agent/movement.step_cost`). So walk the route while the allowance lasts and
    stop on the last province it can pay to stand in.

    Measured, v12-round24..28 (twenty games, `order_audit` joined to each game's own map and
    the roster standing at the source): the fleet issued 6,070 sneaks holding 100,682 points
    of map move and spent 89,253 of them -- and in 72 of those turns a scout could have paid
    for a second province, priced at the worst case, and was sent one. Armies are a different
    story and are not touched here: 1,550 marches, 13 with a second hop to spare, because an
    army moves at its slowest unit's speed and ours are armoured infantry.

    Every hop is one of `neighbours`' edges, which the caller has already filtered through
    `movement.refusal` for THIS scout, so water, habitat and border rules hold at every hop
    and not only at the first. An unknown terrain or owner prices as unaffordable and the
    walk stops there rather than guessing.
    """
    from dominions.agent.movement import step_cost

    spent, here, farthest = 0.0, start, start
    while True:
        nxt = min((n for n in neighbours.get(here, []) if n in back and back[n] < back[here]),
                  key=lambda n: back[n], default=None)
        if nxt is None or nxt not in provinces:
            return farthest
        cost = step_cost(provinces[here], provinces[nxt], nation, stealth=True)
        if cost is None or spent + cost > budget:
            return farthest
        spent, here, farthest = spent + cost, nxt, nxt


def assign(
    obs, gaps: list[dict], scouts: list[dict], traits=None, *, priority_targets=()
) -> list[tuple[dict, dict, int, int]]:
    """[(scout, gap, next_hop, steps)] -- each scout to the gap with the best score per step
    from where it stands; a gap serves one scout. A scout already standing on a gap looks past it.

    `next_hop` is as far along that path as this turn's map move actually reaches (`reach`),
    not automatically the neighbour: a scout with the points for two provinces is sent two.
    `steps` stays the true hop distance to the gap, so the valuation this feeds is unchanged.
    """
    from dominions.agent.movement import march_budget, refusal

    provinces = {p["province_id"]: p for p in obs.provinces}
    taken: set[int] = set()
    out = []
    for s in scouts:
        neighbours = {
            pid: [
                n
                for n in p.get("neighbours", [])
                if n in provinces and not refusal([s], p, provinces[n], traits or {})
            ]
            for pid, p in provinces.items()
        }
        here = int(s.get("province") or 0)
        dist = distances_from({here}, neighbours, limit=8)
        best, best_v = None, 0.0
        for g in gaps:
            pid = g["province"]
            if pid in taken or pid == here or pid not in dist:
                continue
            v = g["score"] / dist[pid]
            if g["province"] in priority_targets:
                v += max(1.0, abs(float(g["score"])))
            if v > best_v:
                best, best_v = g, v
        if best is None:
            continue
        # the first step of a shortest path: a neighbour of `here` one step closer to the gap
        reverse = {pid: [] for pid in neighbours}
        for pid, adjacent in neighbours.items():
            for n in adjacent:
                reverse[n].append(pid)
        back = distances_from({best["province"]}, reverse, limit=8)
        hop = min(
            (n for n in neighbours.get(here, []) if n in back), key=lambda n: back[n], default=None
        )
        if hop is None:
            continue
        # AS FAR AS THE TURN REACHES, not automatically the neighbour. A budget we cannot
        # prove (armour, see `movement.march_budget`) leaves the single hop exactly as it was.
        budget = march_budget(int(s.get("type_id") or 0), traits or {})
        if budget is not None and here in back and here in provinces:
            farthest = reach(s, here, back, neighbours, provinces, budget, obs.nation_id)
            # `reach` returning where it started means this turn cannot even pay for the
            # first half-step pair under the worst-case price; the existing hop stands.
            if farthest != here:
                hop = farthest
        taken.add(best["province"])
        out.append((s, best, hop, dist[best["province"]]))
    return out


def scout_orders(obs, ctx, gaps: list[dict], scouts: list[dict]) -> list[ProposedOrder]:
    priority_targets = _priority_targets(obs, ctx)
    # Once a scout reaches the active campaign/throne target it stays hidden
    # there for the next report instead of wandering to another gap.
    retained = [s for s in scouts if int(s.get("province") or 0) in priority_targets]
    active = [s for s in scouts if s not in retained]
    orders = [
        ProposedOrder(
            method="set_map_order",
            commander_iid=int(s["instance_id"]),
            args={"order_code": 74, "arg": 0},
        )
        for s in retained
    ]
    occupied_targets = {int(s.get("province") or 0) for s in retained}
    for s, g, hop, steps in assign(
        obs,
        [g for g in gaps if g.get("province") not in occupied_targets],
        active,
        ctx.features.get("movement_traits"),
        priority_targets=priority_targets,
    ):
        # ONE STEP EARNS ONE SHARE. The knowledge lands on arrival, so a step toward a gap
        # `steps` away claims 1/steps of the gap's value (still discounted by `turns=steps`).
        # Before 2026-09-12 every step re-claimed the WHOLE gap: a single sneak averaged 673
        # gold-eq (max 3,621) on the ledger -- nine provinces -- and outbid marches
        # (experiments/2026-09-11-offpolicy-audit, finding 4).
        share = float(g["score"]) / max(1, int(steps))
        val = V.value(
            ctx,
            share,
            "knowledge",
            f"scout {s['instance_id']} sneaks {s.get('province')}->{hop} toward {g['province']} "
            f"({g['why']}; {steps} step(s); 1/{max(1, int(steps))} of {g['score']:.0f} gold-eq of decisions)",
            turns=steps,
            changes={},
        )
        orders.append(
            ProposedOrder(
                method="sneak",
                commander_iid=int(s["instance_id"]),
                args={"destination": int(hop)},
                valuation=val,
            )
        )
    return orders


def reconnaissance_gaps(obs, ctx, gaps: list[dict], scouts: list[dict], *, store=None) -> list[dict]:
    """Add only current campaign objectives lacking a scout on station.

    A fresh report can resolve the target's tactical uncertainty even when the
    ordinary gap ranker considers the province sighted.  The increment is one
    bounded border-information share of the existing province value, not a new
    value for every route province.
    """
    from dominions.agent.beliefs.gaps import DEFAULT_PROVINCE_GOLD, SHARE_ENEMY_BORDER

    priority = _priority_targets(obs, ctx)
    stationed = {int(s.get("province") or 0) for s in scouts}
    existing = {int(g.get("province")) for g in gaps if g.get("province") is not None}
    values = {}
    store = store or (getattr(ctx, "features", {}) or {}).get("beliefs")
    if store is not None:
        values = {
            int(row["province"]): float(row.get("value_gold") or 0)
            for row in store.read("belief_province_value", turn=obs.turn)
        }
    result = list(gaps)
    for target in sorted(priority - stationed - existing):
        base = values.get(target, DEFAULT_PROVINCE_GOLD)
        result.append(
            {
                "province": target,
                "score": max(1.0, base * SHARE_ENEMY_BORDER),
                "gold": base,
                "dist": None,
                "why": "active campaign objective needs current reconnaissance",
            }
        )
    return sorted(result, key=lambda row: -float(row.get("score", 0)))


def _priority_targets(obs, ctx) -> set[int]:
    """Current-turn campaign/throne targets that need reconnaissance."""
    features = getattr(ctx, "features", {}) or {}
    targets: set[int] = set()
    for key in ("trajectory", "campaign_focus"):
        value = features.get(key) or {}
        if value.get("turn") != getattr(obs, "turn", None):
            continue
        for field in ("goal_provinces",):
            try:
                targets.update(int(pid) for pid in (value.get(field) or ()))
            except (TypeError, ValueError):
                pass
        objective = value.get("throne_objective") or {}
        try:
            if (
                objective.get("turn") in (None, getattr(obs, "turn", None))
                and objective.get("province") is not None
            ):
                targets.add(int(objective["province"]))
        except (TypeError, ValueError):
            pass
    return targets


def scout_demand(
    gaps: list[dict],
    scouts: list[dict],
    scout_type: tuple[int, float] | None,
    *,
    scouts_max: int | None = SCOUTS_MAX,
    payback: float = SCOUT_PAYBACK,
) -> dict | None:
    """A demand for one more scout when the gaps beyond the scouts we have are worth it."""
    if scout_type is None or (scouts_max is not None and len(scouts) >= scouts_max):
        return None
    unassigned = gaps[len(scouts) :]
    if not unassigned:
        return None
    uid, gold = scout_type
    if unassigned[0]["score"] < payback * gold:
        return None
    return {
        "purpose": "scout",
        "units": {int(uid): 1},
        "gold_each": float(gold),
        "value": float(unassigned[0]["score"]),
        "why": f"{len(unassigned)} gap(s) with no scout; best worth {unassigned[0]['score']:.0f} gold-eq vs {gold:.0f} gold",
    }
