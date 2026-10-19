"""Laboratories for the forts we already hold.

A fort lets a province recruit national TROOPS; recruiting MAGES there needs a
LABORATORY as well (Dominions 6 manual, Buildings). Without one a fort is a
barracks, and the whole magic lane is capped at whatever the capital can hire.

Until now the only route to a lab order was the magic lane: `local_mage_labs`
and `tactics/laboratories` both require a spare MAGE, and `fort_lab_builders`
then WALKS that mage to the site before it may build. Measured on the live
`v12-round7` batch of `dominions_ulm_ma.191` (read-only, 2026-09-16): board
g000 issued 27 build-fort orders and 4 build-lab orders in 53 turns, g001 27
and 3 in 67 turns. The magic lane offered a lab candidate on only 9 turns of
g000 and 15 of g001 -- one site at a time, each costing two to five turns of
mage travel -- and in g001 eight of those fifteen were refused for money,
because the magic lane is fourth in the allocator's expansion priority.

Neither constraint is real. `formats/province_orders.build_lab_order` is an
ordinary commander order (only the TEMPLE needs a sacred unit), and the client
offers it in the capital or in any province that already holds a fort. So a
commander ALREADY STANDING in an un-labbed fort can raise the laboratory this
turn, with no travel and no mage -- normally the very commander who just
finished building that fort.

This module proposes exactly those zero-travel labs, one per site, so the
economy lane can claim and fund them next to the forts that created the need.
Nothing here invents a fort, moves anyone, or credits a research return: a lab
is a stated recruitment PREREQUISITE, priced at its 600 gold.

AFFORDABILITY IS THE FOLLOW-ON COST, NOT THE 600 GOLD (user direction,
2026-09-16: "the number of labs should be guided by the amount of gold we have
-- we need the gold available to buy the mages AND keep their upkeep"). A lab
buys nothing by itself; its whole return is the mage hired in it, and that mage
costs gold once to recruit and gold EVERY TURN thereafter (Dom6 manual p24:
recruitment gold / 15, or / 30 sacred). A lab raised in a treasury that cannot
also pay for the cheapest caster on our own menu is 600 gold of empty building.

Measured on the finished `v12-round8` batch of `dominions_ulm_ma.191`
(read-only, 2026-09-16), pricing every non-summoned body we owned by that rule:

    board  turn  income  standing upkeep  free income  treasury
    g000     60    2404             1299         1105      1335
    g000     80    2226             1773          453       556
    g000    100    1086             1482         -396         0
    g002    100    2457             1893          564        40
    g003    120    2330              998         1332      1159

So the two real constraints are different sizes and BOTH belong here. The
recurring one is slack through the middle game -- a Master Smith costs 185 gold
to hire and 12.3 gold a turn to keep, against 450-1300 gold of free income --
and it bites where the empire is actually failing (g000 turn 100: free income
NEGATIVE, treasury zero, and a 600-gold lab there would have been burned). The
up-front one bites often: from turn 40 the treasury routinely sits near 1500
with everything else claiming it, so a purse that clears 600 need not clear 785.

This gate therefore defers a site, never refuses it forever, when either is
short, and both refusals name the number that was short. It does NOT fight the
ordinal spending tiers (PR #1444, mages funded before forts and labs): those
order claims that have already been made, while this decides whether the lab
claim is worth making. Nothing here reserves or spends the mage's gold -- the
lab still claims exactly its own 600.

WAITING FOR A COMMANDER TO WANDER IN IS NOT A PLAN (user direction, 2026-09-16:
"with that much money we need a lab in every place we have a fort to recruit
mages as fast as possible... anytime we have more than 1K gold on hand, make
sure we have maxed out labs and are recruiting mages every turn"). The
zero-travel rule above is a convenience, not a policy: a fort where no idle
commander happens to stand is skipped, silently, EVERY turn, forever.

Measured over all 31 stored `v12-round*` games of `dominions_ulm_ma.191`
(read-only, 2026-09-16; 3,677 recorded turns), a laboratory was ordered on 7.5%
of turns, and that rate does NOT rise with money:

    treasury            turns   share   a lab was ordered on
    >= 600 (the lab)     2670   72.6%                   7.5%
    >= 1000 (the user's  2174   59.1%                   8.8%
            own number)
    >= 2000              1356   36.9%                  11.4%
    >= 5000               693   18.8%                   9.1%
    >= 10x income         121    3.3%                   5.8%

A gold constraint would show a rate climbing toward certainty as the treasury
grows. It is flat. The 1,000-gold floor the user named is real money sense but
it was never what stopped us: three turns in five already cleared it. On the
live `v12-round11/g000` the treasury went 33,000 -> 46,000 between turns 49 and
63 with eighteen fort orders placed, seven lab orders ever, and none after turn
49. The binding constraint is the ON-SITE COMMANDER, not the purse.

So a second pass now DISPATCHES a builder. Every fort the first pass left for
want of a body is offered the nearest free non-researching commander who can
reach it over our own land, routed exactly the way `fort_investment` routes a
fort builder (`movement.refusal` + `tactics/collector._path`, and the same
`recruit_leadership_gate` check so leaving never strands troops). This is NOT
the old magic-lane route (`fort_lab_builders`) re-prioritised: that one walks a
MAGE, taking him off research, and spends the magic lane's fourth-priority
share -- which is exactly why it delivered 3-4 labs a game. Building a lab is an
ordinary commander order, so an ordinary commander should walk.

There is deliberately NO new money test and no "gold is abundant" mode (user
direction, 2026-09-16: *"I think we are making this lab fix too complicated for
a simple heuristic... a lab is just another thing worth spending on"*). A walked
lab asks the SAME question as a zero-travel one -- can the purse pay for the lab
and the cheapest caster that will stand in it, and does income still carry that
mage's upkeep (PR #1461) -- and then goes to the allocator as the same
`lab:<province>` claim at `TIER_INFRASTRUCTURE`, competing for one purse against
the forts, temples, mercenaries and recruits beside it, one rank BELOW PR #1444's
`TIER_MAGE` so it can never front-run the mage recruiting it exists to enable.
The travel costs a commander's turns, not gold, and it needs no separate gate:
the claim is re-priced every turn, so a walk the empire stops being able to
afford simply stops being funded, and the commander stands still.
"""

from dominions.agent.fort_infrastructure import assess
from dominions.formats.province_orders import BUILDING_GOLD


def _caster_prices(ctx):
    """{type_id: recruitment gold} for every caster our own menu offers this turn.

    The menu (`ctx.features["recruitable"]`, set before any lane spends) is the
    real offer with the real price; the gamedata oracle only says which of those
    types casts. Empty when either is missing -- never a guessed price.
    """
    import sqlite3
    from pathlib import Path

    from dominions.agent.beliefs.mages import PATHS

    db = ctx.features.get("gamedata_db")
    offers = ctx.features.get("recruitable") or []
    if not db or not Path(str(db)).exists() or not offers:
        return {}
    con = sqlite3.connect(Path(str(db)).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        casters = set()
        for (uid,) in con.execute(
            "SELECT id FROM BaseU WHERE "
            + " OR ".join(f"CAST(COALESCE(NULLIF({p}, ''), 0) AS INTEGER) > 0" for p in PATHS)
        ):
            try:
                casters.add(int(uid))
            except (TypeError, ValueError):
                continue
    finally:
        con.close()
    out = {}
    for uid, cost in offers:
        try:
            uid, cost = int(uid), float(cost)
        except (TypeError, ValueError):
            continue
        if uid in casters and cost > 0:
            out[uid] = cost
    return out


def _standing_upkeep(obs, ctx):
    """Gold per turn the standing roster already costs us, priced from the rules.

    A SUMMONED body is the one thing that is free: the manual charges gold
    maintenance on the rest, whether we hired it, inherited it with a province or
    bought it as a mercenary company. `agent/beliefs/army_composition.py` already
    owns the summon/not-summon split from the gamedata oracle, so it is read from
    there rather than re-derived, and mounts are excluded there for the same
    reason `agent/deployment.py` excludes them: a steed is not a second body.
    Returns None when the oracle is unavailable -- an unpriceable roster is
    reported as unknown, never as zero.
    """
    from dominions.agent.beliefs.army_composition import summoned_types
    from dominions.agent.recruit_upkeep import quote
    from dominions.agent.tactics.pricing import gold_costs

    db = ctx.features.get("gamedata_db")
    if not db:
        return None
    free = summoned_types(str(db))
    prices = gold_costs(str(db))
    per_type, total, counted = {}, 0.0, 0
    for unit in obs.units:
        if unit.get("nation") != obs.nation_id or unit.get("is_mount"):
            continue
        try:
            type_id = int(unit.get("type_id"))
        except (TypeError, ValueError):
            continue
        if type_id in free:
            continue
        if type_id not in per_type:
            per_type[type_id] = quote(str(db), type_id, prices.get(type_id, 0))
        priced = per_type[type_id]
        if priced is None:
            continue
        total += priced["gold_per_turn"]
        counted += 1
    return {"gold_per_turn": round(total, 2), "units_priced": counted,
            "basis": "every own non-summoned body at Dom6 manual p24 maintenance on its rules price",
            "scope": ("marginal planning estimate, not the host's charge: summons and mounts are "
                      "excluded, the pretender and heroes are counted though they cost nothing, "
                      "and nothing is rounded the way the engine rounds")}


def sustainment(obs, ctx):
    """Can the economy hire and KEEP one more mage? The numbers, or why they are unknown.

    This answers only the marginal question a lab asks: ONE more caster, of the
    cheapest type our own menu offers. `assessed` False means an input was
    missing, and an unknown is never read as a yes or a no -- the caller says
    what it does about that.
    """
    state = obs.nation_state or {}
    income = state.get("income")
    out = {"turn": getattr(obs, "turn", None), "assessed": False}
    prices = _caster_prices(ctx)
    if not prices:
        return {**out, "reason": "our own menu offers no priced caster this turn"}
    unit_id = min(prices, key=lambda uid: (prices[uid], uid))
    recruit_gold = prices[unit_id]
    from dominions.agent.recruit_upkeep import quote

    priced = quote(str(ctx.features.get("gamedata_db")), unit_id, recruit_gold)
    if priced is None:
        return {**out, "cheapest_caster": unit_id, "recruit_gold": recruit_gold,
                "reason": "the maintenance rule does not apply to this record"}
    standing = _standing_upkeep(obs, ctx)
    if standing is None or not isinstance(income, (int, float)):
        return {**out, "cheapest_caster": unit_id, "recruit_gold": recruit_gold,
                "mage_upkeep": priced["gold_per_turn"],
                "reason": ("the nation's income was not read this turn"
                           if standing is not None else
                           "the roster cannot be priced without the gamedata oracle")}
    free = float(income) - standing["gold_per_turn"]
    return {**out, "assessed": True, "cheapest_caster": unit_id,
            "recruit_gold": recruit_gold, "mage_upkeep": priced["gold_per_turn"],
            "income": float(income), "standing_upkeep": standing["gold_per_turn"],
            "units_priced": standing["units_priced"], "free_income": round(free, 2),
            "basis": "cheapest caster our menu offers, against income less the recruited roster's maintenance",
            "scope": "one marginal mage per new laboratory; not a forecast of the whole magic lane's spending"}


def _may_depart(obs, ctx, builder, departing):
    """May this commander walk away without stranding the troops he stands with?

    The same question `fort_investment` asks of a routed fort builder, asked the
    same way: no local troops at all is a yes; otherwise this turn's leadership
    evidence must say the province still has compatible capacity once he and
    every other commander already leaving are gone. Stale or missing evidence is
    a NO -- an unanswerable question is never read as permission.
    """
    from dominions.agent.recruit_leadership_context import current_inputs
    from dominions.agent.recruit_leadership_gate import authorize

    province = builder["province"]
    local = [
        u
        for u in obs.units
        if u.get("nation") == obs.nation_id
        and u.get("province") == province
        and not u.get("is_commander")
        and not u.get("is_mount")
        and u.get("current_hp", 0) > 0
    ]
    if not local:
        return True
    evidence = ctx.features.get("recruitment_leadership") or {}
    if evidence.get("turn") != getattr(obs, "turn", None):
        return False
    orders = [
        dict(method="move", commander_iid=iid, args={"destination": None})
        for iid in {*departing, builder["instance_id"]}
    ]
    leaders, existing = current_inputs(
        obs,
        orders,
        capacities=evidence.get("capacities", {}),
        requirements_by_type=evidence.get("requirements_by_type", {}),
        led_squads=ctx.features.get("led_squads"),
    )
    return bool(
        authorize(province, obs.turn, leaders, existing.get(province, []), [])["allowed"]
    )


def _free_commanders(obs, ctx, own, busy, casters, orderable):
    """Commanders nobody is using, standing on our own land, who lead no troops.

    A commander with soldiers assigned to him is a field unit, not a spare pair
    of hands; `fort_investment` excludes him from fort building for the same
    reason and this reuses that test rather than restating it differently.
    """
    units = [
        u for u in obs.units if u.get("nation") == obs.nation_id and u.get("current_hp", 0) > 0
    ]
    occupied = {
        (u.get("province"), u.get("squad_id"))
        for u in units
        if not u.get("is_commander") and not u.get("is_mount") and u.get("squad_id") is not None
    }
    led = ctx.features.get("led_squads")
    return [
        u
        for u in units
        if u.get("is_commander")
        and u.get("province") in own
        and u["instance_id"] not in busy
        and u["instance_id"] not in casters
        and (orderable is None or u["instance_id"] in orderable)
        and not any(
            (u["province"], sid) in occupied
            for sid in (
                led.get(u["instance_id"], led.get(str(u["instance_id"]), []))
                if led is not None
                else u.get("squads", [])
            )
        )
    ]


def _dispatch(obs, ctx, own, sites, builders, threats):
    """(province, builder, path) for each labless fort, nearest free builder first.

    One builder per site and one site per builder. Routes run over provinces we
    own and skip any province an enemy was sighted in, exactly as the fort lane
    and `fort_lab_builders` route theirs. Ordering by path length is what keeps a
    dispatch STABLE across turns: the commander already walking toward a site is,
    next turn, the nearest one to it, so he is chosen again rather than swapped
    for someone else and nobody ever arrives.
    """
    from dominions.agent.movement import refusal
    from dominions.agent.tactics.collector import _path

    traits = ctx.features.get("movement_traits") or {}
    reachable = {pid for pid in own if pid not in threats}
    pairs = []
    for builder in builders:
        if builder["province"] in threats:
            continue
        adj = {
            pid: [
                n
                for n in (row.get("neighbours") or [])
                if n in reachable and not refusal([builder], row, own[n], traits)
            ]
            for pid, row in own.items()
        }
        for pid in sites:
            if pid in threats:
                continue
            path = _path(builder["province"], pid, adj, reachable)
            if path and len(path) > 1:
                pairs.append((len(path), pid, builder["instance_id"], builder, path))
    chosen, taken_sites, taken_builders = [], set(), set()
    for _distance, pid, iid, builder, path in sorted(pairs, key=lambda row: row[:3]):
        if pid in taken_sites or iid in taken_builders:
            continue
        if not _may_depart(obs, ctx, builder, taken_builders):
            continue
        taken_sites.add(pid)
        taken_builders.add(iid)
        chosen.append((pid, iid, path))
    return chosen


def propose_batch(obs, ctx, *, gold_reserve=0.0, committed_gold=0.0, exclude_builders=()):
    """Every laboratory an on-site commander can start THIS turn, cheapest site first.

    `committed_gold` is money the caller has already spent this turn (forts, for
    example); `exclude_builders` are commanders it has already ordered. Both are
    how the economy lane keeps one purse and one commander roster across the two
    building batches.
    """
    exclude_builders = set(exclude_builders)
    own = {
        p["province_id"]: p
        for p in obs.provinces
        if p.get("owner") == obs.nation_id and not p.get("untagged")
    }
    infrastructure = assess(obs)
    ctx.features["fort_mage_infrastructure"] = infrastructure
    census = {
        "turn": getattr(obs, "turn", None),
        "lab_jobs": len(infrastructure["lab_jobs"]),
        "forts_with_labs": len(infrastructure["forts_with_labs"]),
        "site_refusals": {},
        "proposed": [],
    }
    ctx.features["lab_investment_census"] = census
    gold = (obs.nation_state or {}).get("gold")
    if not isinstance(gold, (int, float)):
        census["refused"] = "the treasury is unreadable"
        return []
    purse = float(gold) - float(committed_gold) - float(gold_reserve)
    census["gold_after_commitments"] = purse
    cost = float(BUILDING_GOLD["lab"])
    # What the lab really commits us to, beyond its own 600 gold: the mage that
    # will stand in it. Unknown inputs leave the gate INACTIVE and say so, rather
    # than silently blocking every lab on a missing price.
    money = sustainment(obs, ctx)
    census["sustainment"] = money

    orderable = ctx.features.get("orderable")
    busy = {
        order.commander_iid
        for result in ctx.lane_results.values()
        for order in result.chosen_orders()
        if order.commander_iid is not None
    } | exclude_builders
    busy.update(
        iid
        for project in ((obs.nation_state or {}).get("fort_projects") or [])
        for iid in project.get("builder_ids", [])
    )
    store = ctx.features.get("beliefs")
    # A researcher's duty belongs to the magic lane, which prices it. This batch
    # only ever spends a commander nobody else is using.
    casters = (
        {row["instance_id"] for row in store.read("belief_mage", turn=obs.turn)}
        if store is not None
        else set()
    )
    here = {}
    for unit in obs.units:
        if (
            unit.get("nation") != obs.nation_id
            or not unit.get("is_commander")
            or unit.get("current_hp", 0) <= 0
        ):
            continue
        here.setdefault(unit.get("province"), []).append(unit["instance_id"])

    def refuse(pid, why):
        census["site_refusals"][pid] = why

    def unaffordable(wanted):
        """Why the purse cannot carry `wanted` labs, or None when it can.

        The tests are exactly PR #1461's, unchanged; they are gathered here only
        so the dispatch pass asks the SAME question as the zero-travel pass and
        cannot drift away from it. A walked lab is not a different purchase.
        """
        if purse < cost * wanted:
            return f"a lab costs {cost:.0f} above the reserve; the purse is short"
        if not money["assessed"]:
            return None
        staffed = (cost + money["recruit_gold"]) * wanted
        if purse < staffed:
            return (
                f"not yet: the purse {purse:.0f} covers the lab but not the "
                f"{money['recruit_gold']:.0f}-gold mage that must staff it "
                f"({staffed:.0f} needed for {wanted})"
            )
        if money["free_income"] < money["mage_upkeep"] * wanted:
            return (
                f"not yet: income {money['income']:.0f} already carries "
                f"{money['standing_upkeep']:.0f} of roster upkeep, leaving "
                f"{money['free_income']:.0f} a turn -- short of the "
                f"{money['mage_upkeep'] * wanted:.1f} another mage would cost to keep"
            )
        return None

    plans = []
    unstaffed = []
    for job in infrastructure["lab_jobs"]:
        pid = job["province"]

        # A fort still under construction is a legal lab site: measured on a
        # stored game (board g000 of this A/B, province 29), a lab ordered on
        # turn 38 read present on turn 39 while the fort itself only completed on
        # turn 41. `assess` emits a job only for a standing or a paid-for fort,
        # so this never orders a lab in open country.
        if job["blocked_by_siege"]:
            refuse(pid, "the province is under siege")
            continue
        if pid not in own:
            refuse(pid, "no current owned province record")
            continue
        short = unaffordable(len(plans) + 1)
        if short:
            refuse(pid, short)
            continue
        candidates = [
            iid
            for iid in sorted(here.get(pid, []))
            if iid not in busy
            and iid not in casters
            and (orderable is None or iid in orderable)
        ]
        if not candidates:
            refuse(pid, "no free non-researching commander stands in this fort")
            unstaffed.append(pid)
            continue
        builder = candidates[0]
        busy.add(builder)
        plans.append(
            {
                "province": pid,
                "builder": builder,
                "gold": cost,
                "purpose": f"lab:{pid}",
                "basis": (
                    "owned fort observed without a laboratory; mage recruitment there is "
                    "blocked until one stands. Built on the spot by a commander already "
                    "present, so no travel and no research turn is spent"
                ),
                "path": [pid],
            }
        )
    # SECOND PASS: the forts nobody happened to be standing in. These are the
    # ones that were skipped every turn forever, and they are the whole reason a
    # treasury can climb past 40,000 beside eleven labless forts.
    census["unstaffed_sites"] = list(unstaffed)
    if unstaffed:
        short = unaffordable(len(plans) + 1)
        if short:
            census["dispatch"] = {"sent": [], "refused": short}
            for pid in unstaffed:
                refuse(pid, short)
        else:
            threats = set(ctx.features.get("threats") or ())
            builders = _free_commanders(obs, ctx, own, busy, casters, orderable)
            census["dispatch"] = {"commanders_considered": len(builders), "sent": []}
            settled = set()
            for pid, builder, path in _dispatch(obs, ctx, own, unstaffed, builders, threats):
                short = unaffordable(len(plans) + 1)
                if short:
                    break
                busy.add(builder)
                settled.add(pid)
                census["site_refusals"].pop(pid, None)
                census["dispatch"]["sent"].append(
                    {"province": pid, "builder": builder, "travel_turns": len(path) - 1}
                )
                plans.append(
                    {
                        "province": pid,
                        "builder": builder,
                        "gold": cost,
                        "purpose": f"lab:{pid}",
                        "path": path,
                        "basis": (
                            "owned fort observed without a laboratory and nobody standing in "
                            f"it; the nearest free non-researching commander walks the "
                            f"{len(path) - 1} province(s) there over our own land. Building a "
                            "lab is an ordinary commander order, so no mage leaves research"
                        ),
                    }
                )
            if short:
                for pid in unstaffed:
                    if pid not in settled:
                        refuse(pid, short)
            else:
                for pid in unstaffed:
                    if pid not in settled:
                        refuse(pid, "no free commander can reach this fort over land we own")
    census["proposed"] = [
        {"province": p["province"], "builder": p["builder"], "travel_turns": len(p["path"]) - 1}
        for p in plans
    ]
    return plans
