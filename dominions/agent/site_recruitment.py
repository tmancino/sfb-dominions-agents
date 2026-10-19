"""Funded commander demands using independent current province queues."""

import math

from dominions.agent.queue_capacity import current_queues
from dominions.agent.types import ProposedOrder, Reason


def _point_budget(ctx, turn, province_id):
    evidence = ctx.features.get("commander_recruitment_points") or {}
    if evidence.get("turn") != turn:
        return None
    sites = evidence.get("sites") or {}
    site = sites.get(province_id, sites.get(str(province_id)))
    if not isinstance(site, dict):
        return None
    pool = site.get("points_per_turn")
    carry = site.get("carried_points", site.get("carried_commander_points"))
    queued = site.get("queued_remaining_points")
    if any(type(v) is not int or v < 0 for v in (pool, carry)):
        return None
    if not isinstance(queued, list) or any(type(v) is not int or v < 0 for v in queued):
        return None
    return max(0, carry + pool - sum(queued))


def _point_capacity(ctx, turn, province_id, unit_id):
    """Current native commander-point room for one site/type.

    ``None`` means current point evidence is unavailable; numeric zero is a
    same-turn completion refusal. A numeric result can be a lower bound when
    the fort type is unknown, not an exact maximum. This uses decoded
    commander points, never BaseU ``rpcost`` (a troop-resource field that may
    carry a 10000 flag).
    """
    evidence = ctx.features.get("commander_recruitment_points") or {}
    rule = (evidence.get("types") or {}).get(unit_id,
            (evidence.get("types") or {}).get(str(unit_id)))
    available = _point_budget(ctx, turn, province_id)
    if available is None or not isinstance(rule, dict):
        return None
    points = rule.get("points")
    if type(points) is not int or points <= 0:
        return None
    return available // points


def mage_sites(obs, ctx, unit_id=None):
    from dominions.agent.commander_completion import unrest_blocked_provinces

    needs_temple = True
    fort_recruitable = True
    if unit_id is not None and ctx.features.get("gamedata_db"):
        import sqlite3
        from pathlib import Path

        with sqlite3.connect(Path(ctx.features["gamedata_db"]).resolve().as_uri() + "?mode=ro", uri=True) as con:
            tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            columns = {row[1] for row in con.execute("PRAGMA table_info(BaseU)")}
            if "holy" in columns:
                row = con.execute("SELECT holy FROM BaseU WHERE id=?", (unit_id,)).fetchone()
                if row is not None and str(row[0] or "").strip() in {"", "0", "1"}:
                    needs_temple = str(row[0] or "").strip() == "1"
            # A capital offer does not establish permission at every other fort.
            fort_recruitable = False
            if "fort_leader_types_by_nation" in tables:
                fort_recruitable = con.execute(
                    "SELECT 1 FROM fort_leader_types_by_nation WHERE CAST(nation_number AS INTEGER)=? "
                    "AND CAST(monster_number AS INTEGER)=?", (obs.nation_id, unit_id)
                ).fetchone() is not None
    local_sites = {
        int(pid) for pid, offers in (ctx.features.get("province_commanders") or {}).items()
        if unit_id is not None and any(uid == unit_id for uid, _ in offers)
    }
    capital_offer = not local_sites or any(
        uid == unit_id for uid, _ in ctx.features.get("recruitable") or []
    )
    capital = (obs.nation_state or {}).get("capital_id")
    blocked = unrest_blocked_provinces(obs)
    queues = current_queues(obs, ctx.features.get("prepared_recruitment") or {})
    return [
        p["province_id"]
        for p in sorted(obs.provinces, key=lambda p: p["province_id"])
        if p.get("owner") == obs.nation_id
        and (p.get("has_fort") is True or p["province_id"] in local_sites)
        and p.get("has_lab") is True
        and (not needs_temple or (p.get("has_temple") is True
                                 and p.get("temple_observation_turn") == obs.turn))
        and (fort_recruitable or (capital_offer and p["province_id"] == capital)
             or p["province_id"] in local_sites)
        # Candidate eligibility is not a promise of same-turn completion.
        # Missing unrest must not suppress all demand from equipped forts.
        and p["province_id"] not in blocked
        and not p.get("under_siege")
        and not p.get("recruitment_blocked")
        and queues.get(p["province_id"], queues.get(str(p["province_id"]), {})).get("commanders")
        == 0
    ]


def demand_orders(obs, ctx, *, transport_bids=(), transport_budget=0):
    budget = ctx.features.get("budget")
    orders = []
    trace = []
    used = set()
    queues = current_queues(obs, ctx.features.get("prepared_recruitment") or {})
    capital = obs.nation_state.get("capital_id")
    demands = ctx.features.get("demand") or {}
    def priority(item):
        lane, demand = item
        value = float(demand.get("value") or 0)
        if not math.isfinite(value):
            raise ValueError("commander demand value must be finite")
        # The lanes already express recruitment utility in gold-equivalent
        # units. Honour current urgency instead of starving every priest
        # request behind an indefinitely renewed mage-production request.
        return (-value, {"magic": 0, "church": 1}.get(str(lane), 2), str(lane))

    from dominions.agent.joint_plans import JointPlan, select

    candidates, capacities, bindings = [], {}, {}
    point_capacities = {}
    alternatives = {}
    for lane, demand in sorted(demands.items(), key=priority):
        if demand.get("value") is None:
            continue  # Legacy unscored requests use remaining slots below.
        if "province_ids" in demand and demand.get("turn") != obs.turn:
            continue
        if "alternatives" in demand:
            from dominions.agent.mage_bundle_value import coverage_value
            from dominions.agent.mage_recruit_value import site_research_return

            currency = f"grant:{lane}:{demand.get('purpose', '')}"
            capacities[currency] = budget.grants.get((lane, demand.get("purpose", "")), 0) if budget else 0
            quantity = f"quantity:{lane}:all"
            capacities[quantity] = demand["max_recruits"]
            cashflow = demand.get("cashflow") or {}
            headroom = f"cashflow:{lane}"
            if cashflow.get("assessed"):
                capacities[f"cash:{lane}"] = cashflow["current_gold"]
                capacities[headroom] = max(0, cashflow["current_gold"] + cashflow["horizon"]
                    * (cashflow["current_income"] - cashflow["reported_upkeep_gold"]))
            for option in demand["alternatives"]:
                pid, uid = option["province_id"], option["unit_id"]
                if option.get("turn") != obs.turn or queues.get(pid, queues.get(str(pid), {})).get("commanders") != 0:
                    continue
                point_capacity = _point_capacity(ctx, obs.turn, pid, uid)
                point_budget = _point_budget(ctx, obs.turn, pid)
                partial_queue_start = point_capacity == 0 and point_budget is not None and point_budget > 0
                if point_capacity == 0 and not partial_queue_start:
                    continue
                if point_capacity is not None:
                    point_capacities[f"{pid}:{uid}"] = point_capacity
                cost = float(option["gold_each"])
                if not math.isfinite(cost) or cost < 0 or (cost == 0 and not option.get("prepaid_credit")):
                    raise ValueError("invalid alternative recruitment price")
                site_value = option["value"]
                timing = site_research_return(turn=obs.turn, unit_id=uid, province_id=pid,
                    point_evidence=ctx.features.get("commander_recruitment_points") or {},
                    research_points=option["research_points_per_turn"],
                    horizon=demand.get("productive_turns", 0),
                    research_gold=demand.get("research_point_gold", 0))
                if timing is not None:
                    site_value -= (option["research_points_per_turn"] * demand.get("productive_turns", 0)
                                   * demand.get("research_point_gold", 0) - timing["research_return"])
                max_quantity = (1 if partial_queue_start else point_capacity
                                if point_capacity is not None else 1)
                max_quantity = min(max_quantity, int(demand.get("max_recruits", max_quantity)))
                point_rule = ((ctx.features.get("commander_recruitment_points") or {}).get("types") or {}).get(uid)
                point_cost = point_rule.get("points") if isinstance(point_rule, dict) else None
                if ((point_capacity is not None or partial_queue_start)
                        and type(point_cost) is int and point_cost > 0):
                    point_currency = f"commander_points:{pid}"
                    capacities[point_currency] = max(capacities.get(point_currency, 0),
                                                     int(point_budget or 0))
                else:
                    point_currency = None
                for qty in range(1, max_quantity + 1):
                    costs = {currency: cost * qty, quantity: qty}
                    if point_currency:
                        # A partial balance reserves the points available now;
                        # the remainder is a native future-turn queue obligation.
                        reserved_points = min(point_cost, point_budget) if partial_queue_start else point_cost
                        costs[point_currency] = reserved_points * qty
                    if cashflow.get("assessed"):
                        costs[headroom] = (cost + option["upkeep_over_horizon"]) * qty
                        costs[f"cash:{lane}"] = cost * qty
                    key = f"0:{lane}:{uid}:{pid}:q{qty}"
                    candidates.append(JointPlan(key, site_value * qty, costs, frozenset({f"site:{pid}"})))
                    bindings[key] = (lane, uid, pid, qty)
                    alternatives[key] = {**option, "lane": lane, "quantity": qty,
                                        "single_coverage": coverage_value([option["coverage_terms"]]) * qty}
            continue
        cost = float(demand.get("gold_each") or 0)
        if not math.isfinite(cost) or cost <= 0:
            continue
        currency = f"grant:{lane}:{demand.get('purpose', '')}"
        capacities[currency] = (
            budget.grants.get((lane, demand.get("purpose", "")), 0) if budget else 0
        )
        for uid, wanted in demand.get("units", {}).items():
            quantity = f"quantity:{lane}:{uid}"
            capacities[quantity] = max(0, int(wanted))
            for pid in sorted(set(demand.get("province_ids", [capital])) - {None}):
                if queues.get(pid, queues.get(str(pid), {})).get("commanders") != 0:
                    continue
                point_capacity = _point_capacity(ctx, obs.turn, pid, uid)
                point_budget = _point_budget(ctx, obs.turn, pid)
                partial_queue_start = point_capacity == 0 and point_budget is not None and point_budget > 0
                if point_capacity == 0 and not partial_queue_start:
                    continue
                if point_capacity is not None:
                    point_capacities[f"{pid}:{uid}"] = point_capacity
                qty_limit = 1 if partial_queue_start else point_capacity
                qty = min(max(0, int(wanted)), qty_limit) if qty_limit is not None else 1
                if qty <= 0:
                    continue
                point_rule = ((ctx.features.get("commander_recruitment_points") or {}).get("types") or {}).get(uid)
                point_cost = point_rule.get("points") if isinstance(point_rule, dict) else None
                point_currency = f"commander_points:{pid}"
                if (type(point_cost) is int and point_cost > 0
                        and (point_capacity is not None or partial_queue_start)):
                    capacities[point_currency] = max(capacities.get(point_currency, 0),
                                                     int(point_budget or 0))
                    point_cost_total = qty * (min(point_cost, point_budget)
                                              if partial_queue_start else point_cost)
                else:
                    point_currency, point_cost_total = None, 0
                rank = {"magic": 0, "church": 1}.get(str(lane), 2)
                key = f"{rank}:{lane}:{uid}:{pid}"
                site_value = float(demand["value"])
                if lane == "magic" and "research_points_per_turn" in demand:
                    from dominions.agent.mage_recruit_value import site_research_return

                    timing = site_research_return(
                        turn=obs.turn, unit_id=uid, province_id=pid,
                        point_evidence=ctx.features.get("commander_recruitment_points") or {},
                        research_points=demand["research_points_per_turn"],
                        horizon=demand.get("productive_turns", 0),
                        research_gold=demand.get("research_point_gold", 0),
                    )
                    if timing is not None:
                        baseline = (demand["research_points_per_turn"]
                                    * demand.get("productive_turns", 0)
                                    * demand.get("research_point_gold", 0))
                        site_value -= baseline - timing["research_return"]
                costs = {currency: cost * qty, quantity: qty}
                if point_currency:
                    costs[point_currency] = point_cost_total
                candidates.append(JointPlan(
                    key, site_value * qty, costs,
                    frozenset({f"site:{pid}"}),
                ))
                bindings[key] = (lane, uid, pid, qty)
    transport = {}
    capacities["grant:economy:transport"] = transport_budget
    for index, bid in enumerate(transport_bids):
        if bid.get("turn") != obs.turn:
            continue
        pid = bid["province_id"]
        if queues.get(pid, queues.get(str(pid), {})).get("commanders") != 0:
            continue
        cost = float(bid["gold_each"])
        if not math.isfinite(cost) or cost <= 0:
            raise ValueError("transport commander cost must be positive and finite")
        key = f"2:transport:{index}:{pid}"
        candidates.append(JointPlan(
            key, float(bid["value"]), {"grant:economy:transport": cost},
            frozenset({f"site:{pid}"}),
        ))
        bindings[key] = ("transport", bid["unit_id"], pid)
        transport[key] = bid
    def bundle_value(bundle):
        # Site order must not decide which mage gets the first access bonus.
        # Keep location-specific timing adjustments, then replace repeated base
        # values with the marginal schedule for the selected quantity.
        from collections import Counter

        counts = Counter((bindings[p.id][0], bindings[p.id][1]) for p in bundle
                         if p.id not in transport and p.id not in alternatives)
        value = sum(p.value for p in bundle)
        for (lane, uid), count in counts.items():
            demand = demands[lane]
            marginal = demand.get("marginal_values", {}).get(uid)
            if marginal is not None:
                if len(marginal) < count:
                    raise ValueError("missing marginal commander recruitment value")
                value += sum(marginal[:count]) - count * float(demand["value"])
        from dominions.agent.mage_bundle_value import coverage_value

        for lane in {alternatives[p.id]["lane"] for p in bundle if p.id in alternatives}:
            chosen = [alternatives[p.id] for p in bundle
                      if p.id in alternatives and alternatives[p.id]["lane"] == lane]
            value += coverage_value([o["coverage_terms"] for o in chosen]) - sum(
                o["single_coverage"] for o in chosen)
        return value

    selection = select(candidates, capacities, score=bundle_value)
    # When a productive fort has no current mage, reserve the funded
    # foundation slot before optional church/scout utility. Transport remains
    # admissible because it can be an essential army-support requirement.
    magic_foundation = bool((demands.get("magic") or {}).get("foundation_deficit"))
    selected_lanes = {bindings[key][0] for key in selection["selected"]}
    if magic_foundation and "magic" not in selected_lanes:
        magic_demand = demands.get("magic") or {}
        foundation_sites = set(magic_demand.get("foundation_province_ids")
                               or magic_demand.get("province_ids") or ())
        def site_of(plan):
            binding = bindings[plan.id]
            if binding[0] == "magic":
                return binding[2]
            return next((site for site in plan.exclusive if site.startswith("site:")), "")
        # Remove only non-magic plans competing for the constrained foundation
        # sites. Candidates at other sites remain available in the same bundle.
        foundation_candidates = [p for p in candidates
                                 if (bindings[p.id][0] == "magic"
                                     and bindings[p.id][2] in foundation_sites)
                                 or site_of(p) not in {f"site:{pid}" for pid in foundation_sites}
                                 or p.id in transport]
        if foundation_candidates:
            selection = select(foundation_candidates, capacities, score=bundle_value)
    selected = {bindings[key] for key in selection["selected"]}
    evidence = {
        **selection,
        "turn": obs.turn,
        "scope": "funded scored commander demands; native point capacity and one physical queue per site",
        "capacities": capacities,
        "commander_point_capacities": point_capacities,
        "candidates": [
            {"id": p.id, "value": p.value, "costs": p.costs,
             "exclusive": sorted(p.exclusive)} for p in candidates
        ],
    }
    ctx.features["joint_site_recruitment"] = evidence
    trace.append(Reason("joint province commander selection", None, evidence))

    for key in selection["selected"]:
        if key in alternatives:
            option = alternatives[key]
            orders.append(ProposedOrder(method="recruit", args={
                "unit_id": int(option["unit_id"]), "quantity": int(option.get("quantity", 1)),
                "province_id": option["province_id"]}))
            used.add(option["province_id"])
    transport_spent = 0.0
    for key in selection["selected"]:
        if key not in transport:
            continue
        bid = transport[key]
        pid = bid["province_id"]
        orders.append(ProposedOrder(
            method="recruit",
            args={"unit_id": int(bid["unit_id"]), "quantity": 1, "province_id": pid},
            valuation=bid.get("valuation"),
        ))
        used.add(pid)
        transport_spent += float(bid["gold_each"])
    # Caller deducts this from its economy grant exactly once. Recruitment
    # selection establishes no same-turn completion or leadership credit.
    evidence["transport_spent"] = transport_spent
    evidence["transport_provinces"] = sorted(transport[key]["province_id"]
                                             for key in selection["selected"] if key in transport)

    for lane, demand in sorted(
        demands.items(), key=priority
    ):
        if "alternatives" in demand:
            continue  # Already emitted exactly the selected mixed-type bundle.
        grant = budget.grants.get((lane, demand.get("purpose", "")), 0) if budget else 0
        cost = float(demand.get("gold_each") or 0)
        if cost <= 0:
            continue
        sites = demand.get("province_ids", [capital])
        if "province_ids" in demand and demand.get("turn") != obs.turn:
            continue
        for uid, wanted in demand.get("units", {}).items():
            remaining = int(wanted)
            for pid in sites:
                queue = queues.get(pid, queues.get(str(pid), {}))
                if remaining <= 0 or grant < cost:
                    break
                if pid is None or pid in used or queue.get("commanders") != 0:
                    continue
                point_capacity = _point_capacity(ctx, obs.turn, pid, uid)
                point_budget = _point_budget(ctx, obs.turn, pid)
                partial_queue_start = point_capacity == 0 and point_budget is not None and point_budget > 0
                if point_capacity == 0 and not partial_queue_start:
                    continue
                matching = [x for x in selected if x[:3] == (lane, uid, pid)]
                selected_quantity = matching[0][3] if matching else 0
                if demand.get("value") is not None and not matching:
                    continue
                quantity_limit = 1 if partial_queue_start else point_capacity or 1
                quantity = min(remaining, selected_quantity or quantity_limit)
                orders.append(
                    ProposedOrder(
                        method="recruit", args={"unit_id": int(uid), "quantity": quantity, "province_id": pid},
                    )
                )
                used.add(pid)
                grant -= cost * quantity
                remaining -= quantity
            trace.append(
                Reason(
                    "province commander demand",
                    {"lane": lane, "unit": uid},
                    {"requested": wanted, "ordered": int(wanted) - remaining, "grant_left": grant},
                )
            )
    return orders, trace


def priest_sites(obs, ctx, unit_id, covered):
    """Prefer uncovered equipped forts where this priest is nationally recruitable.

    None preserves legacy contexts without public rules. Capital-only/site
    recruitment is not inferred from a generic list of available capital units.
    """
    import sqlite3
    from pathlib import Path

    db = ctx.features.get('gamedata_db')
    if db is None:
        return None
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as connection:
        national = connection.execute(
            'SELECT 1 FROM fort_leader_types_by_nation WHERE CAST(nation_number AS INTEGER)=? '
            'AND CAST(monster_number AS INTEGER)=?', (obs.nation_id, unit_id)).fetchone()
    capital = (obs.nation_state or {}).get('capital_id')
    sites = mage_sites(obs, ctx)
    if not national:
        sites = [p for p in sites if p == capital]
    uncovered = [p for p in sites if p not in set(covered)]
    return uncovered or sites
