"""Replace leadership-blocked troop spending with a local compatible leader."""
from math import isfinite

from dominions.agent.commander_completion import accepted_leaders
from dominions.agent.types import ProposedOrder

_ZERO_GOLD_METHODS = frozenset({
    'move', 'sneak', 'set_map_order', 'research', 'cast_ritual', 'forge_item',
    'equip_research_item', 'script_commander', 'script_squad', 'muster',
})


def _order_gold(order, costs, obs=None):
    """Return a measured gold cost, or None when pricing is not established."""
    if order.method != 'recruit':
        if order.method in _ZERO_GOLD_METHODS:
            return 0.0
        if order.method == 'build':
            from dominions.formats.province_orders import BUILDING_GOLD
            return float(BUILDING_GOLD[order.args['building']]) if order.args.get('building') in BUILDING_GOLD else None
        if order.method == 'raise_defense' and obs is not None:
            from dominions.formats.province_orders import defense_cost
            pid = order.args.get('province_id')
            target = order.args.get('level')
            province = next((p for p in obs.provinces if p.get('province_id') == pid), None)
            current = province.get('defense') if province is not None else None
            if type(current) is int and type(target) is int and target >= current:
                return float(defense_cost(current, target))
        return None
    uid = order.args.get('unit_id')
    quantity = order.args.get('quantity', 1)
    row = costs.get(uid)
    gold = row.get('gold') if isinstance(row, dict) else None
    if (type(quantity) is not int or quantity < 1 or
            type(gold) not in (int, float) or not isfinite(gold) or gold < 0):
        return None
    return float(quantity) * float(gold)


def _unused_economy_gold(ctx, fitted, released, obs=None):
    """Find economy allocation left after accepted orders and released troop cost.

    ``residual production`` is created only after every explicit lane claim and
    reserve, so named fort/building/PD grants remain protected. Rejected troop
    cost is tracked separately by ``released``; accepted orders are checked for
    known pricing before residual spending is allowed. Unknown pricing fails
    closed because this function is used for a real purchase.
    """
    budget = ctx.features.get('budget')
    if budget is None or not hasattr(budget, 'granted'):
        return 0.0
    # The coordinator creates this grant only after every explicit lane claim,
    # including fort/PD/building reservations. Named grants must remain reserved.
    allocated = budget.granted('economy', 'residual production')
    if type(allocated) not in (int, float) or not isfinite(allocated) or allocated <= 0:
        return 0.0
    costs = ctx.features.get('unit_costs') or {}
    accepted = 0.0
    for order in fitted:
        cost = _order_gold(order, costs, obs)
        if cost is None:
            return 0.0
        accepted += cost
    # The economy decider may have used the same residual allocation to propose
    # the troop order that was later rejected. Subtract released cost as well as
    # accepted cost; this is deliberately conservative when grant provenance is
    # ambiguous, and prevents a leader from overrunning the economy grant.
    return max(0.0, float(allocated) - accepted - float(released))


def recover(obs, ctx, fitted, changes, prior, select):
    """Use released troop gold plus unused economy allocation for one leader/site.

    The residual is bounded by the allocator's economy grant, after all accepted
    economy orders and the rejected troop cost already represented in ``budgets``.
    Other-lane grants are never borrowed.
    """
    capital = (obs.nation_state or {}).get('capital_id')
    evidence = ctx.features.get('recruitment_leadership') or {}
    points = ctx.features.get('commander_recruitment_points') or {}
    if evidence.get('turn') != obs.turn or points.get('turn') != obs.turn:
        return fitted, []
    types = set(ctx.features.get('commander_types') or ())
    costs = ctx.features.get('unit_costs') or {}
    menus = ctx.features.get('province_commanders') or {}
    occupied = {o.args.get('province_id', capital) for o in [*prior, *fitted]
                if o.method == 'recruit' and o.args.get('unit_id') in types}
    sites = {p['province_id']: p for p in obs.provinces
             if p.get('owner') == obs.nation_id and not p.get('untagged')}
    demands, budgets = {}, {}
    for change in changes:
        if change['reason'] != 'leadership unavailable or feasibility search exhausted':
            continue
        args = change['args']
        pid = args.get('province_id', capital)
        if pid not in sites or pid in occupied or sites[pid].get('unrest') != 0:
            continue
        if sites[pid].get('under_siege') or sites[pid].get('recruitment_blocked'):
            continue
        tid = args['unit_id']
        quantity = args.get('quantity', 1) - change['kept']
        req = evidence.get('requirements_by_type', {}).get(tid)
        gold = costs.get(tid, {}).get('gold')
        if not req or type(gold) not in (int, float) or not isfinite(gold) or gold <= 0:
            continue
        budgets[pid] = budgets.get(pid, 0) + quantity * gold
        demand = demands.setdefault(pid, {})
        for kind, count in req.items():
            demand[kind] = demand.get(kind, 0) + count * quantity
    out, audit = list(fitted), []
    released_total = sum(budgets.values())
    residual_pool = _unused_economy_gold(ctx, fitted, released_total, obs)
    for pid in sorted(demands):
        site = points.get('sites', {}).get(pid, points.get('sites', {}).get(str(pid), {}))
        if site.get('queued_remaining_points') != []:
            continue
        pool = [(tid, cost) for tid, cost in menus.get(pid, menus.get(str(pid), []))
                if tid in types and type(cost) in (int, float) and isfinite(cost) and cost > 0]
        ready_pool = []
        for tid, cost in pool:
            trial = ProposedOrder('recruit', args={'unit_id': tid, 'quantity': 1, 'province_id': pid})
            completion = accepted_leaders(obs, [trial], types, points)
            if completion and completion[0]['ready_turn'] == obs.turn + 1:
                ready_pool.append((tid, cost))
        available = budgets[pid] + residual_pool
        selected = select(ready_pool, ctx, available, obs, pid, required=demands[pid])
        if selected is None:
            continue
        tid, cost = selected
        order = ProposedOrder('recruit', args={'unit_id': tid, 'quantity': 1, 'province_id': pid})
        ready = accepted_leaders(obs, [order], types, points)
        if not ready or ready[0]['ready_turn'] != obs.turn + 1:
            continue
        out.append(order)
        residual_pool = max(0.0, residual_pool - float(cost) + budgets[pid])
        audit.append({'province': pid, 'unit_id': tid, 'gold': cost,
                      'released_troop_gold': budgets[pid],
                      'unused_economy_gold': max(0.0, available - budgets[pid]),
                      'requirements': demands[pid],
                      'ready_turn': ready[0]['ready_turn'],
                      'basis': 'local leader funded from released troop cost and unused residual allocation; troops re-evaluated next turn'})
    return out, audit
