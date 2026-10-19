"""Current-state equipment lifecycle for catalog combatants.

Only observed owned chassis create equipment demand. Forge results are never
assumed: the next observation must contain the treasury item before allocation.
Combat readiness supplies candidates to the ordinary battle estimator, not odds.
"""
from collections import Counter
from copy import copy

from dominions.agent.combatant_packages import load_catalog
from dominions.agent.research_equipment import _equipped_fixed_bonus, _fixed_bonus, _unit_type_name
from dominions.agent.types import ProposedOrder
from dominions.formats.equipment_slots import slots
from dominions.formats.generic_forge_quote import effective_fixed_modifier, item_rule, quote


def _inventory(obs, unit):
    inv = unit.get('combat_inventory') or {}
    if (unit.get('nation') != obs.nation_id or unit.get('current_hp', 0) <= 0
            or not unit.get('is_commander') or inv.get('known') is not True
            or inv.get('turn') != obs.turn):
        return None
    return inv


def ready_commanders(obs, catalog=None):
    """Fully observed kits only; never turn a naked line leader into a thug."""
    catalog = load_catalog() if catalog is None else catalog
    result = set()
    for unit in obs.units or []:
        inv = _inventory(obs, unit)
        if inv is None:
            continue
        worn = Counter((inv.get('items_by_slot') or {}).values())
        for package in catalog.values():
            required = Counter(package.get('items') or [])
            if (required and unit.get('type_id') == package['chassis']['type_id']
                    and not required - worn):
                result.add(unit['instance_id'])
    return result


def equipping_commanders(obs, *, gamedata_db, catalog=None):
    """Chassis whose catalogued kit is INCOMPLETE today and COMPLETABLE right now.

    The same three conditions `portfolio` equips on, read back out: the chassis
    stands in a lab province that is not under siege, its catalogued package is
    missing pieces, and every missing piece is already in THIS turn's item
    treasury with a free slot on this chassis.  Such a chassis wears its whole
    kit next turn -- measured in `v12-round34` g002, where 30 of the 34 items
    that were ever worn were worn exactly one turn after they existed, and none
    took longer than two turns except one nine-turn outlier.

    This invents no tracking.  `summon_armament` decides what to forge and
    `portfolio` decides what to equip; this only names the bodies those two have
    already brought to the point where one more turn finishes the job.
    """
    catalog = load_catalog() if catalog is None else catalog
    state = obs.nation_state or {}
    treasury = state.get('item_treasury') or {}
    if treasury.get('turn') != obs.turn:
        return set()
    items = Counter(treasury.get('items') or [])
    labs = {p['province_id'] for p in obs.provinces or []
            if p.get('owner') == obs.nation_id and p.get('has_lab') is True
            and not p.get('under_siege')}
    result = set()
    # Sorted, and the treasury is decremented as kits are claimed, so two chassis
    # never both count on the same single item.  Same discipline as `portfolio`.
    for unit in sorted((u for u in obs.units or [] if _inventory(obs, u) is not None),
                       key=lambda u: u['instance_id']):
        if unit.get('province') not in labs:
            continue
        worn = dict(_inventory(obs, unit).get('items_by_slot') or {})
        for package in catalog.values():
            if unit.get('type_id') != package['chassis']['type_id'] or not package.get('items'):
                continue
            missing = Counter(package['items']) - Counter(worn.values())
            if not missing or missing - items:
                continue
            occupied, fits = dict(worn), True
            for item in sorted(missing.elements()):
                try:
                    free = slots(gamedata_db, item, unit['type_id'], occupied)
                except ValueError:
                    free = []
                if not free:
                    fits = False
                    break
                occupied[free[0]] = item
            if not fits:
                continue
            items -= missing
            result.add(unit['instance_id'])
            break
    return result


def support_commanders(obs, led_squads, *, gamedata_db, catalog=None,
                       effective_leadership=None):
    """Catalog-opted army support with current, legal followers; never solo-ready."""
    import sqlite3

    catalog = load_catalog() if catalog is None else catalog
    opted = {int(p['chassis']['type_id']) for p in catalog.values()
             if p.get('chassis', {}).get('deployment_policy') == 'led_army_support'}
    if not opted:
        return set()
    units = {u['instance_id']: u for u in obs.units or []}
    relevant_types = {u.get('type_id') for u in units.values() if u.get('type_id') is not None}
    fields = ('id,leader,magicleader,undeadleader,undead,demon,almostundead,'
              'magicbeing,minsizeleader')
    with sqlite3.connect(gamedata_db) as conn:
        conn.row_factory = sqlite3.Row
        facts = {int(r['id']): dict(r) for r in conn.execute(
            f'SELECT {fields} FROM BaseU WHERE id IN ({",".join("?" for _ in relevant_types)})',
            tuple(relevant_types))} if relevant_types else {}
    from dominions.agent.path_leadership import special_capacity
    from dominions.agent.tactics.employment_leadership import kind

    overrides = ((effective_leadership or {}).get('budgets') or {}
                 if (effective_leadership or {}).get('turn') == obs.turn else {})
    result = set()
    for iid, leader in units.items():
        if leader.get('type_id') not in opted or _inventory(obs, leader) is None:
            continue
        squads = set(led_squads.get(iid, led_squads.get(str(iid), ())))
        followers = [u for u in units.values() if u.get('nation') == obs.nation_id
                     and u.get('province') == leader.get('province')
                     and not u.get('is_commander') and not u.get('is_mount')
                     and 0 < u.get('current_hp', 0) < 2000 and u.get('squad_id') in squads]
        rule = facts.get(leader.get('type_id'), {})
        if not followers or int(rule.get('minsizeleader') or 0):
            continue
        base = {'ordinary': rule.get('leader') or 0,
                'magic': rule.get('magicleader') or 0,
                'undead': rule.get('undeadleader') or 0}
        budget = dict(overrides.get(iid, special_capacity(leader, obs.turn, base)))
        demand = Counter(kind(u, facts) for u in followers)
        if None not in demand and all(demand[k] <= int(budget.get(k, 0))
                                      for k in ('ordinary', 'magic', 'undead')):
            result.add(iid)
    return result


def _support_policy_types(catalog=None):
    catalog = load_catalog() if catalog is None else catalog
    return {int(p['chassis']['type_id']) for p in catalog.values()
            if p.get('chassis', {}).get('deployment_policy') == 'led_army_support'}


def _friendly_frontier_stage(source, target, topology, legal_adj, own):
    """Return one legal step toward the first hostile province on a route.

    This only stages on provinces already owned by us.  The unrestricted route
    identifies the first hostile waypoint; the final hostile move remains for
    the military lane.  ``legal_adj`` still applies movement traits/refusals.
    """
    from dominions.agent.tactics.collector import _path

    unrestricted = _path(source, target, topology, set(topology))
    if not unrestricted:
        return None
    hostile = next((i for i, province in enumerate(unrestricted) if province not in own), None)
    if hostile is None or hostile == 0:
        return None
    frontier = unrestricted[hostile - 1]
    legal = _path(source, frontier, legal_adj, own)
    if not legal or len(legal) < 2:
        return None
    return legal


def _forge_candidates(obs, item, *, gamedata_db, units, labs, available, research, stock):
    """Mages that could forge one item today, cheapest-then-specialist first.

    Extracted verbatim from `portfolio`'s missing-item loop so the anticipatory
    pass below quotes an item exactly the way the reactive pass does -- same
    eligibility, same forge bonus, same ordering.  Nothing here spends anything.
    """
    candidates = []
    for prior in available:
        if prior.method != 'set_map_order' or prior.args.get('order_code') != 4:
            continue
        mage = units.get(prior.commander_iid)
        if not mage or mage.get('province') not in labs:
            continue
        mi = _inventory(obs, mage)
        paths = mi.get('stored_magic_paths') or {}
        innate = _fixed_bonus(gamedata_db, mage['type_id'])
        equipped, sources = _equipped_fixed_bonus(gamedata_db, mi)
        if innate is None or equipped is None:
            continue
        rule = item_rule(gamedata_db, item, nation=obs.nation_id)
        payment = quote(rule, research_levels=research.get('levels') or {},
                        caster_paths=paths, gem_stock=stock,
                        forge_bonus=effective_fixed_modifier(innate, equipped))
        if not payment['eligible']:
            continue
        costs = payment['costs_by_path']
        strength = sum(v for p, v in paths.items() if p != 'H')
        specialist = int(_unit_type_name(gamedata_db, mage).casefold() == 'master smith')
        specialist += int(bool(sources))
        candidates.append((sum(costs.values()), -specialist, strength,
                           prior.commander_iid, prior, costs))
    return candidates


def anticipatory_forges(obs, orders, *, gamedata_db, catalog=None, units=None,
                        labs=None, available=None, items=None, stock=None,
                        research_gold=8.0):
    """Forge a named summon's kit BEFORE the summon exists.

    THE GAP THIS CLOSES, measured in v12-round34 g002 (`dominions_ulm_ma.199`):
    this module's first line says "Only observed owned chassis create equipment
    demand", so the Iron Angel (summoned turn 71) had nothing forged for it
    until turn 76 and wore one of its four catalogued items from turn 77 to the
    game's end at turn 103.  Its whole kit had been forgeable since turn 30.
    `portfolio` also serves a chassis only while it stands IN A LAB, which a
    `flying_raider` leaves the turn it deploys -- so the other three items could
    never arrive at all.

    `adaptive_strategy.summon_armament_items` owns the TIMING and TARGETING
    decision; this function owns nothing but the mechanics, which are the same
    quote and the same mage ordering the reactive pass uses.  An empty answer
    from the graph is DEFER: the reactive path is left exactly as it was.
    """
    from dominions.agent.adaptive_strategy import summon_armament_items

    state = obs.nation_state or {}
    research = state.get('research_levels') or {}
    wanted = summon_armament_items(
        obs, gamedata_db=gamedata_db, catalog=catalog,
        owned_type_ids={unit.get('type_id') for unit in obs.units or []
                        if unit.get('nation') == obs.nation_id
                        and unit.get('current_hp', 0) > 0},
        treasury_items=list((items or Counter()).elements()))
    investments = []
    for row in wanted:
        candidates = _forge_candidates(
            obs, int(row['item_id']), gamedata_db=gamedata_db, units=units,
            labs=labs, available=available, research=research, stock=stock)
        if not candidates:
            continue
        _, _, strength, _, prior, costs = min(candidates, key=lambda c: c[:4])
        for path, amount in costs.items():
            stock[path] -= amount
        available.remove(prior)
        investments.append({'replaces': prior,
            'order': ProposedOrder('forge_item', prior.commander_iid,
                                   {'item_id': int(row['item_id'])}),
            'net_gain': 1.0,
            'basis': {'stage': 'anticipatory_forge', 'package': row['package'],
                      # NO RECIPIENT YET, AND THAT IS THE POINT.  The body this
                      # item is for has not been summoned; naming a current
                      # commander would reserve it for the wrong one.
                      'recipient_iid': None,
                      'chassis_type_id': int(row['chassis_type_id']),
                      'chassis_name': row['chassis_name'],
                      'summon_spell_id': int(row['spell_id']),
                      'levels_remaining': int(row['levels_remaining']),
                      'item_id': int(row['item_id']), 'costs_by_path': costs,
                      'research_opportunity_cost': (5 + 2 * strength) * research_gold,
                      'selection': 'summon armament graph named this item; '
                                   'cheapest quote then forge specialist then least capable mage',
                      'valuation_status': 'uncalibrated preparation priority, not combat uplift'}})
    return investments


def portfolio(obs, orders, *, gamedata_db, catalog=None, research_gold=8.0,
              anticipate=True):
    """Equip available kits and forge missing pieces with actual usable mages.

    One current chassis chooses one complete compatible recipe. No speculative
    gear stockpiles, duplicate treasury allocations, or invented future casters.
    Value is an explicit package-completion policy, not measured combat uplift.
    """
    catalog = load_catalog() if catalog is None else catalog
    state = obs.nation_state or {}
    treasury = state.get('item_treasury') or {}
    research = state.get('research_levels') or {}
    if treasury.get('turn') != obs.turn or research.get('turn') != obs.turn:
        return {'investments': [], 'packages': [], 'anticipated': [],
                'ready_commanders': []}
    stock = dict(state.get('gem_stock_by_path') or {})
    items = Counter(treasury.get('items') or [])
    labs = {p['province_id'] for p in obs.provinces or []
            if p.get('owner') == obs.nation_id and p.get('has_lab') is True
            and not p.get('under_siege')}
    units = {u['instance_id']: u for u in obs.units or [] if _inventory(obs, u) is not None}
    available = list(orders)
    # Account for equipment already allocated by preceding live pipelines.
    for order in orders:
        if order.method in {'equip_commander_item', 'equip_research_item'}:
            items[order.args['item_id']] -= 1
    investments, rows = [], []
    for iid, unit in sorted(units.items()):
        if unit.get('province') not in labs:
            continue
        inv = _inventory(obs, unit)
        worn = dict(inv.get('items_by_slot') or {})
        alternatives = []
        for ident, package in catalog.items():
            if unit.get('type_id') != package['chassis']['type_id'] or not package.get('items'):
                continue
            missing = list((Counter(package['items']) - Counter(worn.values())).elements())
            occupied = dict(worn)
            compatible = True
            for item in missing:
                try:
                    free = slots(gamedata_db, item, unit['type_id'], occupied)
                except ValueError:
                    free = []
                if not free:
                    compatible = False
                    break
                occupied[free[0]] = item
            if compatible:
                blocked, required_gems = 0, 0
                for item in missing:
                    if items[item] > 0:
                        continue
                    rule = item_rule(gamedata_db, item, nation=obs.nation_id)
                    quotes = []
                    for prior in available:
                        mage = units.get(prior.commander_iid)
                        if (prior.method != 'set_map_order' or prior.args.get('order_code') != 4
                                or not mage or mage.get('province') not in labs):
                            continue
                        mi = _inventory(obs, mage)
                        innate = _fixed_bonus(gamedata_db, mage['type_id'])
                        equipped, _ = _equipped_fixed_bonus(gamedata_db, mi)
                        if innate is None or equipped is None:
                            continue
                        q = quote(rule, research_levels=research.get('levels') or {},
                            caster_paths=mi.get('stored_magic_paths') or {}, gem_stock=stock,
                            forge_bonus=effective_fixed_modifier(innate, equipped))
                        if q['eligible']:
                            quotes.append(sum(q['costs_by_path'].values()))
                    if not quotes:
                        blocked += 1
                    else:
                        required_gems += min(quotes)
                alternatives.append((blocked, len(missing), required_gems, ident, missing))
        if not alternatives:
            continue
        blocked, _, _, ident, missing = min(alternatives)
        row = {'commander': iid, 'package': ident, 'turn': obs.turn,
               'missing_items': list(missing), 'stage': 'ready' if not missing else 'equipment'}
        rows.append(row)
        if blocked:
            row['stage'] = 'blocked_recipe'
        for item in missing:
            if items[item] > 0:
                free = slots(gamedata_db, item, unit['type_id'], worn)
                if not free:
                    continue
                items[item] -= 1
                worn[free[0]] = item
                investments.append({'replaces': None,
                    'order': ProposedOrder('equip_commander_item', iid, {'item_id': item, 'slot': free[0]}),
                    'net_gain': 1.0, 'basis': {'stage': 'equip', 'package': ident,
                        'recipient_iid': iid, 'costs_by_path': {}, 'item_id': item}})
                continue
            if blocked:
                row.setdefault('blocked_items', []).append(item)
                continue
            candidates = _forge_candidates(
                obs, item, gamedata_db=gamedata_db, units=units, labs=labs,
                available=available, research=research, stock=stock)
            if not candidates:
                row.setdefault('blocked_items', []).append(item)
                continue
            _, _, strength, _, prior, costs = min(candidates, key=lambda c: c[:4])
            for path, amount in costs.items():
                stock[path] -= amount
            available.remove(prior)
            # Reserve the output for this recipient, not a second chassis.
            investments.append({'replaces': prior,
                'order': ProposedOrder('forge_item', prior.commander_iid, {'item_id': item}),
                'net_gain': 1.0,
                'basis': {'stage': 'forge', 'package': ident, 'recipient_iid': iid,
                    'item_id': item, 'costs_by_path': costs,
                    'research_opportunity_cost': (5 + 2 * strength) * research_gold,
                    'selection': 'package completion; cheapest quote then forge specialist then least capable mage',
                    'valuation_status': 'uncalibrated completion priority, not combat uplift'}})
    # STANDING CHASSIS FIRST, ALWAYS.  A body already on the map that is missing
    # a piece outranks a body that does not exist yet, so anticipation only ever
    # spends the mage turns and gems the reactive pass left behind.
    anticipated = anticipatory_forges(
        obs, orders, gamedata_db=gamedata_db, catalog=catalog, units=units,
        labs=labs, available=available, items=items, stock=stock,
        research_gold=research_gold) if anticipate else []
    return {'investments': investments + anticipated, 'packages': rows,
            'anticipated': anticipated,
            'ready_commanders': sorted(ready_commanders(obs, catalog))}


def deployment_orders(obs, ctx, orders):
    """Move ready rear-area combatants along legal friendly legs to an objective.

    The final hostile step always belongs to military's current combat reprice.
    Recompute each turn; equipment or pending summons never count as ready.
    """
    import sqlite3

    from dominions.agent.movement import load_traits, refusal
    from dominions.agent.tactics.collector import _path
    trajectory = ctx.features.get('trajectory') or {}
    db = ctx.features.get('gamedata_db')
    if trajectory.get('turn') != obs.turn or not db:
        return []
    targets = trajectory.get('goal_provinces') or []
    provinces = {p['province_id']: p for p in obs.provinces}
    own = {pid for pid, p in provinces.items() if p.get('owner') == obs.nation_id}
    with sqlite3.connect(db) as conn:
        traits = load_traits(conn, turn=obs.turn)
    by_id = {u['instance_id']: u for u in obs.units}
    prior_orders = {}
    for order in orders:
        if order.method in {'move', 'sneak', 'set_map_order', 'forge_item', 'cast_ritual', 'build'}:
            prior_orders[order.commander_iid] = order
    result = []
    led_squads = ctx.features.get('led_squads') or {}
    planned_led_squads = {
        int(cid): list(squads or []) for cid, squads in led_squads.items()
    }
    support = support_commanders(obs, led_squads,
        gamedata_db=db, effective_leadership=ctx.features.get('effective_leadership'))
    bootstrap = {u['instance_id'] for u in obs.units
                 if u.get('type_id') in _support_policy_types()
                 and _inventory(obs, u) is not None}
    reserved_bootstrap_unit_ids = set()
    for iid in sorted(ready_commanders(obs) | support | bootstrap):
        prior = prior_orders.get(iid)
        if prior is not None and not (prior.method == 'set_map_order' and prior.args.get('order_code') == 4):
            continue
        unit = by_id[iid]
        source = unit.get('province')
        if source not in own:
            continue
        squads = set((ctx.features.get('led_squads') or {}).get(
            iid, (ctx.features.get('led_squads') or {}).get(str(iid), ())))
        movement_group = [unit] + [u for u in obs.units
            if u.get('nation') == obs.nation_id and u.get('province') == source
            and not u.get('is_commander') and 0 < u.get('current_hp', 0) < 2000
            and u.get('squad_id') in squads]
        assembly = []
        bootstrap_destination = None
        if iid in bootstrap and iid not in support:
            # Bootstrap only from the current free garrison.  Existing squads
            # belong to their current leaders and are never commandeered here.
            from dominions.agent.deployment_planning import candidate, transfer_orders

            excluded = [u['instance_id'] for u in obs.units
                        if u.get('province') == source and not u.get('is_commander')
                        and (u.get('squad_id') is not None or u.get('is_mount'))]
            excluded.extend(sorted(
                uid for uid in reserved_bootstrap_unit_ids
                if not by_id.get(uid, {}).get('is_commander')))
            topology = {pid: [n for n in p.get('neighbours', []) if n in provinces]
                        for pid, p in provinces.items()}
            raw_routes = [_path(source, target, topology, own)
                          for target in targets if target in provinces]
            raw_routes = [r for r in raw_routes if r and len(r) > 2 and r[1] in own]
            if raw_routes:
                bootstrap_destination = min(raw_routes, key=lambda r: (len(r), r))[1]
            else:
                frontier_routes = [_friendly_frontier_stage(
                    source, target, topology, topology, own)
                    for target in targets if target in provinces]
                frontier_routes = [r for r in frontier_routes if r]
                if frontier_routes:
                    bootstrap_destination = min(frontier_routes,
                                                key=lambda r: (len(r), r))[1]
            if bootstrap_destination is None:
                continue
            assignment_ctx = copy(ctx)
            assignment_ctx.features = dict(ctx.features)
            assignment_values = dict(ctx.features.get('unit_value') or {})
            # Assignment requires a finite tie-break value.  Unknown summoned
            # troops get neutral zero for this one-leader logistics fit only;
            # it is not propagated into combat pricing or attack authorization.
            for candidate_unit in obs.units:
                if (candidate_unit.get('province') == source
                        and not candidate_unit.get('is_commander')
                        and candidate_unit.get('squad_id') is None):
                    assignment_values.setdefault(candidate_unit.get('type_id'), 0.0)
            assignment_ctx.features['unit_value'] = assignment_values
            plan = candidate(obs, assignment_ctx, source, [iid], bootstrap_destination,
                             excluded_unit_ids=excluded)
            if not plan or plan.get('status') != 'planned' or not plan.get('transfers'):
                continue
            assembly = transfer_orders(obs, plan, planned_led_squads,
                                       ctx.features.get('guard_squads'),
                                       protected_ids=ctx.features.get('protected_unit_ids') or ())
            selected = set(plan.get('priced_unit_ids') or ())
            movement_group = [u for u in obs.units if u.get('instance_id') in selected]
            if not any(not u.get('is_commander') and not u.get('is_mount')
                       for u in movement_group):
                continue
        adj = {pid: [n for n in p.get('neighbours', []) if n in provinces
                     and not refusal(movement_group, p, provinces[n], traits)]
               for pid, p in provinces.items()}
        routes = [_path(source, target, adj, own) for target in targets if target in provinces]
        routes = [r for r in routes if r and len(r) > 2 and r[1] in own]
        if bootstrap_destination is not None:
            routes = [r for r in routes if r[1] == bootstrap_destination]
        if not routes:
            topology = {pid: [n for n in p.get('neighbours', []) if n in provinces]
                        for pid, p in provinces.items()}
            staged = [_friendly_frontier_stage(source, target, topology, adj, own)
                      for target in targets if target in provinces]
            staged = [r for r in staged if r]
            if bootstrap_destination is not None:
                staged = [r for r in staged if r[1] == bootstrap_destination]
            if not staged:
                continue
            path = min(staged, key=lambda r: (len(r), r))
        else:
            path = min(routes, key=lambda r: (len(r), r))
        # Reservations become real only once this package has a legal route.
        # Keep both the troop and newly allocated squad identities out of later
        # bootstrap proposals in this same turn.
        if assembly:
            reserved_bootstrap_unit_ids.update(
                u.get('instance_id') for u in movement_group
                if u.get('instance_id') is not None and not u.get('is_commander'))
            for assembled in assembly:
                if assembled.method == 'muster':
                    sid = assembled.args.get('squad_id')
                    if sid is not None:
                        planned_led_squads.setdefault(iid, []).append(sid)
        for index, order in enumerate(assembly):
            result.append({'replaces': prior if index == 0 else None,
                           'order': order, 'net_gain': 0.0,
                           'basis': {'stage': 'support_bootstrap', 'path': path,
                                     'turn': obs.turn, 'costs_by_path': {},
                                     'combat_authorized': False}})
        result.append({'replaces': prior if not assembly else None,
                       'order': ProposedOrder('move', iid, {'destination': path[1]}),
                       'net_gain': 1.0,
                       'basis': {'stage': 'deployment', 'path': path, 'turn': obs.turn,
                                 'costs_by_path': {}, 'combat_authorized': False}})
    return result
