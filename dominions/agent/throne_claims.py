"""Current local H3 throne claims, confirmed only by native outcome messages."""
from collections import deque

from dominions.agent import value as V
from dominions.agent.types import ProposedOrder


def propose(obs, ctx, memory):
    claimed = memory.setdefault('claimed_throne_sites', {})
    provinces = {p['province_id']: p for p in obs.provinces}
    from dominions.agent.siege_reports import current

    besieged = memory.setdefault('unconquered_throne_forts', {})
    for report in current(obs):
        pid = report['province']
        if report['phase'] == 'captured':
            besieged.pop(pid, None)
        else:
            besieged[pid] = obs.turn
    for key, throne in obs.thrones.items():
        pid = int(key)
        if provinces.get(pid, {}).get('owner') != obs.nation_id:
            claimed.pop(throne['site_id'], None)
        name = throne.get('name')
        gods = {int(n): g for n, g in obs.gods.items()}
        title = gods.get(obs.nation_id, {}).get('title')
        status = obs.message_status or {}
        unique_title = title and sum(g.get('title') == title for g in gods.values()) == 1
        if (name and unique_title and status.get('decoded')
                and status.get('turn') == obs.turn and any(
                    m.get('type_code') == 0
                    and f' has claimed {name} in the name of ' in m.get('text', '')
                    and m.get('text', '').strip().endswith(', ' + title + '.')
                    for m in obs.messages)):
            if provinces.get(pid, {}).get('owner') == obs.nation_id:
                claimed[throne['site_id']] = obs.turn
    orderable = ctx.features.get('orderable')
    busy = set(ctx.features.get('reserved_fort_builders', []))
    orders = []
    # A surface-owned throne can remain an enemy fort while we are besieging it.
    # Stage one verified H3 claimant in a friendly adjacent province so the claim
    # can follow the native capture report next turn.  The staging order never
    # enters the fort province and never emits order 69.
    staging_targets = set()
    for pid in besieged:
        throne = obs.thrones.get(pid, obs.thrones.get(str(pid)))
        site = provinces.get(pid, {})
        if throne and site.get('owner') == obs.nation_id and site.get('has_fort'):
            staging_targets.add(pid)
    portfolio = ctx.features.get('throne_portfolio') or {}
    trajectory = ctx.features.get('trajectory') or {}
    selected_targets = {
        int(pid) for pid in trajectory.get('goal_provinces', ())
        if type(pid) is int
    } if trajectory.get('turn') == obs.turn else set()
    objective = trajectory.get('throne_objective') or {}
    if objective.get('turn') == obs.turn and type(objective.get('province')) is int:
        selected_targets.add(objective['province'])
    for row in portfolio.get('rows') or ():
        pid = row.get('province')
        site = provinces.get(pid, {})
        if (type(pid) is int and row.get('turn') == obs.turn and pid in selected_targets
                and row.get('action') in {'capture', 'capture_and_deny'}
                and row.get('fort') and site.get('owner') not in (None, 0, obs.nation_id)):
            staging_targets.add(pid)
    # A ready local claim is more urgent than preparing another fort.  Check
    # the same current force/route evidence used below before spending an H3
    # claimant on staging; this keeps a winning claim from being displaced by
    # a speculative future objective.
    immediate_claim = False
    deployment = ctx.features.get('deployment_plan') or {}
    committed = set(deployment.get('priced_unit_ids') or ())
    committed.update(deployment.get('protected_unit_ids') or ())
    committed.update(ctx.features.get('protected_unit_ids') or ())
    for key, throne in obs.thrones.items():
        pid = int(key)
        site = provinces.get(pid, {})
        if (site.get('owner') != obs.nation_id or pid in besieged
                or site.get('under_siege') or throne['site_id'] in claimed):
            continue
        for unit in obs.units:
            iid = unit.get('instance_id')
            inventory = unit.get('combat_inventory') or {}
            holy = (inventory.get('stored_magic_paths') or {}).get('H')
            if (iid in busy or iid in committed or str(iid) in committed
                    or unit.get('nation') != obs.nation_id or not unit.get('is_commander')
                    or unit.get('current_hp', 0) <= 0
                    or (orderable is not None and iid not in orderable)
                    or inventory.get('known') is not True or inventory.get('turn') != obs.turn
                    or type(holy) is not int or holy < 3):
                continue
            led = ctx.features.get('led_squads') or {}
            squad_ids = list(led.get(iid, led.get(str(iid), ())) or unit.get('squads') or ())
            force = _claim_force(unit, obs.units, squad_ids)
            if force is not None and _route(unit, pid, provinces, obs.nation_id,
                                            ctx.features.get('movement_traits') or {}, besieged,
                                            army=force):
                immediate_claim = True
                break
        if immediate_claim:
            break
    if immediate_claim:
        staging_targets.clear()
    staged_targets = set()
    for pid in sorted(staging_targets):
        throne = obs.thrones.get(pid, obs.thrones.get(str(pid)))
        site = provinces.get(pid, {})
        staging = [n for n in sorted(site.get('neighbours') or ())
                   if provinces.get(n, {}).get('owner') == obs.nation_id
                   and not provinces.get(n, {}).get('under_siege')
                   and provinces.get(n, {}).get('terrain') is not None]
        if throne is None or not staging:
            continue
        candidates = []
        for unit in obs.units:
            iid = unit.get('instance_id')
            inventory = unit.get('combat_inventory') or {}
            holy = (inventory.get('stored_magic_paths') or {}).get('H')
            if (iid in busy or iid in {o.commander_iid for o in orders}
                    or unit.get('nation') != obs.nation_id
                    or not unit.get('is_commander') or unit.get('current_hp', 0) <= 0
                    or (orderable is not None and iid not in orderable)
                    or inventory.get('known') is not True or inventory.get('turn') != obs.turn
                    or type(holy) is not int or holy < 3):
                continue
            led = ctx.features.get('led_squads') or {}
            squad_ids = list(led.get(iid, led.get(str(iid), ())) or unit.get('squads') or ())
            force = _claim_force(unit, obs.units, squad_ids)
            if force is None:
                continue
            deployment = ctx.features.get('deployment_plan') or {}
            committed = set(deployment.get('priced_unit_ids') or ())
            committed.update(deployment.get('protected_unit_ids') or ())
            committed.update(ctx.features.get('protected_unit_ids') or ())
            if iid in committed or str(iid) in committed:
                continue
            if unit.get('province') in staging:
                candidates.append((0, iid, unit.get('province'), None))
                continue
            for destination in staging:
                route = _route(unit, destination, provinces, obs.nation_id,
                               ctx.features.get('movement_traits') or {}, besieged, army=force)
                if route:
                    candidates.append((len(route), iid, destination, route))
        if not candidates:
            continue
        distance, iid, destination, route = min(candidates, key=lambda row: (row[0], row[1], row[2] or -1))
        staged_targets.add(pid)
        busy.add(iid)
        if route is None:
            continue  # already staged; do not issue a duplicate hold/move
        orders.append(ProposedOrder(
            'move', iid, {'destination': route[1]},
            valuation=V.value(ctx, 1800.0 * throne['level'] / max(1, distance), 'faith',
                f'stage H3 claimant beside {throne["name"]} while fort control is pending; '
                'friendly adjacent province only; native capture required before claiming',
                turns=distance, changes={})))
        busy.add(iid)
    # INSTRUMENT THE GATE. A rule with no observed FIRE path is a half rule. Across the 37
    # recorded `dominions_ulm_ma.191` V12 games this function emitted map order 69 just 120
    # times in 224,452 map orders, and eight games owned a throne province for 4-102 consecutive
    # turns without ever emitting one -- with no record anywhere of WHICH gate below refused.
    # `blocked` names the first failing gate per owned unclaimed throne so the next batch can be
    # read instead of guessed. It records only; it changes no decision.
    blocked = []
    for key, throne in obs.thrones.items():
        pid = int(key)
        site = provinces.get(pid, {})
        if site.get('owner') != obs.nation_id:
            continue
        if throne['site_id'] in claimed:
            continue
        if pid in besieged or site.get('under_siege'):
            blocked.append({'province': pid, 'throne': throne.get('name'), 'gate': 'under_siege'})
            continue
        counts = {'not_commander_or_dead': 0, 'not_orderable': 0, 'holy_unknown': 0,
                  'holy_below_3': 0, 'led_force_unobservable': 0, 'committed_elsewhere': 0,
                  'no_owned_route': 0}
        candidates = []
        for unit in obs.units:
            iid = unit.get('instance_id')
            inventory = unit.get('combat_inventory') or {}
            holy = (inventory.get('stored_magic_paths') or {}).get('H')
            if unit.get('nation') != obs.nation_id:
                continue
            if not unit.get('is_commander') or unit.get('current_hp', 0) <= 0:
                counts['not_commander_or_dead'] += 1
                continue
            if iid in busy or (orderable is not None and iid not in orderable):
                counts['not_orderable'] += 1
                continue
            if inventory.get('known') is not True or inventory.get('turn') != obs.turn:
                counts['holy_unknown'] += 1
                continue
            if type(holy) is not int or holy < 3:
                counts['holy_below_3'] += 1
                continue
            if True:
                led = ctx.features.get('led_squads') or {}
                squad_ids = list(led.get(iid, led.get(str(iid), ())) or unit.get('squads') or ())
                force = _claim_force(unit, obs.units, squad_ids)
                if force is None:
                    # the complete led force is not observable, so movement is unproven
                    counts['led_force_unobservable'] += 1
                    continue
                route = _route(unit, pid, provinces, obs.nation_id,
                               ctx.features.get('movement_traits') or {}, besieged, army=force)
                if not route:
                    counts['no_owned_route'] += 1
                    continue
                if route:
                    # A claimant may lead troops: a normal move keeps the commander and
                    # those squads together. Do not steal a commander already committed
                    # to a priced army deployment; that deployment owns the joint combat
                    # valuation and must release the commander first.
                    deployment = ctx.features.get('deployment_plan') or {}
                    committed = set(deployment.get('priced_unit_ids') or ())
                    committed.update(ctx.features.get('protected_unit_ids') or ())
                    if iid in committed or str(iid) in committed:
                        counts['committed_elsewhere'] += 1
                        continue
                    candidates.append((len(route), iid, route))
        if not candidates:
            blocked.append({'province': pid, 'throne': throne.get('name'),
                            'gate': max(counts, key=lambda k: counts[k]) if any(counts.values())
                                    else 'no_commander_seen',
                            'counts': {k: v for k, v in counts.items() if v}})
            continue
        _, iid, route = min(candidates)
        travelling = len(route) > 1
        orders.append(ProposedOrder('move' if travelling else 'set_map_order', iid,
            {'destination': route[1]} if travelling else {'order_code': 69, 'arg': 0},
            valuation=V.value(ctx, 2000.0 * throne['level'] / len(route), 'faith',
                f"{'travel to claim' if travelling else 'claim'} {throne['name']}: "
                f"{throne['level']} ascension points over {len(route)} travel/claim turns; "
                'experimental 2000 gold-equivalent per point; native outcome required; '
                'a traveling claimant retains existing squads under the same legal move',
                turns=1, changes={})))
        busy.add(iid)
    ctx.features['throne_claim_blocks'] = blocked
    return orders


def _claim_force(commander, units, squad_ids):
    """Return the observed commander plus its own live squad members.

    Squad ids are only meaningful inside the current owned province/nation view;
    do not let a stale or foreign observation satisfy a claimant's force check.
    """
    if not squad_ids:
        return [commander]
    wanted = set(squad_ids)
    members = [
        u for u in units
        if (u.get('nation') == commander.get('nation')
            and u.get('province') == commander.get('province')
            and not u.get('is_commander')
            and u.get('squad_id') in wanted
            and u.get('current_hp', 0) > 0)
    ]
    observed = {u.get('squad_id') for u in members}
    if observed != wanted:
        return None
    return [commander, *members]


def _route(unit, destination, provinces, nation, traits, besieged, *, army=None):
    """One current legal friendly edge per turn; recompute at the next observation."""
    from dominions.agent.movement import refusal

    start = unit.get('province')
    if start not in provinces or provinces[start].get('owner') != nation:
        return None
    queue = deque([[start]])
    visited = {start}
    while queue:
        path = queue.popleft()
        if path[-1] == destination:
            return path
        source = provinces[path[-1]]
        for pid in sorted(source.get('neighbours', [])):
            target = provinces.get(pid, {})
            if (pid in visited or target.get('owner') != nation or pid in besieged
                    or target.get('under_siege') or target.get('terrain') is None
                    or refusal(army or [unit], source, target, traits)):
                continue
            visited.add(pid)
            queue.append(path + [pid])
    return None
