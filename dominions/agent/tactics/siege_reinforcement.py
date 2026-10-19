"""Price routed led reinforcements against current siege-work deficits."""
from dataclasses import replace

from dominions.agent import value as V
from dominions.agent.deployment_planning import committed_commanders
from dominions.agent.force_members import with_ridden_mounts
from dominions.agent.movement import refusal
from dominions.agent.siege_assessment import assess, force_work
from dominions.agent.types import Alternative, ProposedOrder


def propose(obs, ctx, pid, army, assessment, policy, value, siege_provinces, *, only_commanders=None):
    if assessment['storm_approved']:
        return []
    provinces = {p['province_id']: p for p in obs.provinces}
    own = {p for p, row in provinces.items() if row.get('owner') == obs.nation_id}
    busy = committed_commanders(ctx, pid)
    busy |= {i for p in (obs.nation_state or {}).get('fort_projects', []) for i in p.get('builder_ids', [])}
    orderable = ctx.features.get('orderable')
    led = ctx.features.get('led_squads') or {}
    alive = [u for u in obs.units if u.get('nation') == obs.nation_id and 0 < u.get('current_hp', 0) < 2000]
    candidates = []
    if only_commanders is None:
        # A continuing force need not purchase every local specialist's duty.
        # Offer its existing membership separately; ordinary source proposals
        # remain available and the allocator compares both each turn.
        for iid, prior in (ctx.features.get('siege_transit_arrivals') or {}).items():
            if prior.get('objective') == pid:
                candidates.extend(propose(obs, ctx, pid, army, assessment, policy, value,
                                          siege_provinces, only_commanders={iid}))
    for source in sorted(own - set(siege_provinces)):
        from dominions.agent.tactics.collector import _path

        path = _path(source, pid, {p: row.get('neighbours', []) for p, row in provinces.items()},
                     own - (set(siege_provinces) - {pid}))
        if not path or len(path) < 2:
            continue
        leaders = [u for u in alive if u.get('province') == source and u.get('is_commander')
                   and (only_commanders is None or u['instance_id'] in only_commanders)
                   and u['instance_id'] not in busy
                   and (orderable is None or u['instance_id'] in orderable)]
        groups = {}
        assembly = []
        for leader in leaders:
            iid = leader['instance_id']
            squads = led.get(iid, led.get(str(iid), []))
            troops = [u for u in alive if u.get('province') == source
                      and not u.get('is_commander') and not u.get('is_mount') and u.get('squad_id') in squads]
            if troops:
                groups[iid] = troops
        # Summons and event gifts arrive outside a squad.  A reinforcement bid
        # that only examines observed squads can therefore leave an immediately
        # usable force behind forever, even when compatible leaders stand beside
        # it.  Build the same typed, current-turn assignment used by attack
        # pricing and keep its musters in the priced movement package.
        free = [u for u in alive if u.get('province') == source
                and not u.get('is_commander') and not u.get('is_mount')
                and u.get('squad_id') is None]
        if free and leaders:
            from dominions.agent.deployment_planning import candidate, transfer_orders

            assignment = candidate(obs, ctx, source,
                                   [u['instance_id'] for u in leaders], path[1])
            if assignment and assignment.get('status') == 'planned' and assignment.get('transfers'):
                assembly = transfer_orders(obs, assignment, led,
                                           ctx.features.get('guard_squads'),
                                           protected_ids=ctx.features.get('protected_unit_ids') or ())
                assigned = {int(i): int(cid) for i, cid in assignment['assignments'].items()}
                selected_ids = set(assignment['priced_unit_ids'])
                groups = {cid: [u for u in alive if u['instance_id'] in selected_ids
                                and assigned.get(u['instance_id']) == cid
                                and not u.get('is_commander') and not u.get('is_mount')]
                          for cid in set(assigned.values())}
                groups = {cid: troops for cid, troops in groups.items() if troops}
        if not groups:
            continue
        soldiers = {u['instance_id']: u for group in groups.values() for u in group}
        arrivals = ctx.features.get('siege_transit_arrivals') or {}
        transit = set()
        if source not in set(ctx.features.get('threats') or []):
            for iid, troops in groups.items():
                prior = arrivals.get(iid, {})
                if (prior.get('objective') == pid and prior.get('destination') == source
                        and {u['instance_id'] for u in troops} <= set(prior.get('members', []))):
                    transit.add(iid)
        # An exposed province retains a reserve; existing construction and other
        # ongoing sieges cannot be cannibalized by this mission.
        remaining = sum(u.get('province') == source and not u.get('is_commander')
                        and not u.get('is_mount') and u['instance_id'] not in soldiers for u in alive)
        exposed = source in set(ctx.features.get('threats') or []) or any(
            n not in own and not (provinces.get(n, {}).get('owner') == 0
                                  and provinces.get(n, {}).get('owner_observed') is True)
            for n in provinces[source].get('neighbours', []))
        # Confirmed independent territory alone does not justify pinning half
        # the army. Unknown borders and current threat evidence retain reserves.
        if exposed and remaining < len(soldiers):
            # A whole-source rejection hides feasible smaller detachments.
            # Keep complete led groups and the existing at-least-half reserve.
            transit_count = sum(len(groups[i]) for i in transit)
            capacity = (remaining + len(soldiers) - transit_count) // 2
            selected = {i: groups[i] for i in transit}
            for iid in sorted(set(groups) - transit, key=lambda i: (-len(groups[i]), i)):
                if len(groups[iid]) <= capacity:
                    selected[iid] = groups[iid]
                    capacity -= len(groups[iid])
            if not selected:
                continue
            groups = selected
            soldiers = {u['instance_id']: u for group in groups.values() for u in group}
            remaining = sum(u.get('province') == source and not u.get('is_commander')
                            and not u.get('is_mount') and u['instance_id'] not in soldiers for u in alive)
            if assembly:
                # The first assignment covered every feasible local leader.  The
                # exposed-source reserve may retain only a subset of those groups;
                # rebuild against that exact detachment so muster dependencies and
                # any cross-commander releases agree with the commanders that move.
                retained = set(soldiers)
                excluded = [u['instance_id'] for u in alive if u.get('province') == source
                            and not u.get('is_commander') and u['instance_id'] not in retained]
                narrowed = candidate(obs, ctx, source, sorted(groups), path[1],
                                     excluded_unit_ids=excluded)
                if not narrowed or narrowed.get('status') != 'planned':
                    continue
                assembly = transfer_orders(obs, narrowed, led,
                                           ctx.features.get('guard_squads'),
                                           protected_ids=ctx.features.get('protected_unit_ids') or ())
                assigned = {int(i): int(cid) for i, cid in narrowed['assignments'].items()}
                selected_ids = set(narrowed['priced_unit_ids'])
                groups = {cid: [u for u in alive if u['instance_id'] in selected_ids
                                and assigned.get(u['instance_id']) == cid
                                and not u.get('is_commander') and not u.get('is_mount')]
                          for cid in set(assigned.values())}
                groups = {cid: troops for cid, troops in groups.items() if troops}
                soldiers = {u['instance_id']: u for group in groups.values() for u in group}
                if not groups:
                    continue
        reinforcement = with_ridden_mounts([u for u in leaders if u['instance_id'] in groups]
                                          + list(soldiers.values()), alive)
        if any(refusal(reinforcement, provinces[a], provinces[b],
                       ctx.features.get('movement_traits') or {}) for a, b in zip(path, path[1:])):
            continue
        work = force_work(reinforcement, ctx.features.get('gamedata_db'))
        deficit = max((s.get('additional_work') or 0 for s in assessment['siege_scenarios']), default=0)
        breached = all(s.get('status') == 'breached' for s in assessment['siege_scenarios'])
        future = assess(obs, ctx, pid, army + reinforcement, policy, breached=breached, target_value=value)
        # This is a current-state conditional plan. Arrival does not authorize
        # next turn's storm; the live planner must re-evaluate it then.
        assault_gain = breached and future['storm_approved']
        if not assault_gain and (work is None or work <= 0 or deficit <= 0):
            continue
        fraction = 1 if assault_gain else min(1, work / deficit)
        travel_turns = len(path) - 1
        bid = value * fraction / (travel_turns + 1)
        tag = V.value(ctx, bid, 'land', 'reinforce current siege: marginal work or assault adequacy',
                      turns=travel_turns + 1, changes={})
        share = replace(tag, value=tag.value / len(groups), raw=tag.raw / len(groups))
        moves = [ProposedOrder('move', iid, {'destination': path[1]}, share) for iid in groups]
        if assembly:
            moving = set(groups)
            mustered = {uid for order in assembly if order.method == 'muster'
                        for uid in order.args.get('unit_ids', [])}
            if (any(order.method == 'muster' and order.commander_iid not in moving
                    for order in assembly)
                    or any(order.method == 'release_troops'
                           and not set(order.args.get('unit_ids', [])) <= mustered
                           for order in assembly)):
                continue
            dependency = replace(share, value=0., raw=0.,
                basis=f'assembly dependency for siege reinforcement at turn {obs.turn}')
            for order in assembly:
                order.valuation = dependency
        candidates.append(Alternative(
            orders=assembly + moves,
            plan=f'reinforce siege at {pid} from {source}', score=bid,
            features={'mission': 'siege reinforcement', 'from': source, 'to': pid,
                      'priced_commanders': list(groups), 'siege_work_added': work,
                      'assignment_dependency': bool(assembly),
                      'siege_work_deficit': deficit, 'arrival_turn': obs.turn + travel_turns,
                      'route': path, 'travel_turns': travel_turns,
                      'requires_route_recheck': True,
                      'verified_transit_commanders': sorted(transit & groups.keys()),
                      'reserve_soldiers': remaining,
                      'conditional_arrival_assessment': future, 'requires_arrival_recheck': True}))
    return candidates


def joint_alternative(alternatives, target_value):
    """Combine disjoint donor provinces; cap additive marginal-work credit."""
    selected, leaders, sources = [], set(), set()
    for candidate in sorted(alternatives, key=lambda a: -a.score):
        ids = {o.commander_iid for o in candidate.orders}
        source = candidate.features.get('from')
        if source is None or source in sources or ids & leaders:
            continue
        selected.append(candidate)
        leaders |= ids
        sources.add(source)
    if len(selected) < 2:
        return None
    raw = sum(o.valuation.raw for a in selected for o in a.orders if o.valuation)
    # Individual work bids are hypotheses, not independent captures. Never give
    # their sum more than the maximal one-hop reinforcement credit.
    scale = min(1., max(0., target_value) / 2 / raw) if raw > 0 else 0.
    orders = [replace(o, valuation=replace(o.valuation,
              raw=o.valuation.raw * scale, value=o.valuation.value * scale))
              for a in selected for o in a.orders if o.valuation]
    return Alternative(orders=orders, plan='joint siege reinforcement',
        score=sum(a.score for a in selected) * scale,
        features={'mission':'siege reinforcement',
                  'reinforcement_groups':[dict(a.features) for a in selected],
                  'priced_commanders':sorted(leaders),
                  'credit_scale':scale,
                  'basis':'capped sum of current marginal-work bids; arrival assessments remain separate'})
