"""Coordinator adapter: tentative lane bids, joint awards, then tactical execution."""
from copy import copy, deepcopy
from dataclasses import asdict, replace
from math import isfinite

from dominions.agent import value as V
from dominions.agent.deployment_planning import MAP_VERBS
from dominions.agent.leader_missions import Mission, allocate_packages
from dominions.agent.types import Lane, LaneResult

BIDDING_LANES = {Lane.ECONOMY, Lane.CHURCH, Lane.MILITARY, Lane.MAGIC}


def _awarded_throne_move(result, alternative, objective):
    """Return whether an awarded military package actually moves to the objective.

    A proposed order, or a package that lost overlap/allocation, must not receive
    strategic priority merely because the trajectory names a throne.
    """
    if not isinstance(objective, dict):
        return False
    province = objective.get('province')
    if type(province) is not int or not (objective.get('decisive_capture')
                                         or objective.get('imminent_rival')):
        return False
    if objective.get('own') is True or objective.get('claimed') is True:
        return False
    awarded = set(result.get('awarded', ()))
    for bid in result.get('bids', ()):
        key = bid.get('key')
        if key not in awarded or not str(key).startswith('military:'):
            continue
        leaders = set(bid.get('leaders') or ())
        if any(order.commander_iid in leaders
               and order.method == 'move'
               and order.args.get('destination') == province
               for order in alternative.orders):
            return True
    return False


def army_commitment(order):
    """Map actions whose combat estimate requires the complete selected force."""
    return (order.method in {'move', 'sneak'}
            or (order.method == 'set_map_order' and order.args.get('order_code') in (0, 31, 32)))


def construction_leaders(obs, ctx=None):
    """Leaders no mission may bid for: they are building a fort.

    `fort_projects` names a builder only once the engine has SEEN a `build` order, so on
    its own this set protected nobody who was still WALKING to his site. The standing
    commitment (`fort_commitment`) covers the walk too -- that is the whole point of it --
    and is added here so one reservation rule serves both halves of the same job.
    """
    locked = {i for p in (obs.nation_state or {}).get('fort_projects', [])
              for i in p.get('builder_ids', [])}
    if ctx is not None:
        from dominions.agent import fort_commitment

        locked |= fort_commitment.builders(obs, ctx)
    return locked


def valued(order):
    v = order.valuation
    return (v is not None and getattr(v, 'unit', None) == 'gold-eq'
            and type(v.value) in (int, float) and isfinite(v.value))


def proposal_view(obs, results, ctx=None):
    """Only hard reservations hide leaders while specialists generate proposals."""
    locked = construction_leaders(obs, ctx)
    view = {}
    for lane, result in results.items():
        if lane not in BIDDING_LANES:
            view[lane] = result
            continue
        orders = result.chosen_orders()
        fixed = locked | {o.commander_iid for o in orders
                          if o.method in MAP_VERBS and (o.method == 'build' or not valued(o))}
        retained = [o for o in orders if o.commander_iid is None or o.commander_iid in fixed]
        view[lane] = replace(result, orders=retained, proposal=None)
    return view


def resolve(obs, ctx, choices=None):
    """Compare military alternatives with competing missions before awarding."""
    choices = choices or {}
    military = ctx.lane_results.get(Lane.MILITARY)
    alternatives = military.proposal.alternatives if military and military.proposal else []
    if Lane.MILITARY in choices or len(alternatives) < 2:
        return _resolve_selected(obs, ctx, choices)
    trials = []
    best = None
    trajectory = ctx.features.get('trajectory') if isinstance(ctx.features, dict) else None
    objective = trajectory.get('throne_objective') if isinstance(trajectory, dict) else None
    if (not isinstance(trajectory, dict) or trajectory.get('turn') != obs.turn
            or not isinstance(objective, dict) or objective.get('turn') != obs.turn):
        objective = None
    for index in range(len(alternatives)):
        trial = copy(ctx)
        trial.lane_results = dict(ctx.lane_results)
        trial.features = dict(ctx.features)
        trial.features['execution_replan_reasons'] = dict(ctx.features.get('execution_replan_reasons', {}))
        result = _resolve_selected(obs, trial, {**choices, Lane.MILITARY: index})
        awarded = set(result['awarded'])
        total = sum(b['value'] for b in result['bids'] if b['key'] in awarded)
        residual_priority = (float(alternatives[index].features.get('residual_priority', 0.0) or 0.0)
                             if result.get('residual_awards') else 0.0)
        throne_awarded = _awarded_throne_move(result, alternatives[index], objective)
        trials.append({'alternative': index, 'plan': alternatives[index].plan,
                       'proposed_commanders': sorted({o.commander_iid for o in alternatives[index].orders
                                                       if o.commander_iid is not None}),
                       'awarded_value': total, 'residual_priority': residual_priority,
                       'offered_orders': [asdict(order) for order in alternatives[index].orders],
                       'allocation_bids': deepcopy(result['bids']),
                       'awarded_missions': list(result['awarded']),
                       'residual_awards': list(result.get('residual_awards') or []),
                       'reserved_ids': list(result['reserved_ids']),
                       'throne_awarded': throne_awarded})
        conquest = len(result.get('conquest_awards', []))
        if best is None or (throne_awarded, conquest, total, residual_priority) > (
                best[6], best[5], best[0], best[4]):
            best = (total, index, trial, result, residual_priority, conquest, throne_awarded)
    _, index, trial, result, _, _, _ = best
    ctx.lane_results = trial.lane_results
    ctx.features.update(trial.features)
    result['military_alternative_comparison'] = trials
    result['selected_military_alternative'] = index
    return result


def _resolve_selected(obs, ctx, choices=None):
    """Award current proposed missions before tactics; leave legality checks in synthesis.

    Uses already-discounted common-currency valuations, avoiding double discount.
    A move with no recorded horizon pays at least one turn of delay. No inferred
    travel route or probability is fabricated. Native construction is reserved.
    """
    choices = choices or {}
    own = {u['instance_id']: u for u in obs.units
           if u.get('nation') == obs.nation_id and u.get('is_commander') is True
           and 0 < u.get('current_hp', 0) < 2000}
    selected = {lane: result.chosen_orders(choices.get(lane, 0))
                for lane, result in ctx.lane_results.items() if lane in BIDDING_LANES}
    locked = construction_leaders(obs, ctx)
    fixed = locked | {o.commander_iid for orders in selected.values() for o in orders
                      if o.method in MAP_VERBS and (o.method == 'build' or not valued(o))}
    missions = []
    contents = {}
    residual_keys = set()
    conquest_keys = set()
    residual_leaders = set()
    military_result = ctx.lane_results.get(Lane.MILITARY)
    if military_result and military_result.proposal:
        index = choices.get(Lane.MILITARY, 0)
        if 0 <= index < len(military_result.proposal.alternatives):
            selected_military = military_result.proposal.alternatives[index]
            residual_leaders.update(selected_military.features.get('staging_commanders') or ())
            if selected_military.features.get('staging_without_combat_estimate'):
                residual_leaders.update(selected_military.features.get('priced_commanders') or ())
    bids = []
    for lane, orders in selected.items():
        groups = {}
        coupled = set()
        result = ctx.lane_results[lane]
        if lane == Lane.MILITARY and result.proposal:
            index = choices.get(lane, 0)
            if 0 <= index < len(result.proposal.alternatives):
                coupled = set(result.proposal.alternatives[index].features.get('coupled_commander_ids') or [])
        for order in orders:
            cid = order.commander_iid
            if cid not in own or order.method not in MAP_VERBS:
                continue
            # All commanders attacking from one source to one destination are
            # inseparable, as are their same-commander transfers and scripts.
            key = ((own[cid]['province'], order.args.get('destination'), order.method)
                   if lane == Lane.MILITARY and army_commitment(order) else (cid,))
            if cid in coupled:
                key = ('coupled siege',)
            groups.setdefault(key, set()).add(cid)
        for number, leaders in enumerate(groups.values()):
            if leaders & coupled and not coupled <= leaders:
                continue  # A missing/dead participant invalidates the coupled assessment.
            primary_leaders = set(leaders)
            package = [o for o in orders if o.commander_iid in primary_leaders]
            # A cross-commander reassignment is ordered as release by the old
            # leader, then muster by the moving leader.  The release is a hard
            # dependency even though its donor has no map verb in this mission.
            # Carry it with the winning package and lock the donor against a
            # competing duty; troop overlap also protects its standing army.
            mustered = {uid for o in package if o.method == 'muster'
                        for uid in o.args.get('unit_ids', [])}
            releases = [o for o in orders if o.method == 'release_troops'
                        and set(o.args.get('unit_ids', [])) & mustered]
            if any(not set(o.args.get('unit_ids', [])) <= mustered for o in releases):
                continue
            donors = {o.commander_iid for o in releases}
            if not donors <= set(own):
                continue
            leaders = primary_leaders | donors
            package += [o for o in releases if o not in package]
            if leaders & fixed:
                continue
            map_orders = [o for o in package if o.method in MAP_VERBS]
            if any(not valued(o) for o in map_orders):
                continue
            # A leader may have only one actual map duty in an offered mission.
            if len({o.commander_iid for o in map_orders}) != len(map_orders):
                continue
            score = sum(o.valuation.value * (
                V.DISCOUNT if o.method in {'move', 'sneak'} and not o.valuation.turns else 1
            ) for o in map_orders)
            troops = {i for o in package for i in o.args.get('unit_ids', [])}
            # Include current followers, not just newly mustered soldiers.
            led = ctx.features.get('led_squads') or {}
            squads = {(own[cid]['province'], s) for cid in leaders
                      for s in led.get(cid, led.get(str(cid), []))}
            if any(army_commitment(o) for o in map_orders):
                troops |= {u['instance_id'] for u in obs.units
                           if (u.get('province'), u.get('squad_id')) in squads
                           and u.get('nation') == obs.nation_id
                           and not u.get('is_commander')
                           and 0 < u.get('current_hp', 0) < 2000}
            key = f'{lane.value}:{number}'
            if lane == Lane.MILITARY and leaders and leaders <= residual_leaders:
                residual_keys.add(key)
                score = 0.0
            if (lane == Lane.MILITARY and result.proposal
                    and result.proposal.alternatives[choices.get(lane, 0)].features.get('conquest_priority')
                    and any(army_commitment(o) for o in map_orders)):
                conquest_keys.add(key)
            missions.append(Mission(key, frozenset(leaders), frozenset(troops), score))
            contents[key] = (lane, package)
            bids.append(dict(key=key, leaders=sorted(leaders), value=score,
                             methods=[o.method for o in map_orders],
                             valuation_turns=[o.valuation.turns for o in map_orders],
                             bases=[o.valuation.basis for o in map_orders],
                             troops=sorted(troops)))
    # Residual staging is assigned after the monetary optimizer. It cannot
    # consume an optimizer slot or alter a priced mission's award.
    conquest_awards = set()
    conquest_leaders, conquest_troops = set(), set()
    for mission in sorted((m for m in missions if m.key in conquest_keys),
                          key=lambda m: (-m.value, m.key)):
        if mission.leaders & (locked | conquest_leaders) or mission.troops & conquest_troops:
            continue
        conquest_awards.add(mission.key)
        conquest_leaders.update(mission.leaders)
        conquest_troops.update(mission.troops)
    awards = conquest_awards | set(allocate_packages([m for m in missions
        if m.key not in residual_keys and m.key not in conquest_keys
        and not m.leaders & conquest_leaders and not m.troops & conquest_troops]))
    # Zero-valued staging is a residual assignment, not a monetary bid. Add it
    # only after priced missions have won, and only when its resources remain
    # disjoint from those awarded missions and construction reservations.
    awarded_leaders = set()
    awarded_troops = set()
    for mission in missions:
        if mission.key in awards:
            awarded_leaders.update(mission.leaders)
            awarded_troops.update(mission.troops)
    for mission in missions:
        if mission.key not in residual_keys or mission.key in awards:
            continue
        if (mission.leaders & locked or mission.leaders & awarded_leaders
                or mission.troops & awarded_troops):
            continue
        awards.add(mission.key)
        awarded_leaders.update(mission.leaders)
        awarded_troops.update(mission.troops)
    from dominions.agent.execution_monitor import key as commitment_key

    replan_reasons = ctx.features.setdefault('execution_replan_reasons', {})
    for mission in missions:
        if mission.key not in awards:
            for order in contents[mission.key][1]:
                replan_reasons[commitment_key(order)] = (
                    f'current-turn package allocation did not award {mission.key}; '
                    f'value={mission.value}; awarded={sorted(awards)}'
                )
    # HANDING A COMMANDER ITS GEAR IS NOT A MISSION.  `equip_commander_item` is not a
    # MAP_VERB, so it never forms a bid; it only ever survived by riding inside the package
    # of a leader that ALSO won a map duty.  A leader holding no map duty at all therefore
    # lost its equipment silently -- not in `rejected`, not in `unvalued_duties`, nowhere.
    # Live `v12-round16`/g000: the magic lane forged Sword of Sharpness + Charcoal Shield for
    # the newly summoned Golem 3038 on turn 55 and proposed both equips from turn 56 onward;
    # every one was dropped here, and the Golem stood naked for the rest of the game.  The
    # equipment deadlocks itself: `combat_package_pipeline.deployment_orders` only gives a
    # chassis a map duty once its kit is COMPLETE, and the kit can never complete without one.
    # An equip contests no leader-turn and no troop -- its item is already reserved against
    # the treasury by the proposing portfolio -- so a commander with no map duty anywhere
    # this turn keeps it.  A commander that HAS a map duty is unchanged: its equip still
    # stands or falls with the mission it belongs to.
    duty_holders = {o.commander_iid for orders in selected.values() for o in orders
                    if o.method in MAP_VERBS}
    uncontested_equipment = {id(o) for orders in selected.values() for o in orders
                             if o.method == 'equip_commander_item'
                             and o.commander_iid not in duty_holders
                             and o.commander_iid not in locked}
    for lane, orders in selected.items():
        winning = {id(o) for key in awards if contents[key][0] == lane for o in contents[key][1]}
        preserved = [o for o in orders if o.commander_iid is None
                     or (o.commander_iid in fixed and (o.method == 'build'
                         or (o.commander_iid not in locked and not valued(o))))
                     or id(o) in winning or id(o) in uncontested_equipment]
        original = ctx.lane_results[lane]
        proposal = None
        accepted_plan = original.plan
        if lane == Lane.MAGIC and len(preserved) != len(orders):
            from collections import Counter
            counts = Counter(o.method for o in preserved)
            accepted_plan = 'Accepted magic orders: ' + (
                ', '.join(f'{count} {method}' for method, count in sorted(counts.items())) or 'none')
        if original.proposal and original.proposal.alternatives:
            selected_alt = original.proposal.alternatives[choices.get(lane, 0)]
            features = deepcopy(selected_alt.features)
            if accepted_plan != original.plan:
                features['proposed_plan'] = selected_alt.plan
            moving = {o.commander_iid for o in preserved if o.method in {'move', 'sneak'}}
            priced = set(features.get('priced_commanders') or [])
            if features.get('deployment_plan') and (not priced or not priced <= moving):
                features.pop('deployment_plan', None)
                features.pop('priced_commanders', None)
            # A post-allocation execution view: top retains selected metadata,
            # and an empty award cannot fall back to discarded proposal orders.
            proposal = replace(original.proposal, alternatives=[
                replace(selected_alt, orders=preserved, features=features, plan=accepted_plan)])
        ctx.lane_results[lane] = LaneResult(lane=lane, decider=original.decider,
            orders=preserved, plan=accepted_plan, stance=original.stance, proposal=proposal)
    residual_awards = sorted(awards & residual_keys)
    rejected = [dict(bid, reason=(
        'nonpositive explicit valuation' if bid['value'] <= 0
        else 'not selected by package allocation'))
        for bid in bids if bid['key'] not in awards]
    unvalued = [dict(lane=lane.value, commander=o.commander_iid, method=o.method,
                    reason='unvalued map duty uses existing reservation rules')
                for lane, orders in selected.items() for o in orders
                if o.method in MAP_VERBS and o.commander_iid in own and not valued(o)]
    equipment_kept = sorted(
        (dict(lane=lane.value, commander=o.commander_iid, item_id=o.args.get('item_id'),
              reason='equipment for a leader with no map duty contests no mission')
         for lane, orders in selected.items() for o in orders
         if id(o) in uncontested_equipment),
        key=lambda row: (row['lane'], row['commander'] or 0, row['item_id'] or 0))
    result = dict(turn=obs.turn, bids=bids, awarded=sorted(awards),
                  rejected=rejected, unvalued_duties=unvalued,
                  uncontested_equipment=equipment_kept,
                  conquest_awards=sorted(conquest_awards),
                  residual_awards=residual_awards, reserved_ids=sorted(fixed - {None}),
                  basis='joint package assignment using current lane valuations; construction reserved')
    ctx.features['leader_mission_allocation'] = result
    return result
