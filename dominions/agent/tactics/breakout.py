"""Current-report breakout bids for ANY besieged fort of ours; existing led squads, no PD duplication.

Plain English. A fort of ours is besieged when an enemy army takes the surface of the
province and our troops shut themselves inside the walls. The garrison can sit there
(the engine's default, Maintain Siege on their side and nothing on ours) or it can
SALLY -- the Break Siege order (manual p52: "orders units besieged in a fortress to
fight a battle against the enemy units in that province"). Sallying is the case the
user means by "a good defense can be a good offense": the besieging army is standing
in the open next to our walls, and our garrison gets to choose the fight.

This module used to look at the CAPITAL and nowhere else, and that one line is what
made it dead code. Measured over the 36 finished v12 corpus games: `propose` ran 4,179
times, and 3,924 of those (94%) were refused with `no observed enemy-held capital fort`
-- the capital gate, not the odds, not the army, not the value. It reached the combat
model 190 times and issued an order zero times: across 211,544 map orders written in
those 36 games there is not one Break Siege (order 32).

What that cost, measured the same way (a fort province whose surface an enemy nation
holds while >= 10 of our units stand in it): 71 besieged-garrison episodes over 351
army-turns, in 18 of the 36 games. 30 of those episodes ran three turns or longer,
294 army-turns between them. The worst three were 298 units locked up for 50
consecutive turns, 513 units for 18, and 440 units for 19 -- whole field armies out of
the war while the empire lost provinces elsewhere.

So the province set is now every fort we are reported besieged in, and the capital is
simply one member of it. NOTHING ELSE MOVES: the besieger report, the combat estimate,
the 0.80 probability floor, the preservation refusal and the positive-value gate are the
same gates in the same order. The "explicit fort-owner signal" the old docstring asked
for turns out to already be required one line further down -- `scout_army.estimate`
returns `army_scope == 'besieging_army'` only for the native text "The besieging enemy
army is about N units large", which the engine writes about a fort WE hold under siege.
The capital check sat on top of a signal that was already specific, and only narrowed it.

When more than one garrison could sally, the bids compete on expected value and the best
one is offered; `ctx.features['breakout_candidates']` keeps every province's assessment,
refusals included, so a turn that sallied nowhere still says why for each fort.
"""
import json
import math
from dataclasses import replace

from dominions.agent import value as V
from dominions.agent.beliefs.scout_army import estimate
from dominions.agent.deployment_planning import candidate, committed_commanders, transfer_orders
from dominions.agent.force_members import with_ridden_mounts
from dominions.agent.types import Alternative, ProposedOrder


def besieged_forts(obs):
    """Provinces holding a fort of ours whose surface an enemy now controls.

    Ownership flipping away from us while our units are still in the province is the
    besieged-garrison shape; the besieger REPORT (below) is what confirms it. The
    capital is ordered first so a single-fort game keeps its previous behaviour
    byte-for-byte, and the rest follow by province id so two runs cannot disagree.
    """
    capital = (obs.nation_state or {}).get('capital_id')
    here = {u.get('province') for u in obs.units if u.get('nation') == obs.nation_id}
    rows = [p for p in (obs.provinces or ())
            if p.get('has_fort') and p.get('owner') not in (None, obs.nation_id)
            and p.get('province_id') in here]
    return sorted(rows, key=lambda p: (p['province_id'] != capital, p['province_id']))


def _bid(obs, ctx, policy, province, model, store, busy, orderable, led):
    """Price one besieged garrison's sally. Returns (Alternative | None, diagnostic)."""
    pid = province['province_id']
    diagnostic = {'turn': obs.turn, 'status': 'rejected', 'reason': None, 'province': pid}

    def reject(reason):
        diagnostic['reason'] = reason
        return None, diagnostic

    report = estimate(province, obs.turn, model.unit_names, {})
    if not report or report['army_scope'] != 'besieging_army':
        return reject('no current besieger report')
    local = [u for u in obs.units if u.get('nation') == obs.nation_id
             and u.get('province') == pid and 0 < u.get('current_hp', 0) < 2000]
    commanders = [u for u in local if u.get('is_commander') and u['instance_id'] not in busy
                  and (orderable is None or u['instance_id'] in orderable)]
    squads = {s for c in commanders for s in led.get(c['instance_id'], led.get(str(c['instance_id']), []))}
    soldiers = [u for u in local if not u.get('is_commander') and not u.get('is_mount')
                and u.get('squad_id') in squads]
    plan = candidate(obs, ctx, pid, [c['instance_id'] for c in commanders], pid)
    assembly = []
    if plan is not None:
        selected = set(plan['assignments'])
        soldiers = [u for u in local if u['instance_id'] in selected and not u.get('is_commander')
                    and not u.get('is_mount')]
        try:
            assembly = transfer_orders(obs, plan, led, ctx.features.get('guard_squads'),
                                       protected_ids=ctx.features.get('protected_unit_ids') or ())
        except ValueError as exc:
            return reject(f'breakout assembly unavailable: {exc}')
        diagnostic['assembly'] = plan
    diagnostic.update(commanders=[c['instance_id'] for c in commanders], soldiers=len(soldiers))
    if not soldiers:
        return reject('no available led soldiers')
    army = with_ridden_mounts(commanders + soldiers, local)
    hypothesis = dict(turn=obs.turn, province=pid, lines=json.dumps(report['type_counts']),
                      est_total=report['reported_total'], pd_type_counts={}, pd_commander_counts={},
                      basis='current besieger report; hypothetical equal mix; commanders unknown',
                      scout_army_hypothesis=report)
    from dominions.agent.gem_investment import current_replacement_prices

    replacement = current_replacement_prices(obs)
    replacement.update(ctx.features.get('gnn_replacement_prices') or {})
    kwargs = {'replacement_prices': replacement} if replacement else {}
    diagnostic['replacement_prices'] = replacement
    result = model.gnn_estimate(army, obs.turn, hypothesis, **kwargs)
    if result is None or len(result) != 4:
        return reject('combat estimate unavailable')
    p, lt, lg, sg = result
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in result):
        return reject('invalid combat estimate')
    diagnostic.update(p_win=p, exp_loss_troops=lt, exp_loss_gold=lg, stack_gold=sg)
    value = V.province_value(store, obs.turn, pid)
    option = dict(p_win=p, exp_loss_troops=lt, exp_loss_gold=lg, stack_gold=sg,
                  stack_n=len(soldiers), stack_soldiers=len(soldiers))
    if p > 1:
        return reject('invalid win probability')
    if p < policy.threshold:
        return reject('win probability below threshold')
    preservation = policy.preservation_refusal(option, target_value=value)
    if preservation:
        return reject(str(preservation))
    ev = p * value - lg
    diagnostic['expected_value'] = ev
    if ev <= 0:
        return reject('nonpositive recovery value')
    diagnostic.update(status='proposed', reason=None)
    tag = V.value(ctx, ev, 'force', 'break siege: modeled recovery value minus battle loss',
                  turns=1, changes={})
    share = replace(tag, value=tag.value / len(commanders), raw=tag.raw / len(commanders))
    movement = [ProposedOrder('set_map_order', c['instance_id'], {'order_code': 32}, share)
                for c in commanders]
    for order in assembly:
        order.valuation = replace(tag, value=0.0, raw=0.0,
                                  basis='breakout assembly dependency; benefit priced with breakout')
    return Alternative(orders=assembly + movement, plan=f'break siege at {pid}', score=ev, value=p,
                       features={'mission': 'breakout', 'from': pid, 'to': pid, 'p_win': p,
                                 'exp_loss_gold': lg, 'priced_commanders': [c['instance_id'] for c in commanders],
                                 'priced_unit_ids': [u['instance_id'] for u in army],
                                 'besieger_hypothesis': hypothesis, 'calibration': 'unverified'}), diagnostic


def propose(obs, ctx, policy):
    diagnostic = {'turn': obs.turn, 'status': 'rejected', 'reason': None}
    ctx.features['breakout_diagnostic'] = diagnostic
    ctx.features['breakout_candidates'] = []

    def reject(reason):
        diagnostic['reason'] = reason
        return None

    store = ctx.features.get('beliefs')
    model = getattr(store, '_attack_odds_model', None)
    if not callable(getattr(model, 'gnn_estimate', None)):
        return reject('combat model unavailable')
    provinces = besieged_forts(obs)
    if not provinces:
        diagnostic['province'] = (obs.nation_state or {}).get('capital_id')
        return reject('no observed enemy-held fort of ours')
    busy = committed_commanders(ctx, None)
    busy |= {i for p in (obs.nation_state or {}).get('fort_projects', []) for i in p.get('builder_ids', [])}
    orderable = ctx.features.get('orderable')
    led = ctx.features.get('led_squads') or {}
    bids = []
    for province in provinces:
        bid, assessment = _bid(obs, ctx, policy, province, model, store, busy, orderable, led)
        ctx.features['breakout_candidates'].append(assessment)
        if bid is not None:
            bids.append((bid.score, province['province_id'], bid, assessment))
    if not bids:
        # The furthest-advanced refusal is the informative one: a fort that reached the
        # odds model says more than one with no besieger report at all.
        depth = {'no current besieger report': 0, 'no available led soldiers': 1}
        ranked = sorted(ctx.features['breakout_candidates'],
                        key=lambda d: -depth.get(d['reason'], 2))
        ctx.features['breakout_diagnostic'] = ranked[0]
        return None
    bids.sort(key=lambda b: (-b[0], b[1]))
    ctx.features['breakout_diagnostic'] = bids[0][3]
    return bids[0][2]
