"""One paid reinforcement step toward recovery, revalued on current siege evidence.

`profile` names which declared ritual to cost/build (see configs/ritual_investments.yaml);
the caller tries every currently-affordable profile and keeps the best net gain.
"""
import math
from copy import copy

from dominions.agent import value as V
from dominions.agent.tactics.breakout import propose
from dominions.agent.types import ProposedOrder
from dominions.formats.message_intel import held_laboratory


def choice(obs, ctx, orders, config, profile, research_gold):
    capital = (obs.nation_state or {}).get('capital_id')
    province = next((p for p in obs.provinces if p['province_id'] == capital), None)
    if (not province or province.get('owner') == obs.nation_id
            or not held_laboratory(province, obs.nation_id, obs.turn)):
        return None
    local = {u['instance_id']: u for u in obs.units if u.get('province') == capital}
    from dominions.agent.lanes.military import ExpansionDecider

    settings = ctx.features.get('military_investment_policy') or {}
    if settings.get('turn') != obs.turn:
        ctx.features['ritual_investment_assessments'].append({
            'turn': obs.turn, 'target': capital, 'rejection': 'current military policy unavailable'})
        return None
    policy = ExpansionDecider(**{k: settings[k] for k in
                               ('threshold', 'min_troops', 'max_loss_fraction')})

    def forecast(observation):
        trial = copy(ctx)
        trial.features = dict(ctx.features)
        propose(observation, trial, policy)
        return trial.features.get('breakout_diagnostic', {})

    before = forecast(obs)
    if 'p_win' not in before:
        return None
    value = V.province_value(ctx.features['beliefs'], obs.turn, capital)
    best = None
    for prior in orders:
        caster = local.get(prior.commander_iid, {})
        inv = caster.get('combat_inventory') or {}
        paths = inv.get('stored_magic_paths') or {}
        if (prior.method != 'set_map_order' or prior.args.get('order_code') != 4
                or caster.get('type_id') != 325 or caster.get('nation') != obs.nation_id
                or not caster.get('is_commander') or caster.get('current_hp', 0) <= 0
                or inv.get('turn') != obs.turn or inv.get('known') is not True
                or inv.get('items_by_slot') != {} or paths.get('E', 0) < 2):
            continue
        hypothetical = copy(obs)
        first = max(u['instance_id'] for u in obs.units) + 1
        future = [dict(instance_id=first+i, type_id=profile['unit_type'], nation=obs.nation_id,
                       province=capital, current_hp=profile['hp'], full_hp=profile['hp'],
                       is_commander=profile['is_commander'], is_mount=False, squad_id=None)
                  for i in range(profile['quantity'])]
        hypothetical.units = obs.units + future
        after = forecast(hypothetical)
        if after.get('status') != 'proposed':
            ctx.features['ritual_investment_assessments'].append({
                'turn': obs.turn, 'target': capital, 'caster': prior.commander_iid,
                'profile': profile['id'],
                'rejection': 'reinforced army fails current deployment policy',
                'deployment_reason': after.get('reason'), 'before': before, 'after': after})
            continue
        assignments = after.get('assembly', {}).get('assignments', {})
        if 'p_win' not in after or any(u['instance_id'] not in assignments for u in future):
            continue
        research = (5 + 2 * sum(v for p, v in paths.items() if p != 'H')) * research_gold
        # Both alternatives are evaluated at the next opportunity to break out;
        # neither grants an immediate attack with troops that do not exist yet.
        gain = (config['turn_discount'] * ((after['p_win'] - before['p_win']) * value
               + before['exp_loss_gold'] - after['exp_loss_gold'])
               - profile['gem_cost'] * config['earth_gem_gold'] - research)
        evidence = dict(turn=obs.turn, target=capital, caster=prior.commander_iid,
                        profile=profile['id'], before=before, after=after, net_gain=gain,
                        gem_cost=profile['gem_cost'],
                        gem_opportunity_price=config['earth_gem_gold'], research_cost=research,
                        scope='one-turn siege recovery counterfactual; future besieger changes unmodeled')
        ctx.features['ritual_investment_assessments'].append(evidence)
        if math.isfinite(gain) and gain > 0 and (best is None or gain > best['net_gain']):
            best = dict(replaces=prior, order=ProposedOrder('cast_ritual', prior.commander_iid,
                        {'spell_id': profile['spell_id']}), net_gain=gain, basis=evidence,
                        counterfactual_units=future)
    return best
