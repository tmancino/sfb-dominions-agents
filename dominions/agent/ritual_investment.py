"""Current-state counterfactual ritual investment; never materialize future units.

Evaluates every ritual declared in configs/ritual_investments.yaml (not one fixed
spell) against its OWN current research/path/gem requirements, and picks whichever
affordable, castable option has the best net gain this turn. One reachable
campaign objective, one bare Smith, one paid batch per profile considered. Uses
the same army assignment and outcome model as movement. Future defender
evolution and loss of lab access remain uncalibrated; the discount is an
explicit hypothesis.
"""
import math
import sqlite3
from copy import copy
from pathlib import Path

from dominions.agent.deployment_planning import price_candidate
from dominions.agent.research_state import observed_levels
from dominions.agent.types import ProposedOrder
from omegaconf import OmegaConf


def _objective_targets(obs, mission, committed):
    """Choose visible objectives without turning a ritual into a new war.

    Strategy goal provinces can be defensive own provinces.  In that case use
    the strategy's already-selected enemy nation, if present, and let the
    existing route/pricing gates decide whether a particular province is
    reachable and valuable.  Expansion may use visible independents; other
    routes do not invent an enemy target.
    """
    nation = obs.nation_id
    provinces = {p['province_id']: p for p in obs.provinces}
    committed = set(committed or ())
    goals = set(mission.get('goal_provinces') or ())
    selected = {pid: provinces[pid] for pid in goals
                if pid in provinces and provinces[pid].get('owner') != nation
                and pid not in committed}
    if selected:
        return selected, 'explicit current campaign goals'

    target_nation = mission.get('target')
    if type(target_nation) is int and target_nation != nation:
        selected = {pid: p for pid, p in provinces.items()
                    if p.get('owner') == target_nation and pid not in committed}
        if selected:
            return selected, 'current strategy enemy target; defensive goals were own provinces'

    if mission.get('route') == 'expand':
        selected = {pid: p for pid, p in provinces.items()
                    if p.get('owner') == 0 and pid not in committed}
        if selected:
            return selected, 'visible independent frontier under expansion strategy'
    return {}, 'no current non-own objective selected; no extra war target invented'


def _affordable_profiles(config, obs, db):
    """Every declared ritual whose OWN research, gem stock, and unit data hold now.

    Not a caster check (a specific mage's stored paths still gate each attempt
    below); this only rules out profiles no current mage could ever satisfy.
    """
    levels = observed_levels(obs)
    stock = ((obs.nation_state or {}).get('gem_stock_by_path') or {})
    candidates = [p for p in config.get('profiles', ())
                  if p.get('gem_path') == 'E'  # current_earth_price only prices Earth
                  and levels.get(p['research']['school'], 0) >= p['research']['level']
                  and stock.get('earth', 0) >= p['gem_cost']]
    if not candidates:
        return []
    live = []
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as con:
        for profile in candidates:
            row = con.execute('SELECT hp FROM BaseU WHERE id=?', (profile['unit_type'],)).fetchone()
            if row is None or int(row[0] or 0) <= 0:
                continue
            live.append({**profile, 'hp': int(row[0])})
    return live


def choice(obs, ctx, store, orders, *, research_gold):
    config = OmegaConf.to_container(OmegaConf.load(
        Path(__file__).resolve().parents[1] / 'configs/ritual_investments.yaml'), resolve=True)
    ctx.features['ritual_investment_assessments'] = []
    mission = ctx.features.get('trajectory') or {}
    db = ctx.features.get('gamedata_db')
    if config.get('enabled') is not True or obs.nation_id != 60 or mission.get('turn') != obs.turn or not db or store is None:
        return None
    from dominions.agent.gem_investment import current_earth_price

    config['earth_gem_gold'] = current_earth_price(obs.nation_state, config)
    profiles = _affordable_profiles(config, obs, db)
    if not profiles:
        return None
    targets, goal_basis = _objective_targets(
        obs, mission, ctx.features.get('ritual_committed_targets', set()))
    values = {r['province']: r for r in store.read('belief_province_value', turn=obs.turn)}
    provinces = {p['province_id']: p for p in obs.provinces}
    units = {u['instance_id']: u for u in obs.units}
    if len(units) != len(obs.units):
        return None
    first_id = max(units, default=0) + 1
    from dominions.agent.siege_ritual_investment import choice as recovery_choice

    best = None
    if (obs.nation_state or {}).get('capital_id') not in ctx.features.get('ritual_committed_targets', set()):
        for profile in profiles:
            pricing_ctx = _profile_pricing_ctx(ctx, config, profile)
            candidate = recovery_choice(obs, pricing_ctx, orders, config, profile, research_gold)
            if candidate is not None and (best is None or candidate['net_gain'] > best['net_gain']):
                best = candidate
    for profile in profiles:
        pricing_ctx = _profile_pricing_ctx(ctx, config, profile)
        for prior in orders:
            if prior.method != 'set_map_order' or prior.args.get('order_code') != 4:
                continue
            caster = units.get(prior.commander_iid, {})
            inv = caster.get('combat_inventory') or {}
            paths = inv.get('stored_magic_paths') or {}
            source = provinces.get(caster.get('province'), {})
            if (caster.get('type_id') != 325 or caster.get('nation') != obs.nation_id
                    or not caster.get('is_commander') or caster.get('current_hp', 0) <= 0
                    or inv.get('known') is not True or inv.get('turn') != obs.turn
                    or inv.get('items_by_slot') != {}
                    or any(paths.get(p, 0) < n for p, n in profile['paths'].items())
                    or source.get('owner') != obs.nation_id or not source.get('has_lab')
                    or source.get('under_siege')):
                continue
            for target in sorted(targets):
                funded_source = ctx.features.get('ritual_target_sources', {}).get(target)
                if funded_source is not None and funded_source != source['province_id']:
                    continue  # Separate armies cannot each claim the entire conquest benefit.
                value = values.get(target, {}).get('value_gold')
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    continue
                option = {'from_province': source['province_id'], 'to_province': target,
                          'owner_est': targets[target].get('owner')}
                base, base_plan = price_candidate(obs, pricing_ctx, store, option, [prior.commander_iid])
                hypothetical = copy(obs)
                future = [dict(instance_id=first_id+i, type_id=profile['unit_type'], nation=obs.nation_id,
                               province=source['province_id'], current_hp=profile['hp'],
                               full_hp=profile['hp'], is_commander=profile['is_commander'], is_mount=False,
                               squad_id=None) for i in range(profile['quantity'])]
                hypothetical.units = obs.units + future
                upgraded, plan = price_candidate(hypothetical, pricing_ctx, store, option, [prior.commander_iid])
                evidence = {'turn': obs.turn, 'caster': prior.commander_iid, 'target': target,
                            'profile': profile['id'], 'base': base, 'with_summons': upgraded,
                            'goal_basis': goal_basis,
                            'base_pricing_status': (base_plan or {}).get('pricing_status'),
                            'reinforced_pricing_status': (plan or {}).get('pricing_status'),
                            'scope': 'counterfactual only; future unit IDs are not orders or observations'}
                ctx.features['ritual_investment_assessments'].append(evidence)
                if base is None or upgraded is None or not plan or any(
                        u['instance_id'] not in plan['assignments'] for u in future):
                    evidence['blocked'] = 'both outcome estimates and full summoned leadership required'
                    continue
                base_ids = set(base_plan['priced_unit_ids']) if base_plan and 'priced_unit_ids' in base_plan else {prior.commander_iid}
                reinforced_ids = set(plan.get('priced_unit_ids') or (base_ids | {u['instance_id'] for u in future}))
                base_route = route(obs, [u for u in obs.units if u['instance_id'] in base_ids],
                                   source['province_id'], target, pricing_ctx, config['max_march_turns'])
                reinforced_route = route(hypothetical, [u for u in hypothetical.units if u['instance_id'] in reinforced_ids],
                                         source['province_id'], target, pricing_ctx, config['max_march_turns'])
                evidence.update(baseline_route=base_route, reinforced_route=reinforced_route)
                if not base_route or not reinforced_route:
                    evidence['blocked'] = 'current legal route through owned provinces unavailable'
                    continue
                baseline_delay = len(base_route) - 1
                reinforced_delay = len(reinforced_route)  # one additional ritual turn
                discount = config['turn_discount']
                research_cost = (5 + 2 * sum(n for p, n in paths.items() if p != 'H')) * research_gold
                before = base['p_win'] * value - base['exp_loss_gold']
                after = upgraded['p_win'] * value - upgraded['exp_loss_gold']
                net = (discount**reinforced_delay * after - discount**baseline_delay * before
                       - profile['gem_cost'] * config['earth_gem_gold'] - research_cost)
                evidence.update(net_gain=net, gem_cost=profile['gem_cost'], research_opportunity_cost=research_cost,
                                effect_delay_turns=reinforced_delay, baseline_delay_turns=baseline_delay,
                                valuation_basis='uncalibrated current-defender counterfactual and time discount')
                if math.isfinite(net) and net > 0 and (best is None or net > best['net_gain']):
                    best = {'replaces': prior, 'order': ProposedOrder('cast_ritual', prior.commander_iid,
                            {'spell_id': profile['spell_id']}), 'net_gain': net, 'basis': evidence,
                            'counterfactual_units': future}
    return best


def _profile_pricing_ctx(ctx, config, profile):
    """A pricing context that values this profile's future unit, and no other."""
    unit_gold = profile['gem_cost'] * config['earth_gem_gold'] / profile['quantity']
    pricing_ctx = copy(ctx)
    pricing_ctx.features = dict(ctx.features)
    pricing_ctx.features['unit_value'] = {**(ctx.features.get('unit_value') or {}),
                                          profile['unit_type']: unit_gold}
    pricing_ctx.features['gnn_replacement_prices'] = {
        **ctx.features.get('gnn_replacement_prices', {}), profile['unit_type']: unit_gold}
    return pricing_ctx


def route(obs, army, source, target, ctx, max_steps):
    """Shortest legal path over known owned intermediates; one edge per turn estimate.

    Friendly routes are current-state hypotheses and must be rechecked after each
    host. No shortcut through hostile provinces, siege, or unknown ownership.
    """
    from collections import deque

    from dominions.agent.movement import refusal

    provinces = {p['province_id']: p for p in obs.provinces}
    if not army or source not in provinces or target not in provinces:
        return None
    queue = deque([[source]])
    seen = {source}
    while queue:
        path = queue.popleft()
        if len(path) - 1 >= max_steps:
            continue
        previous = provinces[path[-1]]
        for neighbour in sorted(previous.get('neighbours') or []):
            site = provinces.get(neighbour)
            if (neighbour in seen or site is None or site.get('under_siege')
                    or (neighbour != target and site.get('owner') != obs.nation_id)
                    or refusal(army, previous, site, ctx.features.get('movement_traits') or {})):
                continue
            updated = path + [neighbour]
            if neighbour == target:
                return updated
            seen.add(neighbour)
            queue.append(updated)
    return None


def portfolio(obs, ctx, store, orders, *, research_gold, first=None):
    """Fund independent positive reinforcements against a shared current treasury.

    Reprice each additional batch against previously funded hypothetical troops.
    A target's conquest benefit belongs to one source army; repeated investments
    in that army receive only incremental benefit. Engine observations stay intact.
    """
    shadow = copy(obs)
    shadow.units = list(obs.units)
    shadow.nation_state = dict(obs.nation_state or {})
    stock = dict(shadow.nation_state.get('gem_stock_by_path') or {})
    shadow.nation_state['gem_stock_by_path'] = stock
    trial = copy(ctx)
    trial.features = dict(ctx.features)
    trial.features['ritual_committed_targets'] = set()
    trial.features['ritual_target_sources'] = {}
    remaining = list(orders)
    units = {u['instance_id']: u for u in obs.units}
    selected, assessments = [], []
    pending = first
    if first is not None:
        assessments.extend(ctx.features.get('ritual_investment_assessments', []))
    while remaining and stock.get('earth', 0) > 0:
        candidate = pending
        pending = None
        if candidate is None:
            candidate = choice(shadow, trial, store, remaining, research_gold=research_gold)
            assessments.extend(trial.features.get('ritual_investment_assessments', []))
        if candidate is None:
            break
        prior = candidate['replaces']
        source = units.get(prior.commander_iid, {}).get('province')
        target = candidate['basis'].get('target')
        cost = candidate['basis'].get('gem_cost')
        if (prior not in remaining or source is None or target is None
                or target in trial.features['ritual_committed_targets']
                or type(cost) not in (int, float) or cost <= 0 or candidate['net_gain'] <= 0):
            break
        stock['earth'] -= cost
        selected.append(candidate)
        future = candidate.get('counterfactual_units')
        if future:
            shadow.units = shadow.units + future
            trial.features['ritual_target_sources'][target] = source
        else:
            # Legacy siege candidates need an explicit reinforcement state before
            # repeated marginal pricing can credit another batch.
            trial.features['ritual_committed_targets'].add(target)
        remaining = [o for o in remaining if o is not prior]
    ctx.features['ritual_investment_assessments'] = assessments
    ctx.features['ritual_investment_portfolio'] = {
        'turn': obs.turn, 'purchases': len(selected),
        'earth_reserved': 9 * len(selected),
        'earth_remaining': stock.get('earth', 0),
        'targets': sorted(set(trial.features['ritual_target_sources']) |
                          trial.features['ritual_committed_targets']),
        'basis': 'sequential marginal force pricing; shared treasury; no duplicate conquest credit',
    }
    return selected
