"""Fog-limited early expansion recipes shared by recruitment and battle planning.

Small arena samples rank purchases; they NEVER replace deployment pricing or the
military probability floor. Two visible lines are incomplete intelligence. Unknown
report age remains explicit, and observed compositions outside the catalogue fall
back to the ordinary role mix. No online native saves or teacher data are read.
"""
from __future__ import annotations

import math
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path

import yaml


@lru_cache(maxsize=1)
def catalogue():
    return yaml.safe_load((Path(__file__).resolve().parents[1] /
                           'configs/expansion_forces.yaml').read_text())


def enabled(obs, ctx):
    return (ctx.features.get('targeted_expansion', False) and
            obs.nation_id == catalogue()['nation'] and 1 <= obs.turn <= catalogue()['last_turn'])


def leader_valuation(obs, ctx, plan):
    """Declared early expansion utility, not an estimated capture probability.

    Credit only one named target; discount its value until the optimistic arrival.
    This intentionally gives expansion priority, without multiplying speculative
    future conquests or suppressing competing emergency bids.
    """
    if not enabled(obs, ctx) or not plan.get('leader_missing'):
        return None
    from dominions.agent import value as V
    arrival = int(plan['earliest_capture_turn'])
    if arrival > catalogue()['last_turn'] or arrival <= obs.turn:
        return None
    target_value = max(0.0, V.province_value(
        ctx.features.get('beliefs'), obs.turn, plan['target']))
    priority = float(catalogue().get('early_leader_target_weight', 2.0))
    delay = arrival - obs.turn
    # The price is paid now, whereas the target benefit arrives later.
    benefit = priority * target_value * V.DISCOUNT ** delay
    raw = benefit - plan['leader_gold']
    plan['leader_value_components'] = {
        'target_value': target_value, 'early_target_weight': priority,
        'capture_delay_lower_bound': delay, 'discounted_target_utility': benefit,
        'leader_cost_now': plan['leader_gold'], 'raw': raw,
        'basis': 'declared expansion priority; optimistic arrival, not battle odds'}
    return V.value(ctx, raw, 'leader',
        f"early expansion leader for province {plan['target']}: "
        "weighted target value discounted to optimistic capture minus leader cost now; "
        "heuristic priority, not expected profit or battle odds")


@lru_cache(maxsize=4)
def _names(path):
    import sqlite3
    with sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True) as db:
        return {int(t): n for t, n in db.execute('SELECT id,name FROM BaseU')}


def enemies(obs, ctx):
    """Match visible families, recording every size/variant extrapolation.

    Public composite recruitment cost is a crude variant-strength proxy, NOT a
    damage model. Count and cost scaling only propose a force; current AttackOdds
    and final deployment review must independently accept the actual encounter.
    Unknown hidden types are never silently counted as a tested composition.
    """
    if not enabled(obs, ctx):
        return {}
    store = ctx.features.get('beliefs')
    beliefs = {r['province']: r for r in store.read('belief_indep', turn=obs.turn)} if store else {}
    provinces = {p['province_id']: p for p in obs.provinces}
    names = ctx.features.get('unit_names') or {}
    if not names and ctx.features.get('gamedata_db'):
        names = _names(str(ctx.features['gamedata_db']))
    costs = ctx.features.get('unit_costs') or {}
    from dominions.agent.recruit_mix import composite
    result = {}
    for pid, raw in obs.garrisons.items():
        province = provinces.get(pid, {})
        if province.get('owner') != 0 or pid in obs.thrones or province.get('under_siege'):
            continue
        provenance = obs.garrison_provenance.get(pid, {})
        seen = provenance.get('report_turn')
        belief = beliefs.get(pid, {})
        if belief.get('stale') or (seen is not None and seen != obs.turn):
            continue
        counts = {int(t): int(n) for t, n in raw.items() if n > 0}
        matches = []
        for family, spec in catalogue()['opponents'].items():
            troops = spec['troops']
            normalized, aliases, unsupported = Counter(), {}, False
            for t, n in counts.items():
                if t in spec['auxiliaries']:
                    continue
                canonical = t if t in troops else next((r for r in troops
                    if names.get(r) and names.get(r) == names.get(t)), None)
                if canonical is None:
                    unsupported = True
                    break
                ratio = 1.0
                if canonical != t:
                    base, variant = composite(costs.get(canonical, {})), composite(costs.get(t, {}))
                    if base <= 0 or variant <= 0:
                        unsupported = True
                        break
                    ratio = max(1.0, variant / base)
                    aliases[t] = {'reference_type': canonical, 'public_cost_ratio': ratio}
                normalized[canonical] += n * ratio
            # Require each family-defining line. A lone infantry line is ambiguous.
            if unsupported or not normalized or not set(troops).issubset(normalized):
                continue
            scale = max(1.0, *(normalized[t] / n for t, n in troops.items()))
            estimated = belief.get('est_total')
            if estimated is not None:
                if not math.isfinite(float(estimated)) or estimated <= 0:
                    continue
                scale = max(scale, float(estimated) / (sum(troops.values()) + len(spec['auxiliaries'])))
            if scale > catalogue().get('max_extrapolation', 3.0):
                continue
            matches.append({'family': family, 'visible': counts, 'scale': scale,
                            'variant_mapping': aliases, 'extrapolated': scale > 1 or bool(aliases),
                            'report_turn': seen, 'report_age_known': seen is not None,
                            'estimated_total': estimated,
                            'basis': 'partial visible family; count/cost scaling hypothesis, not battle odds'})
        if len(matches) == 1:
            result[pid] = matches[0]
    return result


def force_recipe(name, enemy):
    recipe = catalogue()['recipes'][name]
    return {**recipe, 'troops': {t: math.ceil(n * enemy['scale']) for t, n in recipe['troops'].items()}}


def available_units(obs, ctx, site):
    from dominions.agent.deployment_planning import committed_commanders
    committed = set(committed_commanders(ctx, None))
    protected = set(ctx.features.get('protected_unit_ids') or ())
    led = ctx.features.get('led_squads') or {}
    busy_squads = {s for c in committed for s in led.get(c, [])}
    orderable = ctx.features.get('orderable')
    return [u for u in obs.units if u.get('nation') == obs.nation_id and
            u.get('province') == site and 0 < u.get('current_hp', 0) < 2000 and
            not u.get('is_mount') and u['instance_id'] not in protected | committed and
            u.get('squad_id') not in busy_squads and
            (not u.get('is_commander') or orderable is None or u['instance_id'] in orderable)]


def _routes(obs, ctx, site, recipe):
    from dominions.agent.movement import refusal
    provinces = {p['province_id']: p for p in obs.provinces}
    party = [{'type_id': t} for t in [recipe['leader'], *recipe['troops']]]
    queue, seen, targets = deque([(site, 0)]), {site}, {}
    while queue:
        here, distance = queue.popleft()
        for nb in provinces[here].get('neighbours') or []:
            if nb not in provinces or nb in seen:
                continue
            if refusal(party, provinces[here], provinces[nb], ctx.features.get('movement_traits') or {}):
                continue
            if provinces[nb].get('owner') == 0:
                targets[nb] = min(targets.get(nb, math.inf), distance + 1)
            elif (provinces[nb].get('owner') == obs.nation_id and
                  distance < catalogue()['max_staging_hops']):
                seen.add(nb)
                queue.append((nb, distance + 1))
    return targets


def candidates(obs, ctx, site, caps):
    """Rank one complete party at a current capital menu, including its leader.

    This is a receding-horizon purchase objective, not an assertion that observed
    units are healthy, assigned, or free to march. Final native deployment review
    remains authoritative. Only this site's living, uncommitted soldiers count.
    """
    targets = enemies(obs, ctx)
    if not targets or site != obs.nation_state.get('capital_id'):
        return []
    province = next((p for p in obs.provinces if p['province_id'] == site), {})
    if (province.get('owner') != obs.nation_id or not province.get('has_fort') or
            province.get('under_siege') or province.get('recruitment_blocked') or
            province.get('unrest', 0) >= 100):
        return []
    menu = dict(ctx.features.get('recruitable') or [])
    costs = ctx.features.get('unit_costs') or {}
    units = available_units(obs, ctx, site)
    have = Counter(u['type_id'] for u in units if not u.get('is_commander'))
    leaders = {u['type_id'] for u in units if u.get('is_commander')}
    rows = []
    for pid, enemy in targets.items():
        for name in catalogue()['recipes']:
            recipe = force_recipe(name, enemy)
            leader = recipe['leader']
            if ctx.features.get('leadership', {}).get(leader, 0) < sum(recipe['troops'].values()):
                continue
            missing = {t: n - have[t] for t, n in recipe['troops'].items() if n > have[t]}
            leader_missing = leader not in leaders
            required = dict(missing)
            if leader_missing:
                required[leader] = 1
            if any(t not in menu or menu[t] <= 0 or any(
                    not isinstance(costs.get(t, {}).get(k), (float, int)) or
                    not math.isfinite(costs[t][k]) or costs[t][k] < 0
                    for k in ('resources', 'rp')) for t in required):
                continue
            gold = sum(menu[t] * n for t, n in required.items())
            production_turns = 0
            for key in ('resources', 'rp'):
                demand = sum(costs[t][key] * n for t, n in required.items())
                if demand and caps.get(key, 0) <= 0:
                    production_turns = math.inf
                    break
                production_turns = max(production_turns, math.ceil(demand / max(1, caps.get(key, 0))))
            # Commander points may add further delay; this estimate is a lower bound.
            production_turns = max(production_turns, int(bool(required)))
            routes = _routes(obs, ctx, site, recipe)
            evidence = recipe['opponents'].get(enemy['family'])
            if evidence is None or pid not in routes:
                continue
            arrival = obs.turn + production_turns + routes[pid]
            if arrival > catalogue()['last_turn']:
                continue
            retention = evidence['survivors'] / sum(catalogue()['recipes'][name]['troops'].values())
            support = evidence['trials'] / (evidence['trials'] + 3) / enemy['scale']
            # Declared planning utility, not a calibrated probability or causal effect.
            score = retention * support / ((production_turns + routes[pid]) * (1 + gold / 200))
            rows.append({'turn': obs.turn, 'site': site, 'target': pid, 'recipe': name,
                         'troops': dict(recipe['troops']), 'missing': missing,
                         'leader': leader, 'leader_missing': leader_missing,
                         'leader_gold': menu.get(leader), 'gold_remaining': gold,
                         'production_turns_lower_bound': production_turns,
                         'travel_hops': routes[pid], 'earliest_capture_turn': arrival,
                         'score': score, 'enemy': enemy, 'evidence': dict(evidence),
                         'attack_authorized': False})
    return sorted(rows, key=lambda r: (-r['score'], r['target'], r['recipe']))


def purchase(row, gold, room, caps, costs):
    """Buy deficits without exceeding any currency; unknown costs are never free."""
    remaining = dict(row['missing'])
    bought = Counter()
    limits = dict(caps)
    while room > 0:
        options = []
        for t, n in remaining.items():
            c = costs.get(t, {})
            if n <= 0 or any(k not in c or not math.isfinite(c[k]) or c[k] < 0
                             for k in ('gold', *limits)) or c['gold'] <= 0:
                continue
            if c['gold'] <= gold and all(c[k] <= v for k, v in limits.items()):
                options.append((n / row['troops'][t], -c['gold'], t))
        if not options:
            break
        t = max(options)[2]
        remaining[t] -= 1
        bought[t] += 1
        gold -= costs[t]['gold']
        for k in limits:
            limits[k] -= costs[t][k]
        room -= 1
    return [(t, n, float(costs[t]['gold'])) for t, n in sorted(bought.items())]


def apply_tactics(obs, ctx, units, led, orders):
    """Override only exact tested parties actually selected to move to a matching enemy.

    Existing muster proposals have already produced `units`/`led`. Never change
    membership, guard squads, spellcasters, or unrelated combined armies here.
    """
    from dominions.agent.types import Lane
    if not enabled(obs, ctx):
        return []
    military = ctx.lane_results.get(Lane.MILITARY)
    if military is None:
        return []
    targets = enemies(obs, ctx)
    moves = {o.commander_iid: o.args.get('destination') for o in military.chosen_orders() if o.method == 'move'}
    trace = []
    guards = {sid for sids in (ctx.features.get('guard_squads') or {}).values() for sid in sids}
    for commander in units:
        cid = commander['instance_id']
        if not commander.get('is_commander') or moves.get(cid) not in targets:
            continue
        # Multiple leaders arriving together change the tested party.
        if sum(v == moves[cid] for v in moves.values()) != 1:
            continue
        squads = set(led.get(cid, ()))
        if squads & guards:
            continue
        soldiers = [u for u in units if not u.get('is_mount') and not u.get('is_commander')
                    and u.get('squad_id') in squads]
        counts = Counter(u['type_id'] for u in soldiers)
        for name, recipe in catalogue()['recipes'].items():
            if (commander['type_id'] != recipe['leader'] or counts != recipe['troops'] or
                    targets[moves[cid]]['family'] not in recipe['opponents']):
                continue
            grouped = {s: [u for u in soldiers if u.get('squad_id') == s] for s in squads}
            if any(len({u['type_id'] for u in group}) != 1 for group in grouped.values() if group):
                continue
            # Do not label fragmented cavalry squads as the tested single box.
            if 69 in counts and sum(bool(g) for g in grouped.values()) != 1:
                continue
            if 67 in counts and sum(bool(g) for g in grouped.values()) != 2:
                continue
            by_id = {u['instance_id']: u for u in soldiers}
            for order in orders:
                if order.commander_iid != cid:
                    continue
                if order.method == 'script_squad' and order.args.get('unit_id') in by_id:
                    t = by_id[order.args['unit_id']]['type_id']
                    order.args.update(order='fire' if t == 417 else 'hold and attack' if t == 67 else 'attack',
                        target='closest enemy', formation=recipe['formation'],
                        x=-5 if t == 417 else 0, y=15 if t == 69 else 0)
                elif order.method == 'script_commander':
                    order.args.update(order='stay behind troops', x=0, y=15 if 69 in counts else 3)
            trace.append({'commander': cid, 'target': moves[cid], 'recipe': name,
                          'basis': 'tested formation hypothesis; military gates unchanged'})
            break
    return trace


def detachments(obs, ctx, options):
    """Offer exact recipe subsets alongside full armies; every subset is repriced.

    One deterministic healthy-first subset per leader/recipe/target bounds search.
    Exclusions are explicit so province-wide assignment cannot silently add troops.
    """
    import json
    if not enabled(obs, ctx) or not ctx.features.get('gamedata_db') or ctx.features.get('led_squads') is None:
        return []
    targets = enemies(obs, ctx)
    instance = (ctx.features.get('strategy_graph_instances') or {}).get('ulm_ma.expansion') or {}
    active = instance.get('bindings') or {}
    active_recipe = active.get('recipe') if instance.get('turn') == obs.turn else None
    active_target = active.get('target') if instance.get('turn') == obs.turn else None
    result, seen = [], set()
    for option in options:
        source, target = option['from_province'], option['to_province']
        if target not in targets or (source, target) in seen:
            continue
        seen.add((source, target))
        units = available_units(obs, ctx, source)
        recipe_names = ([active_recipe] if target == active_target and active_recipe in catalogue()['recipes']
                        else catalogue()['recipes'])
        for name in recipe_names:
            recipe = force_recipe(name, targets[target])
            if targets[target]['family'] not in recipe['opponents']:
                continue
            leaders = sorted((u for u in units if u.get('is_commander') and
                              u['type_id'] == recipe['leader']), key=lambda u: u['instance_id'])
            if not leaders:
                continue
            selected = []
            for t, n in recipe['troops'].items():
                pool = sorted((u for u in units if not u.get('is_commander') and u['type_id'] == t),
                              key=lambda u: (-u['current_hp'], u['instance_id']))
                if len(pool) < n:
                    break
                selected.extend(u['instance_id'] for u in pool[:n])
            else:
                ids = set(selected)
                excluded = [u['instance_id'] for u in obs.units if u.get('nation') == obs.nation_id
                            and u.get('province') == source and not u.get('is_commander')
                            and not u.get('is_mount') and u['instance_id'] not in ids]
                result.append(dict(option, stack_cmds=json.dumps([leaders[0]['instance_id']]),
                                   expansion_recipe=name, expansion_troop_ids=selected,
                                   expansion_required_troops=recipe['troops'],
                                   expansion_enemy=targets[target],
                                   expansion_excluded_ids=excluded, force_current_pricing=True))
    return result


def exact_detachment(obs, option, plan):
    """Validate the priced subset before granting the recipe's smaller head-count floor.

    The floor is waived for a TESTED pairing, so only the tested pairing may claim it.
    `force_recipe` may scale a party up to `max_extrapolation` against a larger or
    variant-mapped garrison; that party was never fought and keeps the ordinary floor.
    """
    name = option.get('expansion_recipe')
    if name not in catalogue()['recipes'] or not plan or plan.get('turn') != obs.turn:
        return False
    enemy = option.get('expansion_enemy') or {}
    if float(enemy.get('scale', 1.0)) != 1.0 or enemy.get('variant_mapping'):
        return False
    selected = set(plan.get('priced_unit_ids') or ())
    units = [u for u in obs.units if u['instance_id'] in selected and not u.get('is_mount')]
    soldiers = [u for u in units if not u.get('is_commander')]
    leaders = [u for u in units if u.get('is_commander')]
    recipe = catalogue()['recipes'][name]
    return (len(leaders) == 1 and leaders[0]['type_id'] == recipe['leader'] and
            Counter(u['type_id'] for u in soldiers) == option.get('expansion_required_troops', recipe['troops']) and
            {u['instance_id'] for u in soldiers} == set(option['expansion_troop_ids']))
