"""Recalculate capture, hold and denial utility for every observed throne.

Utility weights are tunable policy hypotheses, never win probabilities. Combat
probabilities must be current estimates; missing estimates create preparation
objectives, not attack authorization. Site ownership is distinct from claiming.
"""
import math
from collections import deque
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[1] / 'configs/throne_portfolio.yaml'


def _number(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def _preparation(policy, free):
    """Measured readiness for a throne nothing priced, by who holds it.

    Falls back to the single `preparation_weight` when a caller supplies an older policy
    dict, so an explicit policy override keeps working rather than raising.
    """
    key = 'preparation_weight_free' if free else 'preparation_weight_held'
    value = policy.get(key)
    return float(value) if type(value) in (int, float) else float(policy['preparation_weight'])


def _distance(provinces, starts, target, nation):
    queue = deque((s, 0) for s in starts if s in provinces)
    seen = {s for s, _ in queue}
    while queue:
        pid, distance = queue.popleft()
        if pid == target:
            return distance
        for other in provinces[pid].get('neighbours', []):
            if other in seen or other not in provinces:
                continue
            p = provinces[other]
            if other != target and (p.get('owner') != nation or p.get('under_siege')):
                continue
            seen.add(other)
            queue.append((other, distance + 1))
    return None


def _corridor(provinces, starts, target, nation):
    """Find a topological supply approach, never a movement authorization."""
    starts = sorted(s for s in starts if s != target and s in provinces
                    and provinces[s].get('owner') == nation)
    if not starts or _distance(provinces, starts, target, nation) is not None:
        return None
    queue = deque([[s] for s in starts])
    seen = set(starts)
    while queue:
        path = queue.popleft()
        if path[-1] == target:
            foreign = [p for p in path[1:-1] if provinces[p].get('owner') != nation]
            return {'route': path, 'goals': foreign[:1], 'remaining_captures': len(foreign)} if foreign else None
        for other in sorted(provinces[path[-1]].get('neighbours', [])):
            if other in provinces and other not in seen:
                seen.add(other)
                queue.append(path + [other])
    return None


def evaluate(obs, *, ascension=(), attacks=(), claimed_sites=(), threats=None, policy=None):
    policy = yaml.safe_load(CONFIG.read_text()) if policy is None else policy
    provinces = {int(p['province_id']): p for p in obs.provinces}
    nation = obs.nation_id
    asc = {int(r['nation']): r for r in ascension if r.get('turn') == obs.turn}
    mine = asc.get(nation, {})
    required = ((getattr(obs, 'game_settings', None) or {}).get('thrones_required')
                or (getattr(obs, 'nation_state', None) or {}).get('thrones_required')
                or mine.get('points_needed'))
    required = required if type(required) is int and required > 0 else None
    held = mine.get('points_held')
    gap = max(0, required - held) if required is not None and type(held) is int else None
    owned = [u for u in obs.units if u.get('nation') == nation and u.get('current_hp', 0) > 0
             and u.get('province') in provinces and u.get('is_commander')]
    claimants = [u['province'] for u in owned
                 if (u.get('combat_inventory') or {}).get('known') is True
                 and (u.get('combat_inventory') or {}).get('turn') == obs.turn
                 and ((u.get('combat_inventory') or {}).get('stored_magic_paths') or {}).get('H', 0) >= 3]
    army_starts = {u['province'] for u in owned}
    claimed = {int(s) for s in claimed_sites}
    from dominions.agent.siege_reports import current as siege_reports
    sieges = {r['province']: r for r in siege_reports(obs)}
    rows = []
    for raw_pid, throne in sorted((obs.thrones or {}).items(), key=lambda pair: int(pair[0])):
        pid = int(raw_pid)
        p = provinces.get(pid, {})
        owner = p.get('owner')
        level = _number(throne.get('level'))
        if level is None or level <= 0:
            continue
        own = owner == nation
        neighbours = p.get('neighbours') or []
        hostile_edges = sum(provinces.get(n, {}).get('owner') not in (None, 0, nation) for n in neighbours)
        distance = _distance(provinces, army_starts, pid, nation)
        claim_distance = _distance(provinces, claimants, pid, nation)
        current = [a for a in attacks if a.get('turn') == obs.turn and a.get('to_province') == pid
                   and _number(a.get('p_win')) is not None and 0 <= a['p_win'] <= 1]
        # Value losses as well as probability; never depend on database row order.
        attack = max(current, key=lambda a: a['p_win'] - max(0, _number(a.get('exp_loss_gold')) or 0)
                     / policy['loss_gold_scale'], default=None)
        probability = attack.get('p_win') if attack else None
        if attack:
            distance = 1
        loss_gold = _number(attack.get('exp_loss_gold')) if attack else None
        enemy_points = asc.get(owner, {}).get('points_held')
        enemy_gap = max(0, required - enemy_points) if required and type(enemy_points) is int else None
        decisive = gap is not None and 0 < gap <= level
        close_enemy = enemy_gap is not None and enemy_gap <= level
        point_value = policy['point_value'] * level
        capture_value = point_value + (policy['winning_capture_bonus'] if decisive else 0)
        denial_value = (point_value + (policy['imminent_denial_bonus'] if close_enemy else 0)
                        if owner not in (None, 0, nation) else 0)
        claim_delay = policy['unknown_claim_delay'] if claim_distance is None else claim_distance + 1
        travel_delay = policy['unknown_travel_delay'] if distance is None else distance
        siege_delay = policy['fort_delay'] if p.get('has_fort') and not own else 0
        economy = max(0, _number(p.get('income')) or 0) / policy['income_scale']
        gem_income = max(0, _number(p.get('gem_income')) or 0)
        location = hostile_edges / max(1, len(neighbours))
        common = dict(turn=obs.turn, province=pid, owner=owner, points=level,
                      site_id=throne.get('site_id'), own=own, claimed=own and throne.get('site_id') in claimed,
                      points_gap=gap, rival_points=enemy_points, rival_gap=enemy_gap,
                      army_distance=distance, claimant_distance=claim_distance,
                      claim_required=not (own and throne.get('site_id') in claimed),
                      fort=bool(p.get('has_fort')), under_siege=bool(p.get('under_siege')),
                      income=_number(p.get('income')), gem_income=_number(p.get('gem_income')),
                      terrain=p.get('terrain'), neighbours=len(neighbours), hostile_edges=hostile_edges,
                      # How many of this throne's neighbours are OURS. A real, current fact
                      # about the map, independent of whether any army or claimant happens to
                      # be modelled this turn -- which is what lets the decisive-throne FIRE
                      # path in the strategy lane rest on reachability instead of on a weight.
                      own_edges=sum(provinces.get(n, {}).get('owner') == nation for n in neighbours),
                      threat_nations=sorted({provinces[n].get('owner') for n in neighbours
                                             if n in provinces and provinces[n].get('owner') not in (None, 0, nation)}),
                      p_capture=probability, expected_loss_gold=loss_gold,
                      decisive_capture=decisive, imminent_rival=close_enemy,
                      distance_basis='topological friendly corridor; exact movement rechecked by military',
                      valuation_status='uncalibrated policy utility; current observations only')
        siege = sieges.get(pid)
        if own and siege and siege['phase'] != 'captured':
            # Native surface ownership does not establish control of the fort.
            rows.append(dict(common, action='siege', fort_control='enemy',
                             claim_ready=False, siege_phase=siege['phase'],
                             utility=capture_value / (1 + policy['turn_discount'] *
                                      (claim_delay + policy['fort_delay'])),
                             readiness_basis='native siege report; breach and storm still required'))
            sources = {u['province'] for u in owned if u['province'] not in sieges}
            corridor = _corridor(provinces, sources, pid, nation)
            if corridor:
                estimates = [a for a in attacks if a.get('turn') == obs.turn
                             and a.get('to_province') in corridor['goals']
                             and _number(a.get('p_win')) is not None and 0 <= a['p_win'] <= 1]
                chance = max((a['p_win'] for a in estimates), default=None)
                readiness = chance if chance is not None else policy['preparation_weight']
                rows.append(dict(common, action='open_corridor', **corridor,
                                 fort_control='enemy', claim_ready=False,
                                 utility=readiness * (capture_value + policy['held_point_protection']) /
                                         (1 + policy['turn_discount'] * corridor['remaining_captures']),
                                 corridor_p_win=chance, preparation_only=chance is None,
                                 combat_go_no_go='military must reprice exact connecting attack each turn',
                                 route_basis='shortest observed topological approach; terrain legality checked by military'))
            continue
        if own:
            threat = (threats or {}).get(pid, {})
            fresh = threat.get('turn') == obs.turn
            p_attack = _number(threat.get('p_attack')) if fresh else None
            p_loss = _number(threat.get('p_loss_if_attacked')) if fresh else None
            known = p_attack is not None and p_loss is not None and 0 <= p_attack <= 1 and 0 <= p_loss <= 1
            risk = p_attack * p_loss if known else (policy['sieged_loss_prior'] if p.get('under_siege')
                                                  else policy['border_loss_prior'] * location)
            defense_value = point_value + policy['held_point_protection'] * level
            utility = risk * defense_value + (policy['imminent_denial_bonus'] * risk
                        if any(type(r.get('points_held')) is int and required is not None
                               and r['points_held'] >= required - level for n, r in asc.items() if n != nation) else 0)
            rows.append(dict(common, action='defend', utility=utility,
                             loss_risk=risk, risk_basis='current model' if known else 'explicit uncalibrated exposure prior',
                             p_attack=p_attack, p_loss_if_attacked=p_loss))
            if not common['claimed']:
                rows.append(dict(common, action='claim', utility=capture_value / (1 + policy['turn_discount'] * claim_delay)))
        else:
            # Unknown odds retain a discounted preparation priority, explicitly
            # marked. They cannot be consumed as a combat prediction. The discount is the
            # MEASURED 10-turn acquisition rate for an unpriced throne of this holder class
            # (configs/throne_portfolio.yaml carries the counts and intervals), not the flat
            # 0.55 guess that used to float unreachable enemy thrones above reachable free ones.
            readiness = probability if probability is not None else _preparation(policy, owner in (None, 0))
            expense = max(0, loss_gold or 0) / policy['loss_gold_scale']
            gain = capture_value / (1 + policy['turn_discount'] * claim_delay)
            delay = 1 + policy['turn_discount'] * (travel_delay + siege_delay)
            utility = (readiness * (gain + denial_value + economy + gem_income) - expense) / delay
            # AN UNREACHABLE GOAL IS NOT A GOAL. The strategy lane publishes this row's
            # `goals` as `trajectory.goal_provinces`, which is what every later lane marches
            # on, and without a `goals` key it publishes the throne province itself. When no
            # friendly corridor reaches that province, that names a province no army can be
            # ordered to. Measured live (v12-round17/g000, MA Ulm): `ascend` held goals=[84]
            # unbroken from turn 37 to turn 87 while every neighbour of 84 belonged to a
            # rival, and not one move order toward it was ever issued in 87 turns. The
            # corridor is already computed for besieged thrones below; reuse it here so the
            # goal is the first province we must actually take -- province 1 in that game,
            # which we bordered and had priced attack options into the whole time.
            approach = _corridor(provinces, army_starts, pid, nation) if distance is None else None
            rows.append(dict(common, action='capture' if owner in (0, None) else 'capture_and_deny',
                             utility=utility, capture_component=gain, denial_component=denial_value,
                             preparation_only=probability is None,
                             combat_go_no_go='military rechecks exact force and defender',
                             **({'goals': approach['goals'], 'approach_route': approach['route'],
                                 'remaining_captures': approach['remaining_captures'],
                                 'route_basis': 'no friendly corridor reaches the throne; the goal is the '
                                                'first foreign province of the shortest observed approach'}
                                if approach else {})))
        if not own:
            ring = [n for n in neighbours if provinces.get(n, {}).get('owner') != nation]
            our_ring = [n for n in neighbours if provinces.get(n, {}).get('owner') == nation]
            ring_options = [a for a in attacks if a.get('turn') == obs.turn
                            and a.get('to_province') in ring and _number(a.get('p_win')) is not None]
            ring_goals = sorted({a['to_province'] for a in ring_options}) or sorted(ring)
            approach_nations = sorted({provinces[n].get('owner') for n in neighbours
                                      if n in provinces and provinces[n].get('owner') not in (None, 0, nation)})
            urgency = max((policy['imminent_denial_bonus'] for n in approach_nations
                           if required and type(asc.get(n, {}).get('points_held')) is int
                           and asc[n]['points_held'] >= required - level), default=0)
            if ring_goals:
                ring_readiness = max((a['p_win'] for a in ring_options), default=policy['preparation_weight'])
                rows.append(dict(common, action='encircle', goals=ring_goals,
                                 utility=ring_readiness * (point_value + urgency) / (1 + len(ring_goals)),
                                 owned_ring=our_ring, approach_nations=approach_nations,
                                 blockade_status='territorial access pressure, not proof against flying/teleporting or existing access',
                                 preparation_only=not bool(ring_options)))
    rows.sort(key=lambda r: (-r['utility'], r['province'], r['action']))
    diplomacy = []
    acquisition = next((r for r in rows if r['action'] in {'capture', 'capture_and_deny', 'claim'}), None)
    if gap and acquisition and acquisition['owner'] not in (None, 0, nation):
        diplomacy.append({'nation': acquisition['owner'], 'stance': 'war',
                          'reason': 'selected throne acquisition needed for our victory',
                          'goals': [acquisition['province']]})
    for rival, score in asc.items():
        points = score.get('points_held')
        if rival != nation and required and type(points) is int and points >= required - 1:
            goals = sorted({r['province'] for r in rows if r['owner'] == rival})
            goals += sorted({g for r in rows if r['action'] == 'encircle'
                             and rival in r['approach_nations'] for g in r['goals']})
            diplomacy.append({'nation': rival, 'stance': 'war',
                              'reason': 'rival within one throne point of victory; deny holdings and access',
                              'goals': sorted(set(goals))})
    return {'turn': obs.turn, 'required_points': required, 'points_gap': gap, 'rows': rows,
            'diplomacy': diplomacy,
            'selected': rows[0] if rows and rows[0]['utility'] > 0 else None,
            'scope': 'strategic allocation priorities; no attack or victory asserted'}
