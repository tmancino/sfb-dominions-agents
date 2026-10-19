"""Tunable gem-stock priority for a currently feasible summon mission."""
import math
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[1] / 'configs/summon_triggers.yaml'


def evaluate(*, spell_id, stock, cost, mission, turn, policy=None):
    policy = yaml.safe_load(CONFIG.read_text()) if policy is None else policy
    rule = policy.get('spells', {}).get(int(spell_id))
    result = {'triggered': False, 'priority_bonus': 0., 'basis': 'no applicable current mission trigger'}
    if not rule or not isinstance(mission, dict) or mission.get('turn') != turn:
        return result
    if mission.get('action') not in rule['actions']:
        return result
    values = [stock, cost, rule['stock_threshold'], rule['reserve'], rule['priority_bonus']]
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('finite nonnegative summon trigger parameters required')
    threshold = max(policy.get('pool_review_threshold', 50), rule['stock_threshold'], cost + rule['reserve'])
    if stock < threshold or stock - cost < rule['reserve']:
        return result
    importance = rule['decisive_multiplier'] if mission.get('decisive_capture') or mission.get('imminent_rival') else 1.
    return {'triggered': True, 'priority_bonus': rule['priority_bonus'] * importance,
            'stock_threshold': threshold, 'reserve': rule['reserve'],
            'mission_province': mission.get('province'), 'mission_action': mission['action'],
            'basis': 'tunable mission priority, not measured combat return; legality remains mandatory'}


def rank_candidates(candidates, stock):
    """Prioritize reached ritual milestones before spending on lower repeats.

    Input candidates must already pass native caster, research, mission and
    leadership checks. A high research level alone never establishes access.
    Native path requirement ranks progression before research tier across schools.
    This is a policy heuristic, not measured combat utility.
    Ranking does not reserve gems or authorize an order; the shared allocation
    ledger still checks every purchase. Lower tiers remain available afterward.
    """
    reached = {}
    for candidate in candidates:
        basis = candidate['basis']
        path = basis['gem_path']
        if (basis.get('summon_trigger', {}).get('triggered')
                and stock.get(path, 0) >= basis['gem_cost']):
            tier = (basis.get('required_path_level', 0), basis.get('research_level', 0))
            reached[path] = max(reached.get(path, (-1, -1)), tier)

    def priority(candidate):
        basis = candidate['basis']
        tier = (basis.get('required_path_level', 0), basis.get('research_level', 0))
        milestone = (basis.get('summon_trigger', {}).get('triggered', False)
                     and tier == reached.get(basis['gem_path'], (-1, -1))
                     and stock.get(basis['gem_path'], 0) >= basis['gem_cost'])
        return (bool(milestone), candidate['net_gain'])

    return sorted(candidates, key=priority, reverse=True)
