"""Candidate-only substitution for a current prepaid fort's builder."""

from dominions.agent.fort_continuation import MAP_METHODS, assess_continuations
from dominions.agent.types import ProposedOrder


def candidate(observation, current_orders, province, old_builder, new_builder, *,
              evidence_turn, eligible_builder_ids, protected_ids):
    """Release a builder only in a separately evaluated, complete joint plan.

    Eligibility is supplied by the caller from current construction evidence.
    Replacement must have no other map duty. This does not value foregone
    research, prove generic construction capability, or authorize army movement.
    The existing project observation and caller orders are never mutated.
    """
    if (evidence_turn != observation.turn or old_builder == new_builder
            or {old_builder, new_builder} & set(protected_ids)):
        return None
    projects = [p for p in observation.nation_state.get('fort_projects', [])
                if p['province_id'] == province]
    if len(projects) != 1 or projects[0].get('builder_ids') != [old_builder]:
        return None
    expected = ProposedOrder('build', old_builder, {'building': 'fort'})
    old_duties = [o for o in current_orders if o.commander_iid == old_builder and o.method in MAP_METHODS]
    if (len(old_duties) != 1 or old_duties[0].method != expected.method
            or old_duties[0].args != expected.args
            or any(o.commander_iid == new_builder and o.method in MAP_METHODS for o in current_orders)):
        return None
    baseline = assess_continuations(observation, projects, available_builder_ids=eligible_builder_ids,
                                    current_orders=current_orders)
    replacement_project = dict(projects[0], builder_ids=[new_builder])
    revised = [ProposedOrder('build', new_builder, {'building': 'fort'}) if o is old_duties[0] else o
               for o in current_orders]
    assessed = assess_continuations(observation, [replacement_project],
                                   available_builder_ids=eligible_builder_ids, current_orders=revised)
    if not all(r['go'] for r in [*baseline, *assessed]):
        return None
    return dict(turn=observation.turn, province=province, orders=revised,
                released_commander=old_builder, replacement_commander=new_builder,
                assessment=assessed, requires_joint_valuation=True,
                requires_deployment_validation=True, execution_authorized=False,
                scope='same-site prepaid fort substitution candidate; original observations retained')


def planning_context(observation, ctx, province, old_builder, new_builder, *,
                     evidence_turn, eligible_builder_ids, protected_ids):
    """Make an isolated current-lane view for repricing the released leader.

    Rechecks the candidate against all selected lane orders. The original
    observations, selected plans and memories remain authoritative until a
    complete valued and validated joint alternative is selected.
    """
    from copy import deepcopy
    from dataclasses import replace

    from dominions.agent.types import LaneResult

    orders = [o for result in ctx.lane_results.values() for o in result.chosen_orders()]
    exchange = candidate(observation, orders, province, old_builder, new_builder,
                         evidence_turn=evidence_turn, eligible_builder_ids=eligible_builder_ids,
                         protected_ids=protected_ids)
    if exchange is None:
        return None
    lanes = {}
    for lane, result in ctx.lane_results.items():
        revised = []
        for order in result.chosen_orders():
            if order.commander_iid == old_builder and order.method == 'build':
                revised.append(ProposedOrder('build', new_builder, {'building': 'fort'}))
            else:
                revised.append(deepcopy(order))
        lanes[lane] = LaneResult(lane=lane, decider=result.decider, orders=revised,
                                 plan='candidate builder substitution: requires joint evaluation',
                                 stance=result.stance)
    return replace(ctx, lane_results=lanes, memory=deepcopy(ctx.memory), features=dict(ctx.features))


def compare_joint(exchange, baseline_orders, proposed_orders, *, turn):
    """Rank supplied complete plans, charging changed duties at their supplied values.

    Neither construction equivalence nor a free replacement's opportunity cost
    is invented here. Different unvalued orders make plans incomparable. Caller
    must still validate the complete deployment and current construction state.
    """
    from math import isfinite

    from dominions.agent.economy_value import comparable_scores
    from dominions.agent.types import Alternative

    if exchange is None or exchange.get('turn') != turn:
        return None
    old = exchange['released_commander']
    new = exchange['replacement_commander']
    old_before = [o for o in baseline_orders if o.commander_iid == old and o.method in MAP_METHODS]
    old_after = [o for o in proposed_orders if o.commander_iid == old and o.method in MAP_METHODS]
    new_before = [o for o in baseline_orders if o.commander_iid == new and o.method in MAP_METHODS]
    new_after = [o for o in proposed_orders if o.commander_iid == new and o.method in MAP_METHODS]
    if (len(old_before) != 1 or old_before[0].method != 'build'
            or old_before[0].args != {'building': 'fort'} or new_before
            or len(new_after) != 1 or new_after[0].method != 'build'
            or new_after[0].args != {'building': 'fort'}
            or len(old_after) != 1 or old_after[0].method != 'move'):
        return None
    scores = comparable_scores([Alternative(orders=baseline_orders), Alternative(orders=proposed_orders)])
    if scores is None or not all(isfinite(s) for s in scores):
        return None
    gain = scores[1] - scores[0]
    if not isfinite(gain) or gain <= 0:
        return None
    return dict(turn=turn, orders=list(proposed_orders), incremental_value=gain,
                requires_deployment_validation=True, requires_construction_validation=True,
                execution_authorized=False, basis='complete supplied gold-equivalent plan values')
