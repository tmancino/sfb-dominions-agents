"""Compare current campaign investments with explicit outcome and resource evidence."""
from copy import deepcopy
from math import isfinite

from dominions.agent.joint_plans import JointPlan, select
from dominions.agent.magic_strategy import value_creation


def choose_investments(*, turn, nation_id, candidates, assessment):
    """Select a feasible bundle; estimates are inputs, not generated probabilities.

    Every estimate binds an exact candidate and common horizon/utility unit.
    Benefits integrate win probability, retention, and time to objective already;
    Expected losses represent future replacement expenditure outside the acquisition
    quote; quote costs must exclude those same losses to avoid double counting. Enemy
    losses are credited only through strategic benefit, never as automatic profit.
    Mage-order exclusivity must also be shared with research and other duties.
    """
    empty = {"selected": [], "rejected": {}, "reason": "current comparable assessment unavailable"}
    if assessment.get('kind') == 'production_net_value':
        if (assessment.get('turn') != turn or assessment.get('nation_id') != nation_id
                or assessment.get('unit') != 'gold-eq'
                or assessment.get('scope') != 'feasible_economy_alternatives'):
            return empty
        plans, rejected = [], {}
        for candidate in candidates:
            key = candidate['id']
            estimate = assessment.get('estimates', {}).get(key, {})
            net = estimate.get('net_value')
            if (candidate.get('turn') != turn or candidate.get('nation_id') != nation_id
                    or candidate.get('kind') != 'economy_alternative'
                    or estimate.get('candidate') != candidate
                    or estimate.get('unit') != 'gold-eq' or not estimate.get('basis')
                    or type(net) not in (int, float) or not isfinite(net)):
                rejected[key] = 'missing current candidate-bound production valuation'
                continue
            # Whole alternatives already passed economy budget/leadership fitting.
            # Their net values include acquisition cost. Do not debit it twice or
            # combine alternatives which reuse the same treasury and queues.
            plans.append(JointPlan(key, net, {}, frozenset({'economy_alternative'})))
        return {**select(plans, {}), 'rejected': rejected,
                'reason': 'heuristic production net value; final order legality still required'}
    if (assessment.get("turn") != turn or assessment.get("nation_id") != nation_id
            or assessment.get("unit") != "campaign_utility"
            or type(assessment.get("horizon_turn")) is not int
            or assessment["horizon_turn"] <= turn):
        return empty
    plans, rejected = [], {}
    for candidate in candidates:
        key = candidate['id']
        estimate = assessment.get('estimates', {}).get(key, {})
        if (candidate.get('turn') != turn or estimate.get('candidate') != candidate
                or estimate.get('horizon_turn') != assessment['horizon_turn']
                or estimate.get('unit') != assessment['unit']
                or not estimate.get('basis') or estimate.get('validated') is not True):
            rejected[key] = 'missing current candidate-bound estimate'
            continue
        ready, effect = candidate.get('ready_turn'), candidate.get('effect_turn')
        if (type(ready) is not int or type(effect) is not int
                or not turn <= ready <= effect <= assessment['horizon_turn']):
            rejected[key] = 'completion and effect must fall within planning horizon'
            continue
        names = ('expected_benefit', 'expected_loss', 'catastrophic_loss_probability')
        numbers = [estimate.get(k) for k in names] + [assessment.get('maximum_catastrophic_loss_probability')]
        if any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in numbers):
            rejected[key] = 'unknown or invalid outcome valuation'
            continue
        benefit, loss, risk, limit = numbers
        if risk > 1 or limit > 1 or risk > limit:
            rejected[key] = 'catastrophic loss risk exceeds policy'
            continue
        claims = candidate.get('benefit_claims')
        if (not isinstance(claims, list) or (benefit > 0 and not claims)
                or any(not isinstance(c, str) or not c.strip() for c in claims)
                or len(set(claims)) != len(claims)):
            rejected[key] = 'explicit unique benefit claims required'
            continue
        quote = value_creation(turn=turn, quote=candidate['quote'],
                               budget=assessment['budget'], prices=assessment['prices'])
        if not quote['ready']:
            rejected[key] = quote
            continue
        plans.append(JointPlan(key, benefit - loss - quote['opportunity_cost'],
                               quote['costs'], frozenset(candidate.get('exclusive', []))
                               | frozenset('benefit:' + c for c in claims)))
    return {**select(plans, assessment['budget']['available']), 'rejected': rejected,
            'reason': 'proposal only; shared allocator and order legality still required'}


def rank_production(obs, ctx, alternatives):
    """Select actual economy alternatives using their existing net valuations.

    The economy has already constructed budget/queue-constrained alternatives.
    Shared orders are commitments, not discretionary benefits or repeated costs.
    Missing incremental valuations preserve original ranking. No combat odds or
    loss forecasts are invented. Selected orders still pass normal allocation.
    """
    import json
    from collections import Counter

    ctx.features["production_investment_candidates"] = []
    ctx.features["production_investment_selection"] = {"turn": obs.turn, "selected": []}
    assessment = {'turn': obs.turn, 'nation_id': obs.nation_id,
                  'kind': 'production_net_value', 'unit': 'gold-eq',
                  'scope': 'feasible_economy_alternatives', 'estimates': {}}
    ctx.features['campaign_investment_candidates'] = []
    ctx.features['campaign_investment_assessment'] = assessment
    ctx.features['campaign_investment_selection'] = {
        'turn': obs.turn, 'selected': [], 'reason': 'production assessment unavailable'}
    if not alternatives:
        return alternatives

    def key(order):
        return (order.method, order.commander_iid, json.dumps(order.args, sort_keys=True))

    shared = Counter(key(o) for o in alternatives[0].orders)
    for alternative in alternatives[1:]:
        shared &= Counter(key(o) for o in alternative.orders)
    candidates = []
    for index, alternative in enumerate(alternatives):
        remaining = shared.copy()
        incremental = []
        for order in alternative.orders:
            signature = key(order)
            if remaining[signature]:
                remaining[signature] -= 1
            else:
                incremental.append(order)
        valuations = [o.valuation for o in incremental]
        if any(v is None or v.unit != 'gold-eq' or not isfinite(v.value) for v in valuations):
            ctx.features['production_investment_selection'] = {
                'turn': obs.turn, 'reason': 'incremental valuation unavailable', 'selected': None}
            return alternatives
        net = sum(v.value for v in valuations)
        candidate = {'id': str(index), 'turn': obs.turn, 'nation_id': obs.nation_id,
                     'kind': 'economy_alternative',
                     'orders': [{'method': o.method, 'commander_iid': o.commander_iid,
                                 'args': deepcopy(o.args)} for o in alternative.orders],
                     'net_gold_equivalent': net,
                     'basis': [getattr(v, "basis", "existing order valuation") for v in valuations], 'incremental_orders': len(incremental)}
        candidates.append(candidate)
    assessment['estimates'] = {
        c['id']: {'candidate': deepcopy(c), 'net_value': c['net_gold_equivalent'],
                  'unit': 'gold-eq', 'basis': 'current strategy-weighted order valuations',
                  'combat_outcome': None} for c in candidates}
    ctx.features['campaign_investment_candidates'] = candidates
    selection = choose_investments(turn=obs.turn, nation_id=obs.nation_id,
                                   candidates=candidates, assessment=assessment)
    ctx.features['campaign_investment_selection'] = {**selection, 'turn': obs.turn}
    # Empty bundle means no positive purchase: use the commitment-only alternative.
    selected = (int(selection['selected'][0]) if selection['selected'] else
                next((i for i, c in enumerate(candidates) if c['incremental_orders'] == 0), None))
    ctx.features['production_investment_candidates'] = candidates
    ctx.features['production_investment_selection'] = {
        **selection, 'turn': obs.turn, 'selected_index': selected,
        'basis': 'existing current strategy-weighted production valuations; not combat probabilities'}
    if selected is None:
        return alternatives
    return [alternatives[selected], *[a for i, a in enumerate(alternatives) if i != selected]]
