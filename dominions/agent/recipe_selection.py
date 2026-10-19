"""Joint recipe ranking from current, explicitly comparable net valuations."""
from dominions.agent.joint_plans import JointPlan, select


def choose(turn, candidates, valuation):
    """Reserve overlapping troops and local queue choices inside this selection.

    Values are expected net gold equivalents including purchase cost, delay and
    opportunity cost. The caller owns their estimation; battle win rates alone
    are insufficient. Output is a proposal, not a global reservation or order.
    """
    empty = {'selected': [], 'proposals': [], 'reason': 'current net valuation unavailable'}
    if valuation.get('turn') != turn or valuation.get('unit') != 'net_gold_equivalent':
        return empty
    plans, rows = [], {}
    values = valuation.get('values', {})
    for row in candidates:
        key = f"{row['profile']}:{row['province']}"
        if row.get('turn') != turn or key not in values:
            continue
        # Every candidate consumes a distinct party and one local queue choice.
        # Queue completion alternatives cost no new gold but still conflict.
        exclusive = frozenset([f"queue:{row['province']}"] +
                              [f'troop:{iid}' for iid in row['existing_troop_ids']])
        plans.append(JointPlan(key, values[key], {'gold': row['gold']}, exclusive))
        rows[key] = row
    result = select(plans, {'gold': valuation.get('available_gold')})
    return {**result, 'proposals': [dict(rows[key]) for key in result['selected']],
            'reason': 'ranked conditional recipes; executor and shared allocator approval required'}


def value_candidates(obs, ctx, candidates, estimates):
    """Compile explicit current outcome estimates into the common scoring contract.

    Expected benefit must already integrate outcome probabilities; replacement
    losses and alternative-duty costs are separate nonnegative gold equivalents.
    Each estimate carries an immutable copy of the exact candidate it priced;
    changed troops, costs or queue commitments require a new estimate.
    This computes arithmetic, not probabilities or calibration evidence.
    """
    from math import isfinite

    from dominions.agent.value import value

    result = {'turn': obs.turn, 'unit': 'net_gold_equivalent', 'values': {}, 'basis': {}}
    if (estimates.get('turn') != obs.turn or estimates.get('nation_id') != obs.nation_id):
        return result
    result['available_gold'] = estimates.get('available_gold')
    for row in candidates:
        key = f"{row['profile']}:{row['province']}"
        estimate = estimates.get('recipes', {}).get(key, {})
        if (estimate.get('candidate') != row
                or row.get('turn') != obs.turn or estimate.get('ready_turn') != row['ready_turn']
                or type(row['ready_turn']) is not int or row['ready_turn'] <= obs.turn
                or not estimate.get('basis')):
            continue
        names = ('expected_benefit_gold', 'expected_loss_gold', 'opportunity_cost_gold')
        numbers = [estimate.get(name) for name in names] + [row['gold']]
        if any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in numbers):
            continue
        benefit, loss, opportunity, purchase = numbers
        valued = value(ctx, benefit, 'land', estimate['basis'],
                       turns=row['ready_turn'] - obs.turn, changes={})
        result['values'][key] = valued.value - loss - opportunity - purchase
        result['basis'][key] = dict(benefit=valued.as_dict(), expected_loss_gold=loss,
                                    opportunity_cost_gold=opportunity, purchase_gold=purchase)
    return result
