"""Live conditional siege forecasts for an additional observed mage."""
from dominions.agent.siege_assessment import assess
from dominions.agent.siege_support_value import improvement, scenario_deltas


def evaluator(obs, ctx, province, army, baseline, policy, target_value, *, breached):
    """Bound expensive evaluations; current observations are future hypotheses."""
    limit = max(0, int(getattr(policy, 'mage_support_limit', 2)))
    cache = {}
    calls = 0

    def evaluate(unit, travel_turns):
        nonlocal calls
        iid = unit['instance_id']
        key = (iid, travel_turns)
        if key in cache:
            return cache[key]
        if calls >= limit:
            return None
        calls += 1
        supported = assess(obs, ctx, province, army + [dict(unit, province=province)],
                           policy, breached=breached, target_value=target_value)
        gain = improvement(baseline, supported, target_value)
        row = dict(turn=obs.turn, commander=iid, province=province,
                   travel_turns=travel_turns, improvement=gain,
                   signed_scenario_value_deltas=scenario_deltas(baseline, supported, target_value),
                   target_value=target_value,
                   supported_assessment=supported,
                   basis='current-force conditional GNN comparison; arrival state and spell effects unverified')
        ctx.features.setdefault('siege_mage_assessments', []).append(row)
        cache[key] = row if gain is not None else None
        return cache[key]

    return evaluate
