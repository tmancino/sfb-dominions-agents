"""Explicit hypothetical combat inputs, separate from fair live observations.

These features describe the simulator's assumed world, not knowledge of an enemy.
They must never be populated from current-game resolver labels by a playing policy.
"""
from dominions.agent.beliefs.combat_features import features

SCHEMA = "combat_scenario_v2"


def features_for_case(inputs, case, *, turn, province_defense, commander_type=None,
                      commander_types=None):
    """Add a named composition/PD hypothesis to action-conditioned own features.

    The pre-action observation remains unchanged. This schema is deliberately
    different from combat_pre_action_v2, whose PD remains unknown.
    """
    if case.turn != turn:
        raise ValueError("scenario requires current turn")
    target = inputs.get("target") or {}
    if target.get("province_id") != case.province or target.get("owner") != case.nation:
        raise ValueError("scenario target does not match decision")
    if type(province_defense) is not int or not 0 <= province_defense <= 125:
        raise ValueError("explicit province defense assumption required")
    if commander_types is not None and commander_type is not None:
        raise ValueError("supply one commander representation")
    commanders = [commander_type] if commander_types is None else list(commander_types)
    if not commanders or any(type(t) is not int or t <= 0 for t in commanders):
        raise ValueError("explicit commander type assumptions required")
    result = features(inputs, schema="combat_pre_action_v2")
    result["scenario_pd"] = province_defense
    result[f"scenario_defender_nation:{case.nation}"] = 1
    for tid in commanders:
        key = f"scenario_commander:{tid}"
        result[key] = result.get(key, 0) + 1
    for tid, count in case.units:
        result[f"scenario_enemy:{tid}"] = count
    result["scenario_enemy_total"] = sum(count for _, count in case.units)
    return result
