"""Offline conditional features for verified fresh-unit, plains arena scenarios.

Defender composition and PD are experiment assumptions, never observed live facts.
No current game adapter or trained live model uses this representation.
PD level does not encode generated PD composition: native source provinces can
produce different local defender types at the same nation and PD level. These
legacy features therefore omit a demonstrated source-dependent combat condition.
conditioned_features adds explicit PD rosters and terrain/scales under a separate
schema; it never reads simulator_evidence or outcome labels automatically.
Native scales and generated battlefield geometry also differ across sources;
the plains terrain label does not imply identical environmental conditions.
Generated PD priests can bless sacred troops even when no magic was explicitly
added to the staged commanders. Source-dependent bless effects are not encoded
here; no-added-magic must not be interpreted as an unblessed combat fixture.
"""
from collections import Counter

SCHEMA = 'experimental_scenario_model_features_v1'
CONDITIONED_SCHEMA = 'experimental_scenario_model_features_v2_conditions'
SCALE_AXES = ('order', 'productivity', 'heat', 'growth', 'luck', 'magic')


def conditioned_features(row, conditions):
    """Encode a declared world hypothesis, never an implicit teacher-state lookup.

    Offline teacher reconstruction must be explicitly verified and declared by
    the caller. Live callers would need hypotheses derived from player beliefs.
    Neither this representation nor a complete declaration proves calibration.
    Bless, equipment, experience, buffs and battlefield geometry remain omitted.
    """
    if (conditions.get('visibility') != 'explicit_simulation_assumptions'
            or not isinstance(conditions.get('provenance'), str)
            or not conditions['provenance'].strip()):
        raise ValueError('explicit simulation assumptions and provenance required')
    terrain = conditions.get('terrain')
    scales = conditions.get('scales')
    if type(terrain) is not int or terrain < 0:
        raise ValueError('nonnegative integer terrain assumption required')
    if (not isinstance(scales, dict) or set(scales) != set(SCALE_AXES)
            or any(type(v) is not int for v in scales.values())):
        raise ValueError('all six integer scale assumptions required')
    pd = conditions.get('pd') or {}
    if (type(pd.get('level')) is not int
            or pd['level'] != row['scenario']['defender']['province_defense']):
        raise ValueError('PD roster level must match scenario')
    result = Counter(features(row))
    result[f'scenario:terrain:{terrain}'] = 1
    for axis, value in scales.items():
        result[f'scenario:scale:{axis}'] = value
    for category, prefix in (('troops', 'pd_troop'), ('commanders', 'pd_commander')):
        pairs = pd.get(category)
        if not isinstance(pairs, (list, tuple)):
            raise ValueError('explicit PD troop and commander rosters required')
        for tid, count in pairs:
            if type(tid) is not int or tid <= 0 or type(count) is not int or count < 0:
                raise ValueError('valid PD type and nonnegative count required')
            result[f'scenario:{prefix}:{tid}'] += count
            result[f'scenario:{prefix}s'] += count
    return dict(result)


def features(row):
    defender = row['scenario']['defender']
    if (defender.get('controlled_script') is not True
            or defender.get('stationary') is not True or defender.get('magic')):
        raise ValueError('requires controlled stationary baseline without added magic')
    nation, pd = defender['nation'], defender['province_defense']
    if type(nation) is not int or nation <= 0 or type(pd) is not int or not 0 <= pd <= 125:
        raise ValueError('explicit valid nation and PD required')
    result = Counter(row['action_features'])
    result[f'scenario:nation:{nation}'] = 1
    result['scenario:pd'] = pd
    for tid, count in defender['units']:
        if type(tid) is not int or tid <= 0 or type(count) is not int or count < 0:
            raise ValueError('valid explicit scenario troop counts required')
        result[f'scenario:troop:{tid}'] += count
        result['scenario:troops'] += count
    for group in defender['defender_groups']:
        tid = group['leader_type']
        if type(tid) is not int or tid <= 0:
            raise ValueError('valid explicit scenario commander type required')
        result[f'scenario:commander:{tid}'] += 1
        result['scenario:commanders'] += 1
    return dict(result)
