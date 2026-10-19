"""Current player deployment to an explicit experimental mixed-squad baseline."""
from collections import Counter

from dominions.agent.force_members import with_ridden_mounts


def mixed_baseline(obs, plan):
    """Preserve proposed leader assignments, not previous battle scripts.

    Generic arena staging preserves types only. Mounts are spawned with riders,
    never recruited as additional soldiers. Typed base leadership must still be
    checked by the arena runner. No hidden state, hosting, or live order mutation.
    """
    if obs.turn != plan['turn']:
        raise ValueError('stale deployment; rebuild from current turn')
    available = {u['instance_id']: u for u in obs.units}
    if len(available) != len(obs.units):
        raise ValueError('duplicate observed identities')
    assignments = {int(i): int(c) for i,c in plan['assignments'].items()}
    if not assignments or len(assignments) != len(plan['assignments']):
        raise ValueError('empty or duplicate assignments')
    leaders = sorted(set(assignments.values()) | {
        iid for iid in plan['priced_unit_ids']
        if available.get(iid, {}).get('is_commander')
    })
    if set(assignments) & set(leaders):
        raise ValueError('commander assigned as soldier')
    expected = set(assignments) | set(leaders)
    for iid in expected:
        u = available.get(iid)
        if (u is None or u.get('nation') != obs.nation_id
                or u.get('province') != plan['province'] or not 0 < u.get('current_hp',0) < 2000
                or u.get('is_mount') is not False
                or u.get('is_commander') is not (iid in leaders)):
            raise ValueError('selected participant unavailable or wrong category')
    expanded = with_ridden_mounts([available[i] for i in expected], obs.units)
    expanded_ids = {u['instance_id'] for u in expanded}
    priced = plan['priced_unit_ids']
    if len(set(priced)) != len(priced) or expanded_ids != set(priced):
        raise ValueError('priced participants differ from assignments and linked mounts')
    recipes = []
    for index, leader in enumerate(leaders):
        mix = sorted(Counter(available[i]['type_id'] for i,c in assignments.items()
                             if c == leader).items())
        recipes.append({'leader_type': available[leader]['type_id'],
                        'order': 'stay behind troops', 'x': 0, 'y': 3 + index,
                        'squads': ([{'mix': mix, 'order': 'attack', 'target': 'closest enemy',
                                    'formation': 'line', 'x': 0, 'y': index * 8}] if mix else [])})
    return {'turn': obs.turn, 'source': plan['province'], 'target': plan['destination'],
            'recipes': recipes, 'commander_ids': leaders,
            'mount_ids': sorted(expanded_ids - expected), 'live_ready': False,
            'assumptions': 'One mixed attack-closest line per proposed commander; generic fresh units. Campaign HP, XP, equipment and scripts are not reconstructed.'}
