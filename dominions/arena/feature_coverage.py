"""Audit observed coverage, not nominal feature count or model readiness."""
from collections import Counter, defaultdict

from dominions.arena.instance_features import AFFLICTIONS, PATHS, ROLES, SCALARS

INSTANCE_FIELDS = tuple('instance:' + k for k in (
    *SCALARS, *ROLES, *('path:' + p for p in PATHS),
    *('affliction:' + a for a in AFFLICTIONS)))


def audit(rows, *, fields=INSTANCE_FIELDS):
    """Count explicit masks separately for each side and generated-PD class.

    A value of zero is known only when its unknown mask explicitly says zero.
    Missing feature/mask is unrepresented, not observed. Repeated nodes remain
    node observations; battle/source counts are reported separately.
    """
    fields = tuple(fields)
    if len(set(fields)) != len(fields):
        raise ValueError('unique coverage fields required')
    groups = defaultdict(lambda: defaultdict(Counter))
    battles = 0
    sources = set()
    splits = set()
    rosters = defaultdict(Counter)
    types = defaultdict(set)
    histograms = defaultdict(Counter)
    for row in rows:
        battles += 1
        sources.add(row.get('source_state', row['split_group']))
        splits.add(row['split_group'])
        battle_counts = Counter()
        identities = set()
        for unit in row['units']:
            side = unit['side']
            key = (side, unit['id'])
            if side not in (0, 1) or key in identities:
                raise ValueError('invalid side or duplicate node identity')
            identities.add(key)
            values = unit['features']
            pd = values.get('generated_pd')
            if pd not in (0, 1):
                raise ValueError('explicit generated-PD classification required')
            group = f'side{side}:pd{pd}'
            battle_counts[group] += 1
            rosters[group]['node_observations'] += 1
            role = unit.get('is_commander')
            role_key = ('commander_observations' if role is True else
                        'noncommander_observations' if role is False else
                        'unknown_role_observations')
            rosters[group][role_key] += 1
            type_id = unit.get('type_id_provenance_only')
            if type(type_id) is int and type_id > 0:
                types[group].add(type_id)
            else:
                rosters[group]['unknown_type_observations'] += 1
            for field in fields:
                mask = values.get(field + ':unknown')
                if field not in values or mask is None:
                    status = 'unrepresented'
                elif mask not in (0, 1):
                    raise ValueError('binary unknown mask required')
                else:
                    status = 'unknown' if mask else 'observed'
                groups[group][field][status] += 1
        for group, count in battle_counts.items():
            histograms[group][str(count)] += 1
    roster_result = {}
    for group, counts in rosters.items():
        roster_result[group] = {
            **{key: counts[key] for key in (
                'node_observations', 'commander_observations',
                'noncommander_observations', 'unknown_role_observations',
                'unknown_type_observations')},
            'unique_declared_types': len(types[group]),
            'battle_count_histogram': dict(histograms[group]),
        }
    result = {}
    for group, stats in groups.items():
        result[group] = {}
        for field, counts in stats.items():
            total = sum(counts.values())
            result[group][field] = {
                **{k: counts[k] for k in ('observed', 'unknown', 'unrepresented')},
                'node_observations': total,
                'observed_fraction': counts['observed'] / total,
            }
    return {'battle_rows': battles, 'source_groups': len(sources),
            'split_groups': len(splits), 'rosters': roster_result, 'groups': result,
            'scope': 'Declared feature-mask coverage only; provenance and decoder accuracy require separate validation.',
            'training_ready': False}
