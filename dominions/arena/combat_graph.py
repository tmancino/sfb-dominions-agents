"""Build experimental battle graphs from explicit pre-battle unit observations.

IDs establish relationships only, never learned numeric features. Callers must
supply every participant (including PD), declared feature values and unknown
indicators. No outcome or teacher label is inspected by this adapter.
"""
import math

import torch

SQUAD = 0
LEADERSHIP = 1
OPPOSITION = 2
MOUNT = 3
CO_RIDER = 4


def build(units, feature_names):
    """One node per unit; same-squad, commander and cross-army directed edges.

    Opposition edges express potential interaction, not measured attack range.
    mount_of adds relation3; consuming models must configure at least4 relations.
    corider_of links an observed co-rider to its primary rider using relation4
    (at least5 model relations). Callers must verify these links; no nominal
    crew is generated from unit types. Unlinked combatants remain valid nodes.
    Squad and commander IDs are scoped by side. Features must be explicitly
    numeric; missing values require caller-defined unknown indicators.
    """
    units = list(units)
    names = tuple(feature_names)
    if not names or len(set(names)) != len(names):
        raise ValueError('unique explicit feature names required')
    identities = {}
    vectors = []
    for i, unit in enumerate(units):
        side = unit['side']
        if type(side) is not int or side not in (0, 1):
            raise ValueError('side must be 0 or 1')
        key = (side, unit['id'])
        if key in identities:
            raise ValueError('duplicate unit identity within side')
        identities[key] = i
        values = unit['features']
        if set(values) != set(names):
            raise ValueError('feature schema mismatch; missing values must be explicit')
        if any(type(values[k]) not in (int, float) or not math.isfinite(values[k]) for k in names):
            raise ValueError('finite numeric features required')
        vectors.append([values[k] for k in names])
    if {u['side'] for u in units} != {0, 1}:
        raise ValueError('both armies required')
    edges = set()
    for i, unit in enumerate(units):
        primary = unit.get('corider_of')
        if primary is not None:
            j = identities.get((unit['side'], primary))
            if (j is None or j == i or unit.get('mount_of') is not None
                    or units[j].get('mount_of') is not None
                    or units[j].get('corider_of') is not None):
                raise ValueError('invalid same-side primary rider reference')
            edges.update(((i, j, CO_RIDER), (j, i, CO_RIDER)))
        rider = unit.get('mount_of')
        if rider is not None:
            j = identities.get((unit['side'], rider))
            if j is None or j == i or units[j].get('mount_of') is not None:
                raise ValueError('invalid same-side rider reference')
            edges.update(((i, j, MOUNT), (j, i, MOUNT)))
        leader = unit.get('leader_id')
        if leader is not None:
            j = identities.get((unit['side'], leader))
            if j is None or not units[j].get('is_commander') or j == i:
                raise ValueError('invalid same-side commander reference')
            edges.update(((j, i, LEADERSHIP), (i, j, LEADERSHIP)))
        for j, other in enumerate(units):
            if unit['side'] != other['side']:
                edges.add((i, j, OPPOSITION))
            elif i != j and unit.get('squad_id') is not None and unit['squad_id'] == other.get('squad_id'):
                edges.add((i, j, SQUAD))
    ordered = sorted(edges)
    return {'features': torch.tensor(vectors, dtype=torch.float32),
            'sides': torch.tensor([u['side'] for u in units], dtype=torch.long),
            'edge_index': torch.tensor([[s, t] for s, t, _ in ordered], dtype=torch.long).T.contiguous(),
            'edge_types': torch.tensor([r for _, _, r in ordered], dtype=torch.long)}
