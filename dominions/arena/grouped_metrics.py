"""Report prediction and family weighting explicitly for held-out evaluations."""
import math
from collections import defaultdict


def summarize(rows):
    """Scalar probability/share predictions; one row per held-out example.

    Caller supplies honest held-out groups and unique example identities.
    Neither aggregation proves source independence or calibration.
    """
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row['group'], row['id'])
        if key in seen:
            raise ValueError('duplicate example within evaluation group')
        seen.add(key)
        p, y = row['prediction'], row['target']
        if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
               for v in (p, y)):
            raise ValueError('finite probability/share values in [0,1] required')
        groups[row['group']].append((abs(p-y), (p-y)**2))
    if not groups:
        raise ValueError('nonempty evaluation required')
    per_group = {k: {'n': len(v), 'mae': sum(a for a, _ in v)/len(v),
                     'mse': sum(b for _, b in v)/len(v)} for k, v in groups.items()}
    n = sum(v['n'] for v in per_group.values())
    return {'n': n, 'group_count': len(groups), 'per_group': per_group,
            'example_weighted': {m: sum(v[m]*v['n'] for v in per_group.values())/n
                                 for m in ('mae', 'mse')},
            'group_weighted': {m: sum(v[m] for v in per_group.values())/len(groups)
                               for m in ('mae', 'mse')}}
