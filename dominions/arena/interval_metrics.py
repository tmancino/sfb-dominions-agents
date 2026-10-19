"""Identification bounds for casualty-share error, not confidence intervals."""
import math
from collections import defaultdict


def summarize(rows):
    """Score predictions against exact or interval labels without imputation.

    Each row supplies group, id, prediction, lower and upper. Bounds describe
    possible true shares. Caller must establish provenance and held-out groups;
    this aggregator does not certify independence or label correctness.
    """
    groups = defaultdict(list)
    seen = set()
    exact_count = 0
    for row in rows:
        key = (row['group'], row['id'])
        if key in seen:
            raise ValueError('duplicate example within evaluation group')
        seen.add(key)
        p, lo, hi = (row[k] for k in ('prediction', 'lower', 'upper'))
        if any(type(v) not in (int, float) or not math.isfinite(v)
               or not 0 <= v <= 1 for v in (p, lo, hi)) or lo > hi:
            raise ValueError('finite shares and ordered bounds in [0,1] required')
        exact_count += lo == hi
        groups[row['group']].append((max(lo-p, p-hi, 0), max(abs(p-lo), abs(p-hi))))
    if not groups:
        raise ValueError('nonempty evaluation required')
    per_group = {k: {'n': len(v), 'mae_lower': sum(a for a, _ in v)/len(v),
                     'mae_upper': sum(b for _, b in v)/len(v)} for k, v in groups.items()}
    n = sum(v['n'] for v in per_group.values())
    return {'n': n, 'exact_count': exact_count, 'group_count': len(groups),
            'per_group': per_group,
            'example_weighted': {m: sum(v[m]*v['n'] for v in per_group.values())/n
                                 for m in ('mae_lower', 'mae_upper')},
            'group_weighted': {m: sum(v[m] for v in per_group.values())/len(groups)
                               for m in ('mae_lower', 'mae_upper')}}
