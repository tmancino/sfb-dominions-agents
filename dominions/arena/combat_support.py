"""Training-only feature coverage diagnostics; never a calibrated confidence score.

Marginal range coverage cannot establish support for a joint army composition.
Call with fitting rows only, before examining held-out outcomes.
"""
import math


def assess_support(training_features, query_features):
    training = list(training_features)
    if not training:
        raise ValueError('nonempty training features required')
    for row in [*training, query_features]:
        if any(not isinstance(k, str) or type(v) not in (int, float)
               or not math.isfinite(v) for k, v in row.items()):
            raise ValueError('finite numeric features with string keys required')
    keys = sorted(set(query_features).union(*(set(r) for r in training)))
    unseen, outside = [], {}
    for key in keys:
        values = [r.get(key, 0) for r in training]
        value = query_features.get(key, 0)
        lower, upper = min(values), max(values)
        if value != 0 and all(v == 0 for v in values):
            unseen.append(key)
        if value < lower or value > upper:
            outside[key] = {'value': value, 'minimum': lower, 'maximum': upper}
    matches = sum(all(r.get(k, 0) == query_features.get(k, 0) for k in keys)
                  for r in training)
    return {'schema': 'experimental_combat_support_v1',
            'training_rows': len(training),
            'unseen_nonzero_features': unseen,
            'outside_training_ranges': outside,
            'exact_feature_match_count': matches,
            'within_marginal_support': not outside,
            'promotion_allowed': False}
