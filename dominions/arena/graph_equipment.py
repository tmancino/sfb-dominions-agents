"""Offline graph enrichment with pinned innate equipment, never carried items."""
from copy import deepcopy

from dominions.arena.equipment_features import encode


def enrich(dataset, profiles):
    """Preserve labels and nodes while adding sparse static equipment features.

    Profiles must come from a separately validated rules source. Retain them in
    the output so raw effects and unencoded attributes remain available. Fit a
    numeric vocabulary on training folds only; this does not certify visibility,
    effective equipment, rules-version compatibility or training readiness.
    """
    result = deepcopy(dataset)
    used = {}
    for row in result['rows']:
        for unit in row['units']:
            tid = unit['type_id_provenance_only']
            if tid not in used:
                profile = profiles[tid]
                if profile.get('type_id') != tid:
                    raise ValueError('equipment profile type mismatch')
                used[tid] = encode(profile)
            features = unit['features']
            extra = {'equipment:' + key: value for key, value in used[tid].items()}
            if set(extra).intersection(features):
                raise ValueError('equipment features already present')
            features.update(extra)
    result.pop('feature_names', None)
    result['feature_vocabulary_status'] = 'sparse; fit vocabulary on training folds only'
    result['equipment_profiles'] = {str(tid): deepcopy(profiles[tid]) for tid in sorted(used)}
    result['equipment_scope'] = 'Innate raw rules descriptors; not effective stats or carried items'
    result['training_ready'] = False
    return result
