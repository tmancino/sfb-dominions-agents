"""Joint path access for different mage recruits, without duplicating unlocks."""
import json

from dominions.agent.mage_recruit_value import path_distributions, requirement_probability


def terms(record, roster, opportunities, *, horizon):
    coverage = {}
    for mage in roster:
        paths = mage.get('paths') or {}
        if isinstance(paths, str):
            paths = json.loads(paths)
        for path, depth in paths.items():
            for level in range(1, int(depth) + 1):
                key = f'{path}:{level}'
                coverage[key] = coverage.get(key, 0) + 1
    levels = {}
    for path, distribution in path_distributions(record).items():
        for level in range(1, max(distribution) + 1):
            key = f'{path}:{level}'
            levels[key] = {'probability': sum(p for d, p in distribution.items() if d >= level),
                           'existing': coverage.get(key, 0),
                           'value': 40 * level * min(1., max(0., horizon / 8))}
    return {'levels': levels, 'objectives': {
        o['id']: {'probability': requirement_probability(record, o['paths']),
                  'value': o['caster_access_value']} for o in opportunities}}


def coverage_value(candidates):
    """Expectation over independent recruits; each recruit retains crosspath correlation.

    Generic level coverage has harmonic diminishing returns. Objective utility
    is credited on first successful access only. Generic and objective values
    overlap, so the larger total is used, rather than adding them together.
    """
    levels, objectives = {}, {}
    for candidate in candidates:
        for key, spec in candidate['levels'].items():
            entry = levels.setdefault(key, {'existing': spec['existing'],
                                           'value': spec['value'], 'counts': [1.]})
            if (entry['existing'], entry['value']) != (spec['existing'], spec['value']):
                raise ValueError('inconsistent current coverage or horizon')
            p = spec['probability']
            old = entry['counts']
            new = [0.] * (len(old) + 1)
            for n, weight in enumerate(old):
                new[n] += weight * (1-p)
                new[n+1] += weight * p
            entry['counts'] = new
        for key, spec in candidate['objectives'].items():
            entry = objectives.setdefault(key, {'value': spec['value'], 'failure': 1.})
            if entry['value'] != spec['value']:
                raise ValueError('inconsistent objective value')
            entry['failure'] *= 1-spec['probability']
    generic = sum(e['value'] * sum(weight * sum(1/(e['existing']+k)
                  for k in range(1, count+1)) for count, weight in enumerate(e['counts']))
                  for e in levels.values())
    access = max((e['value'] * (1-e['failure']) for e in objectives.values()), default=0.)
    return max(generic, access)
