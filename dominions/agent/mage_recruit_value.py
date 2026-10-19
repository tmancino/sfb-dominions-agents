"""Expected path depth and research for recruitment; actual roster supplies coverage.

Path utility is a tunable heuristic, not a measured spell return. Random rolls
are marginalized per path, preserving linked levels without inventing fractional
access to spells. Crosspath-specific unlock valuation remains separate.
"""
import json

from dominions.agent.tactics.pricing import _MASK_BITS, _n


def path_distributions(record):
    result = {}
    for path, bit in _MASK_BITS.items():
        dist = {_n(record.get(path)): 1.0}
        for i in range(1, 7):
            mask = _n(record.get(f'mask{i}'))
            chance = _n(record.get(f'rand{i}'))
            if not mask & bit or not chance:
                continue
            if not 0 <= chance <= 100:
                raise ValueError('random chance outside supported percentage range')
            choices = sum(bool(mask & b) for b in (*_MASK_BITS.values(), 65536))
            probability = chance / 100 / choices
            levels = _n(record.get(f'link{i}')) or 1
            repeats = _n(record.get(f'nbr{i}')) or 1
            for _ in range(repeats):
                nxt = {}
                for depth, weight in dist.items():
                    nxt[depth] = nxt.get(depth, 0) + weight * (1 - probability)
                    nxt[depth + levels] = nxt.get(depth + levels, 0) + weight * probability
                dist = nxt
        result[path] = dist
    return result


def assess(record, roster, *, research_gold, horizon, path_level_gold=40):
    coverage = {p: {} for p in _MASK_BITS}
    for mage in roster:
        paths = mage.get('paths') or {}
        if isinstance(paths, str):
            paths = json.loads(paths)
        for path in coverage:
            for level in range(1, int(paths.get(path, 0)) + 1):
                coverage[path][level] = coverage[path].get(level, 0) + 1
    distributions = path_distributions(record)
    expected_levels = sum(sum(d * w for d, w in dist.items()) for dist in distributions.values())
    fixed = _n(record.get('fixedresearch'))
    research = fixed if fixed else max(1, 5 + 2 * expected_levels + _n(record.get('researchbonus')))
    path_value = sum(
        weight * sum(path_level_gold * level / (1 + coverage[path].get(level, 0))
                     for level in range(1, depth + 1))
        for path, dist in distributions.items() for depth, weight in dist.items()
    )
    path_value *= min(1.0, max(0.0, horizon / 8))
    return {'research_points_per_turn': research, 'path_value': path_value,
            'gross_value': research * research_gold * horizon + path_value,
            'path_distributions': distributions, 'basis': 'expected research plus diminishing path-depth heuristic'}


def requirement_probability(record, requirements):
    """Probability ONE recruit meets simultaneous paths, keeping roll correlation.

    Saturating depths at each requirement bounds states without changing the
    answer. A single F/W roll cannot supply both F and W. Holy outcomes count
    in the choice denominator even when the plan requires only secular paths.
    """
    bits = {**_MASK_BITS, 'H': 65536}
    paths = tuple(sorted(requirements))
    if any(p not in bits or type(requirements[p]) is not int or requirements[p] < 0
           for p in paths):
        raise ValueError('invalid path requirements')
    target = tuple(requirements[p] for p in paths)
    start = tuple(min(_n(record.get(p)), requirements[p]) for p in paths)
    states = {start: 1.0}
    for i in range(1, 7):
        mask = _n(record.get(f'mask{i}'))
        if not mask:
            continue
        chance = _n(record.get(f'rand{i}'))
        if not 0 <= chance <= 100:
            raise ValueError('unsupported random chance')
        choices = [p for p, bit in bits.items() if mask & bit]
        if not choices or mask & ~sum(bits.values()):
            raise ValueError('unsupported random mask')
        level = _n(record.get(f'link{i}')) or 1
        for _ in range(_n(record.get(f'nbr{i}')) or 1):
            nxt = {}
            for state, weight in states.items():
                nxt[state] = nxt.get(state, 0) + weight * (1 - chance / 100)
                for chosen in choices:
                    updated = tuple(min(target[j], depth + (level if p == chosen else 0))
                                    for j, (p, depth) in enumerate(zip(paths, state)))
                    nxt[updated] = nxt.get(updated, 0) + weight * chance / 100 / len(choices)
            states = nxt
    return states.get(target, 0.0)


def site_research_return(*, turn, unit_id, province_id, point_evidence,
                         research_points, horizon, research_gold):
    """Conditional site return after recruitment; unknown timing stays unknown."""
    from dominions.agent.commander_completion import completion_turns

    if point_evidence.get('turn') != turn:
        return None
    site = point_evidence.get('sites', {}).get(province_id)
    unit = point_evidence.get('types', {}).get(unit_id)
    if site is None or unit is None:
        return None
    queued = site.get('queued_remaining_points')
    if not isinstance(queued, (list, tuple)):
        return None
    turns = completion_turns(turn, site.get('points_per_turn'),
                             [*queued, unit.get('points')],
                             carried_points=site.get('carried_points', 0))
    if not turns:
        return None
    # One-turn recruitment is the existing baseline: it first acts next turn.
    delay = turns[-1] - turn
    productive = max(0, horizon - delay + 1)
    return {'completion_turn': turns[-1], 'productive_turns': productive,
            'research_return': productive * research_points * research_gold,
            'basis': 'current point pool and queued work; constant capacity forecast'}


def marginal_coverage_values(record, roster, opportunities, count, *, horizon,
                             path_level_gold=40):
    """Expected marginal access for independent same-type simultaneous recruits.

    Each missing objective is credited only when earlier recruits failed its
    complete crosspath requirement. Generic depth value averages diminishing
    returns over the binomial number of earlier successful path rolls.
    """
    from math import comb

    distributions = path_distributions(record)
    coverage = {p: {} for p in distributions}
    for mage in roster:
        paths = mage.get('paths') or {}
        if isinstance(paths, str):
            paths = json.loads(paths)
        for path in coverage:
            for level in range(1, int(paths.get(path, 0)) + 1):
                coverage[path][level] = coverage[path].get(level, 0) + 1
    unlocks = [(requirement_probability(record, o['paths']), o['caster_access_value'])
               for o in opportunities]
    rows = []
    for index in range(count):
        generic = 0.0
        for path, dist in distributions.items():
            for level in range(1, max(dist) + 1):
                probability = sum(w for d, w in dist.items() if d >= level)
                inverse = sum(comb(index, k) * probability ** k
                              * (1 - probability) ** (index - k)
                              / (1 + coverage[path].get(level, 0) + k)
                              for k in range(index + 1))
                generic += path_level_gold * level * probability * inverse
        generic *= min(1.0, max(0.0, horizon / 8))
        access = max((value * p * (1 - p) ** index for p, value in unlocks), default=0)
        rows.append(max(generic, access))
    return rows
