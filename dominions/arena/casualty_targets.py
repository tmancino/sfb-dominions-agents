"""Interval-supervised realized casualty targets, never future attack authority."""
import math


def preservation_label(soldiers, *, max_loss_fraction, min_survivors):
    """Label a single observed battle without imputing unresolved casualties.

    Apply only to the separate soldier group: mounts and commanders have their
    own outcome targets. A favorable label does not establish battle victory,
    commander survival, probability calibration or permission to attack.
    """
    total, dead, unknown = (soldiers[k] for k in ('total', 'dead', 'unknown'))
    if any(type(n) is not int or n < 0 for n in (total, dead, unknown)) or dead+unknown > total:
        raise ValueError('valid nonnegative integer casualty counts required')
    if (isinstance(max_loss_fraction, bool) or not isinstance(max_loss_fraction, (int, float))
            or not math.isfinite(max_loss_fraction) or not 0 <= max_loss_fraction <= 1
            or type(min_survivors) is not int or min_survivors < 0):
        raise ValueError('valid preservation thresholds required')
    lower, upper = dead, dead + unknown
    if total == 0:
        acceptable = None
    elif lower > total*max_loss_fraction or total-lower < min_survivors:
        acceptable = False
    elif upper <= total*max_loss_fraction and total-upper >= min_survivors:
        acceptable = True
    else:
        acceptable = None
    return {'acceptable': acceptable, 'known': acceptable is not None,
            'death_bounds': [lower, upper], 'survivor_bounds': [total-upper, total-lower],
            'max_loss_fraction': max_loss_fraction, 'min_survivors': min_survivors,
            'scope': 'realized soldier preservation only; unresolved units remain unknown'}


def expedition_label(battle_won, groups, *, max_loss_fraction, min_survivors):
    """Observed victory AND soldier preservation AND every participating leader alive.

    This intentionally strict offline target is not a typed remaining-leadership
    calculation or a campaign value estimate. Unknown casualties stay unknown;
    a known failed component establishes failure even if another is unresolved.
    """
    if type(battle_won) is not bool:
        raise ValueError('explicit boolean battle outcome required')
    soldiers = preservation_label(groups['soldiers'],
                                  max_loss_fraction=max_loss_fraction,
                                  min_survivors=min_survivors)
    commanders = preservation_label(groups['commanders'], max_loss_fraction=0,
                                   min_survivors=1)
    components = {'battle_won': battle_won,
                  'soldiers_preserved': soldiers['acceptable'],
                  'all_commanders_survived': commanders['acceptable']}
    values = list(components.values())
    acceptable = False if False in values else None if None in values else True
    return {'acceptable': acceptable, 'known': acceptable is not None,
            'components': components,
            'scope': 'realized conjunction; all participating commanders must survive; '
                     'not a forecast or sufficient condition for further expansion'}


def bounds(side):
    """Require exhaustive per-type accounting before producing count intervals.

    The caller must establish battle identity and provenance. Unknown units may
    be dead or alive. These bounds do not remove visibility-dependent censoring
    and cannot establish the battle winner or losses of an unobserved side.
    """
    names = ('fought', 'survived', 'died', 'unknown')
    maps = {}
    for name in names:
        values = side.get(name)
        if not isinstance(values, dict):
            raise ValueError('explicit casualty accounting maps required')
        normalized = {}
        for key, count in values.items():
            if (type(key) not in (str, int) or not str(key).isdigit()
                    or type(count) is not int or count < 0):
                raise ValueError('nonnegative integer type counts required')
            unit_type = int(key)
            if unit_type in normalized:
                raise ValueError('duplicate normalized unit type')
            normalized[unit_type] = count
        maps[name] = normalized
    types = set().union(*(set(m) for m in maps.values()))
    for unit_type in types:
        if maps['fought'].get(unit_type, 0) != sum(
                maps[k].get(unit_type, 0) for k in names[1:]):
            raise ValueError('casualty accounting does not conserve each unit type')
    total = sum(maps['fought'].values())
    lower = sum(maps['died'].values())
    upper = lower + sum(maps['unknown'].values())
    return {'total': total, 'lower': lower, 'upper': upper,
            'exact': lower == upper,
            'informative': total > 0 and (lower > 0 or upper < total),
            'basis': 'explicit deaths to deaths plus unknown; survivor-constrained bounds'}
