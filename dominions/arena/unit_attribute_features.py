"""Offline base-unit attributes for explicit hypothetical soldier mixes.

Natural protection is not total armor. Weapons, equipment, PD, commanders,
bless, buffs and current injuries are not implicitly reconstructed. This module
neither estimates combat odds nor supplies live attack authority.
"""
import math

AXES = ('hp', 'prot', 'mr', 'mor', 'str', 'att', 'def', 'prec', 'enc', 'size')


def attributes(mix, db, *, cache=None):
    """Count-weighted base stats and explicit missingness from a rules database.

    Mean uses all declared soldiers; unknown values contribute zero to the sum
    and are separately counted, so callers must retain missingness features.
    """
    total = 0
    values = dict.fromkeys(AXES, 0.0)
    missing = dict.fromkeys(AXES, 0)
    query = 'SELECT ' + ','.join('"'+a+'"' for a in AXES) + ' FROM BaseU WHERE id=?'
    for tid, count in mix:
        if type(tid) is not int or tid <= 0 or type(count) is not int or count < 0:
            raise ValueError('positive unit ID and nonnegative integer count required')
        if count == 0:
            continue
        cache_key = (id(db), tid)
        if cache is not None and cache_key in cache:
            record = cache[cache_key]
        else:
            record = db.execute(query, (tid,)).fetchone()
            if cache is not None:
                cache[cache_key] = record
        if record is None:
            raise ValueError(f'unknown unit {tid}')
        total += count
        for axis, raw in zip(AXES, record, strict=True):
            if raw in (None, ''):
                missing[axis] += count
            else:
                value = float(raw)
                if not math.isfinite(value):
                    raise ValueError(f'nonfinite unit attribute {tid}:{axis}')
                values[axis] += count * value
    result = {'soldiers': total}
    for axis in AXES:
        result[f'{axis}:sum'] = values[axis]
        result[f'{axis}:mean'] = values[axis] / max(total, 1)
        result[f'{axis}:unknown'] = missing[axis]
    return result
