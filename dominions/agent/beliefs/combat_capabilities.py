"""Experimental public base-stat features; not effective combat strength or odds.

Callers provide public rules by type. Missing values retain explicit coverage
counts. Equipment, buffs, weapons, armor, spells and interactions require other
features; these aggregates cannot substitute for those mechanics.
"""
import hashlib
import sqlite3
from collections import Counter
from math import isfinite
from pathlib import Path

SCHEMA = 'combat_base_capabilities_v1'
FIELDS = ('hp', 'str', 'att', 'def', 'mr', 'mor', 'enc', 'size')


def read_rules(path):
    """Load an immutable public rules snapshot and hash those exact bytes."""
    path = Path(path)
    # Copy into memory so the hash and queries refer to the same snapshot,
    # including when another process replaces the source file afterwards.
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as source:
        data = source.serialize()
    with sqlite3.connect(':memory:') as con:
        con.deserialize(data)
        rows = con.execute('SELECT id,' + ','.join(FIELDS) + ' FROM BaseU')
        rules = {int(row[0]): dict(zip(FIELDS, row[1:], strict=True)) for row in rows}
    return rules, hashlib.sha256(data).hexdigest()


def features(inputs, rules):
    """Return numeric base-stat coverage for own force and visible enemy only."""
    own = Counter(u['type_id'] for u in inputs['deployment']['units'])
    report = inputs.get('garrison_report')
    result = {'enemy_report_missing': int(not report)}
    for side, counts in [('own', own), ('visible_enemy', report or {})]:
        if any(type(count) is not int or count < 0 for count in counts.values()):
            raise ValueError('nonnegative integer unit count required')
        total = sum(counts.values())
        result[f'{side}_participants'] = total
        for field in FIELDS:
            value_sum = known = 0
            for tid, count in counts.items():
                value = rules.get(int(tid), {}).get(field)
                if value is None or value == '' or isinstance(value, bool):
                    continue
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if not isfinite(value):
                    continue
                value_sum += value * count
                known += count
            result[f'{side}_{field}_base_sum'] = value_sum
            result[f'{side}_{field}_known_n'] = known
            result[f'{side}_{field}_unknown_n'] = total - known
    return result
