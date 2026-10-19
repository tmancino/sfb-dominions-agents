"""Resolve complete catalog loadouts against the installed game's item rules."""

import sqlite3
from collections import Counter
from pathlib import Path


def requirements(recipe, db):
    """Count every required item, including each leader of a paired build.

    Public path/research requirements are not actual forging costs. Discounts,
    smith availability, local inventory and transfers require current evidence.
    Unknown or ambiguous item names fail rather than producing a cheap partial kit.
    """
    count = recipe.get('leader_count', 1)
    if type(count) is not int or count < 1:
        raise ValueError('invalid leader count')
    if 'items' in recipe and 'items_per_leader' in recipe:
        raise ValueError('ambiguous equipment scope')
    if 'items_per_leader' in recipe:
        names = Counter(recipe['items_per_leader'])
        names = {name: n * count for name, n in names.items()}
    elif 'items' in recipe:
        if count != 1:
            raise ValueError('multi-leader recipe requires items_per_leader')
        names = Counter(recipe['items'])
    else:
        return {'complete': False, 'reason': 'loadout not specified', 'items': []}
    result = []
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
        conn.row_factory = sqlite3.Row
        for name, quantity in sorted(names.items()):
            rows = conn.execute('SELECT id,name,constlevel,mainpath,mainlevel,secondarypath,'
                                'secondarylevel FROM BaseI WHERE name = ?', (name,)).fetchall()
            if len(rows) != 1:
                raise ValueError(f'unknown or ambiguous item: {name}')
            row = rows[0]
            paths = {}
            for prefix in ('main', 'secondary'):
                path, level = row[prefix + 'path'], row[prefix + 'level']
                if path:
                    if path not in 'FAWESDNGB' or len(path) != 1:
                        raise ValueError(f'unsupported forging path: {path}')
                    paths[path] = max(paths.get(path, 0), int(level))
            result.append({'item_id': int(row['id']), 'name': name, 'quantity': quantity,
                           'construction_level': int(row['constlevel']), 'paths': paths})
    return {'complete': True, 'items': result,
            'scope': 'public loadout requirements; not a paid forging quote'}
