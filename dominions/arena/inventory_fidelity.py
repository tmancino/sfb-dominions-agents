"""Explicit equipment recipe checks against native source and submitted inventories."""
import sqlite3
from collections import Counter
from pathlib import Path

from dominions.formats import decode_2h, trn_commanders


def check(pre, orders, requested, plans, db):
    """Fail closed on missing source details or changed items, including slot changes."""
    source = {c.instance_id: c for c in trn_commanders.read_commanders(pre, db)}
    hp = decode_2h.hp_by_type_from_db(Path(db))
    records = decode_2h.unit_records(orders, hp)
    if len(requested) != len(plans):
        raise ValueError('inventory recipe binding count mismatch')
    rows = []
    with sqlite3.connect(str(db)) as conn:
        for recipe, plan in zip(requested, plans):
            if 'items' not in recipe:
                continue
            wanted = []
            for name in recipe['items']:
                matches = conn.execute('SELECT id FROM BaseI WHERE name=?', (name,)).fetchall()
                if len(matches) != 1:
                    raise ValueError('unknown or ambiguous equipment name')
                wanted.append(int(matches[0][0]))
            iid = plan['commander_id']
            original = source.get(iid)
            submitted = decode_2h.commander_at(orders, records, iid)
            if original is None or original.detail_offset is None or submitted is None:
                raise ValueError('missing native equipment witness')
            items = trn_commanders.equipped_items(orders, submitted.offset)
            match = Counter(original.items.values()) == Counter(wanted) and items == original.items
            rows.append({'commander_id': iid, 'source_items': original.items,
                         'submitted_items': items, 'matches': match})
    return {'matches': all(r['matches'] for r in rows), 'commanders': rows,
            'scope': 'requested items exist in native source and retain submitted slots; effects not measured'}
