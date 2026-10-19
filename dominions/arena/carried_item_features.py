"""Observed worn-item descriptors, distinct from innate/effective equipment.

Input is a complete observed raw slot->positive item ID mapping, or None for
unknown. The 46-entry bound is a decoder bound, not an equipment-legality claim.
Modifiers are raw sums, not stacking rules or effective combat statistics.
"""
import math

MODIFIERS = tuple(('att def str prec enc reinvigoration regeneration fireres coldres '
                   'shockres poisonres mr mor hp extraarms cursed').split())


def encode(items, db):
    if items is None:
        return {'inventory_unknown': 1}
    if not isinstance(items, dict):
        raise ValueError('explicit observed slot mapping required')
    result = {'inventory_unknown': 0, 'count': len(items)}

    def add(key, value=1):
        result[key] = result.get(key, 0) + value

    for slot, item_id in items.items():
        if (type(slot) is not int or not 0 <= slot < 46
                or type(item_id) is not int or item_id <= 0):
            raise ValueError('decoded slot and positive item ID required')
        cursor = db.execute('select * from BaseI where id=?', (item_id,))
        row = cursor.fetchone()
        if row is None:
            raise ValueError('unresolved carried item reference')
        record = dict(zip((c[0] for c in cursor.description), row, strict=True))
        kind = record.get('type')
        if not isinstance(kind, str) or not kind:
            raise ValueError('item category required')
        add('slot:' + str(slot) + ':occupied')
        add('kind:' + kind + ':count')
        for modifier in MODIFIERS:
            raw = record.get(modifier)
            if raw in (None, ''):
                add('modifier:' + modifier + ':unlisted')
            else:
                value = float(raw)
                if not math.isfinite(value):
                    raise ValueError('nonfinite carried item modifier')
                add('modifier:' + modifier + ':sum', value)
        for reference in ('weapon', 'armor'):
            if record.get(reference) not in (None, ''):
                add(reference + '_reference_unencoded')
    return result
