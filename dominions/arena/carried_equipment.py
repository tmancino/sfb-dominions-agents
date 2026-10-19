"""Raw worn weapon/armor descriptors from the pinned full reference database."""
from dominions.arena.equipment_features import encode


def features(items, db):
    """Resolve every reference; missing tables/effects refuse, never imply no effect.

    These are separate from innate equipment: stacking/replacement and battlefield buffs require additional modeling.
    Secondary effects retain their trigger and nesting; they are not extra attacks.
    """
    if items is None:
        return {'unknown': 1}

    def rows(table, key, value):
        cursor = db.execute(f'SELECT * FROM "{table}" WHERE "{key}"=?', (str(value),))
        names = [c[0] for c in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]

    def one(table, key, value):
        found = rows(table, key, value)
        if len(found) != 1:
            raise ValueError(f'unresolved worn equipment reference {table}:{value}')
        return found[0]

    extra = {}

    def add_effect_geometry(effect, prefix):
        for key in ('area_base', 'area_per_level', 'area_battlefield_pct', 'duration'):
            raw = effect.get(key)
            field = prefix + 'effect:' + str(effect['effect_number']) + ':' + key
            if raw in (None, ''):
                extra[field + ':unlisted'] = extra.get(field + ':unlisted', 0) + 1
            else:
                import math

                value = float(raw)
                if not math.isfinite(value):
                    raise ValueError('nonfinite worn effect geometry')
                extra[field] = extra.get(field, 0) + value

    def secondary(record, prefix, visited):
        for key, trigger in [('secondaryeffect', 'on_hit'), ('secondaryeffectalways', 'always')]:
            ref = record.get(key)
            if ref in (None, '', '0'):
                continue
            ident = int(ref)
            if ident in visited or len(visited) >= 32:
                raise ValueError('cyclic or excessively deep secondary weapon effects')
            child = one('weapons', 'id', ref)
            effect = one('effects_weapons', 'record_id', child['effect_record_id'])
            row = {'record': child, 'effect': effect,
                   'attributes': rows('attributes_by_weapon', 'weapon_number', ref)}
            nested = prefix + 'secondary:' + trigger + ':'
            for k, v in encode({'armor': [], 'weapons': [row]}).items():
                extra[nested + k] = extra.get(nested + k, 0) + v
            add_effect_geometry(effect, nested)
            secondary(child, nested, visited | {ident})

    profile = {'armor': [], 'weapons': []}
    for slot, item_id in items.items():
        if type(slot) is not int or not 0 <= slot < 46 or type(item_id) is not int or item_id <= 0:
            raise ValueError('decoded item slot and positive ID required')
        item = one('BaseI', 'id', item_id)
        for kind, table, output in [('armor', 'armors', 'armor'), ('weapon', 'weapons', 'weapons')]:
            reference = item.get(kind)
            if reference in (None, '', '0'):
                continue
            record = one(table, 'id', reference)
            row = {'record': record, 'slot': slot,
                   'attributes': rows('attributes_by_' + kind, kind + '_number', reference)}
            if kind == 'armor':
                row['protection_zones'] = rows('protections_by_armor', 'armor_number', reference)
            else:
                row['effect'] = one('effects_weapons', 'record_id', record['effect_record_id'])
                add_effect_geometry(row['effect'], '')
                secondary(record, '', {int(reference)})
            profile[output].append(row)
    return {'unknown': 0, **encode(profile), **extra}
