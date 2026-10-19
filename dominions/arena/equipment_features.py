"""Order-independent static equipment descriptors for experimental ML inputs.

These are raw descriptors, not effective combat stats. Effect arguments remain
keyed by effect kind; masks are individual exact bits, never float-encoded IDs.
"""
import math


def encode(profile):
    if profile.get('missing_references'):
        raise ValueError('unresolved equipment references')
    result = {}

    def add(key, value):
        result[key] = result.get(key, 0.0) + value

    def numeric(key, raw):
        if raw in (None, ''):
            add(key + ':unlisted', 1)
            return
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError('nonfinite equipment value')
        add(key, value)

    def attributes(kind, rows):
        for row in rows:
            raw_kind = str(row.get('attribute', ''))
            if not raw_kind.isdecimal():
                raise ValueError('numeric equipment attribute kind required')
            # Kinds are categorical keys, never ordinal model inputs. Their raw
            # arguments are not assumed to be damage or effective modifiers.
            key = kind + ':attribute:' + str(int(raw_kind))
            add(kind + ':additional_attribute_count', 1)
            add(key + ':count', 1)
            raw = row.get('raw_value')
            numeric(key + ':raw_value', raw)
            if raw not in (None, ''):
                value = float(raw)
                for suffix, reduce in (('min', min), ('max', max)):
                    field = key + ':raw_value:' + suffix
                    result[field] = reduce(result.get(field, value), value)

    for armor in profile['armor']:
        if armor.get('record') is None:
            raise ValueError('missing armor record')
        add('armor:count', 1)
        for key in ('def', 'enc'):
            numeric('armor:' + key, armor['record'].get(key))
        for zone in armor['protection_zones']:
            # A raw per-zone sum describes equipment, not engine stacking rules.
            numeric('armor:zone:' + str(zone['zone_number']), zone.get('protection'))
        attributes('armor', armor.get('attributes', []))
    rates = []
    for weapon in profile['weapons']:
        if weapon.get('record') is None or weapon.get('effect') is None:
            raise ValueError('missing weapon or effect record')
        add('weapon:count', 1)
        for key in ('att', 'def', 'len', 'nratt', 'ammo'):
            numeric('weapon:' + key, weapon['record'].get(key))
        raw_rate = weapon['record'].get('nratt')
        if raw_rate not in (None, ''):
            rates.append(float(raw_rate))
        effect = weapon['effect']
        kind = str(effect['effect_number'])
        add('effect:' + kind + ':count', 1)
        for key in ('raw_argument', 'range_base'):
            numeric('effect:' + kind + ':' + key, effect.get(key))
        raw = effect.get('modifiers_mask')
        if raw in (None, ''):
            add('effect:mask_unlisted', 1)
        else:
            mask = int(raw)
            if not 0 <= mask < 2**64:
                raise ValueError('effect mask outside unsigned 64-bit range')
            for bit in range(64):
                if mask & (1 << bit):
                    add(f'effect:modifier_bit:{bit}', 1)
        attributes('weapon', weapon.get('attributes', []))
    if rates:
        result['weapon:nratt:min'] = min(rates)
        result['weapon:nratt:max'] = max(rates)
        result['weapon:nratt:negative_count'] = sum(v < 0 for v in rates)
    return dict(sorted(result.items()))
