"""Named static-composition baseline features; not full combat state."""
import math

BASIC_FIELDS = ('hp', 'att', 'def', 'prot', 'str', 'mr', 'mor', 'prec', 'enc', 'ap')
CAPABILITY_FIELDS = BASIC_FIELDS + tuple(('ethereal undead demon magicbeing inanimate flying '
    'regeneration reinvigoration trample awe fear berserk slashres bluntres pierceres '
    'shockres fireres coldres poisonres F A W E S D N G B H').split())


def encode(armies, base_units, *, fields=CAPABILITY_FIELDS):
    """Aggregate explicit per-combatant types, retaining unlisted-value counts.

    Caller supplies all observed components (including mounts/crew and separately
    sourced PD). No combatants are invented from nominal recruitment templates.
    Static path values are innate, never asserted as effective commander paths.
    """
    fields = tuple(fields)
    if not fields or len(set(fields)) != len(fields):
        raise ValueError('unique nonempty fields required')
    if set(armies) != {'attacker', 'defender'}:
        raise ValueError('explicit attacker and defender required')
    result = {}
    for side in ('attacker', 'defender'):
        types = list(armies[side])
        if any(type(t) is not int or t not in base_units for t in types):
            raise ValueError('known integer unit types required')
        result[f'{side}:combatant_count'] = float(len(types))
        for field in fields:
            values = []
            for tid in types:
                raw = base_units[tid].get(field)
                if raw in (None, ''):
                    continue
                if isinstance(raw, bool):
                    raise ValueError('finite numeric static value required')
                value = float(raw)
                if not math.isfinite(value):
                    raise ValueError('finite numeric static value required')
                values.append(value)
            result[f'{side}:static:{field}:sum'] = sum(values)
            result[f'{side}:static:{field}:observed_mean'] = sum(values) / len(values) if values else 0.
            result[f'{side}:static:{field}:unlisted_count'] = len(types) - len(values)
    return result


def encode_components(standing_armies, province_defense, base_units, *, fields=CAPABILITY_FIELDS):
    """Keep generated PD separate from persistent combatants and their investment.

    province_defense is an explicit iterable of defender PD types, or None when
    unknown. Unknown PD is never represented as a zero-strength component.
    The standing-army input must already exclude PD; no type-based classification
    can infer that distinction reliably.
    """
    fields = tuple(fields)
    result = {f'standing:{key}': value for key, value in
              encode(standing_armies, base_units, fields=fields).items()}
    result['province_defense:unknown'] = int(province_defense is None)
    if province_defense is not None:
        pd = encode({'attacker': [], 'defender': province_defense}, base_units, fields=fields)
        result.update({f'province_defense:{key.removeprefix("defender:")}': value
                       for key, value in pd.items() if key.startswith('defender:')})
    return result
