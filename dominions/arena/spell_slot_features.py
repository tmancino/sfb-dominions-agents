"""Pre-battle requested spell slots; never observed battle invocations."""


def encode(commander=None, *, db=None):
    commander = commander or {}
    words = commander.get('specific_spell_slot_words')
    slots = commander.get('specific_spell_slots')
    known = {}
    if words is not None:
        if (not isinstance(words, (list, tuple)) or len(words) != 5
                or any(type(v) is not int or not 0 <= v <= 65535 for v in words)):
            raise ValueError('five unsigned native spell words required')
        # Native all-ones words are not spell IDs; their meaning is unknown.
        known = {slot: value for slot, value in enumerate(words) if value != 65535}
    if slots is not None:
        if not isinstance(slots, dict):
            raise ValueError('specific spell slots must be a mapping')
        for key, value in slots.items():
            if isinstance(key, str) and key in ('0', '1', '2', '3', '4'):
                key = int(key)
            if (type(key) is not int or not 0 <= key < 5
                    or type(value) is not int or not 1 <= value < 65535):
                raise ValueError('invalid specific spell slot')
            if key in known and known[key] != value:
                raise ValueError('conflicting native and proposed spell slot')
            known[key] = value
    features = {}
    for slot in range(5):
        prefix = f'spell_slot:{slot}:'
        value = known.get(slot)
        features[prefix + 'unknown'] = int(value is None)
        features[prefix + 'no_specific_spell'] = int(value == 0)
        features[prefix + 'requested'] = int(value is not None and value > 0)
        if value:
            features[prefix + f'value:{value}'] = 1
        if db is not None:
            features.update(rule_features(db, value, prefix))
    return features


def rule_features(db, spell_id, prefix):
    """Shared static spell descriptors; no outcome or observed-casting input."""
    import sqlite3
    from pathlib import Path

    numeric = ('researchlevel', 'pathlevel1', 'pathlevel2', 'effects_count',
               'precision', 'fatiguecost', 'gemcost', 'range_base',
               'range_per_level', 'range_strength_divisor', 'area_base',
               'area_per_level', 'area_battlefield_pct')
    categorical = ('school', 'path1', 'path2', 'effect_number', 'duration',
                   'ritual', 'object_type', 'raw_argument', 'modifiers_mask')
    row = {}
    if spell_id:
        with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as con:
            con.row_factory = sqlite3.Row
            found = con.execute('SELECT s.*, e.* FROM spells s LEFT JOIN effects_spells e '
                                'ON s.effect_record_id=e.record_id WHERE s.id=?',
                                (str(spell_id),)).fetchall()
            if len(found) == 1:
                row = dict(found[0])
    result = {prefix + 'rules:unknown': int(not row)}
    for field in numeric:
        value = row.get(field)
        known = value not in (None, '')
        result[prefix + 'rules:' + field + ':unknown'] = int(not known)
        result[prefix + 'rules:' + field] = float(value) if known else 0.0
    for field in categorical:
        value = row.get(field)
        result[prefix + 'rules:' + field + ':unknown'] = int(value in (None, ''))
        if value not in (None, ''):
            result[prefix + 'rules:' + field + ':value:' + str(value)] = 1
    return result
