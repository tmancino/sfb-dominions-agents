"""Experimental transferable action features derived from canonical recipe signatures."""
import json
from collections import Counter

from dominions.arena.battle_action_features import SCHEMA, SCRIPT_SCHEMA, features


def project(encoded, *, schema=None):
    """Project canonical v1/v2 action features back to transferable summaries.

    Legacy v1 signatures remain supported.  When schema is omitted, the
    signature shape selects v1 or v2; mixed encodings are rejected.
    """
    recipes = []
    detected = None
    prefix = 'action:leader_group:'
    for key, count in encoded.items():
        if not key.startswith(prefix):
            continue
        if type(count) is not int or count < 1:
            raise ValueError('positive integer leader-group multiplicity required')
        parts = json.loads(key[len(prefix):])
        if len(parts) == 3:
            current = SCHEMA
            tid, shape, signatures = parts
        elif len(parts) == 4:
            current = SCRIPT_SCHEMA
            tid, shape, signatures, spell_state = parts
            if (not isinstance(spell_state, list) or not spell_state
                    or spell_state[0] not in ('unknown', 'explicit_empty', 'requested')):
                raise ValueError('invalid canonical spell state')
        else:
            raise ValueError('invalid canonical leader signature')
        if schema is not None and schema != current:
            raise ValueError('action schema does not match encoded signature')
        if detected is not None and detected != current:
            raise ValueError('mixed action feature schemas')
        detected = current
        squads = []
        for signature in signatures:
            mix, action = json.loads(signature)
            squads.append(dict(mix=mix, order=action[0], target=action[1],
                               formation=action[2], x=action[3], y=action[4]))
        leader = dict(leader_type=tid, order=shape[0], x=shape[1], y=shape[2],
                      squads=squads)
        if current == SCRIPT_SCHEMA:
            if spell_state[0] == 'explicit_empty':
                leader['spells'] = []
            elif spell_state[0] == 'requested':
                if len(spell_state) != 3 or spell_state[2] != 'remainder_unknown':
                    raise ValueError('invalid requested spell state')
                leader['spells'] = spell_state[1]
        recipes.extend([leader] * count)
    if detected is None:
        raise ValueError('encoded action has no leader signatures')
    if features(recipes, schema=detected) != encoded:
        raise ValueError('noncanonical or inconsistent encoded action')
    result = Counter()
    for leader in recipes:
        result[f"project:leader:{leader['leader_type']}"] += 1
        result[f"project:leader_order:{leader['order']}"] += 1
        if detected == SCRIPT_SCHEMA:
            spells = leader.get('spells')
            intent = ('unknown' if spells is None else
                      'explicit_empty' if not spells else 'requested')
            result[f'project:spell_intent:{intent}'] += 1
            for slot in range(5):
                spell = spells[slot] if spells is not None and slot < len(spells) else None
                if spell is None:
                    result[f'project:spell_slot:{slot}:unknown'] += 1
                else:
                    result[f'project:spell_slot:{slot}:id:{spell}'] += 1
                    result[f"project:leader:{leader['leader_type']}:spell_slot:{slot}:id:{spell}"] += 1
        for squad in leader['squads']:
            n = sum(count for _, count in squad['mix'])
            for tid, count in squad['mix']:
                result[f'project:troop:{tid}'] += count
            for field in ('order', 'target', 'formation'):
                result[f"project:soldiers:{field}:{squad[field]}"] += n
            for axis in ('x', 'y'):
                offset = leader[axis] - squad[axis]
                result[f'project:leader_offset_{axis}_sum'] += offset
                result[f'project:leader_offset_{axis}_squared_sum'] += offset ** 2
                result[f'project:soldier_{axis}_sum'] += n * squad[axis]
    return dict(result)
