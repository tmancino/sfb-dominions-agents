"""Join retained replay deployment to graph nodes without inferring missing links."""
from copy import deepcopy

from dominions.arena.deployment_features import encode
from dominions.arena.spell_slot_features import encode as spell_slots


def enrich(row, *, side_nations, gamedata_db=None):
    """Replay setup remains teacher-only; nation mapping must come from battle roles."""
    if set(side_nations) != {0, 1} or side_nations[0] == side_nations[1]:
        raise ValueError('distinct attacker and defender nations required')
    commanders = {}
    for commander in row['raw_commanders']:
        key = (commander['nation'], commander['instance_id'])
        if key in commanders:
            raise ValueError('duplicate commander identity')
        commanders[key] = commander
    result = deepcopy(row)
    for unit in result['units']:
        if any(k.startswith('deployment:') for k in unit['features']):
            raise ValueError('deployment already encoded')
        nation = side_nations[unit['side']]
        leader_id = unit['id'] if unit['is_commander'] else unit.get('leader_id')
        commander = commanders.get((nation, leader_id))
        squad = None
        if commander is not None and not unit['is_commander'] and unit.get('squad_id') is not None:
            matches = [s for s in commander['squads'] if s['squad_id'] == unit['squad_id']]
            if len(matches) > 1:
                raise ValueError('ambiguous squad identity')
            squad = matches[0] if matches else None
        spell_source = commander
        if commander is not None and 'submitted_spell_intent' in commander:
            spell_source = commander['submitted_spell_intent']
            if (not isinstance(spell_source, dict)
                    or spell_source.get('source') != 'submitted_own_orders'
                    or spell_source.get('execution_verified') is not False):
                raise ValueError('submitted spell intent requires explicit pre-battle provenance')
        unit['features'].update(spell_slots(spell_source, db=gamedata_db))
        unit['features'].update({'deployment:' + k: v for k, v in
                                 encode(commander=commander, squad=squad).items()})
    return result
