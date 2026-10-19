"""Join teacher replay topology only after exact participant identity matching."""
from copy import deepcopy


def enrich(row, battle, *, side_nations):
    """Preserve unknown membership; never infer a leader for an unassigned unit."""
    if set(side_nations) != {0, 1} or len(set(side_nations.values())) != 2:
        raise ValueError('distinct attacker and defender nations required')
    native = {(u.nation, u.instance_id): u for u in battle.units}
    observed = {(side_nations[u['side']], u['id']): u for u in row['units']}
    if (len(native) != len(battle.units) or len(observed) != len(row['units'])
            or set(native) != set(observed)):
        raise ValueError('exact unique participant match required')
    commanders = {(c.nation, c.instance_id) for c in battle.commanders}
    if len(commanders) != len(battle.commanders) or not commanders <= set(native):
        raise ValueError('invalid commander identity')
    leaders = {}
    for c in battle.commanders:
        for squad in c.squads:
            key = (c.nation, squad.squad_id)
            if key in leaders:
                raise ValueError('ambiguous squad ownership')
            leaders[key] = c.instance_id
    result = deepcopy(row)
    for u in result['units']:
        key = (side_nations[u['side']], u['id'])
        raw = native[key]
        if raw.type_id != u['type_id_provenance_only'] or (key in commanders) != u['is_commander']:
            raise ValueError('participant type or commander role mismatch')
        squad = raw.squad_id
        leader = None if u['is_commander'] or squad is None else leaders.get((key[0], squad))
        for field, value in [('squad_id', squad), ('leader_id', leader)]:
            if u.get(field) is not None and u[field] != value:
                raise ValueError('existing topology conflicts with replay')
            u[field] = value
    return result
