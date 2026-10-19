"""Assemble explicit multi-commander arena forces using native unit identities."""
from collections import Counter


def assemble(env, plans, *, target=None):
    """Plans name commander IDs and mixed-type squads by unit IDs.

    The caller supplies already staged identities, not campaign IDs copied into a
    different game. Muster checks assignment, not typed leadership capacity;
    callers still need a leadership preflight. target=None prepares stationary
    defenders; a destination prepares attackers. No host is performed.
    Optional spells overwrite the first N specific-spell slots; remaining slots
    are preserved. Callers must stage clean orders and establish spell eligibility.
    Optional carried_resources uses the owned-lab conserving treasury transfer;
    missing stock or lab access refuses rather than provisioning free gems.
    Failure requires discarding the experiment copy, since edits may be partial.
    """
    commanders = {c.instance_id: c for c in env.commanders()}
    records = {r.instance_id: r for r in env.records()}
    leaders = [p['commander_id'] for p in plans]
    units = [i for p in plans for s in p['squads'] for i in s['unit_ids']]
    if not plans or len(set(leaders)) != len(leaders) or len(set(units)) != len(units):
        raise ValueError('duplicate or empty force plan')
    if set(units) & set(commanders):
        raise ValueError('commander cannot be assigned as a soldier')
    for plan in plans:
        iid = plan['commander_id']
        spells = plan.get('spells', [])
        if (not isinstance(spells, (list, tuple)) or len(spells) > 5
                or any(type(spell) is not int or not 1 <= spell <= 65535 for spell in spells)):
            raise ValueError('invalid specific spell sequence')
        if iid not in commanders or len(plan['squads']) > 5:
            raise ValueError('missing commander or too many squad slots')
        if commanders[iid].squads:
            raise ValueError('prepare an empty commander before assembling the requested force')
        for squad in plan['squads']:
            if not squad['unit_ids'] or any(i not in records for i in squad['unit_ids']):
                raise ValueError('missing squad members')
            if any(records[i].nation != records[iid].nation or
                   records[i].province != records[iid].province for i in squad['unit_ids']):
                raise ValueError('squad members must share commander nation and province')
    report = []
    for plan in plans:
        iid = plan['commander_id']
        for squad in plan['squads']:
            cmd = next(c for c in env.commanders() if c.instance_id == iid)
            used = {r.squad_id for r in env.records()}
            sid = 0x00AA0001 + (records[iid].nation << 16)
            while sid in used:
                sid += 1
            env.muster(cmd, squad['unit_ids'], squad_id=sid)
            current = {r.instance_id: r for r in env.records()}
            if any(current[i].squad_id != sid for i in squad['unit_ids']):
                raise ValueError('native muster did not preserve requested mixed squad')
            cmd = next(c for c in env.commanders() if c.instance_id == iid)
            env.script_squad(cmd, unit_id=squad['unit_ids'][0],
                             order=squad['order'], target=squad['target'],
                             formation=squad['formation'], x=squad['x'], y=squad['y'])
            report.append({'commander_id': iid, 'squad_id': sid,
                           'composition': dict(Counter(records[i].type_id for i in squad['unit_ids']))})
        cmd = next(c for c in env.commanders() if c.instance_id == iid)
        if 'carried_resources' in plan:
            env.transfer_gems(cmd, plan['carried_resources'])
        env.script_commander(cmd, order=plan['order'], target='none', x=plan['x'], y=plan['y'])
        for slot, spell_id in enumerate(plan.get('spells', [])):
            env.script_spell(cmd, slot, spell_id)
        if target is not None:
            env.move(cmd, target)
    return report


def bind(env, requested, *, nation=60, province=1):
    """Map type-count recipes to disjoint local arena identities without edits.

    Each recipe names leader_type and squads with a mixed `mix`. This preserves
    requested type composition and squad grouping, not campaign equipment/XP/HP.
    """
    requested = list(requested)
    if not requested:
        raise ValueError('force recipe must contain a commander')
    if (not any(plan['squads'] for plan in requested)
            and not all(plan.get('commander_only') is True for plan in requested)):
        raise ValueError('force recipe must contain soldiers; support commanders may have no squads')
    for plan in requested:
        if type(plan['leader_type']) is not int or plan['leader_type'] <= 0:
            raise ValueError('positive integer commander type required')
        if len(plan['squads']) > 5:
            raise ValueError('each commander permits at most five squads')
        for squad in plan['squads']:
            if not squad['mix']:
                raise ValueError('empty mixed squad is not a combat force')
    records = {r.instance_id: r for r in env.records()}
    commanders = {c.instance_id: c for c in env.commanders()}
    used = set()
    bound = []
    for plan in requested:
        leaders = sorted(i for i, c in commanders.items() if not c.squads and i not in used
                         and i in records and records[i].nation == nation
                         and records[i].province == province
                         and records[i].type_id == plan['leader_type'])
        if not leaders:
            raise ValueError('requested empty leader type unavailable in arena')
        iid = leaders[0]
        used.add(iid)
        squads = []
        for squad in plan['squads']:
            ids = []
            for tid, count in squad['mix']:
                if type(tid) is not int or tid <= 0 or type(count) is not int or count <= 0:
                    raise ValueError('positive integer troop types and counts required')
                candidates = sorted(i for i, r in records.items() if i not in used
                                    and i not in commanders and r.nation == nation
                                    and r.province == province and r.type_id == tid)
                if len(candidates) < count:
                    raise ValueError('requested troop type/count unavailable in arena')
                selected = candidates[:count]
                ids.extend(selected)
                used.update(selected)
            squads.append({k: v for k, v in squad.items() if k != 'mix'} | {'unit_ids': ids})
        bound.append({k: v for k, v in plan.items() if k not in ('leader_type', 'squads')}
                     | {'commander_id': iid, 'squads': squads})
    return bound


def leadership_preflight(requested, db):
    """Check generic arena recipes against shared public base leadership rules.

    This is not effective campaign leadership: equipment, XP and special size
    restrictions need separate reconstruction. Unsupported size leaders refuse.
    """
    from pathlib import Path

    from dominions.agent.deployment_planning import _number, _rules

    db = Path(db)
    stat = db.stat()
    rules = _rules(str(db), stat.st_mtime_ns, stat.st_size)
    rows = []
    for plan in requested:
        leader = rules.get(plan['leader_type'])
        if not leader or _number(leader['minsizeleader']):
            raise ValueError('leader rules missing or size-restricted')
        capacity = {k: _number(leader[field]) for k, field in
                    [('ordinary', 'leader'), ('undead', 'undeadleader'), ('magic', 'magicleader')]}
        # Guaranteed public paths contribute special leadership even when the
        # database's explicit leadership column is blank. Random paths excluded.
        import sqlite3

        with sqlite3.connect(db) as conn:
            path_row = conn.execute(
                'SELECT F,A,W,E,S,D,N,G,B FROM BaseU WHERE id=?',
                (str(plan['leader_type']),)).fetchone()
        paths = dict(zip('FAWESDNGB', (_number(v) for v in path_row)))
        capacity['magic'] = max(capacity['magic'],
                                10 * sum(paths[p] for p in 'FAWENGB') + 20 * paths['S'])
        capacity['undead'] = max(capacity['undead'], 50 * paths['D'] + 10 * paths['B'])
        demand = Counter()
        for squad in plan['squads']:
            for tid, count in squad['mix']:
                unit = rules.get(tid)
                if not unit or type(count) is not int or count <= 0:
                    raise ValueError('unknown troop rules or invalid count')
                kind = ('undead' if any(_number(unit[k]) for k in ('undead', 'demon', 'almostundead'))
                        else 'magic' if _number(unit['magicbeing']) else 'ordinary')
                demand[kind] += count
        if any(n > capacity[k] for k, n in demand.items()):
            raise ValueError('requested force exceeds typed base leadership capacity')
        rows.append({'leader_type': plan['leader_type'], 'capacity': capacity, 'demand': dict(demand)})
    return rows


def research_preflight(requested, data, db, *, nation=60):
    """Check explicit spell research before staging edits; not full cast legality."""
    import sqlite3
    from pathlib import Path

    from dominions.formats.research_levels import read

    spells = [spell for plan in requested for spell in plan.get('spells', [])]
    if not spells:
        return []
    levels = read(data, nation=nation)['levels']
    result = []
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
        for spell in spells:
            if type(spell) is not int or not 1 <= spell <= 65535:
                raise ValueError('invalid research spell ID')
            rows = conn.execute('SELECT school,researchlevel FROM spells WHERE id=?', (str(spell),)).fetchall()
            if len(rows) != 1:
                raise ValueError('unknown research spell')
            school, required = map(int, rows[0])
            if school not in levels or not 0 <= required <= 9 or levels[school] < required:
                raise ValueError('spell research unavailable or unsupported')
            result.append({'spell_id':spell, 'school':school, 'required':required, 'observed':levels[school]})
    return result
