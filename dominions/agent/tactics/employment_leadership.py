"""Hard typed capacity fitting after statistical employment preferences."""
from dominions.agent.path_leadership import special_capacity


def kind(unit, facts):
    row = facts.get(unit.get('type_id'))
    if row is None:
        return None
    if any(row.get(k, 0) for k in ('undead', 'demon', 'almostundead')):
        return 'undead'
    return 'magic' if row.get('magicbeing', 0) else 'ordinary'


def remaining(commanders, units, led, facts, turn, *, ordinary=None, effective=None):
    if effective is not None and effective.get('turn') != turn:
        raise ValueError('effective leadership is not from current turn')
    overrides = (effective or {}).get('budgets') or {}
    result = {}
    for commander in commanders:
        cid, tid = commander['instance_id'], commander['type_id']
        row = facts.get(tid, {})
        base = {'ordinary': (ordinary.get(tid, 0) if ordinary is not None else row.get('leader', 0)),
                'magic': row.get('magicleader', 0), 'undead': row.get('undeadleader', 0)}
        budget = (dict(overrides[cid]) if cid in overrides else
                  special_capacity(commander, turn, base))
        if row.get('minsizeleader'):
            budget = {}  # Pair-specific eligibility is not established here.
        budget = {k: max(0, int(budget.get(k, 0))) for k in ('ordinary', 'magic', 'undead')}
        squads = set(led.get(cid, commander.get('squads') or []))
        for unit in units:
            if unit.get('is_commander') or unit.get('is_mount') or unit.get('squad_id') not in squads:
                continue
            category = kind(unit, facts)
            if category is None:
                budget = dict.fromkeys(budget, 0)
                break
            budget[category] = max(0, budget[category] - 1)
        result[cid] = budget
    return result


def fit(ids, units, facts, budget):
    """Return a feasible ordered subset without mutating or pooling commander budgets."""
    available, selected = dict(budget), []
    for iid in ids:
        category = kind(units[iid], facts)
        if category and available.get(category, 0) > 0:
            selected.append(iid)
            available[category] -= 1
    return selected
