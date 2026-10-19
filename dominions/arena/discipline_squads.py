"""Explicit generic squad recipes respecting public discipline traits."""
import sqlite3
from pathlib import Path


def script_options(value, *, commander=False):
    """Validate explicit recipe overrides using the native writer's vocabulary."""
    from dominions.formats.decode_2h import BATTLE_ORDERS, FORMATIONS, TARGETS

    allowed = {'order', 'x', 'y'} if commander else {'order', 'target', 'formation', 'x', 'y'}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError('invalid tactical script fields')
    for key, raw in value.items():
        if key in ('x', 'y'):
            if type(raw) is not int or not -128 <= raw <= 127:
                raise ValueError('signed byte tactical coordinate required')
        elif raw not in {'order': BATTLE_ORDERS, 'formation': FORMATIONS,
                         'target': TARGETS}[key].values():
            raise ValueError('unknown tactical script value')
    return dict(value)


def build(groups, db):
    """Build discipline-safe defaults with optional per-group tactical overrides.

    regular_squad_script affects only disciplined squads. Undisciplined squads
    retain their legal baseline. commander_script controls order and placement.
    Native hosting and setup comparison are still required to verify execution.
    """
    with sqlite3.connect(f'{Path(db).resolve().as_uri()}?mode=ro',uri=True) as con:
        rules = {int(i):(str(u or '') == '1',str(t or '') == '1')
                 for i,u,t in con.execute('SELECT id,undisciplined,tightrein FROM BaseU')}
    recipes = []
    for group in groups:
        regular_script = script_options(group.get('regular_squad_script', {}))
        commander_script = script_options(group.get('commander_script', {}), commander=True)
        leader = group['leader_type']
        if leader not in rules or any(t not in rules for t,_ in group['mix']):
            raise ValueError('discipline traits unavailable')
        regular, unruly = [], []
        for tid,n in group['mix']:
            (unruly if rules[tid][0] and not rules[leader][1] else regular).append((tid,n))
        squads = []
        for mix, undisciplined in [(regular,False),(unruly,True)]:
            if mix:
                squads.append({'mix':mix,'order':'none' if undisciplined else 'attack',
                               'target':'none' if undisciplined else 'closest enemy',
                               'formation':'skirmish' if undisciplined else 'line',
                               'x':0,'y':8 if undisciplined else 0})
                if not undisciplined:
                    squads[-1].update(regular_script)
        recipes.append({'leader_type':leader,'order':'stay behind troops','x':0,'y':3,
                        'squads':squads, **commander_script})
    return recipes
