"""Dom6 manual p75 indirect magic, current bare owned commanders only.

Special leadership is base plus observed paths. Ordinary leadership retains the
existing base estimate. Equipment, afflictions and unobserved paths are not
inferred. These are rule-derived capacities, not native UI measurements.
"""
import sqlite3
from pathlib import Path


def special_capacity(unit, turn, base):
    """Add current bare-instance paths once; never mutate public base capacities."""
    capacity = dict(base)
    inventory = unit.get('combat_inventory') or {}
    paths = inventory.get('stored_magic_paths')
    if (inventory.get('known') is not True or inventory.get('turn') != turn
            or inventory.get('items_by_slot') != {} or not isinstance(paths, dict)
            or any(type(n) is not int or n < 0 for n in paths.values())):
        return capacity
    capacity['magic'] = int(base.get('magic') or 0) + (
        10 * sum(paths.get(p, 0) for p in 'FAWENGB') + 20 * paths.get('S', 0))
    capacity['undead'] = (int(base.get('undead') or 0)
                          + 50 * paths.get('D', 0) + 10 * paths.get('B', 0))
    return capacity


def build(obs, db):
    result = {'turn': obs.turn, 'budgets': {},
              'basis': 'Dom6 manual indirect magic; bare current observed paths plus base special leadership'}
    if not db or not Path(db).is_file():
        # A missing or unpulled (DVC placeholder) rules database is "no rules", never a crash:
        # read-only sqlite on an absent path raises OperationalError mid-turn.
        result['basis'] += '; rules database absent' if db else ''
        return result
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as con:
        columns = {r[1] for r in con.execute('PRAGMA table_info(BaseU)')}
        if not {'leader', 'magicleader', 'undeadleader'} <= columns:
            return result
        seen = [u['instance_id'] for u in obs.units]
        for unit in obs.units:
            inventory = unit.get('combat_inventory') or {}
            paths = inventory.get('stored_magic_paths')
            if (not unit.get('is_commander') or unit.get('nation') != obs.nation_id
                    or unit.get('current_hp', 0) <= 0 or seen.count(unit['instance_id']) != 1
                    or inventory.get('known') is not True or inventory.get('turn') != obs.turn
                    or inventory.get('items_by_slot') != {} or not isinstance(paths, dict)
                    or any(type(n) is not int or n < 0 for n in paths.values())):
                continue
            row = con.execute('SELECT leader,magicleader,undeadleader FROM BaseU WHERE id=?',
                              (unit['type_id'],)).fetchone()
            if row is None:
                continue
            ordinary, magic, undead = (int(v or 0) for v in row)
            result['budgets'][unit['instance_id']] = special_capacity(unit, obs.turn, {
                'ordinary': ordinary, 'magic': magic, 'undead': undead})
    return result
