"""Resolve wearable slots from item category and current chassis data.

Native category witnesses: item-categories-20260912 (missile 8, heads 12/13),
equipped-refresh-host-20260909 (hands, body, feet, miscellaneous). Barding
occupies a separate native record, not the rider's body slot.

The gamedata database is a read-only build artifact, so the rows it holds and the
answers derived from them are read once instead of per call: equip planning asks
the same (item, chassis, worn) triple once per candidate item per unit, and the
fresh connect this used to open -- with the path resolve it carries -- was
measured at 50% of all harness worker stack samples (v12-round38, 420 samples).
The cache key carries the database identity, so a different or rebuilt file is
never answered from a stale entry.
"""
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

_local = threading.local()
_ANSWERS: dict[tuple, tuple[bool, object]] = {}
_ANSWERS_MAX = 200_000
_RESOLVED: dict[object, Path] = {}

# Slot allocation reads these columns and no others. BaseI is 294 columns wide and
# BaseU 535, so `SELECT *` on both tables costs seconds to unpack; naming the
# columns keeps the whole preload under a hundredth of a second.
_CONDITIONS = ('cannotwear', 'minsizetoequip', 'maxsizetoequip', 'minstrtoequip',
               'onlyuseablebyfliersormounted', 'nomount', 'noinanimate',
               'nomindless', 'nononsleeper')
_ITEM_COLUMNS = ('id', 'type', 'extraarms', 'minhandstoequip') + _CONDITIONS
_UNIT_COLUMNS = ('id', 'hand', 'head', 'body', 'foot', 'misc')


def _tables(db):
    """`BaseI` and `BaseU` keyed by id, read once per database file.

    Neither table carries an index on `id` (verified with `PRAGMA index_list`),
    so every `WHERE id=?` was a full scan -- 529 and 4091 rows per lookup, three
    lookups per call. The two tables together are small enough to hold whole.
    """
    cache = getattr(_local, 'tables', None)
    if cache is None:
        cache = _local.tables = {}
    resolved = _RESOLVED.get(db)
    if resolved is None:
        # `Path.resolve` walks the whole path with the kernel and was 28% of all
        # harness worker stack samples on its own; the answer for a given spelling
        # does not change inside a run.
        resolved = _RESOLVED[db] = Path(db).resolve()
    stat = resolved.stat()
    key = (str(resolved), stat.st_mtime_ns, stat.st_size)
    hit = cache.get(key)
    if hit is None:
        for stale in [k for k in cache if k[0] == key[0]]:
            del cache[stale]
        with closing(sqlite3.connect(resolved.as_uri() + '?mode=ro', uri=True)) as conn:
            hit = cache[key] = tuple(
                {row[0]: dict(zip(columns, row)) for row
                 in conn.execute(f'SELECT {",".join(columns)} FROM {table}')}
                for table, columns in (('BaseI', _ITEM_COLUMNS), ('BaseU', _UNIT_COLUMNS)))
    return key, hit


def slots(db, item_id, type_id, equipped):
    key, tables = _tables(db)
    answer_key = (key, str(item_id), str(type_id),
                  tuple(sorted((int(k), str(v)) for k, v in equipped.items())))
    cached = _ANSWERS.get(answer_key)
    if cached is not None:
        ok, value = cached
        if ok:
            return list(value)
        raise ValueError(value)
    if len(_ANSWERS) >= _ANSWERS_MAX:
        _ANSWERS.clear()
    try:
        answer = _slots(tables, item_id, type_id, equipped)
    except ValueError as failure:
        _ANSWERS[answer_key] = (False, str(failure))
        raise
    _ANSWERS[answer_key] = (True, answer)
    return list(answer)


def _slots(tables, item_id, type_id, equipped):
    base_item, base_unit = tables
    item = base_item.get(str(item_id))
    unit = base_unit.get(str(type_id))
    if item is None or unit is None:
        raise ValueError('unknown item or recipient chassis')
    worn = {int(k): v for k, v in equipped.items()}
    extra_hands = 0
    occupied = set(worn)
    for slot, iid in worn.items():
        row = base_item.get(str(iid))
        if row is None:
            raise ValueError('unresolved worn item prevents slot allocation')
        extra_hands += int(row.get('extraarms') or 0)
        if row.get('type') == '2-h wpn':
            occupied.add(slot + 1)
    hands = int(unit.get('hand') or 0) + extra_hands
    kind = item.get('type')
    if kind == 'barding':
        raise ValueError('mount barding requires its separate native equipment record')
    if kind in ('1-h wpn', 'shield', '2-h wpn'):
        width = 2 if kind == '2-h wpn' else 1
        candidates = [i for i in range(min(hands, 8) - width + 1)
                      if all(j not in occupied for j in range(i, i + width))]
    elif kind == 'missile':
        candidates = [8] if hands > 0 else []
    elif kind in ('helm', 'crown'):
        candidates = list(range(12, 12 + min(int(unit.get('head') or 0), 3)))
    elif kind == 'armor':
        candidates = [15] if int(unit.get('body') or 0) else []
    elif kind == 'boots':
        candidates = [16] if int(unit.get('foot') or 0) else []
    elif kind == 'misc':
        candidates = list(range(17, 17 + min(int(unit.get('misc') or 0), 6)))
    else:
        raise ValueError('unknown equipment category')
    if int(item.get('minhandstoequip') or 0) > hands:
        return []
    # Do not invent eligibility for conditional items from missing effective
    # attributes. Their catalog entries remain available to higher-level plans.
    if any(item.get(k) not in (None, '', '0', 0) for k in _CONDITIONS):
        raise ValueError('conditional equipment requires current recipient eligibility evidence')
    return [slot for slot in candidates if slot not in occupied]
