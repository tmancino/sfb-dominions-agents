"""Complete read-only rules-table access, independent of active game intelligence."""
import json
import sqlite3
from pathlib import Path


def query(db, *, table=None, schema=False, filters=None, limit=50, offset=0):
    if type(limit) is not int or not 1 <= limit <= 500:
        raise ValueError('limit must be from 1 through 500')
    if type(offset) is not int or offset < 0:
        raise ValueError('offset must be nonnegative')
    path = Path(db).resolve()
    if not path.is_file():
        raise ValueError('rules database unavailable')
    with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as con:
        con.row_factory = sqlite3.Row
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','view') "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        if table is None:
            return {'scope': 'static rules', 'tables': tables}
        if table not in tables:
            raise ValueError('unknown rules table')
        quoted = '"' + table.replace('"', '""') + '"'
        columns = [dict(r) for r in con.execute(f'PRAGMA table_info({quoted})')]
        if schema:
            return {'scope': 'static rules', 'table': table, 'columns': columns,
                    'foreign_keys': [dict(r) for r in con.execute(f'PRAGMA foreign_key_list({quoted})')]}
        names = {r['name'] for r in columns}
        filters = {} if filters is None else filters
        if not isinstance(filters, dict) or any(k not in names for k in filters):
            raise ValueError('filters must name existing columns')
        clauses, values = [], []
        for key, value in filters.items():
            if value is not None and type(value) not in (str, int, float):
                raise ValueError('filter values must be scalar')
            field = '"' + key.replace('"', '""') + '"'
            clauses.append(f'{field} IS ?')
            values.append(value)
        where = ' WHERE ' + ' AND '.join(clauses) if clauses else ''
        # Stable ordering over every field also supports tables without an ID.
        order = ','.join('"' + r['name'].replace('"', '""') + '"' for r in columns)
        rows = list(con.execute(f'SELECT * FROM {quoted}{where} ORDER BY {order} LIMIT ? OFFSET ?',
                                [*values, limit + 1, offset]))
        return {'scope': 'static rules', 'table': table,
                'rows': [dict(r) for r in rows[:limit]],
                'next_offset': offset + limit if len(rows) > limit else None}


def request(db, value):
    """``rules:tables`` or ``rules:{JSON query arguments}``. No arbitrary SQL."""
    payload = value.removeprefix('rules:')
    if payload == 'tables':
        return query(db)
    try:
        args = json.loads(payload)
        if not isinstance(args, dict):
            raise ValueError('rules query must be an object')
        return query(db, **args)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError('invalid rules query arguments') from error
