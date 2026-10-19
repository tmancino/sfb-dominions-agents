"""Read-only, data-driven access to the complete native ``BaseI`` item table.

This is an information/query seam for the harness and LLM-facing adapters.  It
does not decide forge or equip legality; callers must pass the returned rule to
the appropriate current-file validators.
"""
import sqlite3
from pathlib import Path


def query_items(db, *, item_id=None, name=None, limit=100):
    """Return native BaseI rows, with no item-specific allowlist.

    At least one selector is required.  Exact ids and exact names are preferred;
    name searches are case-insensitive and bounded to keep tool responses safe.
    """
    if item_id is None and not name:
        raise ValueError('item_id or name is required')
    if type(limit) is not int or not 1 <= limit <= 500:
        raise ValueError('limit must be an integer from 1 through 500')
    clauses, args = [], []
    if item_id is not None:
        try:
            item_id = int(item_id)
        except (TypeError, ValueError) as error:
            raise ValueError('item_id must be an integer') from error
        clauses.append('id = ?')
        args.append(str(item_id))
    if name:
        clauses.append('lower(name) LIKE lower(?)')
        args.append(f'%{name}%')
    sql = 'SELECT * FROM BaseI WHERE ' + ' AND '.join(clauses) + ' ORDER BY CAST(id AS INTEGER) LIMIT ?'
    args.append(limit)
    path = Path(db)
    if not path.is_file():
        raise ValueError(f'gamedata database not found: {path}')
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(sql, args)]


def item(db, item_id):
    """Return exactly one native item or raise if absent/ambiguous."""
    rows = query_items(db, item_id=item_id, limit=2)
    if len(rows) != 1:
        raise ValueError(f'unknown item id: {item_id}')
    return rows[0]
