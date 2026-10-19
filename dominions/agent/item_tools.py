"""LLM-safe read-only item catalog tools."""
from dominions.formats.item_catalog import item, query_items

ITEM_QUERY_SCHEMA = {
    'name': 'lookup_item',
    'description': 'Read native BaseI item metadata by id or name; no order is written.',
    'parameters': {'type': 'object', 'properties': {
        'item_id': {'type': 'integer'}, 'name': {'type': 'string'},
        'limit': {'type': 'integer'}},
        'required': []},
}


def lookup_item(gamedata_db, *, item_id=None, name=None, limit=100):
    """Expose the complete native BaseI record to planning callers."""
    return query_items(gamedata_db, item_id=item_id, name=name, limit=limit)


def lookup_item_exact(gamedata_db, item_id):
    return item(gamedata_db, item_id)


def query_request(gamedata_db, query):
    """Resolve the policy query spelling ``item:<id>`` or ``item:<name>``."""
    if not isinstance(query, str) or not query.startswith('item:'):
        raise ValueError('unsupported item query')
    selector = query[5:].strip()
    if not selector:
        raise ValueError('item query requires an id or name')
    try:
        return lookup_item_exact(gamedata_db, int(selector))
    except ValueError:
        rows = lookup_item(gamedata_db, name=selector, limit=50)
        if not rows:
            raise ValueError(f'no item matches query: {selector}')
        return rows
