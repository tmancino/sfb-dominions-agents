"""Registered read-only rules tools shared by LLM and deterministic callers."""
from dominions.formats.rules_catalog import query

SCHEMAS = [
    {'name': 'rules_tables', 'description': 'Discover all available static rules tables.',
     'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}},
    {'name': 'rules_schema', 'description': 'Inspect all columns and declared references in a rules table.',
     'parameters': {'type': 'object', 'properties': {'table': {'type': 'string'}},
                    'required': ['table'], 'additionalProperties': False}},
    {'name': 'rules_rows', 'description': 'Read full rules records with equality filters and pagination.',
     'parameters': {'type': 'object', 'properties': {
         'table': {'type': 'string'}, 'filters': {'type': 'object'},
         'limit': {'type': 'integer', 'minimum': 1, 'maximum': 500},
         'offset': {'type': 'integer', 'minimum': 0}},
         'required': ['table'], 'additionalProperties': False}},
]


def invoke(db, name, arguments):
    spec = next((s for s in SCHEMAS if s['name'] == name), None)
    if spec is None or not isinstance(arguments, dict):
        raise ValueError('unknown rules tool or malformed arguments')
    params = spec['parameters']
    if set(arguments) - set(params['properties']) or set(params.get('required', [])) - set(arguments):
        raise ValueError('unexpected or missing rules tool arguments')
    return query(db, **arguments, **({'schema': True} if name == 'rules_schema' else {}))


SKILL = {
    'name': 'rules_data',
    'purpose': 'Ground recruitment, research, forging, summoning and combat plans in static rules.',
    'tools': [s['name'] for s in SCHEMAS],
    'instructions': 'Call rules_tables, then rules_schema for relevant tables. Use rules_rows filters and next_offset to retrieve full records. Convert numeric strings explicitly. Trace effects through related tables; do not invent undocumented relationships. Recheck current paths, inventory, research, leadership and funding before proposing orders. Static benefits are not current availability.',
}
