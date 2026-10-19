"""Observed participation history within a complete, ordered battle sequence."""
from copy import deepcopy


def annotate(rows):
    """Tag prior appearances, not freshness outside the supplied sequence.

    Caller supplies one complete sequence, ordered by sequence_index starting at
    zero. Identity is scoped by nation; IDs and history are provenance, not model
    features. First appearance does not establish inventory/path continuity.
    """
    result = deepcopy(list(rows))
    seen = {}
    for index, row in enumerate(result):
        if type(row.get('sequence_index')) is not int or row['sequence_index'] != index:
            raise ValueError('complete ordered sequence starting at zero required')
        current = set()
        for unit in row['units']:
            key = (unit['nation'], unit['instance_id'])
            if key in current:
                raise ValueError('duplicate combatant identity')
            current.add(key)
            previous = seen.get(key)
            if previous is not None and previous['type_id'] != unit['type_id']:
                # Shapeshifting is possible; do not infer continuity across it.
                state = 'observed_type_change'
            else:
                state = 'returning' if previous is not None else 'first_observed'
            unit['sequence_history'] = {
                'status': state,
                'previous_sequence_index': previous['index'] if previous else None,
                'inventory_continuity_verified': False,
            }
            seen[key] = {'type_id': unit['type_id'], 'index': index}
    return result


def annotate_sources(rows):
    """Annotate per source snapshot and province; preserve input row order.

    source_state must identify the immutable pre-turn source, not merely a game
    name reused across turns. Sequence indices remain independently validated.
    """
    groups = {}
    for position, row in enumerate(rows):
        source = row.get('source_state')
        province = row.get('province')
        if not isinstance(source, str) or not source or type(province) is not int:
            raise ValueError('explicit source snapshot and province required')
        groups.setdefault((source, province), []).append((position, row))
    result = []
    for entries in groups.values():
        ordered = sorted(entries, key=lambda entry: entry[1]['sequence_index'])
        annotated = annotate(row for _, row in ordered)
        result.extend((entry[0], row) for entry, row in zip(ordered, annotated))
    return [row for _, row in sorted(result, key=lambda entry: entry[0])]
