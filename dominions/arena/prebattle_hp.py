"""Join owned pre-turn HP to graph nodes; replay HP stays teacher-only."""
import math
from copy import deepcopy


def enrich(row, records, *, observer_nation, observer_side, source_sha256):
    """Caller supplies decoded records from the hash-verified pre-turn archive.

    Only owned records are visible here. Type and identity must both match.
    Full HP is deliberately omitted: the decoder's full_hp is a static lookup.
    """
    if observer_side not in (0, 1):
        raise ValueError('invalid observer side')
    if row.get('source_state', row['split_group']) != source_sha256:
        raise ValueError('pre-turn source identity mismatch')
    owned = {}
    for record in records:
        if record.nation != observer_nation:
            continue
        if record.instance_id in owned:
            raise ValueError('duplicate owned instance identity')
        owned[record.instance_id] = record
    result = deepcopy(row)
    for unit in result['units']:
        if unit['side'] != observer_side:
            continue
        record = owned.get(unit['id'])
        if record is None or record.type_id != unit['type_id_provenance_only']:
            continue
        hp = record.current_hp
        if type(hp) not in (int, float) or not math.isfinite(hp) or hp < 0:
            raise ValueError('invalid observed HP')
        unit['features']['instance:current_hp'] = hp
        unit['features']['instance:current_hp:unknown'] = 0
        unit['pre_turn_hp_provenance'] = {
            'source_sha256': source_sha256, 'record_offset': record.offset,
            'visibility': 'owned pre-turn roster',
        }
    return result


def from_snapshot(row, raw, hp_by_type, *, observer_nation, observer_side):
    """Decode only the current snapshot, excluding later historical battle arrays."""
    import hashlib

    from dominions.formats.trn_roster import current_records

    digest = hashlib.sha256(raw).hexdigest()
    if row.get('source_state', row['split_group']) != digest:
        raise ValueError('pre-turn source identity mismatch')
    return enrich(row, current_records(raw, hp_by_type),
                  observer_nation=observer_nation, observer_side=observer_side,
                  source_sha256=digest)
