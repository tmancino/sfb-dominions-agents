"""Strict offline mount relationships from an explicitly bounded replay roster."""
import struct

from dominions.formats.decode_2h import MOUNT_RIDER_OFFSET, RECORD_STRIDE


def links(raw, units, mount_by_rider_type):
    """Return mount-ID -> rider-ID after checking native pointer and type rules.

    Caller supplies a single bounded battle roster, not a whole-file scan.
    Unrecognized variants remain unlinked for the caller's full composition
    check to reject; co-riders are not inferred here.
    """
    units = list(units)
    by_id = {u.instance_id: u for u in units}
    if len(by_id) != len(units):
        raise ValueError('duplicate replay identity')
    mount_types = set(mount_by_rider_type.values())
    result = {}
    riders = set()
    for unit in units:
        if unit.type_id not in mount_types:
            continue
        if unit.offset < 0 or unit.offset + RECORD_STRIDE > len(raw):
            raise ValueError('mount record outside source')
        if (struct.unpack_from('<I', raw, unit.offset)[0] != unit.instance_id
                or struct.unpack_from('<H', raw, unit.offset + 32)[0] != unit.type_id):
            raise ValueError('mount record identity mismatch')
        rider_id = struct.unpack_from('<H', raw, unit.offset + MOUNT_RIDER_OFFSET)[0]
        rider = by_id.get(rider_id)
        if (rider is None or rider_id == unit.instance_id or rider_id in riders
                or rider.nation != unit.nation or rider.type_id in mount_types
                or mount_by_rider_type.get(rider.type_id) != unit.type_id):
            raise ValueError('unverified same-side rider/type relationship')
        riders.add(rider_id)
        result[unit.instance_id] = rider_id
    return result
