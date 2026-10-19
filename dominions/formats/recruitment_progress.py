"""Read measured ordinary commander-point carry in native 6.36 queue records.

The 0/1 domain is measured by isolated native completion interventions. Larger
values are explicit unknowns, not truncated or assumed valid. This observation
is not itself permission to recruit: final queue, current eligibility, pool,
unit point costs and compatible leadership still constrain completion.
"""

import struct

from dominions.formats import province_orders as p


def read(data: bytes, province_id: int, marker=None):
    anchor = p._locate_recruit_queue(data, province_id, marker)
    nc, nt = p.read_recruit_queue_depth(data, province_id, marker)
    start = p._recruit_ids_start(data, anchor)
    tail = start + 4 * (nc + nt)
    if tail + 6 > len(data):
        raise p.RecruitQueueNotFound("truncated recruitment progress state")
    commanders = tuple(struct.unpack_from("<H", data, start + 2 * i)[0] for i in range(nc))
    troops = tuple(struct.unpack_from("<H", data, start + 2 * (nc + i))[0] for i in range(nt))
    value = struct.unpack_from("<H", data, tail + 4)[0]
    return {
        "commander_types": commanders,
        "troop_types": troops,
        "carried_commander_points": value if value in (0, 1) else None,
        "basis": "native 6.36 measured 0/1 field" if value in (0, 1) else "unverified carry value",
        "raw_carry": value,
    }


def pending(data: bytes, provinces: list[int], marker=None) -> dict:
    """Capture unfinished queues before replanning; these are candidates, not orders."""
    result = {}
    for province in provinces:
        queue = read(data, province, marker)
        if queue['commander_types'] or queue['troop_types']:
            result[province] = queue
    return result
