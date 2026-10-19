"""Observed carried resources in native Dominions 6.36 player orders.

UI evidence: documents/combat-training-data-program-2026-09-09.md, all nine
resource offsets. Offsets are relative to the commander detail/order block,
NOT the unit record. Native post-host/UI witnesses also verify these offsets in resolved turn-file
details. Counts do not assert combat consumption or innate magic proficiency.
"""
import struct

from dominions.formats.decode_2h import Commander, read_header

RESOURCE_OFFSETS = {
    'fire': 165, 'air': 166, 'water': 167, 'earth': 168, 'astral': 169,
    'death': 170, 'nature': 171, 'glamour': 172, 'blood': 173,
}


def read_order_resources(data: bytes, commander: Commander) -> dict[str, int]:
    """Return all nine observed byte counts, failing on a mismatched anchor.

    Call only on a .2h and a commander resolved from that same file. There is
    no missing-as-zero fallback, and Holy is not a resource category.
    """
    read_header(data)
    return read_detail_resources(data, commander.offset, commander.instance_id)


def read_detail_resources(data: bytes, at: int, instance_id: int) -> dict[str, int]:
    """Read a resolved same-file native detail block; unknown is never zero-filled."""
    if at <= 0 or at > len(data) or data[at - 1] != 0x4f:
        raise ValueError('invalid commander anchor')
    if at + 174 > len(data):
        raise ValueError('truncated commander resource block')
    if struct.unpack_from('<I', data, at)[0] != instance_id:
        raise ValueError('commander identity mismatch')
    return {path: data[at + relative] for path, relative in RESOURCE_OFFSETS.items()}
