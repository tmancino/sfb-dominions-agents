"""Stored nine-path levels in resolved Dominions 6.36 commander details.

Native map vectors, Master Smith baseline/overrides and Earth Boots witnesses
are recorded in documents/thug-equipment-audit-2026-09-09.md. These are absolute
stored levels, not deviations from BaseU. Earth Boots do not alter these bytes.
Do not treat them as effective spell eligibility: equipment/context adjustments
remain separate. Native same-type random-path variation is also witnessed. Inquisitor F1/H2 witnesses Holy at163. Empowerment still needs native evidence.
"""
import struct

PATHS = 'FAWESDNGB'
OFFSET = 154


def read(data: bytes, at: int, instance_id: int, *, include_holy: bool = False) -> dict[str, int]:
    """Read a same-file resolved detail anchor; missing information is not zero."""
    paths = PATHS + ('H' if include_holy else '')
    if at <= 0 or at > len(data) or data[at-1] != 0x4f:
        raise ValueError('invalid commander anchor')
    if at + OFFSET + len(paths) > len(data):
        raise ValueError('truncated commander magic block')
    if struct.unpack_from('<I', data, at)[0] != instance_id:
        raise ValueError('commander identity mismatch')
    return dict(zip(paths, data[at+OFFSET:at+OFFSET+len(paths)]))
