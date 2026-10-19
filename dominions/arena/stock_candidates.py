"""Offline byte witnesses for stock research; never a live-state decoder.

Turn files can contain both current state and previous orders. Matching a
known vector does not identify its record, nation, turn, or currency axes.
Keep every match and its file hash; callers must supply independent oracles.
"""
from __future__ import annotations

import hashlib
import re
import struct
from collections.abc import Sequence


def framed_candidate(section: bytes) -> dict:
    """Research-only layout hypothesis inside an already bounded nation section.

    Name at 630, XOR-NUL terminator, 174 bytes, uint32 500, 3000-byte
    table, 14-byte gap, nine words. Only the observed 500 layout is accepted;
    the header's semantic meaning and all currency axes remain unproven.
    """
    end = section.find(b"\x4f", 630, 887)
    if end < 0:
        raise ValueError("candidate name terminator absent")
    table_header = end + 1 + 174
    offset = table_header + 4 + 3000 + 14
    if offset + 36 > len(section):
        raise ValueError("truncated candidate layout")
    if struct.unpack_from("<I", section, table_header)[0] != 500:
        raise ValueError("unrecognized candidate table header")
    return {
        "section_sha256": hashlib.sha256(section).hexdigest(),
        "name_end": end + 1,
        "table_header_offset": table_header,
        "section_offset": offset,
        "values": list(struct.unpack_from("<9I", section, offset)),
        "status": "unverified_framing_hypothesis",
        "live_state_eligible": False,
    }


def sentinel_candidates(data: bytes, *, start: int, length: int) -> dict:
    """Audit a bounded section for a hypothesis: FF padding, 14 zeros, 8 words.

    This shape also matches unrelated fields. Return every witness, never
    select the last or largest one, and never infer currency names.
    """
    if (type(start) is not int or type(length) is not int
            or start < 0 or length < 0 or start + length > len(data)):
        raise ValueError("section must lie within the input bytes")
    section = data[start:start + length]
    matches = []
    for match in re.finditer(b"\xff{64,}\x00{14}", section):
        offset = match.end()
        if offset + 32 <= len(section):
            matches.append({
                "offset": start + offset,
                "section_offset": offset,
                "values": list(struct.unpack_from("<8I", section, offset)),
            })
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "section_start": start,
        "section_length": length,
        "candidates": matches,
        "status": "unverified_structural_hypothesis",
        "live_state_eligible": False,
    }


def locate_vector(data: bytes, values: Sequence[int]) -> dict:
    """Find all unaligned uint32 vector witnesses without choosing a record."""
    values = tuple(values)
    if not values or any(type(v) is not int or not 0 <= v <= 0xFFFFFFFF for v in values):
        raise ValueError("values must be a nonempty sequence of uint32 integers")
    needle = struct.pack(f"<{len(values)}I", *values)
    offsets = []
    start = 0
    while (offset := data.find(needle, start)) >= 0:
        offsets.append(offset)
        start = offset + 1
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "byte_length": len(data),
        "encoding": "little-endian uint32",
        "values": list(values),
        "offsets": offsets,
        "status": "unverified_byte_witness",
        "live_state_eligible": False,
    }
