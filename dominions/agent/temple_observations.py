"""Experimental player-report temple sensor, scoped to current owned records.

Native build/hold: field42 0->1 versus0->0. Demolish/hold:1->0 versus1->1.
Foreign ownership and siege semantics are not inferred from this bit.
"""

from dominions.formats import decode_2h as D
from dominions.formats import trn_provinces as P


def read(data, nation):
    header = D.read_header(data)
    if not header.known_build:
        raise ValueError("unverified report build")
    out = {}
    for r in P.read_provinces(data):
        if r.owner != nation:
            continue
        _, offset = P._read_string(data, r.offset + 6)
        _, offset = P._read_string(data, offset)
        value = data[offset + 42]
        out[r.province_id] = {
            "turn": header.turn,
            "has_temple": bool(value) if value in (0, 1) else None,
            "basis": "current player province record field42; ownership-scoped native contrast",
        }
    return out
