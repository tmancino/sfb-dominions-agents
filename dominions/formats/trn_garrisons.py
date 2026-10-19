#!/usr/bin/env python3
"""Decode the player-visible INDEPENDENT GARRISON records in a Dominions 6 `.trn`.

What a player sees of a neighbouring independent province is not "about N units":
the turn file carries, per visible province, the two most numerous non-commander
unit types with their EXACT counts (counts are aggregated by display name, so the
three "Longdead" type ids read as one line of 63). Commanders and every further
type are absent, so the record under-counts the garrison by 0-40% -- the hidden
remainder is what an intelligence model must estimate from the two named types.

Measured 2026-09-03 against the master file (`ftherlnd`) of three saved games
(`capture`, `w5_g`, `mage_substrate`): 18 records, every count exact after
grouping by name. Layout, little-endian, nine `u32` then a marker:

    +0  sequence      +4  province id    +8  a (50 or 30 observed when seen; 0 in an unseen stub)
    +12 b (varies)    +16 type_1         +20 flag
    +24 count_1       +28 count_2        +32 type_2 (0 when there is no second type)
    +36 marker 3C 00 FF FF, then an obfuscated variable-length tail (undecoded)

`a`, `b`, `flag` and the tail are NOT claimed; they are carried through raw.
Research use only; no published spec exists for the `.trn`.
"""
from __future__ import annotations

import struct
import sys
from dataclasses import dataclass
from pathlib import Path

MARKER = b"\x3c\x00\xff\xff"
HEADER = 36  # bytes of nine u32 before the marker
MAX_PLAUSIBLE_PROVINCE = 5000


@dataclass(frozen=True)
class GarrisonRecord:
    offset: int
    sequence: int
    province: int
    seen: bool               # the record names at least one type; an unseen stub has type_1 == 0
    type_1: int
    count_1: int
    type_2: int              # 0 when the province shows a single type
    count_2: int
    raw_a: int
    raw_b: int
    raw_flag: int

    def visible(self) -> dict[int, int]:
        """type id -> exact count for the (up to two) types the player is shown."""
        out = {}
        if self.type_1:
            out[self.type_1] = self.count_1
        if self.type_2:
            out[self.type_2] = self.count_2
        return out


def read_garrisons(data: bytes, valid_types: set[int], *,
                   valid_provinces: set[int] | None = None) -> list[GarrisonRecord]:
    """Scan records, optionally restricting IDs to the actual province table.

    Map membership removes off-map marker matches; it does not establish record
    framing or report visibility. Omitting it preserves legacy research scans.
    """
    out: list[GarrisonRecord] = []
    o = data.find(MARKER)
    while o != -1:
        h = o - HEADER
        if h >= 0:
            seq, prov, a, b, t1, flag, c1, c2, t2 = struct.unpack_from("<9I", data, h)
            if (1 <= prov <= MAX_PLAUSIBLE_PROVINCE
                    and (valid_provinces is None or prov in valid_provinces)
                    and (t1 in valid_types or t1 == 0) and (t2 in valid_types or t2 == 0)):
                out.append(GarrisonRecord(h, seq, prov, t1 != 0, t1, c1, t2, c2, a, b, flag))
        o = data.find(MARKER, o + 1)
    return out


def main(argv: list[str]) -> int:
    from .trn_roster import valid_types
    if len(argv) != 3:
        print("usage: trn_garrisons.py <file.trn> <gamedata.sqlite3>", file=sys.stderr)
        return 2
    recs = read_garrisons(Path(argv[1]).read_bytes(), valid_types(Path(argv[2])))
    for r in recs:
        print(f"province {r.province:4d} seen={r.seen} {r.visible()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
