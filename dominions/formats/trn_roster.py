"""Read a nation's LIVE roster out of its .trn (its complete client-server snapshot).

VALIDATED building block for whole-state turn-file generation (see documents/2h-format.md,
"Whole-state turn files"). Dominions is client-server: the .trn the server sends a player holds
that player's own units in the SAME 173-byte record format as the .2h — iid@0, owner@+64 = nation
id, type@+32, hp@+34 — as one contiguous block that also carries other nations' visible units.
Filtering that block by owner yields exactly this nation's current roster; the records copy into a
.2h unit block near-verbatim (only a per-record turn/age counter at +40 differs by one).

NOT sufficient alone to regenerate a valid whole-state .2h across a roster CHANGE: the .2h header
carries per-province records coupled to the roster, and the order region is a per-commander block
list. Those still need decoding, or the file must come from a submitting client. This module
supplies the roster-read half, proven correct.
"""
from __future__ import annotations

import sqlite3
import struct
from pathlib import Path


def valid_types(db: Path) -> set[int]:
    """The set of unit type ids that have positive base HP (used to recognise real records)."""
    out: set[int] = set()
    for rid, rhp in sqlite3.connect(str(db)).execute("select id,hp from BaseU"):
        try:
            if int(rhp) > 0:
                out.add(int(rid))
        except (TypeError, ValueError):
            continue
    return out


def _is_record(d: bytes, o: int, valid: set[int], strict: bool = False) -> bool:
    if o < 0 or o + 173 > len(d):
        return False
    tid = struct.unpack_from("<H", d, o + 32)[0]
    iid = struct.unpack_from("<I", d, o)[0]
    hpv = struct.unpack_from("<H", d, o + 34)[0]
    if not (tid in valid and iid <= 200000 and 0 < hpv < 2000):
        return False
    if iid >= 1 or strict:
        return iid >= 1
    # instance id 0 is real: the engine hands a fresh recruit the lowest free id, and the
    # first War Dog recruited in a game got 0 (measured 2026-09-03); rejecting it made the
    # block start one record late and the rebuilt file one record too long. Zero-filled
    # filler also reads as id 0, so a 0 counts only beside a strict record (a unit block
    # never holds one unit alone -- the pretender is always in it) with a real owner.
    owner = struct.unpack_from("<H", d, o + 64)[0]
    return 1 <= owner <= 250 and (_is_record(d, o - 173, valid, True) or _is_record(d, o + 173, valid, True))


def find_unit_block(d: bytes, valid: set[int], nation: int = 60,
                    commander_ids: set[int] | None = None) -> tuple[int | None, list[bytes]]:
    """Return (block_start, [173-byte records owned by `nation`]) from the unit block.

    Every offset where the nation id appears is a CANDIDATE anchor; the block is the one whose
    173-byte lattice runs LONGEST. Taking the first plausible hit instead found a one-record
    "block" 55 KB early inside the province section of a real turn file (a unit id of 2 and a
    type of 7 are not rare bytes), which made the rebuilt orders file carry one unit and put
    its block header after the units -- the engine hung on that (headless game 18, 2026-09-03).
    Candidates are scored by how many records THIS nation owns in the run -- a .trn holds
    every nation's units, so the longest run on the map is often somebody else's.

    THE BATTLE ROSTER (2026-09-05): after a fight the .trn carries a SECOND unit array, both
    sides of the fight, later in the file. It lists the units that fought -- the dead included
    -- and none that stood elsewhere, and it can be the longest run of ours. Rebuilding from
    it gave orders to dead units (get2h: getting unit over unr N, no one) and dropped the
    priests, smiths, scouts and the god (rider with master -1): 12 of 48 games a batch. With
    `commander_ids` (the detail blocks, `trn_commanders.commander_numbers`) the block holding
    the most of them wins first; earlier in the file wins a tie.
    """
    needle = struct.pack("<H", nation)
    candidates: list[tuple[int, int, int]] = []
    seen: set[int] = set()
    j = d.find(needle)
    while j != -1:
        start = j - 64
        if _is_record(d, start, valid):
            while _is_record(d, start - 173, valid):
                start -= 173
            if start not in seen:
                seen.add(start)
                o = start
                owned = 0
                while _is_record(d, o, valid):
                    if struct.unpack_from("<H", d, o + 64)[0] == nation:
                        owned += 1
                    o += 173
                cmds = 0
                if commander_ids:
                    o = start
                    while _is_record(d, o, valid):
                        if struct.unpack_from("<H", d, o + 64)[0] == nation and struct.unpack_from("<I", d, o)[0] in commander_ids:
                            cmds += 1
                        o += 173
                candidates.append((start, owned, cmds))
        j = d.find(needle, j + 1)
    if not candidates:
        return None, []
    # A candidate must hold at least half as many of OUR records as the fullest one -- a
    # one-record stale copy that happens to carry a known commander's id must never beat the
    # real array (25 of 48 games rebuilt from one unit, 2026-09-05 18:02). Among those, the
    # most known commanders wins (the live array over a battle roster), earliest on a tie.
    fullest = max(owned for _, owned, _ in candidates)
    eligible = [c for c in candidates if c[1] * 2 >= fullest]
    best_start = max(eligible, key=lambda c: (c[2], c[1], -c[0]))[0]
    recs = []
    o = best_start
    while _is_record(d, o, valid):
        if struct.unpack_from("<H", d, o + 64)[0] == nation:
            recs.append(d[o:o + 173])
        o += 173
    return best_start, recs


def two_h_block(d: bytes, valid: set[int], start: int = 0x1172) -> tuple[int, int]:
    """Extent [start, end) of a .2h's contiguous 173-byte unit block."""
    o = start
    while _is_record(d, o, valid):
        o += 173
    return start, o


def commanders(recs: list[bytes]) -> list[int]:
    """Instance ids of leader records (squad-link 0xffffffff at +28)."""
    out = []
    for r in recs:
        if struct.unpack_from("<I", r, 28)[0] == 0xFFFFFFFF:
            out.append(struct.unpack_from("<I", r, 0)[0])
    return out


def current_records(data: bytes, hp_by_type: dict[int, int]):
    """Read the player snapshot before the later A3 section and battle arrays.

    Retains original file offsets. Turn-53 h005 reconstruction of this region
    was accepted by the engine with 279 own units; whole-file voting chose one.
    Files without that measured boundary retain the existing decoder behavior.
    """
    from dominions.formats import decode_2h, reconstruct_2h
    boundary = data.find(reconstruct_2h.A3)
    snapshot = data[:boundary] if boundary >= 0 else data
    return decode_2h.unit_records(snapshot, hp_by_type)
