"""Province POPULATION (a decoded field) and RECRUITMENT POINTS (the manual's rule, verified
against the client) -- the two numbers the production cap needs beside gold.

Measured 2026-09-05 with the scripted client on a turn-21 h002 game, nine owned provinces:

* population / 10 is a u16 twelve bytes past the end of the marker's list (see below),
  shifted by four bytes per queued recruit (Khaz Hador, twelve queued: +64).
  Seven provinces exact; the capital reads the same way from the nation header.
* recruitment points = the manual's population rows (p.22: 20 + pop/100 up to 5,000 +
  pop/200 to 10,000 + pop/300 to 20,000 + pop/400 to 40,000 + pop/500 above), each row floored, times
  (1 + 0.1 x Order scale), times the fort's bonus (p.25: palisades +50 %, fortress +75 %,
  castle +100 %, citadel +125 %). Eight non-fort provinces matched exactly; the capital
  (castle) read 353 against 332-366 predicted -- the capital's own bonus is not settled.
* RESOURCES ARE NOT A STORED FIELD: not in the `.trn`, not in `ftherlnd`, in no form tried
  (shown, potential, productivity-corrected). The engine computes them from hidden
  per-province state. They remain learned from deliveries (agent/tactics/production.py).

THE MARKER OPENS A LIST (measured 2026-09-15). What the original decode took for a
four-byte constant `63 01 ff ff` is a TWO-byte marker followed by a variable-length list
of four-byte entries, each opening with a nation id, closed by the `ff ff` terminator:

    63 01 | <nation u16> xx xx | <nation u16> xx xx | ... | ff ff

`63 01 ff ff` is therefore only the EMPTY-list case. Every field after the list moves four
bytes per entry, so on a record whose list is not empty the old four-byte search found
nothing at all and population and unrest both came back unknown -- on 96 of 804 province
records across twenty-two real turn files, among them five of Marignon's six owned
provinces on turn 46 of g006. Nothing about this is gated on a fort: the marker sits at a
FIXED offset (54 bytes into the field region, i.e. past both names) in 804 of 804 records,
forted or not, and the first `63 01` inside a record's span is that marker in all 804.
The list's CONTENTS are not decoded here -- only its length, which is what moves the
fields the decoder reads. The shift is corroborated byte-exactly by the province LAYOUT
(`trn_provinces.read_layout`, itself validated against the board's own `.map` files):
the layout begins exactly 28 bytes past the population word on every record, with a
non-empty list as much as with an empty one.
"""
from __future__ import annotations

import re
import struct

#: The two bytes that OPEN the block. This is the anchor; what follows is the list.
QUEUE_MARKER = bytes.fromhex("6301")
#: Marker plus an immediately-closed list: the empty-list case, and the only shape the
#: original decode could find. `formats/reconstruct_2h.capital_lost` still searches it.
QUEUE_ANCHOR = QUEUE_MARKER + b"\xff\xff"
_LIST_TERMINATOR = 0xFFFF
_LIST_ENTRY = 4
#: A record carrying more entries than this is not a shape we have measured; refuse it
#: rather than walk off the end of the record into the next one.
_MAX_LIST_ENTRIES = 64
_POP_PAST_LIST = 12          # past the list, the queued ids (2 each), their costs (2 each), 12 bytes
_COMMANDERS_BEFORE_ANCHOR = -28  # commander queue entries precede troop entries
_QUEUED_BEFORE_ANCHOR = -26  # u16: recruits queued here (Khaz Hador: 12, and its population sat 48 bytes later)
_UNREST_BEFORE_ANCHOR = -30  # u16: unrest (Khaz Hador 9, Grey Mirks 13, the rest 0 -- as the client showed)


def _anchor(data: bytes, record_offset: int, span: int) -> int | None:
    lo, hi = record_offset, min(len(data), record_offset + span)
    m = re.search(re.escape(QUEUE_MARKER), data[lo:hi])
    if m is None or lo + m.start() + _UNREST_BEFORE_ANCHOR < 0:
        return None
    return lo + m.start()


def _past_list(data: bytes, anchor: int, record_offset: int, span: int) -> int | None:
    """The index just past the list's `ff ff` terminator, or None if it does not close.

    An unterminated list is a record shape we have not measured: say unknown rather than
    read whatever number happens to sit at the old fixed offset.
    """
    hi = min(len(data), record_offset + span)
    at = anchor + len(QUEUE_MARKER)
    for _ in range(_MAX_LIST_ENTRIES + 1):
        if at + 2 > hi:
            return None
        if struct.unpack_from("<H", data, at)[0] == _LIST_TERMINATOR:
            return at + 2
        at += _LIST_ENTRY
    return None


def population_at(data: bytes, record_offset: int, span: int = 500) -> int | None:
    """The population of the province whose record starts at `record_offset`, or None."""
    anchor = _anchor(data, record_offset, span)
    if anchor is None:
        return None
    past = _past_list(data, anchor, record_offset, span)
    if past is None:
        return None
    queued = (struct.unpack_from("<H", data, anchor + _COMMANDERS_BEFORE_ANCHOR)[0]
              + struct.unpack_from("<H", data, anchor + _QUEUED_BEFORE_ANCHOR)[0])
    at = past + _POP_PAST_LIST + 4 * queued
    if at + 2 > len(data):
        return None
    return struct.unpack_from("<H", data, at)[0] * 10


def unrest_at(data: bytes, record_offset: int, span: int = 500) -> int | None:
    anchor = _anchor(data, record_offset, span)
    if anchor is None or _past_list(data, anchor, record_offset, span) is None:
        return None
    return struct.unpack_from("<H", data, anchor + _UNREST_BEFORE_ANCHOR)[0]


#: Recruitment-point bonus by fort level (manual p.25).
FORT_RP_BONUS = {0: 0.0, 1: 0.50, 2: 0.75, 3: 1.00, 4: 1.25, 5: 1.50}


def recruit_points(population: int, order_scale: int = 0, fort_level: int = 0) -> int:
    pop = max(0, int(population))
    rows = ((5000, 100), (5000, 200), (10000, 300), (20000, 400), (10**9, 500))
    points, left = 20, pop
    for band, per in rows:
        take = min(left, band)
        points += take // per
        left -= take
        if left <= 0:
            break
    return int(points * (1.0 + 0.1 * int(order_scale)) * (1.0 + FORT_RP_BONUS.get(int(fort_level), 0.0)))
