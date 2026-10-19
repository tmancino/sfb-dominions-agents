#!/usr/bin/env python3
"""Decode the ACTIVE GLOBAL ENCHANTMENTS a Dominions 6 turn file carries.

WHY THIS EXISTS. A global enchantment (the client's F6 screen) is world state, not
nation state: the engine allows only a handful at once (`--globals X`, 3-9, default
5), the same enchantment can never be up twice, and casting one costs 50-150 gems.
`agent/global_rituals.py` therefore refuses to propose ANY global until it can read
what is already up -- its own and everyone else's -- because reading silence as "none
active" risks paying seventy gems to recast an enchantment that is already running.
Nothing decoded this list before, so that refusal fired on every turn of every game.

WHERE IT LIVES. The player's own `mid_<nation>.trn`, immediately after the mercenary
auction table. `formats/mercenary_records.py` already decoded that table: each company
record's 50-byte payload ends with the two-byte marker ``bc 68``, and the table ends
with a slot id of ``ff ff ff ff``. The six bytes ``bc 68 ff ff ff ff`` therefore mark
the end of the auction table, and the global array begins on the very next byte. That
six-byte run occurs EXACTLY ONCE in every real turn file measured (eight files, four
separate games; see the table below), which is what makes it a usable anchor.

THE RECORD. Forty-six bytes, fixed stride, one per active global, indices counting
from zero, the list closed by a record index of ``ff ff ff ff``::

    +0   uint32  record index (0, 1, 2, ... -- a record whose index is not its
                 position is a wrong anchor, not a gap)
    +4   uint16  0x3102 -- the same `02 31` section tag reconstruct_2h frames
                 nation and province sections with
    +6   uint32  the CASTER's instance id
    +10  uint16  the enchantment number (`effects_spells.raw_argument` of the
                 spell whose `effect_number` is 81, the global-enchantment effect)
    +12  uint16  the SPELL id (`spells.id` in gamedata)
    +14  uint16  the OWNING nation id
    +16  uint16  unexplained (0xffff for two witnesses, 1 for the third)
    +18  uint16  a counter that starts at 999 on the turn of the cast and drops by
                 exactly one per hosted turn; whether it is a lifetime or an
                 ordering key is NOT established here
    +20  uint16  unexplained (20 / 15 / 1 for the three witnesses)
    +22  20 bytes of zeroes in every witness
    +42  `ff ff 00 00` -- the record terminator

HOW IT WAS PROVEN (2026-09-15, capture-pair method, the same one-order/one-diff
discipline `formats/empowerment.py` and `formats/pretender_design.py` used). A Middle
Era Ulm seat was played headlessly to Enchantment research level 7 with an Earth-9
god and 379 Earth gems, on a two-island map where nothing could reach it. That one
turn was then cloned three ways and hosted with IDENTICAL orders except the spell:

| branch | order | what the decoded state showed afterwards |
|---|---|---|
| hold | research | gold income 1177, gem income 5 |
| cast | Riches from Beneath (1199) | gold income **1413** (+20%), 70 Earth gems spent |
| cast | Earth Blood Deep Well (1222) | gem income **22** (was 5), 80 Earth gems spent |

Both casts really took effect -- each moved its OWN documented number in a field this
repo had already decoded independently (`trn_nation.read_nation_state`). Aligning the
three hosted turn files past the turn message that shifts them apart leaves exactly
ONE inserted region in each casting branch, 21 bytes long, at the same structural
place, differing only where the spell differs::

    cast 1199:  01 00 00 00  02 31  11 00 00 00  23 00  af 04  3c 00  ff ff  e7 03  14
    cast 1222:  01 00 00 00  02 31  11 00 00 00  30 00  c6 04  3c 00  01 00  e7 03  0f
                ^ index 1    ^tag   ^ caster 17  ^ench  ^spell ^Ulm

0x23 = 35 and 0x30 = 48 are exactly the two spells' `effects_spells.raw_argument`;
0x04af = 1199 and 0x04c6 = 1222 are exactly their `spells.id`; 0x3c = 60 is Ulm.

A THIRD witness is the engine's own, not ours: the HOLD branch already carried one
record -- caster 18, enchantment 32, spell 1347, nation 61 -- and gamedata says spell
1347 is "Dark Skies", enchantment number 32, cast by the Marignon AI on its own
initiative. Casting a second global on the following turn appended a third record at
index 2 with the same stride and the same terminator, and every earlier record kept
its fields while its +18 counter dropped by one.

SCOPE, stated honestly:

- The PLAYER turn file only. `ftherlnd` (the god-view master state) carries the same
  record shape but NOT after this anchor, so this module refuses it rather than
  reading the wrong bytes. The agent observes its own `.trn`, so nothing needs it.
- A game hosted with `--mercsize 0` would have no company record and therefore no
  ``bc 68`` anchor. This module raises there; it never guesses an empty list.
- The two unexplained uint16s are reported raw and named `unexplained`. They are not
  interpreted.

No public spec exists. Determined by measurement against a real native game, not from
any published spec. Research use only.
"""
from __future__ import annotations

import struct
import sys
from dataclasses import dataclass
from pathlib import Path

#: The auction table's last company payload (`bc 68`) followed by its
#: end-of-table slot id. The global array starts on the next byte.
ANCHOR = bytes.fromhex("bc68ffffffff")

#: One active-global record, measured.
STRIDE = 46
RECORD_TAG = b"\x02\x31"
RECORD_END = b"\xff\xff\x00\x00"
LIST_END = 0xFFFFFFFF

#: The engine's own ceiling is nine slots (`--globals X`, 3-9). A run longer than
#: this is a wrong anchor, never a real list, so it fails loud instead of returning
#: hundreds of imagined globals.
MAX_RECORDS = 9


class NoGlobalArray(ValueError):
    """The file does not carry a readable active-global array at its anchor."""


@dataclass(frozen=True)
class GlobalEnchantment:
    """One global enchantment that is currently up, anywhere in the world."""

    index: int
    caster_id: int
    enchantment: int          #: effects_spells.raw_argument of the casting spell
    spell_id: int             #: spells.id
    nation: int               #: the owning nation id
    duration_counter: int     #: 999 on the turn of the cast, -1 per hosted turn
    unexplained: tuple[int, int]
    offset: int

    def as_dict(self) -> dict:
        return {"spell_id": self.spell_id, "nation": self.nation,
                "enchantment": self.enchantment, "caster_id": self.caster_id,
                "duration_counter": self.duration_counter, "offset": self.offset}


def locate(data: bytes) -> int:
    """Offset of the first active-global record, or raise.

    The anchor must occur exactly once. Two occurrences mean the byte run is not
    the auction terminator in this file, and picking either would be a guess.
    """
    first = data.find(ANCHOR)
    if first < 0:
        raise NoGlobalArray("no mercenary-table terminator to anchor the global array on")
    if data.find(ANCHOR, first + 1) >= 0:
        raise NoGlobalArray("the mercenary-table terminator is not unique in this file")
    return first + len(ANCHOR)


def read_globals(data: bytes) -> list[GlobalEnchantment]:
    """Every global enchantment currently up in the world, as the file records it.

    An EMPTY list means the array was found and read and holds nothing. A file whose
    array cannot be read raises `NoGlobalArray`; callers must keep the two apart,
    because "none are up" and "we cannot see what is up" buy very different decisions.
    """
    at = locate(data)
    out: list[GlobalEnchantment] = []
    while True:
        if at + 4 > len(data):
            raise NoGlobalArray("global array runs past the end of the file")
        index = struct.unpack_from("<I", data, at)[0]
        if index == LIST_END:
            return out
        if len(out) >= MAX_RECORDS:
            raise NoGlobalArray(
                f"more than {MAX_RECORDS} global records: the anchor is wrong")
        if at + STRIDE > len(data):
            raise NoGlobalArray("truncated global record")
        if index != len(out):
            raise NoGlobalArray(f"global record {len(out)} carries index {index}")
        if data[at + 4:at + 6] != RECORD_TAG:
            raise NoGlobalArray(f"global record {index} has no section tag")
        if data[at + 42:at + 46] != RECORD_END:
            raise NoGlobalArray(f"global record {index} has no record terminator")
        caster, enchantment, spell, nation, one, counter, two = struct.unpack_from(
            "<IHHHHHH", data, at + 6)
        out.append(GlobalEnchantment(
            index=index, caster_id=caster, enchantment=enchantment, spell_id=spell,
            nation=nation, duration_counter=counter, unexplained=(one, two), offset=at))
        at += STRIDE


def active_globals(data: bytes) -> list[dict]:
    """The decoded list in the shape `agent/global_rituals.py` consumes."""
    return [row.as_dict() for row in read_globals(data)]


def _report(path: Path) -> None:
    rows = read_globals(path.read_bytes())
    print(f"{path}: {len(rows)} active global enchantment(s)")
    for row in rows:
        print(f"  #{row.index} spell {row.spell_id} (enchantment {row.enchantment}) "
              f"nation {row.nation} caster {row.caster_id} counter {row.duration_counter}")


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    for name in argv:
        _report(Path(name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
