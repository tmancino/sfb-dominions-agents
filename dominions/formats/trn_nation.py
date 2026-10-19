#!/usr/bin/env python3
"""Decode the stored per-nation state in a Dominions 6 save file.

Scope: the per-nation numbers the client shows on the F2 score graphs and the
F1/F5 overview -- province count, Dominion, Research, gem income, and gold
income -- read straight out of the bytes, for one nation, with no game window.

Two files carry this record, and BOTH read here at the SAME offsets:

- ``ftherlnd`` -- the master state file. It holds every nation's record with no
  fog, so it is the god-view oracle and the substrate an RL loop hosts against.
- ``mid_<nation>.trn`` -- the fog-limited turn file. It carries the *reading*
  nation's OWN record fully populated (the client draws that nation's F2/F5 from
  it); other nations' records are present but zeroed by fog.

WHY THIS MATTERS. The magic-order sweep (documents/magic-stealth-orders.md)
proved every magic effect -- cast, forge, research, site-search -- lands in
stored state the reader was blind to (research, Dominion, gems). Those fields
are decoded here, so a magic order finally changes an *observable* number.

HOW IT WAS PROVEN. The engine's own scoreboard (``scores.html``, parsed by
``state_reader.read_scores``) is the answer key. A Middle-Era all-AI game was
hosted forward nine turns; for each of the four nations the per-turn score
series was matched byte-for-byte against a fixed offset in the nation record.
A field that reproduces a nine-point series for four nations at once (36 points)
is proven; a one-turn coincidence cannot survive that. See
documents/trn-interior.md for the full account, including the fields that did
NOT close (gem STOCK, the per-school research breakdown).

The record is found by the two-byte tag ``0x2286`` immediately followed by the
``uint16`` nation id -- the same marker ``formats/make_human_seat.py`` flips to
seat a human. Numbers are plain little-endian; this record carries no strings.

No public spec exists. Determined by measurement against the scoreboard, not
from any published spec. Research use only.
"""
from __future__ import annotations

import struct
import sys
from dataclasses import dataclass
from pathlib import Path

#: The per-nation record opens with this two-byte tag, then the uint16 nation id.
#: `formats/make_human_seat.py` locates the same marker to flip a seat AI<->human.
NATION_MARKER = b"\x86\x22"

# The lowest-id nation's province section has no NATION_MARKER.  Its section
# still has the measured framing used by reconstruct_2h: the preceding
# province-list sentinel, then `<nation u32> 02 31`.  Keep this structural
# fallback here so all consumers share the same locator.
_PROVINCE_SENTINEL = b"\x1a\x02" + b"\xff" * 4
_SECTION_TAG = b"\x02\x31"

#: Field offsets, measured from the record anchor: the first byte of
#: NATION_MARKER for tagged records, or two bytes before the untagged lowest
#: nation's `<id u32>`. Proven by the score-series oracle across four nations
#: and nine turns -- see the module
#: doc and documents/trn-interior.md.
#: uint32, the TREASURY -- gold in hand, not income. Measured 2026-09-03 across seven files
#: and two nations: Ulm 1,068 at turn 2 rising to 7,083 by turn 16 (it recruited one 7-gold
#: unit a turn while earning ~450), 7,465 the turn after a hold (+382 = income 416 minus
#: upkeep), and a different value in each of four turn-17 variants of the SAME turn according
#: to what that variant fought and took; Pythium 958 at turn 9. Read as uint32 because a
#: treasury outgrows uint16 in a long game; the high half is 0 in every file measured.
OFF_GOLD = 8
#: CANDIDATE, not decoded: uint16 at +542 grew 105 -> 123 over five turns while gem income was
#: 5/turn (expected +25). One weak witness, no oracle, and it sits between dominion (+540) and
#: gem income (+544) -- plausible as a gem stock, but `nation.gem_stock` stays OPEN in the obs
#: registry until something proves it. Do not read it as truth.
OFF_GEM_STOCK_CANDIDATE = 542
OFF_PROVINCES = 536    #: uint16, province count. Score == this value.
OFF_DOMINION = 540     #: uint16, Dominion in half-units. F2 score == value // 2.
OFF_GEM_INCOME = 544   #: uint16, recurring gem income (see the caveat below).
OFF_RESEARCH = 546     #: uint16, research points x10. F2/F5 score == value // 10.
OFF_INCOME = 548       #: uint16, gold income. Score == this value.

#: The Dominion field stores twice the F2 score; the Research field stores ten
#: times it. These are the divisors the client applies, measured exactly (integer
#: division reproduced all 72 oracle points).
DOMINION_SCALE = 2
RESEARCH_SCALE = 10

#: The furthest field we read; a record must extend at least this far to be valid.
_MIN_RECORD_SPAN = OFF_INCOME + 2


class NotANationRecord(Exception):
    """The bytes do not carry a nation record we know how to read.

    Raised when neither the tagged marker nor a unique, structurally framed
    untagged lowest-nation record is present, or the file ends before the
    fields -- fail loud rather than return a half-read record.
    """


@dataclass(frozen=True)
class NationState:
    """The stored per-nation state for one nation, one turn.

    Every field here is a BYTE-DECODED stored value proven against the engine's
    scoreboard. Values that the client *computes* (magic paths) or that did NOT
    close against an oracle (gem STOCK, per-school research) are deliberately
    absent -- see documents/trn-interior.md. `research` and `dominion` are the
    numbers the F2/F5 screens display (the raw fields are ten- and two-times
    these; the raw values are kept for callers that want the finer resolution).
    """
    nation: int          #: the nation id this record is for
    offset: int          #: file offset of the record anchor (logical for an untagged record)
    provinces: int       #: province count (F2 Provinces score)
    dominion: int        #: Dominion (F2 score) == dominion_raw // 2
    research: int        #: Research (F2/F5 score) == research_raw // 10
    gem_income: int      #: recurring gem income; see the caveat below
    income: int          #: gold income (F1 national-summary income)
    gold: int            #: the TREASURY: gold in hand this turn (see OFF_GOLD)
    dominion_raw: int    #: the stored Dominion field, in half-units
    research_raw: int    #: the stored research field, in tenths of a point

    #: CAVEAT on gem_income. The stored field is the RECURRING gem income and
    #: matches the scoreboard on the ordinary turn. On a turn where the game hands
    #: out one-off event gems (a find, a random event) the scoreboard's Gem Income
    #: momentarily reads higher while this field stays at the recurring rate. So
    #: treat gem_income as the durable rate, not a guarantee of that single turn's
    #: scoreboard cell. (Confirmed: 36 of 40 oracle points matched exactly; the 4
    #: misses were all upward one-turn spikes.) Gem STOCK -- the accumulated gems a
    #: magic order spends -- is NOT here: no field tracked per-nation accumulation
    #: and the scoreboard offers no stock column to prove one. See the docs.


def _find_nation_marker(data: bytes, nation: int) -> int:
    marker = NATION_MARKER + struct.pack("<H", nation)
    idx = data.find(marker)
    if idx < 0:
        idx = _find_untagged_lowest_record(data, nation, marker)
    if idx + _MIN_RECORD_SPAN > len(data):
        raise NotANationRecord(
            f"nation-{nation} record at {idx:#x} ends before its fields (need "
            f"{_MIN_RECORD_SPAN} bytes, have {len(data) - idx})")
    return idx


def _find_untagged_lowest_record(data: bytes, nation: int, marker: bytes) -> int:
    """Find the engine's untagged lowest-nation record, if structurally provable.

    Illwinter omits ``86 22 <id>`` for the lowest active nation.  The record's
    province section remains framed by the province-list sentinel and its own
    ``<id u32> 02 31`` header.  We only accept that form when the requested id
    is below every tagged nation id, the candidate is unique, and it precedes
    the first tagged nation record.  This prevents treating an arbitrary byte
    sequence or a truncated record as a nation record.
    """
    tagged: list[tuple[int, int]] = []
    pos = 0
    while True:
        pos = data.find(NATION_MARKER, pos)
        if pos < 0:
            break
        if pos + 4 <= len(data):
            tagged.append((pos, struct.unpack_from("<H", data, pos + 2)[0]))
        pos += 1
    valid_tagged = [(offset, nid) for offset, nid in tagged if 1 <= nid <= 250]
    if not valid_tagged or nation >= min(nid for _, nid in valid_tagged):
        raise NotANationRecord(
            f"no nation-{nation} marker {marker!r} in the file; not a save we can read")

    prefix = _PROVINCE_SENTINEL + struct.pack("<I", nation) + _SECTION_TAG
    first_tagged = min(offset for offset, _ in valid_tagged)
    candidates: list[int] = []
    pos = data.find(prefix)
    while pos >= 0:
        section = pos + len(_PROVINCE_SENTINEL)
        # The logical base is two bytes before the section's u32 nation id,
        # matching the tagged form where base+2 starts the same section header.
        base = section - 2
        if base + _MIN_RECORD_SPAN <= len(data) and section < first_tagged:
            candidates.append(base)
        pos = data.find(prefix, pos + 1)
    if len(candidates) != 1:
        raise NotANationRecord(
            f"nation-{nation} has no unique structurally framed untagged record "
            f"(candidates={len(candidates)})")
    return candidates[0]


def read_nation_state(data: bytes, nation: int = 60) -> NationState:
    """Decode one nation's stored state from `ftherlnd` or a `.trn`.

    `nation` is the nation id (Middle-Era Ulm is 60). Works on `ftherlnd` for any
    nation (god view) and on `mid_<nation>.trn` for that file's OWN nation (the
    fog-limited player view stores the reading nation's record fully; another
    nation's record in a `.trn` is fog-zeroed and will read as all zeros).

    Raises `NotANationRecord` if the nation's marker is absent or the record is
    truncated -- a build or file we have not measured, surfaced rather than
    guessed.
    """
    base = _find_nation_marker(data, nation)

    def u16(off: int) -> int:
        return struct.unpack_from("<H", data, base + off)[0]

    dominion_raw = u16(OFF_DOMINION)
    research_raw = u16(OFF_RESEARCH)
    return NationState(
        nation=nation,
        offset=base,
        gold=struct.unpack_from("<I", data, base + OFF_GOLD)[0],
        provinces=u16(OFF_PROVINCES),
        dominion=dominion_raw // DOMINION_SCALE,
        research=research_raw // RESEARCH_SCALE,
        gem_income=u16(OFF_GEM_INCOME),
        income=u16(OFF_INCOME),
        dominion_raw=dominion_raw,
        research_raw=research_raw,
    )


def _report(path: Path, nation: int) -> None:
    state = read_nation_state(path.read_bytes(), nation)
    print(f"{path.name}: nation {state.nation} @ {state.offset:#x}")
    print(f"    provinces  {state.provinces}")
    print(f"    dominion   {state.dominion}   (raw {state.dominion_raw})")
    print(f"    research   {state.research}   (raw {state.research_raw})")
    print(f"    gem income {state.gem_income}")
    print(f"    income     {state.income}")


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if not a.startswith("--nation=")]
    nats = [int(a.removeprefix("--nation=")) for a in argv[1:] if a.startswith("--nation=")]
    nation = nats[0] if nats else 60
    if not args:
        print(f"usage: {argv[0]} [--nation=60] <ftherlnd|file.trn> [...]", file=sys.stderr)
        return 2
    for arg in args:
        _report(Path(arg), nation)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))


# ---- the god's TITLE, per nation, in the fog view -------------------------------------------
#: Measured 2026-09-04 (mx000 .trn @53689 and its ftherlnd @441769, byte-identical): every
#: nation's pretender title sits in a small record `4f 4f 4f ac 0b` + u32 nation + `02 31` +
#: SIX signed bytes (one per scale -- order, productivity, heat, growth, luck, magic in some
#: order; CANDIDATE, the oracle is the pretender file's own scales) + the title XOR 0x4F,
#: comma-separated phrases ("Lord of Earthquakes, King of Kings, the Maker of Mountains").
#: The phrases are the pretender's magic (user 2026-09-04: "the proclamation is the give
#: away"); the phrase -> path table is learned by pairing these with the god view.
GOD_TITLE_MARKER = bytes.fromhex("4f4f4fac0b")
GOD_TITLE_TAG = bytes.fromhex("0231")
GOD_TITLE_SKIP = 6


def read_god_titles(data: bytes) -> dict[int, dict]:
    """{nation: {"title": str, "phrases": [str], "scales6": [int]}} for every nation whose
    title record is in `data` (a .trn or ftherlnd). A record whose tag or title is not
    where the layout says yields nothing for that nation, never a guess."""
    out: dict[int, dict] = {}
    pos = 0
    while True:
        i = data.find(GOD_TITLE_MARKER, pos)
        if i < 0:
            break
        pos = i + 1
        nation = struct.unpack_from("<I", data, i + 5)[0]
        if data[i + 9:i + 11] != GOD_TITLE_TAG or nation > 400:
            continue
        start = i + 11 + GOD_TITLE_SKIP
        end = data.find(b"\x4f", start)
        if end < 0 or end - start < 4 or end - start > 240:
            continue
        title = bytes(b ^ 0x4F for b in data[start:end]).decode("latin1", errors="replace")
        if not all(0x20 <= ord(ch) < 0x7F or ord(ch) >= 0xA0 for ch in title):
            continue
        # an EMPTY nation slot has the same record with zero bytes, which XOR to a run of "O"
        if " " not in title or not any(ch.islower() for ch in title):
            continue
        out[nation] = {"title": title, "phrases": [p.strip() for p in title.split(",") if p.strip()],
                       "scales6": list(struct.unpack_from("<6b", data, i + 11))}
    return out


#: A KEYWORD GUESS at the paths a title names -- explicitly unvalidated: the real table is
#: learned by pairing titles with the god view over many games. Each word is one path
#: letter; a phrase with no word here guesses nothing. Kept small and obvious on purpose.
PATH_WORDS = {
    "F": ("flame", "fire", "forge", "sun", "burning", "ember", "brilliant", "light", "volcano"),
    "A": ("wind", "storm", "sky", "cloud", "thunder", "air", "breeze", "wing", "heaven"),
    "W": ("water", "sea", "ocean", "river", "fisher", "rain", "tide", "wave", "deep", "ice", "winter", "frost"),
    "E": ("earth", "mountain", "stone", "rock", "earthquake", "iron", "ore", "cave", "mine", "forge"),
    "S": ("star", "dream", "wisdom", "mind", "astral", "moon", "fate", "prophecy", "sight", "oracle", "many names"),
    "D": ("death", "dead", "gallows", "necromancer", "grave", "tomb", "disease", "pestilence", "plague", "rot", "oblivion", "shadow"),
    "N": ("nature", "forest", "wood", "herb", "garden", "hunt", "spring", "beast", "harvest", "growth", "tree", "wild"),
    "B": ("blood", "sacrifice", "slaughter", "gore", "vein"),
}


def guess_paths(title: str) -> dict[str, int]:
    """{path letter: number of phrases that name it} -- a guess, by keyword, for the ledger to
    carry as `paths_guess` until the paired table exists. Never a level."""
    out: dict[str, int] = {}
    for phrase in title.lower().split(","):
        for letter, words in PATH_WORDS.items():
            if any(w in phrase for w in words):
                out[letter] = out.get(letter, 0) + 1
    return out
