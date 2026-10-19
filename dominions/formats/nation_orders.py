#!/usr/bin/env python3
"""Decode the NATION-level orders in a Dominions 6 `.2h` -- the ones a player sets on
the F5 Research screen or the Send Message dialog, distinct from a commander's own
order block (`decode_2h.MOVE_ORDERS`, `decode_2h.write_move_order`).

Both orders here were pinned by the same method as the rest of this campaign: drive
the real client on the developed Pythium substrate (`documents/developed-nation-verbs.md`),
give ONE order, end the turn, and diff the birthed `.2h` against a same-turn, same-shape
control that held. No offset here is guessed; every one is a byte that moved in a clean
A/B (or A/B/C) diff and nowhere else, `documents/nation-orders.md` records the exact
files and diffs. Research use only.

## What is decoded

- **Research school priority (F5).** Clicking an unqueued school on the F5 screen
  APPENDS that school's id to a queue array stored as a run of little-endian `uint16`
  school ids, terminated by `0xFFFF`, inside a fixed-size padded region. Adding
  an entry overwrites the terminator and advances it into padding without growing
  the file. `read_research_queue` / `append_research_priority`.
- **Send resources (the `s` hotkey -> Send gold).** Choosing "Send gold" to a nation
  and a gold amount appends a 12-byte record to a second, unrelated growable list
  (also `0xFFFFFFFF`-terminated) near the end of the file. `read_gold_messages` /
  `append_gold_message`.

## What is out, and why

- **Choose legendary (level-9) spell.** Not reachable: naming a level-9 spell needs a
  caster who has RESEARCHED level 9 in some school, and the Pythium substrate's
  highest school level is 2 (`documents/developed-nation-verbs.md`). No capture was
  possible; nothing is guessed here. See `documents/nation-orders.md`.
- **Global-enchantment view (F6).** Confirmed read-only in the client (no order control
  on that screen) -- N/A, not a nation order.
- **Send magic gems / blood slaves / magic item / diplomatic missive.** The Send
  Message dialog offers five choices; only "Send gold" was captured. The other four
  almost certainly share the growable-list mechanism `read_gold_messages` already
  decodes (same dialog, same "Messages to be dispatched" list), but each has its own
  message-type code and payload shape that was not captured on purpose, so none is
  named here -- see the module doc in `documents/nation-orders.md`.
"""
from __future__ import annotations

import struct
import sys
from dataclasses import dataclass
from pathlib import Path

#: The research queue is a run of little-endian uint16 school ids, terminated by
#: 0xFFFF. School ids match the F5 screen's own order (and the order the pretender
#: form-magic paths use is a DIFFERENT enum -- do not confuse the two):
#:   0 Conjuration, 1 Alteration, 2 Evocation, 3 Construction, 4 Enchantment,
#:   5 Thaumaturgy, 6 Blood Magic
#: 5 (Thaumaturgy) and 2 (Evocation) were the pre-existing queue on the capture
#: substrate; 6 (Blood Magic) is the id the client wrote when "Blood Magic" was
#: clicked to add it -- see documents/nation-orders.md for the exact diff.
SCHOOL_NAMES = {
    0: "conjuration", 1: "alteration", 2: "evocation", 3: "construction",
    4: "enchantment", 5: "thaumaturgy", 6: "blood magic",
}
_QUEUE_TERMINATOR = 0xFFFF

#: The Send Message dialog's "Send gold" record, 12 bytes, appended right before the
#: list's own 0xFFFFFFFF terminator (which itself follows one FIXED, always-present
#: 0xFFFFFFFF word -- present and unchanged in every capture, meaning unrelated to
#: this list; do not touch it).
#:   +0..+3  0x00000000              -- constant in both captures; unidentified,
#:                                       always zero when a gold message is queued
#:   +4      recipient nation id (u8) -- measured: 60 (Ulm) both times
#:   +5      0x00                     -- constant
#:   +6      0x01                     -- constant; hypothesised message-type code for
#:                                       "gold" (Send Message's own type ordinal),
#:                                       unconfirmed against the other 4 message kinds
#:   +7..+8  amount, uint16 LE        -- measured twice: 222 and 999, both exact
#:   +9..+10 0x0000                   -- constant
#:   +11     0x78                     -- constant in both captures; unidentified
_GOLD_RECORD_LEN = 12
_GOLD_RECIPIENT_OFF = 4
_GOLD_TYPE_OFF = 6
_GOLD_AMOUNT_OFF = 7
_GOLD_TYPE_SEND_GOLD = 1
_GOLD_TAIL_CONST = 0x78


class NoQueueFound(ValueError):
    """The research queue could not be located: no unit block to anchor on, or the anchored
    slot holds neither a school id nor the terminator -- an unmeasured build or layout.

    A ValueError so it travels the same path every other writer refusal does:
    `coordinator.Synthesis` records it as a REJECTED order with its reason and the turn
    continues, rather than crashing the game (the writers-throw-on-an-illegal-param
    contract, plan section 3)."""


class NoGoldListFound(Exception):
    """No `0xFFFFFFFF, 0xFFFFFFFF` (or record..., 0xFFFFFFFF) run was found."""


@dataclass(frozen=True)
class GoldMessage:
    recipient_nation: int
    amount: int


#: The research queue is ANCHORED: it begins exactly this many bytes before the nation's
#: first unit record, and runs until its 0xFFFF terminator, with 0x0000 padding after.
#: Measured 2026-09-03 on five files and two nations -- the Pythium substrate (a real queue
#: [Blood, Evocation], terminator at first_record-44) and four Ulm files, client-written and
#: rebuilt, all with an EMPTY queue whose terminator sits at first_record-48. The old
#: unanchored scan ("the longest run of valid school ids ending in 0xFFFF") could not tell an
#: empty queue from padding and matched noise 4 KB away on every Ulm file, so every research
#: order this agent ever proposed was refused. That is why the magic lane showed one rejected
#: order per turn for the whole of the first fourteen-turn game.
RESEARCH_QUEUE_BEFORE_UNITS = 48


def research_queue_offset(data: bytes, valid_types: set[int], nation: int = 60) -> int:
    """Where this nation's research queue starts: `first unit record - 48`."""
    from dominions.formats.research_levels import read
    try:
        native = read(data, nation=nation)['offset'] + 48
        first = struct.unpack_from('<H', data, native)[0]
        if (first == 0xffff or first in SCHOOL_NAMES) and data[native + 2:native + 16] == b'\xff' * 14:
            return native  # empty/single queue: native hosted FF layout
    except (ValueError, struct.error):
        pass
    from dominions.formats import trn_roster as _TR
    start, _ = _TR.find_unit_block(data, valid_types, nation)
    if start is None:
        raise NoQueueFound(f"no unit block for nation {nation}: the research queue cannot be anchored")
    offset = start - RESEARCH_QUEUE_BEFORE_UNITS
    if offset < 0:
        raise NoQueueFound("the unit block starts too early for a research queue to precede it")
    first = struct.unpack_from("<H", data, offset)[0]
    # 0x0000 is BOTH school 0 (conjuration) and this format's padding, so a zero here proves
    # nothing: accepting it wrote a school id into padding on a grown file (161 units), where
    # the queue is no longer 48 bytes before the block -- measured 2026-09-03, headless game 15.
    # Only an outright terminator (an empty queue) or a NON-ZERO school id is proof.
    if first == 0:
        # A native research-block anchor can distinguish school zero from
        # unrelated padding. Keep refusing zero on legacy unverified layouts.
        from dominions.formats.research_levels import read

        try:
            anchored = read(data, nation=nation)['offset'] + 48
        except ValueError:
            anchored = None
        if anchored == offset:
            terminator, _ = read_queue_at(data, offset)
            if data[terminator + 2:terminator + 6] == bytes(4):
                return offset
        raise NoQueueFound(
            f"the slot {RESEARCH_QUEUE_BEFORE_UNITS} bytes before the unit block is 0x0000, which is "
            "padding and school 0 alike -- the queue cannot be proven here, so nothing is written")
    if first != _QUEUE_TERMINATOR and first not in SCHOOL_NAMES:
        raise NoQueueFound(
            f"the slot {RESEARCH_QUEUE_BEFORE_UNITS} bytes before the unit block holds {first:#06x}, "
            "which is neither a school id nor the terminator")
    read_queue_at(data, offset)          # it must parse as a queue, terminator and all
    return offset


def append_native_research_priority(data: bytes, school_id: int, *, nation: int,
                                   valid_types: set[int]) -> bytes:
    """Write the hosted empty FF layout, otherwise retain legacy padded-queue checks."""
    if type(school_id) is not int or school_id not in SCHOOL_NAMES:
        raise ValueError('invalid research school')
    from dominions.formats.research_levels import read
    try:
        native = read(data, nation=nation)['offset'] + 48
    except ValueError:
        native = None
    if native is not None and data[native:native + 16] == b'\xff' * 16:
        out = bytearray(data)
        struct.pack_into('<H', out, native, school_id)
        return bytes(out)
    offset = research_queue_offset(data, valid_types, nation)
    return append_research_priority_at(data, offset, school_id)


def replace_single_research_priority(data: bytes, school_id: int, *, nation: int) -> bytes:
    """Replace the native-verified single-entry queue without changing file size.

    This is deliberately distinct from appending: multientry/empty layouts
    have not been verified for replacement. The research block anchors the
    field independently of the variable trailing array and the first unit.
    """
    from dominions.formats.research_levels import read

    if type(school_id) is not int or school_id not in SCHOOL_NAMES:
        raise ValueError('invalid research school')
    offset = read(data, nation=nation)['offset'] + 48
    if offset + 8 > len(data):
        raise NoQueueFound('truncated single research queue')
    prior, sentinel, padding1, padding2 = struct.unpack_from('<4H', data, offset)
    if prior not in SCHOOL_NAMES or sentinel != 0xffff or padding1 or padding2:
        raise NoQueueFound('verified single-entry research queue required')
    out = bytearray(data)
    struct.pack_into('<H', out, offset, school_id)
    return bytes(out)


def read_queue_at(data: bytes, offset: int) -> tuple[int, list[int]]:
    """`(terminator_offset, school_ids)` for the queue starting at `offset`."""
    ids: list[int] = []
    o = offset
    while o + 2 <= len(data):
        value = struct.unpack_from("<H", data, o)[0]
        if value == _QUEUE_TERMINATOR:
            return o, ids
        if value not in SCHOOL_NAMES or value in ids:
            raise NoQueueFound(f"queue at {offset} holds {value:#06x} at {o}: not a fresh school id")
        ids.append(value)
        o += 2
    raise NoQueueFound(f"queue at {offset} runs off the end of the file with no terminator")


def read_research_queue(data: bytes) -> tuple[int, list[int]]:
    """The queued research-school ids, in priority order (first = current target).

    Returns `(terminator_offset, school_ids)`. Found by scanning for the LONGEST run
    of little-endian uint16 values that are all valid school ids (0..6) and are
    immediately followed by the `0xFFFF` terminator -- the same "let the data prove
    where it is" approach `decode_2h.unit_records` uses, because there is no marker
    byte in front of this array. Raises `NoQueueFound` rather than guess if no such
    run exists (an empty queue -- nothing researched and nothing queued -- also
    raises, since a zero-length run in front of many other valid-looking `0xFFFF`
    pairs elsewhere in the file cannot be told apart from noise).
    """
    # A real queue never repeats a school (queuing an already-queued school just
    # raises its target level in the client, it does not add a second entry), so
    # a run is required to hold DISTINCT ids. That is what keeps this from matching
    # the zero-padding that is otherwise everywhere in the file: `0x0000` alone is a
    # "valid" school id (Conjuration), but a run of two or more back-to-back zeros
    # is padding, not a queue, and is rejected as soon as the id repeats.
    # Scanned at every byte offset, not just even ones: the queue is not guaranteed
    # to sit on a 2-byte boundary (measured: it starts at an ODD file offset on the
    # capture substrate), the same way commander order blocks elsewhere in this
    # format are found by byte-level anchor rather than assumed alignment.
    best: tuple[int, list[int]] | None = None
    limit = len(data) - 1
    i = 0
    while i < limit:
        run: list[int] = []
        seen: set[int] = set()
        j = i
        while j < limit:
            value = struct.unpack_from("<H", data, j)[0]
            if value not in SCHOOL_NAMES or value in seen:
                break
            run.append(value)
            seen.add(value)
            j += 2
        # A run that starts with school 0 (Conjuration) and is longer than 1 entry
        # is, in every capture seen, zero-padding that happens to precede the real
        # queue rather than a real queue that starts with Conjuration -- reject it
        # so the scan does not report "Conjuration, <real queue>" as one run.
        if run and (run[0] != 0 or len(run) == 1) \
                and j < limit and struct.unpack_from("<H", data, j)[0] == _QUEUE_TERMINATOR:
            if best is None or len(run) > len(best[1]):
                best = (j, run)
        i += 1
    if best is None:
        raise NoQueueFound("no school-id run terminated by 0xFFFF was found")
    return best


def append_research_priority(data: bytes, school_id: int) -> bytes:
    """Add `school_id` to the BOTTOM of the research queue (lowest priority).

    Byte-for-byte what the client writes when a school is clicked on F5 with an
    existing queue already present: the new id is inserted immediately before the
    terminator, which itself shifts forward by 2 bytes -- proven by a capture-pair
    (documents/nation-orders.md): queue `[5, 2]` -> `[5, 2, 6]` after clicking
    "Blood Magic", with the terminator moving from offset 6121 to 6123 in that file
    and NOTHING else in the file changing except the trailing seal and the known
    per-launch header nonce. Does not reorder existing entries -- moving an existing
    school to the TOP of the queue (true "set as priority") was not captured; see
    documents/nation-orders.md.
    """
    if school_id not in SCHOOL_NAMES:
        raise ValueError(f"school_id must be one of {sorted(SCHOOL_NAMES)}, got {school_id}")
    terminator_offset, existing = read_research_queue(data)
    return _append_at(data, terminator_offset, existing, school_id)


def append_research_priority_at(data: bytes, offset: int, school_id: int) -> bytes:
    """`append_research_priority` for a queue whose start is already known
    (`research_queue_offset`) -- the anchored path, which works on an EMPTY queue."""
    if school_id not in SCHOOL_NAMES:
        raise ValueError(f"school_id must be one of {sorted(SCHOOL_NAMES)}, got {school_id}")
    terminator_offset, existing = read_queue_at(data, offset)
    return _append_at(data, terminator_offset, existing, school_id)


def _append_at(data: bytes, terminator_offset: int, existing: list[int], school_id: int) -> bytes:
    if school_id in existing:
        raise ValueError(f"school {school_id} ({SCHOOL_NAMES[school_id]}) is already queued")
    # The queue is a FIXED-size region: active ids, a 0xFFFF sentinel, then 0x0000
    # padding. Adding an id OVERWRITES the sentinel slot with the id and advances the
    # sentinel into the next (padding) slot -- the file does NOT grow. An earlier
    # insert-and-shift here grew the file by 2 and shifted the whole ~25 KB tail,
    # which the engine could not parse and HUNG on at host time (a real defect this
    # was never caught on before, because the only prior "verification" was that same
    # hang, mis-read as slow emulation). Overwriting keeps every downstream offset
    # intact and hosts cleanly.
    if struct.unpack_from("<H", data, terminator_offset + 2)[0] != 0:
        raise ValueError(
            "research queue is full or unpadded: the slot after the sentinel is not "
            "0x0000, so advancing the sentinel would overwrite real data")
    out = bytearray(data)
    struct.pack_into("<H", out, terminator_offset, school_id)
    struct.pack_into("<H", out, terminator_offset + 2, _QUEUE_TERMINATOR)
    return bytes(out)


def _find_gold_list_terminator(data: bytes) -> int:
    """Offset of the SECOND 0xFFFFFFFF word in the fixed `FF*8` run before the
    file's footer -- the boundary `append_gold_message` inserts before.

    Measured: an untouched, held `.2h` ends `... FF FF FF FF FF FF FF FF <footer>`.
    The first `FFFFFFFF` is present, unchanged, in every capture (gold sent or not)
    and is NOT part of this list; the second is the actual "no messages queued"
    terminator, and it is what a queued "Send gold" record gets inserted in front
    of. Anchored off `pretender_design.FOOTER`'s sibling constant for ordinary
    (non-pretender) `.2h` files: the fixed run `00 02 31 00 00` immediately follows
    the last `FFFFFFFF`, then the 2-byte seal.
    """
    footer = b"\x00\x02\x31\x00\x00"
    footer_offset = data.rfind(footer)
    if footer_offset < 0:
        raise NoGoldListFound("footer `00 02 31 00 00` not found near end of file")
    probe = footer_offset - 4
    if data[probe:footer_offset] != b"\xff\xff\xff\xff":
        raise NoGoldListFound(
            f"expected 0xFFFFFFFF immediately before the footer at {footer_offset:#x}; "
            "this file's tail does not match the measured shape"
        )
    return probe


def read_gold_messages(data: bytes) -> list[GoldMessage]:
    """Gold-send orders queued for this turn (usually 0 or 1 on a single-order capture).

    Walks backward from the list terminator (see `_find_gold_list_terminator`)
    reading 12-byte records for as long as each one's `+6` byte matches the measured
    "send gold" type code and its `+11` byte matches the measured constant tail --
    both are cheap, real checks (not a length guess) that stop the walk at the first
    record that does not look like a gold message, which is exactly where a mixed
    list of gold/gems/item messages would need per-type decoding this module does
    not have (see the module doc).
    """
    terminator = _find_gold_list_terminator(data)
    messages: list[GoldMessage] = []
    cursor = terminator
    while cursor - _GOLD_RECORD_LEN >= 0:
        start = cursor - _GOLD_RECORD_LEN
        record = data[start:cursor]
        if record[:4] != b"\x00\x00\x00\x00":
            break
        if record[_GOLD_TYPE_OFF] != _GOLD_TYPE_SEND_GOLD:
            break
        if record[_GOLD_RECORD_LEN - 1] != _GOLD_TAIL_CONST:
            break
        recipient = record[_GOLD_RECIPIENT_OFF]
        amount = struct.unpack_from("<H", record, _GOLD_AMOUNT_OFF)[0]
        messages.append(GoldMessage(recipient_nation=recipient, amount=amount))
        cursor = start
    messages.reverse()
    return messages


def append_gold_message(data: bytes, recipient_nation: int, amount: int) -> bytes:
    """Queue "Send gold" to `recipient_nation` for `amount`, appended to the list.

    Byte-for-byte what the client writes: proven twice, once at 222 gold and once at
    999 (crossing the single-byte boundary, so the amount field's width and byte
    order are both exercised) -- documents/nation-orders.md has both diffs. Both
    captures used Ulm (nation 60) as the recipient; `recipient_nation` is written as
    a single byte, so a nation id above 255 would silently alias -- not a case this
    campaign could reach (Dominions nation ids run well under 200) but flagged
    rather than left implicit.
    """
    if not 0 <= recipient_nation <= 255:
        raise ValueError(f"recipient_nation {recipient_nation} does not fit one byte")
    if not 0 <= amount <= 0xFFFF:
        raise ValueError(f"amount {amount} does not fit a uint16")
    terminator = _find_gold_list_terminator(data)
    record = bytearray(_GOLD_RECORD_LEN)
    record[_GOLD_RECIPIENT_OFF] = recipient_nation
    record[_GOLD_TYPE_OFF] = _GOLD_TYPE_SEND_GOLD
    struct.pack_into("<H", record, _GOLD_AMOUNT_OFF, amount)
    record[_GOLD_RECORD_LEN - 1] = _GOLD_TAIL_CONST
    out = bytearray(data)
    out[terminator:terminator] = bytes(record)
    return bytes(out)


def _report(path: Path) -> None:
    data = path.read_bytes()
    print(f"{path.name}:")
    try:
        _, queue = read_research_queue(data)
        names = [f"{SCHOOL_NAMES[s]}({s})" for s in queue]
        print(f"    research queue: {names or '(empty)'}")
    except NoQueueFound as error:
        print(f"    research queue: {error}")
    try:
        for message in read_gold_messages(data):
            print(f"    send gold: {message.amount} -> nation {message.recipient_nation}")
    except NoGoldListFound as error:
        print(f"    gold messages: {error}")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(f"usage: {argv[0]} <file.2h> [...]", file=sys.stderr)
        return 2
    for arg in argv[1:]:
        _report(Path(arg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
