#!/usr/bin/env python3
"""Read the per-commander interior of a Dominions 6 `.trn` file.

Scope: what the client shows for each of the reading nation's commanders on the
Nation Overview (F1) caster panel and the item screens (F7/F8) -- the
commander's personal name, its magic paths, the squads it leads, and a per-unit
counter that grows every turn. This is the commander counterpart to
`trn_provinces` (the province table) and reuses `decode_2h` for the unit array
and the string obfuscation.

Determined by measurement against the static game data (`gamedata.sqlite3`) as
the oracle, not from any published spec (none exists). Research use only. See
documents/trn-interior.md for the full account, including the fields that
resisted proof and why.

PATH COVERAGE UPDATE (2026-09-09). The earlier claim that innate paths were
absent from the save was incorrect. Native fixtures locate absolute stored
F/A/W/E/S/D/N/G/B levels at detail offsets154..162, including a Master Smith's
innate F1/E2. Map overrides replace those levels; Earth Boots leave stored E2
unchanged. See stored_magic_paths.py and the thug-equipment audit for witnesses.
`innate_paths` in this reader remains the BaseU lookup for compatibility. It is
not the stored instance value or an effective casting-level calculation.
Random paths, empowerment and Holy still require dedicated native witnesses.

EQUIPPED MAGIC ITEMS AND THE NATION'S ITEM TREASURY are decoded here (see
documents/trn-interior.md, "Items, Equipment, and Afflictions"). Both were closed
by a real forge/equip round trip on the engine, not by a plausible-looking byte:
two items were forged headlessly and appeared in the treasury array by id; two
items were then handed to two commanders by our own bytes, sealed with
seal_2h.seal, hosted, and read back as the same ids. AFFLICTIONS are still NOT
decoded, and the reason is a substrate one, written up in the same document.
"""
from __future__ import annotations

import sqlite3
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

from dominions.formats import decode_2h

#: The nine Dominions magic paths plus the Holy/priest level, as the columns are
#: named in BaseU. G is a tenth BaseU column that is empty for every commander we
#: measured; it is carried through verbatim rather than named.
PATH_COLUMNS = ("F", "A", "W", "E", "S", "D", "N", "G", "B", "H")

#: A per-unit counter inside the 173-byte record. It is 0 on a freshly recruited
#: commander and grows every turn (see EXPERIENCE_OFFSET note).
EXPERIENCE_OFFSET = 40  # uint16, from the start of the record

#: A commander's DETAIL BLOCK -- the region the client-written `.2h` and the
#: engine-written `.trn` both carry, anchored on the commander's instance id
#: written as a uint32 straight after its name terminator. `decode_2h` already
#: reads this block's order fields (MOVE_DEST at +116, MOVE_ORDER_TYPE at +164);
#: everything below is the part of the same block that carries what the commander
#: leads and what it wears.
#:
#: +4 .. +23  five uint32 LED-SQUAD slots, 0xffffffff when empty (measured: the
#:            High Inquisitor leading two squads fills the first two, an
#:            Inquisitor leading none leaves all five at 0xffffffff).
#: +24 ..     the EQUIPPED-ITEM slot array, uint16 `BaseI.id` per slot, 0 when
#:            empty. See ITEM_SLOT_OFFSET.
ITEM_SLOT_OFFSET = 24
#: How many uint16 item slots the array can hold before it runs into the first
#: field of this block that is already decoded (`decode_2h.MOVE_DEST`, +116). The
#: real end of the array was not measured -- no commander this campaign can reach
#: carries enough items to fill it -- so the bound is taken from the next KNOWN
#: field rather than guessed, and the highest slot ever observed in use is 18.
ITEM_SLOT_COUNT = (decode_2h.MOVE_DEST - ITEM_SLOT_OFFSET) // 2
#: An item slot reads 0 when nothing is in it (NOT 0xffff, which is what the
#: treasury uses -- the two arrays spell "empty" differently).
ITEM_SLOT_EMPTY = 0

#: THE NATION'S MAGIC ITEM TREASURY (the client's F7 screen). It is a flat array
#: of 252 uint16 `BaseI.id` values inside the per-nation record `trn_nation`
#: reads, starting 30 bytes past the record's uint16 nation id. 0xffff is an
#: empty slot; 0 is a slot whose item has been handed to a commander.
#:
#: The record is found by a different tag in each container, which is why the
#: anchor below is a pair and not one literal:
#:   * `.trn` / `ftherlnd` -- the `0x2286` tag `trn_nation` and
#:     `make_human_seat` already use, immediately followed by the uint16 nation id.
#:   * client-written `.2h` -- the same record, prefixed with four 0xff bytes
#:     instead. Unique in every measured `.2h`, and it reads back the right
#:     treasury in all five of them (including two client captures from an
#:     earlier session).
TREASURY_SLOTS = 252
TREASURY_EMPTY = 0xFFFF
TREASURY_TAKEN = 0
#: Bytes from the uint16 nation id to the first treasury slot.
TREASURY_FROM_NATION_ID = 30
_NATION_TAGS = (b"\x86\x22", b"\xff\xff\xff\xff")


class NotATrnCommanderFile(Exception):
    """The bytes are not a `.trn`/`.2h` build we have measured."""


class NoTreasury(Exception):
    """No per-nation record for that nation is present in these bytes."""


class ItemNotInTreasury(Exception):
    """The item asked for is not sitting in the nation's treasury.

    Raised rather than writing the id onto the commander anyway: a hosted probe
    showed the engine SILENTLY DROPS an equip whose item was never taken out of
    the treasury -- the commander's slot came back 0 and the treasury came back
    untouched. Failing here is the difference between an order that did nothing
    and a caller that knows it did nothing.
    """


class ItemSlotOccupied(Exception):
    """That item slot already holds an item."""


@dataclass(frozen=True)
class CommanderRecord:
    """One of the reading nation's commanders, as far as an oracle could confirm.

    CONFIRMED fields:
      * `instance_id`, `type_id` -- from the unit record (decode_2h).
      * `unit_type` -- the type's name from BaseU.
      * `name` -- the commander's PERSONAL name, read from its detail block (the
        variable-length region after the unit array). "" when the block carries
        no personal name or could not be located (a fogged enemy commander).
      * `province` -- the province the commander is in, or None under fog.
      * `led_squads` -- the squad ids this commander leads. Oracle: every id here
        also appears as the `squad_id` of real units in the array, and those
        units sit in the same province as the commander.
      * `innate_paths` -- magic path level per path, LOOKED UP from BaseU by
        type_id (see the module docstring: innate paths are not stored per unit).
        Zero levels are dropped, so a non-caster's dict is empty.
      * `items` -- {slot index: BaseI.id} for the magic items the commander is
        carrying, read from the item-slot array at detail-block +24. Empty slots
        are dropped, so a commander carrying nothing has an empty dict. Oracle:
        two items written into two commanders by our own bytes came back as the
        same ids off the hosted `.trn`, and the client's own three-item capture
        reads back exactly what the client's F7 screen showed.

    CANDIDATE field (grows across turns, no hard oracle -- do not treat as final):
      * `experience` -- the uint16 at record offset +40. It reads 0 on a
        commander recruited this turn and climbs every turn, by an
        activity-dependent amount (over ten turns one commander gained 1, another
        15), with values in the star-rank range. That profile fits combat
        experience; it could instead be a turns-in-service/age counter (the
        roster reader calls +40 a "turn/age counter"). We could not separate the
        two with the files in hand, so it is reported as a candidate.

    NOT decoded (documented in trn-interior.md, deliberately absent here):
      afflictions and per-instance path deviations. No commander in any file on
      this machine carries an affliction or a path that differs from its BaseU
      row, so there is no substrate to confirm a field against -- naming one
      would be the guess this method exists to avoid.
    """
    offset: int
    instance_id: int
    type_id: int
    unit_type: str
    name: str
    province: int | None
    led_squads: tuple[int, ...]
    innate_paths: dict[str, int]
    experience: int
    #: {slot index: BaseI.id}. Slot 0 is the one an equip WRITE is proven for;
    #: the client puts a one-hand weapon in slot 0 and misc items in slots 17
    #: and 18 (see equipped_items).
    items: dict[int, int]
    #: Offset of this commander's detail block (the uint32 instance id), which is
    #: also the base `decode_2h`'s order fields are measured from. None when the
    #: block could not be located (a fogged enemy commander).
    detail_offset: int | None = None
    #: The ENGINE'S commander number: the uint32 written just before the personal name
    #: at the head of the detail block. It is what an orders file must name -- the `.2h`
    #: order region chains its blocks by this number (region head = the first block's,
    #: each block's last four bytes = the next block's, 0xFFFFFFFF ends the chain), and
    #: a block chained under number 0 is handed to whichever nation owns commander 0
    #: ("get2h coms: p60 getting com over cnr 0 p51", measured 2026-09-04: every march the
    #: harness ever wrote was ignored this way). None when the detail block was not found.
    #: Oracle: seven client-written `.2h` files (capture, hb_mov2/3, born_hsmoke x4) chain
    #: exactly the numbers read here from their own `.trn`.
    number: int | None = None


def _unit_table(db_path: Path) -> dict[int, tuple[str, dict[str, int]]]:
    """BaseU id -> (name, {path: level} for the nonzero innate paths).

    A MISSING gamedata database RAISES, naming the path. It does not degrade to {} and it does
    not fabricate a database.

    `sqlite3.connect` creates an empty database for a path that does not exist, so an absent
    gamedata used to become a live connection over an empty file, and the query then failed
    with `no such table: BaseU` -- which reads like a schema problem and sends you looking in
    the wrong place. The empty file it left behind is harmful in its own right: one blocked
    `dvc pull` in a fresh worktree on 2026-09-10, and another is still sitting in the main
    checkout from an earlier occurrence.

    Degrading to {} was considered and REJECTED (2026-09-10): missing static game data is a
    broken install, not a playable state, and an agent that quietly plays on with no unit table
    produces confidently wrong decisions instead of an error anyone can act on. Fail loud.
    Opened read-only so the file-creating behaviour cannot return by accident.
    """
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"gamedata database missing: {path}. It is DVC-tracked -- run "
            f"`dvc pull DIVISIONS/VIDEO-GAMES/DOMINIONS/gamedata/gamedata.sqlite3.dvc`."
        )
    out: dict[int, tuple[str, dict[str, int]]] = {}
    cols = ", ".join(PATH_COLUMNS)
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        try:
            rows = conn.execute(f"SELECT id, name, {cols} FROM BaseU")
        except sqlite3.OperationalError as exc:
            raise RuntimeError(
                f"{path} exists but is not a gamedata database (no BaseU table): {exc}"
            ) from exc
        for row in rows:
            try:
                uid = int(row[0])
            except (TypeError, ValueError):
                continue
            paths: dict[str, int] = {}
            for path, raw in zip(PATH_COLUMNS, row[2:]):
                try:
                    level = int(raw)
                except (TypeError, ValueError):
                    continue
                if level:
                    paths[path] = level
            out[uid] = (row[1], paths)
    return out


def _read_name_backwards(data: bytes, iid_end: int) -> tuple[str, int]:
    """The personal name whose 0x4F terminator sits just before `iid_end`.

    Returns (name, name_start). A commander's detail block stores the name XORed
    with 0x4F (like every string in the file), then its terminator, then the
    uint32 instance id -- so the byte at `iid_end - 1` is the terminator and the
    name is the printable XOR run before it.
    """
    if iid_end <= 0 or data[iid_end - 1] != decode_2h.STRING_XOR:
        return "", iid_end
    start = iid_end - 1  # the terminator
    # Walk back over the name's bytes. A raw 0x00 is the field padding (it XORs to
    # "O"); a raw 0x4F is a terminator. Stopping at either keeps the name from running
    # back into the zero padding that precedes it -- the same boundary
    # decode_2h.candidate_strings approximates with its lstrip("O"). NOT at an
    # unprintable byte: a fast-door pretender's generated name carried bytes outside
    # ASCII, the old printable test stopped on the first one, read an EMPTY name and
    # took four name bytes as the commander number -- the engine segfaulted on the
    # chain (2026-09-04). The number's own high bytes are the zeros that end the walk.
    while (start > 0
           and data[start - 1] not in (0x00, decode_2h.STRING_XOR)):
        start -= 1
    name = bytes(b ^ decode_2h.STRING_XOR for b in data[start:iid_end - 1]).decode("latin1")
    return name, start


#: A commander's detail block lists at most this many led squads (the .2h block has five slots).
LED_SLOTS = 5


def _detail_anchor_index(data: bytes, region_lo: int) -> dict[int, tuple[int, ...]]:
    """Return measured detail anchors for this immutable input only.

    The index narrows the candidates passed to ``_find_detail_block``; that
    function still validates the complete block shape, including the five-slot
    led-squad terminator behavior.  Keeping this as a local value avoids stale
    offsets when a new turn or save is decoded.
    """
    anchors: dict[int, list[int]] = {}
    at = data.find(bytes([decode_2h.STRING_XOR]), region_lo)
    while at != -1 and at + 5 <= len(data):
        anchors.setdefault(struct.unpack_from("<I", data, at + 1)[0], []).append(at + 1)
        at = data.find(bytes([decode_2h.STRING_XOR]), at + 1)
    return {iid: tuple(offsets) for iid, offsets in anchors.items()}


def _find_detail_block(data: bytes, region_lo: int, instance_id: int, squad_ids: set[int],
                       candidates=None) -> tuple[str, tuple[int, ...], int | None, int | None]:
    """Locate `instance_id`'s detail block in the post-array region.

    The block ends with `<name\\0><uint32 instance_id><uint32 led-squad-id ...>`.
    The anchor is the instance id written as a uint32 immediately after a 0x4F
    name terminator -- the same "must be preceded by 0x4F" discipline decode_2h
    uses to reject coincidences. Returns (name, led_squads, block_offset, number);
    the offset and number are None when no block was found. `number` is the uint32
    right before the name -- the engine's commander number (see CommanderRecord).
    """
    for off in (range(region_lo, len(data) - 4) if candidates is None else candidates):
        if struct.unpack_from("<I", data, off)[0] != instance_id:
            continue
        if off == 0 or data[off - 1] != decode_2h.STRING_XOR:
            continue
        led: list[int] = []
        cursor = off + 4
        while cursor + 4 <= len(data):
            value = struct.unpack_from("<I", data, cursor)[0]
            if value not in squad_ids:
                break  # a non-squad trailing value ends the led-squad list
            led.append(value)
            cursor += 4
        # THE BLOCK'S OWN SHAPE is the anchor, not the id alone: the led-squad list closes
        # with 0xFFFFFFFF. A small id (3, 6) occurs as "0x4F then u32" elsewhere in the file
        # first (a battle roster line, measured 2026-09-04 in five failed rebuilds); taking
        # that hit read a garbage number and the rebuild refused the commander.
        # A commander leading all FIVE squads has no closing marker (the slot after the fifth
        # reads 0, measured 2026-09-04 on two batch-8 games); a full list is the shape too.
        full = len(led) >= LED_SLOTS
        if not full and (cursor + 4 > len(data) or struct.unpack_from("<I", data, cursor)[0] != 0xFFFFFFFF):
            continue
        name, name_start = _read_name_backwards(data, off)
        number = struct.unpack_from("<I", data, name_start - 4)[0] if name_start >= 4 else None
        return name, tuple(led), off, number
    return "", (), None, None


def equipped_items(data: bytes, detail_offset: int) -> dict[int, int]:
    """{slot index: BaseI.id} for one commander's detail block at `detail_offset`.

    The slot array is uint16 little-endian from `ITEM_SLOT_OFFSET`; 0 means the
    slot is empty and is dropped.

    A NOTE ON THE SLOT INDEX, because it is measured and not understood. The
    client picks the slot from the item's kind, not from "the next free one": a
    commander handed a Fire Sword (BaseI 1, a one-hand weapon) plus two misc
    trinkets got them in slots 0, 17 and 18. Writing a misc item into slot 1 or 2
    by hand instead made the engine store the NEGATIVE of the id there
    (-317 as 0xfec3), which this reader reports verbatim as a negative number
    rather than pretending it is an ordinary equip -- what a negative slot means
    is not decoded, and inventing a meaning is exactly the guess this module
    refuses to make.
    """
    slots: dict[int, int] = {}
    for index in range(ITEM_SLOT_COUNT):
        at = detail_offset + ITEM_SLOT_OFFSET + 2 * index
        if at + 2 > len(data):
            break
        raw = struct.unpack_from("<h", data, at)[0]  # signed: see the docstring
        if raw != ITEM_SLOT_EMPTY:
            slots[index] = raw
    return slots


def _treasury_offset(data: bytes, nation: int) -> int:
    """File offset of nation `nation`'s first treasury slot.

    Handles both containers: the `0x2286` tag a `.trn`/`ftherlnd` uses, and the
    four-0xff prefix a client-written `.2h` uses. Raises rather than guessing when
    neither anchor resolves, or resolves more than once (an ambiguous anchor is
    not an anchor).
    """
    at = None
    for tag in _NATION_TAGS:
        needle = tag + struct.pack("<H", nation)
        if tag == b"\xff" * 4:
            needle = tag + struct.pack("<I", nation) + b"\x02\x31"
        hits: list[int] = []
        start = 0
        while True:
            found = data.find(needle, start)
            if found < 0:
                break
            hits.append(found + len(tag) + TREASURY_FROM_NATION_ID)
            start = found + 1
        if not hits:
            continue  # not this container's tag; try the next
        if len(hits) > 1:
            raise NoTreasury(
                f"nation-{nation} record anchor {tag!r} is ambiguous ({len(hits)} "
                "hits); refusing to read a treasury off a guess")
        at = hits[0]
        break
    if at is None:
        raise NoTreasury(
            f"no nation-{nation} record in these bytes (looked for both the "
            f".trn/ftherlnd tag and the .2h prefix); not a save we can read")
    if at + 2 * TREASURY_SLOTS > len(data):
        raise NoTreasury(
            f"nation-{nation} record ends before its treasury array "
            f"(need {2 * TREASURY_SLOTS} bytes, have {len(data) - at})")
    return at


def read_treasury(data: bytes, nation: int) -> list[int]:
    """The `BaseI.id`s sitting in one nation's magic item treasury (the F7 screen).

    Works on a `.trn`, on `ftherlnd`, and on a client-written `.2h`. Empty slots
    (0xffff) and slots whose item has already been handed to a commander (0) are
    dropped, so the list is what the F7 grid draws, in the order it draws them.

    Oracle: forging two known items headlessly (BaseI 309 "Ring of Fire" and 317
    "Pendant of Courage") made exactly those two ids appear as the next two
    slots, next to the Fire Sword (1) an earlier client-driven forge had put
    there -- and the client's own F7 screen then drew three items.
    """
    at = _treasury_offset(data, nation)
    slots = struct.unpack_from(f"<{TREASURY_SLOTS}H", data, at)
    return [v for v in slots if v not in (TREASURY_EMPTY, TREASURY_TAKEN)]


def write_equip_item(data: bytes, detail_offset: int, item_id: int, nation: int,
                     gamedata_db: str | Path, slot: int = 0) -> bytes:
    """Hand one treasury item to one commander, byte-for-byte as the client does.

    TWO fields move together, and both are required -- this is measured, not
    stylistic. The item id goes into the commander's slot, AND the treasury slot
    that held it is set to 0. A probe that wrote only the commander's slot hosted
    cleanly and did NOTHING: the engine kept the item in the treasury and left the
    commander empty-handed. So this writes both, and refuses if the item is not in
    the treasury to begin with.

    `slot` is the item-slot index. 0 is the only index a hosted round trip proves
    (a one-hand weapon and a misc trinket both came back as themselves from slot 0
    on two different commanders); higher indices are NOT refused, because the
    client itself uses 17 and 18, but see `equipped_items` for what happened when
    a misc item was pushed into slot 1.

    Returns the edited bytes UNSEALED -- seal with `seal_2h.seal` before hosting,
    exactly like `decode_2h`'s order writers.
    """
    if not 0 <= slot < ITEM_SLOT_COUNT:
        raise ValueError(
            f"item slot {slot} is outside the measured array (0..{ITEM_SLOT_COUNT - 1})")
    with sqlite3.connect(str(Path(gamedata_db))) as conn:
        known = conn.execute("SELECT 1 FROM BaseI WHERE id = ?", (item_id,)).fetchone()
    if known is None:
        raise decode_2h.UnknownItem(
            f"item id {item_id} is not a row in BaseI; refusing to write an id the "
            "game does not have")

    at = _treasury_offset(data, nation)
    slots = list(struct.unpack_from(f"<{TREASURY_SLOTS}H", data, at))
    if item_id not in slots:
        raise ItemNotInTreasury(
            f"item {item_id} is not in nation {nation}'s treasury {read_treasury(data, nation)}; "
            "the engine silently drops an equip whose item was never there")
    held = struct.unpack_from("<h", data, detail_offset + ITEM_SLOT_OFFSET + 2 * slot)[0]
    if held != ITEM_SLOT_EMPTY:
        raise ItemSlotOccupied(
            f"item slot {slot} already holds {held}; refusing to overwrite an equip")

    out = bytearray(data)
    struct.pack_into("<H", out, at + 2 * slots.index(item_id), TREASURY_TAKEN)
    struct.pack_into("<H", out, detail_offset + ITEM_SLOT_OFFSET + 2 * slot, item_id)
    return bytes(out)


def read_commanders(trn_bytes: bytes, gamedata_db: str | Path, *, records=None) -> list[CommanderRecord]:
    """Every commander the reading nation can see in `trn_bytes`.

    `gamedata_db` is a path to gamedata.sqlite3; it is the oracle for unit names
    and innate paths, exactly as the game client uses its own copy. Fails loud on
    a build whose header constants we have not measured, rather than emitting
    fields off an unknown layout.
    """
    header = decode_2h.read_header(trn_bytes)
    if not header.known_build:
        raise NotATrnCommanderFile(
            "header constant words differ from every measured build; refusing to "
            "read commander interiors off a layout we have not verified")

    db_path = Path(gamedata_db)
    units = _unit_table(db_path)
    hp_by_type = decode_2h.hp_by_type_from_db(db_path)

    if records is None:
        records = decode_2h.unit_records(trn_bytes, hp_by_type)
    if not records:
        return []
    squad_ids = {r.squad_id for r in records if r.squad_id is not None}
    region_lo = max(r.offset for r in records) + decode_2h.RECORD_STRIDE
    detail_anchors = _detail_anchor_index(trn_bytes, region_lo)

    framed_details = commander_numbers(
        trn_bytes, hp_by_type, records=records, anchors=detail_anchors)
    commanders: list[CommanderRecord] = []
    for record in records:
        if record.squad_id is not None and record.instance_id not in framed_details:
            continue  # native detail identifies commanders even with a squad field
        unit_type, innate_paths = units.get(record.type_id, (str(record.type_id), {}))
        name, led, detail, number = _find_detail_block(
            trn_bytes, region_lo, record.instance_id, squad_ids,
            candidates=detail_anchors.get(record.instance_id, ()))
        if detail is not None and record.instance_id in framed_details:
            name, number, led = framed_details[record.instance_id]
        experience = struct.unpack_from("<H", trn_bytes, record.offset + EXPERIENCE_OFFSET)[0]
        commanders.append(CommanderRecord(
            offset=record.offset,
            instance_id=record.instance_id,
            type_id=record.type_id,
            unit_type=unit_type,
            name=name,
            province=decode_2h.known_province(record),
            led_squads=led,
            innate_paths=innate_paths,
            experience=experience,
            items={} if detail is None else equipped_items(trn_bytes, detail),
            detail_offset=detail,
            number=number,
        ))
    return commanders


def printable_native_name(name: str) -> bool:
    """Validate a byte-preserving Latin-1 name, including native UTF-8 names.

    Readers/writers transport raw name bytes through Latin-1. Decode UTF-8 only
    for validation so reconstruction retains the exact original byte sequence.
    """
    if not name.strip():
        return False
    if name.isprintable():
        return True
    try:
        return name.encode('latin1').decode('utf-8').isprintable()
    except (UnicodeEncodeError, UnicodeDecodeError):
        return False


def _forward_name(data: bytes, previous_detail: int, detail: int):
    """Read a name framed by adjacent validated 205-byte commander bodies.

    Unlike backward zero scanning, this preserves encoded O characters. Return
    None for gaps, nonprintable names or unsupported chain numbers.
    """
    number_at = previous_detail + 205
    name_at = number_at + 4
    if not 0 <= previous_detail < number_at < name_at < detail <= len(data):
        return None
    encoded = data[name_at:detail - 1]
    if data[detail - 1] != decode_2h.STRING_XOR or decode_2h.STRING_XOR in encoded:
        return None
    number = struct.unpack_from('<I', data, number_at)[0]
    name = bytes(b ^ decode_2h.STRING_XOR for b in encoded).decode('latin1')
    if number >= 0x10000 or not printable_native_name(name):
        return None
    return name, number


def commander_numbers(trn_bytes: bytes, hp_by_type: dict[int, int],
                      records: list | None = None,
                      anchors: dict[int, tuple[int, ...]] | None = None
                      ) -> dict[int, tuple[str, int, tuple[int, ...]]]:
    """{instance_id: (personal name, engine commander number, led squad ids)} for every
    squadless unit whose detail block is found -- what an orders file needs to chain its
    blocks AND to fill each block's squad slots (`reconstruct_2h.build_order_region`): the
    engine keeps squad membership across turns in the unit records, so a rebuilt block with
    empty slots orphans last turn's squads ("rider with master -1", 11 of 24 games on
    2026-09-04). Needs no gamedata beyond the HP anchors, so the
    rebuild works against a stub database; `read_commanders` is the full record. Pass
    `records` (the SEEDED unit records the rebuild itself uses) so the detail search starts
    past the real array -- the unseeded reader's own anchor can land on a stale region."""
    if records is None:
        records = decode_2h.unit_records(trn_bytes, hp_by_type)
    if not records:
        return {}
    squad_ids = {r.squad_id for r in records if r.squad_id is not None}
    region_lo = max(r.offset for r in records) + decode_2h.RECORD_STRIDE
    # A record WITH a squad field can still be a commander: Ulm's Hero (type 378, squad field
    # 0xAA0022, g005 turn 61, 2026-09-05) has a detail block and the client writes it an order
    # block; skipping him left the host one block short (rc -11). So every record is asked, and
    # the engine's detail block is the only test. The anchors ("0x4F then u32") are indexed once.
    if anchors is None:
        anchors = _detail_anchor_index(trn_bytes, region_lo)
    out: dict[int, tuple[str, int, tuple[int, ...]]] = {}
    details = []
    for record in records:
        name, led, detail, number = _find_detail_block(trn_bytes, region_lo, record.instance_id, squad_ids,
                                                       candidates=anchors.get(record.instance_id, ()))
        if detail is not None and number is not None:
            out[record.instance_id] = (name, number, led)
            details.append((detail, record.instance_id))
    details.sort()
    for (previous, _), (detail, iid) in zip(details, details[1:]):
        framed = _forward_name(trn_bytes, previous, detail)
        if framed is not None:
            out[iid] = (*framed, out[iid][2])
    return out


def _report(path: Path, db: Path) -> None:
    data = path.read_bytes()
    print(f"{path.name}:")
    for c in read_commanders(data, db):
        paths = " ".join(f"{p}{lvl}" for p, lvl in c.innate_paths.items()) or "-"
        where = "fogged" if c.province is None else f"prov {c.province}"
        squads = ", ".join(f"{s:#x}" for s in c.led_squads) or "none"
        name = c.name or "(no personal name)"
        items = ", ".join(f"{slot}:{item}" for slot, item in c.items.items()) or "none"
        print(f"    iid={c.instance_id} {c.unit_type!r} {name!r} {where}"
              f" paths[{paths}] xp?={c.experience} leads[{squads}] items[{items}]")


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if not a.startswith("--db=")]
    dbs = [a.removeprefix("--db=") for a in argv[1:] if a.startswith("--db=")]
    if not args or not dbs:
        print(f"usage: {argv[0]} --db=gamedata.sqlite3 <file.trn> [...]", file=sys.stderr)
        return 2
    for arg in args:
        _report(Path(arg), Path(dbs[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
