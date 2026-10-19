#!/usr/bin/env python3
"""Army re-grouping orders in the Dominions 6 `.2h`: assign a unit to a squad,
create a new squad, transfer a squad between commanders, and send a unit back to
the garrison.

Plain English. A province's troops that are not yet under any commander sit in its
GARRISON. The client's "Army Setup" screen (hotkey `t` on a selected commander) is
where a player pulls a garrison unit under a commander -- which either joins that
commander to an existing squad or starts a brand-new one -- and where a squad can be
handed from one commander to another. This file is the writer for that screen's
effect on the `.2h`, built on fields `decode_2h.py` already decodes and owns (this
module does not redefine them, only reuses them):

  * a unit's squad membership -- `decode_2h.RECORD_SQUAD_ID` (record offset 28);
    `NO_SQUAD` (`0xFFFFFFFF`) means "not in any squad", which is what a plain
    garrison unit already carries.
  * a commander's five squad-leadership slots -- `decode_2h.COMMANDER_SQUAD_SLOTS`
    uint32s at `iid+4, +8, +12, +16, +20`; each holds a squad id or `NO_SQUAD`.

Both fields were already established by measurement over the static `.2h` corpus
(`documents/2h-format.md`) for the BATTLE-SETUP screen (`decode_2h.write_battle_setup`,
which squad stands where and does what in the coming fight). What that document did
not yet show is what the CLIENT WRITES when a player re-groups the army itself --
moves a unit from the garrison into a squad, or a squad from one commander to
another -- before battle setup even applies. That is what this file adds, proven by
driving the real client (`client/dom6_client.py`) against the developed Pythium
substrate (`~/.dominions6/savedgames/pythium_substrate`, not in git) and reading the
birthed `.2h` back with the SAME `decode_2h` reader, independent of any edit this
file makes.

## What is proven, and how

**Assign a unit to a squad / create a new squad.** These are the SAME client
gesture and therefore, on the evidence gathered, the same write: in Army Setup,
click a garrison unit's icon, then click the target commander's portrait. Captured
on a held-vs-ordered pair from the identical substrate turn (`army_hold` gave no
order; `army_assign` clicked two different garrison Slingers onto the commander
Lucumo, iid 787, who led no squad before):

| | held (`army_hold`) | ordered (`army_assign`) |
|---|---|---|
| unsquadded (garrison + commander) units, type 51 (Slinger) | 16 | 14 |
| commander 787 (Lucumo) squads | none -- absent from `find_commanders` | TWO: `0x001083f8` (1 unit) and `0x00106912` (1 unit) |

Both squads are freshly-minted ids the client chose, one unit each, each in its own
slot of Lucumo's block -- `decode_2h.find_commanders`, run unmodified on the
client's own birthed file, reports exactly this. Two garrison Slingers became two
one-unit squads under a previously squadless commander: that is "assign to a
squad" and "create a new squad" landing as the identical byte-level act -- pick a
fresh squad id, write it into the unit's `RECORD_SQUAD_ID`, and write the same id
into an empty slot of the target commander's block. `assign_to_new_squad` below is
that write, independently reproduced (no client file used, and no client-sealed
file re-used) on a fresh copy of the untouched substrate: `assign_to_new_squad`
put a garrison Slinger (iid 762) under Lucumo with squad id `0xaabbcc01`,
`seal_2h.seal` sealed it, `gym.env.DockerEngine` hosted it, and the resulting
`.trn`, read back with the unmodified `decode_2h`, shows unit 762 carrying squad
id `0xaabbcc01` and Lucumo (iid 787) leading exactly that squad.

**What did NOT reproduce a merge into an EXISTING squad.** Repeating the gesture
against an occupied squad row, and against the squad's own on-screen unit-icon
strip (rather than the commander's portrait), both left the garrison count and the
squad list unchanged -- selecting a second garrison unit and clicking a squad (not
a commander) is not the merge gesture, or this build's Army Setup does not expose
one for a garrison-to-squad merge at all. This campaign did not find the correct
target within its budget; `assign_to_new_squad` therefore only writes a squad's
FIRST unit (which is also its `write_squad_membership` helper's job when handed an
existing squad id -- nothing stops a caller from writing a second unit's
`RECORD_SQUAD_ID` to a squad id that already has a commander slot, but that path is
UNPROVEN against the real client and is not the one exercised above).

**Transfer a squad between commanders.** Not captured against the client within
this campaign's budget (see `documents/army-orders.md` for what was tried and
where it stopped). `transfer_squad` below is written from the already-proven field
layout alone -- move a squad id out of one commander's slot array and into
another's -- and IS proven by a full headless round-trip: an existing squad
(Vulcanus's 8-unit squad `0x0010689f`, present on the untouched substrate) was
moved to Camillus with no client involved, the file was sealed with
`seal_2h.seal` and hosted with `gym.env.DockerEngine`, and the resulting `.trn`,
read with the unmodified `decode_2h.find_commanders`, shows Camillus (iid 2752)
leading `0x0010689f` and Vulcanus (iid 1630) no longer does. That is not the same
evidence tier as a genuine client capture, though: nobody has yet watched the real
client itself perform this re-assignment and diffed the result, so the WRITE is
proven to work but is not proven to be what the client itself would write.

**Garrison / leave unassigned.** This is the DEFAULT, not an order: a unit's
`RECORD_SQUAD_ID` is `NO_SQUAD` unless something puts it in a squad, and the held
capture above shows exactly that for every untouched garrison unit. `to_garrison`
gives the inverse write (send a squadded unit's id back to `NO_SQUAD`) and is
itself headless-verified: pulling one member out of Vulcanus's 8-unit squad,
sealing and hosting with no client involved, produced a `.trn` where that unit's
`squad_id` reads back `None` again. That run took the squad from 8 units to 7, not
to zero, so it does NOT show whether the engine tolerates a commander slot that
still names a squad id no unit carries any more -- `to_garrison` plainly does not
touch the commander's slots either way. A caller that empties a squad down to
zero units should also call `clear_commander_slot` on that squad id rather than
assume either behaviour.

**Split by attribute (afflicted / experienced / slow).** Not reached. The Army
Setup screen was explored for a distinct filter/split control and none was found
and captured as a written state within this campaign's budget -- see
`documents/army-orders.md`.

Determined by measurement over `~/.dominions6/savedgames/pythium_substrate` (not in
git) and the existing `decode_2h` field layout, never from a published spec (none
exists). Research use only.
"""
from __future__ import annotations

import struct

from dominions.formats import decode_2h


class SquadIdCollision(decode_2h.InvalidOrder):
    """The requested squad id is already carried by a unit or a commander slot."""


class NoFreeSquadSlot(decode_2h.InvalidOrder):
    """The target commander already leads `decode_2h.COMMANDER_SQUAD_SLOTS` squads."""


class UnitAlreadySquadded(decode_2h.InvalidOrder):
    """The unit is not a garrison unit -- it already carries a real squad id."""


class SquadNotFound(decode_2h.InvalidOrder):
    """No slot in the given commander's block carries this squad id."""


def _slots(data: bytes, commander_offset: int) -> list[int]:
    """The five squad ids in `commander_offset`'s block, in slot order.

    A slot reading 0x00000000 is EMPTY, not a squad: squad ids are heap-address-like and
    never zero, and a block synthesised for a commander the template had none for used to
    leave zeros there (see reconstruct_2h.build_order_region). Both spellings of "empty"
    normalise to `NO_SQUAD` so a caller sees one thing.
    """
    return [
        value if value else decode_2h.NO_SQUAD
        for value in (struct.unpack_from("<I", data, commander_offset + 4 + 4 * slot)[0]
                      for slot in range(decode_2h.COMMANDER_SQUAD_SLOTS))
    ]


def all_squad_ids(data: bytes, records: list[decode_2h.UnitRecord]) -> set[int]:
    """Every squad id currently carried by any unit record in `data`.

    Use this to pick a fresh id for `assign_to_new_squad` -- the client's own ids
    look like heap addresses (`documents/2h-format.md`), not a small counter, so
    nothing about their shape is safe to assume; only uniqueness is required.
    """
    return {r.squad_id for r in records if r.squad_id is not None}


def assign_to_new_squad(
    data: bytes, unit: decode_2h.UnitRecord, commander_offset: int, squad_id: int,
    records: list[decode_2h.UnitRecord],
) -> bytes:
    """Return `data` with `unit` pulled out of the garrison and into a brand-new
    squad, led by the commander whose block starts at `commander_offset`.

    This is the proven write (see the module docstring): `unit`'s own
    `RECORD_SQUAD_ID` becomes `squad_id`, and `squad_id` is written into the first
    empty (`NO_SQUAD`) slot of the commander's block. Fails loud rather than
    silently producing a squad the engine ignores or a collision that corrupts an
    existing squad:

    - `unit.squad_id` must be `None` (`NO_SQUAD`) -- this writer only proves the
      garrison-to-new-squad path; reassigning a unit that already leads a squad life
      is a different, unproven gesture.
    - `squad_id` must not already appear in `records` (would silently merge into,
      or corrupt, an existing squad -- unproven either way) and must not be
      `decode_2h.NO_SQUAD`.
    - the commander must have a free slot (`decode_2h.COMMANDER_SQUAD_SLOTS` is a
      hard cap of 5, confirmed by the client's own block layout).
    """
    if unit.squad_id is not None:
        raise UnitAlreadySquadded(
            f"unit at offset {unit.offset:#x} already carries squad id "
            f"{unit.squad_id:#010x} -- assign_to_new_squad only proves the "
            "garrison-to-new-squad path")
    if squad_id == decode_2h.NO_SQUAD:
        raise SquadIdCollision("squad id 0xffffffff is NO_SQUAD, not a real squad")
    if squad_id in all_squad_ids(data, records):
        raise SquadIdCollision(
            f"squad id {squad_id:#010x} is already in use -- pick one not in "
            "all_squad_ids(data, records)")
    slots = _slots(data, commander_offset)
    if decode_2h.NO_SQUAD not in slots:
        raise NoFreeSquadSlot(
            f"commander at {commander_offset:#x} already leads "
            f"{decode_2h.COMMANDER_SQUAD_SLOTS} squads: {[hex(s) for s in slots]}")
    slot = slots.index(decode_2h.NO_SQUAD)
    out = bytearray(data)
    struct.pack_into("<I", out, unit.offset + decode_2h.RECORD_SQUAD_ID, squad_id)
    struct.pack_into("<I", out, commander_offset + 4 + 4 * slot, squad_id)
    return bytes(out)


def assign_units_to_new_squad(
    data: bytes, units: list[decode_2h.UnitRecord], commander_offset: int, squad_id: int,
    records: list[decode_2h.UnitRecord],
) -> bytes:
    """`assign_to_new_squad` for SEVERAL garrison units at once: one fresh squad id written
    into every unit's `RECORD_SQUAD_ID` and into one empty slot of the commander's block.

    Engine-proven 2026-09-03 on the harness game hsmoke7 at turn 16 (fixture
    `born_hsmoke/mid_ulm.hsmoke7.turn16.*`): nine unsquadded recruits (War Dogs, a
    Heroine) were written into squad `0x00aa0001` under the Commander of Ulm (iid 856)
    together with a march on province 6; the sealed file hosted, the next `.trn` shows
    the survivors IN province 6 still carrying squad id `0x00aa0001`, and the message
    section reads "Jhira was conquered by Ulm". The same march without the muster left
    those units in the capital. That is the multi-unit squad the single-unit writer's
    docstring called unproven. Every check of `assign_to_new_squad` applies to each unit.
    """
    if not units:
        raise ValueError("assign_units_to_new_squad needs at least one unit")
    out = assign_to_new_squad(data, units[0], commander_offset, squad_id, records)
    buf = bytearray(out)
    for unit in units[1:]:
        if unit.squad_id is not None:
            raise UnitAlreadySquadded(
                f"unit at offset {unit.offset:#x} already carries squad id {unit.squad_id:#010x}")
        struct.pack_into("<I", buf, unit.offset + decode_2h.RECORD_SQUAD_ID, squad_id)
    return bytes(buf)


def join_squad(data: bytes, units: list[decode_2h.UnitRecord], squad_id: int,
               records: list[decode_2h.UnitRecord]) -> bytes:
    """Write garrison `units` into the EXISTING squad `squad_id` (one some unit already
    carries, so a commander slot already names it): each unit's `RECORD_SQUAD_ID` becomes
    `squad_id`; no slot is touched.

    Engine-proven 2026-09-03 on the hsmoke7 turn-16 board: nine garrison recruits written
    into the Commander of Ulm's first squad `0x001195c0` (12 members) marched with it on
    province 6 -- the next `.trn`'s battle roster shows all nine at province 6 carrying
    `0x001195c0` beside the original members. This is the garrison-to-existing-squad merge
    the module docstring could not capture from the client; the bytes are the proof.
    """
    if squad_id == decode_2h.NO_SQUAD or squad_id not in all_squad_ids(data, records):
        raise SquadNotFound(f"squad id {squad_id:#010x} is carried by no unit -- join needs an existing squad")
    buf = bytearray(data)
    for unit in units:
        if unit.squad_id is not None:
            raise UnitAlreadySquadded(
                f"unit at offset {unit.offset:#x} already carries squad id {unit.squad_id:#010x}")
        struct.pack_into("<I", buf, unit.offset + decode_2h.RECORD_SQUAD_ID, squad_id)
    return bytes(buf)


def transfer_squad(
    data: bytes, squad_id: int, from_commander_offset: int, to_commander_offset: int,
) -> bytes:
    """Return `data` with `squad_id` moved out of `from_commander_offset`'s block
    and into a free slot of `to_commander_offset`'s block.

    No unit record changes -- a squad's members carry the squad id, not a
    commander id, so handing the squad to a new leader is entirely a commander
    -block edit (see the module docstring for the evidence tier: engine-accepted
    and read-back-confirmed, not yet client-captured).
    """
    from_slots = _slots(data, from_commander_offset)
    if squad_id not in from_slots:
        raise SquadNotFound(
            f"squad {squad_id:#010x} is not in commander {from_commander_offset:#x}'s "
            f"slots: {[hex(s) for s in from_slots]}")
    to_slots = _slots(data, to_commander_offset)
    if decode_2h.NO_SQUAD not in to_slots:
        raise NoFreeSquadSlot(
            f"commander at {to_commander_offset:#x} already leads "
            f"{decode_2h.COMMANDER_SQUAD_SLOTS} squads: {[hex(s) for s in to_slots]}")
    out = bytearray(data)
    struct.pack_into(
        "<I", out, from_commander_offset + 4 + 4 * from_slots.index(squad_id),
        decode_2h.NO_SQUAD)
    struct.pack_into(
        "<I", out, to_commander_offset + 4 + 4 * to_slots.index(decode_2h.NO_SQUAD),
        squad_id)
    return bytes(out)


def clear_commander_slot(data: bytes, commander_offset: int, squad_id: int) -> bytes:
    """Return `data` with `squad_id` removed from `commander_offset`'s slots.

    For the caller of `to_garrison` who has just emptied a squad down to zero
    units and does not want to leave the owning commander's slot naming a squad id
    that no unit carries any more -- untested against the real engine either way
    (see the module docstring), offered so that choice is explicit rather than
    silent.
    """
    slots = _slots(data, commander_offset)
    if squad_id not in slots:
        raise SquadNotFound(
            f"squad {squad_id:#010x} is not in commander {commander_offset:#x}'s "
            f"slots: {[hex(s) for s in slots]}")
    out = bytearray(data)
    struct.pack_into(
        "<I", out, commander_offset + 4 + 4 * slots.index(squad_id), decode_2h.NO_SQUAD)
    return bytes(out)


def to_garrison(data: bytes, unit: decode_2h.UnitRecord) -> bytes:
    """Return `data` with `unit` sent back to the garrison: its own
    `RECORD_SQUAD_ID` becomes `NO_SQUAD` (`decode_2h.NO_SQUAD`) -- the same value
    every untouched garrison unit already carries (see the module docstring's held
    capture). Does not touch any commander's slots; see `clear_commander_slot`.
    """
    if unit.squad_id is None:
        raise UnitAlreadySquadded(
            f"unit at offset {unit.offset:#x} is already unsquadded (garrison or a "
            "commander) -- nothing to send back")
    out = bytearray(data)
    struct.pack_into(
        "<I", out, unit.offset + decode_2h.RECORD_SQUAD_ID, decode_2h.NO_SQUAD)
    return bytes(out)
