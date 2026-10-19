#!/usr/bin/env python3
"""Province-level orders in the Dominions 6 `.2h`: build a building, recruit a unit,
recruit a commander, and raise province defense.

Plain English. A commander's order (move, research, preach, ...) lives in that
commander's own fixed-size block -- `decode_2h.py` already covers that lane, and
"Construct Building" turns out to belong there too (see `decode_2h.MOVE_ORDERS[19]`
and `documents/province-orders.md`). This file is for the OTHER kind of order: one
attached to the PROVINCE itself, not to any one commander -- the recruitment queue
(units and commanders) and the province-defense purchase. Those live in a separate,
variable-length section near the end of the `.2h`, appended to as orders are given.

STATUS, plainly:
  - build_lab_order() / build_fort_order() / demolish_order()  Added by the order-menu
    sweep (documents/commander-orders-complete.md), which reached the Construct Building
    and Demolish items this file originally could not. The two DEMOLISH orders are the
    first building-class orders in this campaign to be effect-graded HEADLESSLY: the fort
    count in the engine's own score dump falls 1 -> 0 for demolish-fort and recurring gem
    income falls 8 -> 0 for demolish-lab, against a hold control that keeps both (2/2).
  - build_temple_order()   Reuses `decode_2h.write_move_order` (a commander order),
    independently reconstructed from a client capture, resealed with no client
    involved, and ACCEPTED by the engine on every trial -- but `.trn` file size is
    not a usable oracle here (three repeat hosts of the identical order varied by
    tens of thousands of bytes on unrelated combat/event randomness), and the
    province-building interior is undecoded, so the effect is client-observed only
    (the temple appeared next screen, 600g deducted), not yet re-read headlessly.
    See `documents/province-orders.md`.
  - write_recruit()   Recruit unit and recruit commander are now PROVEN FROM SCRATCH,
    headless: two earlier hand-reconstruction attempts (built from a raw byte diff
    between a held and an ordered capture) were REJECTED by the engine (hung on
    `--host`, the documented signature of a malformed order), because a plain diff
    between two SEPARATE client launches is confounded by per-save header noise that
    is not confined to the header. The fix was single-variable capture pairs from the
    SAME client session (hold, then recruit exactly one thing, without restarting the
    client), which cancels that noise instead of being confounded by it. The result:
    `write_recruit(data, province_id, unit_id, quantity=1)` inserts a little-endian
    `BaseU` id at an anchor-located offset and bumps a count byte -- proven headlessly
    for a troop, a commander, and quantity 2, each read back with `decode_2h`, code
    the writer owes nothing to. Full account, including the anchor search and the
    fields that DIDN'T matter (a cost echo the engine never checks): see
    `documents/province-orders.md`, "Recruit, cracked". `province_order_growth`
    remains the honest fallback for the province-defense purchase, which this pass
    did not re-run the same method against; `replay_captured` remains the fallback
    for any order this campaign can capture but not yet author from scratch.

Determined by measurement over `~/.dominions6/savedgames/pythium_substrate`
(not in git), never from a published spec (none exists). Research use only.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

from dominions.formats import decode_2h, seal_2h

#: Byte offset past which a client capture with ONE province order (recruit or
#: defense) re-converges, content-identical, with a HELD twin from the same
#: turn-matched baseline -- modulo the order's own inserted bytes and the trailing
#: 2-byte checksum. Found the same way as every offset in this campaign: a fresh
#: baseline copy, one order given through the client, end turn, diff the birthed
#: `.2h` against an untouched twin. This is NOT the start of a small, bounded
#: "province section" -- everything from here to end-of-file (all remaining
#: commander blocks included) matches between a held and an ordered capture except
#: for the order's own bytes, so this offset only bounds where a per-launch header
#: noise region (present in every `.2h` this campaign has captured) stops mattering
#: to a diff. See `documents/province-orders.md`.
PROVINCE_SECTION_OFFSET = 0x7F3

#: Order codes proven for `decode_2h.MOVE_ORDER_TYPE` that are actually PROVINCE
#: actions routed through a commander's block (Construct Building / Demolish). Kept
#: here, not duplicated in decode_2h, so there is one place that says "these bytes mean
#: a building went up" -- decode_2h.MOVE_ORDERS is the source of truth for the code.
#: The whole family was read off the client's own Construct Building submenu
#: (documents/commander-orders-complete.md): "Build lab" wrote 18, "Build temple" 19,
#: "Build Palisades" 20.
BUILD_ORDERS = {18: "lab", 19: "temple", 20: "fort"}

#: The demolition pair, from the same menu's Construction section. Both are
#: HEADLESS-EFFECT-VERIFIED: hand-written into a never-hosted copy, sealed with our own
#: seal_2h and hosted with no client, "Demolish Fort" drops the fort count in the
#: engine's score dump from 1 to 0, and "Demolish Lab" drops recurring gem income from 8
#: to 0 (both 2/2 against a hold control that keeps 1 and 8).
DEMOLISH_ORDERS = {44: "fort", 45: "lab"}

#: Fortification type written at `decode_2h.MOVE_DEST` by a build-fort order. ONLY
#: palisades (1) has been captured -- it is the one fort the client offered on this
#: substrate. decode_2h.ORDER_ARGUMENT_VALUES holds the same set and is what refuses an
#: unproven value at write time; the earlier `kdv: bad f` crash was this field being fed
#: a province number.
FORT_TYPES = {1: "palisades"}


class UnknownBuildingCode(NotImplementedError):
    """A building type, or a fort type, this file cannot write.

    The three build codes (lab 18, temple 19, fort 20) and the two demolish codes (fort
    44, lab 45) are each proven by a client capture. Anything outside them -- another
    building, or a fort type other than palisades -- would be a guess, and a guess here
    poisons every write downstream, so this fails loud instead.
    """


def build_temple_order(data: bytes, commander: decode_2h.Commander) -> bytes:
    """Set `commander`'s order to "Construct Building -> Build temple".

    `commander` must be a unit that can build a temple: Dominions requires a SACRED
    unit present in the province (a priest, or a nation's blessable pretender/sacred
    troop type) -- an ordinary commander's Construct Building menu greys the option
    out (client-observed on Bernard the Brave, a mundane Captain, vs. Dementius, a
    Battle Deacon, in the same province). This function does not check sacred-ness
    (that is a `BaseU` lookup this module does not own); an unsacred commander's
    order will still be WRITTEN, and the engine is the one that will reject it.
    """
    return decode_2h.write_move_order(data, commander, 19, 0)


def build_lab_order(data: bytes, commander: decode_2h.Commander) -> bytes:
    """Set `commander`'s order to "Construct Building -> Build lab" (600 gold, no argument).

    Captured by driving the client's Construct Building submenu on a mage standing in a
    province whose laboratory had just been demolished, then reading the byte it wrote.
    The next hosted turn put Laboratory back in that province's Buildings & Sites panel
    and re-activated its two magic sites, so the round trip demolish -> rebuild is
    observed, not assumed. The client offers this item only in the CAPITAL or in a
    province that already holds a fort -- elsewhere it is greyed out even with the gold
    in hand, which is why three earlier passes never reached it.
    """
    return decode_2h.write_move_order(data, commander, 18, 0)


def build_fort_order(data: bytes, commander: decode_2h.Commander, fort_type: int = 1) -> bytes:
    """Set `commander`'s order to "Construct Building -> Build Palisades" (a fort).

    The fort TYPE goes in `decode_2h.MOVE_DEST`, the same field a march uses for its
    destination. Only palisades (1) is captured; `decode_2h.write_move_order` refuses any
    other value rather than guessing, because a bad value here is precisely the `kdv:
    bad f` fatal handler error that hangs the host.

    A fort costs 1000 gold and the client REFUSES the order below that ("Not enough
    gold"), so a hand-written build-fort order on a poorer save is rejected by the engine
    too -- that is a precondition of the order, not a defect in this writer.
    """
    if fort_type not in FORT_TYPES:
        raise UnknownBuildingCode(
            f"fort type {fort_type} is not captured -- only {sorted(FORT_TYPES)} "
            f"({', '.join(FORT_TYPES.values())}) has been written by the client"
        )
    return decode_2h.write_move_order(data, commander, 20, fort_type)


def fort_under_construction(data: bytes, province_id: int | None) -> bool:
    """Whether an observed province has the measured Palisades project state.

    Only type 1 is measured. Completed forts and absent/other types do
    not establish a prepaid Palisades project. Call with current .trn state
    when deciding payment, never newly edited orders.
    """
    from dominions.formats import trn_provinces as T

    record = next((r for r in T.read_provinces(data) if r.province_id == province_id), None)
    if record is None or record.has_fort:
        return False
    try:
        construction = _fort_construction_offset(data, province_id)
    except (RecruitQueueNotFound, UnsupportedProvince):
        return False
    return data[construction] == 1


def _fort_construction_offset(data: bytes, province_id: int) -> int:
    """Client-measured byte, 22 bytes beyond variable recruitment ID/cost lists.

    Prefix entries before the ffff delimiter also vary: the original province27
    capture has two, whereas province21 has none. Both client captures and a
    native controlled replay are required before treating new shapes as verified.
    """
    anchor = _locate_recruit_queue(data, province_id)
    nc, nt = read_recruit_queue_depth(data, province_id)
    construction = _recruit_ids_start(data, anchor) + 4 * (nc + nt) + 22
    if construction >= len(data):
        raise RecruitQueueNotFound("truncated fort construction field")
    return construction


def set_fort_construction(data: bytes, province_id: int, fort_type: int = 1) -> bytes:
    """Set the province half of a new Palisades order (client 6.36, native A/B).

    The commander order alone crashes the host. This is construction state,
    not a completed fort: FIELD_FORT_PRESENT remains unchanged.
    """
    from dominions.formats import trn_provinces as T

    if fort_type not in FORT_TYPES:
        raise UnknownBuildingCode(f"uncaptured fort type {fort_type}")
    record = next((r for r in T.read_provinces(data) if r.province_id == province_id), None)
    if record is None or record.has_fort:
        raise ValueError(
            f"new fort requires a known province without a completed fort: {province_id}"
        )
    construction = _fort_construction_offset(data, province_id)
    out = bytearray(data)
    out[construction] = fort_type
    return bytes(out)


def demolish_order(data: bytes, commander: decode_2h.Commander, building: str) -> bytes:
    """Set `commander`'s order to "Demolish Fort" (44) or "Demolish Lab" (45).

    Both are effect-verified headlessly (see DEMOLISH_ORDERS). Demolishing the laboratory
    also takes the province's magic sites out of production, which is why recurring gem
    income falls to zero -- that is the effect an earlier sweep measured but could not
    name.
    """
    codes = {name: code for code, name in DEMOLISH_ORDERS.items()}
    if building not in codes:
        raise UnknownBuildingCode(
            f"{building!r} cannot be demolished by a proven code -- only "
            f"{sorted(codes)} are (documents/commander-orders-complete.md)"
        )
    return decode_2h.write_move_order(data, commander, codes[building], 0)


#: Default Dom6 client building prices (Ulm native temple capture: 600 gold).
#: See documents/province-orders.md; nation-specific discounts remain unmodeled.
BUILDING_GOLD = {"temple": 600, "lab": 600, "fort": 1000}
#: THE TREASURY ECHO. A u32 ten bytes past run1's end boundary (past the 0xffffffff gap): the
#: gold the client thinks is LEFT after this turn's purchases. The client lowers it with every
#: queued recruit, defence point and building (measured 1068 -> 1058 and 3295 -> 3288). The
#: host executes an order without it -- but its cheat check compares it with what it expects,
#: and a file that queues 60 gold of recruits while echoing the whole treasury is announced to
#: every player as "Ulm had an unexplainable increase of wealth (gold 60, gems 0, items 0)
#: this turn. This could be caused by cheating." (reproduced with the scripted client, 2026-
#: 09-05). The harness RECONCILES it (user 2026-09-05): echo = treasury when the turn's file is
#: built, and echo = treasury minus everything the file queues right before the seal.


class TreasuryEchoNotFound(ValueError):
    pass


#: The bytes that precede the echo in every client-born and rebuilt file we hold (eleven
#: files, one hit each): the run1/run2 gap, a constant 60, and a 02 31 tag.
_TREASURY_ECHO_PREFIX = bytes.fromhex("ffffffff3c0000000231")


def treasury_echo_offset(data: bytes, marker: bytes | None = None) -> int:
    """Where the treasury echo sits: located by its own unique prefix, never by an offset
    (run1's end boundary matched an earlier marker on the Inferno board, 2026-09-05)."""
    hits = [
        i
        for i in range(len(data) - len(_TREASURY_ECHO_PREFIX) - 4)
        if data[i : i + len(_TREASURY_ECHO_PREFIX)] == _TREASURY_ECHO_PREFIX
    ]
    if len(hits) != 1:
        raise TreasuryEchoNotFound(
            f"{len(hits)} treasury-echo prefixes in the file (need exactly one) -- not a client-shaped orders file"
        )
    off = hits[0] + len(_TREASURY_ECHO_PREFIX)
    if struct.unpack_from("<I", data, off)[0] > 10_000_000:
        raise TreasuryEchoNotFound(
            f"the value at the treasury echo ({struct.unpack_from('<I', data, off)[0]}) is not a treasury"
        )
    return off


def read_treasury_echo(data: bytes, marker: bytes | None = None) -> int:
    return struct.unpack_from("<I", data, treasury_echo_offset(data, marker))[0]


def _queue_gold(data: bytes, province_id: int | None, marker: bytes | None) -> int:
    """The gold the recruit queue of one province echoes, from its own cost list."""
    anchor = _locate_recruit_queue(data, province_id, marker)
    n = data[anchor + _RECRUIT_COUNT_COMMANDERS] + data[anchor + _RECRUIT_COUNT_TROOPS]
    costs_start = _recruit_ids_start(data, anchor) + 2 * n
    return sum(struct.unpack_from("<H", data, costs_start + 2 * i)[0] for i in range(n))


def queued_gold(
    data: bytes,
    trn: bytes,
    nation_id: int,
    marker: bytes | None = None,
    hp_by_type: dict[int, int] | None = None,
) -> dict[str, int]:
    """{"recruits", "defence", "buildings", "total"}: the gold this orders file commits, read
    from the file itself -- every province's recruit queue by its cost echoes, each defence
    level raised over the turn file's, and each commander ordered to build."""
    from dominions.formats import trn_provinces as T

    owned = [
        r for r in T.read_provinces(trn) if r.owner == nation_id
    ]  # the .2h is not a full province table
    recruits = 0
    seen_queues: set[int] = set()
    for pid in [None] + [r.province_id for r in owned]:
        try:
            anchor = _locate_recruit_queue(data, pid, marker)
            if anchor in seen_queues:
                continue
            seen_queues.add(anchor)
            recruits += _queue_gold(data, pid, marker)
        except (ValueError, LookupError, UnsupportedProvince, RecruitQueueNotFound):
            continue  # no locatable queue there: it commits nothing
    # A carried first commander is already paid in the native turn state.
    # Count each submitted queue once, including the capital's alternate anchor.
    from dominions.formats.decode_2h import NotA2hFile
    from dominions.formats.pending_recruit_credit import verified_credit

    credited_queues = set()
    for province in owned:
        try:
            anchor = _locate_recruit_queue(data, province.province_id, marker)
            if anchor not in seen_queues or anchor in credited_queues:
                continue
            amount = verified_credit(data, trn, province.province_id, nation_id, marker)
        except (ValueError, LookupError, NotA2hFile, UnsupportedProvince):
            continue  # no proven credit; retain the full charge
        credited_queues.add(anchor)
        recruits -= amount
    defence = 0
    # _record_fields normalizes to the recruit anchor, which can shift by a
    # byte. Defence uses the actual string-delimited record fields, exactly
    # as read_provinces and write_defense do. The adjacent 0xff is not 255 PD.
    ordered_provinces = order_province_records(data)
    for r in owned:
        ordered = ordered_provinces.get(r.province_id)
        if ordered is None:
            continue
        level = ordered.defense
        if level > r.defense:
            defence += defense_cost(r.defense, level)
    buildings = 0
    if hp_by_type:
        records = decode_2h.unit_records(data, hp_by_type)
        observed_records = decode_2h.unit_records(trn, hp_by_type)
        continuing_builders = {
            c.instance_id for c in decode_2h.find_commanders(trn, observed_records)
            if decode_2h.read_move_order(trn, c).order == 20
        }
        observed_positions: dict[int, set[int]] = {}
        for unit in observed_records:
            observed_positions.setdefault(unit.instance_id, set()).add(unit.province)
        provinces_by_commander = {
            iid: next(iter(positions))
            for iid, positions in observed_positions.items()
            if len(positions) == 1
        }
        for c in decode_2h.find_commanders(data, records):
            code = decode_2h.read_move_order(data, c).order
            if code in BUILD_ORDERS:
                # Native continuation is free only for an observed active builder.
                # A replacement resuming an idle project pays initiation again.
                # The current
                # turn's province state records an already paid project; the
                # order file alone cannot distinguish a new project from one
                # continuing after begin_turn cleared the commander's orders.
                pid = provinces_by_commander.get(c.instance_id)
                if (
                    code == 20
                    and c.instance_id in continuing_builders
                    and pid in {r.province_id for r in owned}
                    and fort_under_construction(trn, pid)
                ):
                    continue
                buildings += BUILDING_GOLD[BUILD_ORDERS[code]]
    return {
        "recruits": recruits,
        "defence": defence,
        "buildings": buildings,
        "total": recruits + defence + buildings,
    }


def reconcile_treasury(
    data: bytes,
    trn: bytes,
    nation_id: int,
    marker: bytes | None = None,
    *,
    hp_by_type: dict[int, int] | None = None,
    spent: bool = True,
) -> tuple[bytes, dict[str, int]]:
    """Write the treasury echo the client would have written: the turn file's treasury, minus
    what the file queues when `spent` (before the seal); the treasury alone when not (the
    turn's fresh file)."""
    from dominions.formats import trn_nation

    gold = int(trn_nation.read_nation_state(trn, nation_id).gold)
    breakdown = (
        queued_gold(data, trn, nation_id, marker, hp_by_type)
        if spent
        else {"recruits": 0, "defence": 0, "buildings": 0, "total": 0}
    )
    off = treasury_echo_offset(data, marker)
    out = bytearray(data)
    struct.pack_into("<I", out, off, max(0, gold - breakdown["total"]))
    breakdown = {**breakdown, "treasury": gold, "echo": max(0, gold - breakdown["total"])}
    return bytes(out), breakdown


def write_build_order(data: bytes, commander: decode_2h.Commander, building: str) -> bytes:
    """Dispatch to the proven building writer, or fail loud on anything else."""
    if building not in BUILD_ORDERS.values():
        raise UnknownBuildingCode(
            f"{building!r} is not a proven building code -- only "
            f"{sorted(BUILD_ORDERS.values())} are "
            "(documents/province-orders.md, documents/commander-orders-complete.md)"
        )
    if building == "lab":
        return build_lab_order(data, commander)
    if building == "fort":
        return build_fort_order(data, commander)
    return build_temple_order(data, commander)


def province_order_growth(ordered: bytes, held: bytes) -> int:
    """How many bytes a client capture with a province order grew, vs. a HELD twin.

    Both files must be birthed from the SAME turn-matched baseline (same game, same
    turn, one held and one with exactly one province order given) -- `ordered` and
    `held` are otherwise expected to be the same length. This is NOT a section
    reader: `PROVINCE_SECTION_OFFSET` is where content re-converges after the
    header's per-launch noise, not a parsed field boundary, so this file does not
    claim to locate a bounded "province section" -- only to measure growth between
    a matched pair, which is what proved recruit and defense fired at all (10 bytes
    for a 2-item recruit queue, 2 bytes for one defense raise; see
    `documents/province-orders.md`). Raises if the files are not both `.2h`-shaped
    past `PROVINCE_SECTION_OFFSET`.
    """
    for data in (ordered, held):
        if len(data) < PROVINCE_SECTION_OFFSET + 2:
            raise decode_2h.NotA2hFile(
                f"file is {len(data)} bytes, shorter than the noise-convergence "
                f"offset ({PROVINCE_SECTION_OFFSET})"
            )
    return len(ordered) - len(held)


#: The exact byte sequence that anchors the province's recruitment-queue block, found
#: by SINGLE-VARIABLE capture pairs against `~/.dominions6/savedgames/pythium_substrate`
#: (turn 9, capital province 37 -- documented in `documents/province-orders.md`, "Recruit,
#: cracked"): a HELD baseline vs. a capture that recruited exactly ONE known unit (Slinger,
#: BaseU id 50), exactly ONE known commander (Assassin, BaseU id 428), and exactly TWO of
#: the same troop, each diffed against the SAME held file from the SAME client session (so
#: the per-save header noise this campaign had previously been defeated by, see
#: `PROVINCE_SECTION_OFFSET`'s docstring, cancels out instead of confounding the diff).
#: This 3-byte string is not itself the payload -- it is `0xFFFF` preceded by a `0x01`,
#: immediately followed by the recruit-queue's TROOP id array -- but across all four
#: captures made it was the only occurrence in the file immediately followed by a short
#: (1-12 word) run of one repeated value, which is what makes it a safe search anchor
#: rather than a hardcoded offset.
_RECRUIT_ANCHOR = b"\x01\xff\xff"

#: Deltas from the anchor's start, in bytes, to each field this campaign proved by
#: single-variable capture + a HEADLESS re-host (no client involved in the write):
#:   * commander_count: a byte that must be incremented by the number of commanders
#:     recruited, or the engine hangs on `--host` (the documented signature of a
#:     rejected order) -- proven by trying a correct id+cost write with this byte left
#:     untouched, which hung at the full 180s timeout.
#:   * commander_id / troop_id: a little-endian uint16 BaseU id, inserted (not
#:     overwritten) right where the recruit queue's existing entries end. Proven for two
#:     DIFFERENT ids (Slinger 50, Assassin 428) landing at two DIFFERENT offsets with the
#:     BaseU id byte-exact both times.
#:   * commander_cost / troop_cost: a little-endian-looking uint16 whose HIGH byte
#:     matched the recruited unit's gold cost in both captures (7 for Slinger, 80 for
#:     Assassin) -- but proven NOT engine-checked: a write with this field set to a wrong
#:     value (99 instead of 7) still hosted cleanly and the ordered unit still appeared.
#:     Written here for parity with what the client itself writes, not because the engine
#:     needs it; `write_recruit` always writes 0, which this campaign confirmed hosts
#:     identically to a byte-exact value.
#: Multiple units of the same order add copies of `commander_id`/`troop_id` and
#: `commander_cost`/`troop_cost` back-to-back (proven for quantity 2 of the same troop).
_COMMANDER_COUNT_DELTA = -29
_TROOP_COUNT_DELTA = -27
_COMMANDER_ID_DELTA = 3
_COMMANDER_COST_DELTA = 22
_TROOP_ID_DELTA = 23
_TROOP_COST_DELTA = 42


#: Each queue count is a single byte; the engine hung on a wrapped one (2026-09-03).
RECRUIT_QUEUE_MAX = 255


class RecruitQueueFull(ValueError):
    """More units queued than the one-byte count can hold -- the engine hangs on such a file."""


class RecruitQueueNotFound(ValueError):
    """The province recruit-queue anchor (`_RECRUIT_ANCHOR`) was not found, or was
    found in a shape this module has not proven. This is a locator failure, not a
    guess -- see `_locate_recruit_queue`'s docstring for exactly what it checks."""


class UnknownUnitId(ValueError):
    """`unit_id` is not a real `BaseU.id` in the game-data oracle. Writing an unproven
    id would poison the order silently (the engine drops an order it cannot resolve
    rather than erroring), so this refuses at write time instead."""


#: The engine's ceiling on COMMANDERS waiting in one province's recruit queue. Measured
#: 2026-09-05 on a turn-4 Ulm capital holding nine: one more hosts, two more die with
#: "rcq" -- the "mage recruit rcq" host failure open since 2026-09-03 (a third of all games
#: on 2026-09-05 once commander demand rose). Troops are not capped this way (127 hosted).
MAX_COMMANDERS_QUEUED = 10


class UnsupportedProvince(NotImplementedError):
    """Only the ONE recruit queue this module can locate in a `.2h` is supported.

    This campaign never captured a nation with a SECOND fort province (Pythium's
    substrate has exactly one), so there is no proof yet of how the queue for a
    different province is selected inside the file -- it may be a second, differently
    anchored block, or the same block keyed by which province the recruiting
    commander/fort stands in. Guessing which would be exactly the kind of guess this
    campaign refuses to ship (`documents/province-orders.md`, "What we could not
    reach"). `write_recruit` therefore only accepts the province its locator actually
    finds, and fails loud on anything else rather than silently recruiting in the
    wrong place.
    """


#: The recruit queue, decoded 2026-09-03 by a client differential on Ulm (hold vs one
#: Crossbowman recruited, tests/dominions/fixtures/born_hsmoke/mid_ulm.turn2.client.*.2h)
#: and re-read on the Pythium file the old deltas were proven on:
#:
#:   [... province fields ...] 63 | 01 ff ff | id_1 id_2 .. id_n | cost_1 .. cost_n | ...
#:                                  ^ anchor (fields+54)      n = commanders + troops
#:   commander count at anchor-29, troop count at anchor-27; commanders first in both
#:   lists, troops after; every entry a little-endian u16; an EMPTY queue has no entries
#:   at all (the old locator demanded a non-zero id after the anchor and so refused every
#:   file whose queue was empty -- the Ulm files were never nation-specific).
#:
#: The block sits in the province's RECORD (the `0x021A` tag, id, two names, fields --
#: the same layout `trn_provinces` reads), which the `.2h` carries for every fort
#: province of the nation. The capital that is the map's lowest-id province is UNTAGGED:
#: its fields are laid inside the nation header itself (between the nation name and the
#: header's end), so the anchor is found there when no tagged record carries the id.
_RECRUIT_ANCHOR_FIELD = 54
_RECRUIT_COUNT_COMMANDERS = -29
_RECRUIT_COUNT_TROOPS = -27
_RECRUIT_IDS = 3


def _record_fields(data: bytes, province_id: int) -> int | None:
    """Offset of the field region of `province_id`'s tagged record in `data`, or None."""
    import re
    import struct

    from dominions.formats import trn_provinces as T

    for m in re.finditer(re.escape(T.PROVINCE_TAG), data):
        tag = m.start()
        if tag + 6 > len(data) or struct.unpack_from("<I", data, tag + 2)[0] != province_id:
            continue
        _, after = T._read_string(data, tag + 6)
        _, fields = T._read_string(data, after)
        # the `63 01 ff ff` run sits at fields+53 in the Ulm files and fields+54 in the
        # capture file (a one-byte difference in the record's leading bytes); look within
        # a small window and return the offset the ANCHOR itself was found at, minus its field delta
        for k in range(_RECRUIT_ANCHOR_FIELD - 3, _RECRUIT_ANCHOR_FIELD + 4):
            if data[fields + k - 1 : fields + k + 1] == b"\x63\x01" and _valid_recruit_anchor(
                data, fields + k, len(data)
            ):
                return fields + k - _RECRUIT_ANCHOR_FIELD
    return None


def _leading_province_offset(data: bytes) -> int | None:
    """Locate the leading province after the bounded orders-header stardate frame."""
    from dominions.formats import reconstruct_2h as R

    stamp = data.find(R.STAMP_MARKER, 0, 0x60)
    if stamp < 0:
        return None
    frame = stamp + len(R.STAMP_MARKER) + R.STARDATE_LEN
    if data[frame : frame + 4] != bytes.fromhex("02310000"):
        return None
    province = frame + 4
    return province if province + 4 < len(data) else None


def _locate_recruit_queue(
    data: bytes, province_id: int | None = None, marker: bytes | None = None
) -> int:
    """Return the offset of the `01 ff ff` anchor of `province_id`'s recruit queue.

    A tagged record for the province wins. Otherwise the untagged capital's block in the
    nation header: the single `63 01 ff ff` between the nation section's start and the
    header's end (`reconstruct_2h`); more than one, or none, is refused, never guessed."""
    if province_id is not None:
        fields = _record_fields(data, province_id)
        if fields is not None:
            return fields + _RECRUIT_ANCHOR_FIELD
    from dominions.formats import reconstruct_2h as R

    if province_id is not None:
        # The untagged leading province may replace the capital. Match its
        # framed ID before using its queue; never substitute another province.
        # Header lengths vary. Require the name immediately after the framed
        # leading province, never an arbitrary later matching name.
        leading = _leading_province_offset(data)
        if (
            leading is None
            or struct.unpack_from("<I", data, leading)[0] != province_id
        ):
            raise UnsupportedProvince(
                f"province {province_id} has no tagged record or matching leading province in this .2h"
            )
        name_start = leading + 4
        name_end = data.find(b"\x4f", name_start, name_start + 256)
        if name_end <= name_start:
            raise UnsupportedProvince("leading province name is missing or unterminated")
        # The terminator search alone accepts ANY byte run that happens to reach a 0x4f:
        # when the leading record's own name is damaged the scan swallows the bytes after
        # it (ids, later names) and still yields a "marker", so the queue of whatever the
        # section search then lands on is returned as province `province_id`'s. A real
        # record's name is TEXT -- the same printable XOR run every other reader requires
        # (`trn_commanders.printable_native_name`) -- so a run carrying id bytes or other
        # binary is not a name and this file is not one we can locate a queue in.
        from dominions.formats import trn_commanders as TC

        name = bytes(b ^ 0x4F for b in data[name_start:name_end]).decode("latin1")
        if not TC.printable_native_name(name):
            raise UnsupportedProvince(
                f"leading province name is not printable text ({name!r}); "
                f"province {province_id}'s queue cannot be located in this .2h"
            )
        marker = data[name_start:name_end + 1]
    try:
        end = R._run1_end_of(data, marker or R.NATION_NAME)
    except ValueError as e:
        raise RecruitQueueNotFound(
            f"no tagged record for province {province_id} and the nation header cannot be sized: {e}"
        ) from e
    hits = [
        i + 1
        for i in range(R.section_start(data, marker or R.NATION_NAME), end - 4)
        if data[i : i + 2] == b"\x63\x01" and _valid_recruit_anchor(data, i + 1, end)
    ]
    if len(hits) != 1:
        raise RecruitQueueNotFound(
            f"no tagged record for province {province_id}, and the nation header holds {len(hits)} recruit anchors "
            "(the untagged capital's block would be exactly one)"
        )
    return hits[0]


#: Kept for callers that imported it: the province the ORIGINAL locator was proven on.
#: The locator is province-keyed since 2026-09-03 and needs no such constant.
PROVEN_RECRUIT_PROVINCE = 37


def _default_gamedata_db() -> Path:
    """Resolve the gamedata DB at CALL time, not import time. `DOM6_GAMEDATA_DB` wins;
    otherwise the source-tree copy next to this package (present in an editable/dev
    checkout). A packaged wheel does not ship the gitignored gamedata, so a real
    deployment sets the env var -- and a missing DB fails loud below, not with a cryptic
    sqlite error. (The old import-time `Path(__file__)...` default pointed into
    site-packages once the product became an installed package -- PR #1336 regression.)"""
    env = os.environ.get("DOM6_GAMEDATA_DB")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "gamedata" / "gamedata.sqlite3"


def nation_name(db_path: Path, nation_id: int) -> str | None:
    """`nations.name` for `nation_id` from the gamedata oracle, or None."""
    import sqlite3

    con = sqlite3.connect(str(db_path))
    try:
        row = con.execute("SELECT name FROM nations WHERE id = ?", (str(nation_id),)).fetchone()
    finally:
        con.close()
    return None if row is None else str(row[0])


def write_recruit(
    data: bytes,
    province_id: int | None,
    unit_id: int,
    quantity: int = 1,
    *,
    db_path: Path | None = None,
    nation_id: int | None = None,
    allowed: set[int] | None = None,
    allowed_commanders: set[int] | None = None,
) -> bytes:
    """Write a "recruit `quantity` of `unit_id`" province order for `province_id`.

    The queue block is decoded (see `_RECRUIT_ANCHOR_FIELD`): after the `01 ff ff` anchor
    of the province's record come the queued ids (u16 each, commanders first, then
    troops) and then their costs (u16 each, same order); the commander count sits 29
    bytes before the anchor, the troop count 27. Commanders are inserted at the head of
    both lists, troops at the tail; the matching count is bumped. Whether `unit_id` is a
    commander or a troop is read from `fort_leader_types_by_nation` /
    `fort_troop_types_by_nation` in the game-data oracle (`db_path`) -- `BaseU.leader`
    is NOT that flag despite the name.

    Proven 2026-09-03: byte-identical to the client's own file for one Crossbowman on
    Ulm's untagged capital (except the header salt, the gold echo and the seal --
    tests/dominions/fixtures/born_hsmoke), and by headless host on Ulm's untagged
    capital (troop, troop x2, commander), Ulm's tagged capital (capture game) and
    Pythium's capital: the recruited unit appears in the next `.trn` every time.

    Raises `UnknownUnitId` for an id `BaseU` does not know or cannot place, and
    `RecruitQueueNotFound` when the province's block cannot be located.
    """
    import sqlite3
    import struct

    if quantity < 1:
        raise ValueError(f"quantity must be >= 1, got {quantity}")
    if db_path is None:
        db_path = _default_gamedata_db()
    if not Path(db_path).exists():
        raise FileNotFoundError(
            f"gamedata db not found at {db_path} -- set DOM6_GAMEDATA_DB or pass db_path "
            "(the gitignored gamedata.sqlite3 is not shipped in the installed package)"
        )
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT basecost FROM BaseU WHERE id = ?", (str(unit_id),)).fetchone()
        if row is None:
            raise UnknownUnitId(
                f"BaseU id {unit_id} is not in {db_path} -- only a real, known unit "
                "id can be recruited (a guessed id would silently recruit nothing, "
                "or the wrong thing, since the engine drops an order it cannot "
                "resolve rather than erroring)"
            )
        is_leader = conn.execute(
            "SELECT 1 FROM fort_leader_types_by_nation WHERE monster_number = ?", (str(unit_id),)
        ).fetchone()
        is_troop = conn.execute(
            "SELECT 1 FROM fort_troop_types_by_nation WHERE monster_number = ?", (str(unit_id),)
        ).fetchone()
    if unit_id in (allowed_commanders or ()) and not (is_leader or is_troop):
        # the province's own commander type (agent/tactics/poptypes.py): the commander slot
        is_leader, is_troop = True, False
    elif unit_id in (allowed or ()) and not (is_leader or is_troop):
        # a PROVINCE recruit (user 2026-09-05): the province's own people, vouched for by the
        # caller from the .trn's garrison record of that province -- never a lane's guess.
        # The garrison's two visible lines are TROOP lines, so a vouched type is a troop;
        # `BaseU.leader` cannot tell (it reads 50 for Militia and Archer alike), and a count
        # written into the commander slot recruited nothing (measured 2026-09-05).
        is_leader, is_troop = False, True
    if bool(is_leader) == bool(is_troop):
        raise UnknownUnitId(
            f"BaseU id {unit_id} is {'both a fort leader and a fort troop' if is_leader else 'neither a fort leader nor a fort troop'} "
            "in the game-data oracle -- cannot tell which recruit slot it belongs in"
        )
    # The 10000 flag requests auto-pricing; its remainder is NOT the price.
    # Use the same complete calculation that budgets the recruitment action.
    from dominions.agent.tactics.pricing import gold_costs

    cost = gold_costs(db_path)[unit_id]
    is_commander = bool(is_leader)
    marker = None
    if nation_id is not None and db_path is not None:
        name = nation_name(db_path, nation_id)
        if name is None:
            raise RecruitQueueNotFound(
                f"nation {nation_id} is not in the gamedata nations table -- cannot locate its header"
            )
        from dominions.formats import reconstruct_2h as R

        marker = R.nation_name_marker(name)
    anchor = _locate_recruit_queue(data, province_id, marker)
    n_c = data[anchor + _RECRUIT_COUNT_COMMANDERS]
    n_t = data[anchor + _RECRUIT_COUNT_TROOPS]
    # the counts are ONE BYTE each. A live game queued 60 War Dogs a turn on top of a queue
    # the fort drained at ~30 a turn; at 252 pending the next write wrapped the byte and the
    # engine hung on the file (2026-09-03). Refuse loudly instead.
    pending = n_c if is_commander else n_t
    if pending + quantity > RECRUIT_QUEUE_MAX:
        raise RecruitQueueFull(
            f"{pending} {'commanders' if is_commander else 'troops'} already queued; adding {quantity} would pass "
            f"the one-byte cap of {RECRUIT_QUEUE_MAX} -- the fort cannot absorb it, top the queue up instead"
        )
    n = n_c + n_t
    if is_commander and n_c + quantity > MAX_COMMANDERS_QUEUED:
        raise RecruitQueueFull(
            f"province {province_id}: {n_c} commander(s) already queued, {quantity} more would pass the engine's "
            f"ceiling of {MAX_COMMANDERS_QUEUED} (the host dies with 'rcq'); a commander a turn is delivered, wait"
        )
    ids_start = _recruit_ids_start(data, anchor)
    costs_start = ids_start + 2 * n
    out = bytearray(data)
    id_bytes = struct.pack("<H", unit_id) * quantity
    cost_bytes = struct.pack("<H", cost) * quantity
    # costs sit after the ids: insert into the later list first so the earlier offset stays valid
    if is_commander:  # commanders lead both lists
        out[costs_start:costs_start] = cost_bytes
        out[ids_start:ids_start] = id_bytes
        out[anchor + _RECRUIT_COUNT_COMMANDERS] = n_c + quantity
    else:  # troops follow them
        out[costs_start + 2 * n : costs_start + 2 * n] = cost_bytes
        out[ids_start + 2 * n : ids_start + 2 * n] = id_bytes
        out[anchor + _RECRUIT_COUNT_TROOPS] = n_t + quantity
    return bytes(out)


def replay_captured(client_sealed_2h: Path) -> bytes:
    """Read back a `.2h` the CLIENT already sealed with a province order set.

    This is the proof pattern the whole campaign uses for a client-only order (see
    `documents/developed-nation-verbs.md`): the client is the one authoritative
    writer, so a file it produced is valid input to `gym.env.DockerEngine.host` with
    NO further editing -- the seal is untouched, only the game directory around it
    changes (a fresh copy of the matching turn-N baseline). This function does no
    editing; it exists so a caller does not reach for `seal_2h.seal` by habit and
    corrupt a file that was already sealed correctly.
    """
    data = Path(client_sealed_2h).read_bytes()
    if not seal_2h.is_sealed(data):
        raise ValueError(
            f"{client_sealed_2h} is not a validly sealed .2h -- only a client-written "
            "file belongs here, never a hand-edited one (use build_temple_order + "
            "seal_2h.seal for that lane instead)"
        )
    return data


def read_recruit_queue_depth(
    data: bytes, province_id: int | None = None, marker: bytes | None = None
) -> tuple[int, int]:
    """`(commanders, troops)` still pending in the province's recruit queue -- readable from the
    `.trn` as well as the `.2h` (same anchor: hung14 turn-10 `.trn` read 192 troops pending
    while the orders file the agent then wrote read 252). This is how a lane sees what the
    fort has NOT yet produced, so it tops the queue up instead of piling on."""
    anchor = _locate_recruit_queue(data, province_id, marker)
    return data[anchor + _RECRUIT_COUNT_COMMANDERS], data[anchor + _RECRUIT_COUNT_TROOPS]


# -- PROVINCE DEFENCE (user 2026-09-05: "recruiting needs to use province defence intelligently") --
#: FIELD_DEFENSE is the measured editable PD field. The former fields+85 write
#: corrupts variable province payloads (native turn75: value50 became2610 and
#: hosting failed). Restoring that byte alone hosts76 with intended PD10 retained.
MAX_DEFENSE = 100


class DefenseNotRaisable(ValueError):
    pass


def defense_cost(current: int, target: int) -> int:
    """Gold to go from `current` to `target`: each new point costs its own level."""
    return sum(range(int(current) + 1, int(target) + 1)) if target > current else 0


def order_province_records(data: bytes) -> dict:
    """Province records in orders, including the leading untagged capital."""
    from dataclasses import replace

    from dominions.formats import trn_provinces as T

    try:
        records = {r.province_id: r for r in T.read_provinces(data)}
    except T.NotATrnProvinceTable:
        records = {}
    # Decode the framed leading record through the same field reader.
    leading_offset = _leading_province_offset(data)
    if leading_offset is not None:
        pid = struct.unpack_from("<I", data, leading_offset)[0]
        if 1 <= pid <= T.MAX_PLAUSIBLE_PROVINCE:
            try:
                # Frame the decoder-only view so later tagged records cannot
                # cause its preferred framed-table scan to skip the capital.
                framed = bytes.fromhex("ffff0000ff0000") + T.PROVINCE_TAG
                leading = T.read_provinces(framed + data[leading_offset:])[0]
            except (T.NotATrnProvinceTable, IndexError):
                leading = None
            if leading is not None and leading.province_id == pid:
                records[pid] = replace(leading, offset=leading_offset - len(T.PROVINCE_TAG))
    return records


def write_defense(data: bytes, province_id: int, level: int) -> bytes:
    """Raise `province_id`'s defence to `level` in the orders file (a lower level is refused:
    lowering is not this order). The province must have a record in `data` (every owned
    province is represented either by a tagged record or the leading capital record)."""
    from dominions.formats import trn_provinces as T

    if not (0 <= int(level) <= MAX_DEFENSE):
        raise DefenseNotRaisable(f"defence level {level} is outside 0..{MAX_DEFENSE}")
    r = order_province_records(data).get(int(province_id))
    if r is None:
        raise UnsupportedProvince(
            f"province {province_id} has no record in this .2h; its defence cannot be raised here"
        )
    _, after_name1 = T._read_string(data, r.offset + 6)
    _, fields = T._read_string(data, after_name1)
    current = data[fields + T.FIELD_DEFENSE]
    if int(level) <= current:
        raise DefenseNotRaisable(
            f"province {province_id} already has defence {current}; {level} is not a raise"
        )
    out = bytearray(data)
    out[fields + T.FIELD_DEFENSE] = int(level)
    return bytes(out)


def _recruit_ids_start(data, anchor, limit=None):
    """Skip the four-byte entries between 01 and the queue's ffff delimiter."""
    end = min(len(data), limit if limit is not None else len(data))
    pos = anchor + 1
    for _ in range(256):
        if pos + 2 > end:
            break
        if data[pos : pos + 2] == b"\xff\xff":
            return pos + 2
        # Observed entry prefix is a u16 nation identifier.
        if pos + 4 > end or struct.unpack_from("<H", data, pos)[0] > 255:
            break
        pos += 4
    raise RecruitQueueNotFound("unterminated recruitment prefix entries")


def _valid_recruit_anchor(data, anchor, limit):
    try:
        _recruit_ids_start(data, anchor, limit)
        return True
    except RecruitQueueNotFound:
        return False


def trim_recruit_queue(
    data: bytes,
    province_id: int | None,
    *,
    commanders: int,
    troops: int,
    marker: bytes | None = None,
) -> bytes:
    """Keep the first requested entries of each queue, preserving ID/cost pairing.

    This only cancels pending entries; it cannot create recruits or refund gold.
    """
    anchor = _locate_recruit_queue(data, province_id, marker)
    nc, nt = read_recruit_queue_depth(data, province_id, marker)
    if not 0 <= commanders <= nc or not 0 <= troops <= nt:
        raise ValueError("retained queue counts must be between zero and current counts")
    start = _recruit_ids_start(data, anchor)
    n = nc + nt
    end = start + 4 * n
    if end > len(data):
        raise RecruitQueueNotFound("truncated recruitment ID/cost lists")
    keep = list(range(commanders)) + list(range(nc, nc + troops))
    ids = b"".join(data[start + 2 * i : start + 2 * i + 2] for i in keep)
    costs = b"".join(data[start + 2 * n + 2 * i : start + 2 * n + 2 * i + 2] for i in keep)
    out = bytearray(data[:start] + ids + costs + data[end:])
    out[anchor + _RECRUIT_COUNT_COMMANDERS] = commanders
    out[anchor + _RECRUIT_COUNT_TROOPS] = troops
    return bytes(out)


def clear_recruit_queues(
    data: bytes, marker: bytes | None = None, *, provinces: list[int] | None = None
) -> bytes:
    """Clear pending spending in every province carried by this orders file.

    Operates only on the owning player's reconstructed orders, never a full
    world turn file. Other province fields, including building state, survive.
    """
    if provinces is None:
        provinces = [
            pid for pid in order_province_records(data) if _record_fields(data, pid) is not None
        ]
    for pid in [None] + provinces:
        try:
            nc, nt = read_recruit_queue_depth(data, pid, marker)
        except (RecruitQueueNotFound, UnsupportedProvince):
            if pid is None:
                continue
            raise
        if nc or nt:
            data = trim_recruit_queue(data, pid, commanders=0, troops=0, marker=marker)
    return data
