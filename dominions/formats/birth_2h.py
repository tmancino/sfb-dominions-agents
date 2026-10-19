"""Build a game's FIRST orders file from its turn file alone -- no client, no screen.

Plain English. `reconstruct_2h` writes every later turn headlessly, but it needed one orders
file written by the real graphical client for THIS game as its template, so every game began
with a minute of clicking through a windowed client in a container. That was the only sighted
step left in a training run, and one of its three failure modes.

It turns out nothing in that first file is unknowable. Measured 2026-09-03 against three
matched pairs (a `.trn` and the client's own `.2h` for the same turn of the same game):

| part | where it comes from |
|---|---|
| header, up to the stardate | the `.trn`'s own bytes, with the file-kind byte at 18 cleared |
| stardate | the `.trn`, after the constant signature `4f780c9f2bd3` |
| the bytes after it | framing `02 31 00 00`, then the uint32 immediately before the nation-name marker in the `.trn` |
| run1, the nation's own record | the `.trn`, from its name marker to the run1 terminator |
| gap | four `0xff` |
| run2, the province section | the `.trn`, two bytes past this nation's record marker, ending where the next nation's record begins (`reconstruct_2h.run2_span`) |
| run3, the unit-block header | the `.trn`, from `A3` to the end of the first `02 01 ff*6` after it |
| unit records | this nation's records in the `.trn` |
| order region | one block per commander, synthesised: name, id, empty squad slots, a hold body |
| trailer | constant: `ff ff ff ff 00 02 31 00 00`, then the seal |

**STATUS: WORKING, and the default.** Four boards host from a file this builds with no client
involved -- a fresh game at turn 2 in three separate games, and a developed game at turn 16.
`agent/lobby.py` uses it unless a caller explicitly asks for the graphical client.

Current native turn-5 evidence (2026-09-09) requires the same commander-number
chain and owned province records as ordinary reconstruction. Earlier first-turn
fixtures masked missing links. `first_orders_file` now preserves native numbers,
squad ownership, equipment, and all nine carried resources. Low-level callers
without native identities retain the legacy first-turn synthesis behavior.
"""
from __future__ import annotations

import struct

from dominions.formats import decode_2h, reconstruct_2h, seal_2h

#: The four framing bytes after the stardate; the nation-record province follows.
AFTER_STARDATE = bytes.fromhex("02310000")
#: The `.trn` carries 1 in this header byte, an orders file carries 0.
FILE_KIND_BYTE = 18
#: A second five-slot array inside the block body, ten bytes at this offset, which reads all
#: 0xFF when nothing occupies it. Leaving it zero is what made the engine abort reading
#: commanders -- the ONLY difference left between a synthesised block and a client-written one
#: (measured 2026-09-03 by diffing block against block on the same board).
BODY_EMPTY_ARRAY = 132
BODY_EMPTY_ARRAY_LEN = 10

#: The last four bytes of a block. THE GOD'S BLOCK MUST CARRY 0xFFFFFFFF -- that is the whole
#: of the last unknown, found by copying fields one at a time into a known-good region and
#: hosting after each (2026-09-03). An ordinary commander's four bytes carry a small number
#: that varies per save (0x2e..0x52 across four games) and the engine does not care: 0x00,
#: 0x01 and 0x30 all host. Leaving the GOD's at zero is what made it abort reading commanders.
BODY_TAIL = 201
BODY_TAIL_LEN = 4

#: run3 ends with this run, in every file measured.
RUN3_END = bytes.fromhex("0201ffffffffffff")
#: The order region opens with this, then a uint32 whose meaning is not known (see above).
REGION_HEAD = bytes.fromhex("ffffffff")
REGION_TRAILER = bytes.fromhex("ffffffff") + bytes.fromhex("00000000")


class BirthFailed(ValueError):
    """The turn file does not carry what a first orders file needs, and nothing is guessed."""


def inventory_body(body: bytes, items: dict[int, int]) -> bytes:
    """Preserve decoded inventory in a new body; this does not create or equip items.

    The body begins after the four-byte commander ID, hence item slot zero is
    body+20 (detail+24). Signed unknown entries are preserved verbatim.
    """
    if len(body) < 112:
        raise ValueError('truncated commander inventory body')
    out = bytearray(body)
    for slot, item in items.items():
        if (type(slot) is not int or not 0 <= slot < 46
                or type(item) is not int or not -32768 <= item <= 32767):
            raise ValueError('invalid decoded commander inventory')
        struct.pack_into('<h', out, 20 + 2 * slot, item)
    return bytes(out)


def resource_body(body: bytes, resources: dict[str, int]) -> bytes:
    """Preserve observed carried resources, without creating a transfer order."""
    from dominions.formats.carried_resources import RESOURCE_OFFSETS

    if len(body) < 170:
        raise ValueError('truncated commander resource body')
    out = bytearray(body)
    for path, count in resources.items():
        if path not in RESOURCE_OFFSETS or type(count) is not int or not 0 <= count <= 255:
            raise ValueError('invalid decoded commander resources')
        out[RESOURCE_OFFSETS[path] - 4] = count
    return bytes(out)


def synthesize(trn: bytes, hp_by_type: dict[int, int], nation: int, nation_name: str,
               names: dict[int, str] | None = None, leader_types: set[int] | None = None,
               pretender_types: set[int] | None = None,
               equipment: dict[int, dict[int, int]] | None = None,
               commander_ids: set[int] | None = None,
               resources: dict[int, dict[str, int]] | None = None,
               numbers: dict[int, int] | None = None,
               native_squads: dict[int, tuple[int, ...]] | None = None) -> bytes:
    """A sealed `.2h` for the turn `trn` represents: every commander holding, no orders."""
    marker = reconstruct_2h.nation_name_marker(nation_name)
    signature = reconstruct_2h._STARDATE_SIGNATURE if hasattr(reconstruct_2h, "_STARDATE_SIGNATURE") \
        else bytes.fromhex("4f780c9f2bd3")
    sig_at = trn.find(signature)
    if sig_at == -1:
        raise BirthFailed("the .trn carries no stardate signature -- cannot build a header")
    header = bytearray(trn[: sig_at + len(signature)])
    header[FILE_KIND_BYTE] = 0
    header += trn[sig_at + len(signature): sig_at + len(signature) + reconstruct_2h.STARDATE_LEN]
    header += AFTER_STARDATE

    try:
        section = reconstruct_2h.section_start(trn, marker) - len(marker)
        run1_end = reconstruct_2h._run1_end_of(trn, marker)
    except ValueError as exc:
        raise BirthFailed(f"the .trn does not carry {nation_name}'s own record: {exc}") from exc
    # This uint32 is the province associated with the nation record, not a
    # constant orders-file kind. Biddyn capital 42 with the old constant 1
    # reproducibly crashes the native host with "rho: bad f" at turn 49.
    if section < 4:
        raise BirthFailed("nation record has no province identifier")
    header += trn[section - 4:section]
    run1 = trn[section:run1_end]
    provinces = b"".join(reconstruct_2h.owned_province_records(
        trn, nation, leading_start=section + len(marker)))

    try:
        r2, l2 = reconstruct_2h.run2_span(trn, nation)
    except ValueError as exc:
        raise BirthFailed(f"cannot size {nation_name}'s province section: {exc}") from exc
    run2 = trn[r2:r2 + l2]

    a3 = trn.find(reconstruct_2h.A3)
    if a3 == -1:
        raise BirthFailed("the .trn carries no unit-block header (A3)")
    end = trn.find(RUN3_END, a3)
    if end == -1:
        raise BirthFailed("the unit-block header does not end with its terminator")
    run3 = trn[a3:end + len(RUN3_END)]

    records = [r for r in decode_2h.unit_records(trn, hp_by_type) if r.nation == nation]
    if not records:
        raise BirthFailed(f"the .trn lists no unit for nation {nation}")
    units = b"".join(trn[r.offset: r.offset + decode_2h.RECORD_STRIDE] for r in records)

    # A COMMANDER is a unit of a leader TYPE. Using "carries no squad id" instead gave a block
    # to every unsquadded recruit and made the region four times the size the client writes.
    if leader_types is None:
        raise BirthFailed("leader_types is required: a commander is a unit of a leader type, "
                          "not merely a unit without a squad")
    # Summoned commanders are not necessarily fort recruits or pretenders.
    # Prefer native commander identities when available; do not promote every
    # unsquadded soldier, nor every soldier sharing a commander's unit type.
    commanders = [r for r in records if (r.instance_id in commander_ids
                   if commander_ids is not None else r.type_id in leader_types)]
    selected_ids = {r.instance_id for r in commanders}
    # EVERY SQUAD OUR UNITS CARRY MUST BE LED. A commander's block names the squads he leads;
    # writing all five slots empty while the units still reference those squads left squads
    # nobody led, and the engine aborted reading commanders ("getting com over cnr 0",
    # measured 2026-09-03). Which commander leads which squad is not in the `.trn`, so the
    # squads of a province go to the commanders standing in it, in order, five apiece -- any
    # consistent assignment of OUR OWN army is legal, and the first turn has one commander per
    # province in the ordinary case.
    squads_in: dict[int, list[int]] = {}
    for record in records:
        if record.squad_id is not None and record.instance_id not in selected_ids:
            squads_in.setdefault(record.province, [])
            if record.squad_id not in squads_in[record.province]:
                squads_in[record.province].append(record.squad_id)
    led: dict[int, list[int]] = {}
    for province, squads in squads_in.items():
        here = [c.instance_id for c in commanders if c.province == province]
        if not here:
            raise BirthFailed(f"province {province} holds squads {squads} and no commander to lead them")
        for index, squad in enumerate(squads):
            owner = here[index // decode_2h.COMMANDER_SQUAD_SLOTS % len(here)]
            led.setdefault(owner, []).append(squad)

    if numbers is not None:
        if any(c.instance_id not in numbers for c in commanders):
            raise BirthFailed('missing native commander chain number')
        if len({numbers[c.instance_id] for c in commanders}) != len(commanders):
            raise BirthFailed('duplicate native commander chain number')
    first = numbers[commanders[0].instance_id] if numbers is not None and commanders else 0
    region = bytearray(REGION_HEAD + struct.pack("<I", first))
    for index, commander in enumerate(commanders):
        iid = commander.instance_id
        name = (names or {}).get(iid)
        if not name:
            raise BirthFailed(f"commander {iid} has no name in the turn file -- a block without one renames it; nothing is guessed")
        body = bytearray(reconstruct_2h.ORDER_BODY)
        mine = (native_squads.get(iid, ()) if native_squads is not None else led.get(iid, []))[: decode_2h.COMMANDER_SQUAD_SLOTS]
        for slot in range(decode_2h.COMMANDER_SQUAD_SLOTS):
            struct.pack_into("<I", body, 4 * slot,
                             mine[slot] if slot < len(mine) else decode_2h.NO_SQUAD)
        body[BODY_EMPTY_ARRAY: BODY_EMPTY_ARRAY + BODY_EMPTY_ARRAY_LEN] = b"\xff" * BODY_EMPTY_ARRAY_LEN
        if commander.type_id in (pretender_types or ()):
            body[BODY_TAIL: BODY_TAIL + BODY_TAIL_LEN] = b"\xff" * BODY_TAIL_LEN
        if numbers is not None:
            following = numbers[commanders[index + 1].instance_id] if index + 1 < len(commanders) else 0xffffffff
            struct.pack_into('<I', body, reconstruct_2h.ORDER_NEXT, following)
        body = inventory_body(body, (equipment or {}).get(iid, {}))
        body = resource_body(body, (resources or {}).get(iid, {}))
        # A block is [name ^ 0x4F][0x4F][iid uint32][205-byte body] -- no length prefix: what
        # looked like one is the name's own first letter ('D' encodes to 0x0b).
        encoded = bytes(b ^ 0x4F for b in name.encode("latin1", errors="replace"))
        region += encoded + b"\x4f" + struct.pack("<I", iid) + bytes(body)
    region += REGION_TRAILER

    out = bytes(header) + run1 + provinces + b"\xff" * reconstruct_2h.GAP + run2 + run3 + units + bytes(region) + b"\x00\x00"
    reconstruct_2h.check_rebuilt(out, set(hp_by_type), nation)
    return seal_2h.seal(out)


def first_orders_file(trn_path, gamedata_db, nation: int, nation_name: str):
    """Convenience: read the `.trn`, return the sealed first `.2h`."""
    from pathlib import Path
    data = Path(trn_path).read_bytes()
    import sqlite3
    hp = decode_2h.hp_by_type_from_db(Path(gamedata_db))
    leaders = decode_2h.leader_types_from_db(Path(gamedata_db))
    con = sqlite3.connect(str(gamedata_db))
    try:
        gods = {int(m) for (m,) in con.execute("SELECT monster_number FROM pretender_types_by_nation")}
    finally:
        con.close()
    # THE NAMES: the engine takes a block's name as the commander's name, so a block written
    # without one RENAMES the commander to its number (the user saw leaders called "218" and
    # "243", 2026-09-05). The turn file carries every commander's name in its detail block.
    from dominions.formats import trn_commanders
    detail = trn_commanders.commander_numbers(data, hp)
    names = {iid: name for iid, (name, _n, _led) in detail.items() if name}
    owned = {r.instance_id for r in decode_2h.unit_records(data, hp) if r.nation == nation}
    native = [c for c in trn_commanders.read_commanders(data, gamedata_db)
              if c.instance_id in owned and c.detail_offset is not None and c.number is not None]
    from dominions.formats.carried_resources import read_detail_resources
    equipment = {c.instance_id: c.items for c in native}
    resources = {c.instance_id: read_detail_resources(data, c.detail_offset, c.instance_id)
                 for c in native}
    return synthesize(data, hp, nation, nation_name, names=names, leader_types=leaders,
                      pretender_types=gods, equipment=equipment,
                      commander_ids={c.instance_id for c in native}, resources=resources,
                      numbers={c.instance_id: c.number for c in native},
                      native_squads={iid: row[2] for iid, row in detail.items()})
