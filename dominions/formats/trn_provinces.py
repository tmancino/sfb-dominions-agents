#!/usr/bin/env python3
"""Decode the per-province interior data in a Dominions 6 `.trn` file.

Scope: the province table that the client renders on the Nation Overview (F1)
screen -- province id, both province names, and the owning nation. These are the
fields an oracle could CONFIRM (see documents/trn-interior.md for the full
account, including the fields that resisted confirmation and why).

A `.trn` is the fog-limited turn file: it holds only what the reading nation can
see. Numbers in it are plain little-endian (NOT obfuscated); text is stored with
every byte XORed by 0x4F, so a stored string ends at a raw 0x4F byte that reads as
NUL. This matches `decode_2h`, whose obfuscation constant is reused here.

Determined by measurement against the engine's own scoreboard, not from any
published spec (none exists for the `.trn`). Research use only.
"""
from __future__ import annotations

import re
import struct
import sys
from dataclasses import dataclass, replace
from pathlib import Path

#: Every byte of a stored string is XORed with this; 0x4F therefore reads as NUL
#: and terminates the string. Same obfuscation as the `.2h` (see decode_2h).
STRING_XOR = 0x4F

#: Two-byte tag that opens every province record. Constant (0x021A) in every
#: sample; a record is `<u16 tag=0x021A><u32 province_id><name\0><orig_name\0>
#: <fields...>`. A file whose province records do not carry this tag is a build we
#: have not measured, and `read_provinces` refuses it rather than guessing.
PROVINCE_TAG = b"\x1a\x02"

#: Province ids are small and dense (2..N for an N-province map). Anything past this
#: is treated as a stray `0x021A` inside field bytes, not a real record.
MAX_PLAUSIBLE_PROVINCE = 5000

#: Offsets of the confirmed fields, measured from the START OF THE FIELD REGION --
#: i.e. the byte after the SECOND name terminator. Names are variable length, so a
#: field offset is only stable once the two names are consumed; everything below is
#: relative to that point, never to the tag.
FIELD_OWNER = 34   # u8 nation id of the owner, 0 when unowned or hidden by fog
FIELD_GEM_INCOME = 73  # u8, gem income; see the confirmation note below

#: u8, nonzero when a laboratory stands in the province. Confirmed by a
#: controlled A/B on `~/.dominions6/savedgames/pythium_substrate` (Pythium,
#: nation 56, capital province 37): hand-writing "Demolish Lab" (order 45) for
#: one commander, hosting headlessly with every other commander held, and
#: diffing the resulting province-37 record against a HOLD control from the
#: SAME baseline. This is the ONE field that moved -- 1 -> 0 -- and only for
#: this order: it stayed 1 across "Demolish Fort", "Pillage", and a
#: province-defense raise, hosted the same way. Cross-checked against the
#: engine's own scoreboard: the same host's recurring gem income (read via
#: `trn_nation`) fell 8 -> 0, matching `documents/commander-orders-complete.md`'s
#: earlier finding that a demolished lab takes the province's magic sites out of
#: production. Every non-capital province in the same file reads 0 here, which
#: matches the Forts/labs being at the capital only. See documents/trn-interior.md.
FIELD_LAB_PRESENT = 41

#: u8, nonzero when a fort stands in the province (observed value 13 with a fort,
#: 0 without -- the field is not claimed to be a clean boolean, only "present" vs
#: "absent"). Confirmed the same way as FIELD_LAB_PRESENT: "Demolish Fort" (order
#: 44) is the only order, among the four tested, that moves this field --
#: 13 -> 0 -- while "Demolish Lab", "Pillage", and a defense raise leave it at 13.
#: Cross-checked against the engine's own Forts scoreboard cell: the same host's
#: Forts count fell 1 -> 0. Every non-capital province reads 0 here, matching
#: Forts == 1 for the whole nation. This closes the gap
#: `documents/trn-interior.md` originally recorded ("Fort presence could not be
#: isolated" -- a single fort, always at the capital, could not be told apart
#: from any other capital-only field without a controlled change; demolishing it
#: is that controlled change).
FIELD_FORT_PRESENT = 43

#: u8, the province's defense level (the number the "+"/"-" buttons on the F2
#: province screen raise and lower). Confirmed by an EXACT value match, not just
#: direction: `documents/province-orders.md` recorded a client capture that
#: raised the capital's Defence Value from 25 to 30 (five clicks, 140 gold, levels
#: 26-30 summed per the manual's cost formula). Replaying that SAME client-sealed
#: capture headlessly (`province_orders.replay_captured`) and diffing the
#: resulting province-37 record against a HOLD control from the same baseline:
#: this field, and only this field (plus a duplicate copy -- see the module note
#: below), reads 25 in the hold and 30 in the replay. A duplicate of this value
#: also appears at field offset +85 in every capture measured, the same
#: multiple-copy pattern already documented for FIELD_OWNER. Measured range is
#: 0-30 (a u8); whether a defense level above 255 stores differently is
#: unconfirmed -- no capture reached one.
FIELD_DEFENSE = 44

#: u32, the province's TERRAIN mask exactly as the `.map` file's `#terrain` line states it.
#: Oracle: the stock `inferno.map` (29 provinces with a `#terrain` line) against a game built
#: on it -- 29 of 29 equal, every bit (2026-09-03, tests/dominions/fixtures/probe_inferno).
FIELD_TERRAIN = 90

#: Six `i8` scales at +45..+50 in the order order, productivity, heat, growth, luck, magic,
#: stored with the SIGN REVERSED relative to the pretender designer (+ = turmoil, sloth,
#: cold, death, misfortune, drain). Oracle: the seat's capital on turn 2 against the god
#: file's designed scales (-1, +3, -2, +2, -1, 0 designed; +1, -3, +2, -2, +1, 0 stored).
#: One specimen so far; a second nation's capital is the next check.
FIELD_SCALES = 45
SCALE_AXES = ("order", "productivity", "heat", "growth", "luck", "magic")

#: `u16` VISIBLE MAGIC SITE slots at +0, +2, +4, +6 (0 = empty). What the player has been
#: shown: thrones from turn 1 (a throne is a site whose gamedata `rarity` is 11, 12 or 13 =
#: level 1, 2, 3), the capital's own sites, and later what searching reveals. Oracle: three
#: builds on inferno, six thrones each in slot 0 of six provinces, the capital's two sites
#: (Keep of Ulm 7, Forges of Ulm 8) in slots 0 and 1. Four slots are the most seen filled.
FIELD_SITES = 0
SITE_SLOTS = 4
THRONE_RARITY = {11: 1, 12: 2, 13: 3}

#: A province a nation cannot see stores 0 here; its own provinces store its nation
#: id, and a scouted enemy province stores that enemy's id. Confirmed by the
#: scoreboard: count(owner == our nation) == the nation's Provinces score, on two
#: independent turns, and turn 17 additionally shows a scouted Marignon province
#: reading owner == 61. See documents/trn-interior.md.
OWNER_NONE = 0


class NotATrnProvinceTable(Exception):
    """The bytes do not carry a province table we know how to read."""


@dataclass(frozen=True)
class ProvinceRecord:
    """One province as the reading nation sees it this turn.

    Only oracle-confirmed fields are exposed. `owner` is 0 (OWNER_NONE) for a
    province the reader neither owns nor has scouted -- fog, not "nobody owns it".
    `original_name` is the map's own name for the province; `name` is what its
    current owner has renamed it to (they differ only when the owner renamed it,
    e.g. the Ulm capital: name "Ulm", original "Troban").
    """
    offset: int          # of the record's PROVINCE_TAG
    province_id: int
    name: str            # current display name, "" if the reader cannot see it
    original_name: str   # the map's base name, "" if the reader cannot see it
    owner: int           # nation id, or OWNER_NONE
    #: Gem income the province contributes. Confirmed only by SUM (see the module
    #: doc): sum over owned provinces == the Gem Income score, on two turns. A
    #: per-province gem oracle does not exist, so treat this as sum-validated, not
    #: as strong as `owner`.
    gem_income: int
    #: Whether a laboratory stands in this province. Confirmed by a controlled
    #: demolish-lab A/B against a hold control, cross-checked against the
    #: recurring gem-income scoreboard cell (8 -> 0). See FIELD_LAB_PRESENT.
    has_lab: bool
    #: Whether a fort stands in this province. Confirmed by a controlled
    #: demolish-fort A/B against a hold control, cross-checked against the Forts
    #: scoreboard cell (1 -> 0). See FIELD_FORT_PRESENT.
    has_fort: bool
    #: The province's defense level. Confirmed by an exact value match (25 -> 30)
    #: replaying a client capture of a known five-level defense raise. See
    #: FIELD_DEFENSE.
    defense: int
    terrain: int = 0                          # FIELD_TERRAIN
    scales: tuple[int, ...] = (0,) * 6        # FIELD_SCALES, designer sign (stored value negated)
    sites: tuple[int, ...] = ()               # FIELD_SITES, nonzero site ids in slot order


def _read_string(data: bytes, pos: int) -> tuple[str, int]:
    """One XOR-obfuscated string starting at `pos`; return it and the index PAST
    its 0x4F terminator. An empty string (immediate terminator) reads as ""."""
    end = pos
    while end < len(data) and data[end] != STRING_XOR:
        end += 1
    text = bytes(b ^ STRING_XOR for b in data[pos:end]).decode("latin1")
    return text, end + 1


def _record_ids_are_clean(ids: list[int]) -> bool:
    """Real province ids are unique and strictly increasing in file order. A stray
    `0x021A` inside field bytes would break that, so this is the build check --
    the analogue of decode_2h's HEADER_CONST."""
    return bool(ids) and all(b > a for a, b in zip(ids, ids[1:]))


def read_provinces(data: bytes) -> list[ProvinceRecord]:
    """Every province record in a `.trn`, in file order.

    Raises `NotATrnProvinceTable` if the FIRST province tag does not open a
    strictly increasing id sequence -- i.e. the file is not a `.trn` we have
    measured, or is a build whose province layout differs. Fails loud rather than
    returning a half-parsed table.

    Framed tables require each subsequent tag to follow a record terminator
    and its two-byte trailer. Interior tag-shaped bytes are ignored, and the
    framed sentinel closes the scan. Legacy unframed inputs retain the monotonic
    scan; a bare matching tag is insufficient once framing has been established.
    """
    records: list[ProvinceRecord] = []
    last_id = 0
    framed = False
    matches = list(re.finditer(re.escape(PROVINCE_TAG), data))
    # Native headers can contain tag-shaped bytes before the framed table.
    # Prefer a measured record boundary over a bare byte match.
    framed_start = next((m.start() for m in matches
                         if m.start() >= 7
                         and data[m.start()-7:m.start()-2] == b"\xff\xff\x00\x00\xff"
                         and m.start() + 6 <= len(data)
                         and 1 <= struct.unpack_from("<I", data, m.start()+2)[0]
                         <= MAX_PLAUSIBLE_PROVINCE), None)
    for match in matches:
        if framed_start is not None and match.start() < framed_start:
            continue
        tag = match.start()
        if tag + 6 > len(data):
            break
        boundary = tag >= 7 and data[tag - 7:tag - 2] == b"\xff\xff\x00\x00\xff"
        if framed and not boundary:
            continue  # tag-shaped bytes inside a variable-length record
        province_id = struct.unpack_from("<I", data, tag + 2)[0]
        if framed and province_id == 0xFFFFFFFF:
            break
        if not 1 <= province_id <= MAX_PLAUSIBLE_PROVINCE:
            continue  # the terminator tag (id 0xFFFFFFFF) closes the table
        if province_id <= last_id:
            break  # past the table: either the terminator or trailing noise
        if not records:
            framed = boundary
        last_id = province_id
        name, after_name = _read_string(data, tag + 6)
        original_name, fields = _read_string(data, after_name)
        owner = data[fields + FIELD_OWNER] if fields + FIELD_OWNER < len(data) else OWNER_NONE
        gem = data[fields + FIELD_GEM_INCOME] if fields + FIELD_GEM_INCOME < len(data) else 0
        has_lab = bool(data[fields + FIELD_LAB_PRESENT]) if fields + FIELD_LAB_PRESENT < len(data) else False
        has_fort = bool(data[fields + FIELD_FORT_PRESENT]) if fields + FIELD_FORT_PRESENT < len(data) else False
        defense = data[fields + FIELD_DEFENSE] if fields + FIELD_DEFENSE < len(data) else 0
        terrain = struct.unpack_from("<I", data, fields + FIELD_TERRAIN)[0] if fields + FIELD_TERRAIN + 4 <= len(data) else 0
        scales = tuple(-struct.unpack_from("<b", data, fields + FIELD_SCALES + i)[0] for i in range(6)) \
            if fields + FIELD_SCALES + 6 <= len(data) else (0,) * 6
        sites = tuple(v for v in (struct.unpack_from("<H", data, fields + FIELD_SITES + 2 * i)[0] for i in range(SITE_SLOTS)) if v) \
            if fields + FIELD_SITES + 2 * SITE_SLOTS <= len(data) else ()
        records.append(ProvinceRecord(
            offset=tag,
            province_id=province_id,
            name=name,
            original_name=original_name,
            owner=owner,
            gem_income=gem,
            has_lab=has_lab,
            has_fort=has_fort,
            defense=defense,
            terrain=terrain,
            scales=scales,
            sites=sites,
        ))
    if not _record_ids_are_clean([r.province_id for r in records]):
        raise NotATrnProvinceTable(
            "province tags did not yield a clean increasing id sequence; "
            "this is not a measured .trn build")
    if records and records[0].province_id == 2:
        leading = _first_province(data, records[0].offset)
        if leading is not None:
            records.insert(0, leading)
    return records


#: Offset, from the field region, of the province's map layout: `u16 x`, `u16 y`, then
#: the neighbouring province ids as `u16`s closed by a 0. Measured on the 99-province
#: `capture` substrate (2026-09-03): the offset is 98 for 96 of 99 records and the list
#: is self-consistent -- 536 directed edges, 532 mirrored, degrees 3-8, coordinates
#: inside the map image -- which is the oracle available, since a generated map's
#: `.map` file is not kept on disk. The four unmirrored edges are returned as read.
FIELD_LAYOUT = 98


@dataclass(frozen=True)
class ProvinceLayout:
    province_id: int
    x: int
    y: int
    neighbours: tuple[int, ...]


#: Recruits queued in the province (u16): every queued recruit adds four bytes (its id and
#: its cost echo) BEFORE the layout, so the layout moves (Khaz Hador, twelve queued, read
#: [10, 10] -- its queue's cost echoes -- as neighbours, 2026-09-05).
FIELD_QUEUED = 28
#: Records of some never-visited provinces carry four more bytes before the layout; the
#: reader tries these shifts and keeps the first plausible list, then a symmetry pass.
_LAYOUT_SHIFTS = (0, 4, 8, 12, 16)


def _map_layout(data, base, end, expected, map_size=None):
    """Unique exact map-list witness within the record, never a guessed offset."""
    matches = []
    for shift in range(0, 130, 2):
        pos = base + shift
        size = 4 + 2 * (len(expected) + 1)
        if pos + size > min(end, len(data)):
            break
        x, y = struct.unpack_from('<HH', data, pos)
        if map_size is not None and not (0 <= x < map_size[0] and 0 <= y < map_size[1]):
            continue
        values = struct.unpack_from('<' + str(len(expected) + 1) + 'H', data, pos + 4)
        if values[-1] == 0 and len(set(values[:-1])) == len(expected) and set(values[:-1]) == set(expected):
            matches.append((x, y, list(values[:-1])))
    if len(matches) > 1:
        raise ValueError('ambiguous map-corroborated province layout')
    return matches[0] if matches else None


def read_layout(data: bytes, records: list[ProvinceRecord] | None = None, *, map_neighbours=None,
                map_size=None) -> dict[int, ProvinceLayout]:
    """Map position and neighbour list per province id (see FIELD_LAYOUT). The layout sits
    past the recruit queue (four bytes per queued recruit, FIELD_QUEUED) and, on a few
    records, four bytes further; the first shift yielding a plausible id list wins, and a
    symmetry pass drops a neighbour that does not list us back (unless its own list is
    empty -- an unseen province). Verified 2026-09-05 against the board's own .map files:
    34 of 35 provinces on h002 (the last has no layout in the player's file), and the one
    extra pair (11-25) is a real surface-to-cavern gate both records agree on."""
    records = read_provinces(data) if records is None else records
    max_id = max((r.province_id for r in records), default=0)
    raw: dict[int, tuple[int, int, list[int]]] = {}
    corroborated = set()
    for r in records:
        _, after_name = _read_string(data, r.offset + 6)
        _, fields = _read_string(data, after_name)
        queued = struct.unpack_from("<H", data, fields + FIELD_QUEUED)[0] if fields + FIELD_QUEUED + 2 <= len(data) else 0
        base = fields + FIELD_LAYOUT + 4 * queued
        x = y = 0
        ids: list[int] = []
        for shift in _LAYOUT_SHIFTS:
            pos = base + shift
            if pos + 4 > len(data):
                break
            xx, yy = struct.unpack_from("<HH", data, pos)
            cand: list[int] = []
            q = pos + 4
            while q + 2 <= len(data):
                v = struct.unpack_from("<H", data, q)[0]
                if v == 0 or v > max_id or v == r.province_id:
                    break
                cand.append(v)
                q += 2
            if cand and len(set(cand)) == len(cand):
                x, y, ids = xx, yy, cand
                break
            if shift == 0:
                x, y = xx, yy
        expected = (map_neighbours or {}).get(r.province_id)
        if expected:
            end = min((other.offset for other in records if other.offset > r.offset), default=len(data))
            matched = _map_layout(data, base, end, expected, map_size)
            if matched is not None:
                x, y, ids = matched
                corroborated.add(r.province_id)
        raw[r.province_id] = (x, y, ids)
    out: dict[int, ProvinceLayout] = {}
    for pid, (x, y, ids) in raw.items():
        kept = tuple(n for n in ids if pid in corroborated or n not in raw or not raw[n][2] or pid in raw[n][2])
        out[pid] = ProvinceLayout(pid, x, y, kept)
    return out


def owned_by(records: list[ProvinceRecord], nation_id: int) -> list[ProvinceRecord]:
    """The provinces owned by `nation_id`. For the reader's OWN nation this is the
    complete set (its Provinces score); for an enemy it is only what was scouted."""
    return [r for r in records if r.owner == nation_id]


def _report(path: Path) -> None:
    records = read_provinces(path.read_bytes())
    seen = [r for r in records if r.name]
    print(f"{path.name}: {len(records)} provinces, {len(seen)} visible")
    owners: dict[int, int] = {}
    for r in records:
        if r.owner != OWNER_NONE:
            owners[r.owner] = owners.get(r.owner, 0) + 1
    print(f"    owners seen (nation id -> province count): {owners}")
    for r in records:
        if r.owner != OWNER_NONE:
            gem = f" gem_income={r.gem_income}" if r.gem_income else ""
            orig = "" if r.original_name == r.name else f" (map name {r.original_name!r})"
            buildings = " ".join(b for b in ("fort" if r.has_fort else "", "lab" if r.has_lab else "") if b)
            buildings = f" [{buildings}]" if buildings else ""
            print(f"    prov {r.province_id:3d} owner {r.owner}: {r.name!r}{orig}{gem}"
                  f" defense={r.defense}{buildings}")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(f"usage: {argv[0]} <file.trn> [...]", file=sys.stderr)
        return 2
    for arg in argv[1:]:
        _report(Path(arg))
    return 0





def thrones(records: list[ProvinceRecord], gamedata_db: Path) -> dict[int, tuple[int, int, str]]:
    """province id -> (throne site id, level 1-3, name) for every throne visible in a site slot."""
    import sqlite3
    rar = {int(i): (int(r), n) for i, r, n in sqlite3.connect(str(gamedata_db)).execute(
        "select id, rarity, name from MagicSites where cast(rarity as int) in (11, 12, 13)")}
    out = {}
    for r in records:
        for sid in r.sites:
            if sid in rar:
                out[r.province_id] = (sid, THRONE_RARITY[rar[sid][0]], rar[sid][1])
    return out


_FIRST_PROVINCE_PREFIXES = (
    bytes.fromhex("9a15ffffffff01000200"),
    bytes.fromhex("9a15ffffffffffff0100"),
)


def _first_province(data: bytes, first_tag: int) -> ProvinceRecord | None:
    """Recover measured leading record before province2; reject ambiguity.

    Offset follows the existing convention of the two bytes preceding the ID;
    those bytes are not a normal province tag for this leading record.
    """
    candidates = []
    prefixes = _FIRST_PROVINCE_PREFIXES
    # Native master files identify their seat with uint32 -1 at byte26.
    # Do not recognize the weaker master boundary in player or synthetic headers.
    if data[:6] == b"\x01\x02\x04DOM" and data[26:30] == b"\xff" * 4:
        prefixes += (bytes.fromhex("0000ffff00000000"),)
    for prefix in prefixes:
        pattern = prefix + struct.pack("<I", 1)
        for match in re.finditer(re.escape(pattern), data[:first_tag]):
            start = match.start() + len(prefix)
            candidates.append(start)
    if len(candidates) > 1:
        raise NotATrnProvinceTable("ambiguous leading province1 boundary")
    if not candidates:
        return None
    start = candidates[0]
    # Decode only the bounded leading record; no later tags can rescue a bad ID.
    segment = PROVINCE_TAG + data[start:first_tag]
    record = read_provinces(segment)[0]
    return replace(record, offset=start - 2)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
