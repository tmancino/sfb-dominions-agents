"""Path A: assemble a byte-exact whole-state ``.2h`` purely from an engine ``.trn``
(headless -- no client).

Validated by matched ``(.2h, .trn)`` client pairs and, decisively, by hosting: a
reconstructed file whose only edit is a march order executes on ``dom6 --host`` (the
commander relocates to the ordered province). A whole-state ``.2h`` is::

  [0x00:0x40]  header + signature   -- carried from a template (a prior valid .2h for
                                       this game), with the per-turn fingerprint fields
                                       (turn number, stardate) refreshed from the .trn
  [0x40:units] NATION SECTION       -- three near-contiguous copies from the .trn, located
                                       by stable anchors; run lengths taken from the
                                       template (constant while territory holds)
  [units:ord]  UNIT BLOCK           -- owner==nation 173-byte records from the .trn
  [ord:end]    ORDER REGION         -- carried from the template (constant while commanders
                                       hold)
The whole file is then sealed with :func:`seal_2h.seal` (the reproduced engine checksum),
so the host accepts and honours it -- no client, no GUI, no brute force.

Anchors (all derived structurally, not hard-coded to one game's bytes):

* ``run1`` (the nation header) STARTS at the nation section itself -- the first record the
  template lays at file offset ``0x40``. Its stable leading bytes are located in the
  ``.trn``. It ENDS just past the nation's own record, at the first ``RUN1_END`` boundary
  after the nation name. Starting at the section head (rather than after the name) is what
  makes reconstruction survive a game where records the player owns -- e.g. a conquered
  province -- sit *before* the nation's own record: skipping them produced a structurally
  broken header the host rejected with ``bad magic``.
* ``RUN1_END`` is a boundary pattern with one variable byte: ``00 00 ff ?? 00 1a 02``. The
  original game's literal (``00 00 ff 28 00 1a 02``) and the capture game's (``... 05 ...``)
  differ only in that byte, so a fixed literal missed the capture game.
* ``run2`` (province arrays, map-indexed) is located by the province-record SIGNATURE the
  template carries just inside its own ``run2`` -- taken past the few turn-varying leading
  bytes -- found in the ``.trn``. This replaces a hard-coded ``3c000000`` window that only
  framed one game.
* ``run3`` (the unit-block header) is the ``A3`` marker, unchanged.

Length ``L1`` is read live from the ``.trn`` (territory-robust); ``L2``/``L3`` come from the
template (map-stable). All run CONTENT comes from the ``.trn`` -- the current turn's state.
"""
from __future__ import annotations

import re
import struct

from dominions.formats import decode_2h, seal_2h
from dominions.formats import trn_roster as TR

#: The nation section begins at this file offset, right after the header + signature.
NATION_SECTION = 0x40
#: How many of the section's leading bytes to match into the ``.trn`` to find run1's start.
#: They are the nation record's stable head (a god/pretender name), constant turn to turn;
#: 24 already resolves uniquely in the captures, 32 is used for margin.
RUN1_START_PREFIX = 32

#: The nation's own name marker (deobfuscated "Ulm\0"), used only to start the RUN1_END
#: search *after* the nation's own record, so run1 ends at that record's boundary and not
#: at an earlier one. Nation-scoped (this line reconstructs Ulm, nation 60), as before.
NATION_NAME = bytes.fromhex("1a23224f")   # "Ulm" ^ 0x4F + the 0x4f terminator -- the default marker only


def nation_name_marker(name: str) -> bytes:
    """The bytes that open a nation's own record: its name XOR 0x4F, then the 0x4f
    terminator (the string convention every .2h/.trn string uses). `NATION_NAME` is
    this for "Ulm"; any nation's marker comes from the gamedata `nations.name`."""
    return bytes(b ^ 0x4F for b in name.encode("latin1", errors="replace")) + b"\x4f"

#: run1's end boundary: PREFIX ++ <signed i16> ++ SUFFIX. The wildcard is TWO bytes, a
#: signed 16-bit value: 0x0000 and 0x0005 in the first two games measured, 0xffeb (-21)
#: and 0xffd6 (-42) in the next two (hsmoke3, mage_substrate) -- a one-byte wildcard with
#: "00" in the suffix matched only non-negative small values (measured 2026-09-03).
RUN1_END_PREFIX = bytes.fromhex("0000ff")
RUN1_END_WILDCARD = 2
RUN1_END_SUFFIX = bytes.fromhex("1a02")
RUN1_END_LEN = len(RUN1_END_PREFIX) + RUN1_END_WILDCARD + len(RUN1_END_SUFFIX)

A3 = bytes.fromhex("f400f500f600f700")   # unit-block header (run3) start
RUN2_END = bytes.fromhex("8622")
TREASURY_PREFIX = bytes.fromhex("ffffffff3c0000000231")   # the gap + the treasury echo's constant head (province_orders)           # the single occurrence inside run2 is its last two bytes
GAP = 4                                   # 0xffff bytes between run1 and run2

#: The province-record signature framing run2's start. It begins a fixed number of bytes
#: into run2 (past the turn-varying leading bytes) and is read live from the template.
RUN2_SIG_SKIP = 9
RUN2_SIG_LEN = 21

#: Per-turn fingerprint fields in the header. The host rejects a ``.2h`` whose turn number
#: or stardate does not match the game's ``ftherlnd`` ("...from an alternate universe..."),
#: so both are refreshed from the ``.trn`` (which carries the current turn's values). The
#: game number is stable and rides along in the template. When template and ``.trn`` share a
#: turn (the original validated case) these copies are no-ops.
TURN_OFFSET = 14
STARDATE_OFFSET = 0x33
STARDATE_LEN = 4


def _find_run1_end(data: bytes, start: int) -> int:
    """Offset just past the ``RUN1_END`` boundary at or after `start`, or raise."""
    i = start
    while True:
        i = data.find(RUN1_END_PREFIX, i)
        if i == -1:
            raise ValueError("run1-end boundary not found -- cannot size the nation header")
        after = i + len(RUN1_END_PREFIX) + RUN1_END_WILDCARD
        if data[after:after + len(RUN1_END_SUFFIX)] == RUN1_END_SUFFIX:
            return i + RUN1_END_LEN
        i += 1


def section_start(data: bytes, marker: bytes = NATION_NAME) -> int:
    """Where the nation section begins in a .2h OR a .trn: right after the FIRST nation-name
    marker. Measured 2026-09-03 on four games: the .2h's header carries the marker at 60-63
    (64 = NATION_SECTION for a 3-letter name) and the .trn at ~410-480, the god's name
    opening the section at marker+4 in both. A 32-byte verbatim prefix copied from the
    template was the earlier anchor; a field 30 bytes into it changed at turn 4 of one game
    (00 -> 1e) and the rebuild died "run1 start not found"."""
    i = data.find(marker)
    if i == -1:
        raise ValueError("nation name not found -- cannot locate the nation section")
    return i + len(marker)


def _run1_end_of(data: bytes, marker: bytes = NATION_NAME) -> int:
    """The end of the nation's own record: the first ``RUN1_END`` after the nation name."""
    name = data.find(marker)
    if name == -1:
        raise ValueError("nation name not found -- cannot bound the nation header")
    return _find_run1_end(data, name)


def template_province_marker(template: bytes, trn: bytes, nation: int, marker: bytes) -> bytes:
    """Resolve a client header whose first province is no longer the capital.

    Accept only the header-framed province ID/name matched to a currently owned
    player-visible record. An arbitrary name elsewhere in the file is not an anchor.
    """
    if marker in template:
        return marker
    from dominions.formats import trn_provinces as tp

    _, stamp_end = _stamp_span(template)
    record = stamp_end + 5  # 00 02 31, two reserved bytes, then province uint32
    if template[stamp_end:record] != b"\x00\x02\x31\x00\x00" or record + 4 >= len(template):
        raise ValueError("first province header is not framed")
    province = struct.unpack_from("<I", template, record)[0]
    name_start = record + 4
    name_end = template.find(b"\x4f", name_start, name_start + 256)
    if name_end <= name_start:
        raise ValueError("first province name is missing or unterminated")
    actual = template[name_start:name_end + 1]
    candidates = [r for r in tp.read_provinces(trn) if r.province_id == province
                  and r.owner == nation and nation_name_marker(r.name) == actual]
    if len(candidates) != 1 or trn.find(actual) != candidates[0].offset + 6:
        raise ValueError("first province does not uniquely match a current owned record")
    return actual


def _template_geometry(template: bytes, valid: set[int], nation: int, marker: bytes = NATION_NAME) -> dict:
    """Read the map-stable run lengths and anchors from the template."""
    # The first province need not be the capital. The caller resolves the
    # client header against current owned records before sizing this section.
    run1_end = _run1_end_of(template, marker)
    run2_start = run1_end + GAP
    a3 = template.find(A3)
    if a3 == -1:
        raise ValueError("A3 (unit-block header) not found in template")
    hst, hrecs = TR.find_unit_block(template, valid, nation)
    if hst is None:
        raise ValueError("no unit block for the nation in the template")
    sig = template[run2_start + RUN2_SIG_SKIP: run2_start + RUN2_SIG_SKIP + RUN2_SIG_LEN]
    sec = section_start(template, marker)
    head = template[sec: sec + RUN1_START_PREFIX]
    template_run2 = template[run2_start: run2_start + (a3 - run2_start)]
    # The order region starts where the template's unit ARRAY ends -- and the contiguous
    # walk above stops early, at a corpse or at a record whose hit points read as garbage
    # (a dead or off-map commander: Sisebert, id 822, hp 64551, g024 turn 9; thirty live
    # records still followed him). A region cut there carries those records inside its first
    # order block, and the host reads phantom unit numbers off them ("getting unit over unr
    # 214095 / 642", g024 turn 9 and g010 turn 18, 2026-09-05). Walk the lattice over every
    # array slot -- live, blank or corpse -- exactly as `decode_2h.unit_records` does.
    order_start = hst + len(hrecs) * 173
    while (template[order_start:order_start + 4] != b"\xff" * 4
           and decode_2h._array_slot_at(template, {t: 1 for t in valid}, order_start)):
        order_start += 173
    if order_start + 8 > len(template):
        raise ValueError("no order region after the template's unit block")
    return {
        "L2": a3 - run2_start,
        "L3": hst - a3,
        "run2_sig": sig,
        "section_start": sec,
        "marker": marker,
        "run2_bytes": template_run2,          # the fallback when the .trn cannot be anchored
        "head_name": head[: head.index(b"\x4f") + 1] if b"\x4f" in head else head,   # the god's name, a per-game constant
        "order": template[order_start:],
    }


#: A province-section record opens with the owning nation's id as a uint32 and then `02 31`.
_SECTION_TAG = b"\x02\x31"


def run2_span(trn: bytes, nation: int) -> tuple[int, int]:
    """`(start, length)` of THIS nation's province section inside a `.trn`, structurally.

    Measured 2026-09-03 on three matched pairs (a turn file and the client's own orders file
    for the same turn, turns 2, 11 and 16): the section begins two bytes after the nation's
    own record anchor (`trn_nation._find_nation_marker`; the lowest nation has a logical
    anchor because its marker is omitted) and ends where the NEXT nation's record begins --
    each record opening `<nation uint32> 02 31`. Copying the section this way
    reproduces the client's bytes exactly, every time.

    This replaces a 21-byte signature copied out of a template, which was content from inside
    the section: it changed as the game went on, was absent from the `.trn` by turn 11, and its
    fallback search over candidate lengths could not tell a valid file from a plausible one.
    """
    from dominions.formats import trn_nation as _tn
    start = _tn._find_nation_marker(trn, nation) + 2
    offset = start + 4
    while offset + 6 <= len(trn):
        # Last active nation ends at the list sentinel, with no next nation.
        # Searching past it consumed unrelated tables (Ulm/Pythium arena).
        if trn[offset - 2:offset + 4] == b"\x86\x22\xff\xff\xff\xff":
            return start, offset - start
        if trn[offset + 4: offset + 6] == _SECTION_TAG:
            other = struct.unpack_from("<I", trn, offset)[0]
            if 1 <= other <= 250 and other != nation:
                return start, offset - start
        offset += 1
    raise ValueError(f"no nation record follows {nation}'s province section -- cannot size it")


#: run3 (the unit-block header run) is NOT map-stable: after the A3 marker comes a list of
#: uint16 ids closed by 0xFFFF, then a counted tail. Client files: 220 bytes at turn 1, 202 at
#: turn 11, 178 at turn 16 (born_hsmoke); a researching game GREW it 198 -> 212 and the
#: template's copy made the host refuse the file ("getarray: bad fsize", 2026-09-05 --
#: which is why every research order "worked for a few turns and then broke"). The tail
#: measured96bytes in early client files, but grows when its trailing array grows.
#: Keep the historical minimum constant for callers; parsing uses the live count.
RUN3_TAIL = 96


def run3_length(data: bytes, a3: int) -> int:
    """Live length of run3 at `a3`: header + the uint16 list up to and including its 0xFFFF
    terminator + 88 fixed bytes, a counted uint16 tail and its closing sentinel.
    The common single-entry tail totals96bytes; additional entries grow it."""
    i = a3 + len(A3)
    while i + 2 <= len(data) and i - a3 < 4096:
        if struct.unpack_from("<H", data, i)[0] == 0xFFFF:
            tail = i + 2
            header = tail + 88
            if header + 2 > len(data) or data[header] != 2:
                raise ValueError("run3 counted tail header missing")
            count = data[header + 1]
            end = header + 2 + count * 2 + 4
            if (count == 0 or end > len(data)
                    or data[end - 6:end] != b"\xff" * 6):
                raise ValueError("run3 counted tail truncated or terminator invalid")
            return end - a3
        i += 2
    raise ValueError("run3 has no 0xFFFF terminator within 4 KB of its A3 marker")


#: A province record's terminator: `ff ff 00 00 ff` + a variable u16 (measured on every record
#: of the turn-9 capture, 2026-09-05). Event strings inside the record are 0x4f-terminated.
_PROVINCE_TAG = b"\x1a\x02"
_RECORD_END = b"\xff\xff\x00\x00\xff"


def owned_province_records(trn: bytes, nation: int, *, leading_start: int | None = None) -> list[bytes]:
    """The `.2h` copies of every province record this nation OWNS, from the `.trn`.

    Measured 2026-09-05 (docker client, turn 9 of a harness game; captures A/B): the engine's
    own `.2h` carries, right after run1, one record per OWNED province -- byte-for-byte the
    `.trn`'s record for it (tag, id, two names, fields, the recruit queue, the terminator)
    (the client also drops the newest turn's event strings from the copy; the copy here is
    VERBATIM, and the engine hosts it -- proven below) -- then the `ff ff ff ff` sentinel and
    run2. A `.2h` without them ("no tagged record") cannot recruit in a conquered province;
    with them the recruit lands in that province's queue (unit 18 x1 in Wold, +4 bytes, the
    same layout `province_orders.write_recruit` writes)."""
    from dominions.formats import trn_provinces as tp
    try:
        recs = tp.read_provinces(trn)
    except tp.NotATrnProvinceTable:
        return []
    owned = [r for r in recs if r.owner == nation]
    out: list[bytes] = []
    for r in owned:
        # The same five bytes occur in ordinary fields (turn 71, province 20:
        # PD 19 followed by 0xff history). A terminator must finish at the next
        # record boundary, not merely be the first matching byte sequence.
        boundary = min((other.offset for other in recs if other.offset > r.offset), default=len(trn))
        sentinel = trn.find(_PROVINCE_TAG + b"\xff\xff\xff\xff", r.offset, boundary)
        if sentinel != -1:
            boundary = sentinel
        end = boundary - len(_RECORD_END) - 2
        if end < r.offset or trn[end:end + len(_RECORD_END)] != _RECORD_END:
            raise ValueError(f"province {r.province_id}: record terminator not found")
        # Some turns place the capital in the tagged table. Its body is already
        # copied as run1; appending it again makes the host parse it twice.
        if leading_start is not None and r.offset <= leading_start < end + len(_RECORD_END) + 2:
            continue
        # run1 already ends with the list's first `1a 02` tag, and every record is FOLLOWED by
        # the next tag (the sentinel's `1a 02 ff ff ff ff` closes the list): body, then tag.
        # A copy that kept each record's own leading tag doubled the first one, and the
        # engine hosted the file but skipped the whole list (no recruit landed, 2026-09-05).
        out.append(trn[r.offset + len(_PROVINCE_TAG): end + len(_RECORD_END) + 2] + _PROVINCE_TAG)
    return out


def capital_lost(trn: bytes, nation: int = 60, marker: bytes = NATION_NAME) -> bool:
    """True when the untagged capital's own record -- the fields before the FIRST tagged
    province record, the same anchor `province_stats` reads population from -- names another
    owner: the client then writes no nation section at all (h015 turn 45, Arcoscephale in
    Ulm's capital). The first anchor inside run1 is NOT that record (it dropped run1 on turns
    that still owned the capital: "getland: bad lnr", 2026-09-05 18:27)."""
    import re

    from dominions.formats import province_stats as _ps
    from dominions.formats import trn_provinces as _tp
    try:
        first = min(r.offset for r in _tp.read_provinces(trn))
    except Exception:  # noqa: BLE001 -- no province table: nothing to judge, keep run1
        return False
    m = re.search(re.escape(_ps.QUEUE_ANCHOR), trn[:first])
    if m is None or m.start() - 20 < 0:
        return False
    owner = trn[m.start() - 20]
    return owner != nation


def build_nation(trn: bytes, geom: dict, l2_override: int | None = None) -> bytes:
    """The nation section (run1 ++ owned province records ++ gap ++ run2 ++ run3), all
    content from the ``.trn``."""
    marker = geom.get("marker", NATION_NAME)
    r1 = section_start(trn, marker)
    if geom["head_name"] and trn[r1: r1 + len(geom["head_name"])] != geom["head_name"]:
        raise ValueError("nation-section head disagrees: the .trn's section does not open with the template's god name")
    run1_end = _run1_end_of(trn, marker)
    if run1_end <= r1:
        raise ValueError("run1 end precedes its start -- anchors disagree")
    # THE CAPITAL LOST: run1 is the untagged capital's own record; when its owner byte is not
    # ours the client writes no nation section at all, and a copy of it -- another nation's
    # garrison and queue -- made the host read enemy unit numbers out of our file ("get2h
    # units: unr 1326 p61 (Flagellant)", h015 turn 45, 2026-09-05). Match the client.
    # the capital lost (owner byte not ours): the client writes NO nation section then. The
    # compact file this needs poisoned every later turn's template (2026-09-05 18:27-18:35,
    # "getland: bad lnr", 42 of 48 games) -- so run1 is copied as before until the compact
    # form is read AND written exactly as the client does. `capital_lost` stays as the test.
    run1 = trn[r1:run1_end]

    r2 = trn.find(geom["run2_sig"])

    r3 = trn.find(A3)
    if r3 == -1:
        raise ValueError("A3 (unit-block header) not found in .trn")
    l3 = run3_length(trn, r3)                     # LIVE, never the template's (see RUN3_TAIL)
    # THE PROVINCE SECTION, structurally: two bytes after this nation's own record marker,
    # ending where the next nation's record begins. Exact on every matched pair measured.
    try:
        r2_structural, l2_structural = run2_span(trn, geom.get("nation", 60))
    except ValueError:
        r2_structural = None
    provinces = b"".join(owned_province_records(trn, geom.get("nation", 60), leading_start=r1))
    if r2_structural is not None:
        return (run1 + provinces + b"\xff" * GAP
                + trn[r2_structural:r2_structural + l2_structural]
                + trn[r3:r3 + l3])
    if r2 == -1:
        # The signature is 21 bytes copied out of the TEMPLATE's province section, and that
        # section changes as the game goes on: by turn 11 of a real game it no longer appears
        # in the `.trn` at all, and the rebuild died ("run2 signature not found") AFTER every
        # order of that turn had been written (2026-09-03). The province section is the
        # SERVER's truth -- `ftherlnd` holds it -- so carrying the template's own copy forward
        # keeps the file structurally valid and loses nothing we own. Stated, not silent.
        geom["run2_from_template"] = True
        return (trn[r1:run1_end] + provinces + b"\xff" * GAP + geom["run2_bytes"] + trn[r3:r3 + l3])
    r2 -= RUN2_SIG_SKIP

    # run2's LENGTH is not map-stable: the client's own file grew the section by 61 bytes
    # between turn 2 and turn 11 of one game (nine recruits in the garrison), and a
    # template-length copy was refused ("getarray: bad fsize"). Nor can it be read from a
    # marker: `86 22` is also the nation marker, so the first hit after run2's start is
    # another nation's record thousands of bytes away, and copying to THERE swallowed the
    # unit block -- the engine hung on the result (headless game 15, 2026-09-03).
    # So the length is SEARCHED and VERIFIED: the caller tries candidates around the
    # template's own length and keeps the first that yields a structurally valid file
    # (`check_rebuilt`). `l2_override` is that candidate.
    l2 = geom["L2"] if l2_override is None else l2_override

    return (trn[r1:run1_end]
            + provinces
            + b"\xff" * GAP
            + trn[r2:r2 + l2]
            + trn[r3:r3 + l3])


def check_rebuilt(data: bytes, valid: set[int], nation: int = 60, unit_block: bytes | None = None) -> None:
    """Refuse a rebuilt `.2h` that is structurally broken, at the turn that produced it.

    Measured 2026-09-03 (headless game 15): a rebuild produced a file with NO unit-block
    header (`A3`) at all. Nothing noticed, the engine HUNG on it, and the next turn's rebuild
    then failed with "A3 not found in template" -- three turns and one 180-second timeout away
    from the turn that actually broke. These are the invariants every valid orders file holds;
    breaking one is a defect in the rebuild, never something to hand to the engine.
    """
    from dominions.formats import trn_roster as _TR
    if data.find(A3) == -1:
        raise ValueError("rebuilt .2h has no unit-block header (A3) -- the nation section was mis-sized")
    if unit_block:
        # the exact test: the unit block we laid down is in the file, after the header. The
        # contiguous walk below is the fallback for callers without the records, and it
        # misjudged two late-game files (g028 turn 75: found none of the 300 records it walked
        # past a corpse; g030 turn 61: a unit-shaped run inside the province section read as
        # the block, "header AFTER the units", 2026-09-06)
        at = data.find(unit_block)
        if at == -1:
            raise ValueError("rebuilt .2h does not contain the unit block it was given")
        if data.find(A3) >= at:
            raise ValueError("rebuilt .2h has its unit-block header AFTER the units -- runs are out of order")
        return
    # Province bytes can resemble a unit, especially with one surviving unit.
    # Unit candidates must follow the structural unit-block header.
    header = data.find(A3)
    start, records = _TR.find_unit_block(data[header + len(A3):], valid, nation)
    if start is not None:
        start += header + len(A3)
    if start is None or not records:
        raise ValueError(f"rebuilt .2h has no readable unit block for nation {nation}")
    if data.find(A3) >= start:
        raise ValueError("rebuilt .2h has its unit-block header AFTER the units -- runs are out of order")


def reconstruct(trn: bytes, template: bytes, valid: set[int], nation: int = 60,
                unit_records: list[bytes] | None = None, commander_ids: list[int] | None = None,
                names: dict[int, str] | None = None, nation_name: str | None = None,
                numbers: dict[int, int] | None = None, squads: dict[int, tuple[int, ...]] | None = None) -> bytes:
    """Return a SEALED whole-state ``.2h`` for the turn represented by `trn`.

    `nation_name` (gamedata `nations.name`) locates the nation's own record for any
    nation; without it the marker is Ulm's (`NATION_NAME`).

    `template` is any prior valid ``.2h`` for this game; it supplies the header, the order
    region and the map-stable run lengths. All state content comes from `trn`.

    `unit_records`, when given, are the nation's 173-byte records to lay into the unit
    block, in array order. Pass them from `decode_2h.unit_records` (which steps over the
    corpses and blanks a battle leaves in the array) -- measured 2026-09-03: after the
    first fight of a game the contiguous walk `trn_roster.find_unit_block` does stops at
    the first corpse and kept 2 of 25 records, so the rebuilt file lost the commanders.
    Without `unit_records` the contiguous walk is used, as before.
    """
    marker = nation_name_marker(nation_name) if nation_name else NATION_NAME
    marker = template_province_marker(template, trn, nation, marker)
    geom = _template_geometry(template, valid, nation, marker)
    geom["nation"] = nation
    if unit_records is None:
        from dominions.formats import trn_commanders as _TC
        try:
            known = set(_TC.commander_numbers(trn, {t: 1 for t in valid}))
        except Exception:  # noqa: BLE001 -- no detail blocks readable: the record count decides
            known = set()
        _, tunits = TR.find_unit_block(trn, valid, nation, commander_ids=known)
    else:
        tunits = list(unit_records)
    if not tunits:
        raise ValueError("no unit block for the nation in the .trn")

    order = geom["order"]
    if unit_records is not None:
        present = [struct.unpack_from("<I", r, 0)[0] for r in tunits if struct.unpack_from("<I", r, 28)[0] == 0
                   or struct.unpack_from("<I", r, 28)[0] == 0xFFFFFFFF]
        if commander_ids is not None:
            present = list(commander_ids)
        order = build_order_region(order, present, names, numbers, squads)
    # run2's length is searched and VERIFIED (see build_nation): the template's own length
    # first, then outward, keeping the first candidate that yields a structurally valid file.
    last_error: Exception | None = None
    for l2 in l2_candidates(geom["L2"], trn, geom):
        try:
            candidate = bytearray(template[:geom["section_start"]]
                                  + build_nation(trn, geom, l2)
                                  + b"".join(tunits)
                                  + order)
            _finish(candidate, trn, marker)
            check_rebuilt(bytes(candidate), valid, nation, unit_block=b"".join(tunits) if unit_records is not None else None)
        except ValueError as exc:
            last_error = exc
            continue
        return seal_2h.seal(bytes(candidate))
    raise ValueError(f"no run2 length in +/-{L2_SEARCH_SPAN} of the template's {geom['L2']} "
                     f"produced a structurally valid .2h; last: {last_error}")


def _unused_legacy_path(out, trn, valid, nation):
    """Kept only so the original assembly reads in one place; never called."""
    raise AssertionError("unreachable")


#: The header's game name is followed by this constant run, and THEN the per-turn stamp (a
#: u16 and the turn byte). The stamp's file offset moves with the name's length, so it is
#: located by the marker, never by a fixed offset: with a five-letter game name the fixed
#: offset copied the bytes after the stamp and left the template's stale u16 in place; the
#: engine hosted the file and honoured every commander order but dropped every PROVINCE
#: order (a Wold recruit landed only with the client's header, measured 2026-09-05).
STAMP_MARKER = bytes.fromhex("4f780c9f2bd3")
STAMP_LEN = 4


def _stamp_span(data: bytes) -> tuple[int, int]:
    """[start, end) of the header's turn-stamp field: after the god name's terminator, up to
    the section tag."""
    god_end = data.find(b"\x4f", 0x20, 0x60)
    tag = data.find(b"\x00" + _SECTION_TAG, god_end + 1, god_end + 40) if god_end != -1 else -1
    if god_end == -1 or tag == -1:
        raise ValueError("header stamp field not found (no god-name terminator or section tag in the header)")
    return god_end + 1, tag


def _finish(out: bytearray, trn: bytes, marker: bytes = NATION_NAME) -> None:
    """Refresh the per-turn fingerprint so the host does not reject the file as stale."""
    struct.pack_into("<H", out, TURN_OFFSET, struct.unpack_from("<H", trn, TURN_OFFSET)[0])
    mo, mt = out.find(STAMP_MARKER, 0, 0x60), trn.find(STAMP_MARKER, 0, 0x60)
    if mo == -1 or mt == -1:
        # The stamp field is not fixed bytes: the person's Steam client wrote `7878ca4407`
        # where the engine's files carry `780c9f2bd3...` (live3 turn 3, 2026-09-05), and the
        # engine hosted that file. Structurally the field sits between the god name's 0x4F
        # terminator and the `00 02 31` section tag; the client copies the .trn's. So do we.
        a, b = _stamp_span(out)
        c, d = _stamp_span(trn)
        out[a:b] = trn[c:d]
    else:
        so, st = mo + len(STAMP_MARKER), mt + len(STAMP_MARKER)
        out[so:so + STAMP_LEN] = trn[st:st + STAMP_LEN]
    # Refresh the province identifier too, repairing old headless templates
    # that incorrectly put a constant 1 immediately before the nation name.
    dst, src = out.find(marker), trn.find(marker)
    if dst < 4 or src < 4:
        raise ValueError("nation record has no province identifier")
    out[dst - 4:dst] = trn[src - 4:src]


#: How far either side of the template's own run2 length the search looks, and in what step.
#: The section grows and shrinks with the garrison; 61 bytes was one measured move, 4096 is
#: far more slack than any turn has needed, and every candidate is verified before use.
L2_SEARCH_SPAN = 4096
L2_SEARCH_STEP = 1


def l2_candidates(base: int, trn: bytes | None = None, geom: dict | None = None) -> list[int]:
    """Lengths to try for run2, best first.

    1. the `86 22` marker's own answer, WHEN it lands within the search span of the template's
       length -- that marker really is run2's last two bytes (three client files agree), it is
       just ambiguous with the nation marker further out, so it is trusted only when close;
    2. the template's own length -- correct whenever the province section did not change;
    3. outward from the template's length, both directions.

    Every candidate is verified by `check_rebuilt` before it is used.
    """
    out: list[int] = []
    if trn is not None and geom is not None:
        start = trn.find(geom["run2_sig"])
        if start != -1:
            start -= RUN2_SIG_SKIP
            end = trn.find(RUN2_END, start)
            if end != -1:
                marked = end + len(RUN2_END) - start
                if 0 < marked <= base + L2_SEARCH_SPAN:
                    out.append(marked)
    if base not in out:
        out.append(base)
    for delta in range(L2_SEARCH_STEP, L2_SEARCH_SPAN + 1, L2_SEARCH_STEP):
        for candidate in (base + delta, base - delta):
            if candidate > 0 and candidate not in out:
                out.append(candidate)
    return out


# ---- the order region, rebuilt from the CURRENT commander set -----------------------------
#: Order region layout (measured 2026-09-03 on the client-born hsmoke and capture files):
#:   [8-byte head: ff ff ff ff + u32]  then per commander  [name ^ 0x4F][0x4F][u32 iid][205-byte body]
#:   then [00 02 31 00 00] and the 2-byte seal. A commander that left the array (died,
#:   moved out of sight) must lose its block, or the host rejects the file ("bad CHECK").
#:
#: THE CHAIN (measured 2026-09-04, seven client-written files): the region is a linked list
#: keyed by the ENGINE'S COMMANDER NUMBER (`trn_commanders.CommanderRecord.number`, the
#: uint32 before the name in the .trn detail block). The head's u32 is the FIRST block's
#: number; the last four bytes of every 205-byte body are the NEXT block's number;
#: 0xFFFFFFFF closes the list. A body whose tail reads 0 chains the next block under
#: commander 0, which belongs to whoever created the first commander of the game -- the
#: engine logs "get2h coms: p60 getting com over cnr 0 p51 (...)" and applies nothing.
#: That is why every march the harness wrote before this date was silently ignored while
#: recruits (nation section, no chain) went through.
ORDER_HEAD = 8
ORDER_BODY = 205
ORDER_NEXT = ORDER_BODY - 4     #: offset inside the body of the next block's commander number
END_OF_CHAIN = 0xFFFFFFFF
ORDER_TRAILER = bytes.fromhex("00000000")


def split_order_region(region: bytes) -> tuple[bytes, dict[int, bytes], bytes]:
    """(head, {iid: block bytes incl. name}, trailer+seal) of a template's order region."""
    head = region[:ORDER_HEAD]
    blocks: dict[int, bytes] = {}
    pos = ORDER_HEAD
    while True:
        term = region.find(b"\x4f", pos)
        if term == -1 or term + 5 + ORDER_BODY > len(region) - len(ORDER_TRAILER):
            break
        iid = struct.unpack_from("<I", region, term + 1)[0]
        end = term + 1 + 4 + ORDER_BODY
        blocks[iid] = region[pos:end]
        pos = end
    return head, blocks, region[pos:]


def _exact_block(block: bytes, name: str | None) -> bytes:
    """A carried block is exactly `<name>0x4F<iid><body>`: anything before the name is stale
    bytes the split absorbed (a template's region once cut inside its unit array carried 490
    bytes of array into commander 1's block, then every later turn copied them forward --
    g010 turn 18, 2026-09-05; the client's block for the same commander is 217 bytes)."""
    if name:
        expected = len(name.encode("latin-1", "replace")) + 1 + 4 + ORDER_BODY
    else:
        term = block.rfind(b"\x4f", 0, len(block) - 4 - ORDER_BODY + 1)
        start = term
        while start > 0 and 0x20 <= (block[start - 1] ^ 0x4F) <= 0x7E:
            start -= 1
        expected = len(block) - start
    return block[-expected:] if len(block) > expected else block


def build_order_region(template_region: bytes, present: list[int], names: dict[int, str] | None = None,
                       numbers: dict[int, int] | None = None, squads: dict[int, tuple[int, ...]] | None = None) -> bytes:
    """The template's region with only the blocks of commanders in `present` (array order),
    CHAINED by `numbers` ({iid: engine commander number}, from `trn_commanders.read_commanders`).
    A commander the template has no block for gets one synthesised: its name (from `names`,
    else its id), its id, and a hold body. Every commander in `present` needs a number --
    a block without one cannot be chained and the engine would hand it to a stranger, so
    this raises rather than write it. `squads` ({iid: led squad ids, from the .trn detail
    block}) fills the five squad slots of EVERY block written, carried or synthesised: the
    engine keeps squad membership in the unit records across turns, and a block whose slots
    do not list them orphans the squad (the engine stops on "rider with master -1")."""
    head, blocks, trailer = split_order_region(template_region)
    # The trailer is ALWAYS the client's 11 bytes: END_OF_CHAIN, the section tag, the seal.
    # A template's trailer once carried 91-117 zero bytes ahead of the tag (g001 turn 12,
    # g038 turn 38, 2026-09-06) and the host refused the file ("get2hdata: bad CHECK");
    # the same file with this trailer hosted. Measured on all five client pairs.
    trailer = b"\xff\xff\xff\xff" + ORDER_TRAILER + b"\x00\x00"
    squads = squads or {}
    numbers = numbers or {}
    missing = [iid for iid in present if iid not in numbers]
    if missing:
        raise ValueError(f"no engine commander number for commander(s) {missing}: their .trn detail "
                         "block was not read, so their order blocks cannot be chained")
    chain_numbers = [numbers[iid] for iid in present]
    if len(set(present)) != len(present) or len(set(chain_numbers)) != len(chain_numbers):
        raise ValueError("duplicate commander identity or engine chain number; reconstruction refused")
    # A template with NO blocks is legal: every commander died or was unorderable last turn
    # and a new one exists now. A synthesised block is self-contained (measured 2026-09-04:
    # refusing here killed a game the turn after its last commander fell).
    # The region opens with END_OF_CHAIN -- the client's own file does, every turn (g005
    # turn 61, g010 turn 18, 2026-09-05). A template's head word was carried here before,
    # and once it held a stale unit id (642) the host fetched that unit ("getting unit over
    # unr 642 p-1").
    out = bytearray(struct.pack("<I", END_OF_CHAIN)) + struct.pack("<I", numbers[present[0]] if present else END_OF_CHAIN)
    for k, iid in enumerate(present):
        following = numbers[present[k + 1]] if k + 1 < len(present) else END_OF_CHAIN
        if iid in blocks:
            blk = bytearray(_exact_block(blocks[iid], (names or {}).get(iid))[:-4])
            if iid in squads:
                body_at = len(blk) - (ORDER_BODY - 4)          # the body starts right after the iid
                for slot in range(5):
                    sid = squads[iid][slot] if slot < len(squads[iid]) else 0xFFFFFFFF
                    struct.pack_into("<I", blk, body_at + 4 * slot, sid)
            out += bytes(blk) + struct.pack("<I", following)
        else:
            name = (names or {}).get(iid)
            if not name:
                # the engine takes this as the commander's NAME: a number here renamed leaders
                # to "218" and "243" (2026-09-05) -- refuse rather than guess
                raise ValueError(f"commander {iid} has no decoded name -- a synthesised block without one renames it")
            # A synthesised block's five squad slots must read EMPTY (0xFFFFFFFF), the way the
            # client writes them. Leaving them zero made every muster refuse with "already
            # leads 5 squads: ['0x0','0x0','0x0','0x0','0x0']" -- 13 refused musters in
            # headless game 21, which is why the army never marched (2026-09-03).
            body = bytearray(ORDER_BODY)
            led = squads.get(iid, ())
            for slot in range(5):
                struct.pack_into("<I", body, 4 * slot, led[slot] if slot < len(led) else 0xFFFFFFFF)   # iid+4 .. +20
            # [name ^ 0x4F][0x4F][iid][body] -- no length prefix (what looked like one is the
            # name's own first letter: 'D' encodes to 0x0b)
            struct.pack_into("<I", body, ORDER_NEXT, following)
            encoded = bytes(b ^ 0x4F for b in name.encode("latin1", errors="replace"))
            out += encoded + b"\x4f" + struct.pack("<I", iid) + bytes(body)
    return bytes(out) + trailer


# ---- dropping units the engine says the seat no longer has ---------------------------------
#: Measured 2026-09-03 (tests/dominions/fixtures/born_hsmoke): after a battle the .trn's
#: unit array still lists the dead exactly like the living (only the province byte moved;
#: the client learns deaths from the battle replay, which is not decoded). An orders file
#: that claims a dead unit makes the host print "get2h units: pN getting unit over unr
#: <iid> p-1 (no one)" for each, and a dead COMMANDER's block then breaks the parse
#: ("getnstring failed"). The NEXT turn's .trn drops the dead. So the fog-legal signal
#: is the engine's own refusal: parse the ids it names, drop their records and blocks
#: from the file we already wrote (every other order kept), reseal, host once more.
#: The engine names, in its host output, every unit our file claims that it does not agree is
#: ours: "p-1 (no one)" is a dead unit still listed in the .trn, "p0 (Deer Tribe Warrior)" or
#: "p50 (Triala the Crone)" a unit it holds for another player. Either way the record must go
#: (measured 2026-09-05: 92 bundles of the p0/pNN kind died un-retried under the p-1-only rule).
DEAD_UNIT_PATTERN = re.compile(r"getting unit over unr (\d+) p-?\d+ \(")


def dead_units_from_host_output(text: str) -> set[int]:
    return {int(m) for m in DEAD_UNIT_PATTERN.findall(text)}


def drop_units(two_h: bytes, iids: set[int], valid: set[int], nation: int = 60) -> bytes:
    """`two_h` without the unit records and order blocks of `iids`, resealed."""
    hst, hrecs = TR.find_unit_block(two_h, valid, nation)
    if hst is None:
        raise ValueError("no unit block in the orders file")
    end = hst + len(hrecs) * 173
    kept = [r for r in hrecs if struct.unpack_from("<I", r, 0)[0] not in iids]
    head, blocks, trailer = split_order_region(two_h[end:])
    # Each block is keyed by the preceding link's engine commander number.
    # Keep surviving orders byte-for-byte except for their next pointers.
    number = struct.unpack_from("<I", head, 4)[0]
    survivors = []
    for iid, block in blocks.items():
        if iid not in iids:
            survivors.append((number, block))
        number = struct.unpack_from("<I", block, len(block) - 4)[0]
    region = bytearray(head)
    struct.pack_into("<I", region, 4, survivors[0][0] if survivors else END_OF_CHAIN)
    for index, (_, block) in enumerate(survivors):
        following = survivors[index + 1][0] if index + 1 < len(survivors) else END_OF_CHAIN
        region.extend(block[:-4] + struct.pack("<I", following))
    region.extend(trailer)
    return seal_2h.seal(two_h[:hst] + b"".join(kept) + region)
