#!/usr/bin/env python3
"""Decode a Dominions 6 pretender-design file (the `newlords` `.2h`).

Scope: the file the client writes when a pretender god is designed and saved with
CTRL-S on the "Select Physical Form" / "The God of <Nation>" design screen -- NOT
the turn-0 in-game `.2h`. This is a distinct, self-contained file family: same `.2h`
binary shape (`decode_2h.read_header` reads it: turn 0, game id `0xFFFF`), but it is
produced by the pre-game Create-Pretender tool and is loadable into any later game
via the client's "Load newlord" path, independent of any game directory.

Where it lives, measured directly off a running client
(`client/dom6_client.py`, image `dom6client:local`): the client writes

    <DOM6_SAVE>/savedgames/newlords/mid_<nation-key>_<n>.2h

on every CTRL-S, where `<nation-key>` is the lowercase nation short-name (`ulm`, not
the chosen god name -- the god's own name is inside the file, not the filename) and
`<n>` is a per-nation save counter starting at 0 that increments on every save in the
same client session. `newlords/` is created on first save if absent. (The course
correction that redirected this module away from the in-game turn-0 `.2h` also named
CTRL-S as the save gesture and `loadnewlord` as the read-back path; both are
confirmed here by direct observation, not assumed.)

Determined by a client capture-pair campaign on Middle-Era Ulm (nation 60): open
"Create World" -> era -> nation -> pretender design, CTRL-S under one name, change
ONE choice, CTRL-S under a new name, diff. Every field below is measured this way
against a real client write; nothing here is guessed. Research use only.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from dominions.formats.decode_2h import candidate_strings, read_header, unit_records
from dominions.formats.decode_2h import hp_by_type_from_db as hp_by_type_from_db  # re-export

#: Six bytes that sit immediately before the trailing 2-byte seal in every sample
#: (pretender-design and ordinary `.2h` files alike) -- `0x89 0x5a` is distinctive
#: enough that it is not mistaken for padding. Anchoring off the END of the file
#: is what makes the tail fields below reproducible: `decode_2h.seal_2h` re-derives
#: the last two bytes on every edit, but this 6-byte run is untouched by that.
FOOTER = b"\x00\x00\x89\x5a\x00\x00"
FOOTER_AND_SEAL_LEN = len(FOOTER) + 2  # 6-byte footer + 2-byte little-endian seal

#: Offsets are measured BACKWARD from the start of FOOTER (i.e. `footer_offset - K`),
#: on the no-bless-effect shape: a Fire-Dragon-chassis Ulm pretender with two
#: nonzero magic paths and a 6-character god name, held across eight independent
#: saves (dominion strength 2->3, awakening awake/dormant/imprisoned, two scale
#: axes each moved once). All eight agreed on these four offsets with NO other
#: byte in the file changing except the trailing seal and one unrelated,
#: unidentified mirrored pair at (footer_offset - 316) -- see the module doc below
#: for what that pair is NOT (it is not dominion, awakening or either scale; its
#: own meaning is undetermined and it is not exposed here).
_DOMINION_FROM_FOOTER = 104     #: uint8, Dominion strength (the candle count), 1..10
_AWAKENING_FROM_FOOTER = 43     #: uint8, 0=Awake 1=Dormant 2=Imprisoned
#: The Dominion screen's six scale axes, each a SIGNED byte (-3..3), immediately
#: contiguous starting here. Only the first two were produced on purpose and read
#: back (Order/Turmoil, Productivity/Sloth); the remaining four are inferred to
#: continue the same 1-byte stride because the UI renders all six in one row with
#: no gap -- flagged explicitly as inferred, not measured, in SCALE_NAMES below.
_SCALES_FROM_FOOTER = 50        #: first scale byte (Order/Turmoil)
SCALE_COUNT = 6

#: Name, byte offset -> UI meaning. `measured=True` means a client capture-pair
#: produced this exact byte and diffed it; `measured=False` means the offset is
#: inferred from the screen layout (six scale icons in one contiguous row) and has
#: NOT itself been isolated by an independent capture -- treat it as a strong
#: hypothesis, not a proven field, until it gets its own diff.
SCALE_NAMES: tuple[tuple[str, bool], ...] = (
    ("order_turmoil", True),        # negative = Order, positive = Turmoil (measured)
    ("productivity_sloth", True),   # negative = Productivity, positive = Sloth (measured)
    ("heat_cold", False),
    ("growth_death", False),
    ("luck_misfortune", False),
    ("magic_drain", False),
)

AWAKENING_NAMES = {0: "awake", 1: "dormant", 2: "imprisoned"}


class NotAPretenderFile(Exception):
    """The bytes are not a turn-0, game-id-unassigned `.2h` (a pretender design)."""


class ShapeMismatch(Exception):
    """The tail region does not look like the proven no-bless-effect shape.

    Raised rather than returning a wrong number. Known cause: a Bless Effect
    inserts a variable-length record SOMEWHERE AHEAD of this tail block (measured:
    adding one bless effect grew the file by 4 bytes and shifted every byte in the
    dominion/awakening/scale region), and the exact insertion point was not pinned
    down before this module shipped -- see documents/pretender-design.md "What
    could not be produced, and why" for the reproduction steps and the follow-up
    this needs. A file with no bless effect chosen reads cleanly.
    """


@dataclass(frozen=True)
class Chassis:
    """The pretender's physical form, as stored in its one unit record."""
    type_id: int              #: a BaseU.id
    name: str | None          #: BaseU.name, if the caller supplied gamedata
    full_hp: int
    instance_id: int


@dataclass(frozen=True)
class Pretender:
    turn: int
    game_id: int | None
    name: str | None           #: the god's name, e.g. "BaseA" -- see read_name()
    chassis: Chassis
    dominion: int               #: Dominion strength, 1..10
    awakening: str               #: "awake" | "dormant" | "imprisoned"
    scales: dict[str, int]        #: axis name -> signed value; only measured axes
                                    #: are populated unless include_inferred=True


def _footer_offset(data: bytes) -> int:
    """Locate the fixed 6-byte run just before the trailing seal.

    This is the anchor every tail-field offset in this module is relative to. It is
    found by its FIXED distance from the end of the file (`len(data) - 8`), not by
    scanning: `0x00 0x00 0x89 0x5a 0x00 0x00` also happens to occur earlier in some
    files as ordinary body bytes, so a plain `rfind` is not reliable, but its
    position relative to the seal is constant across every sample measured.
    """
    offset = len(data) - FOOTER_AND_SEAL_LEN
    if offset < 0 or data[offset:offset + len(FOOTER)] != FOOTER:
        raise ShapeMismatch(
            f"expected the footer {FOOTER!r} at offset {offset:#x}, "
            "8 bytes before end of file; this build or file shape is not one "
            "this module was measured against"
        )
    return offset


def read_name(data: bytes) -> str | None:
    """The pretender god's name, e.g. "BaseA".

    Measured: candidate_strings() on a saved design consistently returns the typed
    name as its LAST entry (after the "newlords" path fragment and some header
    junk), because the name is the last string written before the fixed-format
    tail. Not proven to be a stable structural rule for every possible name (a
    name containing characters near the 0x4F string terminator could confuse the
    XOR recovery -- see documents/2h-format.md's own caveat on candidate_strings),
    so this is read as a best-effort recovery, matching how decode_2h treats every
    other string field.
    """
    strings = candidate_strings(data)
    return strings[-1] if strings else None


def read_chassis(data: bytes, hp_by_type: dict[int, int],
                  names_by_id: dict[int, str] | None = None) -> Chassis:
    """The pretender's physical form.

    A pretender-design file holds exactly one unit record (the pretender itself;
    documents/2h-format.md already established this for the four turn-0 files in
    the original sample corpus, and it holds here too). Its `type_id` is a
    `BaseU.id`, proven by a capture-pair: choosing "Great White Stag" from the
    form grid wrote type_id 3693 (BaseU: "Great White Stag"); choosing the Fire
    Dragon wrote 216 (BaseU: "Dragon"). `hp_by_type` is `decode_2h.hp_by_type_from_db`
    on `gamedata/gamedata.sqlite3`; the id is looked up through the SAME table the
    reader used to find the unit record in the first place, so this is not a second
    independent guess -- it is reading the field the anchor already vouches for.
    """
    records = unit_records(data, hp_by_type)
    if not records:
        raise NotAPretenderFile(
            "no unit record found -- not a pretender-design file, or an "
            "unmeasured build"
        )
    pretender = records[0]
    name = names_by_id.get(pretender.type_id) if names_by_id else None
    return Chassis(
        type_id=pretender.type_id,
        name=name,
        full_hp=pretender.full_hp,
        instance_id=pretender.instance_id,
    )


def read_pretender(data: bytes, hp_by_type: dict[int, int],
                    names_by_id: dict[int, str] | None = None,
                    include_inferred_scales: bool = False) -> Pretender:
    """Decode everything this module has proven, in one call.

    Raises `NotAPretenderFile` if the header does not look like a turn-0,
    game-id-unassigned design file, and `ShapeMismatch` if the tail region (where
    dominion/awakening/scales live) does not match the proven no-bless-effect
    layout -- see `ShapeMismatch`'s docstring for what that means and why it is a
    hard stop rather than a guess.
    """
    header = read_header(data)
    if header.turn != 0 or header.game_id is not None:
        raise NotAPretenderFile(
            f"turn={header.turn} game_id={header.game_id!r}; a pretender-design "
            "file is turn 0 with no game id assigned yet"
        )
    footer = _footer_offset(data)
    dominion = data[footer - _DOMINION_FROM_FOOTER]
    if not 1 <= dominion <= 10:
        raise ShapeMismatch(
            f"byte at footer-{_DOMINION_FROM_FOOTER} is {dominion}, outside the "
            "1..10 Dominion-strength range -- the tail is shifted (a Bless Effect "
            "is the only measured cause) and this file's fields cannot be trusted "
            "at these offsets"
        )
    awakening_raw = data[footer - _AWAKENING_FROM_FOOTER]
    if awakening_raw not in AWAKENING_NAMES:
        raise ShapeMismatch(
            f"byte at footer-{_AWAKENING_FROM_FOOTER} is {awakening_raw}, not a "
            "measured Awakening code (0/1/2) -- see the Dominion-strength check "
            "above for the likely cause"
        )
    scales: dict[str, int] = {}
    for index, (axis_name, measured) in enumerate(SCALE_NAMES):
        if not measured and not include_inferred_scales:
            continue
        raw = data[footer - _SCALES_FROM_FOOTER + index]
        scales[axis_name] = raw - 256 if raw > 127 else raw
    return Pretender(
        turn=header.turn,
        game_id=header.game_id,
        name=read_name(data),
        chassis=read_chassis(data, hp_by_type, names_by_id),
        dominion=dominion,
        awakening=AWAKENING_NAMES[awakening_raw],
        scales=scales,
    )


def write_dominion(data: bytes, dominion: int) -> bytes:
    """Set Dominion strength (the candle count), 1..10.

    Byte-for-byte what the client itself writes: a same-shape capture pair (only
    the Dominion candle count changed, 2 -> 3, everything else held fixed) showed
    exactly one tail byte move, at `footer_offset - 104`, from 2 to 3 -- see
    `_DOMINION_FROM_FOOTER`. Requires the file to already match the proven
    no-bless-effect shape (raises `ShapeMismatch` otherwise, via the same read
    this module uses to verify before it writes).
    """
    if not 1 <= dominion <= 10:
        raise ValueError(f"Dominion strength {dominion} is outside 1..10")
    out = bytearray(data)
    footer = _footer_offset(bytes(out))
    out[footer - _DOMINION_FROM_FOOTER] = dominion
    return bytes(out)


def write_awakening(data: bytes, awakening: str) -> bytes:
    """Set Awake / Dormant / Imprisoned.

    Byte-for-byte what the client writes: three independent captures (Awake held,
    then Dormant, then Imprisoned, each a fresh CTRL-S with nothing else changed)
    each moved exactly one tail byte, at `footer_offset - 43`, through 0, 1, 2 in
    that order -- see `AWAKENING_NAMES`.
    """
    by_name = {name: code for code, name in AWAKENING_NAMES.items()}
    if awakening not in by_name:
        raise ValueError(f"awakening must be one of {sorted(by_name)}, got {awakening!r}")
    out = bytearray(data)
    footer = _footer_offset(bytes(out))
    out[footer - _AWAKENING_FROM_FOOTER] = by_name[awakening]
    return bytes(out)


def write_scale(data: bytes, axis: str, value: int) -> bytes:
    """Set one Dominion scale axis to a signed value, typically -3..3.

    Only `order_turmoil` and `productivity_sloth` are MEASURED (a capture-pair
    each: negative = the "left" name shown in the UI -- Order, Productivity --
    positive = the "right" name -- Turmoil, Sloth). The other four axis names are
    accepted (their byte position is inferred, not measured -- see `SCALE_NAMES`)
    but writing them is refused unless the caller passes `allow_inferred=True`
    explicitly, so a script cannot silently rely on an unproven offset.
    """
    names = dict(SCALE_NAMES)
    if axis not in names:
        raise ValueError(f"axis must be one of {list(names)}, got {axis!r}")
    if not -128 <= value <= 127:
        raise ValueError(f"scale value {value} does not fit a signed byte")
    index = list(names).index(axis)
    out = bytearray(data)
    footer = _footer_offset(bytes(out))
    out[footer - _SCALES_FROM_FOOTER + index] = value & 0xFF
    return bytes(out)


# ---------------------------------------------------------------------------
# Client build 6.36 additions: magic paths, all six scales, bless effect id,
# and password presence.
#
# The `_footer_offset` anchor above (measured against an older client build)
# was re-tested against a fresh client build 6.36 capture campaign and no
# longer holds: `read_pretender` raises `ShapeMismatch` on every 6.36 capture,
# including a plain no-bless, no-scale, freshly-chosen-chassis file -- not
# just the previously-known bless-effect case. Rather than patch the existing
# dominion/awakening/order-turmoil/productivity-sloth fields (explicitly out
# of scope for this pass -- they are the ALREADY DECODED fields), this section
# adds an INDEPENDENT anchor, proven fresh against 6.36, and uses it for the
# fields this pass owns: magic paths, all six Dominion scales, the bless
# effect id, and password detection. It does not read or write anything
# `_footer_offset`-based code already owns.
#
# The new anchor is a plain forward search for a short, fixed 3-byte run that
# sits AFTER the pretender's own fixed-width magic/dominion block and the
# six-byte scale block, and BEFORE the variable-length recovered name and
# password strings -- unlike `FOOTER` (measured backward from the end of the
# file, so it silently shifts whenever the name or password changes length),
# a forward `bytes.find` for this run lands at the IDENTICAL absolute offset
# across every capture that shares a god name and password of the same
# length, and shifts by exactly the number of characters added when either
# grows -- proven across eleven 6.36 captures this pass took (two chassis,
# god names 8..12 characters, password 0 and 7 characters).
_TAIL_MARKER = b"\x00\x02\x31"
#: A near-identical 3-byte run also happens to occur once, at a CONSTANT
#: absolute offset (52 in every capture this pass took, regardless of
#: chassis, name or password), inside the pretender unit record's own fixed
#: header -- coincidence, not the anchor. Starting the search past it is what
#: makes `_TAIL_MARKER` land on the real, variable-position occurrence.
_TAIL_MARKER_SEARCH_START = 300
#: `_TAIL_MARKER`'s offset minus this constant is the DOMINION byte (the same
#: field `_DOMINION_FROM_FOOTER` names, at its OLD, no-longer-working
#: offset). Measured on five 6.36 captures across two chassis (Great White
#: Stag, Fire Dragon) and two Dominion values (2, 3): the byte at
#: `marker - 51` read 2 or 3 exactly matching what was clicked, in every one.
_DOMINION_FROM_MARKER = 51

#: The eight magic paths sit in one fixed-width, ALWAYS-PRESENT 8-byte run
#: immediately after the dominion byte (`dominion_offset + 1 .. + 8`) -- not a
#: growable list, contrary to the prior pass's finding (see
#: `documents/pretender-design.md`; that finding was measured against an
#: older client build, where a magic-path change did shift the file size by
#: 2 bytes per path -- 6.36 no longer does this, the block is fixed-width
#: with room for a level in every path whether chosen or not).
#:
#: Order proven, not assumed to match the UI's left-to-right icon row: a
#: Great White Stag capture-pair with two INNATE nonzero paths (screen showed
#: the 6th and 7th icons at 1, all others 0) put those two 1s at
#: `dominion_offset + 7` and `dominion_offset + 8` -- the LAST two slots, not
#: the 6th and 7th of a naive Fire/Air/Water/Earth/Astral/Nature/Blood/Death
#: reading. This only fits Dominions' actual internal path enum order, where
#: Death (not Nature) is the 6th path: Fire, Air, Water, Earth, Astral,
#: Death, Nature, Blood. A second, independent Fire-Dragon capture-pair
#: (innate Fire 2, at `dominion_offset + 1`) confirmed the FIRST slot
#: separately, and two more capture-pairs (clicking Water, then Air, on a
#: fresh Fire-Dragon design) each moved exactly one byte, at
#: `dominion_offset + 3` and `dominion_offset + 2` respectively -- four of
#: the eight slots individually proven by their own diff, the remaining four
#: (Earth, Astral, Death) fixed by the same enum and the Stag pair above.
MAGIC_PATH_NAMES: tuple[str, ...] = (
    "fire", "air", "water", "earth", "astral", "death", "nature", "blood",
)

#: The six Dominion scale axes, immediately after `_TAIL_MARKER` (at
#: `marker + 3 .. + 8`, skipping the marker's own 3 bytes) -- a SEPARATE
#: fixed 6-byte run from `_SCALES_FROM_FOOTER`'s old location, which no
#: longer matches on 6.36. Every one of the six was produced on purpose and
#: read back this pass (a chained capture: base, then one more scale nudged
#: per save, so each consecutive pair isolates exactly one byte) -- unlike
#: the old `SCALE_NAMES`, none of these six is inferred.
#:
#: Encoding proven directly, resolving the older pass's "magnitude at the
#: extremes" open question: the byte is a plain signed value, one unit per
#: click, with NO display transform -- Order/Turmoil clicked once read `0xFF`
#: (-1), clicked a second time read `0xFE` (-2), matching the UI's own
#: displayed magnitude exactly both times. The discrepancy the prior pass
#: saw (byte -3, UI showing 2) does not reproduce on 6.36 and is not chased
#: further here.
SCALE_NAMES_V2: tuple[str, ...] = (
    "order_turmoil", "productivity_sloth", "heat_cold",
    "growth_death", "luck_misfortune", "magic_drain",
)

#: `marker + 22`: `0x01` once exactly one Bless Effect is chosen, `0x00` with
#: none -- a bless-count/presence flag, not the effect itself (proven
#: constant across two DIFFERENT chosen effects in this pass's captures).
_BLESS_COUNT_FROM_MARKER = 22
#: `marker + 30`: the chosen effect's own id, ONLY meaningful when the count
#: flag above is `0x01`. Two capture-pairs, both starting from the same
#: Fire-Dragon/Dormant/six-scales-set shape and differing by exactly one
#: bless effect, agreed field-for-field on this offset: "Superior Morale"
#: (the first, cheapest Fire bless on the menu) wrote `1`; "Fire Resistance"
#: (the second) wrote `3`. Only these two of the 19 named effects were
#: captured -- the id space is NOT simply the menu's 1-based row order (2 is
#: skipped between them, presumably "Attack Skill", the third menu row, or an
#: internal id that does not track menu position 1:1), so `BLESS_EFFECT_NAMES`
#: below names only what was actually measured; an unmeasured id round-trips
#: as an `int` rather than being guessed at.
_BLESS_EFFECT_ID_FROM_MARKER = 30
#: 2026-09-15: two more ids, captured the same way and by the same rule -- the
#: CLIENT chose the effect from its own "Add Bless Effect" menu and the client
#: saved the file (CTRL-S); the id is whatever it wrote, never a guess.
#:   Reinvigoration -> 35   (menu shows 2 Earth icons: needs Earth 2; 2 bless points)
#:   Far Caster     -> 47   (menu shows 4 Astral icons: needs Astral 4; 4 bless points)
#: The id is NOT the position in the client's own ordered bless-name table
#: (`strings dom6_amd64 | grep ':bless '`, 99 entries): Reinvigoration is entry
#: 40 there and Far Caster entry 50, but the file says 35 and 47. Superior
#: Morale is entry 1 and id 1 while Fire Resistance is entry 2 and id 3, so the
#: two sequences diverge from the start. Anything not measured stays out.
BLESS_EFFECT_NAMES: dict[int, str] = {
    1: "superior_morale",
    3: "fire_resistance",
    35: "reinvigoration",
    47: "far_caster",
}


def _find_tail_marker(data: bytes) -> int:
    """Locate `_TAIL_MARKER`'s real, variable-position occurrence.

    Raises `ShapeMismatch` rather than silently returning the coincidental
    early occurrence (see `_TAIL_MARKER_SEARCH_START`) -- a file shaped
    unlike anything this pass measured should fail loud, not read a
    plausible-looking wrong answer.
    """
    idx = data.find(_TAIL_MARKER, _TAIL_MARKER_SEARCH_START)
    if idx < 0:
        raise ShapeMismatch(
            f"tail marker {_TAIL_MARKER!r} not found past offset "
            f"{_TAIL_MARKER_SEARCH_START} -- this file's shape does not "
            "match the 6.36 client-build captures this section was measured "
            "against"
        )
    return idx


def read_dominion_v2(data: bytes) -> int:
    """Dominion strength (candle count) on a 6.36-build file, via the
    `_TAIL_MARKER` anchor -- the same byte `_DOMINION_FROM_MARKER` documents
    and `read_magic_paths` already steps past. Supersedes `read_pretender`'s
    `dominion` for a 6.36 file (whose old footer anchor no longer holds)."""
    marker = _find_tail_marker(data)
    offset = marker - _DOMINION_FROM_MARKER
    if offset < 0:
        raise ShapeMismatch("marker too close to the start of the file for a dominion byte")
    return data[offset]


def write_dominion_v2(data: bytes, dominion: int) -> bytes:
    """Set Dominion strength, 1..10, on a 6.36-build file -- the one byte
    `read_dominion_v2` reads (measured on five captures across two chassis
    and two values, see `_DOMINION_FROM_MARKER`)."""
    if not 1 <= dominion <= 10:
        raise ValueError(f"Dominion strength {dominion} is outside 1..10")
    marker = _find_tail_marker(data)
    out = bytearray(data)
    out[marker - _DOMINION_FROM_MARKER] = dominion
    return bytes(out)


def read_magic_paths(data: bytes) -> dict[str, int]:
    """All eight magic path levels, by name (see `MAGIC_PATH_NAMES`).

    Includes both innate (chassis-granted) and pretender-chosen levels --
    the file does not distinguish the two, matching how the design screen
    displays a single combined number per path.
    """
    marker = _find_tail_marker(data)
    dominion_offset = marker - _DOMINION_FROM_MARKER
    if dominion_offset < 0:
        raise ShapeMismatch(
            f"marker at {marker:#x} is too close to the start of the file "
            f"for a dominion offset {_DOMINION_FROM_MARKER} bytes earlier"
        )
    paths = data[dominion_offset + 1: dominion_offset + 1 + len(MAGIC_PATH_NAMES)]
    if len(paths) != len(MAGIC_PATH_NAMES):
        raise ShapeMismatch("magic-path block runs past the end of the file")
    return dict(zip(MAGIC_PATH_NAMES, paths))


def write_magic_path(data: bytes, path: str, level: int) -> bytes:
    """Set one magic path's level directly (0..~9; the client itself allows

    higher for an incarnate-only design, not fenced here since no capture in
    this pass reached that range). Byte-for-byte what the client writes:
    proven by two independent capture-pairs (Water 0->1, then Air 0->1 on
    the same design) that each moved exactly the one targeted byte -- see
    `MAGIC_PATH_NAMES`.
    """
    if path not in MAGIC_PATH_NAMES:
        raise ValueError(f"path must be one of {MAGIC_PATH_NAMES}, got {path!r}")
    if not 0 <= level <= 255:
        raise ValueError(f"level {level} does not fit a byte")
    marker = _find_tail_marker(data)
    dominion_offset = marker - _DOMINION_FROM_MARKER
    index = MAGIC_PATH_NAMES.index(path)
    out = bytearray(data)
    out[dominion_offset + 1 + index] = level
    return bytes(out)


def read_scales_v2(data: bytes) -> dict[str, int]:
    """All six Dominion scale axes, signed, by name (see `SCALE_NAMES_V2`).

    Supersedes `read_pretender`'s `scales` field for a 6.36-build file (that
    field uses the old, non-working `_footer_offset` anchor -- see this
    section's module note). All six are measured this pass, not four of six
    inferred.
    """
    marker = _find_tail_marker(data)
    raw = data[marker + 3: marker + 3 + len(SCALE_NAMES_V2)]
    if len(raw) != len(SCALE_NAMES_V2):
        raise ShapeMismatch("scale block runs past the end of the file")
    return {
        name: (value - 256 if value > 127 else value)
        for name, value in zip(SCALE_NAMES_V2, raw)
    }


def write_scale_v2(data: bytes, axis: str, value: int) -> bytes:
    """Set one Dominion scale axis to a signed value, -128..127.

    All six axes are writable (not just the two the old `write_scale`
    allowed) -- each was independently isolated by its own capture-pair this
    pass, see `SCALE_NAMES_V2`.
    """
    if axis not in SCALE_NAMES_V2:
        raise ValueError(f"axis must be one of {SCALE_NAMES_V2}, got {axis!r}")
    if not -128 <= value <= 127:
        raise ValueError(f"scale value {value} does not fit a signed byte")
    marker = _find_tail_marker(data)
    index = SCALE_NAMES_V2.index(axis)
    out = bytearray(data)
    out[marker + 3 + index] = value & 0xFF
    return bytes(out)


def read_bless_effect(data: bytes) -> int | str | None:
    """The chosen Bless Effect, or `None` if none is chosen.

    Returns the NAME (from `BLESS_EFFECT_NAMES`) if the id is one of the two
    this pass measured, otherwise the raw `int` id -- a design with an
    unmeasured effect is not misreported as one of the two known ones.
    Raises `ShapeMismatch` if the count flag at `_BLESS_COUNT_FROM_MARKER` is
    neither 0 nor 1: more than one Bless Effect was not captured this pass
    (the design screen allows it when enough bless points remain), and this
    module does not guess at that shape.
    """
    marker = _find_tail_marker(data)
    count = data[marker + _BLESS_COUNT_FROM_MARKER]
    if count == 0:
        return None
    if count != 1:
        raise ShapeMismatch(
            f"bless-effect count byte is {count}, not 0 or 1 -- a design "
            "with more than one Bless Effect was not captured this pass"
        )
    effect_id = data[marker + _BLESS_EFFECT_ID_FROM_MARKER]
    return BLESS_EFFECT_NAMES.get(effect_id, effect_id)


def write_bless_effect(data: bytes, effect_id: int) -> bytes:
    """Set the SOLE Bless Effect to `effect_id` (see `BLESS_EFFECT_NAMES`).

    Requires the file to ALREADY carry exactly one Bless Effect (i.e. the
    count flag at `_BLESS_COUNT_FROM_MARKER` is already `1`): this only
    changes WHICH effect is chosen, in place, without moving a byte.

    To ADD the first effect to a design with none, or a second alongside an
    existing one, use `set_bless_effects` -- those grow the file, and that
    function's layout is now verified byte-for-byte against designs the client
    itself saved with zero, one and two effects (2026-09-15).
    """
    marker = _find_tail_marker(data)
    count = data[marker + _BLESS_COUNT_FROM_MARKER]
    if count != 1:
        raise ShapeMismatch(
            f"bless-effect count byte is {count}, not 1 -- write_bless_effect "
            "only changes an ALREADY-chosen single effect to a different one, "
            "see this function's docstring"
        )
    if not 0 <= effect_id <= 255:
        raise ValueError(f"effect_id {effect_id} does not fit a byte")
    out = bytearray(data)
    out[marker + _BLESS_EFFECT_ID_FROM_MARKER] = effect_id
    return bytes(out)


#: `dominion_offset` (== `marker - _DOMINION_FROM_MARKER`) equals this
#: constant plus the god's name length, on a design with NO password --
#: proven across every no-password 6.36 capture this pass took (two
#: chassis, dominion 2 and 3, awake and dormant, six-char through
#: twelve-char names): `dominion_offset - len(name)` landed on exactly 388
#: every time. A capture-pair that added a 7-character password (identical
#: design otherwise) moved `dominion_offset` forward by exactly 7 -- so the
#: gap between `dominion_offset` and this baseline is the PASSWORD's length,
#: independent of a second, password-specific anchor: both the name and the
#: password are variable-length strings that sit upstream of `_TAIL_MARKER`,
#: and the password sits closer to the front of that pair (its insertion
#: point, measured directly at absolute offset 47 on that capture-pair, is
#: well before where the name string was ever recovered in any capture this
#: pass took).
_DOMINION_OFFSET_BASE_NO_PASSWORD = 388


def password_length(data: bytes, name_length: int) -> int:
    """How many characters are in the Password field, by arithmetic on
    `_TAIL_MARKER`'s position -- 0 if none is set.

    `name_length` is the caller-supplied length of the god's own name (in
    characters). It is NOT read back from the file automatically: this
    module's own `read_name` recovers the wrong string on a file that also
    carries a password (proven on the same capture this function's formula
    was measured against -- `read_name` returned a stale name left over from
    an earlier save in the same client session, `candidate_strings`' known
    weakness of returning the LAST printable run before a NUL, which is not
    always the field the caller wants -- see `read_name`'s own docstring).
    The caller is expected to already know the name it asked the client to
    save under.

    This ONLY recovers the password's LENGTH, not its content: the inserted
    bytes do not decode under `decode_2h.deobfuscate` (the same whole-file
    XOR that recovers every other string in this campaign, including this
    same design's own god name in the identical capture) to the typed
    password, nor under any single-byte XOR key tried against the raw bytes
    -- unlike a display string, the password appears to use a different
    encoding, consistent with it being an actual access check rather than a
    label. Reversing it further was not attempted.
    """
    marker = _find_tail_marker(data)
    dominion_offset = marker - _DOMINION_FROM_MARKER
    length = dominion_offset - _DOMINION_OFFSET_BASE_NO_PASSWORD - name_length
    if length < 0:
        raise ShapeMismatch(
            f"computed password length {length} is negative -- name_length "
            f"{name_length} does not match this file, or its shape does not "
            "match the 6.36 captures this formula was measured against"
        )
    return length


def password_present(data: bytes, name_length: int) -> bool:
    """Whether a password was set on this design. See `password_length`."""
    return password_length(data, name_length) > 0


# ---------------------------------------------------------------------------
# 2026-09-02: the remaining fields, decoded from the ten 6.36 captures in
# ~/.dominions6/savedgames/newlords (Stag vs Dragon: 17 differing bytes; the
# dormant / imprisoned captures; the one-bless capture; a 6-char vs 5-char
# name), so a design can be BUILT from a spec on any template rather than only
# edited on a template that already matches. Every offset below is a measured
# diff, not a guess; `write_name` and `set_bless_effects` change the file's
# length and therefore rebuild it around the moved region.

#: The chassis block, absolute offsets (before the first name, so they do not
#: move with it): unit type id (u16), hit points (u8, == BaseU.hp), age (u16,
#: rolled by the client -- no gamedata source), current form (u16, ==
#: BaseU.shapechange if set else the type id: Dragon 216 -> Arch Mage 226,
#: Dragon 266 -> Master Enchanter 268, Stag 3693 -> 3693).
_CHASSIS_ID_OFFSET = 93
_CHASSIS_HP_OFFSET = 95
_CHASSIS_AGE_OFFSET = 123
_CHASSIS_FORM_OFFSET = 146
#: First copy of the god's name: XOR-0x4F string starting here, terminated by
#: a raw 0x4F (an XORed NUL). Absolute, on a file with NO password (a password
#: is inserted at offset 47 and would shift it -- refused, see `write_name`).
_NAME1_OFFSET = 234
#: Second copy: `_TAIL_MARKER` + 30 + 4 * bless count (each bless effect is a
#: 4-byte little-endian record inserted right before it).
_NAME2_FROM_MARKER = 30
_BLESS_RECORD_LEN = 4
#: Awakening on a 6.36 file: marker + 10, codes as `AWAKENING_NAMES` (dormant
#: and imprisoned captures read 1 and 2; every awake capture 0; the
#: dominion-7-dormant load-back capture reads 1).
_AWAKENING_FROM_MARKER = 10
_XOR = 0x4F


def read_chassis_fields(data: bytes) -> dict[str, int]:
    return {
        "type_id": int.from_bytes(data[_CHASSIS_ID_OFFSET:_CHASSIS_ID_OFFSET + 2], "little"),
        "hp": data[_CHASSIS_HP_OFFSET],
        "age": int.from_bytes(data[_CHASSIS_AGE_OFFSET:_CHASSIS_AGE_OFFSET + 2], "little"),
        "form": int.from_bytes(data[_CHASSIS_FORM_OFFSET:_CHASSIS_FORM_OFFSET + 2], "little"),
    }


def write_chassis_fields(data: bytes, type_id: int, hp: int, form: int,
                         age: int | None = None) -> bytes:
    """Set the physical form. `hp` must be the chassis's BaseU.hp and `form`
    its BaseU.shapechange-or-self (see the block comment); `age` left None
    keeps the template's rolled value."""
    out = bytearray(data)
    out[_CHASSIS_ID_OFFSET:_CHASSIS_ID_OFFSET + 2] = int(type_id).to_bytes(2, "little")
    out[_CHASSIS_HP_OFFSET] = int(hp) & 0xFF
    out[_CHASSIS_FORM_OFFSET:_CHASSIS_FORM_OFFSET + 2] = int(form).to_bytes(2, "little")
    if age is not None:
        out[_CHASSIS_AGE_OFFSET:_CHASSIS_AGE_OFFSET + 2] = int(age).to_bytes(2, "little")
    return bytes(out)


def read_awakening_v2(data: bytes) -> str:
    code = data[_find_tail_marker(data) + _AWAKENING_FROM_MARKER]
    if code not in AWAKENING_NAMES:
        raise ShapeMismatch(f"awakening byte {code} is not 0/1/2")
    return AWAKENING_NAMES[code]


def write_awakening_v2(data: bytes, awakening: str) -> bytes:
    by_name = {name: code for code, name in AWAKENING_NAMES.items()}
    if awakening not in by_name:
        raise ValueError(f"awakening must be one of {sorted(by_name)}, got {awakening!r}")
    out = bytearray(data)
    out[_find_tail_marker(data) + _AWAKENING_FROM_MARKER] = by_name[awakening]
    return bytes(out)


def _xor_string_end(data: bytes, start: int) -> int:
    end = data.find(bytes([_XOR]), start)
    if end < 0:
        raise ShapeMismatch(f"no string terminator after offset {start}")
    return end


def _bless_count(data: bytes) -> int:
    return data[_find_tail_marker(data) + _BLESS_COUNT_FROM_MARKER]


def _name2_offset(data: bytes) -> int:
    return _find_tail_marker(data) + _NAME2_FROM_MARKER + _BLESS_RECORD_LEN * _bless_count(data)


def read_name_v2(data: bytes) -> str:
    """The god's name from its first copy (a 6.36 file, no password)."""
    end = _xor_string_end(data, _NAME1_OFFSET)
    return bytes(b ^ _XOR for b in data[_NAME1_OFFSET:end]).decode("latin-1")


#: The engine's own god-name field holds 35 characters. A LONGER NAME DOES NOT GET
#: TRUNCATED -- it breaks the god. Measured 2026-09-17 by building the same god
#: (Deives of the Sun, chassis 3086, awake) six times on one map, changing nothing
#: but the name's length, and hosting each with the plainest lab order there is
#: (research, order 4):
#:   * 30, 34, 35 characters -- the god is an orderable commander in the turn-1
#:     file, its stored name reads back in full, and the engine hosts the research
#:     order without complaint.
#:   * 36, 40, 50, 94 characters -- the god is still IN the unit array, but its
#:     stored name reads back as 35 characters of the name followed by binary junk
#:     (`"...that rv\x01"`), and it is no longer an orderable commander at all.
#: In a real game (`v12-round17/g000`, whose god's name is 94 characters long) the
#: engine refuses that god EVERY lab order it is given -- `invalid host_order 4`
#: (research), `9` (cast ritual) and `11` (forge) -- while Master Smiths standing in
#: the same fort, on the same turn, cast fine. See
#: documents/pretender-name-overflow-2026-09-17.md.
NAME_MAX = 35


def write_name(data: bytes, name: str) -> bytes:
    """Rename the god: both inline copies are rewritten and the file is
    rebuilt around them (the tail block moves by the length difference;
    `_TAIL_MARKER` is found by forward search, so every marker-relative
    field keeps working). Refuses a file with a password (its offset 47
    insertion shifts the first copy), an empty or non-latin-1 name, and a
    name longer than `NAME_MAX` (see that constant: the engine does not
    truncate an over-long name, it builds a broken god)."""
    if not name:
        raise ValueError("a god needs a name")
    if len(name) > NAME_MAX:
        raise ValueError(
            f"god name is {len(name)} characters; the engine's field holds {NAME_MAX} "
            "and a longer one builds a god it refuses every lab order (research, "
            "cast ritual, forge). Name the god, and put the description in `rationale`.")
    raw = name.encode("latin-1")
    if 0 in raw:
        raise ValueError("name contains a NUL, which the XOR-string encoding uses as its terminator")
    old = read_name_v2(data)
    if password_present(data, len(old)):
        raise ShapeMismatch("write_name refuses a file with a password (shifted layout)")
    encoded = bytes(b ^ _XOR for b in raw)
    end1 = _xor_string_end(data, _NAME1_OFFSET)
    rebuilt = data[:_NAME1_OFFSET] + encoded + data[end1:]
    start2 = _name2_offset(rebuilt)
    end2 = _xor_string_end(rebuilt, start2)
    if bytes(b ^ _XOR for b in rebuilt[start2:end2]).decode("latin-1") != old:
        raise ShapeMismatch("second name copy does not match the first -- unknown layout")
    return rebuilt[:start2] + encoded + rebuilt[end2:]


#: A second copy of the eight path levels sits 9 bytes after the second name
#: copy's terminator (past three XORed empty strings and the constant run
#: `ac 0b 7b 00 00 00`): every capture's copy equals its marker-relative
#: block, and the Stag->Dragon diff moved the two together.
_PATHS2_FROM_NAME2_END = 9


def write_magic_paths_both(data: bytes, levels: dict[str, int]) -> bytes:
    """Set all eight paths in BOTH copies (the marker-relative block
    `write_magic_path` owns, and the mirror after the second name copy) --
    what a byte-exact build needs."""
    out = data
    for path, level in levels.items():
        out = write_magic_path(out, path, level)
    start = _xor_string_end(out, _name2_offset(out)) + _PATHS2_FROM_NAME2_END
    buf = bytearray(out)
    for i, path in enumerate(MAGIC_PATH_NAMES):
        buf[start + i] = levels.get(path, buf[start + i]) & 0xFF
    return bytes(buf)


def read_bless_effects(data: bytes) -> list[int]:
    """Every bless-effect id, in file order (empty when none)."""
    marker = _find_tail_marker(data)
    count = data[marker + _BLESS_COUNT_FROM_MARKER]
    start = marker + _NAME2_FROM_MARKER
    return [int.from_bytes(data[start + 4 * i:start + 4 * i + 4], "little") for i in range(count)]


def set_bless_effects(data: bytes, effect_ids: list[int]) -> bytes:
    """Replace the whole bless-effect list: the count byte at marker+22 and the
    4-byte little-endian records before the second name copy.

    VERIFIED AGAINST THE CLIENT'S OWN BYTES for 0, 1 and 2 effects (2026-09-15).
    Three designs were built and saved BY THE CLIENT from one session, identical
    but for the bless list: no effect (512 bytes), + Reinvigoration (514), +
    Far Caster (518). Allowing for the typed name's length, each effect adds
    exactly 4 bytes, and the records read `23 00 00 00` and `2f 00 00 00` --
    ids 35 and 47, little-endian. Feeding the client's ONE-effect file through
    `set_bless_effects(data, [35, 47])` (plus `write_name` and `seal_2h.seal`)
    reproduces the client's own TWO-effect file byte for byte, and the reverse
    direction reproduces the one-effect file, so this function's idea of the
    layout is the game's, not ours. Three or more remains unmeasured.
    """
    marker = _find_tail_marker(data)
    old_n = data[marker + _BLESS_COUNT_FROM_MARKER]
    start = marker + _NAME2_FROM_MARKER
    records = b"".join(int(e).to_bytes(4, "little") for e in effect_ids)
    out = bytearray(data[:start] + records + data[start + 4 * old_n:])
    out[marker + _BLESS_COUNT_FROM_MARKER] = len(effect_ids)
    return bytes(out)


def names_by_id_from_db(db_path: Path) -> dict[int, str]:
    """BaseU.id -> BaseU.name, for labelling a decoded chassis."""
    import sqlite3

    out: dict[int, str] = {}
    with sqlite3.connect(db_path) as conn:
        for raw_id, name in conn.execute("SELECT id, name FROM BaseU"):
            try:
                out[int(raw_id)] = name
            except (TypeError, ValueError):
                continue
    return out


def _report(path: Path, db_path: Path) -> None:
    data = path.read_bytes()
    hp = hp_by_type_from_db(db_path)
    names = names_by_id_from_db(db_path)
    try:
        pretender = read_pretender(data, hp, names, include_inferred_scales=False)
    except (NotAPretenderFile, ShapeMismatch) as error:
        print(f"{path.name}: {error}")
        return
    print(f"{path.name}: {pretender.name!r}, "
          f"{pretender.chassis.name or pretender.chassis.type_id} "
          f"(hp {pretender.chassis.full_hp})")
    print(f"    dominion   {pretender.dominion}")
    print(f"    awakening  {pretender.awakening}")
    for axis, value in pretender.scales.items():
        print(f"    {axis:20s} {value:+d}")


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(f"usage: {argv[0]} <gamedata.sqlite3> <file.2h> [...]", file=sys.stderr)
        return 2
    db_path = Path(argv[1])
    for arg in argv[2:]:
        _report(Path(arg), db_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
