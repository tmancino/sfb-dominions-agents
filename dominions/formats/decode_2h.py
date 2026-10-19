#!/usr/bin/env python3
"""Decode what is known of the Dominions 6 `.2h` (player orders) container.

Scope: header fields and the obfuscated string table. The per-unit order
records are NOT decoded — see documents/2h-format.md for what is still open.

Determined by measurement over the corpus in samples/2h, not from any
published spec (none exists). Research use only.
"""
from __future__ import annotations

import struct
import sys
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"DOM"
MAGIC_OFFSET = 3
#: Every byte of the file is XORed with this; 0x4F therefore reads as NUL.
STRING_XOR = 0x4F
#: Exact measured header prefixes; engine 6.36 uses word 637, 6.37 uses 638.
HEADER_CONST = (513, 17412, 19791, 37070, 2, 637, 0)
# 6.37: native three-force orders/host/rosters/summaries verified 2026-09-09.
MEASURED_HEADERS = frozenset({HEADER_CONST, (513, 17412, 19791, 37070, 2, 638, 0)})
TURN_WORD = 7
GAME_ID_WORD = 11
HEADER_WORDS = 12
#: Written into the game-id slot before the game has an id assigned.
GAME_ID_UNASSIGNED = 0xFFFF


class NotA2hFile(Exception):
    """The bytes do not carry the `.2h` magic."""


@dataclass(frozen=True)
class Header:
    turn: int
    game_id: int | None  # None while the game has no id yet
    known_build: bool  # False if the constant words differ from our corpus


def read_header(data: bytes) -> Header:
    if len(data) < HEADER_WORDS * 2:
        raise NotA2hFile(f"file is {len(data)} bytes, shorter than the header")
    if data[MAGIC_OFFSET:MAGIC_OFFSET + len(MAGIC)] != MAGIC:
        raise NotA2hFile(f"no {MAGIC!r} magic at offset {MAGIC_OFFSET}")
    words = struct.unpack_from(f"<{HEADER_WORDS}H", data)
    game_id = words[GAME_ID_WORD]
    return Header(
        turn=words[TURN_WORD],
        game_id=None if game_id == GAME_ID_UNASSIGNED else game_id,
        known_build=words[:len(HEADER_CONST)] in MEASURED_HEADERS,
    )


def deobfuscate(data: bytes) -> bytes:
    """Undo the whole-file XOR. Text becomes readable; NULs become 0x4F."""
    return bytes(b ^ STRING_XOR for b in data)


def candidate_strings(data: bytes, min_len: int = 4) -> list[str]:
    """Heuristically recover text fields from the deobfuscated bytes.

    A stored string ENDS at raw 0x4F, which deobfuscates to NUL; the slack
    inside a fixed-width field is raw 0x00, which deobfuscates to "O". String
    STARTS are not self-delimiting — a field may butt up against binary with no
    separator — so this returns the maximal printable run before each NUL, which
    can carry a few leading junk characters. It is a recovery aid, not a parser:
    only the order records (still undecoded) give exact field boundaries.
    """
    plain = deobfuscate(data)
    out = []
    for end in (i for i, b in enumerate(plain) if b == 0x00):
        start = end
        while start > 0 and 0x20 <= plain[start - 1] <= 0x7E:
            start -= 1
        run = plain[start:end].lstrip(b"O")  # raw 0x00 padding
        if len(run) >= min_len:
            out.append(run.decode("ascii"))
    return out


#: A unit record carries its BaseU type id immediately followed by its full HP.
#: That pair is the anchor: HP is redundant with the game data, so requiring the
#: two to agree turns the static tables into an oracle and rejects coincidences.
UNIT_TYPE_TO_HP_GAP = 2


def find_units(data: bytes, hp_by_type: dict[int, int]) -> list[tuple[int, int]]:
    """Locate unit records as (offset, type_id), in file order.

    `hp_by_type` maps a BaseU unit id to its full hit points; build it from
    gamedata.sqlite3. Only types with positive HP are usable as anchors.
    """
    hits = []
    for off in range(len(data) - UNIT_TYPE_TO_HP_GAP - 2):
        type_id = struct.unpack_from("<H", data, off)[0]
        full_hp = hp_by_type.get(type_id)
        if not full_hp:
            continue
        if struct.unpack_from("<H", data, off + UNIT_TYPE_TO_HP_GAP)[0] == full_hp:
            hits.append((off, type_id))
    return hits


#: A unit record is fixed-width; the array is contiguous, so real records all sit on
#: one 173-byte lattice. `find_units` scans every offset and so also returns stray
#: coincidences; the lattice is what separates the array from those.
RECORD_STRIDE = 173
#: Offsets WITHIN a unit record.
RECORD_INSTANCE_ID = 0      # uint16, sequential within a squad
RECORD_SQUAD_ID = 28        # uint32; NO_SQUAD for a commander
RECORD_TYPE_ID = 32         # uint16, a BaseU.id
RECORD_PROVINCE = 36        # uint16, the province the unit is IN (see docs)
#: uint8, the OWNING nation's id -- measured 2026-09-02 on a turn-1 master file:
#: equals the capital's owner for every unit in every nation's capital, 0 for
#: independents. This is what makes a unit "Ulm's" -- never the province it
#: stands in and never what a scout reports.
RECORD_NATION = 64
#: A .trn is fog-limited: a unit whose exact location the reader cannot see carries an
#: out-of-range marker here (e.g. 1989, 0xFFF9) rather than a real 1..~MAX province id.
MAX_PLAUSIBLE_PROVINCE = 1500
#: Written into the squad slot of a unit that belongs to no squad -- i.e. a commander.
NO_SQUAD = 0xFFFFFFFF
#: A commander's order block holds this many squad slots, at iid+4, +8, ... Each holds
#: a squad id, or NO_SQUAD when the slot is empty.
COMMANDER_SQUAD_SLOTS = 5
#: The commander block's battle-setup region: five arrays of one byte per squad slot,
#: plus the commander's own four bytes wedged between them. Squad in slot `i` reads
#: index `i` of each array. All measured against the real client -- see
#: documents/2h-format.md for the captures.
SQUAD_X = 176        # signed: offset in battlefield squares from the default spot
SQUAD_Y = 181        # signed
SQUAD_ORDER = 186    # a SQUAD_ORDERS code
SQUAD_TARGET = 191   # a TARGETS code
COMMANDER_X = 196    # the commander's OWN position, not an array
COMMANDER_Y = 197
COMMANDER_ORDER = 198
COMMANDER_TARGET = 199
SQUAD_FORMATION = 200  # a FORMATIONS code

#: ONE battle-order enum, shared by squads and commanders -- `attack` is 1 and
#: `retreat` is 7 for both; the two dialogs simply offer different subsets of it.
#: These are not the order the options appear in, and the gaps are real. Codes 8, 12
#: and 14 were written into a file and the client displayed no order at all for them.
BATTLE_ORDERS = {
    0: "none", 1: "attack", 2: "fire", 3: "fly attack", 4: "guard commander",
    5: "spells", 6: "hold and attack", 7: "retreat", 9: "fire and keep distance",
    10: "stay behind troops", 11: "hold and fire", 13: "advance and spells",
}
TARGETS = {
    0: "none", 2: "enemy archers", 3: "enemy cavalry", 4: "enemy fliers",
    5: "closest enemy", 8: "large enemy monsters", 9: "rearmost enemies",
}
FORMATIONS = {0: "box", 1: "line", 2: "sparse line", 3: "skirmish", 4: "double line"}


def describe(code: int, names: dict[int, str]) -> str:
    """Name a code, or say plainly that we never measured it."""
    return names.get(code, f"unmeasured code {code}")


#: The commander's MAP order -- what he does this turn on the strategic map, as opposed
#: to the battle-setup region above (which only governs a fight once one starts). It is
#: three fields in the commander's order block, all offset from its uint32 instance id:
MOVE_ORDER_TYPE = 164  #: a MOVE_ORDERS code (byte)
MOVE_DEST = 116        #: destination province id (uint16); 0 when the order needs none
MOVE_SALT = 150        #: uint16 re-randomized every save -- NOISE, not part of the order

#: The map-order enum at MOVE_ORDER_TYPE. Measured two ways and they agree:
#:   * live differential capture through the client on turn-2 Ulm (the Berthold
#:     captures in documents/2h-format.md): defend=0, patrol province=3, blood hunt=8,
#:     become prophet=10; a no-op control read back 0.
#:   * the sample corpus, where march=1 carries a real destination for many commanders
#:     across C'tis, Kailasa and Ulm, and code 3 recurs (= patrol).
#: sneak=2 is from the earlier single client capture that first found this field (an
#: operator sneak-moved a pretender); it is not re-confirmed here. Codes 4, 20, 50 and
#: 85 occur in the corpus but were never produced on purpose, so they stay unnamed --
#: naming one would turn a guess into data for everything downstream.
#:
#: A hosted sweep of every byte 0..60 (+85) on one army leader (documents/
#: order-vocabulary.md) added no names but settled behaviours: 46 and 47 also RELOCATE
#: the commander to a destination (real movement orders, but the variant vs plain move
#: is unproven); 5/20/33/50 are real PARAMETERIZED orders that CRASHED the host on a
#: bad argument (engine tokens `train`, `kdv`, `u2c`, `entersite` -- code 50 misread
#: MOVE_DEST as a site id). None are named -- a crash is not an executed effect, and a
#: relocation cannot tell a move from a move-and-patrol. They stay OUT of the dict, so
#: write_move_order still rejects them; that is the guard, not an oversight.
#:
#: A second hosted sweep on the mage substrate (a Middle-Era Ulm game with a caster,
#: an army leader and a Spy; documents/magic-stealth-orders.md) added no names either,
#: but it earned two things. First, sneak=2 is now HOSTED-PROVEN, not just a lone client
#: capture: code 2 relocated the stealth-60 Spy (iid 1688) from province 29 to 23 (twice,
#: deterministic) while the SAME code left the non-stealthy army leader and the caster on
#: 29 -- and the army leader marches on code 1, so it is not that it cannot move. A code
#: that relocates only the stealthy commander is sneak. Second, the crash codes read their
#: argument at MOVE_DEST (+116): entersite=50 and train=5 host cleanly on a small valid arg
#: there (0/1/2/7/8) and CRASH on an out-of-range one (23/100/999), so +116 is a generic
#: order-argument field, not only a march destination. No MAGIC order earned a name: a
#: turn-1 god has 0 research, so no Air ritual can COMPLETE, and every magic effect we can
#: reach lands in stored state the reader is blind to (gems, research, sites) -- decoding
#: those needs the stored-state read, not another host. So the dict is unchanged here too.
#:
#: A THIRD hosted sweep (documents/magic-holy-verbs.md) re-ran the byte sweep on the same
#: Ulm caster now that the stored-state read (trn_nation) is closed, watching the Research
#: field instead of only province/VP. It earned ONE new name. research=4 is WRITE-PROVEN:
#: code 4 on the Air-2 god raised Ulm's Research field from raw 50 to raw 63 on EVERY host
#: (10/10), while a plain hold left it at 50 (12/12) AND the SAME code 4 on a non-mage
#: commander left it at 50 (4/4) -- so it is the caster researching, not a generic bump. It
#: is parameterless (no destination; the school priority is a nation setting, undecoded).
#: No other verb was earned: the only Ulm caster is a research-penalized god (researchbonus
#: -8) so no ritual can COMPLETE and no summon appears; there is no priest in the roster
#: (every commander holy 0) so preach/blood-sacrifice cannot be actuated; and become-prophet
#: (code 10) fires but its only readable landing spot, nation Dominion, does not separate
#: from the random per-turn dominion spread on this 1-province nation (mean delta 0.0 at
#: N=15, permutation p=0.50), so it stays READ-ONLY, not promoted. Code 45 deterministically
#: zeroes recurring gem income (5->0, 6/6) but its identity is unproven, so it stays OUT --
#: a guessed name would poison everything downstream.
#:
#: A FOURTH sweep (documents/developed-nation-verbs.md) finally reached a DEVELOPED,
#: priest-and-mage seat -- Middle-Era Pythium (nation 56), played forward to research ~41
#: with Theurg mages (Astral) and Battle Deacon priests -- by flipping it AI->human in a
#: turn-8 ftherlnd (no reseal; ftherlnd has no seal) and BIRTHING its orders file with the
#: GUI client. The birthed `.2h` round-trips our own seal byte-for-byte (seal_2h reproduces
#: the client's checksum), so an edited-then-resealed order is engine-accepted. This let us
#: NAME verbs the authoritative way: drive the client's own order menu to set a named order,
#: then read the byte it wrote at MOVE_ORDER_TYPE. Four verbs were captured this way and
#: every one hosts cleanly (engine-accepted) on the fixed Pythium start:
#:   * empowerment = 5, arg at MOVE_DEST (+116) is a PATH INDEX (0=Fire,1=Air,2=Water,
#:     3=Earth,4=Astral,5=Death,6=Nature,7=Glamour,8=Blood). This RESOLVES the earlier
#:     crash-code 5 ("train"): it crashed on out-of-range +116 (23/100/999) because +116 is
#:     a path index; with a valid path (astral=4) it hosts and spends the pearls.
#:   * preach the teachings of god = 6 (a HOLY verb, set on a Battle Deacon priest).
#:   * search magic sites (auto) = 85 -- RESOLVES the unnamed corpus code 85.
#:   * blood hunt = 8 -- re-confirmed on a real priest (already in the dict from a Berthold
#:     client capture; a developed priest sets the identical byte).
#: These are named by the client (the authoritative order-writer) AND engine-accepted -- the
#: SAME evidence standard that put blood hunt=8 and become prophet=10 in this dict. Their
#: EFFECT is fire-but-invisible on a one-turn host: Dominion wanders (114-135 raw) so preach
#: cannot be effect-graded here either; empower/blood-hunt spend gem STOCK and site-search's
#: found-site income lands later, none of which the recurring-income field shows. research=4
#: is re-confirmed on Pythium (hold 415 raw; three Astral mages studying -> 454; a non-mage
#: given byte 4 adds nothing). STILL OUT, for named reasons: cast ritual (no ritual spell is
#: researched/castable), forge item (no Construction research, so no item is forgeable) and
#: alchemy (Convert-Gems dialog reachable, per-row conversion click not landed) were not
#: captured; code 45 zeroes gem income on Pythium too (8->0, 2/2) but is still unnamed.
#: Empowerment's path arg is documented, not wired into MOVE_ORDERS_WITH_DESTINATION, which
#: is only for a province destination.
#:
#: A FIFTH sweep (documents/province-orders.md) targeted the PROVINCE section instead of a
#: commander's magic. Construct Building turned out to live in the SAME commander order
#: block as move/research/preach: a fresh baseline copy of `pythium_substrate`, driven
#: through the client to give the Battle Deacon Dementius (province 42, "Forbidden Forest")
#: the order "Build temple" and end the turn, changed exactly MOVE_ORDER_TYPE (19) and
#: MOVE_DEST (cleared to 0) in Dementius's block -- nothing else in the file moved besides
#: the per-launch header noise already known from every prior sweep. Written back by hand
#: into a NEVER-hosted copy of the same baseline, resealed with our own `seal_2h`, and
#: hosted headlessly with no client involved: the engine accepted it on every trial (no
#: crash/hang). `.trn` file size turned out NOT to be a usable oracle here -- three repeat
#: hosts of the identical order varied from 111548 to 163984 bytes (unrelated combat/event
#: randomness dwarfs any building-record delta), so this stays a NAMED, engine-accepted verb
#: rather than an independently effect-graded one; the province-building interior is not
#: decoded, so nothing yet reads "a temple is here" back out of a `.trn` headlessly. The
#: client's own next screen DID show a Temple icon added to Forbidden Forest's Buildings &
#: Sites and the 600-gold cost deducted immediately -- real evidence, just not a headless one.
#: Only Build Temple was captured on this substrate:
#: Palisades (a fort) needed 1000g against a 958g treasury and Build Lab was greyed out
#: (already present at every commander-holding province this campaign reached), so fort and
#: lab remain UNDECODED -- not guessed.
#: A SIXTH sweep (documents/commander-orders-complete.md) worked the client's own order
#: MENU end to end on the same developed Pythium seat, one labelled item at a time, and
#: read back the byte the client wrote. It is the largest single addition this campaign has
#: made, and it also RESOLVES two codes that had defeated three earlier sweeps:
#:   * 20 was the `kdv: bad f` crash code. It is CONSTRUCT FORT ("Build Palisades"), and its
#:     argument at MOVE_DEST (+116) is a FORT TYPE id, not a province -- "bad f" is the
#:     engine rejecting a bad fortification type. Palisades = 1 is the one type captured.
#:   * 45 was the unnamed code that deterministically zeroed recurring gem income (Ulm 5->0,
#:     Pythium 8->0). It is DEMOLISH LAB. The gem income falls to 0 because a demolished
#:     laboratory takes the province's magic sites out of production -- the client's own
#:     Buildings & Sites panel showed Laboratory removed and both sites greyed out.
#: New codes, every one set through the client's labelled menu item and then re-hosted from
#: a hand-written, self-sealed copy with NO client involved:
#:   *  7 = search for magic sites (the MANUAL item; 85 remains the "(auto)" one). The
#:          engine's own turn report named it: "Dementius the Battle Deacon has searched
#:          Forbidden Forest".
#:   * 18 = construct building -> build lab. No argument.
#:   * 19 = construct building -> build temple (already in the dict; unchanged).
#:   * 20 = construct building -> build fort. Argument at +116 = fort type (palisades = 1).
#:   * 30 = pillage. Engine report: "Vulcanus has pillaged in Pythium. 3700 people were
#:          killed and 367 [gold taken]"; the province panel moved population 38060->34190
#:          and unrest 12->98.
#:   * 44 = demolish fort. HEADLESS-EFFECT-VERIFIED: hand-written and self-sealed, the fort
#:          count in the engine's own score dump reads 0 where a hold control reads 1 (2/2).
#:   * 45 = demolish lab. HEADLESS-EFFECT-VERIFIED: recurring gem income reads 0 where a
#:          hold control reads 8 (2/2).
#:   * 47 = attack current province. This NAMES the second unnamed "mover" from the first
#:          sweep. Its +116 is a province id: the client wrote the commander's OWN province
#:          (a stealthy scout breaking cover to attack where he hides), while the first
#:          sweep saw the same code carry a NEIGHBOUR and relocate the commander. So the
#:          field is a province, and the client's "Current" reflects the argument it chose.
#:   * 48 = assassinate enemy commander. Engine report: "Annius tried to assassinate
#:          Ayphelon the Wizard of Dark Arts."
#:   * 73 = wait ("Wait will prevent the unit from being selected when pressing (n)").
#:   * 74 = hide and wait (the stealthy commander's form of 73).
#:   * 86 = grand communion ("Act as slave in a grand communion for a month").
#: Also settled, and worth not re-walking: ALCHEMY is NOT a map order at all. The Convert
#: Gems dialog is an IMMEDIATE nation-level transaction -- clicking a gem row moved the
#: stock (44 astral pearls -> 34, air gems 23 -> 28) and left the mage's order byte on
#: whatever it already was. There is likewise no combined "move and patrol": choosing Patrol
#: Province CLEARS a set move destination, and the "Move" list item is inert (movement is
#: the right-click gesture). "Hide" is not its own code -- it is the client's label for
#: sneak (2) with no destination.
#:
#: A SEVENTH sweep (documents/cast-forge.md) finally reached a mage with a REAL castable
#: ritual: a fresh Middle-Era Ulm caster (Haxamanish, the Celestial Gryphon, Air path 2 --
#: the same commander `magic-holy-verbs.md` first proved `research=4` on) was steered
#: headlessly, no client involved, by writing the NATION-level research queue (see
#: `nation_orders.append_research_priority`) to Conjuration only and re-hosting the SAME
#: `.2h` (orders persist turn-to-turn with no resubmission -- proven here across 100+
#: consecutive headless hosts) until Conjuration reached level 4. The client's own Cast
#: Ritual Spell dialog then listed real summons ("Summon Wyverns", "Summon Storm Drake",
#: "Summon Gryphons") instead of the single global ritual ("Call of the Winds") it showed at
#: level 3. Selecting "Summon Wyverns" (spells.id=967 in gamedata.sqlite3; Conjuration
#: level 4, Air path level 1, 3 air gems) and ending the turn wrote order=9 at
#: MOVE_ORDER_TYPE and 967 at MOVE_DEST (+116) into Haxamanish's block -- read back
#: directly, byte for byte, no diff needed since the destination field is not otherwise
#: written by any known order. The engine executed it: its own turn report read "Haxamanish
#: has cast Summon Wyverns", the SAME evidence standard already used for pillage (30) and
#: assassinate (48) in this dict. The summoned Wyverns are squad members, not commanders, so
#: `trn_commanders` (which only surfaces commanders) cannot show them separately -- the
#: engine's own report is the effect proof here, same as for those two codes.
#:   * 9 = cast ritual spell. Argument at MOVE_DEST is a SPELL id from the `spells` table
#:     (gamedata.sqlite3) -- see MOVE_ORDERS_WITH_SPELL_ARG and `write_cast_ritual_spell`.
#:     Only 967 (Summon Wyverns) is engine-verified end to end; the FIELD's meaning (a
#:     `spells.id` value) is proven by this one capture the same way a province id or a
#:     path index is proven by one capture elsewhere in this dict -- `write_cast_ritual_spell`
#:     still refuses any id absent from `spells` rather than trusting an arbitrary integer.
#: FORGE MAGIC ITEM and ALCHEMY-as-an-order stayed OUT of this dict on the same sweep, for
#: specific reasons, not for lack of trying:
#:   * Forge needs Construction research at some level > 0. This substrate's queue was
#:     re-pointed at Construction (school 3) alone and it accrued research at the SAME rate
#:     Conjuration had (roughly +14 raw/turn) for 90+ turns -- so an off-path caster is NOT
#:     zero-rated for an unrelated school, contrary to what a shorter probe suggested. What
#:     killed the attempt was combat: Ulm's undefended, unreinforced one-province capital was
#:     besieged by an AI neighbour partway through (turn report: "We are under siege in Ulm,
#:     but the enemy cannot harm our walls"), which halted research outright (flat research
#:     total across 20+ further hosts with the SAME order/queue that had been climbing every
#:     turn until then), and the siege eventually killed Haxamanish outright ("Haxamanish, God
#:     of Ulm has been permanently vanquished") before Construction reached level 1 (raw 1568,
#:     under half of what level 4 Conjuration needed). No Forge Magic Item order byte is
#:     recorded here -- a guessed code is exactly what this dict refuses to carry.
#:   * Alchemy is RE-CONFIRMED as not a map order (see the note above this sweep): the
#:     Convert Gems dialog moved 2 Astral Pearls -> 1 Air gem immediately on click, with
#:     Haxamanish's order byte untouched by it. BOTH DIRECTIONS behave that way: every
#:     gem row has two click targets, and the right-hand one is the reverse conversion
#:     (`(E) Convert two earth gem to one astral pearl`, captured earth 40 -> 34 against
#:     pearls 1 -> 4 over three clicks, with the commander block still decoding to
#:     order=0 afterwards). The sweeps before it only ever clicked the LEFT icon, so
#:     "no reverse row" was an untested generalisation -- see documents/cast-forge.md,
#:     "the dialog has TWO arrows per row".
#:
#: An EIGHTH sweep (documents/commander-verbs-wave4.md) closed FORGE MAGIC ITEM, the one
#: item the SEVENTH sweep's cast-forge.md left as "an expectation, not a finding". The
#: substrate was a copy of `marignon_seduction_substrate` (documents/commander-orders-
#: remaining.md's turn-9 Marignon/Ulm game), played three more turns forward through this
#: sweep's own client sessions -- and by that point Marignon's research queue had, by
#: chance of how it played forward, already put Construction at level 1 (the Magic
#: Research screen read "Construction: level 1" outright, no headless grind needed this
#: time). Nerbune, a plain Inquisitor with an innate Fire path (no
#: Construction path of his own -- confirming again that a caster's OWN paths do not gate
#: which school he benefits from, same finding as the SEVENTH sweep), was given the Forge
#: Magic Item order. The dialog's "Trinkets" category offered exactly one item; selecting it
#: and ending the turn wrote order=11 at MOVE_ORDER_TYPE and 1 at MOVE_DEST (+116) into his
#: block -- read back directly from the client-birthed `.2h`, byte for byte, before that
#: `.2h` was ever hosted. BaseI.id=1 in gamedata.sqlite3 is "Fire Sword" (constlevel=1,
#: mainpath=F, mainlevel=1), matching the client's own "Forge Fire Sw..." order label
#: exactly. Hosting the captured order (engine-accepted, no crash/hang) spent exactly 5 fire
#: gems -- the nation's fire gem stock read 55 immediately after selecting the item (60 - 5)
#: and 59 the following turn once that turn's +4 recurring income landed -- the SAME
#: evidentiary standard (an exact, arithmetic-matched stock change) already used for
#: empowerment and blood hunt's gem spends.
#:   * 11 = forge magic item. Argument at MOVE_DEST is a `BaseI.id` value (gamedata.sqlite3)
#:     -- see MOVE_ORDERS_WITH_ITEM_ARG and `write_forge_magic_item`. Only 1 (Fire Sword) is
#:     engine-verified end to end; the FIELD's meaning (a `BaseI.id` value) is proven by this
#:     one capture the same way cast ritual spell's spell id was proven by one capture.
#: The SAME eighth sweep also closed SEDUCE ENEMY COMMANDER, reusing `marignon_seduction_
#: substrate` (documents/commander-orders-remaining.md left this substrate with three
#: recruited Troubadours and no enemy commander in reach). One Troubadour (Giles, iid 831)
#: was sneak-marched two provinces from Marignon's capital to Bushford (an INDEPENDENT
#: province, nation 60's neighbour, garrisoned by ~110 troops) -- read back from the
#: hosted `.trn` each hop, not guessed off the map. Once there, his order menu grew a new
#: "Misc" section with "Seduce Enemy Commander" and "Instill Uprising" (the latter is still
#: uncaptured -- see documents/commander-verbs-wave4.md). Selecting Seduce and ending the
#: turn wrote order=72 at MOVE_ORDER_TYPE with MOVE_DEST left at 0 -- read from the
#: client-birthed `.2h` before it was hosted. Hosting it (engine-accepted) produced the
#: engine's own turn report, verbatim: "Giles failed to seduce Ingvar the Mounted Commander
#: and a battle [ensued]" -- the same evidentiary standard already used for pillage (30),
#: assassinate (48) and cast ritual spell (9) in this dict. The roll failed (Bushford's
#: garrison is far above a lone Troubadour's seduction odds) and triggered a fight, which
#: is the documented failure behaviour for this order, not a decode error.
#:   * 72 = seduce enemy commander. MOVE_DEST read 0 in the one capture made -- with only
#:     one visible enemy commander in the province, the client did not need an explicit
#:     target argument to pick one. Whether a multi-commander province needs one in that
#:     field is UNPROVEN and NOT guessed here; write_move_order treats 72 as parameterless
#:     (destination cleared to 0) until a capture with more than one candidate target says
#:     otherwise.
#: NINTH sweep (documents/commander-verbs-wave5.md) -- the whole rest of the map-order enum,
#: read out of the CLIENT'S OWN MOUTH. Two instruments made this pass different:
#:
#:   1. HEADLESS ORDER SUBMISSION ON ANY TURN. A `.2h` is ignored wholesale unless BOTH its
#:      turn number (offset 14) AND its per-turn STARDATE match the game's `ftherlnd`. The
#:      stardate is the uint32 immediately before the header literal `02 31 00 00`; its
#:      absolute offset MOVES with the save-directory name, which is stored as an obfuscated
#:      string earlier in the header, so it must be located, not hard-coded. Stamping both
#:      fields and re-sealing lets a hand-written order file be hosted at any turn -- which is
#:      what made marching a unit across the map, turn after turn, affordable at all.
#:   2. THE LABEL SCAN. documents/2h-format.md's battle-order method run on MAP orders: write
#:      a candidate byte into eight commanders' blocks, re-seal, reload the game in the real
#:      client, and read the eight order names the client renders on its own Nation Overview
#:      (F1). The client naming an order is the same evidentiary standard this campaign
#:      already accepts for a battle-order code -- the engine's own text for the byte we
#:      wrote, not an inference. Codes the client renders as "Unknown order" are NOT named
#:      here.
#:
#: Three of these were also driven the long way -- picked from the commander's real order
#: menu, the `.2h` read before it was ever hosted, then hosted and the EFFECT measured:
#:   * 34 = instill uprising. Captured on a Marignon Troubadour (spy) sneaking inside
#:     Pangaea's Dragon Port. Hosting raised that province's unrest from 38 to 47 and cut its
#:     income from 179 to 162.
#:   * 51 = capture slaves. Captured on a Mictlan Tribal King (BaseU 730, `slaver`=720) at
#:     Mictlan's capital. Hosting put 31 units of BaseU 720 ("Slave") into that province and
#:     raised its unrest from 0 to 13.
#:   * 23 = reanimate longdead warriors. Captured on a Scelerian Cultist (BaseU 2244) at MA
#:     Sceleria's capital, from the client's own three-way Reanimate dialog ("reanimate ghouls
#:     (6+)" / "reanimate soulless (8+)" / "reanimate longdead warriors (3+)"). Hosting put 2
#:     "Longdead" units into that province.
#:
#: All the codes below were captured with MOVE_DEST = 0 unless this note says otherwise:
#:   * 12 recruit, 14 call god, 15 dispelling, 16 heal troops, 17 summon allies
#:   * 21/22/23 reanimate ghouls / soulless / longdead warriors, 24 horsemen, 25 lictors,
#:     26 wyrms, 27 reanimate, 28 chariots, 29 call supayas, 54 call spirits, 55 call shadows,
#:     56 call apparitions, 57 call shade beasts, 75 call spectres -- one code per reanimation
#:     flavour, exactly as the client's Reanimate dialog lists them
#:   * 31 storm castle, 32 break siege -- the two siege verbs the client names for a byte
#:   * 33 blood sacrifice, 51 capture slaves
#:   * 46 move and patrol, 49 arena death match, 58 corrupt enemy commander, 61 lure enemy
#:     commander, 64 demolish temple, 65 raid, 66 relinquish province, 67 infiltrate,
#:     68 sneak and attack, 69 claim throne of ascension, 76 train monster in temple,
#:     77 unify, 81 make plague, 84 reacquire mount
#:   * 60 monthly ritual spell -- ARGUMENT is a spells.id: written with 967 the client read
#:     "Cast Summon Wyverns (monthly)". Written with 0 the client DIES ("hot: bad spell"), so
#:     60 is guarded like 9 (MOVE_ORDERS_WITH_SPELL_ARG).
#:   * 71 monthly forge item -- ARGUMENT is a BaseI.id: written with 1 the client read "Forge
#:     Fire Sword (monthly)". Guarded like 11 (MOVE_ORDERS_WITH_ITEM_ARG).
#:   * 70 cultivate pearls -- ARGUMENT is a COUNT, not a province: written with 1 the client
#:     read "Cultivate pearls (1)". Only the value 1 was written, so only 1 is allowed
#:     (ORDER_ARGUMENT_VALUES), the same discipline construct-fort's palisade (20 -> 1) uses.
#:   * 80 carcass collection -- also a count ("Carcass collection (1)"), same treatment.
#: MAINTAIN SIEGE and DEFEND CASTLE are NOT here. The client's menu lists both, but no byte
#: in 12..98 makes the client render either name, so they are most likely context-dependent
#: labels for a code this dict already carries (defend, 0) rather than codes of their own.
#: That is a hypothesis, so nothing is written down for them -- see the wave-5 document.
MOVE_ORDERS = {
    0: "defend", 1: "move", 2: "sneak", 3: "patrol province",
    4: "research", 5: "empowerment", 6: "preach",
    7: "search for magic sites", 8: "blood hunt",
    9: "cast ritual spell",
    10: "become prophet",
    11: "forge magic item",
    12: "recruit",
    14: "call god",
    15: "dispelling",
    16: "heal troops",
    17: "summon allies",
    18: "construct building (lab)",
    19: "construct building (temple)",
    20: "construct building (fort)",
    21: "reanimate ghouls", 22: "reanimate soulless",
    23: "reanimate longdead warriors", 24: "reanimate horsemen",
    25: "reanimate lictors", 26: "reanimate wyrms",
    27: "reanimate", 28: "reanimate chariots",
    29: "call supayas",
    30: "pillage",
    31: "storm castle", 32: "break siege",
    33: "blood sacrifice", 34: "instill uprising",
    44: "demolish fort", 45: "demolish lab",
    46: "move and patrol",
    47: "attack current province", 48: "assassinate enemy commander",
    49: "arena death match",
    51: "capture slaves",
    54: "call spirits", 55: "call shadows",
    56: "call apparitions", 57: "call shade beasts",
    58: "corrupt enemy commander",
    60: "monthly ritual spell",
    61: "lure enemy commander",
    64: "demolish temple", 65: "raid",
    66: "relinquish province", 67: "infiltrate",
    68: "sneak and attack", 69: "claim throne of ascension",
    70: "cultivate pearls", 71: "monthly forge item",
    72: "seduce enemy commander",
    73: "wait", 74: "hide and wait",
    75: "call spectres", 76: "train monster in temple",
    77: "unify",
    80: "carcass collection", 81: "make plague",
    84: "reacquire mount",
    85: "search magic sites (auto)", 86: "grand communion",
}

#: Codes whose MOVE_DEST (+116) field carries an argument that is NOT a province id, with
#: the set of values PROVEN by a client capture. The field is one shared argument box (see
#: documents/magic-stealth-orders.md), so writing one of these with a province -- or with a
#: value nobody has captured -- is how the engine gets a fatal order-handler error and hangs
#: on a dialog. write_move_order therefore range-checks against these instead of guessing.
ORDER_ARGUMENT_VALUES = {
    #: Magic path index, in the order the client's own Empowerment dialog lists them, which
    #: matches the `spells.path1` numbering in gamedata.sqlite3 (0 Fire .. 8 Blood; 9 is
    #: Holy in the spell table but the Empowerment dialog stops at Blood).
    5: frozenset(range(9)),
    #: Fortification type. ONLY palisades (1) was captured -- it is the one fort the client
    #: offered on this substrate. Any other value stays unproven and is refused.
    20: frozenset({1}),
    #: A COUNT of pearls to cultivate, not a province. Only 1 was written and read back
    #: ("Cultivate pearls (1)" in the client's own order text), so only 1 is allowed --
    #: the same discipline as the fort type above. See the NINTH sweep note.
    70: frozenset({1}),
    #: A COUNT, same family as cultivate pearls ("Carcass collection (1)").
    80: frozenset({1}),
}

#: Codes whose MOVE_DEST (+116) argument is a `spells.id` value from gamedata.sqlite3 --
#: NOT a small enumerated set like ORDER_ARGUMENT_VALUES, because the spell library is
#: hundreds of ids wide. Cast ritual spell (9) and its monthly form (60) are the codes here;
#: see the "SEVENTH"/"NINTH" sweep notes above MOVE_ORDERS and `write_cast_ritual_spell`,
#: which validates against the live `spells` table instead of a hardcoded set.
MOVE_ORDERS_WITH_SPELL_ARG = frozenset({9, 60})

#: Codes whose MOVE_DEST (+116) argument is a `BaseI.id` value from gamedata.sqlite3 -- the
#: SAME family as MOVE_ORDERS_WITH_SPELL_ARG (a library id, not a small enumerated set).
#: Forge magic item (11) and its monthly form (71) are the codes here; see the
#: "EIGHTH"/"NINTH" sweep notes above MOVE_ORDERS and `write_forge_magic_item`, which
#: validates against the live `BaseI` table.
MOVE_ORDERS_WITH_ITEM_ARG = frozenset({11, 71})


@dataclass(frozen=True)
class MoveOrder:
    """A commander's strategic-map order for the turn."""
    order: int                 #: a MOVE_ORDERS code
    #: destination province id for a move/sneak, or None for an order that needs none.
    #: Read only when the order is a movement one -- a stationary order leaves stale
    #: bytes at MOVE_DEST that are not a destination, so they are not reported as one.
    destination: int | None


#: Which order codes carry a destination PROVINCE at MOVE_DEST. Movement reads it, and so
#: does attack-current-province (47), whose argument is the province being attacked. For a
#: stationary order (defend, patrol, ...) MOVE_DEST is not a province and is dropped rather
#: than reported as one; for the codes in ORDER_ARGUMENT_VALUES it is a different kind of
#: number entirely (a magic path, a fort type) and is likewise not a destination.
MOVE_ORDERS_WITH_DESTINATION = frozenset({1, 2, 47})


def read_move_order(data: bytes, commander: Commander) -> MoveOrder:
    """Decode `commander`'s strategic-map order from its block.

    Range-checks nothing it does not have to: an unmeasured order code is returned as
    the raw integer (callers name it through `describe(code, MOVE_ORDERS)`), and the
    destination is reported only for a movement order.
    """
    o = commander.offset
    order = data[o + MOVE_ORDER_TYPE]
    dest = struct.unpack_from("<H", data, o + MOVE_DEST)[0]
    destination = dest if order in MOVE_ORDERS_WITH_DESTINATION else None
    return MoveOrder(order=order, destination=destination)


@dataclass(frozen=True)
class UnitRecord:
    offset: int
    instance_id: int
    type_id: int
    current_hp: int  # below full_hp for a wounded unit
    full_hp: int
    squad_id: int | None  # None for a commander, which is in no squad
    province: int  # the province the unit is IN; a fog marker (> MAX_PLAUSIBLE_PROVINCE) if unseen
    nation: int = 0  # owning nation id (RECORD_NATION); 0 = independent


@dataclass(frozen=True)
class Squad:
    """One squad, with everything its commander's block says about the coming battle."""
    slot: int
    squad_id: int
    #: (x, y) offset in battlefield squares from where it would stand by default.
    placement: tuple[int, int]
    order: int      # a BATTLE_ORDERS code
    target: int     # a TARGETS code
    formation: int  # a FORMATIONS code


@dataclass(frozen=True)
class Commander:
    offset: int  # of the uint32 instance id
    instance_id: int
    squads: tuple[Squad, ...]  # in slot order, empty slots dropped
    placement: tuple[int, int] = (0, 0)  # the commander's OWN battlefield position
    order: int = 0   # a BATTLE_ORDERS code
    target: int = 0  # a TARGETS code


#: Anchors more than this many strides apart are treated as different arrays rather
#: than one array with a hole. Four tolerates three consecutive units that fail the
#: strict anchor, and still rejects a stray coincidence hundreds of strides away.
MAX_ANCHOR_GAP = 4


def _read_record(data: bytes, start: int, hp_by_type: dict[int, int]) -> UnitRecord | None:
    """One record at `start`, or None if the bytes there are not a plausible unit.

    The test is `type_id` naming a real unit and hit points being positive. It is
    deliberately weaker than the strict anchor in `find_units`, because stored hit
    points are the unit's CURRENT hit points and match the base value only for a
    unit that is neither wounded nor buffed: `early_ctis.2h` holds one unit of type
    291 at 16 hp against a base of 11 (items and blessings raise it) and another of
    type 1365 at 11 against a base of 13 (a wound lowers it). Requiring equality
    drops both. This weaker test is only safe because the caller applies it inside
    an array whose position is already fixed by the strict anchors.
    """
    if start < 0 or start + RECORD_STRIDE > len(data):
        return None
    type_id, current_hp = struct.unpack_from("<HH", data, start + RECORD_TYPE_ID)
    full_hp = hp_by_type.get(type_id)
    if not full_hp or current_hp == 0:
        return None
    # a pattern, not a unit: the slot before the first real record is a run of one repeated
    # u16, and reads as id N / type N / hp N / province N. The id, the type, the current hit
    # points and the province are four unrelated quantities; all four equal is no unit.
    #
    # The run carries the PREVIOUS TURN's number, so the rule was first written (g005 turn 61,
    # 2026-09-05) against a run of 0x003c -- 60 -- which is also Ulm's nation id, and the
    # nation byte was folded into the equality by that coincidence. It does not belong there:
    # the run is 42 bytes long and stops well before the nation byte at +64, which keeps
    # whatever the slot's tail holds. Measured on the h001 turn-83 bundle (v12 round 8): a run
    # of 0x0052 -- 82 -- with nation byte 60, which the five-field rule let through; the extra
    # record we then wrote segfaulted the host in "get units" (rc 139, no engine message), and
    # dropping that one record hosts the same turn cleanly. Turn 61 for Ulm was the only turn
    # the five-field form could ever have fired on.
    iid = struct.unpack_from("<H", data, start + RECORD_INSTANCE_ID)[0]
    prov = struct.unpack_from("<H", data, start + RECORD_PROVINCE)[0]
    if iid == type_id == current_hp == prov:
        return None
    # the sentinel: a squad-slot write of 0xFFFFFFFF -> a squad id makes the bytes right after
    # the array read as a unit with id 65535 (type 187 / 112, hp 65535, province 65535); the
    # array end then moves past the commander's own detail anchor and find_commanders /
    # commander_at lose him ("commander 432 / 15 not in this turn's orders file" after a
    # muster). 245 native orders files, 74,757 records, zero with id 65535 (astra-studio
    # entries faa35575, 40b84d82, 841abc49, 2026-09-06).
    if iid == 0xFFFF:
        return None
    squad = struct.unpack_from("<I", data, start + RECORD_SQUAD_ID)[0]
    return UnitRecord(
        offset=start,
        instance_id=struct.unpack_from("<H", data, start + RECORD_INSTANCE_ID)[0],
        type_id=type_id,
        current_hp=current_hp,
        full_hp=full_hp,
        squad_id=None if squad == NO_SQUAD else squad,
        province=struct.unpack_from("<H", data, start + RECORD_PROVINCE)[0],
        nation=data[start + RECORD_NATION],
    )


_RECORDS_CACHE: dict[tuple, list] = {}
_RECORDS_CACHE_MAX = 64


def unit_records(data: bytes, hp_by_type: dict[int, int], seed: int | None = None) -> list[UnitRecord]:
    """Memoised on the bytes (a hash), the HP table identity and the seed: the same turn file
    is parsed by perception, every tracker, `commanders()` and every `_live` -- up to two
    dozen times a turn on identical data (profile 2026-09-04). Records are frozen, so a
    shared list is safe; callers get a shallow copy."""
    import hashlib
    key = (hashlib.blake2b(data, digest_size=16).digest(), id(hp_by_type), seed)
    hit = _RECORDS_CACHE.get(key)
    if hit is None:
        if len(_RECORDS_CACHE) >= _RECORDS_CACHE_MAX:
            _RECORDS_CACHE.clear()
        # Player orders place units after A3. Province-section bytes can
        # resemble a longer unit lattice (turn-14 witness: 80 fake records
        # versus 70 real units), so they must not participate in the vote.
        bounded = data
        if len(data) >= 20 and data[3:6] == MAGIC and data[18:20] == b"\x00\x00":
            from dominions.formats.reconstruct_2h import A3
            boundary = data.find(A3)
            if boundary >= 0:
                end = boundary + len(A3)
                bounded = bytes(end) + data[end:]
        hit = _RECORDS_CACHE[key] = _unit_records(bounded, hp_by_type, seed)
    return list(hit)


def _unit_records(data: bytes, hp_by_type: dict[int, int], seed: int | None = None) -> list[UnitRecord]:
    """The whole unit array, wounded and buffed units included.

    The strict anchor and full coverage want opposite things, so each does the job it
    is good at:

    1. `find_units` matches only units whose stored hit points equal the base value.
       That pair is near-unforgeable, so it is what decides *where* the array is: the
       173-byte lattice, and the run of anchors on it. It is also incomplete — a
       wounded or buffed unit fails the equality and leaves a hole.
    2. Every lattice slot from the first anchor of that run to the last is then read
       with the weaker test in `_read_record`, which fills the holes, and the array is
       extended past the outermost anchors until a slot is not a unit.

    So the strict rule still decides the array's position and the weak rule only
    speaks about slots the array itself vouches for. Before this, `early_ctis.2h`
    read as 198 units in several broken runs; it now reads as 202 in one.
    """
    if seed is not None:
        # SEEDED: the caller already knows where the array is -- `trn_roster.find_unit_block`
        # locates a `.trn`'s block by the records THIS nation owns, and it was right on every
        # turn measured. From that slot the array is grown both ways over corpses and blanks,
        # which is the one thing the contiguous walk cannot do. Measured 2026-09-04 (training
        # batch, turn 28, army destroyed): the anchor vote below chose a stale 105-slot region
        # with hit points of 55,629 over the real array of one wounded unit, because "largest
        # region" is not evidence, and 5 of 6 games died in the rebuild. The vote is kept for
        # callers with no better anchor; the rebuild has one.
        lo, hi = _grow(data, hp_by_type, seed)
        return _collect(data, hp_by_type, lo, hi)
    anchors = sorted(off - RECORD_TYPE_ID for off, _ in find_units(data, hp_by_type))
    if not anchors:
        return []
    counts: dict[int, int] = {}
    for start in anchors:
        counts[start % RECORD_STRIDE] = counts.get(start % RECORD_STRIDE, 0) + 1
    lattice = max(counts, key=counts.__getitem__)
    on_lattice = [start for start in anchors if start % RECORD_STRIDE == lattice]
    # Split into runs, and keep the largest: a coincidence that happens to land on the
    # lattice sits far from the array, so it forms a run of its own and is dropped.
    runs: list[list[int]] = [[on_lattice[0]]]
    for start in on_lattice[1:]:
        if start - runs[-1][-1] > MAX_ANCHOR_GAP * RECORD_STRIDE:
            runs.append([])
        runs[-1].append(start)
    # Grow EVERY run along the lattice through the slots the weak test vouches
    # for, then merge the runs that touch. Measured 2026-09-02 on 15 consecutive
    # master files of one game: keeping only the largest anchor run made the
    # array's apparent start jump between byte 52,669 and byte 293,832 turn to
    # turn (a stretch of more than MAX_ANCHOR_GAP wounded units -- a battle --
    # splits the anchors into runs, and the smaller runs were dropped), so unit
    # counts swung 467..1,896 and 90% of "vanished" units reappeared later. The
    # array is one contiguous lattice; the anchors only decide WHERE it is, so
    # every anchor run belongs to it unless a slot between two runs is not a
    # unit at all. A run whose extension never meets another (a coincidence
    # far from the array) stays separate and is dropped by keeping the largest
    # merged region.
    def _array_slot(start: int) -> bool:   # kept for the voted path below; see _grow
        # A slot INSIDE the array that is not a live unit: a freed record (the
        # engine blanks a dead unit's slot rather than compacting -- type 0,
        # no squad, province 0xFFFF; measured 2026-09-02, hundreds in a row
        # after a battle) or a corpse not yet blanked (a real type at 0 hp).
        # Walking over both is what keeps the array whole; anything else ends
        # it. Neither is reported as a unit.
        if start < 0 or start + RECORD_STRIDE > len(data):
            return False
        if data[start:start + 4] == b"\xff" * 4:
            return False  # order-chain head, never a unit instance ID
        type_id = struct.unpack_from("<H", data, start + RECORD_TYPE_ID)[0]
        squad = struct.unpack_from("<I", data, start + RECORD_SQUAD_ID)[0]
        return bool(hp_by_type.get(type_id)) or (type_id == 0 and squad == NO_SQUAD)

    def _extend(start: int, step: int) -> int:
        edge = start
        while _array_slot(edge + step):
            edge += step
        return edge

    regions: list[tuple[int, int]] = []
    for run in runs:
        lo, hi = _extend(run[0], -RECORD_STRIDE), _extend(run[-1], RECORD_STRIDE)
        if regions and lo <= regions[-1][1] + RECORD_STRIDE:
            regions[-1] = (regions[-1][0], max(regions[-1][1], hi))
        else:
            regions.append((lo, hi))
    lo, hi = max(regions, key=lambda r: (r[1] - r[0]))
    return _collect(data, hp_by_type, lo, hi)


def _array_slot_at(data: bytes, hp_by_type: dict[int, int], start: int) -> bool:
    """A slot INSIDE the array: a live unit, a blanked slot (type 0, no squad) or a corpse
    (a real type at 0 hp). Walking over all three keeps the array whole."""
    if start < 0 or start + RECORD_STRIDE > len(data):
        return False
    if data[start:start + 4] == b"\xff" * 4:
        return False  # order-chain head, never a unit instance ID
    type_id = struct.unpack_from("<H", data, start + RECORD_TYPE_ID)[0]
    squad = struct.unpack_from("<I", data, start + RECORD_SQUAD_ID)[0]
    return bool(hp_by_type.get(type_id)) or (type_id == 0 and squad == NO_SQUAD)


def _grow(data: bytes, hp_by_type: dict[int, int], start: int) -> tuple[int, int]:
    lo = hi = start
    while _array_slot_at(data, hp_by_type, lo - RECORD_STRIDE):
        lo -= RECORD_STRIDE
    while _array_slot_at(data, hp_by_type, hi + RECORD_STRIDE):
        hi += RECORD_STRIDE
    return lo, hi


def unit_records_all(data: bytes, hp_by_type: dict[int, int]) -> list[UnitRecord]:
    """EVERY region of the unit array, in file order, one record per instance id (first
    occurrence wins -- a battle roster repeats units after a fight).

    Measured 2026-09-05 (smoke_lanes12 g003/g004, turn 4): a nation's units sat in TWO
    regions -- the marching army in one, the capital garrison with the newly arrived
    recruits and the god in another, tens of KB apart -- and every single-region reader
    (the seeded walker, the anchor vote, the god-view read) returned one of them. The
    rebuild then wrote an orders file without the capital's units and the engine refused
    it ("getnstring 1000 failed"); the night's residual "getting unit over unr" failures
    are the same class. Each anchor run is grown over corpses and blanks like the seeded
    read, on its own lattice."""
    anchors = sorted(off - RECORD_TYPE_ID for off, _ in find_units(data, hp_by_type))
    if not anchors:
        return []
    by_lattice: dict[int, list[int]] = {}
    for start in anchors:
        by_lattice.setdefault(start % RECORD_STRIDE, []).append(start)
    spans: list[tuple[int, int]] = []
    for starts in by_lattice.values():
        if len(starts) < 2:
            continue                                   # a lone coincidence is not an array
        runs: list[list[int]] = [[starts[0]]]
        for start in starts[1:]:
            if start - runs[-1][-1] > MAX_ANCHOR_GAP * RECORD_STRIDE:
                runs.append([])
            runs[-1].append(start)
        for run in runs:
            if len(run) < 2:
                continue
            lo, hi = _grow(data, hp_by_type, run[0])
            hi = max(hi, _grow(data, hp_by_type, run[-1])[1])
            spans.append((lo, hi))
    spans.sort()
    merged: list[list[int]] = []
    for lo, hi in spans:
        if merged and lo <= merged[-1][1] + RECORD_STRIDE:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    out: list[UnitRecord] = []
    seen: set[int] = set()
    for lo, hi in merged:
        for r in _collect(data, hp_by_type, lo, hi):
            if r.instance_id in seen:
                continue
            seen.add(r.instance_id)
            out.append(r)
    return out


def _collect(data: bytes, hp_by_type: dict[int, int], lo: int, hi: int) -> list[UnitRecord]:
    found: dict[int, UnitRecord] = {}
    for start in range(lo, hi + 1, RECORD_STRIDE):
        record = _read_record(data, start, hp_by_type)
        if record is not None:
            found[start] = record
    return [found[start] for start in sorted(found)]


def known_province(record: UnitRecord) -> int | None:
    """The province a unit is in, or None when the reader cannot see it.

    A full-state file (`ftherlnd`) gives every unit a real province here. A
    fog-limited `.trn` gives the reading nation its OWN units' provinces, but marks a
    unit whose exact location it cannot see with an out-of-range value (e.g. 1989,
    0xFFF9); those return None rather than a fictional province.
    """
    return record.province if 1 <= record.province <= MAX_PLAUSIBLE_PROVINCE else None


def _find_all(data: bytes, needle: bytes) -> list[int]:
    out, j = [], data.find(needle)
    while j != -1:
        out.append(j)
        j = data.find(needle, j + 1)
    return out


def commander_at(data: bytes, records: list[UnitRecord] | int, instance_id: int) -> Commander | None:
    """The order block for ONE commander, found directly by its own anchor.

    `find_commanders` resolves blocks through the squad ids their units carry, and its
    squadless pass only considers ids that appear as unit RECORDS. A commander whose record
    the reader cannot see this turn therefore vanishes from the list even though its block is
    right there -- and every order for it was then refused ("not in this turn's orders file",
    measured 2026-09-03). The block's own anchor is enough: the name terminator `0x4F`
    immediately before the uint32 instance id, after the unit array, exactly once.
    """
    # Callers that already established the immutable unit-array boundary for
    # this orders-file layout may reuse it.  Commander scripts and map orders
    # change bytes after that boundary but cannot move it; queue insertion or a
    # new turn changes the file layout key maintained by the environment.
    array_end = (records if isinstance(records, int) else
                 max((r.offset + RECORD_STRIDE for r in records), default=0))
    hits = [h + 1 for h in _find_all(data, b"\x4f" + struct.pack("<I", instance_id)) if (h + 1) >= array_end]
    if len(hits) != 1:
        return None                     # absent, or ambiguous: never guessed
    iid_at = hits[0]
    if iid_at + SQUAD_FORMATION + COMMANDER_SQUAD_SLOTS > len(data):
        return None
    slots = [struct.unpack_from("<I", data, iid_at + 4 + 4 * slot)[0] for slot in range(COMMANDER_SQUAD_SLOTS)]
    squads = tuple(
        Squad(slot=slot, squad_id=squad_id,
              placement=(struct.unpack_from("<b", data, iid_at + SQUAD_X + slot)[0],
                         struct.unpack_from("<b", data, iid_at + SQUAD_Y + slot)[0]),
              order=data[iid_at + SQUAD_ORDER + slot], target=data[iid_at + SQUAD_TARGET + slot],
              formation=data[iid_at + SQUAD_FORMATION + slot])
        for slot, squad_id in enumerate(slots) if squad_id not in (0, NO_SQUAD))
    return Commander(offset=iid_at, instance_id=instance_id, squads=squads,
                     placement=struct.unpack_from("<bb", data, iid_at + COMMANDER_X),
                     order=data[iid_at + COMMANDER_ORDER], target=data[iid_at + COMMANDER_TARGET])


def _slot_array_is_squads(data: bytes, iid_at: int, wanted: set[int]) -> bool:
    """Whether the five words at `iid_at + 4` really are a commander's squad slots.

    The name terminator alone is not enough to anchor a block. 0x4F is the XOR of a
    NUL, so it also ends the EMPTY name that pads the order region, and the four bytes
    after such a pad read as a uint32 like any other. That fake anchor is only accepted
    when one of its five would-be slots happens to hold a live squad id -- which is
    exactly what an UNALIGNED read of two adjacent slots produces, because a commander's
    squad ids are consecutive and share their high half: the last two bytes of
    `0x40024001` and the first two of `0x40024002` read as `0x40024002`, a real squad id
    belonging to the real block ten bytes further on (measured on v12-round12/g000 turn
    37, which fabricated commander 184549376 and made two "commanders" claim squad
    0x40024002).

    A genuine slot array cannot contain such a word. Every slot is empty (0), explicitly
    unused (NO_SQUAD), or a squad id that the file's own unit records carry.
    """
    for slot in range(COMMANDER_SQUAD_SLOTS):
        value = struct.unpack_from("<I", data, iid_at + 4 + 4 * slot)[0]
        if value not in (0, NO_SQUAD) and value not in wanted:
            return False
    return True


_COMMANDERS_CACHE: dict[tuple, list] = {}
_COMMANDERS_CACHE_MAX = 64


def find_commanders(data: bytes, records: list[UnitRecord]) -> list[Commander]:
    """Resolve which commander leads which squad, by following the squad ids.

    Memoised on the bytes and on the three record fields the resolution reads,
    for the same reason `unit_records` is: one turn asks for the same file's
    commanders from the treasury reconcile, every map-order index, the submit
    path and each inventory refresh. The whole-file sweep this does was 12% of
    all harness worker stack samples (v12-round38, 420 samples). Commanders are
    frozen, so a shared list is safe; callers get a shallow copy.

    A squad id appears once in every unit of that squad, and exactly once more: in a
    squad slot of its commander's order block. A hit outside the unit array is
    therefore that slot, and the block's uint32 instance id sits `4 + 4*slot` bytes
    before it. The check that keeps this honest is the name terminator -- a commander
    block is preceded by its name, which ends at a raw 0x4F -- so a candidate that
    does not have 0x4F immediately before the instance id is rejected rather than
    guessed at -- together with the whole slot array agreeing that it IS a slot array,
    see `_slot_array_is_squads`, without which a pad byte plus an unaligned hit invents
    a commander that claims a real commander's squad.
    """
    import hashlib
    key = (hashlib.blake2b(data, digest_size=16).digest(),
           tuple((r.offset, r.instance_id, r.squad_id) for r in records))
    hit = _COMMANDERS_CACHE.get(key)
    if hit is not None:
        return list(hit)
    hit = _COMMANDERS_CACHE[key] = _find_commanders(data, records)
    if len(_COMMANDERS_CACHE) > _COMMANDERS_CACHE_MAX:
        _COMMANDERS_CACHE.clear()
        _COMMANDERS_CACHE[key] = hit
    return list(hit)


def _find_commanders(data: bytes, records: list[UnitRecord]) -> list[Commander]:
    in_array = set()
    for record in records:
        in_array.update(range(record.offset, record.offset + RECORD_STRIDE))
    wanted = {record.squad_id for record in records if record.squad_id is not None}
    slots: dict[int, list[tuple[int, int]]] = {}
    for off in range(len(data) - 4):
        if off in in_array:
            continue
        value = struct.unpack_from("<I", data, off)[0]
        if value not in wanted:
            continue
        for slot in range(COMMANDER_SQUAD_SLOTS):
            iid_at = off - 4 - 4 * slot
            if (iid_at > 0 and iid_at + SQUAD_FORMATION + COMMANDER_SQUAD_SLOTS <= len(data)
                    and data[iid_at - 1] == STRING_XOR
                    and _slot_array_is_squads(data, iid_at, wanted)):
                slots.setdefault(iid_at, []).append((slot, value))
                break
    # Second pass (2026-09-03): a commander with NO squads (a scout, a lone mage, a
    # freshly recruited leader) references no squad id, so the pass above never sees
    # its block. Its block is still there: the name terminator 0x4F immediately before
    # its uint32 instance id, outside the unit array, exactly once. Find those too.
    # Only the ORDER REGION after the unit array holds commander blocks: a squadless
    # unit's id can also sit, by coincidence, in the nation section before the array
    # (measured 2026-09-03: recruited War Dogs were taken for commanders that way and
    # were ordered to march), so a hit before the array's end is never a block.
    seen_iids = {struct.unpack_from("<I", data, at)[0] for at in slots}
    array_end = max((r.offset + RECORD_STRIDE for r in records), default=0)
    # One sweep for the terminator serves every squadless commander. Searching the
    # whole file again per commander made `_find_all` 12% of all harness worker
    # stack samples (v12-round38, 420 samples). The index holds exactly what
    # `_find_all(data, b"\x4f" + id)` returned: every 0x4F, keyed by the four bytes
    # that follow it, in ascending order.
    anchors: dict[bytes, list[int]] | None = None
    for record in records:
        if record.squad_id is not None or record.instance_id in seen_iids:
            continue
        if anchors is None:
            anchors = {}
            for at in _find_all(data, b"\x4f"):
                anchors.setdefault(data[at + 1:at + 5], []).append(at)
        needle = struct.pack("<I", record.instance_id)
        hits = [h + 1 for h in anchors.get(needle, ()) if (h + 1) >= array_end
                and (h + 1) + SQUAD_FORMATION + COMMANDER_SQUAD_SLOTS <= len(data)]
        # The byte pattern alone is not an anchor. A LOW instance id makes a SHORT, common
        # needle -- id 4 is `4F 04 00 00 00`, id 0 is `4F 00 00 00 00` -- and ordinary order
        # bytes repeat it by coincidence, so "exactly once" threw the REAL block away and the
        # inventory refresh then died with "rebuilt commander inventory target missing"
        # (v12-round37/g002 turn 43: commander 4 "Joern", three hits, one block plus two
        # accidents; v12-round33/g002 turn 34: commander 0 "Gunderik", two hits, the second
        # a run of zeros inside another block's body). Disambiguate by the squad slots: a
        # squadless commander's five slots are written 0xFFFFFFFF, "the way the client writes
        # them" (reconstruct_2h.build_order_region) -- a slot reading 0 is not a real slot
        # array, which is what both accidents held. Applied ONLY to break a tie, so a file
        # with a single hit reads exactly as it did before.
        if len(hits) > 1:
            hits = [at for at in hits if all(
                struct.unpack_from("<I", data, at + 4 + 4 * slot)[0] in wanted or
                struct.unpack_from("<I", data, at + 4 + 4 * slot)[0] == NO_SQUAD
                for slot in range(COMMANDER_SQUAD_SLOTS))]
        if len(hits) == 1:
            slots.setdefault(hits[0], [])
    commanders = []
    for iid_at, found in sorted(slots.items()):
        squads = tuple(
            Squad(
                slot=slot,
                squad_id=squad_id,
                placement=struct.unpack_from("<bb", bytes(
                    (data[iid_at + SQUAD_X + slot], data[iid_at + SQUAD_Y + slot]))),
                order=data[iid_at + SQUAD_ORDER + slot],
                target=data[iid_at + SQUAD_TARGET + slot],
                formation=data[iid_at + SQUAD_FORMATION + slot],
            )
            for slot, squad_id in sorted(found)
        )
        commanders.append(Commander(
            offset=iid_at,
            instance_id=struct.unpack_from("<I", data, iid_at)[0],
            squads=squads,
            placement=struct.unpack_from("<bb", data, iid_at + COMMANDER_X),
            order=data[iid_at + COMMANDER_ORDER],
            target=data[iid_at + COMMANDER_TARGET],
        ))
    return commanders


class InvalidOrder(ValueError):
    """A battle-setup value is outside the range the engine would accept."""


def _check(code: int, names: dict[int, int], what: str) -> int:
    if code not in names:
        raise InvalidOrder(f"{what} code {code} is not one the client can produce {sorted(names)}")
    return code


def write_battle_setup(data: bytes, commander: Commander) -> bytes:
    """Return `data` with `commander`'s battle setup written into its order block.

    The exact inverse of the fields `find_commanders` reads: squad x/y/order/target/
    formation as slot-indexed arrays, plus the commander's own x/y/order/target. This
    is byte-for-byte what the client itself writes for the same orders -- proven by
    applying a decoded setup onto a blank file and diffing against the client's own
    output, where only the seal, the seed and the per-commander salts (all of which
    the client re-randomizes every save) differ.

    It does NOT reseal the file. The `.2h` carries a whole-file checksum the host
    enforces (see documents/2h-format.md), so an edited file must either be re-sealed
    -- which is unsolved -- or, today, submitted through the client, which seals it.
    Codes and coordinates are range-checked so a bad policy output fails loudly here
    rather than silently producing a squad the engine ignores.
    """
    out = bytearray(data)
    o = commander.offset

    def put_signed(offset: int, value: int, what: str) -> None:
        if not -128 <= value <= 127:
            raise InvalidOrder(f"{what} {value} is out of the signed-byte range")
        out[offset] = value & 0xFF

    put_signed(o + COMMANDER_X, commander.placement[0], "commander x")
    put_signed(o + COMMANDER_Y, commander.placement[1], "commander y")
    out[o + COMMANDER_ORDER] = _check(commander.order, BATTLE_ORDERS, "commander order")
    out[o + COMMANDER_TARGET] = _check(commander.target, TARGETS, "commander target")
    for squad in commander.squads:
        if not 0 <= squad.slot < COMMANDER_SQUAD_SLOTS:
            raise InvalidOrder(f"squad slot {squad.slot} is outside 0..{COMMANDER_SQUAD_SLOTS - 1}")
        put_signed(o + SQUAD_X + squad.slot, squad.placement[0], "squad x")
        put_signed(o + SQUAD_Y + squad.slot, squad.placement[1], "squad y")
        out[o + SQUAD_ORDER + squad.slot] = _check(squad.order, BATTLE_ORDERS, "squad order")
        out[o + SQUAD_TARGET + squad.slot] = _check(squad.target, TARGETS, "squad target")
        out[o + SQUAD_FORMATION + squad.slot] = _check(squad.formation, FORMATIONS, "squad formation")
    return bytes(out)


def write_move_order(data: bytes, commander: Commander, order: int, destination: int) -> bytes:
    """Return `data` with a strategic-map order written into `commander`'s block.

    A march or sneak is exactly two fields: the order type byte at MOVE_ORDER_TYPE and
    the destination province at MOVE_DEST. This is byte-for-byte what the client writes
    -- verified against a genuine client move that the engine then executed (a commander
    marched from its capital to the ordered province, read back through the province
    field). It does NOT reseal the file, and that matters more here than for battle
    orders: local `dom6 --host` ENFORCES the whole-file seal and DROPS a tampered order
    (the nation reverts to hold), even under `--nocheatdet`. So a written move must be
    sealed -- by the client's reseal -- before it is hosted. See documents/2h-format.md.

    `order` is a MOVE_ORDERS code. A march (1), a sneak (2) and an attack-current-province
    (47) take a destination province in `destination`. Empowerment (5) and construct-fort
    (20) put a DIFFERENT kind of number in the same field -- a magic path index and a fort
    type -- and only the values in ORDER_ARGUMENT_VALUES are captured, so anything else is
    refused rather than written. Every other order ignores `destination` and the field is
    cleared to 0, which is what the client writes.
    """
    if order not in MOVE_ORDERS:
        raise InvalidOrder(f"move order {order} is not a measured code {sorted(MOVE_ORDERS)}")
    if order in MOVE_ORDERS_WITH_SPELL_ARG:
        # A spell id is validated against the live `spells` table, not a small captured
        # set -- use write_cast_ritual_spell so a bad id fails loud instead of silently
        # writing 0 (destination cleared) or an unvalidated integer into MOVE_DEST.
        raise InvalidOrder(
            f"order {order} ({MOVE_ORDERS[order]}) takes a spells.id argument; "
            "use write_cast_ritual_spell, not write_move_order")
    if order in MOVE_ORDERS_WITH_ITEM_ARG:
        # Same reasoning as the spell-id guard above: an item id is validated against the
        # live `BaseI` table by write_forge_magic_item, not a small captured set here.
        raise InvalidOrder(
            f"order {order} ({MOVE_ORDERS[order]}) takes a BaseI.id argument; "
            "use write_forge_magic_item, not write_move_order")
    if order in MOVE_ORDERS_WITH_DESTINATION and not 1 <= destination <= 0xFFFF:
        raise InvalidOrder(f"destination province {destination} is out of range")
    if order in ORDER_ARGUMENT_VALUES and destination not in ORDER_ARGUMENT_VALUES[order]:
        # The +116 field is this order's own argument, not a province. An unproven value
        # here is exactly what makes the engine hit a fatal order-handler error and hang
        # (code 20 with fort type 0 timed the host out), so refuse instead of writing it.
        raise InvalidOrder(
            f"order {order} ({MOVE_ORDERS[order]}) takes an argument at MOVE_DEST; "
            f"{destination} is not one of the captured values "
            f"{sorted(ORDER_ARGUMENT_VALUES[order])}")
    out = bytearray(data)
    out[commander.offset + MOVE_ORDER_TYPE] = order
    carries_argument = order in MOVE_ORDERS_WITH_DESTINATION or order in ORDER_ARGUMENT_VALUES
    dest = destination if carries_argument else 0
    struct.pack_into("<H", out, commander.offset + MOVE_DEST, dest)
    return bytes(out)


class UnknownSpell(Exception):
    """`spell_id` is not a row in the `spells` table -- refused rather than written blind."""


def write_cast_ritual_spell(
    data: bytes, commander: Commander, spell_id: int, gamedata_db: Path, order: int = 9,
    target_province: int | None = None,
) -> bytes:
    """Return `data` with a "cast ritual spell" order (9) written into `commander`'s block.

    Byte-for-byte what the client wrote when "Summon Wyverns" (spells.id=967) was chosen
    from a real Cast Ritual Spell dialog and the turn ended: order 9 at MOVE_ORDER_TYPE,
    the spell id at MOVE_DEST (+116) -- see the "SEVENTH sweep" note above MOVE_ORDERS and
    documents/cast-forge.md. Unlike empowerment's path index or build-fort's fort type, the
    spell library is hundreds of ids wide, so this does not check `spell_id` against a small
    captured set (MOVE_ORDERS_WITH_SPELL_ARG has no matching ORDER_ARGUMENT_VALUES entry);
    instead it validates the id is a REAL row in the `spells` table of `gamedata_db`, so a
    typo or an out-of-range integer fails loud here instead of hanging the host on a fatal
    order-handler error (the documented signature of a bad MOVE_DEST value).

    Whether the caster can actually complete the ritual (enough research level, enough
    gems, the right paths) is NOT checked -- that is game state, not file format, and an
    unaffordable/unresearched cast is exactly what earlier sweeps observed the client itself
    refuse before an order is ever written (documents/developed-nation-verbs.md,
    documents/commander-orders-complete.md).
    """
    import sqlite3

    with sqlite3.connect(gamedata_db) as conn:
        row = conn.execute("SELECT 1 FROM spells WHERE id = ?", (str(spell_id),)).fetchone()
        if row is None:
            raise UnknownSpell(f"spell id {spell_id} is not a row in spells ({gamedata_db})")
        try:
            effects = conn.execute(
                "SELECT e.ritual FROM spells s JOIN effects_spells e "
                "ON e.record_id = s.effect_record_id WHERE s.id = ?", (str(spell_id),)
            ).fetchall()
        except sqlite3.OperationalError as exc:
            raise InvalidOrder("ritual effect metadata unavailable") from exc
        if len(effects) != 1 or str(effects[0][0]) != "1":
            raise InvalidOrder(f"spell {spell_id} is not a uniquely identified ritual")
    if order not in MOVE_ORDERS_WITH_SPELL_ARG:
        raise InvalidOrder(
            f"order {order} does not take a spells.id argument "
            f"{sorted(MOVE_ORDERS_WITH_SPELL_ARG)}")
    if target_province is not None:
        if spell_id != 643:
            raise InvalidOrder(
                f"targeted ritual spell {spell_id} has no native target-field proof"
            )
        if type(target_province) is not int or not 1 <= target_province <= 0xFFFF:
            raise InvalidOrder(f"target province {target_province!r} is out of range")
    out = bytearray(data)
    out[commander.offset + MOVE_ORDER_TYPE] = order
    struct.pack_into("<H", out, commander.offset + MOVE_DEST, spell_id)
    # Dominions 6.37 native A/B, same save/caster/spell/payment: Astral Projection
    # on Ulm(76) vs Droghar(82) changed this uint16 from 76 to 82. Both hosted and
    # reported a completed cast. Untargeted ritual captures leave the field zero.
    struct.pack_into("<H", out, commander.offset + 124, target_province or 0)
    return bytes(out)


class UnknownItem(Exception):
    """`item_id` is not a row in the `BaseI` table -- refused rather than written blind."""


def write_forge_magic_item(
    data: bytes, commander: Commander, item_id: int, gamedata_db: Path, order: int = 11
) -> bytes:
    """Return `data` with a "forge magic item" order (11) written into `commander`'s block.

    Byte-for-byte what the client wrote when "Fire Sword" (BaseI.id=1) was chosen from a
    real Forge Magic Item dialog and the turn ended: order 11 at MOVE_ORDER_TYPE, the item
    id at MOVE_DEST (+116) -- the SAME argument box cast ritual spell (9) uses for a spell
    id, empowerment (5) uses for a path index, and construct-fort (20) uses for a fort type.
    See documents/commander-verbs-wave4.md.

    This was captured on a copy of `marignon_seduction_substrate`'s Marignon seat (nation
    61), played three turns further forward through this sweep's own client sessions,
    where the research queue had by then put Construction at level 1 (the client's Forge
    dialog had refused every category -- "cannot forge any ..." -- on every earlier
    substrate this campaign built, because none had reached Construction level 1 before). A
    non-priest, non-mage Inquisitor with a Fire path (innate F1) was given the order; the
    dialog offered exactly one item, in the "Trinkets" category. The engine accepted the
    order on a real host and spent 5 fire gems (60 -> 55 immediately on selecting the item,
    59 the turn after once that turn's +4 recurring income landed) -- BaseI.id=1 is "Fire
    Sword", constlevel=1, mainpath=F, matching both the client's own label and the gem cost
    exactly.

    Cost-evidence limitation (2026-09-06): the gem figures above were observed
    with CLIENT-written orders. Headless item creation has been reproduced,
    but gem-stock deduction by this writer has not been independently decoded
    and verified. Item appearance alone is not evidence of correct payment.

    Like `write_cast_ritual_spell`, this does not check `item_id` against a small captured
    set -- the item library (BaseI) is hundreds of ids wide -- it validates the id is a REAL
    row in `gamedata_db` instead, so a typo or an out-of-range integer fails loud here
    instead of hanging the host on a fatal order-handler error.

    Whether the caster can actually forge the item (enough Construction research for its
    `constlevel`, the right path level, enough gems) is NOT checked -- that is game state,
    not file format, same as `write_cast_ritual_spell`.
    """
    import sqlite3

    with sqlite3.connect(gamedata_db) as conn:
        row = conn.execute("SELECT 1 FROM BaseI WHERE id = ?", (str(item_id),)).fetchone()
    if row is None:
        raise UnknownItem(f"item id {item_id} is not a row in BaseI ({gamedata_db})")
    if order not in MOVE_ORDERS_WITH_ITEM_ARG:
        raise InvalidOrder(
            f"order {order} does not take a BaseI.id argument "
            f"{sorted(MOVE_ORDERS_WITH_ITEM_ARG)}")
    out = bytearray(data)
    out[commander.offset + MOVE_ORDER_TYPE] = order
    struct.pack_into("<H", out, commander.offset + MOVE_DEST, item_id)
    return bytes(out)


_HP_CACHE: dict[tuple, dict] = {}


def hp_by_type_from_db(db_path: Path) -> dict[int, int]:
    """Read BaseU id -> full HP. The CSV import leaves columns as text. Cached per database
    path and mtime: it was read 106 times in an eight-turn game (profile 2026-09-04), and
    every fresh dict defeated the unit-parse cache keyed on its identity."""
    import os
    key = (str(db_path), os.stat(db_path).st_mtime_ns)
    if key in _HP_CACHE:
        return _HP_CACHE[key]
    out = _HP_CACHE[key] = _hp_by_type_from_db(db_path)
    return out


def _hp_by_type_from_db(db_path: Path) -> dict[int, int]:
    import sqlite3

    out: dict[int, int] = {}
    with sqlite3.connect(db_path) as conn:
        for raw_id, raw_hp in conn.execute("SELECT id, hp FROM BaseU"):
            try:
                unit_id, unit_hp = int(raw_id), int(raw_hp)
            except (TypeError, ValueError):
                continue
            if unit_hp > 0:
                out[unit_id] = unit_hp
    return out


def _report(path: Path, hp_by_type: dict[int, int] | None) -> None:
    data = path.read_bytes()
    header = read_header(data)
    build = "" if header.known_build else "  (UNKNOWN BUILD — header constants differ)"
    game = "unassigned" if header.game_id is None else header.game_id
    print(f"{path.name}: turn={header.turn} game_id={game}{build}")
    for s in candidate_strings(data):
        print(f"    str  {s}")
    if hp_by_type is not None:
        records = unit_records(data, hp_by_type)
        by_squad: dict[int | None, list[int]] = {}
        for record in records:
            by_squad.setdefault(record.squad_id, []).append(record.type_id)
        for squad_id, types in by_squad.items():
            where = "unsquadded (commanders)" if squad_id is None else f"squad {squad_id:#010x}"
            counts = {t: types.count(t) for t in dict.fromkeys(types)}
            print(f"    {where}: {len(types)} units {counts}")
        claimed = set()
        for commander in find_commanders(data, records):
            claimed.update(squad.squad_id for squad in commander.squads)
            move = read_move_order(data, commander)
            where = "" if move.destination is None else f" -> province {move.destination}"
            print(f"    commander iid={commander.instance_id} @{commander.offset:#x}"
                  f" {describe(move.order, MOVE_ORDERS)}{where};"
                  f" battle: at {commander.placement} {describe(commander.order, BATTLE_ORDERS)}"
                  f" / {describe(commander.target, TARGETS)}")
            for squad in commander.squads:
                print(f"      squad {squad.squad_id:#010x} at {squad.placement}"
                      f" {describe(squad.order, BATTLE_ORDERS)}"
                      f" / {describe(squad.target, TARGETS)}"
                      f" / {describe(squad.formation, FORMATIONS)}")
        for squad_id in by_squad:
            if squad_id is not None and squad_id not in claimed:
                print(f"    UNCLAIMED squad {squad_id:#010x} -- no commander block owns it, so the"
                      " record is probably a type/HP coincidence, not a unit")


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if not a.startswith("--db=")]
    dbs = [a.removeprefix("--db=") for a in argv[1:] if a.startswith("--db=")]
    if not args:
        print(f"usage: {argv[0]} [--db=gamedata.sqlite3] <file.2h> [...]", file=sys.stderr)
        return 2
    hp_by_type = hp_by_type_from_db(Path(dbs[0])) if dbs else None
    for arg in args:
        _report(Path(arg), hp_by_type)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))


def leader_types_from_db(db_path) -> set[int]:
    """Unit types that take orders as commanders: every fort leader type of any nation
    plus every pretender type, per the game-data oracle. An unassigned recruit of a
    troop type stays in the garrison and gets no order block (user ruling 2026-09-03),
    so a missing squad id never makes a commander -- the type does."""
    import sqlite3
    out: set[int] = set()
    con = sqlite3.connect(str(db_path))
    try:
        for table in ("fort_leader_types_by_nation", "pretender_types_by_nation"):
            for (mid,) in con.execute(f"SELECT monster_number FROM {table}"):
                try:
                    out.add(int(mid))
                except (TypeError, ValueError):
                    continue
    finally:
        con.close()
    return out


#: A MOUNT's record carries its rider's unit number as a u16 at this offset (measured
#: 2026-09-05 on seven Black Knight / Black Destrier pairs and a Heroine / Black Unicorn pair;
#: the rider's record carries no link back). The engine treats the pair as one unit: drop the
#: mount and keep the rider and the host dies with "rider with master -1".
MOUNT_RIDER_OFFSET = 81
# Measured on the same mounted commander in native .trn, .2h and ftherlnd
# (astra-item-categories-20260912): Enchanted Barding 486 on mount 77.
MOUNT_BARDING_OFFSET = 77
_MOUNT_TYPES: dict[str, frozenset[int]] = {}


def mount_types_from_db(db_path) -> frozenset[int]:
    """Every unit type that is some rider type's mount (`BaseU.mountmnr`)."""
    key = str(db_path)
    if key not in _MOUNT_TYPES:
        import sqlite3
        con = sqlite3.connect(key)
        try:
            out = set()
            for (m,) in con.execute("SELECT DISTINCT mountmnr FROM BaseU WHERE mountmnr IS NOT NULL AND mountmnr != ''"):
                try:
                    out.add(int(float(m)))
                except (TypeError, ValueError):
                    continue
            _MOUNT_TYPES[key] = frozenset(out)
        finally:
            con.close()
    return _MOUNT_TYPES[key]


def mount_pairs(data: bytes, records, mount_types) -> dict[int, int]:
    """{unit: partner} both ways for every mount record among `records` whose rider is listed."""
    import struct
    ids = {r.instance_id for r in records}
    out: dict[int, int] = {}
    for r in records:
        if r.type_id in mount_types and r.offset + MOUNT_RIDER_OFFSET + 2 <= len(data):
            rider = struct.unpack_from("<H", data, r.offset + MOUNT_RIDER_OFFSET)[0]
            if rider in ids:
                out[r.instance_id] = rider
                out[rider] = r.instance_id
    return out


def mount_barding(data: bytes, records, mount_types) -> dict[int, int]:
    """Read mount-owned barding, keyed by mount iid, with a validated rider link.

    This is a separate unit-record field, never a rider inventory slot.
    Zero and the native empty sentinel do not represent equipped items.
    """
    import struct
    records = list(records)
    pairs = mount_pairs(data, records, mount_types)
    out = {}
    for record in records:
        if record.type_id not in mount_types or record.instance_id not in pairs:
            continue
        item = struct.unpack_from('<H', data, record.offset + MOUNT_BARDING_OFFSET)[0]
        if item not in (0, 65535):
            out[record.instance_id] = item
    return out


def with_partners(iids: set[int], pairs: dict[int, int]) -> set[int]:
    """`iids` plus the mount or rider of each -- the pair leaves the file together."""
    return set(iids) | {pairs[i] for i in iids if i in pairs}


def main_array(data: bytes, hp_by_type: dict[int, int], nation: int, junk_id: int = 65536) -> list[UnitRecord]:
    """The nation's LIVE unit array: the earliest region of the file that holds a real share
    of the nation's living units.

    Measured against the client's own orders file on five turns (2026-09-06, fixtures
    `client_pairs`): every unit the client lists comes from ONE region -- the first large
    block of the array -- and every later region is a stale copy (a battle roster: h032
    turn 17 listed 7 units in province 3 that the client did not; h015 turn 45, the capital
    lost, the plain scan chose a 259-record roster and found nothing of ours while the
    first region held all 199). Regions are runs of `unit_records_all` no more than three
    strides apart; the first whose living-owned count is at least half the largest wins,
    so a one-record stray before the array never does."""
    # candidates from EVERY reader: `unit_records_all` grows the anchor runs, but on some
    # files it returns only strays while the plain scan finds the 264-record array (validation
    # round 2, turn 14, 2026-09-06 -- 47 of 48 games held on an empty listing)
    by_offset = {r.offset: r for r in unit_records_all(data, hp_by_type)}
    by_offset.update({r.offset: r for r in unit_records(data, hp_by_type)})
    regions: list[list[UnitRecord]] = []
    for r in (by_offset[k] for k in sorted(by_offset)):
        if regions and r.offset - regions[-1][-1].offset <= 3 * RECORD_STRIDE:
            regions[-1].append(r)
        else:
            regions.append([r])

    def living(recs):
        return sum(1 for r in recs if r.nation == nation and 0 <= r.instance_id < junk_id and 0 < r.current_hp < 2000)

    counts = [living(recs) for recs in regions]
    best = max(counts, default=0)
    if best == 0:
        return []
    return next(recs for recs, n in zip(regions, counts) if n * 2 >= best)
