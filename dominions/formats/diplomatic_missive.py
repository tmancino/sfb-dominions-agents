#!/usr/bin/env python3
"""Write the Send Message dialog's "Send diplomatic missive" order into a `.2h`.

WHY THIS COULD NOT BE CAPTURED BEFORE
    The dialog is gated on CONTACT: a nation we have never met answers "We currently
    have no contact with this nation" and the recipient list is empty. Every deep save
    this project held came from the isolated arena probes, which are BUILT to keep
    nations apart, so the list was always empty and the capture always failed
    (`documents/diplomacy-and-treaties.md`, `formats/nation_orders.py`'s module doc).

    The way through was the user's: a real checkpoint from one of our OWN games at a
    point where we are already at war. Being at war is proof of contact -- you cannot
    fight a nation you have never met. `v12-round8/g001` turn 83 (mid_ulm, nation 60)
    had three live wars on the books, and the client offered all three by name.

WHAT IS DECODED
    Choosing "Send diplomatic missive" -> a nation -> "Propose a non-aggression pact"
    appends a 56-byte record to the SAME growable, `0xFFFFFFFF`-terminated list that
    `nation_orders.append_gold_message` writes into -- same dialog, same "Messages to
    be dispatched" panel, same insertion point.

        +0..3    0x00000000                constant
        +4       recipient nation id (u8)  the ONLY byte that varies
        +5       0x00                      constant
        +6       0x04                      message type: diplomatic missive
                                           ("Send gold" is 0x01, `nation_orders`)
        +7..10   0x00000000                constant
        +11..55  `_NAP_BODY`, 45 bytes     the proposal body, constant

    Measured 2026-09-16 on four real client captures off one checkpoint: a control
    that sent nothing (list empty, `FF FF FF FF FF FF FF FF`), then a proposal to
    Jotunheim (80 = 0x50), to Agartha (59 = 0x3b), to Vanarus (79 = 0x4f), and a
    SECOND proposal to Jotunheim. Across all four the records are byte-identical
    except +4, which is the recipient's nation id exactly. The repeat capture is what
    proves the 45-byte body is a fixed constant and not a per-session nonce -- two
    separate client runs, separate loads of the save, wrote the same 45 bytes.

    `documents/nation-orders.md` records the files and the diffs.

"DECLARE WAR" -- THE SECOND VERB, CAPTURED 2026-09-18
    The same dialog, one nation further down the game: the verb the client offers for a
    nation we hold a PACT with. Captured the same way, on this project's own
    `g000-turn120-pre-attackbug-fix` checkpoint (mid_ulm/nation 60, turn 120), whose
    "Pretenders of the World" screen reads `NAP-3` against Vanheim (78).

        +0..3    0x00000000                constant
        +4       recipient nation id (u8)  the recipient, as in the proposal
        +5       0x00                      constant
        +6       0x03                      message type: DECLARE WAR
                                           (the proposal is 0x04, "Send gold" 0x01)
        +7..10   0x00000000                constant
        +11..77  `_WAR_BODY`, 67 bytes     the declaration body, constant

    The record is 78 bytes, not 56: the verb's body is longer than the proposal's.
    Measured on a control that sent nothing, then two SEPARATE client runs that each
    declared war on Vanheim. The two war records are byte-identical, which is what
    licenses carrying the 67-byte body verbatim rather than synthesising it.

    THERE IS NO SEPARATE "CANCEL PACT" VERB. With `NAP-3` standing against Vanheim the
    client offered exactly one verb -- "Declare War" -- and queued it as "Declaration of
    War on Vanheim". Against Abysia (63), a nation with no pact, it offered exactly one
    verb, and that one was "Propose a non-aggression pact". So declaring war IS how a
    pact is cancelled, and the engine only offers it to a pact partner.

    THE NOTICE PERIOD IS A NUMBER TO BE READ, AND HERE IT IS 3. The engine prints the
    relation as `NAP-%d`, tooltipped "Non-aggression pact with this many turns notice
    before a war can start", and this game's own screen reads `NAP-3` -- so hostilities
    against Vanheim can begin three turns after the declaration, not the same turn. That
    game's settings screen also reads "Diplomacy is binding", the mode in which
    "non-aggression pacts cannot be broken without proper warning in advance".

CROSS-GAME CONFIRMATION OF THE PROPOSAL BODY
    The same 2026-09-18 session also captured a proposal to Abysia (63) off this
    checkpoint. Its 45-byte body is byte-identical to the 2026-09-16 captures taken from
    a DIFFERENT game, a different checkpoint and a different set of recipients. Two
    games agreeing is far stronger evidence than two runs of one game that the bodies
    are fixed per-verb constants.

WHAT IS STILL NOT DECODED
    Only those two verbs have ever been on a real screen here. "Accept"/"Decline" of an
    INCOMING proposal, peace and alliance are not named in this module, because nothing
    else was offered and nothing is guessed. Each needs its own body captured the same
    way; the body is what carries the verb, so it must never be reused for another one.

    The war record was captured for ONE recipient, because only one nation in that game
    held a pact and the verb is only offered to a pact partner. The recipient byte is at
    +4 in all three record shapes now measured (gold, proposal, declaration), and the
    two values seen there -- 63 for Abysia and 78 for Vanheim -- are exactly those
    nations' game ids, so the field is identified; it is simply not yet replicated
    across two recipients FOR THIS VERB.

Research use only.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from dominions.formats.nation_orders import NoGoldListFound, _find_gold_list_terminator

#: Length of the whole record, measured.
RECORD_LEN = 56
_RECIPIENT_OFF = 4
_TYPE_OFF = 6
#: The Send Message dialog's type ordinal for "Send diplomatic missive". "Send gold"
#: is 1 (`nation_orders._GOLD_TYPE_SEND_GOLD`); 4 is what the client wrote here, in
#: all four captures.
TYPE_DIPLOMATIC_MISSIVE = 4
_BODY_OFF = 11
#: The "Propose a non-aggression pact" body, byte-for-byte as the client wrote it.
#: Identical in every capture, to every recipient, across two separate client runs.
#: It is opaque -- high entropy, no readable text -- so it is carried verbatim and
#: never synthesised. It is specific to THIS verb.
_NAP_BODY = bytes.fromhex(
    "2faa1424b659d57af7927c0c8930d1705afb950ded8c6e00b325948720"
    "c967e29f2cbb54c4384cde7be29021d1"
)
assert len(_NAP_BODY) == RECORD_LEN - _BODY_OFF

#: Length of the whole "Declare War" record, measured. Longer than the proposal's.
WAR_RECORD_LEN = 78
#: The Send Message dialog's type ordinal for a declaration of war.
TYPE_DECLARE_WAR = 3
#: The "Declare War" body, byte-for-byte as the client wrote it. Identical across two
#: separate client runs against the same recipient. Opaque, carried verbatim, and
#: specific to THIS verb -- it must never be reused for another.
_WAR_BODY = bytes.fromhex(
    "3999b423d86df0953c9eb836d948b2e76b1eeae0a32e90b85def6a16af"
    "6f0bb65bf7661abf1f28b74589bc4ec173abd24be67a5aef61158a38b9"
    "1937a65cf56a1acc10"
)
assert len(_WAR_BODY) == WAR_RECORD_LEN - _BODY_OFF


@dataclass(frozen=True)
class NonAggressionProposal:
    """One queued "Propose a non-aggression pact" missive."""

    recipient_nation: int


@dataclass(frozen=True)
class WarDeclaration:
    """One queued "Declare War" missive.

    Against a nation we hold a pact with this is the ONLY verb the client offers, and
    it is therefore also how a pact is cancelled -- there is no separate "break pact"
    button on the real screen.
    """

    recipient_nation: int


def _record(recipient_nation: int, *, length: int, type_code: int, body: bytes) -> bytes:
    record = bytearray(length)
    record[_RECIPIENT_OFF] = recipient_nation
    record[_TYPE_OFF] = type_code
    record[_BODY_OFF:] = body
    return bytes(record)


def _read_records(data: bytes, *, length: int, type_code: int, body: bytes) -> list[int]:
    """The recipients of every trailing record of this exact shape, oldest first.

    Walks backward from the message list's terminator for as long as each window matches
    the measured shape exactly -- the type code AND the whole body. A record that does
    not match stops the walk rather than being decoded on a guess: a list mixing gold,
    gems, proposals and declarations needs per-type decoding neither this module nor
    `nation_orders` has (see both module docs).
    """
    terminator = _find_gold_list_terminator(data)
    recipients: list[int] = []
    cursor = terminator
    while cursor - length >= 0:
        start = cursor - length
        record = data[start:cursor]
        if record[:4] != b"\x00\x00\x00\x00" or record[5] != 0:
            break
        if record[_TYPE_OFF] != type_code:
            break
        if record[7:_BODY_OFF] != b"\x00\x00\x00\x00":
            break
        if record[_BODY_OFF:] != body:
            break
        recipients.append(record[_RECIPIENT_OFF])
        cursor = start
    recipients.reverse()
    return recipients


def _checked_recipient(recipient_nation: int) -> int:
    """The recipient, or a refusal.

    The client writes it as a single byte, so a nation id above 255 would silently
    alias -- refused rather than left implicit.
    """
    if type(recipient_nation) is not int or isinstance(recipient_nation, bool):
        raise ValueError(f"recipient_nation must be an int, not {type(recipient_nation).__name__}")
    if not 0 <= recipient_nation <= 255:
        raise ValueError(f"recipient_nation {recipient_nation} does not fit one byte")
    return recipient_nation


def read_war_declarations(data: bytes) -> list[WarDeclaration]:
    """The declarations of war queued in this `.2h`, in the order the client wrote them."""
    return [
        WarDeclaration(recipient_nation=nation)
        for nation in _read_records(
            data, length=WAR_RECORD_LEN, type_code=TYPE_DECLARE_WAR, body=_WAR_BODY)
    ]


def append_war_declaration(data: bytes, recipient_nation: int) -> bytes:
    """Queue "Declare War" on `recipient_nation`.

    Byte-for-byte what the real client writes: the output of this function on the
    control capture equals the client's own file (`tests/dominions/test_declare_war.py`).

    Against a nation we hold a non-aggression pact with this is ALSO the cancel: the
    client offers no other verb. It does not take effect at once -- the pact's own
    notice period (the `N` in the engine's `NAP-N` relation, 3 in the game this was
    captured from) must pass before hostilities can start, and pricing that delay is the
    caller's job, not this module's. Contact is NOT checked here, for the same reason as
    `append_nap_proposal`: the engine is the authority on whether a missive is deliverable.
    """
    recipient = _checked_recipient(recipient_nation)
    terminator = _find_gold_list_terminator(data)
    out = bytearray(data)
    out[terminator:terminator] = _record(
        recipient, length=WAR_RECORD_LEN, type_code=TYPE_DECLARE_WAR, body=_WAR_BODY)
    return bytes(out)


def read_nap_proposals(data: bytes) -> list[NonAggressionProposal]:
    """The non-aggression proposals queued in this `.2h`, in the order the client wrote them."""
    return [
        NonAggressionProposal(recipient_nation=nation)
        for nation in _read_records(
            data, length=RECORD_LEN, type_code=TYPE_DIPLOMATIC_MISSIVE, body=_NAP_BODY)
    ]


def append_nap_proposal(data: bytes, recipient_nation: int) -> bytes:
    """Queue "Propose a non-aggression pact" to `recipient_nation`.

    Byte-for-byte what the real client writes: the output of this function on the
    control capture equals the client's own file for all three recipients captured
    (`tests/formats/test_diplomatic_missive.py`).

    The recipient is written as a single byte, as the client writes it, so a nation id
    above 255 would silently alias -- refused rather than left implicit. Contact is NOT
    checked here: the `.2h` carries no relation table this module can read, and the
    engine is the authority on whether a missive reaches its recipient. The caller
    (`agent.decider.DiplomacyDecider`) only proposes to a nation it has recorded a real
    hostility with, which is itself proof of contact.
    """
    recipient = _checked_recipient(recipient_nation)
    terminator = _find_gold_list_terminator(data)
    out = bytearray(data)
    out[terminator:terminator] = _record(
        recipient, length=RECORD_LEN, type_code=TYPE_DIPLOMATIC_MISSIVE, body=_NAP_BODY)
    return bytes(out)


def _report(path: Path) -> None:
    data = path.read_bytes()
    print(f"{path.name}:")
    try:
        proposals = read_nap_proposals(data)
        declarations = read_war_declarations(data)
    except NoGoldListFound as error:
        print(f"  no message list: {error}")
        return
    if not proposals and not declarations:
        print("  no diplomatic missive queued")
    for declaration in declarations:
        print(f"  declare war -> nation {declaration.recipient_nation}")
    for proposal in proposals:
        print(f"  propose non-aggression pact -> nation {proposal.recipient_nation}")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(f"usage: {Path(argv[0]).name} FILE.2h [FILE.2h ...]", file=sys.stderr)
        return 2
    for name in argv[1:]:
        _report(Path(name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
