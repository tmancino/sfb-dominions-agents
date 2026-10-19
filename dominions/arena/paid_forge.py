"""Experimental Fire Sword transaction, pending live eligibility integration.

Only the observed Marignon Inquisitor / five-Fire recipe is supported. This
does not establish research, effective paths, discounts or laboratory access.
Do not connect it to live play without those current-state gates.
"""
import struct
from pathlib import Path

from dominions.arena.stock_candidates import framed_candidate
from dominions.formats import decode_2h as D
from dominions.formats.seal_2h import seal


def fire_sword(orders: bytes, *, commander_id: int, turn: int, game_id: int,
               db: Path) -> bytes:
    """Atomically set an idle Inquisitor's order and pay five Fire, then seal.

    Refuse replacement/repeated orders until cancellation refunds are verified.
    The caller retains the unchanged input if any validation fails.
    """
    header = D.read_header(orders)
    if (type(turn) is not int or type(game_id) is not int
            or header.turn != turn or header.game_id != game_id):
        raise ValueError("forge transaction requires the expected game and turn")
    hp = D.hp_by_type_from_db(Path(db))
    records = D.unit_records(orders, hp)
    own = [r for r in records if r.instance_id == commander_id]
    if len(own) != 1 or own[0].nation != 61 or own[0].type_id != 149 or own[0].current_hp <= 0:
        raise ValueError("experimental recipe requires one living Marignon Inquisitor")
    commanders = [c for c in D.find_commanders(orders, records) if c.instance_id == commander_id]
    if len(commanders) != 1:
        raise ValueError("commander order block is not unique")
    commander = commanders[0]
    if D.read_move_order(orders, commander).order != 0:
        raise ValueError("refusing to replace an existing order or charge twice")
    needle = b"\xff" * 4 + struct.pack("<I", 61) + b"\x02\x31"
    if orders.count(needle) != 1:
        raise ValueError("Marignon order section is not unique")
    start = orders.index(needle) + 4
    end = orders.find(b"\x86\x22\xf4\x00\xf5\x00\xf6\x00\xf7\x00", start)
    if end < 0:
        raise ValueError("order section end absent")
    candidate = framed_candidate(orders[start:end])
    stock = candidate["values"][0]
    if stock < 5:
        raise ValueError("insufficient Fire gems")
    out = bytearray(D.write_forge_magic_item(orders, commander, 1, Path(db)))
    struct.pack_into("<I", out, start + candidate["section_offset"], stock - 5)
    return seal(bytes(out))
