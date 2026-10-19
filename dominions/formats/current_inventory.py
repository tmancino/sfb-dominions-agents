"""Refresh rebuilt orders from current native commander inventory observations."""
from pathlib import Path

from dominions.formats import decode_2h, seal_2h, trn_commanders, trn_roster
from dominions.formats.birth_2h import inventory_body, resource_body
from dominions.formats.carried_resources import read_detail_resources


def refresh(orders: bytes, trn: bytes, db, commander_ids) -> bytes:
    """Replace stale items and carried resources; preserve all other order fields.

    Run during turn preparation, before any transfers or equipment orders. Missing
    native details fail rather than restore last turn's inventory or assume zero.
    """
    a, b = decode_2h.read_header(orders), decode_2h.read_header(trn)
    if (a.turn, a.game_id) != (b.turn, b.game_id):
        raise ValueError('inventory refresh requires matching current turn and game')
    wanted = set(commander_ids)
    current = trn_roster.current_records(trn, decode_2h.hp_by_type_from_db(Path(db)))
    native = {c.instance_id: c for c in trn_commanders.read_commanders(trn, db, records=current)
              if c.instance_id in wanted and c.detail_offset is not None}
    if set(native) != wanted:
        raise ValueError(f'current native commander inventory unavailable: {sorted(wanted - set(native))}')
    records = decode_2h.unit_records(orders, decode_2h.hp_by_type_from_db(Path(db)))
    rebuilt_by_id = {}
    for commander in decode_2h.find_commanders(orders, records):
        rebuilt_by_id.setdefault(commander.instance_id, []).append(commander)
    out = bytearray(orders)
    for iid in sorted(wanted):
        matches = rebuilt_by_id.get(iid, ())
        if len(matches) != 1:
            raise ValueError('rebuilt commander inventory target missing')
        commander = matches[0]
        at = commander.offset + 4
        body = bytearray(out[at:at + 205])
        if len(body) != 205:
            raise ValueError('truncated rebuilt commander body')
        # Explicit empty slots remove items lost or transferred last turn.
        body[20:112] = bytes(92)
        body = inventory_body(body, native[iid].items)
        body = resource_body(body, read_detail_resources(trn, native[iid].detail_offset, iid))
        out[at:at + 205] = body
    return seal_2h.seal(bytes(out))
