"""Atomic ritual payment from a current externally validated cost quote.

Native6.37 Clockwork Horrors witness: order9, spell1088, payment9 at+120,
and matching Earth treasury debit produced15 horrors without wealth warnings.
Eligibility and cost calculation belong to the quote producer, not this writer.
"""
import hashlib
import sqlite3
import struct

from dominions.formats import decode_2h, gem_treasury
from dominions.formats.carried_resources import RESOURCE_OFFSETS, read_order_resources


def write_paid_ritual(data, commander, spell_id, db, *, nation, gem_cost, snapshot_sha256,
                      target_province=None):
    """Write a single-turn ritual and debit its primary path in one byte result.

    Refuses occupied orders; no implicit cancellation/refund or repeated payment.
    Costs above255 remain unsupported pending native payment evidence.
    """
    if hashlib.sha256(data).hexdigest() != snapshot_sha256:
        raise ValueError('ritual quote does not match current orders snapshot')
    read_order_resources(data, commander)
    at = commander.offset
    if data[at + 164] != 0 or any(data[at + 116:at + 128]):
        raise ValueError('ritual requires a blank hold order')
    if type(gem_cost) is not int or not 0 <= gem_cost <= 255:
        raise ValueError('supported ritual cost quote required')
    with sqlite3.connect(db) as conn:
        rows = conn.execute('SELECT path1 FROM spells WHERE id=?', (str(spell_id),)).fetchall()
    if len(rows) != 1 or not 0 <= int(rows[0][0]) < len(RESOURCE_OFFSETS):
        raise ValueError('unknown ritual resource path')
    index = int(rows[0][0])
    path = list(RESOURCE_OFFSETS)[index]
    stock = gem_treasury.read(data, nation)
    if gem_cost > stock[path]:
        raise ValueError('insufficient ritual resources')
    out = bytearray(decode_2h.write_cast_ritual_spell(
        data, commander, spell_id, db, target_province=target_province))
    struct.pack_into('<I', out, at + 120, gem_cost)
    struct.pack_into('<I', out, gem_treasury.locate(data, nation) + 4 * index,
                     stock[path] - gem_cost)
    return bytes(out)
