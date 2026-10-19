"""Specific spell IDs in five native 6.36 commander round slots.

UI captures establish five LE16 fields at136..145. This does not decode generic
round orders, grant spell eligibility, or prove execution. See the thug equipment
audit for the native before/after witnesses. Callers seal returned orders.
"""
import sqlite3
import struct
from pathlib import Path

from dominions.formats.carried_resources import read_order_resources


def write_slot(data, commander, slot, spell_id, db):
    """Replace one zero-based slot; preserve all other order and inventory bytes.

    Only positive database spell IDs are supported. Generic orders and clearing
    need independent native witnesses. Research, effective paths, spell kind,
    fatigue, gems and tactical eligibility belong to the caller's planning gate.
    """
    if type(slot) is not int or not 0 <= slot < 5:
        raise ValueError('spell slot must be an integer in 0..4')
    if type(spell_id) is not int or not 1 <= spell_id <= 65535:
        raise ValueError('positive 16-bit spell ID required')
    read_order_resources(data, commander)  # same-file identity and complete block
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
        rows = conn.execute('SELECT id FROM spells WHERE id = ?', (str(spell_id),)).fetchall()
    if len(rows) != 1:
        raise ValueError('unknown or ambiguous spell ID')
    result = bytearray(data)
    struct.pack_into('<H', result, commander.offset + 136 + 2 * slot, spell_id)
    return bytes(result)


def read_slots(data, commander):
    """Read five native requested-spell words from a same-file commander.

    Zero words are preserved without interpreting generic round orders. These
    are player orders, not observed invocations or casting eligibility.
    """
    read_order_resources(data, commander)
    return list(struct.unpack_from('<5H', data, commander.offset + 136))
