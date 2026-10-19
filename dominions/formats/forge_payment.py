"""Conserving forge transactions from explicit current cost quotes.

Native 6.36 witnesses: Greatsword of Sharpness E3 and Charcoal Shield E9/F4,
including cancellation refunds. This does not calculate smith discounts or
validate research, laboratory access, item uniqueness or effective magic paths.
"""
import hashlib
import sqlite3
import struct

from dominions.formats import decode_2h, gem_treasury
from dominions.formats.carried_resources import RESOURCE_OFFSETS, read_order_resources

PATH_NAMES = dict(zip('FAWESDNGB', RESOURCE_OFFSETS))


def _paths(db, item_id):
    with sqlite3.connect(db) as conn:
        rows = conn.execute('SELECT mainpath,secondarypath FROM BaseI WHERE id = ?',
                            (str(item_id),)).fetchall()
    if len(rows) != 1:
        raise ValueError('unknown or ambiguous forge item')
    primary, secondary = rows[0]
    if primary not in PATH_NAMES or secondary and secondary not in PATH_NAMES:
        raise ValueError('unsupported forge resource path')
    if primary == secondary:
        raise ValueError('duplicate forge resource path')
    return PATH_NAMES[primary], PATH_NAMES[secondary] if secondary else None


def _check(data, commander, snapshot_sha256):
    if hashlib.sha256(data).hexdigest() != snapshot_sha256:
        raise ValueError('forge quote does not match current orders snapshot')
    read_order_resources(data, commander)  # validates same-file commander anchor


def write_paid_forge(data, commander, item_id, db, *, nation, costs_by_path, snapshot_sha256):
    """Write item/order/payment together; debit the current treasury atomically.

    Only a blank hold order may be replaced. Cancel any paid order explicitly
    first so a stale payment cannot disappear. Quotes must include every item
    path. Amounts above 255 refuse pending wider payment-field native evidence.
    Returns unsealed bytes, as other format writers do.
    """
    _check(data, commander, snapshot_sha256)
    at = commander.offset
    if data[at + 164] != 0 or any(data[at + 116:at + 128]):
        raise ValueError('forge requires a blank hold order; cancel prior orders first')
    paths = _paths(db, item_id)
    required = {p for p in paths if p is not None}
    if (not isinstance(costs_by_path, dict) or set(costs_by_path) != required
            or any(type(v) is not int or not 0 <= v <= 255 for v in costs_by_path.values())):
        raise ValueError('complete supported path cost quote required')
    stock = gem_treasury.read(data, nation)
    if any(cost > stock[path] for path, cost in costs_by_path.items()):
        raise ValueError('insufficient forge resources')
    out = bytearray(decode_2h.write_forge_magic_item(data, commander, item_id, db))
    treasury = gem_treasury.locate(data, nation)
    for path, cost in costs_by_path.items():
        struct.pack_into('<I', out, treasury + 4 * list(RESOURCE_OFFSETS).index(path), stock[path] - cost)
    struct.pack_into('<II', out, at + 120, costs_by_path[paths[0]], costs_by_path[paths[1]] if paths[1] else 0)
    return bytes(out)


def cancel_paid_forge(data, commander, db, *, nation, snapshot_sha256):
    """Refund recorded path payments and restore a blank hold order."""
    _check(data, commander, snapshot_sha256)
    at = commander.offset
    if data[at + 164] != 11:
        raise ValueError('not a single-turn forge order')
    paths = _paths(db, struct.unpack_from('<H', data, at + 116)[0])
    amounts = struct.unpack_from('<II', data, at + 120)
    if any(v > 255 for v in amounts) or paths[1] is None and amounts[1]:
        raise ValueError('unsupported recorded forge payment')
    stock = gem_treasury.read(data, nation)
    treasury = gem_treasury.locate(data, nation)
    out = bytearray(data)
    for path, amount in zip(paths, amounts):
        if path is None:
            continue
        total = stock[path] + amount
        if total > 0xffffffff:
            raise ValueError('forge refund overflow')
        struct.pack_into('<I', out, treasury + 4 * list(RESOURCE_OFFSETS).index(path), total)
    out[at + 116:at + 128] = bytes(12)
    out[at + 164] = 0
    return bytes(out)
