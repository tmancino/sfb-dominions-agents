"""Conserving resource transfers against an explicitly witnessed orders snapshot.

Treasury geometry is not yet generally decoded. Callers must supply the offset
measured for this exact file and its SHA256, never an offset from another game.
This low-level writer does not establish laboratory access or transfer legality.
"""
import hashlib
import struct

from dominions.formats.carried_resources import RESOURCE_OFFSETS, read_order_resources


def transfer_from_treasury(data, commander, desired, *, treasury_offset, snapshot_sha256):
    """Set requested carried counts, debit/credit treasury atomically; return unsealed bytes.

    Unmentioned paths retain their current counts. All nine resources share the
    40-gem carrying cap (native manual p.47). The file hash binds the external
    treasury witness to a single snapshot, preventing stale-turn offset reuse.
    """
    if hashlib.sha256(data).hexdigest() != snapshot_sha256:
        raise ValueError('treasury witness does not match orders snapshot')
    current = read_order_resources(data, commander)
    if not isinstance(desired, dict) or set(desired) - set(RESOURCE_OFFSETS):
        raise ValueError('unknown resource category')
    if any(type(v) is not int or not 0 <= v <= 40 for v in desired.values()):
        raise ValueError('resource count must be an integer in 0..40')
    target = {**current, **desired}
    if sum(target.values()) > 40:
        raise ValueError('commander carrying capacity exceeded')
    if (type(treasury_offset) is not int or treasury_offset < 64
            or treasury_offset + 36 > commander.offset - 1):
        raise ValueError('invalid witnessed treasury offset')
    stocks = struct.unpack_from('<9I', data, treasury_offset)
    balances = [stock + current[path] - target[path]
                for stock, path in zip(stocks, RESOURCE_OFFSETS)]
    if any(not 0 <= n <= 0xffffffff for n in balances):
        raise ValueError('insufficient treasury resources or overflow')
    out = bytearray(data)
    struct.pack_into('<9I', out, treasury_offset, *balances)
    for path, offset in RESOURCE_OFFSETS.items():
        out[commander.offset + offset] = target[path]
    return bytes(out)


def transfer_with_structural_treasury(data, commander, desired, *, nation):
    """Conserving transfer using the measured native treasury layout.

    Laboratory access and commander ownership must still be checked by the caller.
    Unsupported or ambiguous treasury geometry refuses before any bytes change.
    The existing exact-snapshot writer remains the single transaction implementation.
    """
    from dominions.formats.gem_treasury import locate

    return transfer_from_treasury(
        data, commander, desired, treasury_offset=locate(data, nation),
        snapshot_sha256=hashlib.sha256(data).hexdigest())
