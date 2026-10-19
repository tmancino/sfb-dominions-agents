"""Native bid array and treasury reservation; caller owns current auction legality.

UI witness: Dom6 6.37,41->42 gold changed slot0 and treasury by one.
Does not seal, host, infer auction availability, or promise contract acquisition.
"""
import struct

from dominions.formats.province_orders import treasury_echo_offset

MARKER = bytes.fromhex('7d3701000100')


def write_bid(data, *, slot, amount, province):
    if type(slot) is not int or not 0 <= slot < 10:
        raise ValueError('bid slot must be in0..9')
    if type(amount) is not int or not 0 <= amount <= 65535:
        raise ValueError('bid must be a uint16 amount')
    if amount and (type(province) is not int or not 1 <= province < 65535):
        raise ValueError('paid bid requires a valid arrival province')
    if not amount and province is not None:
        raise ValueError('cancelled bid must clear arrival province')
    hits=[i for i in range(len(data)) if data.startswith(MARKER,i)]
    if len(hits)!=1 or hits[0]+46>len(data):
        raise ValueError('unique complete native bid array required')
    base=hits[0]+len(MARKER)
    gold_offset=treasury_echo_offset(data)
    old=struct.unpack_from('<H',data,base+2*slot)[0]
    gold=struct.unpack_from('<I',data,gold_offset)[0]
    available=gold+old-amount
    if not 0 <= available <= 10000000:
        raise ValueError('insufficient gold or invalid replacement reservation')
    out=bytearray(data)
    struct.pack_into('<H',out,base+2*slot,amount)
    struct.pack_into('<H',out,base+20+2*slot,province if amount else 65535)
    struct.pack_into('<I',out,gold_offset,available)
    return bytes(out)
