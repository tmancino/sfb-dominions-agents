"""Observed school levels in the native 6.36 reconstruction research block.

Two independent UI witnesses cover developed and early Ulm states. The anchor is
shared with native orders reconstruction; this does not read enemy school levels
or infer research from aggregate scores. See the thug equipment audit.
"""
import hashlib
import struct

from dominions.formats.decode_2h import NotA2hFile, read_header
from dominions.formats.reconstruct_2h import A3, run3_length


def read(data: bytes, *, nation: int | None = None) -> dict:
    try:
        header = read_header(data)
    except NotA2hFile as error:
        raise ValueError("invalid research header") from error
    if not header.known_build:
        raise ValueError('unsupported research header')
    if len(data) < 30:
        raise ValueError('truncated nation header')
    owner = struct.unpack_from('<I', data, 26)[0]
    if not 0 < owner < 0xffff or (nation is not None and (type(nation) is not int or nation != owner)):
        raise ValueError('research requires the owning player file')
    start = data.find(A3)
    if start < 0:
        raise ValueError('research block missing')
    end = start + run3_length(data, start)
    if end > len(data):
        raise ValueError('truncated research block')
    # Levels begin immediately after the ID-list sentinel, not a fixed
    # distance before the end: the final counted array can grow independently.
    offset = start + len(A3)
    while struct.unpack_from('<H', data, offset)[0] != 0xffff:
        offset += 2
    offset += 2
    levels = struct.unpack_from('<7H', data, offset)
    if any(level > 9 for level in levels):
        raise ValueError('invalid research school level')
    return {'turn': header.turn, 'nation_id': owner, 'levels': dict(enumerate(levels)), 'offset': offset,
            'source_sha256': hashlib.sha256(data).hexdigest(),
            'scope': 'own native research block; reconstruction anchor'}
