"""Read -- and, for alchemy only, write -- the Dominions 6.36 nation resource treasury.

Native UI witnesses cover two pretender-name lengths and early/advanced turns;
orders, player turns and master state agree on the separate nine-resource control.
Reading is general. WRITING is not: `convert` is the single alchemy transaction
this layout has been natively proven to carry, and nothing here is permission to
forge, transfer or otherwise spend these resources.

ALCHEMY LIVES HERE, in the `.2h` the client writes (documents/alchemy-write.md).
The Convert Gems dialog writes no commander order byte, so where its new totals
went was an open question. Driving the real client in the container against three
scratch copies of the same turn-1 save, and byte-diffing each resulting `.2h`
against a control that only opened and re-saved the same turn, answers it: the
ONLY payload bytes that move are two of these nine uint32 counters.

    control (no click)          earth 40, astral 1, fire 4
    earth row, right icon x3    earth 34, astral 4   -- offsets locate+12, locate+16
    then left icon x4           earth 36, astral 0   -- the same two offsets
    fire row, right icon x2     fire  0, astral 3    -- offsets locate+0,  locate+16

Everything else that differs between those files is the client's own save header
(bytes 0x22..0x2f) and the trailing `seal_2h` checksum. Hosting proves the engine
honours it: the control hosted to earth 45 (40 + 5 income), the client's own
alchemy file to earth 39 / astral 4, and a `.2h` this module wrote by hand to
earth 39 / astral 4 -- the same numbers, from the same engine.
"""
import struct

from dominions.formats.carried_resources import RESOURCE_OFFSETS
from dominions.formats.trn_commanders import _treasury_offset

#: Every conversion goes through the astral hub, at two old gems per new gem,
#: in either direction (dom6manual.pdf p.82; both directions natively captured).
ALCHEMY_HUB = 'astral'
ALCHEMY_RATE = 2
#: Blood slaves have no row in the Convert Gems dialog at all.
ALCHEMY_EXCLUDED = frozenset({'blood'})


class AlchemyRefused(ValueError):
    """The asked-for conversion is not one the Convert Gems dialog can make.

    Raised rather than clamped, silently rounded or half-applied: a gem total is
    nation state the engine will happily host, so a guessed one is a corrupted
    game, not a bad turn.
    """


def locate(data: bytes, nation: int) -> int:
    """Resolve variable name and measured arrays; refuse unsupported geometry."""
    name = _treasury_offset(data, nation) + 600
    end = data.find(b'\x4f', name, name + 256)
    if end < name or end == name:
        raise ValueError('missing nation pretender name terminator')
    end += 1
    # Three parallel 500-entry uint16 arrays follow their count. Do not infer
    # another layout merely because a plausible balance vector occurs nearby.
    if end + 3228 > len(data):
        raise ValueError('truncated nation gem treasury')
    if struct.unpack_from('<I', data, end + 174)[0] != 500:
        raise ValueError('unsupported nation array geometry')
    for offset in (178, 1178, 2178):
        if data[end + offset:end + offset + 10] != b'\xff' * 10:
            raise ValueError('unsupported nation array prefix')
    if data[end + 3178:end + 3192] not in (bytes(14), b'\x01' + bytes(13)):
        raise ValueError('unsupported gem treasury prefix')
    return end + 3192


def read(data: bytes, nation: int) -> dict[str, int]:
    return dict(zip(RESOURCE_OFFSETS, struct.unpack_from('<9I', data, locate(data, nation))))


def convert(data: bytes, nation: int, *, source: str, target: str, gems: int) -> bytes:
    """Alchemise `gems` of `source` into `gems // 2` of `target`; return UNSEALED bytes.

    Exactly one of `source`/`target` must be the astral hub -- the dialog has no
    row between two non-astral paths, and chaining X -> astral -> Y is two calls,
    which is also how the engine charges it (4:1 overall, p.82).

    `gems` is the count SPENT, and must be a positive multiple of two that the
    source pile actually holds; the client's own arrow cannot spend a half gem
    and cannot spend a gem that is not there (four pearls absorbed four clicks of
    the astral -> earth arrow and produced two earth gems, then stopped).

    Seal with `seal_2h.seal` before hosting, exactly like the order writers.
    """
    paths = list(RESOURCE_OFFSETS)
    for name, value in (('source', source), ('target', target)):
        if value not in paths:
            raise AlchemyRefused(f'{name} {value!r} is not one of the nine gem currencies')
    if source == target:
        raise AlchemyRefused('alchemy converts between two different currencies')
    bad = {source, target} & ALCHEMY_EXCLUDED
    if bad:
        raise AlchemyRefused(
            f"{', '.join(sorted(bad))} has no row in the Convert Gems dialog and "
            'cannot be alchemised')
    if ALCHEMY_HUB not in (source, target):
        raise AlchemyRefused(
            f'{source} -> {target} is not on the dialog: every conversion goes '
            f'through the {ALCHEMY_HUB} hub, one call each way')
    if isinstance(gems, bool) or not isinstance(gems, int) or gems <= 0:
        raise AlchemyRefused('the gems spent must be a positive whole count')
    if gems % ALCHEMY_RATE:
        raise AlchemyRefused(
            f'{gems} is not a multiple of {ALCHEMY_RATE}: the dialog converts '
            f'{ALCHEMY_RATE} old gems to 1 new gem and cannot spend a remainder')
    at = locate(data, nation)
    stock = list(struct.unpack_from('<9I', data, at))
    spend, gain = paths.index(source), paths.index(target)
    if stock[spend] < gems:
        raise AlchemyRefused(
            f'{stock[spend]} {source} gems in the treasury cannot pay {gems}')
    stock[spend] -= gems
    stock[gain] += gems // ALCHEMY_RATE
    out = bytearray(data)
    struct.pack_into('<9I', out, at, *stock)
    return bytes(out)
