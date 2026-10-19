"""Measured Dom6.37 company record; caller must supply a verified slot offset.

This does not discover the auction table or infer bidding legality. Native
cross-turn captures establish name + 50-byte payload framing. Keep undiscovered
fields opaque; roster composition should come from linked commander squads.
"""
import struct
from dataclasses import dataclass


@dataclass(frozen=True)
class CompanyRecord:
    slot: int
    name: str
    commander_number: int
    employer: int | None
    listed_price: int
    contract_turns: int
    next_offset: int


def read_company_at(data: bytes, offset: int) -> CompanyRecord:
    if type(offset) is not int or offset < 0 or offset + 4 > len(data):
        raise ValueError('invalid company offset')
    slot = struct.unpack_from('<I', data, offset)[0]
    if slot >= 10:
        raise ValueError('company slot outside measured bid array')
    start = offset + 4
    end = data.find(b'\x4f', start, min(len(data), start + 101))
    if end < 0 or end == start:
        raise ValueError('missing bounded company name')
    try:
        name = bytes(x ^ 0x4f for x in data[start:end]).decode('utf-8')
    except UnicodeDecodeError as exc:
        raise ValueError('invalid UTF-8 company name') from exc
    if not name.isprintable():
        raise ValueError('nonprintable company name')
    base = end + 1
    if base + 50 > len(data) or data[base + 48:base + 50] != b'\xbc\x68':
        raise ValueError('incomplete or unmeasured company payload')
    commander, employer, price = struct.unpack_from('<IHH', data, base)
    duration = struct.unpack_from('<H', data, base + 38)[0]
    if duration > 3:
        raise ValueError('unmeasured contract duration')
    return CompanyRecord(slot, name, commander,
                         None if employer == 65535 else employer,
                         price, duration, base + 50)


TABLE_MARKER = bytes.fromhex('0201ffffffffffff')


def read_companies(data: bytes) -> list[CompanyRecord]:
    """Locate one complete measured table; unsupported/ambiguous is not empty.

    Slots can have gaps after a company disappears. Never renumber them: the
    native bid writer addresses the stored slot, not the displayed row index.
    """
    tables = []
    search = 0
    while True:
        found = data.find(TABLE_MARKER, search)
        if found < 0:
            break
        search = found + 1
        at = found + len(TABLE_MARKER)
        records = []
        try:
            while True:
                slot = struct.unpack_from('<I', data, at)[0]
                if slot == 0xffffffff:
                    break
                record = read_company_at(data, at)
                if records and record.slot <= records[-1].slot:
                    raise ValueError('company slots must increase')
                records.append(record)
                at = record.next_offset
            tables.append(records)
        except (ValueError, struct.error):
            continue
    if len(tables) != 1:
        raise ValueError('unique complete auction table required')
    return tables[0]
