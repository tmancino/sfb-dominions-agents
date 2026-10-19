"""Native turn-message records, including text omitted by province-history readers.

Dom6 native get_mess reads 37 header bytes followed by rolling-XOR text. This
read_messages locates the table through surrounding section boundaries;
semantic header interpretation remains separate work. Unknown types are retained.
"""
import struct


def read_messages(data, nation_id):
    """Locate the native inbox between structural section boundaries.

    The preceding section ends in -1 and up to20 score words. The inbox ends
    in -1, followed by2000 bytes and the checked native war-matrix header.
    Recipient validation disambiguates starts within header padding. No known
    message type or English text is required. Validated structurally on98 native
    campaign turns; unsupported/empty layouts fail explicitly rather than hide
    missing messages. Table completeness beyond this layout is not established.
    """
    if type(nation_id) is not int or not 0 <= nation_id < 500:
        raise ValueError('valid player nation required')
    ends = []
    pos = 0
    marker = struct.pack('<I',0x1e1f)
    while (pos := data.find(marker,pos)) >= 0:
        end = pos-2000
        if end >= 4 and data[end-4:end] == b'\xff'*4:
            ends.append(end)
        pos += 1
    if len(ends) != 1:
        raise ValueError('missing or ambiguous native inbox end boundary')
    end = ends[0]
    view = memoryview(data)[:end]
    candidates = {}
    attempted = set()
    pos = 0
    while (pos := data.find(b'\xff'*4,pos,end)) >= 0:
        for words in range(21):
            start = pos+4+4*words
            if start in attempted or start+41 >= end:
                continue
            attempted.add(start)
            # Native inbox filtering also accepts 1000+nation recipients
            # (read-message UI subtracts 0x3e8 before comparison). Awakening
            # announcements use this form and can be the first inbox record.
            if struct.unpack_from('<h',data,start+36)[0] not in (nation_id,1000+nation_id,-2):
                continue
            try:
                result = read_at(view,start)
            except ValueError:
                continue
            if result['end'] == end and result['messages']:
                candidates[start] = result
        pos += 1
    if len(candidates) != 1:
        raise ValueError('missing or ambiguous native inbox start boundary')
    result = next(iter(candidates.values()))
    return {**result, 'nation_id': nation_id,
            'boundary_basis': 'native preceding terminator and following war-matrix section'}


def read_at(data, offset):
    """Read sparse indexed messages through their -1 terminator, without mutation.

    Preserve raw bytes, indices, newlines, and ##EFF effects. The native reader's
    3500-byte text buffer bounds decoding. No substring scanning, text guessing,
    or known-type filter is used to decide which messages exist.
    """
    if type(offset) is not int or not 0 <= offset <= len(data):
        raise ValueError('valid message table offset required')
    pos = offset
    previous = -1
    rows = []
    while True:
        if pos+4 > len(data):
            raise ValueError('truncated message index or missing terminator')
        start = pos
        index = struct.unpack_from('<i', data, pos)[0]
        pos += 4
        if index == -1:
            return {'offset': offset, 'end': pos, 'messages': rows}
        if not previous < index <= 9999:
            raise ValueError('invalid or non-increasing message index')
        previous = index
        if pos+37 > len(data):
            raise ValueError('truncated message header')
        header = bytes(data[pos:pos+37])
        pos += 37
        key = 120
        body = bytearray()
        for _ in range(3500):
            if pos >= len(data):
                raise ValueError('truncated message text')
            value = data[pos] ^ key
            pos += 1
            if value == 0:
                break
            body.append(value)
            key = (key+value) & 255
        else:
            raise ValueError('unterminated or oversized message text')
        rows.append({'index': index, 'offset': start, 'end': pos,
                     'type_code': header[36], 'header_hex': header.hex(),
                     'text': body.decode('latin1'), 'text_bytes_hex': body.hex(),
                     'raw_record_hex': bytes(data[start:pos]).hex()})
