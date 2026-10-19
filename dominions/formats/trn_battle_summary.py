"""Experimental native battle-summary tables, independent of fog-limited rosters.

One UI reference and six archived arena reports establish the small-count layout.
This is not a complete turn-message decoder. Nation, province and winner linkage
must come from the containing message, not a guess based on the surviving army.
"""

MARKER = b'BCD\x17\x19\x64'


def read_at(data, offset):
    """Decode a caller-located table; fail explicitly on unvalidated encodings.

    Groups 0/1, 2/3, 4/5 are before/after attacker, defender and defender PD.
    Six compact integer fields follow the unit type. Only soldier and commander counts
    are interpreted here; other fields remain raw. Post-battle retreat losses
    are not necessarily included in the summary's killed count.
    """
    if type(offset) is not int or offset < 0 or data[offset:offset+6] != MARKER:
        raise ValueError('native summary marker required')
    pos = offset + len(MARKER)
    rows = []
    seen = set()
    previous = -1
    while pos < len(data) and data[pos] != 255:
        start = pos
        group = data[pos]
        pos += 1
        if group > 5 or group < previous or pos >= len(data):
            raise ValueError('unsupported summary group or truncated table')
        previous = group
        unit_type = data[pos]
        pos += 1
        if unit_type == 129:
            if pos + 2 > len(data):
                raise ValueError('truncated summary unit type')
            unit_type = int.from_bytes(data[pos:pos+2], 'little')
            pos += 2
        elif unit_type >= 128:
            raise ValueError('unsupported summary unit encoding')
        fields = []
        for _ in range(6):
            if pos >= len(data):
                raise ValueError('truncated summary counters')
            value = data[pos]
            pos += 1
            if value == 129:
                # Dom6.36 getbattlecount at 0x1004ef27c: signed-byte
                # escape then signed LE16; 0x81 observed in native reports.
                if pos + 2 > len(data):
                    raise ValueError('truncated extended summary counter')
                value = int.from_bytes(data[pos:pos+2], 'little', signed=True)
                pos += 2
                if value < 0:
                    raise ValueError('negative summary counter')
            elif value >= 128:
                raise ValueError('unsupported summary counter encoding')
            fields.append(value)
        if (group, unit_type) in seen:
            raise ValueError('duplicate summary unit type within group')
        seen.add((group, unit_type))
        rows.append({'offset': start, 'group': group, 'type_id': unit_type,
                     'soldiers': fields[0], 'commanders': fields[1], 'raw_fields': fields})
    if pos >= len(data) or not rows:
        raise ValueError('missing summary terminator or empty table')
    return {'offset': offset, 'end': pos+1, 'rows': rows,
            'scope': 'experimental compact-count summary; message linkage not decoded'}


def counts(table):
    """Per-group battle deaths; never count province defence as mobile soldiers."""
    result = {}
    for group, role in ((0, 'attacker'), (2, 'defender'), (4, 'province_defence')):
        before = {r['type_id']: r for r in table['rows'] if r['group'] == group}
        after = {r['type_id']: r for r in table['rows'] if r['group'] == group+1}
        if not before and not after:
            continue
        # Native summaries can retain kill-credit-only entries for combat
        # creatures with zero standing counts (observed Hydra Hatchling1842).
        # They must stay in raw rows but do not create negative casualties.
        totals = {}
        for kind in ('soldiers', 'commanders'):
            total = sum(r[kind] for r in before.values())
            survivors = sum(r[kind] for r in after.values())
            increases = sorted(t for t in set(before) | set(after)
                               if after.get(t, {}).get(kind, 0) > before.get(t, {}).get(kind, 0))
            totals[kind] = {'total': total, 'survived': survivors,
                            'killed': None if increases else total-survivors}
            if increases:
                totals[kind].update(unresolved_types=increases,
                                    reason='post-battle type count increased; death accounting unresolved')
        result[role] = totals
    return result


def counts_by_type(table):
    """Retain unit-type/role losses for valuation from a decoded summary table.

    Same evidence limits as counts(). Any increase makes the entire side/role
    death attribution unknown: transformations or generated units can invalidate
    apparent losses of another type. Province defence remains a separate group.
    These summary labels alone do not establish persistent identity agreement.
    """
    aggregate = counts(table)
    result = {}
    for group, side in ((0, 'attacker'), (2, 'defender'), (4, 'province_defence')):
        if side not in aggregate:
            continue
        before = {r['type_id']: r for r in table['rows'] if r['group'] == group}
        after = {r['type_id']: r for r in table['rows'] if r['group'] == group+1}
        result[side] = {}
        for tid in sorted(set(before) | set(after)):
            result[side][tid] = {}
            for role in ('soldiers', 'commanders'):
                total = before.get(tid, {}).get(role, 0)
                survived = after.get(tid, {}).get(role, 0)
                result[side][tid][role] = {
                    'total': total, 'survived': survived,
                    'killed': None if aggregate[side][role]['killed'] is None else total-survived,
                }
    return result
