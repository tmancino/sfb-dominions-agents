"""Expose current native scouting prose to existing fair-information estimators."""
import re
import struct


def confirmed_empty_standing_army(province, turn):
    """Current explicit scouting absence, never absence of PD or hidden units."""
    reports = province.get('scout_message_reports') or []
    return (type(turn) is int and bool(reports)
            and all(type(r.get('turn')) is int and r['turn'] == turn
                    and r.get('text', '').startswith('The province is free from enemy military units.')
                    for r in reports))


def apply_scout_reports(provinces, messages, turn):
    """Attach unambiguous reports by native type-5 province reference.

    Preserve the full report, including unrecognized descriptions. Only explicit
    local-defence sentences populate PD input; numeric enemy PD is never read.
    Multiple differing reports for one province are retained but not resolved by
    arbitrary ordering. Call with the current turn's decoded inbox only.
    """
    reports = {}
    for message in messages:
        if message['type_code'] == 5:
            province = struct.unpack_from('<i', bytes.fromhex(message['header_hex']))[0]
            reports.setdefault(province, []).append(message)
    for province in provinces:
        matches = reports.get(province['province_id'], [])
        if not matches:
            continue
        province['scout_message_reports'] = [
            {'turn': turn, 'message_index': m['index'], 'offset': m['offset'],
             'type_code': 5, 'text': m['text']}
            for m in matches]
        descriptions = [re.findall(r'The local defence of this province[^.]*\.', m['text'])
                        for m in matches]
        if all(len(d) == 1 for d in descriptions) and len({d[0] for d in descriptions}) == 1:
            province['defense_description'] = descriptions[0][0]
            province['defense_report_turn'] = turn
            province['defense_report_basis'] = 'native current-turn scouting message'


def held_laboratory(province, nation, turn):
    """Lab access for an owned caster; field owner can be the besieger.

    Clockwork Horrors paid native witness: /tmp/astra-siege-summon-20260911.
    Caller must independently establish a living owned caster at this province.
    """
    if province.get('has_lab') is not True:
        return False
    if province.get('owner') == nation and not province.get('under_siege'):
        return True
    return held_fort(province, turn)


def held_fort(province, turn):
    """Current defender-side siege report proves fort access for owned residents."""
    reports = province.get('scout_message_reports') or []
    return bool(province.get('has_fort') and reports and all(
        r.get('turn') == turn and r.get('text', '').startswith('The besieging enemy army is ')
        for r in reports))
