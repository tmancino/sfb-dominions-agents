"""Current player siege lifecycle reports; field ownership is not fort ownership."""
import re

_PATTERNS = (
    ('stalled', r'^The fortification in (.+?) is unharmed, we need more men to breach it\.'),
    ('breached', r'^The entrance to the fortification in (.+?) has been breached\.'),
    ('reducing', r'^We have started to destroy the fort in (.+?)\.'),
    ('captured', r'^There was a battle at the fortress of (.+?)\.\s+We captured the fortress!'),
    ('invested', r'^There was a battle in (.+?)\.\s+Most of the province has been conquered by our forces, but there is an enemy fortress here'),
)

_DEFENSIVE_NAME = re.compile(r'^We are under siege in (.+?)(?: and our walls are .+)?\.$')
_DEFENSIVE_CAPTURE = re.compile(
    r'^There was a battle at our fortress in (.+?)\.\s+The Enemy captured our fortress!$'
)
_BESIEGER_SIZE = re.compile(r'^The besieging enemy army is about (\d+) units large\.')


def current(obs):
    status = getattr(obs, 'message_status', {}) or {}
    if not status.get('decoded') or status.get('turn') != obs.turn:
        return []
    rows = []
    for message in obs.messages:
        text = message.get('text', '')
        if 'The enemy might storm the fort' in text:
            continue  # Native defensive breach; never authorize attacking our own fort.
        for phase, pattern in _PATTERNS:
            match = re.match(pattern, text)
            if not match:
                continue
            provinces = [p for p in obs.provinces if match[1] in
                         (p.get('name'), p.get('original_name'))]
            if len(provinces) != 1:
                break
            p = provinces[0]
            if p.get('owner') != obs.nation_id or not p.get('has_fort'):
                break
            rows.append(dict(turn=obs.turn, province=p['province_id'], phase=phase,
                             message_index=message.get('index'), text=text,
                             breach_confirmed=phase == 'breached',
                             fort_capture_confirmed=phase == 'captured'))
            break
    return rows


def defensive_current(obs):
    """Return current, explicit reports that one of *our* forts is besieged.

    A surface owner is deliberately not consulted here: the native prose says
    ``our fortress`` and the type-5 header associates the scout report with a
    specific province before perception exposes it as ``scout_message_reports``.
    Reports without an unambiguous province, or from another turn, are ignored.
    A same-turn native capture report clears the objective.
    """
    status = getattr(obs, 'message_status', {}) or {}
    if not status.get('decoded') or status.get('turn') != obs.turn:
        return []
    provinces = list(getattr(obs, 'provinces', ()) or ())
    by_name = {}
    for p in provinces:
        for key in (p.get('name'), p.get('original_name')):
            if key:
                rows = by_name.setdefault(key, [])
                if not any(q.get('province_id') == p.get('province_id') for q in rows):
                    rows.append(p)
    captured = set()
    explicit = {}
    raw_types = {m.get('index'): m.get('type_code') for m in (getattr(obs, 'messages', ()) or ())}
    for message in getattr(obs, 'messages', ()) or ():
        text = message.get('text', '')
        match = _DEFENSIVE_CAPTURE.match(text)
        if match:
            if message.get('type_code') != 4:
                continue
            matches = by_name.get(match.group(1), ())
            if len(matches) == 1:
                captured.add(matches[0]['province_id'])
            continue
        match = _DEFENSIVE_NAME.match(text)
        if not match:
            continue
        if message.get('type_code') != 1:
            continue
        matches = by_name.get(match.group(1), ())
        if len(matches) != 1 or not matches[0].get('has_fort'):
            continue
        p = matches[0]
        explicit[p['province_id']] = dict(
            turn=obs.turn, province=p['province_id'], message_index=message.get('index'),
            text=text, basis='current native message explicitly says our fort is under siege',
            enemy_count=None,
        )
    rows = []
    for p in provinces:
        pid = p.get('province_id')
        if pid in captured or not p.get('has_fort'):
            continue
        row = explicit.get(pid)
        for report in p.get('scout_message_reports') or ():
            if report.get('turn') != obs.turn:
                continue
            if report.get('type_code') != 5 and raw_types.get(report.get('message_index')) != 5:
                continue
            match = _BESIEGER_SIZE.match(report.get('text', ''))
            if not match:
                continue
            if row is None:
                # The decoded type-5 header is the province identity.  This is
                # sufficient evidence even when the prose omits the name.
                row = dict(turn=obs.turn, province=pid, message_index=report.get('message_index'),
                           text=report['text'], basis='current native scout message identifies besieging army',
                           enemy_count=int(match.group(1)))
            else:
                row['enemy_count'] = int(match.group(1))
                row['scout_message_index'] = report.get('message_index')
        if row is not None:
            rows.append(row)
    return rows
