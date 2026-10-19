"""Teacher-log assassination sightings; identity joins and outcomes remain separate."""

import re

_EVENT = re.compile(
    r'^event_assassin: (.+?) \(unr (\d+), hp (\d+), lnr (\d+)\) '
    r'by (\d+) \((.+?) \(unr (\d+), hp (\d+), lnr (\d+)\)\) '
    r'\(evtnr (\d+)\)$'
)


def extract(log):
    rows = []
    for line_number, line in enumerate(log.splitlines(), 1):
        match = _EVENT.fullmatch(line.strip())
        if match is None:
            continue
        target, target_ref, target_hp, province, attacker_type, attacker, attacker_ref, attacker_hp, attacker_province, event = match.groups()
        rows.append(dict(
            event='assassination_reported', line=line_number,
            target_name=target, target_engine_ref=int(target_ref), target_hp=int(target_hp),
            attacker_name=attacker, attacker_engine_ref=int(attacker_ref),
            reported_attacker_type=int(attacker_type), attacker_hp=int(attacker_hp),
            target_province=int(province), attacker_province=int(attacker_province),
            engine_event=int(event), outcome=None, teacher_only=True,
            identity_join_verified=False,
        ))
    return rows
