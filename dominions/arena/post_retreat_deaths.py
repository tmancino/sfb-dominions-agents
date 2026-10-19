"""Offline candidates for explicit disease deaths following a recorded retreat.

Never a live-policy input. Conservative identity and temporal linkage; validation
across captures is required before these candidates enter training labels.
"""

import re
from collections import Counter

_START = re.compile(r"^host_battle: lnr (\d+),")
_WINNER = re.compile(r"^_____ the winner is \d+ _____$")
_RETREAT = re.compile(r"^\s*fleeunitandmount: (.+) \(unr (\d+), hp (-?\d+), lnr -?\d+\) to (\d+)$")
_DEATH = re.compile(r"^(.+) \(unr (\d+), hp (-?\d+), lnr (\d+)\) died from disease$")


def candidates(log, battles, unit_names):
    participants = {}
    counts = Counter()
    province_counts = Counter(b.province for b in battles)
    for battle in battles:
        for unit in battle.units:
            counts[unit.instance_id] += 1
            participants[unit.instance_id] = (battle.province, unit)
    active = None
    finished = False
    retreats = {}
    events = []
    for number, line in enumerate(log.splitlines(), 1):
        start = _START.match(line)
        if start:
            province = int(start[1])
            if province != active:
                finished = False
                retreats.clear()
            active = province
            continue
        if _WINNER.match(line):
            finished = True
        retreat = _RETREAT.match(line)
        if retreat and finished:
            name, ref, hp, destination = retreat.groups()
            ref = int(ref)
            if counts[ref] != 1 or active is None or province_counts[active] != 1:
                continue
            province, unit = participants[ref]
            if province != active or unit_names.get(unit.type_id) != name or int(hp) <= 0:
                continue
            retreats[ref] = (name, int(destination), number, province, unit)
        death = _DEATH.match(line)
        if not death:
            continue
        name, ref, hp, destination = death.groups()
        ref = int(ref)
        evidence = retreats.get(ref)
        if evidence is None or int(hp) > 0:
            continue
        old_name, old_destination, retreat_line, province, unit = evidence
        if name != old_name or int(destination) != old_destination or number <= retreat_line:
            continue
        events.append(
            dict(
                province=province,
                death_province=int(destination),
                line=number,
                retreat_line=retreat_line,
                name=name,
                engine_unit_ref=ref,
                instance_id=ref,
                nation=unit.nation,
                type_id=unit.type_id,
                hp=int(hp),
                cause="disease",
                visibility="teacher_only",
                basis="explicit post-retreat disease death; unique participant and destination",
                participant_kind="post_retreat_candidate",
                training_ready=False,
            )
        )
        del retreats[ref]
    return events
