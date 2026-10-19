"""Offline candidates for explicit lethal processing of separated riders/mounts."""

import re
from collections import Counter

_START = re.compile(r"^startlonehorses: (.+) \(unr (\d+), hp (\d+), lnr -19\) from (\d+) to (\d+)$")
_DAMAGE = re.compile(r"^damage 9999 on (.+) \(unr(\d+)\), spec0x0 ba8$")
_END = re.compile(r"^expirebattleenches (.+) \(unr (\d+), hp (-\d+), lnr (-?\d+)\)$")


def candidates(log, battles, unit_names):
    counts = Counter(u.instance_id for b in battles for u in b.units)
    provinces = Counter(b.province for b in battles)
    participants = {u.instance_id: (b.province, u) for b in battles for u in b.units}
    pending = {}
    damage = None
    result = []
    for number, line in enumerate(log.splitlines(), 1):
        start = _START.fullmatch(line)
        if start:
            name, ref, hp, origin, destination = start.groups()
            ref, origin = int(ref), int(origin)
            pending.pop(ref, None)
            if counts[ref] == 1 and provinces[origin] == 1 and int(hp) > 0:
                province, unit = participants[ref]
                if province == origin and unit_names.get(unit.type_id) == name:
                    pending[ref] = (name, province, unit, number)
        end = _END.fullmatch(line)
        if end and damage is not None:
            name, ref, hp, location = end.groups()
            ref = int(ref)
            if damage == (name, ref, number - 1) and int(location) in {-19, -1}:
                prior = pending.pop(ref, None)
                if prior is not None and prior[0] == name:
                    _, province, unit, start_line = prior
                    result.append(
                        dict(
                            province=province,
                            instance_id=ref,
                            type_id=unit.type_id,
                            nation=unit.nation,
                            start_line=start_line,
                            damage_line=number - 1,
                            line=number,
                            cause="post_mount_lethal_processing",
                            visibility="teacher_only",
                            training_ready=False,
                        )
                    )
        hit = _DAMAGE.fullmatch(line)
        damage = (hit[1], int(hit[2]), number) if hit else None
    return result
