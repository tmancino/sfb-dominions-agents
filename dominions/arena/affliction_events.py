"""Teacher-only injury witnesses from adjacent explicit native damage lines."""
import re

_DAMAGE = re.compile(r'^damage (-?\d+) on (.+) \(unr(\d+)\),')
_INJURY = re.compile(r'^.+ hit (.+) in .+ for (-?\d+) points of damage \(target got (.+)\)$')


def extract(log):
    """No inferred persistent IDs or affliction bits; require adjacent agreement."""
    rows = []
    previous = None
    for number, line in enumerate(log.splitlines(), 1):
        injury = _INJURY.match(line)
        if (injury and previous and injury[1] == previous[2]
                and int(injury[2]) == int(previous[1])):
            rows.append(dict(line=number, damage_line=number-1,
                             engine_unit_ref=int(previous[3]), name=injury[1],
                             damage=int(injury[2]), injury=injury[3],
                             instance_id=None, visibility='teacher_only', training_ready=False))
        previous = _DAMAGE.match(line)
    return rows
