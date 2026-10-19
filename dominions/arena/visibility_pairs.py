"""Teacher-only foreign roster comparisons from matched native snapshots.

Callers must verify source hashes, game identity, turn and native build before
passing decoded records. Counts describe decoded live units, never generated PD.
"""
from collections import Counter


def compare(visible, actual, *, nation, provinces):
    """Retain observed minima and teacher compositions without fitting a prior.

    Scope records before checking identities: the decoder may expose unrelated
    non-unit bytes outside the measured map. Ambiguity inside scope is refused.
    Public pretender records are not distinguished from scouting observations.
    """
    provinces = set(provinces)

    def scoped(records):
        rows = [r for r in records if r.nation not in (0, nation, 65535)
                and r.province in provinces and r.current_hp > 0]
        ids = [r.instance_id for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError('duplicate foreign identity in comparison scope')
        return {r.instance_id: r for r in rows}

    observed, teacher = scoped(visible), scoped(actual)
    for iid, row in observed.items():
        other = teacher.get(iid)
        if other is None or (row.nation, row.province, row.type_id) != (
                other.nation, other.province, other.type_id):
            raise ValueError('foreign identity or composition mismatch')
    keys = sorted({(r.nation, r.province) for r in observed.values()})
    groups = []
    for owner, province in keys:
        def composition(records):
            return dict(sorted(Counter(r.type_id for r in records.values()
                                       if (r.nation, r.province) == (owner, province)).items()))
        seen, full = composition(observed), composition(teacher)
        groups.append({'nation': owner, 'province': province,
                       'visible_by_type': seen, 'teacher_by_type': full,
                       'visible_count': sum(seen.values()),
                       'teacher_count': sum(full.values()),
                       'observation_channel': 'unresolved_player_record',
                       'composition_complete': False})
    return {'visibility': 'teacher_only', 'training_ready': False, 'groups': groups,
            'scope': 'observed foreign groups only; no generated PD or unseen-group labels'}
