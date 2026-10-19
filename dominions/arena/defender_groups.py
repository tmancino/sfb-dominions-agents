"""Match declared defender groups to native battle commander/squad membership."""
from collections import Counter


def matches(battle, nation, groups, *, mount_links=None):
    """Compare an unordered multiset of leader-type/composition groups.

    Identical leader types are interchangeable only with identical troop mixes.
    Every noncommander must occur in exactly one leader's squads. Extra mounts or
    summons are not silently discarded; reconstruction must declare their scope.
    """
    units = [u for u in battle.units if u.nation == nation]
    by_id = {u.instance_id: u for u in units}
    commanders = [c for c in battle.commanders if c.nation == nation]
    ids = {c.instance_id for c in commanders}
    if (len(by_id) != len(units) or len(ids) != len(commanders)
            or not ids.issubset(by_id) or len(commanders) != len(groups)):
        return False
    mount_links = mount_links or {}
    if any(m not in by_id or rider not in by_id or m in ids or rider in mount_links
           for m, rider in mount_links.items()):
        return False
    observed = Counter()
    used = set()
    for c in commanders:
        squads = {s.squad_id for s in c.squads}
        members = [u for u in units if u.instance_id not in ids and u.instance_id not in mount_links and u.squad_id in squads]
        member_ids = {u.instance_id for u in members}
        if used & member_ids:
            return False
        used |= member_ids
        mix = tuple(sorted(Counter(u.type_id for u in members).items()))
        observed[(by_id[c.instance_id].type_id, mix)] += 1
    expected = Counter()
    for group in groups:
        mix = Counter()
        for tid, n in group['mix']:
            mix[tid] += n
        expected[(group['leader_type'], tuple(sorted(mix.items())))] += 1
    return used == set(by_id) - ids - set(mount_links) and observed == expected
