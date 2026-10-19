"""Current legal supply routes from forts toward selected campaign objectives."""

from collections import deque

from dominions.agent.movement import refusal


def fort_sites(obs):
    """Owned completed forts without an observed recruitment blocker."""
    return [p['province_id'] for p in getattr(obs, 'provinces', [])
            if p.get('owner') == obs.nation_id and p.get('has_fort')
            and not p.get('untagged') and not p.get('under_siege')
            and not p.get('recruitment_blocked')
            and not (isinstance(p.get('unrest'), (int, float)) and p['unrest'] >= 100)]


def rank_forts(obs, ctx, leader_type):
    trajectory = ctx.features.get("trajectory") or {}
    if trajectory.get("turn") != obs.turn or leader_type is None:
        return []
    goals = set(trajectory.get("goal_provinces", trajectory.get("goals")) or ())
    provinces = {p["province_id"]: p for p in obs.provinces}
    own = {pid: p for pid, p in provinces.items() if p.get("owner") == obs.nation_id}
    # Foreign objectives are approached from our adjacent staging province.
    staging = (goals & own.keys()) | {
        pid
        for pid, p in own.items()
        if any(
            nb in goals and nb in provinces and provinces[nb].get("owner") != obs.nation_id
            for nb in p.get("neighbours", [])
        )
    }
    result = []
    eligible = set(fort_sites(obs))
    for pid, province in own.items():
        if pid not in eligible:
            continue
        queue = deque([(pid, 0)])
        seen = {pid}
        while queue:
            here, distance = queue.popleft()
            if here in staging:
                result.append((pid, distance))
                break
            for nb in sorted(own[here].get("neighbours") or []):
                if nb not in own or nb in seen:
                    continue
                if refusal(
                    [{"type_id": leader_type}],
                    own[here],
                    own[nb],
                    ctx.features.get("movement_traits") or {},
                ):
                    continue
                seen.add(nb)
                queue.append((nb, distance + 1))
    return sorted(result, key=lambda pair: (pair[1], pair[0]))
