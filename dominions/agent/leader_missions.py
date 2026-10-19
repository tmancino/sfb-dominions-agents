"""Current-turn shared leader allocation for explicitly valued, feasible missions.

This planning primitive does not issue orders. Multi-leader army packages must
be valued and allocated jointly before they can use this one-leader interface.
"""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Bid:
    mission: str
    leader: int
    turn: int
    completion_value: float
    travel_turns: int
    work_turns: int
    cost_now: float
    feasible: bool
    basis: str


def allocate(obs, bids, *, discount, reserved_ids=()):
    """Maximum total supplied value, with idle slots and immutable fort builders.

    Benefits land after travel plus work; costs are present-value costs. Values
    must share one currency and horizon. Feasibility includes route, leadership
    type/capacity and mission requirements, supplied by the mission generator.
    No prior-turn award is a reservation. Active construction is a reservation.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    if not isfinite(discount) or not 0 < discount <= 1:
        raise ValueError('discount must be finite in (0,1]')
    units = [u for u in obs.units if u.get('nation') == obs.nation_id
             and u.get('is_commander') is True and 0 < u.get('current_hp', 0) < 2000]
    ids = [u['instance_id'] for u in units]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate current leader identity')
    locked = set(reserved_ids)
    for project in (obs.nation_state or {}).get('fort_projects', []):
        locked.update(project.get('builder_ids') or [])
    leaders = sorted(set(ids) - locked)
    positions = {leader: i for i, leader in enumerate(leaders)}
    records = {}
    rejected = []
    for bid in bids:
        if bid.turn != obs.turn:
            raise ValueError('mission bid is not from current turn')
        if (not bid.mission or not bid.basis or type(bid.feasible) is not bool
                or any(type(t) is not int or t < 0 for t in [bid.travel_turns, bid.work_turns])
                or any(type(v) not in (int, float) or not isfinite(v)
                       for v in [bid.completion_value, bid.cost_now]) or bid.cost_now < 0):
            raise ValueError('invalid mission bid')
        key = (bid.leader, bid.mission)
        if key in records:
            raise ValueError('duplicate leader mission bid')
        value = bid.completion_value * discount ** (bid.travel_turns + bid.work_turns) - bid.cost_now
        records[key] = (bid, value)
        if bid.leader not in positions or not bid.feasible:
            rejected.append(dict(leader=bid.leader, mission=bid.mission,
                                 reason='reserved or unavailable leader' if bid.leader not in positions
                                 else 'mission requirements not met'))
    missions = sorted({bid.mission for bid, _ in records.values()
                       if bid.leader in positions and bid.feasible})
    # Private dummy columns let every leader remain idle at zero additional value.
    values = np.full((len(leaders), len(missions) + len(leaders)), -np.inf)
    values[:, len(missions):] = 0
    for j, mission in enumerate(missions):
        for leader, i in positions.items():
            entry = records.get((leader, mission))
            if entry is not None and entry[0].feasible:
                values[i, j] = entry[1]
    awards = []
    if leaders:
        rr, cc = linear_sum_assignment(values, maximize=True)
        for i, j in zip(rr, cc, strict=True):
            if j < len(missions) and values[i, j] > 0:
                bid, score = records[(leaders[i], missions[j])]
                awards.append(dict(leader=bid.leader, mission=bid.mission, value=float(score),
                                   travel_turns=bid.travel_turns, work_turns=bid.work_turns,
                                   basis=bid.basis))
    return dict(turn=obs.turn, awards=awards, reserved_ids=sorted(locked),
                idle_ids=sorted(set(leaders) - {a['leader'] for a in awards}),
                rejected=rejected, execution_authorized=False,
                scope='joint one-leader mission allocation; supplied values and feasibility, not calibrated utility')


@dataclass(frozen=True)
class Mission:
    key: str
    leaders: frozenset[int]
    troops: frozenset[int]
    value: float
    exclusive_groups: frozenset[str] = frozenset()


def allocate_packages(missions):
    """Joint indivisible army/mission assignment; no leader or troop double awards."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    if len({m.key for m in missions}) != len(missions):
        raise ValueError('duplicate mission key')
    if any(not m.leaders or not isfinite(m.value) for m in missions):
        raise ValueError('missions require leaders and finite values')
    if not missions:
        return []
    resources = sorted({('leader', i) for m in missions for i in m.leaders}
                       | {('troop', i) for m in missions for i in m.troops}
                       | {('choice', i) for m in missions for i in m.exclusive_groups})
    matrix = np.array([[int(i in (m.leaders if kind == 'leader' else
                                  m.troops if kind == 'troop' else m.exclusive_groups))
                        for m in missions] for kind, i in resources], dtype=float)
    result = milp(-np.array([m.value for m in missions]), integrality=np.ones(len(missions)),
                  bounds=Bounds(np.zeros(len(missions)), np.ones(len(missions))),
                  constraints=LinearConstraint(csc_matrix(matrix), 0, 1))
    if not result.success or result.x is None:
        raise RuntimeError('leader mission allocation failed: ' + result.message)
    return [m.key for m, x in zip(missions, result.x, strict=True) if x > .5 and m.value > 0]
