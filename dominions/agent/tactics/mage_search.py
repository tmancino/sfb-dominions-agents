"""Compare owned-land search excursions with a mage's research opportunity cost.

Travel is conservatively one adjacent move per turn. No enemy movement, water
crossing or hidden province data is assumed. Scores are expected gold per mage
turn including return to a known laboratory, not just destination value.
"""
from collections import deque


def paths_from(start, graph):
    paths = {start: [start]}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for other in sorted(graph.get(node, ())):
            if other not in paths:
                paths[other] = paths[node] + [other]
                queue.append(other)
    return paths


def proposals(provinces, nation, mage, magic_paths, attempted, payoffs, fallback,
              reserved=(), threats=(), max_travel=4, max_stops=1, beam_width=16,
              payoff_at_delay=None):
    """Bounded search-tour beam; emit only this turn's next hop.

    Multi-stop benefits are incremental and distinct by province. Return-to-lab
    cost is shared across the tour, not charged once for each search. Beam search
    is approximate, not a globally optimal routing solver.
    """
    if not 1 <= max_stops <= 5 or not 1 <= beam_width <= 64 or not 1 <= max_travel <= 12:
        raise ValueError('search tour limits exceed bounded planner')
    allowed = {p['province_id']: p for p in provinces if p.get('owner') == nation
               and not ((p.get('terrain') or 0) & 4) and p['province_id'] not in threats
               and not p.get('under_siege')}
    graph = {pid: set(p.get('neighbours', ())) & allowed.keys() for pid, p in allowed.items()}
    start = mage['province']
    if start not in graph:
        return []
    routes = {pid: paths_from(pid, graph) for pid in graph}
    labs = {pid for pid, p in allowed.items() if p.get('has_lab')}
    targets = [pid for pid in graph if pid not in reserved and pid != start
               and any(level > attempted.get(pid, {}).get(key, 0) for key, level in magic_paths.items())]
    result, beam = [], [{'targets': [], 'at': start, 'travel': 0, 'elapsed': 0, 'payoff': 0, 'hop': None}]
    for _ in range(max_stops):
        next_beam = []
        for state in beam:
            for target in targets:
                if target in state['targets'] or target not in routes[state['at']]:
                    continue
                path = routes[state['at']][target]
                travel = state['travel'] + len(path) - 1
                if travel > max_travel:
                    continue
                returns = [len(routes[target][lab]) - 1 for lab in labs if lab in routes[target]]
                if not returns:
                    continue
                delay = state['elapsed'] + len(path) - 1
                marginal = (payoff_at_delay(target, delay) if payoff_at_delay else payoffs.get(target, fallback))
                if marginal <= 0:
                    continue
                sequence = state['targets'] + [target]
                total_turns = travel + len(sequence) + min(returns)
                payoff = state['payoff'] + marginal
                hop = state['hop'] if state['hop'] is not None else path[1]
                row = {'target': sequence[0], 'targets': sequence, 'hop': hop,
                       'travel_turns': travel, 'return_turns': min(returns), 'mage_turns': total_turns,
                       'payoff': payoff, 'value_per_turn': payoff / total_turns}
                result.append(row)
                next_beam.append({'targets': sequence, 'at': target, 'travel': travel,
                                  'elapsed': delay + 1, 'payoff': payoff, 'hop': hop,
                                  'value_per_turn': row['value_per_turn']})
        beam = sorted(next_beam, key=lambda p: (-p['value_per_turn'], p['targets']))[:beam_width]
    return sorted(result, key=lambda p: (-p['value_per_turn'], p['targets']))


def return_to_lab(provinces, nation, start, threats=()):
    owned = {p['province_id']:p for p in provinces if p.get('owner') == nation and not ((p.get('terrain') or 0) & 4) and p['province_id'] not in threats}
    graph = {pid:set(p.get('neighbours', ())) & owned.keys() for pid,p in owned.items()}
    routes = paths_from(start,graph) if start in graph else {}
    options = [path for pid,path in routes.items() if owned[pid].get('has_lab') and len(path)>1]
    return min(options,key=lambda p:(len(p),p)) if options else None
