"""Marginal territorial features from the policy-visible province graph."""


def features(provinces, nation, capital_id=None):
    graph = {p['province_id']: set(p.get('neighbours', ())) for p in provinces}
    owned = {p['province_id'] for p in provinces if p.get('owner') == nation}
    forts = {p['province_id'] for p in provinces if p.get('owner') == nation and p.get('has_fort')}
    capital_ring = graph.get(capital_id, set()) if capital_id in owned else set()
    component = {}
    for start in sorted(owned):
        if start in component:
            continue
        stack = [start]
        while stack:
            node = stack.pop()
            if node in component:
                continue
            component[node] = start
            stack.extend((graph.get(node, set()) & owned) - component.keys())
    result = {}
    for province, neighbours in graph.items():
        if province in owned:
            continue
        adjacent = neighbours & owned
        bridges = max(0, len({component[n] for n in adjacent}) - 1)
        # Each newly controlled neighbour adds one layer locally, not a claim
        # that every avenue to the fort is now protected.
        buffers = len(neighbours & forts)
        new_frontier = len(neighbours - owned - {province})
        closed_frontier = len(adjacent)
        result[province] = {'connected_components': bridges, 'fort_buffer_edges': buffers,
                            'frontier_edge_change': new_frontier - closed_frontier}
        if capital_id is not None:
            result[province]["capital_ring"] = int(province in capital_ring or (capital_id in owned and capital_id in neighbours))
    return result


def value(feature, unit=100.0):
    # Initial explicit heuristic weights; outcomes must validate them.
    return unit * (2 * feature['connected_components'] + feature['fort_buffer_edges']
                   - .25 * feature['frontier_edge_change'] + 2 * feature.get('capital_ring', 0))
