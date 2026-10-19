"""Current visible competing forces, without an invented arrival model."""


def assess(obs, destination):
    """Keep composition and provenance; sightings are not march orders.

    Aggregate sightings and individual records remain separate to avoid counting
    the same observed force twice. No sighting does not establish safe arrival.
    Province defense is never converted into a mobile competing force here.
    """
    target = next((p for p in obs.provinces if p["province_id"] == destination), None)
    nearby = {destination} | set((target or {}).get("neighbours") or [])

    def relevant(record):
        return (
            record.get("nation") not in (None, 0, obs.nation_id)
            and record.get("province") in nearby
            and record.get("turn", obs.turn) == obs.turn
        )

    sightings = [dict(s) for s in getattr(obs, "sightings", [])
                 if relevant(s) and s.get("count", 0) > 0]
    units = [dict(u) for u in obs.units if relevant(u) and u.get("current_hp", 1) > 0]
    return {
        "turn": obs.turn,
        "destination": destination,
        "visible_competing_force": bool(sightings or units),
        "sightings": sightings,
        "units": units,
        "arrival_probability": None,
        "basis": "current visible target and adjacent foreign forces; movement intent unknown",
        "coverage": "absence of visible competitors does not establish their absence",
    }


def scenario_requirements(obs, destination):
    """Export multi-nation experiment inputs without inventing marching intentions.

    A native scenario runner must bind force identities and resolve the sequence;
    pairwise predictions cannot simply add casualties across possible battles.
    """
    evidence = assess(obs, destination)
    groups = {}
    for channel in ('sightings', 'units'):
        for record in evidence[channel]:
            nation = record['nation']
            group = groups.setdefault(nation, {'nation': nation, 'sightings': [], 'units': []})
            group[channel].append(record)
    target = next((p for p in obs.provinces if p['province_id'] == destination), {})
    return {
        'turn': obs.turn, 'destination': destination, 'attacking_nation': obs.nation_id,
        'initial_owner': target.get('owner'),
        'foreign_forces': [groups[n] for n in sorted(groups)],
        'joint_arrival_probabilities': None,
        'arrival_scenarios': arrival_scenarios(obs, destination),
        'required_outcomes': ['final_owner', 'losses_by_nation', 'battle_sequence'],
        'execution_ready': False,
        'remaining_checks': ['native_force_binding', 'arrival_and_order_scenarios',
                             'current_army_and_defense_composition', 'native_outcome_labels'],
        'scope': 'scenario construction inputs; channels may overlap and must not be summed',
    }


def arrival_scenarios(obs, destination, *, max_optional_forces=5):
    """Enumerate visible-force presence hypotheses for native sampling.

    Groups are nation/province observations, not proven distinct armies. Resident
    forces remain present; each adjacent group may arrive or stay away. No weights
    or arrival order are inferred, and hidden forces are outside this coverage.
    """
    if type(max_optional_forces) is not int or max_optional_forces < 0:
        raise ValueError('nonnegative optional force limit required')
    evidence = assess(obs, destination)
    groups = {}
    for channel in ('sightings', 'units'):
        for record in evidence[channel]:
            key = (record['nation'], record['province'])
            groups.setdefault(key, {'nation': key[0], 'province': key[1],
                                    'sightings': [], 'units': [],
                                    'composition_complete': False,
                                    'sighting_count_semantics': 'observed_lower_bound',
                                    'unobserved_combatants': None,
                                    'commander_roles_verified': False,
                                    'equipment_coverage_verified': False})[channel].append(record)
    resident = [key for key in sorted(groups) if key[1] == destination]
    optional = [key for key in sorted(groups) if key[1] != destination]
    result = {'turn': obs.turn, 'destination': destination,
              'force_groups': [groups[key] for key in sorted(groups)],
              'scenarios': [], 'execution_ready': False,
              'scope': 'visible presence hypotheses only; weights, order and hidden forces unresolved'}
    if len(optional) > max_optional_forces:
        result['refusal'] = 'too many optional force groups for exhaustive enumeration'
        return result
    for mask in range(1 << len(optional)):
        arriving = [key for i, key in enumerate(optional) if mask & (1 << i)]
        result['scenarios'].append({
            'resident_groups': resident.copy(), 'arriving_groups': arriving,
            'absent_groups': [key for key in optional if key not in arriving],
            'probability': None, 'battle_order': None,
        })
    return result
