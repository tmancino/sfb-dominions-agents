"""Submitted siege-route provenance, never an order or a threat exemption."""
import json

from dominions.agent.beliefs.store import TableSpec
from dominions.agent.types import Lane


def register(store):
    store.register(TableSpec('siege_transit', {'commander':'INTEGER', 'detail':'TEXT'}, ('commander',)))


def record(store, obs, ctx, applied, *, hosted):
    if store is None or not hosted:
        return
    register(store)
    from dominions.agent.deployment_planning import MAP_VERBS
    from dominions.agent.siege_reports import current

    reports = current(obs)
    active = {r['province'] for r in reports if r['phase'] != 'captured'}
    active -= {r['province'] for r in reports if r['phase'] == 'captured'}
    # An idle host is a pause, not a new permanent garrison assignment. Carry
    # only an observed arrival whose objective still has current siege evidence.
    paused = []
    for iid, prior in arrivals(store, obs).items():
        duties = [o for o in applied if o.commander_iid == iid and o.method in MAP_VERBS]
        if (prior['objective'] not in active or prior['destination'] == prior['objective']
                or any(o.method != 'set_map_order' or o.args.get('order_code') != 0 for o in duties)
                or any(o.method in ('muster', 'release_troops')
                       and set(o.args.get('unit_ids', [])) & set(prior['members']) for o in applied)):
            continue
        paused.append(dict(turn=obs.turn, turn_seen=obs.turn, confidence=1.0,
                           basis='observed transit arrival; current siege; idle submitted host',
                           commander=iid, detail=json.dumps(prior)))
    store.write('siege_transit', paused)
    result = ctx.lane_results.get(Lane.MILITARY)
    if not result or not result.proposal or not result.proposal.alternatives:
        return
    features = result.proposal.alternatives[0].features
    mission = features.get('siege_reinforcement') or features
    if mission.get('mission') != 'siege reinforcement':
        return
    led = ctx.features.get('led_squads') or {}
    rows = []
    for mission in mission.get('reinforcement_groups') or [mission]:
        route = mission.get('route') or []
        if len(route) < 2:
            continue
        for order in applied:
            iid = order.commander_iid
            if (order.method != 'move' or iid not in mission.get('priced_commanders', [])
                    or order.args.get('destination') != route[1]):
                continue
            squads = led.get(iid, led.get(str(iid), []))
            members = [u['instance_id'] for u in obs.units if u.get('nation') == obs.nation_id
                       and u.get('province') == route[0] and u.get('squad_id') in squads
                       and not u.get('is_commander') and not u.get('is_mount')
                       and 0 < u.get('current_hp', 0) < 2000]
            # Tactical reassignment invalidates this conservative original-membership record.
            if any(o.method in ('muster', 'release_troops') and set(o.args.get('unit_ids', [])) & set(members)
                   for o in applied):
                continue
            rows.append(dict(turn=obs.turn, turn_seen=obs.turn, confidence=1.0,
                             basis='accepted siege reinforcement move and observed host advancement',
                             commander=iid, detail=json.dumps({'destination':route[1],
                             'objective':mission['to'], 'members':members})))
    store.write('siege_transit', rows)


def arrivals(store, obs):
    if store is None:
        return {}
    register(store)
    units = {u['instance_id']:u for u in obs.units if u.get('nation') == obs.nation_id
             and u.get('is_commander') and 0 < u.get('current_hp', 0) < 2000}
    result = {}
    for row in store.read('siege_transit', turn=obs.turn - 1):
        detail = json.loads(row['detail'])
        if units.get(row['commander'], {}).get('province') == detail['destination']:
            result[row['commander']] = detail
    return result
