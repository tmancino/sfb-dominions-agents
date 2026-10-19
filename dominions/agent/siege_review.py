"""Recheck accepted storm forces after tactical edits, before native submission."""
from collections import defaultdict

from dominions.agent.candidate_combat_setup import resolve
from dominions.agent.force_members import with_ridden_mounts
from dominions.agent.siege_assessment import assess
from dominions.agent.siege_reports import current
from dominions.agent.value import province_value


def review(obs, ctx, applied, policy):
    own = {u['instance_id']: u for u in obs.units if u.get('nation') == obs.nation_id
           and 0 < u.get('current_hp', 0) < 2000}
    storms = defaultdict(list)
    for order in applied:
        if order.method == 'set_map_order' and order.args.get('order_code') == 31:
            storms[own.get(order.commander_iid, {}).get('province')].append(order)
    if not storms:
        return [], []
    led = {int(c): squads for c, squads in (ctx.features.get('led_squads') or {}).items()}
    error = None
    try:
        own = {u['instance_id']: u for u in resolve(own.values(), applied, turn=obs.turn, led_squads=led,
                                                  native_setup=ctx.features.get("native_combat_setup"))}
    except (ValueError, KeyError) as exc:
        error = f'accepted siege setup unresolved: {exc}'
    assigned = {}
    for cid, squads in led.items():
        for iid, unit in own.items():
            if unit.get('province') == own.get(cid, {}).get('province') and unit.get('squad_id') in squads:
                assigned[iid] = cid
    for order in applied:
        if order.method == 'muster':
            for iid in order.args['unit_ids']:
                assigned[iid] = order.commander_iid
        elif order.method == 'release_troops':
            for iid in order.args['unit_ids']:
                assigned.pop(iid, None)
    reports = current(obs)
    rows, rejected = [], []
    for pid, orders in storms.items():
        commanders = {o.commander_iid for o in orders}
        phases = {r['phase'] for r in reports if r['province'] == pid}
        reason = error
        if not reason and ('breached' not in phases or 'captured' in phases):
            reason = 'no current uncompleted enemy-fort breach'
        if not reason and not commanders.issubset(led):
            reason = 'accepted siege squad membership unavailable'
        army = with_ridden_mounts(
            [u for iid, u in own.items() if u.get('province') == pid
             and (iid in commanders or (not u.get('is_commander') and assigned.get(iid) in commanders))],
            list(own.values()))
        if not reason and not any(not u.get('is_commander') and not u.get('is_mount') for u in army):
            reason = 'no accepted led siege soldiers'
        assessment = None
        if not reason:
            assessment = assess(obs, ctx, pid, army, policy, breached=True,
                                target_value=province_value(ctx.features.get('beliefs'), obs.turn, pid))
            if not assessment['storm_approved']:
                reason = 'accepted storm force fails current siege scenario checks'
        rows.append(dict(turn=obs.turn, province=pid, commanders=sorted(commanders),
                         unit_ids=sorted(u['instance_id'] for u in army), assessment=assessment,
                         decision='reject' if reason else 'accept', refusal=reason,
                         basis='accepted membership and tactical setup; current breach and defender scenarios'))
        if reason:
            rejected.extend((order, 'siege deployment: ' + reason) for order in orders)
    return rows, rejected
