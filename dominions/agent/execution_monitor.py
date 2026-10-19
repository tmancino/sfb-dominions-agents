"""CivBench-inspired execution diagnostics, never a reward or execution authority.

Orders are operational commitments, not prose reflections. Unknown effects remain
unknown. A dropped order requires an explicit reason to count as a justified replan.
"""
import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

from dominions.agent.beliefs.store import TableSpec

#: The engine announces every ritual it ACTUALLY performed as one inbox line of its own,
#: "<caster's personal name> has cast <spell name>." A cast it refuses produces no line at
#: all -- there is no refusal message. Measured 2026-09-17 on the live `v12-round17/g000`
#: (turn 50's inbox carries the four "has cast Mechanical Men" lines for turn 49's four
#: Master Smiths and NOTHING for the pretender's Golem Construction on the same turn) and
#: on isolated re-hosts of that game's own turn-50 snapshot, where the same writer, file and
#: turn produced the line for a Master Smith's cast and no line for the pretender's.
#: So a submitted cast with no matching line was silently dropped, not performed.
_CAST_REPORT = re.compile(r"\bhas cast (?P<spell>[^.\n]+)\.")


def spell_names(gamedata_db, spell_ids) -> dict[int, str]:
    """`{spell_id: name}` from the gamedata oracle, for the ids asked about only."""
    wanted = sorted({int(s) for s in spell_ids})
    if not wanted or gamedata_db is None:
        return {}
    with sqlite3.connect(str(Path(gamedata_db))) as conn:
        rows = conn.execute(
            "SELECT id, name FROM spells WHERE id IN (%s)" % ",".join("?" * len(wanted)),
            [str(s) for s in wanted]).fetchall()
    return {int(i): str(n) for i, n in rows if str(n)}


def cast_reports(obs) -> Counter:
    """`{spell name: casts the engine reported}` from this turn's native inbox."""
    counted = Counter()
    for message in obs.messages or []:
        for match in _CAST_REPORT.finditer(message.get('text') or ''):
            counted[match.group('spell').strip()] += 1
    return counted


def key(order):
    payload = [order.method, order.commander_iid, order.args]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def movement_state(obs, commander, destination):
    """Fingerprint observed force and route facts, excluding observation timestamps."""
    unit = next((u for u in obs.commanders if u['instance_id'] == commander), None)
    if unit is None:
        return None
    source = unit.get('province')
    force = [dict(u) for u in obs.units
             if u.get('province') == source and u.get('nation') == obs.nation_id]
    route_keys = ('province_id', 'owner', 'terrain', 'scales', 'border_types', 'under_siege')
    route = [{k: p[k] for k in route_keys if k in p} for p in obs.provinces
             if p.get('province_id') in (source, destination)]
    def stable(value):
        if isinstance(value, dict):
            return {str(k): stable(v) for k, v in value.items() if k not in ('turn', 'turn_seen')}
        if isinstance(value, (list, tuple)):
            return [stable(v) for v in value]
        return value
    payload = stable({'force': sorted(force, key=lambda u: u['instance_id']),
                      'route': sorted(route, key=lambda p: p['province_id']),
                      'garrison': obs.garrisons.get(destination),
                      'sightings': sorted((stable(u) for u in obs.sightings if u.get('province') == destination),
                                          key=lambda u: json.dumps(u, sort_keys=True))})
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def capture(ctx, choices=None):
    return [(lane.value, order) for lane, result in ctx.lane_results.items()
            for order in result.chosen_orders((choices or {}).get(lane, 0))]


def audit(selected, synthesis, *, replan_reasons=None):
    applied = {key(o) for o in synthesis.applied}
    rejected = {key(o): why for o, why in synthesis.rejected}
    reasons = replan_reasons or {}
    rows = []
    # Include synthesized continuation orders, which may not exist in lane choices.
    orders = {key(o): (lane, o) for lane, o in selected}
    for order in synthesis.applied:
        orders.setdefault(key(order), ('synthesis', order))
    for order, _ in synthesis.rejected:
        orders.setdefault(key(order), ('synthesis', order))
    for identity, (lane, order) in orders.items():
        reason = rejected.get(identity) or reasons.get(identity)
        status = ('written' if identity in applied else 'rejected' if identity in rejected
                  else 'replanned' if reasons.get(identity) else 'dropped_unexplained')
        rows.append(dict(identity=identity, lane=lane, method=order.method,
                         commander=order.commander_iid, args=order.args,
                         status=status, reason=reason))
    return {'orders': rows, 'counts': dict(Counter(r['status'] for r in rows))}


def register(store):
    store.register(TableSpec('execution_commitment', {'identity': 'TEXT', 'detail': 'TEXT'}, ('identity',)))
    #: One row per (caster, spell) the engine was seen to refuse in silence. It is an
    #: OBSERVATION, not a rule about why: the cause is not decoded, only the fact that this
    #: caster's cast of this spell was submitted and not performed.
    store.register(TableSpec('belief_ritual_refusal',
                             {'commander': 'INTEGER', 'spell_id': 'INTEGER'},
                             ('commander', 'spell_id')))


def record_refusals(store, turn, pairs):
    """Remember every (caster, spell) the engine silently refused this turn."""
    if store is None or not pairs:
        return
    register(store)
    store.write('belief_ritual_refusal', [
        dict(turn=turn, turn_seen=turn, confidence=1.0,
             basis='submitted cast with no matching engine "has cast" report',
             commander=commander, spell_id=spell_id)
        for commander, spell_id in pairs])


def known_refusals(store):
    """Every (caster, spell) pair this game has already seen the engine refuse."""
    if store is None:
        return set()
    register(store)
    return {(row['commander'], row['spell_id'])
            for row in store.read('belief_ritual_refusal')}


def persist(store, turn, report, *, hosted, observation=None):
    if store is None:
        return
    register(store)
    rows = []
    for original in report['orders']:
        row = dict(original)
        if observation is not None:
            unit = next((u for u in observation.commanders
                         if u['instance_id'] == row['commander']), None)
            row['source_province'] = unit.get('province') if unit else None
            if row['method'] in ('move', 'sneak'):
                row['movement_state'] = movement_state(observation, row['commander'], row['args'].get('destination'))
            if row['method'] == 'bid_mercenary':
                auction = observation.nation_state.get('mercenary_auction') or {}
                if auction.get('turn') == turn and auction.get('status') == 'decoded':
                    matches = [c for c in auction.get('companies') or []
                               if c.get('slot') == row['args'].get('slot')]
                    if len(matches) == 1:
                        row['company_name'] = matches[0].get('name')
            if row['method'] == 'recruit':
                province = row['args'].get('province_id',
                                          observation.nation_state.get('capital_id'))
                unit_id = row['args'].get('unit_id')
                row['recruit_observation'] = {
                    'province': province,
                    'unit_id': unit_id,
                    'unit_ids': [u['instance_id'] for u in observation.units
                                 if u.get('nation') == observation.nation_id
                                 and u.get('province') == province
                                 and u.get('type_id') == unit_id],
                    'units': [
                        {'instance_id': u['instance_id'], 'type_id': u.get('type_id'),
                         'province': u.get('province')}
                        for u in observation.units if u.get('nation') == observation.nation_id
                    ],
                }
        if row['status'] == 'written' and hosted:
            row['status'] = 'submitted'
        rows.append(dict(turn=turn, turn_seen=turn, confidence=1.0,
                         basis='selected orders, synthesis result, and observed turn advancement',
                         identity=row['identity'], detail=json.dumps(row, sort_keys=True)))
    store.write('execution_commitment', rows)


def _cast_effect(row, submitted, confirmed, names):
    """Was the ritual this row submitted actually performed, per the engine's own inbox?

    Writing the order is not casting it: the engine accepts an order 9 it will not carry
    out and says nothing. The only native evidence either way is its "has cast <spell>"
    line, so a spell with NO line for any of the casts we submitted was refused. When some
    of several casts of one spell were reported, the inbox names the caster by its personal
    name, which the observation does not carry -- that stays unknown rather than guessed.
    """
    spell_id = row['args'].get('spell_id')
    name = names.get(spell_id)
    if name is None:
        return 'unknown', 'ritual spell name unavailable; the engine report cannot be matched'
    ordered, reported = submitted[spell_id], confirmed.get(name, 0)
    if reported == 0:
        return 'not_observed', (
            f'the engine reported no "{name}" cast after {ordered} submitted; '
            'it performs no refused ritual and sends no refusal')
    if reported >= ordered:
        return 'completed', (
            f'the engine reported {reported} "{name}" cast(s) for {ordered} submitted; '
            'the summoned unit itself is not traced here')
    return 'unknown', (
        f'the engine reported {reported} of {ordered} "{name}" casts; the report names the '
        'caster by personal name, which this observation does not carry')


def refused_casts(feedback_rows):
    """`[(commander, spell_id)]` the engine took payment-free silence on -- never performed.

    Only an unambiguous refusal is returned: `_cast_effect` already declines to attribute a
    partial report, so every row here is a cast of a spell the engine reported NONE of.
    """
    return sorted({(row['commander'], row['args'].get('spell_id'))
                   for row in feedback_rows
                   if row.get('method') == 'cast_ritual' and row.get('effect') == 'not_observed'
                   and row['args'].get('spell_id') is not None})


def feedback(store, obs, *, gamedata_db=None):
    if store is None:
        return []
    register(store)
    units = {u['instance_id']: u for u in obs.commanders
             if u.get('nation') == obs.nation_id and 0 < u.get('current_hp', 0) < 2000}
    result = []
    saved_rows = store.read('execution_commitment', turn=obs.turn - 1)
    recruit_rows = []
    cast_rows = []
    for saved in saved_rows:
        parsed = json.loads(saved['detail'])
        if parsed.get('method') == 'recruit' and parsed.get('status') == 'submitted':
            recruit_rows.append(parsed)
        if parsed.get('method') == 'cast_ritual' and parsed.get('status') == 'submitted':
            cast_rows.append(parsed)
    submitted_casts = Counter(r.get('args', {}).get('spell_id') for r in cast_rows)
    cast_names = spell_names(gamedata_db, (s for s in submitted_casts if s is not None))
    confirmed_casts = cast_reports(obs) if cast_rows else Counter()
    duplicate_recruits = Counter(
        (r.get('args', {}).get('province_id'), r.get('args', {}).get('unit_id'))
        for r in recruit_rows
    )
    for saved in saved_rows:
        row = json.loads(saved['detail'])
        if row['status'] != 'submitted':
            continue
        unit = units.get(row['commander'])
        effect = 'unknown'
        basis = 'no supported observable postcondition'
        if row['method'] in ('move', 'sneak'):
            destination = row['args'].get('destination')
            if unit is not None and unit.get('province') == destination:
                effect, basis = 'completed', 'own commander observed at requested destination; does not prove battle victory'
            elif unit is not None:
                effect, basis = 'not_observed', 'own commander observed elsewhere; cause unresolved'
            else:
                basis = 'commander absent; death or execution failure not inferred'
        if row['method'] == 'cast_ritual':
            effect, basis = _cast_effect(row, submitted_casts, confirmed_casts, cast_names)
        if row['method'] == 'bid_mercenary' and row['args'].get('amount', 0) > 0:
            auction = obs.nation_state.get('mercenary_auction') or {}
            matches = ([c for c in auction.get('companies') or []
                        if c.get('slot') == row['args'].get('slot')
                        and c.get('name') == row.get('company_name')]
                       if auction.get('turn') == obs.turn and auction.get('status') == 'decoded'
                       and row.get('company_name') else [])
            if len(matches) == 1 and matches[0].get('contract_turns') == 3:
                if matches[0].get('employer') == obs.nation_id:
                    effect = 'completed'
                    basis = 'same company observed employed by us with a new three-turn contract; arrival not verified'
                elif matches[0].get('employer') is not None:
                    effect = 'not_observed'
                    basis = 'same company observed under another employer; auction competition or execution cause unresolved'
        recruitment = None
        if row['method'] == 'recruit':
            requested = int(row['args'].get('quantity', 1) or 0)
            detail = row.get('recruit_observation') or {}
            province = detail.get('province', row['args'].get('province_id'))
            unit_id = detail.get('unit_id', row['args'].get('unit_id'))
            baseline = detail.get('units')
            before_ids = {u.get('instance_id') for u in baseline or []}
            current = [u for u in obs.units if u.get('nation') == obs.nation_id
                       and u.get('type_id') == unit_id]
            arrived = [u for u in current
                       if u.get('province') == province and u.get('instance_id') not in before_ids]
            incoming = [u for u in current if u.get('province') == province
                        and u.get('instance_id') in before_ids
                        and next((b for b in baseline if b.get('instance_id') == u.get('instance_id')), {}).get('province') != province] if baseline is not None else []
            moved_existing = [u for u in current
                              if u.get('instance_id') in before_ids and u.get('province') != province]
            queues = (obs.nation_state or {}).get('province_recruit_queues') or {}
            queue = queues.get(province, queues.get(str(province)))
            if queue is None and province == (obs.nation_state or {}).get('capital_id'):
                queue = (obs.nation_state or {}).get('recruit_queue')
            troop_types = (queue or {}).get('troop_types') if isinstance(queue, dict) else None
            commander_types = ((queue or {}).get('commander_types')
                               if isinstance(queue, dict) else None)
            typed_queues = [values for values in (troop_types, commander_types)
                            if isinstance(values, (list, tuple))]
            pending = (sum(1 for values in typed_queues for queued in values if queued == unit_id)
                       if typed_queues and len(typed_queues) == 2
                       else None)
            arrived_count = min(requested, len(arrived))
            remaining = max(0, requested - arrived_count)
            pending_count = min(remaining, pending) if isinstance(pending, int) and pending >= 0 else None
            duplicate = duplicate_recruits[(province, unit_id)] > 1
            causal_ambiguity = baseline is None or bool(incoming) or duplicate
            recruitment = {
                'requested': requested,
                'arrived_candidates': arrived_count,
                'still_pending': pending_count,
                'unresolved': (None if causal_ambiguity else
                               (0 if remaining == 0 else
                                max(0, remaining - pending_count) if pending_count is not None else None)),
                'queue_troops': pending,
                'province': province,
                'unit_id': unit_id,
                'identity_reuse_ambiguity': bool(remaining and not arrived and before_ids) or bool(incoming),
                'movement_ambiguity': bool(moved_existing),
                'duplicate_order_ambiguity': duplicate,
                'causal_ambiguity': causal_ambiguity,
                'native_provenance': False,
                'basis': 'consecutive fog observations, submitted order, and current queue; absence is not failure',
            }
            # Matching identities are only candidates: summons, events, and
            # fog reappearance can produce the same shape.  No native
            # recruitment provenance is decoded yet, so never call this a
            # completed recruit from roster deltas alone.
            recruitment['unresolved'] = None
        result.append(dict(identity=row['identity'], mission_turn=obs.turn - 1,
                           effect=effect, basis=basis, method=row['method'], args=row['args'],
                           commander=row['commander'], destination=row['args'].get('destination'),
                           source_province=row.get('source_province'),
                           movement_state=row.get('movement_state'),
                           observed_province=unit.get('province') if unit else None,
                           still_at_source=(unit is not None and row.get('source_province') is not None
                                            and unit.get('province') == row['source_province']),
                           recruitment=recruitment))
    return result


def probability_coverage(store, turn):
    """Current calculation rows and source age separately; no claim a read proves recomputation."""
    if store is None:
        return []
    result = []
    for name, spec in store.tables.items():
        fields = [field for field in spec.columns if field.startswith('p_')]
        if not name.startswith('belief_') or not fields:
            continue
        rows = store.read(name, turn=turn)
        result.append(dict(table=name, probability_fields=fields, current_rows=len(rows),
                           known_values=sum(r.get(f) is not None for r in rows for f in fields),
                           stale_source_rows=sum(r['turn_seen'] < turn for r in rows),
                           status='current_rows' if rows else 'no_current_rows'))
    return result


def stalled_moves(store, obs, current_feedback):
    """Two consecutive same-origin submissions warrant a different current plan."""
    if store is None:
        return []
    register(store)
    prior = {r['identity']: json.loads(r['detail'])
             for r in store.read('execution_commitment', turn=obs.turn - 2)}
    result = []
    for row in current_feedback:
        old = prior.get(row['identity'], {})
        if (row.get('method') not in ('move', 'sneak')
                or row.get('effect') != 'not_observed' or not row.get('still_at_source')
                or old.get('status') != 'submitted'
                or old.get('source_province') != row.get('source_province')
                or not row.get('movement_state')
                or old.get('movement_state') != row['movement_state']
                or movement_state(obs, row['commander'], row['destination']) != row['movement_state']):
            continue
        result.append({'turn': obs.turn, 'commander': row['commander'],
                       'source': row['source_province'], 'destination': row['destination'],
                       'movement_state': row['movement_state'],
                       'reason': 'two consecutive same-origin submissions without observed arrival; replan this turn'})
    return result


def repeats_stalled_move(order, obs, reviews):
    if order.method not in ('move', 'sneak'):
        return False
    origin = next((u.get('province') for u in obs.commanders
                   if u['instance_id'] == order.commander_iid), None)
    return any(r.get('turn') == obs.turn and r.get('commander') == order.commander_iid
               and r.get('source') == origin and r.get('destination') == order.args.get('destination')
               and (not r.get('movement_state') or r['movement_state'] ==
                    movement_state(obs, order.commander_iid, order.args.get('destination')))
               for r in reviews)
