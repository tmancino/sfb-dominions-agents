"""Current-report siege maintenance missions over existing led forces."""
import math
from dataclasses import replace

from dominions.agent import value as V
from dominions.agent.deployment_planning import committed_commanders
from dominions.agent.force_members import with_ridden_mounts
from dominions.agent.siege_assessment import assess
from dominions.agent.siege_reports import current
from dominions.agent.types import Alternative, ProposedOrder, Reason


def with_independent_attacks(obs, sieges, attacks):
    """Offer siege plus one disjoint attack; retain each original alternative."""
    locations = {u['instance_id']: u.get('province') for u in obs.units
                 if u.get('nation') == obs.nation_id and u.get('is_commander')}
    combined = []
    for siege in sieges:
        siege_ids = {o.commander_iid for o in siege.orders}
        siege_sources = {locations.get(i) for i in siege_ids}
        for attack in attacks:
            attack_ids = {o.commander_iid for o in attack.orders}
            attack_sources = {locations.get(i) for i in attack_ids}
            if (not attack_ids or None in siege_sources | attack_sources
                    or siege_sources & attack_sources):
                continue
            # Keep the attack's province-wide deployment metadata unchanged.
            # Siege participants remain a separate coupled package.
            features = dict(attack.features)
            features['coupled_commander_ids'] = sorted(siege_ids)
            features['siege'] = siege.features.get('siege')
            if siege.features.get('mission') == 'siege reinforcement':
                features['siege_reinforcement'] = dict(siege.features)
            combined.append(Alternative(
                orders=list(siege.orders) + list(attack.orders),
                plan=f'{siege.plan}; {attack.plan}', score=siege.score + attack.score,
                features=features, trace=list(siege.trace) + list(attack.trace)))
    return combined + list(sieges) + list(attacks)


def _existing_fort_credit(ctx, turn, province):
    """Read the actual fort component already present in the value row."""
    store = ctx.features.get('beliefs')
    if store is None or not hasattr(store, 'read'):
        return None
    rows = store.read('belief_province_value', turn=turn)
    row = next((r for r in rows if r.get('province') == province), None)
    if row is None:
        return None
    components = row.get('components') or row.get('basis') or {}
    if isinstance(components, str):
        import json
        try:
            components = json.loads(components)
        except (TypeError, ValueError):
            return None
    credit = components.get('fort_capture_value_gold') if isinstance(components, dict) else None
    return float(credit) if isinstance(credit, (int, float)) and not isinstance(credit, bool) and credit >= 0 else None


def propose(obs, ctx, policy):
    reports = current(obs)
    candidates = []
    diagnostics = []
    led = ctx.features.get('led_squads') or {}
    orderable = ctx.features.get('orderable')
    for pid in sorted({r['province'] for r in reports}):
        evidence = [r for r in reports if r['province'] == pid]
        phases = {r['phase'] for r in evidence}
        if 'captured' in phases:
            continue
        busy = committed_commanders(ctx, pid)
        busy |= {i for p in (getattr(obs, 'nation_state', None) or {}).get('fort_projects', [])
                 for i in p.get('builder_ids', [])}
        local = [u for u in obs.units if u.get('nation') == obs.nation_id
                 and u.get('province') == pid and 0 < u.get('current_hp', 0) < 2000]
        leaders = [u for u in local if u.get('is_commander') and u['instance_id'] not in busy
                   and (orderable is None or u['instance_id'] in orderable)]
        groups = {}
        for leader in leaders:
            iid = leader['instance_id']
            squads = led.get(iid, led.get(str(iid), []))
            soldiers = [u for u in local if not u.get('is_commander') and not u.get('is_mount')
                        and u.get('squad_id') in squads]
            if soldiers:
                groups[iid] = soldiers
        diagnostic = dict(turn=obs.turn, province=pid, reports=evidence,
                          commanders=list(groups), soldiers=sum(map(len, groups.values())),
                          assault_status='requires fort-specific garrison assessment' if 'breached' in phases else 'walls not breached')
        diagnostics.append(diagnostic)
        if not groups:
            diagnostic['status'] = 'no available led siege force'
            continue
        value = V.province_value(ctx.features['beliefs'], obs.turn, pid)
        province = next((p for p in obs.provinces if p.get('province_id') == pid), {})
        enemy_fort_report = (
            province.get('has_fort') is True
            and province.get('owner') not in (None, 0, obs.nation_id)
        ) or (
            province.get('has_fort') is True
            and province.get('owner') == obs.nation_id
            and bool(evidence)
        )
        existing_fort_credit = _existing_fort_credit(ctx, obs.turn, pid) if enemy_fort_report else None
        base_target_value = (max(0.0, value - existing_fort_credit)
                             if existing_fort_credit is not None else value)
        army = with_ridden_mounts(
            [u for u in leaders if u['instance_id'] in groups]
            + [u for troops in groups.values() for u in troops], local)
        assessment = assess(obs, ctx, pid, army, policy, breached='breached' in phases,
                            target_value=base_target_value)
        diagnostic['assessment'] = assessment
        storm = assessment['storm_approved']
        if 'breached' in phases:
            diagnostic['assault_status'] = ('approved' if storm else 'assault risk gates refused')
            diagnostic['assault_rejection_reasons'] = [
                row.get('rejection_reasons', []) for row in assessment['forecasts']]
        code = 31 if storm else 0
        action = 'storm' if storm else 'maintain siege'
        # An explicit ongoing siege is a multi-turn conquest mission. This bid
        # retains a productive occupying force, while keeping alternative attacks
        # available to the shared allocator. No assault probability is invented.
        estimates = [s.get('turns_to_breach') for s in assessment['siege_scenarios']]
        known_duration = bool(estimates) and all(
            isinstance(t, (int, float)) and not isinstance(t, bool)
            and math.isfinite(t) and t >= 0 for t in estimates)
        # Breaching consumes hosts before the separate storm order can resolve.
        # Unknown/stalled durations retain the existing provisional maintenance
        # bid, explicitly distinguished from a known capture horizon.
        capture_turns = 1 if storm or not known_duration else math.ceil(max(estimates)) + 1
        diagnostic['capture_horizon'] = dict(
            turns=capture_turns, known=storm or known_duration,
            basis='storm this turn' if storm else (
                'slowest conditional breach estimate plus storm turn' if known_duration
                else 'provisional maintenance horizon; capture time unknown'))
        stalled_assault = 'breached' in phases and not storm
        if stalled_assault:
            # The wall-work objective is finished, but this force cannot yet
            # justify an assault. Holding is still available; it cannot claim
            # the fort's capture value every turn as if capture were imminent.
            diagnostic['capture_horizon'] = dict(
                turns=None, known=False,
                basis='breached but assault refused; no supported capture horizon')
        value = base_target_value
        if enemy_fort_report:
            from dominions.agent.fort_conquest_value import incremental_over_existing_fort

            # The province row already contains the static fort asset. Remove
            # it while the capture horizon is unknown or refused; add the
            # shared full capture value only for a supported projected horizon.
            if existing_fort_credit is not None and not stalled_assault and (known_duration or storm):
                capture = incremental_over_existing_fort(
                    province, nation_id=obs.nation_id,
                    status='projected' if not storm else 'captured',
                    horizon=capture_turns,
                    existing_credit=existing_fort_credit,
                    capital_verified=(pid == (getattr(obs, 'nation_state', None) or {}).get('capital_id')),
                    enemy_controller_verified=province.get('owner') == obs.nation_id)
                value += capture['value_gold']
                diagnostic['fort_conquest_value'] = capture
            else:
                diagnostic['fort_conquest_value'] = {
                    'value_gold': 0.0, 'known_horizon': False,
                    'basis': 'static fort credit withheld until capture horizon is supported',
                }
        if storm:
            value = min(f['forecast']['p_win'] * value - f['forecast']['exp_loss_gold']
                        for f in assessment['forecasts'])
        credited_value = 0.0 if stalled_assault else value
        tag = V.value(ctx, credited_value, 'land',
                      ('hold breached fort; capture credit withheld after assault refusal'
                       if stalled_assault else f'{action}: reported enemy fort; current scenario assessment'),
                      turns=capture_turns, changes={})
        share = replace(tag, value=tag.value / len(groups), raw=tag.raw / len(groups))
        diagnostic['status'] = f'{action} proposed'
        candidates.append(Alternative(
            orders=[ProposedOrder('set_map_order', iid, {'order_code': code}, share) for iid in groups],
            plan=f'{action} at {pid}', score=credited_value,
            features={'mission': 'siege', 'from': pid, 'to': pid,
                      'priced_commanders': list(groups), 'siege': diagnostic},
            trace=[Reason('current siege commitment', evidence, diagnostic)]))
        from dominions.agent.tactics.siege_reinforcement import joint_alternative
        from dominions.agent.tactics.siege_reinforcement import propose as reinforce

        maintenance = candidates[-1]
        from copy import deepcopy

        from dominions.agent.siege_mage_evaluation import evaluator
        from dominions.agent.tactics.siege_mage_support import proposals as mage_proposals

        mage_offers = mage_proposals(
            obs, ctx, pid, siege_commanders=groups,
            assessment_for=evaluator(obs, ctx, pid, army, assessment, policy,
                                     V.province_value(ctx.features['beliefs'], obs.turn, pid),
                                     breached='breached' in phases),
            research_gold=getattr(policy, 'mage_support_research_gold', 8.0),
            absent_turns=getattr(policy, 'mage_support_absent_turns', 3))
        for offer in mage_offers:
            if offer.features['travel_turns'] == 0:
                # A local mage joins the same assault/hold order as its army;
                # it cannot be allocated as a lone stormer.
                supported = offer.features['assessment_evidence']['supported_assessment']
                supported_code = 31 if supported['storm_approved'] else 0
                joined = deepcopy(maintenance.orders) + offer.orders
                for order in joined:
                    order.args = {**order.args, 'order_code': supported_code}
                offer.orders = joined
                offer.features['coupled_commander_ids'] = sorted(
                    order.commander_iid for order in joined)
                offer.plan = ('storm' if supported_code == 31 else 'maintain siege') + f' at {pid} with mage support'
            candidates.append(offer)
        reinforcements = reinforce(obs, ctx, pid, army, assessment, policy,
                                       V.province_value(ctx.features['beliefs'], obs.turn, pid),
                                       {r['province'] for r in reports if r['phase'] != 'captured'})
        joint = joint_alternative(reinforcements, V.province_value(ctx.features['beliefs'], obs.turn, pid))
        if joint is not None:
            reinforcements.append(joint)
        for reinforcement in reinforcements:
            reinforcement.orders = maintenance.orders + reinforcement.orders
            reinforcement.score += maintenance.score
            reinforcement.features['siege'] = diagnostic
            reinforcement.features['coupled_commander_ids'] = sorted(
                {o.commander_iid for o in reinforcement.orders})
            candidates.append(reinforcement)
    ctx.features['siege_diagnostics'] = diagnostics
    # Fast mode selects index zero; appended reinforcement plans must compete.
    return sorted(candidates, key=lambda a: -sum(
        o.valuation.value for o in a.orders if o.valuation is not None))
