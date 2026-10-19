"""Stage an idle army over owned land when it unlocks a supported modeled attack."""

import math
from dataclasses import replace

from dominions.agent.battle_environment import attach
from dominions.agent.movement import refusal
from dominions.agent.types import Alternative, ProposedOrder, Reason


def propose(obs, ctx, policy):
    store = ctx.features.get("beliefs")
    model = getattr(store, "_attack_odds_model", None)
    if model is None:
        return None
    provinces = {p["province_id"]: p for p in obs.provinces}
    own = {p for p, r in provinces.items() if r.get("owner") == obs.nation_id}
    units = [u for u in obs.units if u.get("nation") == obs.nation_id]
    mages = {r["instance_id"] for r in store.read("belief_mage", turn=obs.turn)}
    holy = ctx.features.get("holy_types") or set()
    from dominions.agent.deployment_planning import committed_commanders

    busy = committed_commanders(ctx, None)
    led = ctx.features.get("led_squads") or {}
    orderable = ctx.features.get("orderable")
    groups = {}
    for u in units:
        iid = u["instance_id"]
        if (
            u.get("is_commander")
            and iid not in busy
            and (iid not in mages or any(
                troop.get('province') == u.get('province')
                and not troop.get('is_commander') and not troop.get('is_mount')
                and 0 < troop.get('current_hp', 0) < 2000
                and troop.get('squad_id') in led.get(iid, []) for troop in units))
            and u.get("type_id") not in holy
            and iid in led
            and (orderable is None or iid in orderable)
        ):
            groups.setdefault(u["province"], []).append(u)

    def army(p):
        cs = groups.get(p, [])
        sids = {s for c in cs for s in led[c["instance_id"]]}
        from dominions.agent.force_members import with_ridden_mounts

        return with_ridden_mounts(
            cs
            + [
                u
                for u in units
                if u["province"] == p and not u.get("is_commander") and u.get("squad_id") in sids
            ],
            units,
        )

    beliefs = {
        r["province"]: attach(r, obs, r["province"]) for r in store.read("belief_indep", turn=obs.turn) if not r.get("stale")
    }
    threatened = set(ctx.features.get("threats") or [])
    candidates = []
    unpriced_fronts = set()
    ready_targets = set()
    ctx.features['concentration_ready_targets'] = {'turn': obs.turn, 'targets': ready_targets}
    for option in store.read("belief_attack_option", turn=obs.turn):
        stage, target = option["from_province"], option["to_province"]
        owner = option.get("owner_est")
        if (
            stage not in own
            or target in own
            or owner is None
        ):
            continue
        if owner == 0:
            if target not in beliefs or not callable(getattr(model, 'p_win_indep', None)):
                continue
        else:
            from dominions.agent.lanes.military import at_war_with

            if (provinces.get(target, {}).get('owner') != owner
                    or not at_war_with(store, ctx, owner, obs.nation_id)
                    or not callable(getattr(model, 'national_assessment', None))):
                continue
        if owner != 0:
            # Owned-land staging does not require a resident border army or
            # an immediately worthwhile attack. Reprice after the reserve arrives.
            unpriced_fronts.add((stage, target))
        base = army(stage)
        if not base:
            continue
        if owner == 0:
            before = model.p_win_indep(base, obs.turn, beliefs[target])
        else:
            estimate, _ = model.national_assessment(base, obs, target)
            if estimate is None:
                unpriced_fronts.add((stage, target))
                continue
            before = estimate[0]
        if (
            not isinstance(before, (int, float))
            or not math.isfinite(before)
            or not 0 <= before <= 1
        ):
            continue
        base_loss_gold = 0.0
        siege_before = None
        if before >= policy.threshold:
            from dominions.agent import value as V

            base_lt, base_lg, base_sg = (model.expected_loss(base, obs.turn, beliefs[target])
                                         if owner == 0 else estimate[1:])
            if not all(isinstance(v, (float, int)) and math.isfinite(v) and v >= 0
                       for v in (base_lt, base_lg, base_sg)):
                continue
            if not policy.preservation_refusal(
                {"p_win": before, "exp_loss_troops": base_lt, "exp_loss_gold": base_lg,
                 "stack_gold": base_sg,
                 "stack_n": sum(not u.get("is_commander") for u in base),
                 "stack_soldiers": sum(not u.get("is_commander") and not u.get("is_mount") for u in base)},
                target_value=V.province_value(store, obs.turn, target),
            ):
                unpriced_fronts.discard((stage, target))
                ready_targets.add(target)
                if owner != 0 and provinces.get(target, {}).get('has_fort'):
                    from dominions.agent.siege_assessment import assess
                    siege_before = assess(obs, ctx, target, base, policy, breached=False)
                else:
                    continue
            base_loss_gold = base_lg
        for source in provinces[stage].get("neighbours", []):
            if source not in own or source in threatened or stage in threatened:
                continue
            donor = army(source)
            if sum(not u.get("is_commander") and not u.get("is_mount")
                   for u in donor) < policy.min_troops:
                continue
            # Explicit provisional reserve rule; PD is not a calibrated defense forecast.
            border = any(n not in own for n in provinces[source].get("neighbours", []))
            from dominions.agent import value as V

            exposed = border and not (
                provinces[source].get("has_fort") and (provinces[source].get("defense") or 0) >= 20
            )
            # Charge the full source value, not an invented probability of losing it.
            exposure_cost = V.province_value(store, obs.turn, source) if exposed else 0.0
            if not math.isfinite(exposure_cost) or exposure_cost < 0:
                continue
            if refusal(
                donor,
                provinces[source],
                provinces[stage],
                ctx.features.get("movement_traits") or {},
            ):
                continue
            combined = base + donor
            # THE FOLD-IN EXISTS TO ENABLE NEXT TURN'S ATTACK, so the force it builds must be
            # able to make that attack. `ExpansionDecider.troop_floor` (PR #1537) refuses an
            # under-strength attack on an independent, and this tactic would otherwise spend a
            # turn of marching to buy that refusal. The DONOR gate above stays at
            # `policy.min_troops` on purpose: massing a small reinforcement into a staging
            # province is exactly the behaviour the combat loop needs, and raising it would
            # stop a force ever growing INTO the floor. Only the combined attacking force is
            # held to what the target demands.
            if sum(not u.get("is_commander") and not u.get("is_mount")
                   for u in combined) < policy.troop_floor({"owner_est": owner}):
                continue
            if target not in provinces or target not in provinces[stage].get("neighbours", []):
                continue
            if refusal(
                combined,
                provinces[stage],
                provinces[target],
                ctx.features.get("movement_traits") or {},
            ):
                continue
            if owner == 0:
                p = model.p_win_indep(combined, obs.turn, beliefs[target])
                lt, lg, sg = model.expected_loss(combined, obs.turn, beliefs[target])
            else:
                estimate, _ = model.national_assessment(combined, obs, target)
                if estimate is None:
                    continue
                p, lt, lg, sg = estimate
            if not all(isinstance(v, (float, int)) and math.isfinite(v) for v in (p, lt, lg, sg)):
                continue
            if not 0 <= p <= 1 or p < policy.threshold or lg < 0 or sg < 0:
                continue
            from dominions.agent import value as V

            value = V.province_value(store, obs.turn, target)
            if policy.preservation_refusal(
                {"exp_loss_troops": lt, "exp_loss_gold": lg,
                 "stack_gold": sg, "p_win": p,
                 "stack_n": sum(not u.get("is_commander") for u in combined),
                 "stack_soldiers": sum(not u.get("is_commander") and not u.get("is_mount")
                                       for u in combined)},
                target_value=value,
            ):
                continue
            # The base attack fails a probability or preservation gate. Compare
            # this feasible opportunity with holding, not hypothetical base losses.
            benefit = p * value - lg - exposure_cost
            siege_timing_gain = None
            if siege_before is not None:
                from dominions.agent.siege_assembly import improvement
                from dominions.agent.siege_assessment import assess
                siege_after = assess(obs, ctx, target, combined, policy, breached=False)
                siege_timing_gain = improvement(siege_before, siege_after, value)
                # A field-ready army already has an attack option. Credit only
                # incremental siege timing and field losses saved, not the full target twice.
                benefit = siege_timing_gain + base_loss_gold - lg - exposure_cost
            if not math.isfinite(benefit) or benefit <= 0:
                continue
            ids = sorted(c["instance_id"] for c in groups[source])
            valuation = V.value(
                ctx,
                benefit,
                "force",
                (f"siege assembly {source}->{stage} toward {target}: conditional timing gain "
                 f"{siege_timing_gain:.1f} plus field losses saved {base_loss_gold - lg:.1f} "
                 f"minus source exposure {exposure_cost:.1f}; uncalibrated"
                 if siege_timing_gain is not None else
                 f"concentrate {source}->{stage} toward {target}: feasible modeled probability {p:.3f} "
                 f"times target value {value:.1f} minus future battle loss {lg:.1f} "
                 f"and source exposure charge {exposure_cost:.1f}"),
                turns=2,
                changes={},
            )
            receivers = (sorted(c['instance_id'] for c in groups[stage])
                         if siege_timing_gain is not None else [])
            participants = ids + receivers
            share = replace(
                valuation, value=valuation.value / len(participants), raw=valuation.raw / len(participants)
            )
            candidates.append(
                Alternative(
                    orders=[
                        ProposedOrder("move", iid, {"destination": stage}, valuation=share)
                        for iid in ids
                    ] + [ProposedOrder("set_map_order", iid, {"order_code": 0}, valuation=share)
                         for iid in receivers],
                    plan=f"concentrate {source}->{stage} toward {target}",
                    score=valuation.value,
                    features={
                        "source": source,
                        "siege_timing_gain": siege_timing_gain,
                        "coupled_commander_ids": sorted(participants) if receivers else [],
                        "source_exposure_cost": exposure_cost,
                        "stage": stage,
                        "target": target,
                        "target_owner": owner,
                        "p_before": before,
                        "base_expected_loss_gold": base_loss_gold,
                        "p_combined": p,
                    },
                    trace=[
                        Reason(
                            "concentration",
                            {"commanders": ids, "expected_loss_troops": lt},
                            "assigned force; one owned-land step; replan attack next turn; source defense rule is provisional",
                        )
                    ],
                )
            )
    return (max(candidates, key=lambda c: c.score) if candidates else
            stage_unpriced(obs, ctx, policy, provinces, own, groups, army, unpriced_fronts))


def stage_unpriced(obs, ctx, policy, provinces, own, groups, army, unpriced_fronts):
    """Offer residual staging without assigning capture value or combat odds."""
    from dominions.agent.lanes.military import at_war_with
    from dominions.agent.tactics import stack_roles as SR
    from dominions.agent.tactics.collector import _path
    store = ctx.features['beliefs']
    model = getattr(store, '_attack_odds_model', None)
    beliefs = {row['province']: attach(row, obs, row['province']) for row in store.read('belief_indep', turn=obs.turn) if row.get('province') is not None and not row.get('stale')}
    threatened = set(ctx.features.get('threats') or [])
    candidates = []
    # WHICH army, toward WHICH objective (user direction 2026-09-18: "moved toward valid
    # targets based on their stack type ... and positioned close to the target if possible
    # until they build up sufficient power to attack"). Read once per turn, cached per
    # target: both are pure belief reads and the loop below is O(stage x source x split).
    need_cache: dict[int, dict] = {}
    held_frontier: list[Reason] = []
    options = list(store.read('belief_attack_option', turn=obs.turn))
    unpriced_fronts = set(unpriced_fronts)
    ready = ctx.features.get('concentration_ready_targets') or {}
    ready_targets = set(ready.get('targets') or []) if ready.get('turn') == obs.turn else set()
    existing = {(o['from_province'], o['to_province']) for o in options}
    # An empty friendly frontier may have no attack row until a leader arrives.
    # Discover staging destinations from the current map, without inventing odds.
    for stage in sorted(own):
        for target in provinces[stage].get('neighbours', []):
            owner = provinces.get(target, {}).get('owner')
            if (target in own or owner in (None, 0, 4, obs.nation_id)
                    or (stage, target) in existing
                    or (owner not in (0, 4, obs.nation_id) and not at_war_with(store, ctx, owner, obs.nation_id))):
                continue
            options.append(dict(from_province=stage, to_province=target, owner_est=owner))
            existing.add((stage, target))
            unpriced_fronts.add((stage, target))
    for option in options:
        stage, target = option['from_province'], option['to_province']
        owner = option.get('owner_est')
        from dominions.agent.lanes.military import CONQUEST_PRIORITY_PWIN
        conquest_priority = (isinstance(option.get('p_win'), (int, float)) and math.isfinite(float(option['p_win'])) and float(option['p_win']) >= CONQUEST_PRIORITY_PWIN)
        if (target in ready_targets
                or ((stage, target) not in unpriced_fronts and not conquest_priority)
                or stage not in own or target in own or owner is None or stage in threatened
                or provinces.get(target, {}).get('owner') != owner
                or target not in provinces[stage].get('neighbours', [])
                or (owner not in (0, 4, obs.nation_id) and not at_war_with(store, ctx, owner, obs.nation_id))):
            continue
        focus = ctx.features.get('campaign_focus') or {}
        if (focus.get('turn') == obs.turn and owner != 0 and focus.get('target') not in (None, owner)):
            continue
        for source in sorted(groups):
            if source not in own or source == stage or source in threatened:
                continue
            exposed = any(n not in own and provinces.get(n, {}).get('owner') != 0
                          for n in provinces[source].get('neighbours', []))
            full = army(source)
            all_ids = sorted(c['instance_id'] for c in groups[source])
            # Exposed sources offer complete single-leader detachments, not
            # the entire province army. Source loss is charged in full below;
            # remaining headcount is evidence, never a defense probability.
            selections = [[cid] for cid in all_ids] if exposed else [all_ids]
            for commanders in selections:
                squads = {sid for cid in commanders for sid in
                          (ctx.features.get('led_squads') or {}).get(cid, [])}
                from dominions.agent.force_members import with_ridden_mounts

                donor = with_ridden_mounts([u for u in full if
                    u['instance_id'] in commanders or
                    (not u.get('is_commander') and not u.get('is_mount')
                     and u.get('squad_id') in squads)], full)
                if any(not 0 < u.get('current_hp', 0) < 2000 for u in donor):
                    continue
                soldiers = sum(not u.get('is_commander') and not u.get('is_mount') for u in donor)
                if soldiers < policy.min_troops:
                    continue
                leaving = {u['instance_id'] for u in donor}
                retained = [u['instance_id'] for u in obs.units if u.get('province') == source
                            and u.get('nation') == obs.nation_id and not u.get('is_commander')
                            and not u.get('is_mount') and 0 < u.get('current_hp', 0) < 2000
                            and u['instance_id'] not in leaving]
                if exposed and not retained:
                    continue
                path = _path(source, stage, {p:r.get('neighbours',[]) for p,r in provinces.items()}, own)
                if not path or any(p in threatened for p in path):
                    continue
                if refusal(donor, provinces[source], provinces[path[1]],
                           ctx.features.get('movement_traits') or {}):
                    continue
                composition_p_win = None
                if conquest_priority:
                    if owner == 0:
                        if model is None or not callable(getattr(model, 'p_win_indep', None)) or target not in beliefs:
                            continue
                        composition_p_win = model.p_win_indep(donor, obs.turn, beliefs[target])
                    else:
                        if model is None or not callable(getattr(model, 'national_assessment', None)):
                            continue
                        estimate, _ = model.national_assessment(donor, obs, target)
                        composition_p_win = estimate[0] if estimate is not None else None
                    if not isinstance(composition_p_win, (int, float)) or not math.isfinite(float(composition_p_win)) or composition_p_win < CONQUEST_PRIORITY_PWIN:
                        continue
                # Source exposure remains an explicit safety input and audit
                # field. It is not converted into a capture claim: this move
                # has no current combat estimate and earns no land value.
                from dominions.agent import value as V

                exposure = V.province_value(store, obs.turn, source) if exposed else 0.0
                objective = V.province_value(store, obs.turn, target)
                if (not isinstance(exposure, (int, float)) or not math.isfinite(exposure)
                        or exposure < 0 or not isinstance(objective, (int, float))
                        or not math.isfinite(objective) or (not conquest_priority and objective <= exposure)):
                    continue
                turns = len(path) - 1
                if turns < 1 or turns > 4:
                    continue
                # Residual priority is a secondary ordering hint only. It is
                # deliberately dimensionless and cannot outbid priced combat.
                residual_priority = 1.0 / max(1, turns)
                # Is this the right KIND of force for this objective? Ranking only: the
                # answer sits below every priced signal and above the route-length hint,
                # and an under-strength stack still stages -- it builds up on the spot.
                need = SR.objective_need(store, obs, provinces, target, need_cache)
                gamedata = ctx.features.get('gamedata_db')
                role, role_rank, role_why = SR.suitability(donor, soldiers, need, gamedata)
                # ALREADY IN POSITION. `source == stage` is skipped above, so a stack that
                # already borders a lawful objective can only ever be offered a march
                # somewhere else -- and, next turn, the march back. v12-round24 g002 t49-51:
                # a 98-soldier army paced 44 -> 56 -> 44 while province 44 sat next door to
                # objective 38 and its believed 30 bodies. It stays instead, and builds up.
                # A conquest-priority advance is a PRICED claim (p_win >= 0.80 on the target
                # itself, checked above). It is never refused for standing somewhere useful.
                in_place = None if conquest_priority else SR.already_in_position(
                    obs, ctx, store, provinces, own, source, donor, soldiers, role_rank,
                    gamedata, need_cache)
                if in_place is not None:
                    here, here_role, here_why = in_place
                    held_frontier.append(Reason(
                        'already in position',
                        {'commanders': commanders, 'soldiers': soldiers, 'stands_on': source,
                         'bordering_objective': here, 'bordering_role': here_role,
                         'offered_objective': target, 'offered_role': role},
                        f'refused the march {source}->{path[1]}: this stack already borders '
                        f'objective {here} ({here_why}) and suits it at least as well as '
                        f'{target} ({role_why}); it stays in staging range to build up'))
                    continue
                basis = ('residual owned-land staging; no capture credit, combat odds, '
                         'or headcount readiness; reprice after arrival')
                tag = V.Valuation(0.0, 'force', V.node_of(ctx), basis,
                                  raw=0.0, turns=turns, win=None, win_basis='')
                share = replace(tag, value=0.0, raw=0.0)
                candidates.append(Alternative(
                    orders=[ProposedOrder('move', i, {'destination':path[1]}, share) for i in commanders],
                    plan=f'stage reserve toward {stage} for war objective {target}', score=0.0,
                    features={'staging_without_combat_estimate':True, 'route':path, 'objective':target,
                              'conquest_advance_priority': conquest_priority, 'conquest_priority': conquest_priority,
                              'target_p_win': option.get('p_win'), 'composition_p_win': composition_p_win,
                              'source_exposure_cost':exposure, 'retained_soldier_ids':retained,
                              'priced_commanders':commanders, 'staging_commanders':commanders,
                              'departing_unit_ids':sorted(leaving),
                              'stack_role': role, 'stack_role_rank': role_rank,
                              'objective_believed_garrison': need['soldiers'],
                              'objective_has_fort': need['has_fort'],
                              'residual_priority': residual_priority},
                    trace=[Reason('war reinforcement', {'commanders':commanders,'soldiers':soldiers,
                                  'route':path,'target':target,'source_exposure_cost':exposure},
                                  'conditional staging heuristic; no battle or attack-intent probability; replan next turn'),
                           Reason('stack role', {'role': role, 'rank': role_rank,
                                                 'target': target, 'soldiers': soldiers,
                                                 'believed_garrison': need['soldiers'],
                                                 'has_fort': need['has_fort']},
                                  role_why)]))
    ctx.features['staging_held_in_position'] = {'turn': obs.turn, 'reasons': held_frontier}
    if not candidates:
        return None
    best = max(candidates, key=_staging_preference)
    best.trace.extend(held_frontier)
    return best


def _staging_preference(alternative):
    """Ranking key for residual staging. Priced signals first, then force fit, then route.

    `conquest_advance_priority` and `score` are untouched and still decide first, so
    nothing added here can outbid a priced claim. `stack_role_rank` then prefers a force
    that can actually finish the objective over one that must still build up, and only
    then does the old dimensionless route-length hint break the tie.
    """
    from dominions.agent.tactics import stack_roles as SR

    features = alternative.features
    return (bool(features.get('conquest_advance_priority')),
            alternative.score or 0.0,
            features.get('stack_role_rank', SR.RANK_UNASSESSED),
            features.get('residual_priority', 0.0))
