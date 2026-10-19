"""Build a current province-wide candidate from visible units and public rules.

Assignment values are supplied unit valuations, not combat probabilities. Base
leadership is an explicit estimate of effective capacity until instance
leadership is observed; current instance budgets override it explicitly.
"""

import sqlite3
from functools import lru_cache
from pathlib import Path

from dominions.agent.battle_environment import attach
from dominions.agent.province_assignment import plan_assignment

MAP_VERBS = {"move", "sneak", "set_map_order", "cast_ritual", "forge_item", "build", "demolish"}


def committed_commanders(ctx, destination):
    """Earlier lane choices own their current map duties, as in Synthesis."""
    claims = {}
    from dominions.agent.types import Lane

    for result in ctx.lane_results.values():
        if result.lane in {Lane.MILITARY, Lane.MAGIC, Lane.BATTLE, Lane.SYNTHESIS}:
            continue  # superseded self/later-lane choices cannot bind a fresh military decision
        for order in result.chosen_orders():
            if order.method in MAP_VERBS:
                claims.setdefault(order.commander_iid, order)
    return {
        cid
        for cid, order in claims.items()
        if order.method != "move" or order.args.get("destination") != destination
    }


@lru_cache(maxsize=4)
def _rules(path, mtime_ns, size):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        fields = "id,leader,undeadleader,magicleader,undead,demon,magicbeing,almostundead,minsizeleader,size"
        return {int(r["id"]): dict(r) for r in db.execute("SELECT " + fields + " FROM BaseU")}
    finally:
        db.close()


def _number(value):
    if value in (None, ""):
        return 0
    return int(value)


def candidate(obs, ctx, source, commanders, destination, *, excluded_unit_ids=()):
    """Exact proposed membership; no orders are written here.

    Returns None only for legacy contexts without a declared rules database or
    observed squad ownership. A declared but invalid database raises visibly.
    """
    db = ctx.features.get("gamedata_db")
    led = ctx.features.get("led_squads")
    if db is None or led is None:
        return None
    db = Path(db)
    st = db.stat()
    rules = _rules(str(db), st.st_mtime_ns, st.st_size)
    led = {int(k): list(v) for k, v in led.items()}
    units = {u["instance_id"]: u for u in obs.units}
    excluded = set(excluded_unit_ids)
    if any(units.get(i, {}).get("is_commander") for i in excluded):
        raise ValueError("troop exclusions cannot remove a commander")
    budgets = {}
    requirements = {}
    values = {}
    effective = ctx.features.get("effective_leadership")
    if effective is not None and effective.get("turn") != obs.turn:
        raise ValueError("effective leadership is not from the current turn")
    overrides = (effective.get("budgets") or {}) if effective is not None else {}
    unit_values = ctx.features.get("unit_value") or {}
    from dominions.agent.beliefs.attack_odds import current_injuries

    directly_injured = {iid for iid, u in units.items() if current_injuries([u], obs.turn)}
    injured = set(directly_injured)
    injured |= {u.get("rider_iid") for u in units.values()
                if u.get("is_mount") and u["instance_id"] in injured}
    unavailable = committed_commanders(ctx, destination) | (set(commanders) & injured)
    orderable = ctx.features.get("orderable")
    if orderable is not None:
        unavailable |= set(commanders) - set(orderable)
    for cid in commanders:
        u = units.get(cid, {})
        rule = rules.get(u.get("type_id"))
        if cid in overrides:
            budgets[cid] = overrides[cid]
        elif rule is not None and not _number(rule["minsizeleader"]):
            from dominions.agent.path_leadership import special_capacity

            budgets[cid] = special_capacity(u, obs.turn, {
                "ordinary": _number(rule["leader"]),
                "undead": _number(rule["undeadleader"]),
                "magic": _number(rule["magicleader"]),
            })
        # Minimum-size leadership needs pair-specific eligibility, so the
        # generic adapter cannot silently claim the unrestricted capacity.
    for iid, u in units.items():
        rule = rules.get(u.get("type_id"))
        if rule is None or u.get("is_commander") or u.get("is_mount"):
            continue
        kind = (
            "undead"
            if any(_number(rule[k]) for k in ("undead", "demon", "almostundead"))
            else "magic"
            if _number(rule["magicbeing"])
            else "ordinary"
        )
        requirements[iid] = {kind: 1}
        value = unit_values.get(u.get("type_id"))
        if value is None:
            cost = (ctx.features.get("unit_costs") or {}).get(u.get("type_id"))
            if cost is not None:
                from dominions.agent.recruit_mix import composite

                value = composite(cost)
        if value is not None:
            values[iid] = float(value)
    guards = {sid for squads in (ctx.features.get("guard_squads") or {}).values() for sid in squads}
    protected = set(ctx.features.get("protected_unit_ids") or ())
    protected |= {iid for iid, u in units.items() if u.get("squad_id") in guards}
    # Troops already committed to a different earlier-lane movement cannot be
    # donated to this army without repricing that other deployment as well.
    from dominions.agent.types import Lane

    moving_elsewhere = set()
    for lane_result in ctx.lane_results.values():
        if lane_result.lane in {Lane.MILITARY, Lane.MAGIC, Lane.BATTLE, Lane.SYNTHESIS}:
            continue
        for order in lane_result.chosen_orders():
            if order.method in {"move", "sneak"} and order.args.get("destination") != destination:
                moving_elsewhere.add(order.commander_iid)
    reserved_squads = {sid for cid in moving_elsewhere for sid in led.get(cid, [])}
    protected |= {iid for iid, u in units.items() if u.get("squad_id") in reserved_squads}
    result = plan_assignment(
        obs,
        source,
        commanders,
        led,
        budgets,
        requirements,
        values,
        protected_unit_ids=protected,
        unavailable_commanders=unavailable,
        unavailable_unit_ids=injured | excluded,
    )
    result["commander_selection_evidence"] = {
        "turn": obs.turn,
        "considered_ids": sorted(commanders),
        "budgeted_ids": sorted(budgets),
        "unavailable_ids": sorted(set(commanders) & unavailable),
        "resident_ids": sorted(iid for iid, u in units.items()
                               if u.get("province") == source and u.get("nation") == obs.nation_id
                               and u.get("is_commander") and 0 < u.get("current_hp", 0) < 2000),
        "scope": "selection inputs and prior commitments; not attack authorization",
    }
    result["injury_selection_evidence"] = {
        "turn": obs.turn,
        "observed_injured_ids": sorted(directly_injured),
        "linked_rider_ids": sorted(iid for iid in injured - directly_injured if iid in units),
        "scope": "current partial injury flags; absence does not establish march fitness",
    }
    result["explicit_excluded_unit_ids"] = sorted(excluded)
    result["destination"] = destination
    result["leadership_basis"] = (
        "current instance overrides where supplied; otherwise public base and current path-derived special-capacity estimate, effective modifiers unverified"
    )
    result["value_basis"] = (
        "current supplied unit_value; assignment heuristic, not calibrated combat value"
    )
    return result


def price_candidate(obs, ctx, store, option, commanders, *, excluded_unit_ids=()):
    """Price exact feasible province-wide membership before target ranking.

    Return (repriced row, assignment plan), or (None, plan) when unsupported.
    A None plan means this legacy context has not enabled assignment planning.
    """
    import json
    import math

    selection = {"excluded_unit_ids": excluded_unit_ids} if excluded_unit_ids else {}
    plan = candidate(obs, ctx, option["from_province"], commanders, option["to_province"], **selection)
    if plan is None:
        if option.get('combat_magic_plan'):
            return None, {'pricing_status': 'national script requires exact assembled army',
                          'pricing_blocker': 'assignment_setup'}
        return option, None
    if plan["release_to_garrison_ids"]:
        from dominions.agent.garrison_release import release_orders

        try:
            release_orders(
                obs, plan, ctx.features.get("led_squads") or {},
                protected_ids=ctx.features.get("protected_unit_ids") or (),
                guard_squads=ctx.features.get("guard_squads"),
            )
        except ValueError as exc:
            plan["pricing_status"] = f"garrison release unavailable: {exc}"
            return None, plan
    for group in plan["transfers"]:
        cid = group["commander"]
        led = ctx.features.get("led_squads") or {}
        guards = ctx.features.get("guard_squads") or {}
        slots = led.get(cid, led.get(str(cid), []))
        protected_slots = guards.get(cid, guards.get(str(cid), []))
        if len(slots) >= 5 and not set(slots) - set(protected_slots):
            plan["pricing_status"] = "recipient has no unprotected squad slot for transfers"
            return None, plan
    tracker = getattr(store, "_attack_odds_model", None)
    if plan["status"] != "planned":
        plan["pricing_status"] = "current assignment plan unavailable"
        plan["pricing_blocker"] = "assignment"
        return None, plan
    if not plan["capacity_remaining"]:
        plan["pricing_status"] = "no selected commander has current leadership capacity evidence"
        plan["pricing_blocker"] = "leadership"
        return None, plan
    if tracker is None:
        plan["pricing_status"] = "current attack model unavailable"
        plan["pricing_blocker"] = "model"
        return None, plan
    army_ids = set(plan["priced_unit_ids"])
    army = [u for u in obs.units if u["instance_id"] in army_ids]
    from dominions.agent.movement import refusal

    provinces = {p["province_id"]: p for p in obs.provinces}
    source = provinces.get(option["from_province"])
    target = provinces.get(option["to_province"])
    if source is None or target is None:
        plan["pricing_status"] = "movement: current source or target observation unavailable"
        return None, plan
    movement_reason = refusal(army, source, target, ctx.features.get("movement_traits") or {})
    if movement_reason:
        plan["pricing_status"] = "movement: " + movement_reason
        return None, plan
    # Resolve the same transfer package that execution will materialize. Pricing
    # old squad ownership hides commander support and prices the wrong topology.
    from dominions.agent.candidate_combat_setup import resolve, restrict

    led = {int(cid): squads for cid, squads in (ctx.features.get("led_squads") or {}).items()}
    try:
        assembly = (transfer_orders(
            obs, plan, led, ctx.features.get("guard_squads"),
            protected_ids=ctx.features.get("protected_unit_ids") or (),
        ) if plan["transfers"] or plan["release_to_garrison_ids"] else [])
        source_units = [u for u in obs.units if u.get("province") == option["from_province"]
                        or u["instance_id"] in army_ids]
        magic_orders = []
        if option.get('combat_magic_plan'):
            from dominions.agent.combat_magic_plans import orders as spell_orders

            magic_orders = spell_orders(option['combat_magic_plan'], obs, army,
                                       ctx.features['gamedata_db'])
        resolved = resolve(source_units, assembly + magic_orders, turn=obs.turn, led_squads=led,
                           native_setup=ctx.features.get("native_combat_setup"))
        army = restrict(resolved, army_ids)
    except (ValueError, KeyError) as exc:
        plan["pricing_status"] = f"proposed assignment setup unresolved: {exc}"
        plan["pricing_blocker"] = "assignment_setup"
        return None, plan
    plan["combat_setup_scope"] = "proposed transfers and explicit national spell plan; remaining current tactical descriptors"
    plan['combat_magic_plan'] = option.get('combat_magic_plan')
    beliefs = [
        r
        for r in store.read("belief_indep", turn=obs.turn)
        if r["province"] == option["to_province"] and not r.get("stale")
    ]
    from dominions.agent.contested_target import assess

    plan["contested_target"] = assess(obs, option["to_province"])
    if option["owner_est"] == 0:
        if plan["contested_target"]["visible_competing_force"]:
            plan["pricing_status"] = "independent-only model does not cover visible competing arrivals"
            plan["pricing_blocker"] = "contested_target"
            return None, plan
        if len(beliefs) != 1:
            plan["pricing_status"] = "current defender belief unavailable"
            return None, plan
        belief = attach(beliefs[0], obs, option["to_province"])
        if hasattr(tracker, "independent_support"):
            plan["model_support"] = tracker.independent_support(army, obs.turn, belief)
        probability = tracker.p_win_indep(army, obs.turn, belief)
        losses, loss_gold, force_gold = tracker.expected_loss(army, obs.turn, belief)
    else:
        reason = "current national attack model unavailable"
        estimate = None
        if (getattr(tracker, "national", None) is not None or getattr(tracker, "gnn_fallback", None) is not None):
            if hasattr(tracker, "national_assessment"):
                estimate, reason = tracker.national_assessment(army, obs, option["to_province"])
            else:
                estimate = tracker.national_estimate(army, obs, option["to_province"])
        if estimate is None:
            plan["pricing_status"] = reason or "national assessment unavailable"
            plan["pricing_blocker"] = "national_assessment"
            return None, plan
        probability, losses, loss_gold, force_gold = estimate
    values = (probability, losses, loss_gold, force_gold)
    if (
        not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in values)
        or probability > 1
    ):
        plan["pricing_status"] = "invalid current prediction"
        return None, plan
    from dominions.agent.combat_package_pipeline import ready_commanders
    troops = sum(not u.get("is_commander") for u in army)
    soldiers = sum(not u.get("is_commander") and not u.get("is_mount") for u in army)
    denominator = belief.get("est_total") if option["owner_est"] == 0 else option.get("target_est")
    row = dict(
        option,
        p_win=probability,
        target_est=denominator,
        exp_loss_troops=losses,
        exp_loss_gold=loss_gold,
        stack_gold=force_gold,
        stack_n=troops,
        stack_soldiers=soldiers,
        combat_package_commanders=sorted(ready_commanders(obs).intersection(u['instance_id'] for u in army)),
        stack_cmds=json.dumps(sorted(plan["capacity_remaining"])),
        ratio=soldiers / denominator if denominator and denominator > 0 else None,
    )
    row["deployment_plan"] = plan
    plan["pricing_status"] = "priced proposed assignments; requires successful execution"
    return row, plan


def transfer_orders(obs, plan, led_squads, guard_squads=None, *, protected_ids=()):
    """Materialize accepted plan groups with explicit squad IDs for later scripts.

    Existing full commanders join their largest squad; otherwise one new slot is
    used per recipient. Formation selection remains the tactician's decision.
    """
    from dominions.agent.types import ProposedOrder

    if plan["turn"] != obs.turn:
        raise ValueError("deployment plan is not from the current turn")
    from dominions.agent.garrison_release import release_orders

    releases = (
        release_orders(obs, plan, led_squads, protected_ids=protected_ids,
                       guard_squads=guard_squads)
        if plan["release_to_garrison_ids"] else []
    )
    # The native observation can omit troop membership while the commander
    # reconstruction still exposes led_squads. Reserve both views globally;
    # otherwise the first generated slot (0x00BB0001) can be assigned to a
    # different commander's existing squad and the later march is rejected.
    used = {u.get("squad_id") for u in obs.units if u.get("squad_id") is not None}
    used.update(sid for squads in (led_squads or {}).values() for sid in squads
                if sid is not None)
    used.update(sid for squads in (guard_squads or {}).values() for sid in squads
                if sid is not None)
    orders = list(releases)
    for group in plan["transfers"]:
        cid = group["commander"]
        slots = list(led_squads.get(cid, led_squads.get(str(cid), [])))
        if len(slots) >= 5:
            protected = (guard_squads or {}).get(cid, (guard_squads or {}).get(str(cid), []))
            slots = [sid for sid in slots if sid not in protected]
            if not slots:
                raise ValueError("no unprotected squad slot for transfers")
            sid = max(slots, key=lambda s: sum(u.get("squad_id") == s for u in obs.units))
        else:
            # The old fixed 0x00BB0001 seed was local to each call, so two
            # independently accepted packages could assign different
            # commanders the same squad. Encode the complete current commander
            # identity in a namespace disjoint from the tactical lane's
            # 0x40000000 IDs.  The five-bit epoch repeats every 32 turns, so
            # scan all epochs and skip IDs already observed or reserved in this
            # pass.  This also gives one commander multiple groups without
            # relying on a process-global counter (which would not survive a
            # restart).
            if not 0 <= int(cid) <= 0xFFFFFF:
                raise ValueError("commander identity cannot be encoded in deployment squad namespace")
            sid = None
            start_epoch = obs.turn & 0x1F
            for offset in range(32):
                epoch = (start_epoch + offset) & 0x1F
                candidate = 0x20000000 | (epoch << 24) | int(cid)
                if candidate not in used:
                    sid = candidate
                    used.add(candidate)
                    break
            if sid is None:
                raise ValueError("deterministic deployment squad namespace is exhausted")
        group["squad_id"] = sid
        orders.append(
            ProposedOrder(
                method="muster",
                commander_iid=cid,
                args={"unit_ids": sorted(group["unit_ids"] + group["mount_ids"]), "squad_id": sid},
            )
        )
    return orders


def value_assembly(assembly_orders, movement_orders, *, turn):
    """Attribute assembly's value to the exact attack package's valued marches.

    Zero is additional accounting value, not a claim that assembling soldiers
    has no utility. Call only after pricing the assembled deployment. Execution
    must still validate that deployment; these values do not authorize orders.
    """
    from math import isfinite

    from dominions.agent.value import Valuation

    marches = {}
    for move in movement_orders:
        if (
            move.method != "move"
            or move.commander_iid in marches
            or move.valuation is None
            or move.valuation.unit != "gold-eq"
            or not isfinite(move.valuation.value)
            or "destination" not in move.args
        ):
            raise ValueError("assembly requires uniquely valued marches")
        marches[move.commander_iid] = move
    # Validate the entire package before changing any valuation.
    if any(o.method not in {"muster", "release_troops"} or o.commander_iid not in marches
           for o in assembly_orders):
        raise ValueError("assembly requires a matching march")
    for order in assembly_orders:
        move = marches[order.commander_iid]
        order.valuation = Valuation(
            0.0,
            "land",
            move.valuation.node,
            f"assembly dependency for {move.commander_iid}->{move.args['destination']} "
            f"at turn {turn}; benefit and combat loss included in the exact deployment march valuation",
        )


def price_leadership_detachment(obs, ctx, store, option, commanders):
    """Construct and freshly price a leadership-only alternative.

    This does not choose it over combat-support mages or research. Callers must
    compare mission values and apply the normal attack gates to the returned row.
    """
    plan = candidate(obs, ctx, option["from_province"], commanders, option["to_province"])
    if not plan or plan.get("status") != "planned":
        return None, plan
    used = sorted(set(plan.get("assignments", {}).values()))
    if not used or set(used) == set(commanders):
        return None, plan
    row, compact = price_supported_candidate(obs, ctx, store, option, used)
    if compact is not None:
        compact["leadership_detachment"] = {
            "turn": obs.turn, "considered_commanders": list(commanders),
            "selected_commanders": used,
            "scope": "leadership-only alternative; combat repriced; research opportunity cost not included",
        }
    return row, compact


def price_supported_candidate(obs, ctx, store, option, commanders):
    """Retry unsupported attacker membership with an explicitly released detachment.

    Preserve a valid unrestricted candidate. Never mask unsupported defenders or
    remove a commander from the force being priced. All existing gates re-run.
    """
    row, plan = price_candidate(obs, ctx, store, option, commanders)
    if row is not None or not plan or plan.get("pricing_status") != "invalid current prediction":
        return row, plan
    support = plan.get("model_support") or {}
    missing = set(support.get("win_missing_composition") or [])
    missing.update(support.get("loss_missing_composition") or [])
    if not missing or any(not key.startswith("a") or not key[1:].isdigit() for key in missing):
        return row, plan
    types = {int(key[1:]) for key in missing}
    members = set(plan["priced_unit_ids"])
    # Reassignment considers the whole province. Excluding only the original
    # members would allow previously unselected troops of the same type back in.
    source = option.get("from_province")
    excluded = {u["instance_id"] for u in obs.units
                if u["type_id"] in types and (u["instance_id"] in members or
                    (source is not None and u.get("province") == source
                     and not u.get("is_commander")))}
    if not excluded or any(u.get("is_commander") for u in obs.units if u["instance_id"] in excluded):
        return row, plan
    alternative, alternative_plan = price_candidate(
        obs, ctx, store, option, commanders, excluded_unit_ids=excluded)
    if alternative_plan is not None:
        alternative_plan["detachment_basis"] = {
            "turn": obs.turn, "missing_full_force_features": sorted(missing),
            "excluded_unit_ids": sorted(excluded),
            "scope": "reassembled and repriced subset; requires successful release and deployment"}
    return alternative, alternative_plan


def leadership_candidates(obs, ctx, source, commanders, destination, caster_ids):
    """Keep ordinary leaders plus casters actually needed for special troops.

    A provisional assignment identifies special-leadership demand. The caller
    must reprice the returned membership; this is not an attack authorization.
    Ordinary-only forces retain the existing researcher preference.

    A COMBATANT IS NOT A RESEARCHER. `caster_ids` holds every commander with a magic
    path, and a summoned super-combatant -- a Troll King, a Golem, an Iron Angel -- has
    one, so the researcher preference dropped it from every attack stack it stood in.
    Two catalog answers to "this body is here to fight" exist and only the first was
    read here: `ready_commanders` (a chassis wearing its complete catalog kit) and
    `support_commanders` (a `led_army_support` chassis, such as the Troll King's Court,
    currently leading a legal army of its own followers). `agent/combat_package_pipeline.
    deployment_orders` already walks BOTH toward the objective; without the second one
    here, the magic lane marched a Troll King and his court up to the frontier and the
    military lane then refused him the last hostile step.

    Measured on the finished `v12-round8` batch (read-only, 2026-09-16): Troll Kings
    stood inside a priced attack option on 48 of g003's turns and 59 of g002's, yet
    across all four games the high-value summons carried a military-lane order or an
    attack-mission seat on 44 of 599 commander-turns alive -- 7%. g003 ended turn 125
    with seven Troll Kings (325 earth gems) and a standing count that had climbed almost
    every turn since turn 78 with no attrition at all.
    """
    from dominions.agent.combat_package_pipeline import ready_commanders, support_commanders
    combatants = ready_commanders(obs)
    features = getattr(ctx, "features", None) or {}
    gamedata_db, led_squads = features.get("gamedata_db"), features.get("led_squads")
    if gamedata_db is not None and led_squads is not None:
        # Same legacy tolerance `candidate` above already carries: a context without a
        # declared rules database or observed squad ownership answers nothing here.
        combatants = combatants | support_commanders(
            obs, led_squads, gamedata_db=str(gamedata_db),
            effective_leadership=features.get("effective_leadership"))
    ordinary = [c for c in commanders if c not in caster_ids or c in combatants]
    if not ordinary:
        return list(commanders)
    plan = candidate(obs, ctx, source, commanders, destination)
    if not plan or plan.get('status') != 'planned':
        return ordinary
    used = plan.get('capacity_used', {})
    needed = {c for c in commanders if c in caster_ids
              and any(used.get(c, {}).get(kind, 0) > 0 for kind in ('magic', 'undead'))}
    selected = [c for c in commanders if c in ordinary or c in needed]
    # Existing squads bias assignment toward their current mage. Check actual
    # reassignability before treating that preference as a leadership necessity.
    db = Path(ctx.features["gamedata_db"])
    st = db.stat()
    rules = _rules(str(db), st.st_mtime_ns, st.st_size)
    special = {u["instance_id"] for u in obs.units
               if any(_number(rules.get(u.get("type_id"), {}).get(k))
                      for k in ("magicbeing", "undead", "demon", "almostundead"))}
    required = set(plan.get("assignments", {})) & special
    for cid in sorted(needed, reverse=True):
        trial_ids = [c for c in selected if c != cid]
        trial = candidate(obs, ctx, source, trial_ids, destination)
        if trial and trial.get("status") == "planned" and required <= set(trial.get("assignments", {})):
            selected = trial_ids
    return selected
