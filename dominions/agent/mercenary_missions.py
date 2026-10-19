"""Current mercenary arrival/attack candidates for investment assessment."""

from dominions.agent.battle_environment import attach
from dominions.agent.mercenary_observations import expiring_offers
from dominions.agent.movement import habitat_refusal, refusal, water_entry_refusal


def _bid_policy():
    from pathlib import Path

    from omegaconf import OmegaConf

    path = Path(__file__).resolve().parents[1] / "configs/mercenary_bid_policy.yaml"
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def _selected_bid(obs, ctx, listed_price, utility, floor_value):
    """Select a bounded surplus-sharing bid; no auction probability is inferred."""
    import math

    policy = _bid_policy()
    if not isinstance(utility, (int, float)) or not math.isfinite(utility) or utility <= 0:
        return None
    state = getattr(obs, "nation_state", None) or {}
    gold = state.get("gold")
    budget = (getattr(ctx, "features", {}) or {}).get("budget")
    grant = budget.granted("economy", "mercenary mission") if budget is not None else None
    caps = [
        float(x)
        for x in (grant, gold)
        if isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
    ]
    # The allocator already protects explicit commitments. Do not impose a
    # second, unnamed income reserve on the awarded mercenary funds.
    affordable = min(caps) if caps else None
    if affordable is not None and affordable < listed_price:
        return None
    available = affordable if affordable is not None else float(listed_price)
    funds_fraction = (
        min(1.0, max(0.0, available / max(1.0, float(policy["funds_scale_gold"]))))
        if affordable is not None
        else 0.0
    )
    route = ((getattr(ctx, "features", {}) or {}).get("trajectory") or {}).get("route")
    early = float(policy["early_expansion_weight"]) if route == "expand" else 1.0
    multiplier = 1.0 + (float(policy["max_bid_multiplier"]) - 1.0) * funds_fraction * early
    multiplier = min(float(policy["max_bid_multiplier"]), multiplier)
    # ``floor_value`` is the target's minimum strategic valuation, already used by
    # the caller to form capture utility.  It is not a second net-return charge.
    selected = min(float(listed_price) * multiplier, utility - 1e-9)
    if affordable is not None:
        selected = min(selected, affordable)
    selected = int(selected)
    if selected < listed_price or utility - selected <= 0:
        return None
    return {
        "amount": selected,
        "listed_price": int(listed_price),
        "premium": selected - int(listed_price),
        "affordable_cap": affordable,
        "funds_fraction": funds_fraction,
        "bid_multiplier": multiplier,
        "early_expansion_weight": early,
        "policy_basis": "bounded surplus share; no auction win probability inferred",
    }


def _valid_forecast(model, army, obs, target, owner, belief):
    """Return a current forecast or ``(None, reason)`` without inventing one."""
    import math

    if model is None or not army:
        return None, "current combat estimate unavailable"
    try:
        if owner == 0 and belief is not None:
            from dominions.agent.contested_target import assess as contested

            if contested(obs, target)["visible_competing_force"]:
                return None, "independent-only model does not cover visible competing arrivals"
            environment = attach(belief, obs, target)
            forecast = model.gnn_estimate(army, obs.turn, environment)
            if forecast is None:
                # `gnn_estimate` is the EXPERIMENTAL entry point and returns None
                # whenever no GNN checkpoint is configured -- which is every
                # production run, because nothing passes `experimental_gnn_config`.
                # Calling it alone made every independent-province mercenary
                # mission unassessable, so no company was ever bid on while our
                # neighbours were still independents: measured on `v12-round8`
                # (dominions_ulm_ma.191), zero bids in turns 1-20 of all four
                # games with 1,000-6,000 gold banked and 200-300 gold companies
                # standing biddable from turn 1; the first bids appeared only
                # after a rival NATION became the target and the separate
                # `national_assessment` path took over (turns 21, 26 and 31),
                # and the one game that never fought a nation never bid at all.
                # Use the same calibrated independent model the military lane
                # attacks with; a refusal is still a refusal, never a guess.
                p_win = model.p_win_indep(army, obs.turn, environment)
                if p_win is None:
                    return None, model.independent_refusal(army, obs.turn, environment)
                soldier_losses, loss_gold, stack_gold = model.expected_loss(
                    army, obs.turn, environment
                )
                if soldier_losses is None or loss_gold is None:
                    return None, "independent loss model returned no current estimate"
                forecast = (p_win, soldier_losses, loss_gold, stack_gold)
        elif owner not in (None, 0, obs.nation_id):
            national = getattr(model, "national_assessment", None)
            if not callable(national):
                return None, "national assessment unavailable"
            forecast, reason = national(army, obs, target)
            if forecast is None:
                return None, reason or "national assessment unavailable"
        else:
            return None, "target owner is not forecastable"
        if (
            forecast is None
            or len(forecast) != 4
            or any(
                not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in forecast
            )
            or forecast[0] > 1
        ):
            return None, "invalid combat forecast"
        return tuple(forecast), None
    except (ValueError, KeyError, TypeError) as exc:
        return None, str(exc)


def _own_deployable_forecast(obs, ctx, mission, model, belief, owner, *, excluded_unit_ids=()):
    """Price the observed own army through deployment planning, if supported."""
    from copy import deepcopy

    from dominions.agent.deployment_planning import price_candidate

    source = mission.get("arrival_province")
    target = mission.get("target")
    excluded = set(excluded_unit_ids)
    planning_obs = deepcopy(obs)
    planning_obs.units = [u for u in obs.units if u.get("instance_id") not in excluded]
    units = [
        u
        for u in planning_obs.units
        if u.get("nation") == obs.nation_id
        and u.get("province") == source
        and u.get("is_commander") is True
        and 0 < u.get("current_hp", 0) < 2000
    ]
    commanders = [u["instance_id"] for u in units]
    if not commanders:
        return None, "own deployable commander unavailable"
    option = dict(from_province=source, to_province=target, owner_est=owner)
    try:
        row, plan = price_candidate(
            planning_obs, ctx, ctx.features.get("beliefs"), option, commanders
        )
    except (ValueError, KeyError, OSError) as exc:
        return None, f"own deployment planning unavailable: {exc}"
    if row is None or plan is None or plan.get("status") != "planned":
        return None, (plan or {}).get("pricing_status", "own deployment planning unavailable")
    army_ids = list(plan.get("priced_unit_ids") or ())
    if (
        any(i is None for i in army_ids)
        or len(set(army_ids)) != len(army_ids)
        or any(i in set(excluded_unit_ids) for i in army_ids)
    ):
        return None, "own deployment plan has invalid or excluded unit identity"
    from dominions.agent.candidate_combat_setup import resolve
    from dominions.agent.deployment_planning import transfer_orders

    try:
        plan_for_setup = deepcopy(plan)
        led = {int(cid): squads for cid, squads in (ctx.features.get("led_squads") or {}).items()}
        assembly = (
            transfer_orders(
                planning_obs,
                plan_for_setup,
                led,
                ctx.features.get("guard_squads"),
                protected_ids=ctx.features.get("protected_unit_ids") or (),
            )
            if plan_for_setup["transfers"] or plan_for_setup["release_to_garrison_ids"]
            else []
        )
        source_units = [
            u
            for u in planning_obs.units
            if u.get("province") == source or u.get("instance_id") in set(army_ids)
        ]
        resolved = resolve(
            source_units,
            assembly,
            turn=planning_obs.turn,
            led_squads=led,
            native_setup=ctx.features.get("native_combat_setup"),
        )
        army = [u for u in resolved if u.get("instance_id") in set(army_ids)]
    except (ValueError, KeyError) as exc:
        return None, f"own deployment combat setup unavailable: {exc}"
    forecast, reason = _valid_forecast(model, army, obs, target, owner, belief)
    if forecast is None:
        return None, reason
    return {
        "forecast": forecast,
        "army": army,
        "army_ids": sorted(army_ids),
        "plan": plan,
        "row": row,
    }, None


def _combined_assessment(obs, ctx, mission, model, belief, owner, standalone):
    """Compare own deployable force against own force plus the future company."""
    merc = mission.get("roster", {}).get("combatants") or []
    merc_ids = [u.get("instance_id") for u in merc]
    if any(i is None for i in merc_ids) or len(set(merc_ids)) != len(merc_ids):
        return None, "linked company has missing or duplicate unit identity"
    baseline, reason = _own_deployable_forecast(
        obs, ctx, mission, model, belief, owner, excluded_unit_ids=merc_ids
    )
    if baseline is None:
        return None, reason
    # The baseline was explicitly priced without the expiring company. Re-add
    # every validated company record for the future acquisition counterfactual.
    company = list(merc)
    combined_army = baseline["army"] + company
    combined, reason = _valid_forecast(model, combined_army, obs, mission["target"], owner, belief)
    if combined is None:
        return None, reason
    return {
        "status": "conditional",
        "baseline": {
            "p_win": baseline["forecast"][0],
            "soldier_losses": baseline["forecast"][1],
            "replacement_loss_gold": baseline["forecast"][2],
            "replacement_stack_gold": baseline["forecast"][3],
            "army_ids": baseline["army_ids"],
            "deployment_plan": baseline["plan"],
        },
        "combined": {
            "p_win": combined[0],
            "soldier_losses": combined[1],
            "replacement_loss_gold": combined[2],
            "replacement_stack_gold": combined[3],
            "own_army_ids": baseline["army_ids"],
            "company_count": len(company),
            "combined_unit_ids": [u.get("instance_id") for u in combined_army],
            "deployment": {
                "arrival_province": mission.get("arrival_province"),
                "target": mission.get("target"),
                "own_unit_ids": list(baseline["army_ids"]),
                "mercenary_unit_ids": [u.get("instance_id") for u in company],
                "group_unit_ids": [u.get("instance_id") for u in combined_army],
            },
        },
        "p_win": combined[0],
        "soldier_losses": combined[1],
        "replacement_loss_gold": combined[2],
        "replacement_stack_gold": combined[3],
        "scope": "conditional on acquisition; own deployment plan plus future company; recheck before moving",
        "inventory_coverage": "own assignment planned; linked company records deduplicated by instance id",
        "acquisition_turns": 1,
        "standalone": standalone,
    }, None


def candidates(obs, ctx):
    trajectory = ctx.features.get("trajectory") or {}
    if trajectory.get("turn") != obs.turn:
        return []
    goals = set(trajectory.get("goal_provinces", trajectory.get("goals")) or ())
    provinces = {p["province_id"]: p for p in obs.provinces}
    result = []
    for offer in expiring_offers(obs):
        roster = offer.get("roster") or {}
        if roster.get("status") != "linked":
            continue
        types = {roster.get("commander_type")}
        types.update(int(t) for t, count in roster.get("troops_by_type", {}).items() if count > 0)
        types.update(int(t) for t, count in roster.get("mounts_by_type", {}).items() if count > 0)
        if None in types:
            continue
        units = [{"type_id": t} for t in sorted(types)]
        for pid, province in provinces.items():
            if province.get("owner") != obs.nation_id or province.get("under_siege"):
                continue
            traits = ctx.features.get("movement_traits") or {}
            if habitat_refusal(
                units, province.get("terrain"), traits.get("aquatic", set())
            ) or water_entry_refusal(units, province.get("terrain"), traits.get("water", set())):
                continue
            for target in sorted(set(province.get("neighbours") or ()) & goals):
                enemy = provinces.get(target)
                if not enemy or enemy.get("owner") == obs.nation_id:
                    continue
                if refusal(units, province, enemy, ctx.features.get("movement_traits") or {}):
                    continue
                result.append(
                    {
                        "turn": obs.turn,
                        "slot": offer["slot"],
                        "arrival_province": pid,
                        "target": target,
                        "travel_hops": 1,
                        "listed_price": offer["listed_price"],
                        "roster": roster,
                        "rendezvous_province": pid,
                        "placement_basis": "nearest observed legal owned staging province adjacent to selected target",
                        "status": "requires_combat_and_investment_assessment",
                    }
                )
    return result


def assess(obs, ctx, missions):
    """Conditional combat forecasts, never an acquisition or movement approval."""
    from copy import deepcopy

    store = ctx.features.get("beliefs")
    model = getattr(store, "_attack_odds_model", None)
    beliefs = (
        {b["province"]: b for b in store.read("belief_indep", turn=obs.turn) if not b.get("stale")}
        if store is not None
        else {}
    )
    owners = {p["province_id"]: p.get("owner") for p in obs.provinces}
    result = deepcopy(missions)
    for mission in result:
        mission["assessment"] = {
            "status": "unknown",
            "reason": "current combat estimate unavailable",
        }
        belief = beliefs.get(mission["target"])
        company = mission["roster"].get("combatants") or []
        if mission.get("turn") != obs.turn or model is None or not company:
            continue
        owner = owners.get(mission["target"])
        standalone, reason = _valid_forecast(model, company, obs, mission["target"], owner, belief)
        if standalone is None:
            mission["assessment"]["reason"] = reason
            continue
        standalone_detail = {
            "status": "conditional",
            "p_win": standalone[0],
            "soldier_losses": standalone[1],
            "replacement_loss_gold": standalone[2],
            "replacement_stack_gold": standalone[3],
            "scope": "company alone, conditional on acquisition; retained as comparison only",
        }
        combined, reason = _combined_assessment(
            obs, ctx, mission, model, belief, owner, standalone_detail
        )
        if combined is not None:
            mission["assessment"] = combined
            continue
        # A company-only attack is a deliberate emergency fallback.  Without
        # an own-force rendezvous, require a strong current forecast; otherwise
        # this path can silently turn a failed combined deployment into a weak
        # standalone bid.  The failed combined assessment is retained as the
        # explicit reason that no compatible rendezvous was available.
        if standalone[0] < 0.80:
            mission["assessment"] = {
                "status": "unknown",
                "reason": "standalone company forecast below 0.80 and no compatible own-force rendezvous",
                "standalone_p_win": standalone[0],
                "baseline_status": "unknown",
                "baseline_reason": reason,
            }
            continue
        mission["assessment"] = {
            **standalone_detail,
            "valuation_mode": "standalone_fallback",
            "baseline_status": "unknown",
            "baseline_reason": reason,
            "standalone_fallback_justification": "p_win >= 0.80; compatible own-force rendezvous unavailable",
            "acquisition_turns": 1,
        }
    return result


def investment_options(obs, ctx, missions, *, floor_value: float = 200.0) -> list[dict]:
    """Rank current mercenary offers by conditional net territorial value.

    The result is an investment input for the economy lane, not an acquisition
    promise: the combat forecast is conditional on winning the auction.  The
    listed bid is charged once and ``replacement_loss_gold`` is the forecast
    rental attrition penalty (replacement-value proxy); ``replacement_stack_gold`` is deliberately excluded
    because the company is not our permanent army capital.
    """
    import math

    from dominions.agent import value as V
    from dominions.agent.lanes.military import at_war_with

    provinces = {p["province_id"]: p for p in obs.provinces}
    store = ctx.features.get("beliefs")
    beliefs = (
        {r["province"]: r for r in store.read("belief_province_value", turn=obs.turn)}
        if store is not None
        else {}
    )
    result = []
    for mission in missions or ():
        if mission.get("turn") != obs.turn:
            continue
        assessment = mission.get("assessment") or {}
        if assessment.get("status") != "conditional":
            continue
        slot = mission.get("slot")
        amount = mission.get("listed_price")
        target = mission.get("target")
        if (
            type(slot) is not int
            or not 0 <= slot < 10
            or type(amount) is not int
            or not 0 < amount <= 65535
            or target not in provinces
        ):
            continue
        owner = provinces[target].get("owner")
        if owner not in (0, 4, obs.nation_id) and not at_war_with(store, ctx, owner, obs.nation_id):
            continue
        if owner == obs.nation_id:
            continue
        combined = assessment.get("combined")
        baseline = assessment.get("baseline")
        p_win = (combined or {}).get("p_win", assessment.get("p_win"))
        rental_loss = (combined or {}).get(
            "replacement_loss_gold", assessment.get("replacement_loss_gold")
        )
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in (p_win, rental_loss)):
            continue
        if not (0.0 <= float(p_win) <= 1.0 and float(rental_loss) >= 0.0):
            continue
        row = beliefs.get(target)
        target_value = (
            float(floor_value) + max(0.0, float(row.get("value_gold") or 0.0))
            if row
            else float(floor_value)
        )
        if not math.isfinite(target_value):
            continue
        if combined is not None and baseline is not None:
            baseline_p = float(baseline["p_win"])
            baseline_loss = float(baseline["replacement_loss_gold"])
            if (
                not math.isfinite(baseline_p)
                or not 0.0 <= baseline_p <= 1.0
                or not math.isfinite(baseline_loss)
                or baseline_loss < 0.0
            ):
                continue
            capture = (float(p_win) - baseline_p) * target_value
            # A negative delta is a real saving from the stronger combined
            # force and therefore increases the investment value.
            loss_for_row = float(rental_loss) - baseline_loss
            valuation_mode = "incremental_combined_force"
        else:
            capture = float(p_win) * target_value
            loss_for_row = float(rental_loss)
            valuation_mode = "standalone_fallback"
        utility = capture - loss_for_row
        bid = _selected_bid(obs, ctx, amount, utility, floor_value)
        if bid is None:
            continue
        selected_amount = bid["amount"]
        net = utility - selected_amount
        if net <= 0.0:
            continue
        turns = max(1, int(assessment.get("acquisition_turns") or 1)) + max(
            0, int(mission.get("travel_hops") or 0)
        )
        basis = (
            f"mercenary slot {slot} conditional on auction success: incremental "
            f"combined-force capture value {capture:.0f} minus incremental loss "
            f"{loss_for_row:.0f} and {selected_amount:.0f} bid "
            f"({amount:.0f} listed + {bid['premium']:.0f} premium); acquisition horizon {turns}"
            if combined is not None and baseline is not None
            else f"mercenary slot {slot} conditional on auction success: {p_win:.2f} x "
            f"target province {target_value:.0f} gold minus {rental_loss:.0f} "
            f"rental attrition penalty (replacement-value proxy) and {selected_amount:.0f} bid"
        )
        valuation = V.value(ctx, net, "land", basis, turns=turns, changes={})
        result.append(
            {
                **mission,
                "amount": selected_amount,
                "cost_gold": float(selected_amount),
                "listed_price": int(amount),
                "selected_bid": bid,
                "target_value_gold": target_value,
                "expected_capture_value": capture,
                "expected_loss_gold": loss_for_row,
                "value": net,
                "net_value": net,
                "valuation_raw": net,
                "valuation_kind": "land",
                "valuation_turns": turns,
                "valuation_changes": {},
                "valuation": valuation,
                "basis": basis,
                "loss_basis": "conditional mercenary rental attrition penalty (replacement-value proxy); replacement stack capital excluded",
                "acquisition": "conditional_on_auction_success",
                "valuation_mode": valuation_mode,
                "acquisition_turns": max(1, int(assessment.get("acquisition_turns") or 1)),
                "deployment": (
                    (combined or {}).get("deployment") if combined is not None else None
                ),
            }
        )
    # A compatible combined deployment is preferred over a company-only
    # emergency fallback.  Net value still orders alternatives within a mode.
    result.sort(
        key=lambda row: (
            row["valuation_mode"] == "standalone_fallback",
            -row["net_value"],
            row["slot"],
            row["target"],
        )
    )
    return result
