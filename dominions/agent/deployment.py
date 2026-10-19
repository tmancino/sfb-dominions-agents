"""Price accepted attack deployments using only player observations and beliefs."""

import math
from collections import defaultdict

from dominions.agent.battle_environment import attach
from dominions.agent.value import province_value


def assess(obs, ctx, applied):
    store = ctx.features.get("beliefs")
    tracker = getattr(store, "_attack_odds_model", None)
    own = {u["instance_id"]: u for u in obs.units if u.get("nation") == obs.nation_id}
    led = {int(c): squads for c, squads in (ctx.features.get("led_squads") or {}).items()}
    from dominions.agent.candidate_combat_setup import resolve

    setup_error = None
    try:
        own = {u['instance_id']: u for u in resolve(
            own.values(), applied, turn=obs.turn, led_squads=led,
            native_setup=ctx.features.get("native_combat_setup"))}
    except (ValueError, KeyError) as exc:
        setup_error = f'accepted tactical setup unresolved: {exc}'
    assignments = {}
    for commander, squads in (ctx.features.get("led_squads") or {}).items():
        for iid, u in own.items():
            if u.get("squad_id") is not None and u["squad_id"] in squads:
                assignments[iid] = int(commander)
    for order in applied:
        if order.method == "muster":
            for iid in order.args["unit_ids"]:
                assignments[iid] = order.commander_iid
        elif order.method == "release_troops":
            for iid in order.args["unit_ids"]:
                assignments.pop(iid, None)
    groups = defaultdict(set)
    for order in applied:
        if order.method == "move" and order.commander_iid in own:
            groups[(own[order.commander_iid]["province"], order.args["destination"])].add(
                order.commander_iid
            )
    read = store.read if store is not None else lambda *a, **k: []
    beliefs = {
        r["province"]: r
        for r in read("belief_indep", turn=obs.turn)
        if not r.get("stale") and r.get("turn", obs.turn) == obs.turn
    }
    options = {
        (r["from_province"], r["to_province"]): r
        for r in read("belief_attack_option", turn=obs.turn)
        if r.get("turn", obs.turn) == obs.turn
    }
    owners = {p["province_id"]: p.get("owner") for p in getattr(obs, "provinces", [])}
    target_sources = defaultdict(set)
    for source, target in groups:
        target_sources[target].add(source)
    rows = []
    for (source, target), commanders in sorted(groups.items()):
        if owners.get(target) == obs.nation_id:
            continue  # current owned destinations are reinforcement, not an attack
        option = options.get((source, target))
        unavailable = setup_error or (
            "current attack model unavailable"
            if tracker is None
            else "current attack option unavailable"
            if not option
            else None
        )
        if unavailable:
            rows.append(
                dict(
                    source=source,
                    target=target,
                    commanders=sorted(commanders),
                    p_win=None,
                    status="unpriced",
                    basis=unavailable,
                    turn=obs.turn,
                )
            )
            continue
        if target in owners and owners[target] != option.get("owner_est"):
            rows.append(
                dict(
                    source=source,
                    target=target,
                    commanders=sorted(commanders),
                    p_win=None,
                    status="unpriced",
                    basis="current ownership differs from priced target",
                    turn=obs.turn,
                )
            )
            continue
        national = option.get("owner_est") != 0
        if not national and target not in beliefs:
            rows.append(
                dict(
                    source=source,
                    target=target,
                    commanders=sorted(commanders),
                    p_win=None,
                    status="unpriced",
                    basis="current non-stale defender belief unavailable",
                    turn=obs.turn,
                )
            )
            continue
        belief = beliefs.get(target, {})
        if len(target_sources[target]) > 1:
            rows.append(
                dict(
                    source=source,
                    target=target,
                    commanders=sorted(commanders),
                    p_win=None,
                    status="unpriced",
                    basis="multiple source armies; isolated source probability is not a combined forecast",
                )
            )
            continue
        if not commanders.issubset(led):
            rows.append(
                dict(
                    source=source,
                    target=target,
                    commanders=sorted(commanders),
                    p_win=None,
                    status="unpriced",
                    basis="commander squad assignments unavailable",
                )
            )
            continue
        army = [
            u
            for iid, u in own.items()
            if u["province"] == source
            and (
                iid in commanders
                or (not u.get("is_commander") and assignments.get(iid) in commanders)
            )
        ]
        from dominions.agent.force_members import with_ridden_mounts

        army = with_ridden_mounts(army, list(own.values()))
        from dominions.agent.movement import refusal

        provinces = {p["province_id"]: p for p in getattr(obs, "provinces", [])}
        source_obs, target_obs = provinces.get(source), provinces.get(target)
        movement_reason = (
            "current source or target observation unavailable"
            if source_obs is None or target_obs is None
            else refusal(army, source_obs, target_obs, ctx.features.get("movement_traits") or {})
        )
        if movement_reason:
            rows.append(
                dict(
                    source=source,
                    target=target,
                    commanders=sorted(commanders),
                    p_win=None,
                    status="unpriced",
                    basis="movement: " + movement_reason,
                    turn=obs.turn,
                )
            )
            continue
        if national:
            estimate = (
                tracker.national_estimate(army, obs, target)
                if (getattr(tracker, "national", None) is not None or getattr(tracker, "gnn_fallback", None) is not None)
                else None
            )
            if estimate is None:
                rows.append(
                    dict(
                        source=source,
                        target=target,
                        commanders=sorted(commanders),
                        p_win=None,
                        status="unpriced",
                        basis="national deployment estimate unavailable",
                    )
                )
                continue
            probability, lt, lg, sg = estimate
        else:
            belief = attach(belief, obs, target)
            probability = tracker.p_win_indep(army, obs.turn, belief)
            lt, lg, sg = tracker.expected_loss(army, obs.turn, belief)
        valid = all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in (probability, lt, lg, sg)
        )
        if not valid or not (0 <= probability <= 1 and lt >= 0 and lg >= 0 and sg >= 0):
            rows.append(
                dict(
                    source=source,
                    target=target,
                    commanders=sorted(commanders),
                    p_win=None,
                    status="unpriced",
                    basis="invalid model probability or loss estimate",
                )
            )
            continue
        rows.append(
            dict(
                source=source,
                target=target,
                unit_ids=sorted(u["instance_id"] for u in army),
                commanders=sorted(commanders),
                troops=sum(not u.get("is_commander") for u in army),
                soldiers=sum(not u.get("is_commander") and not u.get("is_mount") for u in army),
                status="priced",
                p_win=probability,
                original_p_win=option.get("p_win"),
                expected_loss_troops=lt,
                expected_loss_gold=lg,
                force_gold=sg,
                target_value=province_value(
                    store, obs.turn, target),
                prior_n=belief.get("prior_n"),
                ratio=(
                    sum(not u.get("is_commander") and not u.get("is_mount") for u in army)
                    / belief["est_total"]
                    if belief.get("est_total", 0) > 0
                    else None
                ),
                basis="accepted moves and musters; player belief; not observed battle outcome",
                model=(
                    "EXPERIMENTAL national combat v1; uncalibrated"
                    if national
                    else "experimental_gnn_ensemble"
                    if getattr(tracker, "gnn_fallback", None) is not None
                    else getattr(tracker, "model_name", None)
                ),
            )
        )
    return rows


def refusals(rows, applied, policy):
    """Apply the configured expansion risk limits to the accepted force."""
    rejected = []
    for row in rows:
        reason = None
        if row["status"] != "priced":
            reason = row["basis"]
        elif (
            row.get("owner_est") == 0
            and
            row.get("prior_n") == 0
            and row.get("ratio") is not None
            and row["ratio"] < min(getattr(policy, "min_ratio", 0.5), 0.5)
        ):
            reason = "deployed force severely outnumbered under unsupported garrison prior"
        elif (not getattr(policy, "conquest_priority", lambda _: False)(row)
              and row["p_win"] < policy.threshold):
            reason = "deployed force win probability below threshold"
        elif not getattr(policy, "conquest_priority", lambda _: False)(row):
            reason = policy.preservation_refusal(
                {"exp_loss_troops": row["expected_loss_troops"], "stack_n": row["troops"],
                 "stack_soldiers": row.get("soldiers", row["troops"]),
                 "p_win": row["p_win"], "exp_loss_gold": row.get("expected_loss_gold"),
                 "stack_gold": row.get("force_gold")},
                target_value=row.get("target_value"),
            )
        row.pop("refusal", None)
        row["decision"] = "reject" if reason else "accept"
        if reason:
            row["refusal"] = reason
            rejected.extend(
                (order, "deployment: " + reason)
                for order in applied
                if order.method == "move"
                and order.commander_iid in row["commanders"]
                and order.args["destination"] == row["target"]
            )
    return rejected
