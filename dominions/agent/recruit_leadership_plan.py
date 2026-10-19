"""Fit proposed troop quantities to current compatible leadership before submission."""

from dataclasses import replace

from dominions.agent.recruit_leadership_review import review


def fit(obs, ctx, orders, prior=()):
    commanders = set(ctx.features.get("commander_types") or ())
    troops = [
        o for o in orders if o.method == "recruit" and o.args.get("unit_id") not in commanders
    ]
    accepted = [o for o in orders if o not in troops]
    changes = []
    # Preserve the policy's composition order; this is a feasibility allocator,
    # not a new learned troop-ranking policy.
    for order in troops:
        quantity = order.args.get("quantity", 1)
        if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity < 1:
            changes.append({"args": order.args, "kept": 0, "reason": "invalid quantity"})
            continue
        lo, hi = 0, quantity
        rejection_reason = None
        failed_trial_quantity = None
        while lo < hi:
            n = (lo + hi + 1) // 2
            trial = replace(order, args={**order.args, "quantity": n})
            refusals = review(obs, ctx, [*prior, *accepted, trial])
            reason = next((why for o, why in refusals if o is trial), None)
            if reason is not None:
                rejection_reason = reason
                failed_trial_quantity = n
                hi = n - 1
            else:
                lo = n
        if lo:
            value = order.valuation
            if value is not None and lo != quantity:
                value = replace(
                    value,
                    value=value.value * lo / quantity,
                    raw=value.raw * lo / quantity,
                    basis=value.basis + f"; leadership limited quantity {quantity} to {lo}",
                    win=None,
                    win_basis="quantity changed; no retained win estimate",
                )
            accepted.append(replace(order, args={**order.args, "quantity": lo}, valuation=value))
        if lo != quantity:
            changes.append(
                {"args": order.args, "kept": lo, "reason": rejection_reason,
                 "rejected_quantity": quantity - lo,
                 "failed_trial_quantity": failed_trial_quantity}
            )
    return accepted, changes


def finalize(obs, ctx, choices, select_leader):
    """Refit selected economy after all current movement commitments are known.

    Released troop spending may buy a compatible replacement leader through the
    existing completion-qualified recovery policy. Final execution still reviews
    actual accepted orders; a proposal never proves recruitment succeeded.
    """
    from dominions.agent.prospective_leaders import recover
    from dominions.agent.types import Lane, Reason

    economy = ctx.lane_results.get(Lane.ECONOMY)
    if economy is None:
        return
    choices = choices or {}
    selected = choices.get(Lane.ECONOMY, 0)
    prior = [order for lane, result in ctx.lane_results.items() if lane != Lane.ECONOMY
             for order in result.chosen_orders(choices.get(lane, 0))]
    fitted, changes = fit(obs, ctx, economy.chosen_orders(selected), prior)
    recovered = []
    if changes:
        fitted, recovered = recover(obs, ctx, fitted, changes, prior, select_leader)
        # Clear the selected proposal too: empty explicit orders otherwise fall
        # back to the original proposal and resurrect rejected purchases.
        economy.orders = fitted
        economy.plan = 'recruitment refitted against selected current missions'
        if economy.proposal and 0 <= selected < len(economy.proposal.alternatives):
            alt = economy.proposal.alternatives[selected]
            alt.orders = fitted
            alt.plan = economy.plan
            alt.value = None
            alt.score = None
            alt.features['final_leadership_changes'] = changes
            alt.features['final_prospective_leaders'] = recovered
            alt.trace.append(Reason('final leadership fit', changes, economy.plan))
    ctx.features['final_recruitment_fit'] = {
        'turn': obs.turn, 'changes': changes, 'prospective_leaders': recovered,
        'basis': 'selected current missions; execution acceptance rechecked before hosting',
    }
