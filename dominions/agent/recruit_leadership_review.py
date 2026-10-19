"""Final accepted-order gate; fresh evidence must be provided by recruitment planner.

Missing local leadership is NOT a refusal here. The manual (p.43) puts every newly
recruited unit in the province's unassigned garrison row, where it waits until a
commander arrives; p.42-43 lists the real recruitment restrictions (gold, resources,
recruitment points, holy points, per-unit limits) and local leadership is not one of
them. A fortless province's garrison fights as one large squad at the centre of the
battlefield, and a fortress garrison is inside the walls and becomes besieged, so an
unled recruit is a legal, defended, collectable body -- not a wasted purchase. The
leadership shortfall is still computed and published as `recruitment_unled` so the
collector and commander purchases can repair it.
"""

from dataclasses import asdict

from dominions.agent.recruit_leadership_context import current_inputs
from dominions.agent.recruit_leadership_gate import MALFORMED_ORDER, authorize_orders


def review(obs, ctx, applied):
    from dominions.agent.commander_completion import unrest_blocked_provinces

    blocked_sites = unrest_blocked_provinces(obs)
    capital = (obs.nation_state or {}).get("capital_id")
    unrest_orders = [
        o
        for o in applied
        if o.method == "recruit" and o.args.get("province_id", capital) in blocked_sites
    ]
    if unrest_orders:
        ids = {id(o) for o in unrest_orders}
        return [
            (o, "current province unrest prevents recruitment") for o in unrest_orders
        ] + review(obs, ctx, [o for o in applied if id(o) not in ids])
    evidence = ctx.features.get("recruitment_leadership") or {}
    commander_types = set(ctx.features.get("commander_types") or ())
    troops = [
        o for o in applied if o.method == "recruit" and o.args.get("unit_id") not in commander_types
    ]
    if not troops:
        return []
    if evidence.get("turn") != obs.turn:
        # Unverified leadership no longer refuses troops: unled recruits are legal
        # garrison units (manual p.43). Record the unknown for the trace instead.
        ctx.features["recruitment_unled"] = {
            "turn": obs.turn,
            "orders": {},
            "basis": "current leadership and recruitment queue obligations unverified",
        }
        return []
    orders = [asdict(o) for o in applied]
    from dominions.agent.commander_completion import accepted_leaders

    point_evidence = ctx.features.get("commander_recruitment_points") or {}
    ready = accepted_leaders(obs, applied, commander_types, point_evidence)
    for leader in (
        () if point_evidence.get("turn") == obs.turn else evidence.get("ready_leaders", [])
    ):
        matches = [
            o for o in applied if o.method == "recruit" and o.args == leader.get("order_args")
        ]
        if (
            len(matches) == 1
            and matches[0].args.get("unit_id") in commander_types
            and matches[0].args.get("quantity", 1) == 1
        ):
            ready.append({**leader, "accepted": True})
    leaders, existing = current_inputs(
        obs,
        orders,
        capacities=evidence.get("capacities", {}),
        requirements_by_type=evidence.get("requirements_by_type", {}),
        ready_leaders=ready,
        led_squads=ctx.features.get("led_squads"),
    )
    for pid, obligations in evidence.get("queued_troops", {}).items():
        existing.setdefault(int(pid), []).extend(obligations)
    rejected = authorize_orders(
        orders,
        capital=(obs.nation_state or {}).get("capital_id"),
        completion_turn=obs.turn + 1,
        leaders=leaders,
        existing_by_province=existing,
        requirements_by_type=evidence.get("requirements_by_type", {}),
        commander_types=commander_types,
    )
    ctx.features["recruitment_unled"] = {
        "turn": obs.turn,
        "orders": {
            i: reason for i, reason in rejected.items() if reason != MALFORMED_ORDER
        },
        "basis": "recruits beyond local leadership wait in the province garrison (manual p.43)",
    }
    return [(applied[i], reason) for i, reason in rejected.items() if reason == MALFORMED_ORDER]
