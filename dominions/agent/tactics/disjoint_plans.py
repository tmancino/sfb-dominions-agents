"""Compose military alternatives whose commanders and troops are disjoint."""

from copy import deepcopy

from dominions.agent.types import Alternative


def _inventory(obs):
    units = [u for u in getattr(obs, "units", ())
             if u.get("nation") == getattr(obs, "nation_id", None)]
    by_id = {u.get("instance_id"): u for u in units
             if u.get("instance_id") is not None}
    locations = {iid: unit.get("province") for iid, unit in by_id.items()
                 if unit.get("is_commander") is True}
    return by_id, locations


def _footprint(alternative, by_id, locations):
    commanders = {order.commander_iid for order in alternative.orders
                  if order.commander_iid is not None}
    if not commanders <= set(locations):
        return None
    sources = {locations[iid] for iid in commanders}
    if None in sources:
        return None
    troops = set(alternative.features.get("departing_unit_ids") or ())
    deployment = alternative.features.get("deployment_plan") or {}
    troops.update(deployment.get("priced_unit_ids") or ())
    troops.update(alternative.features.get("priced_unit_ids") or ())
    coupled = set(alternative.features.get("coupled_commander_ids") or ())
    if not coupled <= commanders:
        return None
    for order in alternative.orders:
        troops.update(order.args.get("unit_ids") or ())
    troops.update(coupled)
    if not troops <= set(by_id):
        return None
    return commanders, sources, troops, coupled


def with_disjoint_staging(obs, staging, attacks):
    """Prepend compatible attack-plus-staging alternatives to the originals.

    Inputs are never mutated. Unknown commanders, locations, or troop ids fail
    closed; musters and recorded ``departing_unit_ids`` count as troop claims.
    """
    if staging is None:
        return list(attacks)
    attacks = list(attacks)
    by_id, locations = _inventory(obs)
    stage_fp = _footprint(staging, by_id, locations)
    if stage_fp is None:
        return attacks + [staging]
    stage_cmds, stage_sources, stage_troops, stage_coupled = stage_fp
    combined = []
    for attack in attacks:
        attack_fp = _footprint(attack, by_id, locations)
        if attack_fp is None:
            continue
        attack_cmds, attack_sources, attack_troops, attack_coupled = attack_fp
        if (stage_cmds & attack_cmds or stage_sources & attack_sources
                or stage_troops & attack_troops):
            continue
        features = deepcopy(attack.features)
        features.update({
            "staging": deepcopy(staging.features),
            "staging_commanders": sorted(stage_cmds),
            "residual_priority": float(staging.features.get("residual_priority", 0.0) or 0.0),
            "coupled_commander_ids": sorted(stage_coupled | attack_coupled),
        })
        combined.append(Alternative(
            orders=deepcopy(staging.orders) + deepcopy(attack.orders),
            plan=f"{staging.plan}; {attack.plan}",
            horizon=max(staging.horizon, attack.horizon),
            # Staging has zero monetary value. It is retained as a residual
            # action and may win only as a tie-break after the priced attack.
            score=(attack.score or 0.0),
            value=attack.value,
            features=features,
            trace=deepcopy(staging.trace) + deepcopy(attack.trace),
        ))
    return combined + [staging] + attacks


def with_disjoint_attacks(obs, attacks):
    """Prepend ONE alternative that marches every mutually disjoint attack at once.

    ONE EMPIRE, ONE MARCH A TURN was the ceiling. The lane prices each source
    province separately and `taken_from` already allows only one plan per source,
    so the attack alternatives handed here are DIFFERENT ARMIES standing in
    DIFFERENT PROVINCES -- each one already past the 0.80 odds floor, the EV
    floor, the political gate, force preservation and the threat-at-home check.
    They were then offered as mutually EXCLUSIVE alternatives, and fast mode
    submits `alternatives[0]`, so only the top-ranked army ever moved.

    Measured over v12-round50..52 (12 games x the first 40 turns, 480 game-turns):
    `attack_mission` rows per turn were 0 on 326 turns and 1 on 154 turns and
    NEVER 2 -- not once. Against `easy` engine AI we held 2-5 provinces at turn 10
    where the best rival held 9-16, and we were eliminated in 13 of 16 games.

    No gate is relaxed and nothing is re-priced: this composes alternatives that
    already passed, using the same fail-closed `_footprint` disjointness test
    `with_disjoint_staging` uses. Commanders, source provinces and claimed troops
    must not overlap; an alternative whose footprint cannot be read is skipped.
    Every original alternative is retained, so deliberate mode still sees them
    and a single march can still be chosen.
    """
    attacks = list(attacks)
    if len(attacks) < 2:
        return attacks
    by_id, locations = _inventory(obs)
    seen_cmds, seen_sources, seen_troops = set(), set(), set()
    members, coupled_all = [], set()
    for attack in attacks:
        footprint = _footprint(attack, by_id, locations)
        if footprint is None:
            continue
        commanders, sources, troops, coupled = footprint
        if not commanders or not sources:
            continue
        if (seen_cmds & commanders or seen_sources & sources
                or seen_troops & troops):
            continue
        seen_cmds |= commanders
        seen_sources |= sources
        seen_troops |= troops
        coupled_all |= commanders
        members.append(attack)
    if len(members) < 2:
        return attacks
    lead = members[0]
    features = deepcopy(lead.features)
    features.update({
        # The whole composition is one coupled package, the same convention
        # `with_independent_attacks` uses for a siege riding with an attack.
        "coupled_commander_ids": sorted(coupled_all),
        "simultaneous_marches": [
            {"from": m.features.get("from"), "to": m.features.get("to"),
             "p_win": m.features.get("p_win"), "ev": m.features.get("ev"),
             "stack_n": m.features.get("stack_n")}
            for m in members
        ],
    })
    orders, trace = [], []
    for member in members:
        orders.extend(deepcopy(member.orders))
        trace.extend(deepcopy(member.trace))
    composed = Alternative(
        orders=orders,
        plan="; ".join(m.plan or "" for m in members),
        horizon=max(m.horizon for m in members),
        # Each member's score is its own expected value in gold-equivalent and
        # the forces are disjoint, so the turn's value is their sum.
        score=sum(float(m.score or 0.0) for m in members),
        value=lead.value,
        features=features,
        trace=trace,
    )
    composed.because(
        "simultaneous marches",
        {"marches": len(members),
         "from_provinces": sorted(s for s in seen_sources if s is not None),
         "targets": [m.features.get("to") for m in members]},
        "every one of these armies already passed the odds floor, the EV floor and "
        "the political gate on its own; their commanders, source provinces and troops "
        "are disjoint, so marching them together relaxes no gate and costs no other plan",
    )
    return [composed] + attacks


__all__ = ["with_disjoint_staging", "with_disjoint_attacks"]
