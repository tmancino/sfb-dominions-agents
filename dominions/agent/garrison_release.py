"""Current-observation release dependencies for exact deployment membership.

Build proposals from visible state and resolve fresh records at submission.
Synthesis owns transactional execution; deployment assessment removes accepted
releases before repricing. Planning and submission both check current protection.
"""

from dominions.agent.types import ProposedOrder


def release_orders(obs, plan, led_squads, *, protected_ids=(), guard_squads=None):
    """Release excess soldiers and their linked mounts under their current leader."""
    if plan["turn"] != obs.turn:
        raise ValueError("release plan is not from the current turn")
    units = {u["instance_id"]: u for u in obs.units}
    if len(units) != len(obs.units):
        raise ValueError("duplicate unit identities prevent release")
    owners = {}
    for cid, squads in led_squads.items():
        for sid in squads:
            owners.setdefault(sid, set()).add(int(cid))
    guards = {sid for squads in (guard_squads or {}).values() for sid in squads}
    protected = set(protected_ids)
    requested = list(plan["release_to_garrison_ids"])
    if len(set(requested)) != len(requested):
        raise ValueError("duplicate release identities")
    selected = {int(cid) for cid in plan["capacity_remaining"]}
    priced = set(plan["priced_unit_ids"])
    groups = {}

    def local(u):
        return (
            u is not None
            and u.get("nation") == obs.nation_id
            and u.get("province") == plan["province"]
            and 0 < u.get("current_hp", 0) < 2000
        )

    for iid in requested:
        unit = units.get(iid)
        if not local(unit) or unit.get("is_commander") or unit.get("is_mount"):
            raise ValueError("release requires a living local friendly soldier")
        owner = owners.get(unit.get("squad_id"), set())
        if len(owner) != 1 or not owner.issubset(selected):
            raise ValueError("release requires one selected current squad owner")
        cid = next(iter(owner))
        commander = units.get(cid)
        if not local(commander) or not commander.get("is_commander"):
            raise ValueError("release commander is unavailable")
        members = [unit] + [u for u in obs.units if u.get("is_mount") and u.get("rider_iid") == iid]
        for member in members:
            mid = member["instance_id"]
            if not local(member) or member.get("is_commander"):
                raise ValueError("release has an unavailable rider mount")
            if mid in priced or mid in protected or member.get("squad_id") in guards:
                raise ValueError("release overlaps priced or protected troops")
            # An unsquadded mount already stays behind. A differently assigned
            # mount is not silently detached from another deployment.
            if member.get("squad_id") is None:
                continue
            if owners.get(member["squad_id"]) != {cid}:
                raise ValueError("release mount belongs to another commander")
            groups.setdefault(cid, set()).add(mid)
    return [
        ProposedOrder(method="release_troops", commander_iid=cid, args={"unit_ids": sorted(ids)})
        for cid, ids in sorted(groups.items())
    ]


def validate_release(order, obs, features):
    """Recheck a submitted release against current player-visible protection."""
    if obs is None:
        raise ValueError("release requires the current observation")
    ids = order.args["unit_ids"]
    if not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("release requires unique nonnegative unit IDs")
    units = {u["instance_id"]: u for u in obs.units}
    commander = units.get(order.commander_iid)
    if commander is None:
        raise ValueError("release commander is unavailable")
    soldiers = [iid for iid in ids if iid in units and not units[iid].get("is_mount")]
    plan = dict(
        turn=obs.turn,
        province=commander["province"],
        release_to_garrison_ids=soldiers,
        capacity_remaining={order.commander_iid: {}},
        priced_unit_ids=[],
    )
    expected = release_orders(
        obs,
        plan,
        features.get("led_squads") or {},
        protected_ids=features.get("protected_unit_ids") or (),
        guard_squads=features.get("guard_squads"),
    )
    if len(expected) != 1 or expected[0].args["unit_ids"] != sorted(ids):
        raise ValueError("release does not match complete observed rider/mount groups")


def submit_release(order, env):
    """Resolve records immediately before writing; caller owns the transaction."""
    records = env.records()
    units = {u.instance_id: u for u in records}
    addressed = set(order.args["unit_ids"]) | {order.commander_iid}
    if any(sum(u.instance_id == iid for u in records) != 1 for iid in addressed):
        raise ValueError("ambiguous addressed current orders unit identities")
    commanders = env.commanders()
    leaders = {c.instance_id: c for c in commanders}
    cid = order.commander_iid
    commander = units.get(cid)
    if (
        sum(c.instance_id == cid for c in commanders) != 1
        or commander is None
        or commander.nation != env.nation_id
    ):
        raise ValueError("release commander is not current and friendly")
    ids = order.args["unit_ids"]
    if not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("release requires unique nonnegative unit IDs")
    owners = {}
    for leader in commanders:
        for squad in leader.squads:
            owners.setdefault(squad.squad_id, set()).add(leader.instance_id)
    for iid in ids:
        u = units.get(iid)
        if (
            u is None
            or iid in leaders
            or u.nation != env.nation_id
            or u.province != commander.province
            or not 0 < u.current_hp < 2000
            or owners.get(u.squad_id) != {cid}
        ):
            raise ValueError("release unit is no longer a living local troop of this commander")
    for iid in ids:
        # The writer changes squad bytes only; resolve again so offsets never
        # come from an earlier turn or an earlier representation of the file.
        fresh = [u for u in env.records() if u.instance_id == iid]
        if len(fresh) != 1 or fresh[0] != units[iid]:
            raise ValueError("release unit changed while preparing orders")
        env.to_garrison(fresh[0])
