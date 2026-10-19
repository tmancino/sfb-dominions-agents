"""Current local inventory and alternative refill costs for MA Ulm raiders.

These are mutually exclusive planning alternatives, not orders or independent
claims on shared garrison troops. Exact deployment still uses province assignment,
current odds, typed leadership, movement and transactional submission gates.
"""

import hashlib
import json
from collections import Counter


def assess(obs, ctx):
    if obs.nation_id != 60:
        return []
    units = getattr(obs, "units", [])
    counts = Counter(u["instance_id"] for u in units)
    led = {int(cid): list(sids) for cid, sids in (ctx.features.get("led_squads") or {}).items()}
    owners = {}
    for cid, sids in led.items():
        for sid in sids:
            owners.setdefault(sid, set()).add(cid)
    protected = set(ctx.features.get("protected_unit_ids") or ())
    guards = {s for ids in (ctx.features.get("guard_squads") or {}).values() for s in ids}
    orderable = ctx.features.get("orderable")
    prices = ctx.features.get("unit_costs") or {}
    rows = []
    for leader in units:
        cid = leader["instance_id"]
        if (
            leader.get("type_id") != 70
            or not leader.get("is_commander")
            or leader.get("nation") != 60
            or not 0 < leader.get("current_hp", 0) < 2000
            or counts[cid] != 1
        ):
            continue
        local = [
            u
            for u in units
            if u.get("nation") == 60
            and u.get("province") == leader["province"]
            and counts[u["instance_id"]] == 1
            and 0 < u.get("current_hp", 0) < 2000
        ]
        mounts = {u.get("rider_iid"): [] for u in local if u.get("is_mount")}
        for u in local:
            if u.get("is_mount"):
                mounts[u.get("rider_iid")].append(u)
        held, loose, unavailable = [], [], []
        for u in local:
            if u.get("type_id") != 69 or u.get("is_commander") or u.get("is_mount"):
                continue
            iid, sid = u["instance_id"], u.get("squad_id")
            pair = mounts.get(iid, [])
            if (
                iid in protected
                or sid in guards
                or len(pair) != 1
                or pair[0]["instance_id"] in protected
                or pair[0].get("squad_id") in guards
                or (
                    pair[0].get("squad_id") is not None
                    and owners.get(pair[0]["squad_id"]) != {cid}
                )
            ):
                unavailable.append(iid)
            elif owners.get(sid) == {cid}:
                held.append(iid)
            elif sid is None:
                loose.append(iid)
        held.sort()
        loose.sort()
        state = dict(
            turn=obs.turn,
            province=leader["province"],
            commander=leader,
            units=sorted(local, key=lambda u: u["instance_id"]),
            led=led,
            protected=sorted(protected),
            guards=sorted(guards),
            commander_orderable=orderable is not None and cid in orderable,
            prices={str(tid): prices.get(tid) for tid in (69, 70)},
        )
        fingerprint = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        options = []
        for goal in (5, 10):
            allocated = loose[: max(0, goal - len(held))]
            missing = max(0, goal - len(held) - len(allocated))
            gold = (prices.get(69) or {}).get("gold")
            options.append(
                dict(
                    kind="restore_five" if goal == 5 else "grow_to_ten",
                    target_knights=goal,
                    local_transfer_ids=allocated,
                    recruit_count=missing,
                    additional_gold=missing * gold if gold is not None else None,
                    phase="recruit" if missing else "assemble" if allocated else "recheck_matchup",
                )
            )
        # An independent second party is an investment comparison, not an order:
        # its own leader, recruitment timing, membership and target need validation.
        knight_gold = (prices.get(69) or {}).get("gold")
        lord_gold = (prices.get(70) or {}).get("gold")
        options.append(
            dict(
                kind="new_second_party",
                target_knights=5,
                local_transfer_ids=[],
                recruit_count=5,
                leader_recruit_count=1,
                additional_gold=(
                    5 * knight_gold + lord_gold
                    if knight_gold is not None and lord_gold is not None
                    else None
                ),
                phase="find_recruitment_site_and_objective",
            )
        )
        rows.append(
            dict(
                turn=obs.turn,
                commander_iid=cid,
                province=leader["province"],
                state_fingerprint=fingerprint,
                attached_knight_ids=held,
                available_local_knight_ids=loose,
                unavailable_knight_ids=unavailable,
                commander_orderable=orderable is not None and cid in orderable,
                depleted=not held,
                options=options,
                blockers=[
                    "current exact-force matchup approval required",
                    "recruitment options require current site capacity and shared budget approval",
                ],
                scope="mutually exclusive inventory/cost alternatives; not combat probabilities or orders",
            )
        )
    return rows
