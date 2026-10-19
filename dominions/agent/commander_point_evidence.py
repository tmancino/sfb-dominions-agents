"""Current conservative commander-point inputs for ordinary unmodified rules.

Unknown fort identity uses the base one-point lower bound, never a guessed
capital bonus. Existing pending commander work is not inferred from queue depth.
"""

from pathlib import Path

from dominions.agent.deployment_planning import _number, _rules
from dominions.agent.tactics.pricing import commander_point_costs

# Official map fort IDs, not ordinal upgrade levels. Grand Citadel is 19.
FORT_POOLS = {1: 1, 2: 2, 3: 2, 4: 3, 19: 3}


def build(obs, ctx):
    db = ctx.features.get("gamedata_db")
    evidence = {"turn": obs.turn, "sites": {}, "types": {}}
    if db is None:
        return evidence
    path = Path(db)
    stat = path.stat()
    rules = _rules(str(path), stat.st_mtime_ns, stat.st_size)
    for tid, points in commander_point_costs(path).items():
        rule = rules.get(tid)
        if rule is None or _number(rule["minsizeleader"]):
            continue
        evidence["types"][tid] = {
            "points": points,
            "capacity": {
                "ordinary": _number(rule["leader"]),
                "magic": _number(rule["magicleader"]),
                "undead": _number(rule["undeadleader"]),
            },
        }
    queues = (obs.nation_state or {}).get("province_recruit_queues") or {}
    prepared = ctx.features.get("prepared_recruitment") or {}
    prepared_sites = (
        prepared.get("sites", {})
        if prepared.get("turn") == obs.turn and prepared.get("nation") == obs.nation_id
        else {}
    )
    for province in obs.provinces:
        pid = province["province_id"]
        if province.get("owner") != obs.nation_id or province.get("untagged"):
            continue
        # No unobserved unrest/siege eligibility assumed. Accepted-order review
        # separately requires the actual recruit writer to succeed.
        if (
            province.get("unrest") != 0
            or province.get("under_siege")
            or province.get("recruitment_blocked")
        ):
            continue
        queue = queues.get(pid, queues.get(str(pid), {}))
        current = prepared_sites.get(pid, prepared_sites.get(str(pid), {}))
        carry = 0
        queued_types = []
        if current:
            carry = current.get("carried_commander_points")
            queued_types = current.get("commander_types")
            if (
                not isinstance(queued_types, (list, tuple))
                or any(t not in evidence["types"] for t in queued_types)
                or type(carry) is not int
                or carry not in (0, 1)
            ):
                continue
        elif queue.get("commanders") != 0:
            continue
        fort = province.get("fort_type")
        pool = FORT_POOLS.get(fort, 1)
        evidence["sites"][pid] = {
            "points_per_turn": pool,
            "queued_remaining_points": [evidence["types"][t]["points"] for t in queued_types],
            "queued_commander_types": list(queued_types),
            "carried_points": carry,
            "basis": "known fort point pool"
            if fort in FORT_POOLS
            else "base one-point lower bound; fort bonus not credited",
        }
    return evidence
