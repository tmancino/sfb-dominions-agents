"""Player-visible mission feedback; never substitute control for combat victory."""


def observe_attack(*, before_turn, after, nation_id, target, commander_ids):
    if after.turn != before_turn + 1:
        return {"status": "unknown", "reason": "requires next-turn observation"}
    requested = set(commander_ids)
    if not requested:
        return {"status": "unknown", "reason": "no submitted commander identities"}
    battles = [
        b
        for b in after.battles
        if b.get("province") == target
        and requested
        & {c.get("instance_id") for c in b.get("commanders", []) if c.get("nation") == nation_id}
    ]
    if len(battles) != 1:
        return {"status": "unknown", "reason": "requires unique battle with submitted commander"}
    sites = [p for p in after.provinces if p.get("province_id") == target]
    owner = sites[0].get("owner") if len(sites) == 1 else None
    participating = requested & {
        c.get("instance_id")
        for c in battles[0].get("commanders", [])
        if c.get("nation") == nation_id
    }
    return {
        "status": "observed",
        "turn": after.turn,
        "target": target,
        "participation_observed": True,
        "participating_commander_ids": sorted(participating),
        "all_requested_commanders_observed": participating == requested,
        "end_turn_control": owner == nation_id if type(owner) is int and owner >= 0 else None,
        "battle_winner": None,
        "casualty_total": None,
        "basis": "player battle participation and current province owner; battle outcome and exact losses unresolved",
    }


def register(store):
    from dominions.agent.beliefs.store import TableSpec

    store.register(
        TableSpec(
            "attack_mission",
            {
                "target": "INTEGER",
                "commanders": "TEXT",
                "target_owner": "INTEGER",
                "parent_route": "TEXT",
                "parent_goals": "TEXT",
            },
            ("target",),
        )
    )
    store.register(
        TableSpec(
            "attack_target_context",
            {"target": "INTEGER", "owner": "INTEGER", "epoch": "INTEGER"},
            ("target",),
        )
    )
    store.register(
        TableSpec(
            "attack_mission_feedback",
            {
                "target": "INTEGER",
                "mission_turn": "INTEGER",
                "status": "TEXT",
                "participation": "INTEGER",
                "end_turn_control": "INTEGER",
                "detail": "TEXT",
            },
            ("target", "mission_turn"),
        )
    )


def record_submitted(store, observation, applied, *, trajectory=None):
    """Call only after successful hosting; rejected/proposed orders are excluded."""
    import json
    from collections import defaultdict

    register(store)
    owners = {p["province_id"]: p.get("owner") for p in observation.provinces}
    own = {
        p["province_id"] for p in observation.provinces if p.get("owner") == observation.nation_id
    }
    targets = defaultdict(set)
    for order in applied:
        target = order.args.get("destination")
        if (
            order.method == "move"
            and type(target) is int
            and target not in own
            and type(order.commander_iid) is int
        ):
            targets[target].add(order.commander_iid)
    store.write(
        "attack_mission",
        [
            {
                "turn": observation.turn,
                "turn_seen": observation.turn,
                "confidence": 1.0,
                "basis": "applied movement on successfully hosted turn; participation requires next report",
                "target": target,
                "commanders": json.dumps(sorted(ids)),
                "target_owner": owners.get(target),
                "parent_route": (trajectory or {}).get("route"),
                "parent_goals": json.dumps((trajectory or {}).get("goal_provinces", [])),
            }
            for target, ids in targets.items()
        ],
    )
    observe_contexts(store, observation)


def update(store, observation):
    """Current player feedback, available before planning; replay is idempotent."""
    import json

    if store is None:
        return []
    register(store)
    observe_contexts(store, observation)
    rows = []
    for mission in store.read("attack_mission", turn=observation.turn - 1):
        result = observe_attack(
            before_turn=mission["turn"],
            after=observation,
            nation_id=observation.nation_id,
            target=mission["target"],
            commander_ids=json.loads(mission["commanders"]),
        )
        rows.append(
            {
                "turn": observation.turn,
                "turn_seen": observation.turn,
                "confidence": 1.0 if result["status"] == "observed" else 0.0,
                "basis": "next-turn player report, not native resolver",
                "target": mission["target"],
                "mission_turn": mission["turn"],
                "status": result["status"],
                "participation": int(result.get("participation_observed", False)),
                "end_turn_control": int(result["end_turn_control"])
                if result.get("end_turn_control") is not None
                else None,
                "detail": json.dumps(result, sort_keys=True),
            }
        )
    store.write("attack_mission_feedback", rows)
    return rows


def reliability(store, observation, *, minimum_failures=2):
    """Current target review signals, not calibrated probabilities or attack bans.

    A new owner or successful control ends the recorded failure sequence.
    Unknown observations and observation gaps start a new ownership context.
    """
    if store is None:
        return []
    missions = {
        (r["turn"], r["target"]): r
        for r in store.read("attack_mission")
        if r["turn"] < observation.turn
    }
    owners = {p["province_id"]: p.get("owner") for p in observation.provinces}
    contexts = {}
    for c in store.read("attack_target_context"):
        if c["turn"] <= observation.turn and c["turn"] >= contexts.get(c["target"], {}).get(
            "turn", -1
        ):
            contexts[c["target"]] = c
    history = {}
    for row in sorted(
        store.read("attack_mission_feedback"), key=lambda r: (r["turn"], r["mission_turn"])
    ):
        if row["turn"] > observation.turn:
            continue
        target = row["target"]
        mission = missions.get((row["mission_turn"], target))
        if mission is None:
            continue
        context = contexts.get(target)
        if context is None or mission["turn"] < context["epoch"]:
            continue
        owner = owners.get(target)
        if context["owner"] != owner:
            continue
        if type(owner) is not int or owner < 0 or owner == observation.nation_id:
            continue
        if mission.get("target_owner") != owner:
            history[target] = []
            continue
        if row["status"] != "observed":
            continue
        if row["end_turn_control"] == 1:
            history[target] = []
        elif row["end_turn_control"] == 0:
            history.setdefault(target, []).append(row["mission_turn"])
    return [
        {
            "turn": observation.turn,
            "target": target,
            "owner": owners[target],
            "failed_attempt_turns": turns,
            "needs_review": len(turns) >= minimum_failures,
            "probability": None,
            "basis": "observed failures to secure end-turn control; current force still requires independent evaluation",
        }
        for target, turns in sorted(history.items())
        if turns
    ]


def observe_contexts(store, observation):
    """Re-evaluate active mission-target ownership each observed turn."""
    targets = {r["target"] for r in store.read("attack_mission")}
    previous = {}
    for row in store.read("attack_target_context"):
        if row["turn"] <= observation.turn and row["turn"] >= previous.get(row["target"], {}).get(
            "turn", -1
        ):
            previous[row["target"]] = row
    rows = []
    for target in targets:
        sites = [p for p in observation.provinces if p.get("province_id") == target]
        owner = sites[0].get("owner") if len(sites) == 1 else None
        if type(owner) is not int or owner < 0:
            owner = None
        prior = previous.get(target)
        continuous = (
            owner is not None
            and prior is not None
            and prior["owner"] == owner
            and prior["turn"] in (observation.turn - 1, observation.turn)
        )
        rows.append(
            {
                "turn": observation.turn,
                "turn_seen": observation.turn,
                "confidence": 1.0 if owner is not None else 0.0,
                "basis": "current observed target ownership; gaps invalidate continuity",
                "target": target,
                "owner": owner,
                "epoch": prior["epoch"] if continuous else observation.turn,
            }
        )
    store.write("attack_target_context", rows)
