"""Refresh local recruitment leadership inputs from current observation and rules."""

from pathlib import Path

from dominions.agent.deployment_planning import _number, _rules


def build(obs, ctx):
    db = ctx.features.get("gamedata_db")
    if db is None:
        return {
            "turn": obs.turn,
            "capacities": {},
            "requirements_by_type": {},
            "basis": "rules unavailable",
        }
    db = Path(db)
    st = db.stat()
    rules = _rules(str(db), st.st_mtime_ns, st.st_size)
    effective = ctx.features.get("effective_leadership") or {}
    overrides = effective.get("budgets", {}) if effective.get("turn") == obs.turn else {}
    capacities = {}
    for unit in obs.units:
        if (
            not unit.get("is_commander")
            or unit.get("nation") != obs.nation_id
            or unit.get("current_hp", 0) <= 0
        ):
            continue
        iid = unit["instance_id"]
        rule = rules.get(unit["type_id"])
        if iid in overrides:
            capacities[iid] = overrides[iid]
        elif rule and not _number(rule["minsizeleader"]):
            capacities[iid] = {
                "ordinary": _number(rule["leader"]),
                "undead": _number(rule["undeadleader"]),
                "magic": _number(rule["magicleader"]),
            }
    requirements = {
        tid: {
            "undead"
            if any(_number(r[k]) for k in ("undead", "demon", "almostundead"))
            else "magic"
            if _number(r["magicbeing"])
            else "ordinary": 1
        }
        for tid, r in rules.items()
    }
    ready = ctx.features.get("recruitment_completion_evidence") or {}
    return {
        "turn": obs.turn,
        "capacities": capacities,
        "requirements_by_type": requirements,
        "ready_leaders": ready.get("leaders", []) if ready.get("turn") == obs.turn else [],
        "queue_obligations_complete": False,
        "basis": "current instance overrides where available; otherwise public base leadership estimate; special size restrictions excluded",
    }
