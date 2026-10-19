"""Fresh per-turn go/no-go for observed prepaid fort projects."""

from dominions.agent.types import ProposedOrder

MAP_METHODS = {"move", "sneak", "set_map_order", "cast_ritual", "forge_item", "build", "demolish"}


def assess_continuations(
    observation,
    projects,
    *,
    available_builder_ids,
    current_orders=(),
    cancelled_builder_ids=(),
    recovery_builder_ids=(),
):
    """Prior construction is intent only; current ownership, threat and plans decide.

    This uses current fog-limited sightings, not a promise that hidden threats do
    not exist. Unknown local observation, unavailable builder, or a conflicting
    current strategic order defers. Explicit cancellation always wins.
    """
    provinces = {p["province_id"]: p for p in observation.provinces}
    current_projects = {p["province_id"] for p in observation.nation_state.get("fort_projects", [])}
    units = {u["instance_id"]: u for u in observation.units}
    conflicting = {
        o.commander_iid
        for o in current_orders
        if o.method in MAP_METHODS
        and not (o.method == "build" and o.args.get("building") == "fort")
    }
    cancelled = set(cancelled_builder_ids)
    rows = []
    recovering = set(recovery_builder_ids)
    claimed = set()
    from math import isfinite

    from dominions.formats.province_orders import BUILDING_GOLD

    gold = observation.nation_state.get("gold")
    restart_budget = gold if type(gold) in (int, float) and isfinite(gold) and gold >= 0 else 0
    for project in projects:
        pid = project["province_id"]
        builders = project.get("builder_ids", [])
        recovered = False
        if not builders:
            # Caller supplies candidates cleared for construction duty this turn.
            # Recheck local identity, availability and conflicts here.
            candidates = sorted(
                iid
                for iid in recovering
                if iid not in claimed
                and iid in available_builder_ids
                and iid not in cancelled
                and iid not in conflicting
                and (unit := units.get(iid)) is not None
                and unit.get("is_commander") is True
                and unit.get("nation") == observation.nation_id
                and unit.get("province") == pid
                and unit.get("current_hp", 0) > 0
            )
            if candidates:
                builders = [candidates[0]]
                recovered = True
        for iid in builders if len(builders) == 1 else [None]:
            reasons = []
            site = provinces.get(pid)
            unit = units.get(iid)
            if pid not in current_projects:
                reasons.append("project absent from current observation")
            if (
                site is None
                or "neighbours" not in site
                or site.get("owner") != observation.nation_id
                or site.get("has_fort")
            ):
                reasons.append("current owned unfinished site not established")
            if (
                iid is None
                or iid not in available_builder_ids
                or unit is None
                or unit.get("is_commander") is not True
                or unit.get("nation") != observation.nation_id
                or unit.get("province") != pid
                or unit.get("current_hp", 0) <= 0
            ):
                reasons.append("current available builder not established")
            if iid in cancelled:
                reasons.append("explicit current cancellation")
            if iid in conflicting:
                reasons.append("current strategic order supersedes previous construction")
            if site is not None:
                local = {pid, *site.get("neighbours", [])}
                if any(
                    s.get("nation") != observation.nation_id
                    and s.get("province") in local
                    and s.get("count", 0) > 0
                    for s in observation.sightings
                ):
                    reasons.append("current visible foreign force at or adjacent to project")
            restart_gold = BUILDING_GOLD["fort"] if recovered else 0
            if restart_gold > restart_budget:
                reasons.append("insufficient current gold for fort resumption")
            if not reasons:
                claimed.add(iid)
                restart_budget -= restart_gold
            rows.append(
                {
                    "turn": observation.turn,
                    "province_id": pid,
                    "builder_id": iid,
                    "go": not reasons,
                    "reasons": reasons,
                    "recovered": recovered,
                    "restart_gold": restart_gold,
                }
            )
    return rows


def continuation_orders(projects, assessments, *, turn):
    """Only an affirmative assessment from THIS turn authorizes continuation."""
    valid = {
        (p["province_id"], p["builder_ids"][0])
        for p in projects
        if len(p.get("builder_ids", [])) == 1
    }
    orphaned = {p["province_id"] for p in projects if not p.get("builder_ids")}
    orders = []
    claimed = set()
    for row in assessments:
        iid = row.get("builder_id")
        if (
            row.get("turn") != turn
            or row.get("go") is not True
            or (
                (row.get("province_id"), iid) not in valid
                and not (
                    row.get("recovered") is True
                    and row.get("province_id") in orphaned
                    and iid is not None
                )
            )
            or iid in claimed
        ):
            continue
        claimed.add(iid)
        orders.append(ProposedOrder("build", commander_iid=iid, args={"building": "fort"}))
    return orders


def recovery_candidates(observation, ctx):
    """Local nonresearch commander fallback, pending strategic duty valuation.

    Public base rules only establish exclusion of known casting/research roles.
    Current mage beliefs exclude instance-level paths. Missing inputs defer.
    Final assessment still checks current orders, location, ownership and threat.
    """
    import sqlite3
    from pathlib import Path

    db_path = ctx.features.get("gamedata_db")
    available = ctx.features.get("orderable")
    store = ctx.features.get("beliefs")
    if db_path is None or available is None or store is None:
        return set()
    fields = (
        "F",
        "A",
        "W",
        "E",
        "S",
        "D",
        "N",
        "G",
        "B",
        "H",
        "rand1",
        "rand2",
        "rand3",
        "rand4",
        "rand5",
        "rand6",
        "fixedresearch",
        "researchwithoutmagic",
    )
    with sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        columns = {r[1] for r in db.execute("PRAGMA table_info(BaseU)")}
        if not {"id", *fields} <= columns:
            return set()
        safe_types = set()
        for row in db.execute(
            "SELECT id," + ",".join('"' + f + '"' for f in fields) + " FROM BaseU"
        ):
            try:
                if all(v in (None, "") or float(v) == 0 for v in row[1:]):
                    safe_types.add(int(row[0]))
            except (ValueError, TypeError):
                continue
    casters = {m["instance_id"] for m in store.read("belief_mage", turn=observation.turn)}
    projects = {
        p["province_id"]
        for p in observation.nation_state.get("fort_projects", [])
        if not p.get("builder_ids")
    }
    return {
        u["instance_id"]
        for u in observation.units
        if u.get("is_commander") is True
        and u.get("nation") == observation.nation_id
        and u.get("province") in projects
        and u.get("current_hp", 0) > 0
        and u.get("instance_id") in available
        and u["instance_id"] not in casters
        and u.get("type_id") in safe_types
    }
