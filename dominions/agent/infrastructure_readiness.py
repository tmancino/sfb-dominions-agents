"""Current fort/lab/temple readiness for coordinated recruitment planning."""


def assess(obs, ctx=None):
    """Report completed, pending, and unknown infrastructure per owned fort.

    Pending status is based only on current fort projects or current-turn build
    orders; completion turns remain unknown until native province state changes.
    """
    pending = {}
    state = getattr(obs, "nation_state", None) or {}
    for project in state.get("building_projects", ()):
        if isinstance(project, dict) and project.get("province_id") is not None:
            pending.setdefault(int(project["province_id"]), set()).add(str(project.get("building")))
    for project in state.get("fort_projects", ()):
        if isinstance(project, dict) and project.get("province_id") is not None:
            pending.setdefault(int(project["province_id"]), set()).add("fort")
    if ctx is not None:
        for result in getattr(ctx, "lane_results", {}).values():
            for order in getattr(result, "orders", ()):
                building = order.args.get("building") if hasattr(order, "args") else None
                province = order.args.get("province_id") if hasattr(order, "args") else None
                if building is not None and province is not None:
                    pending.setdefault(int(province), set()).add(str(building))
    rows = []
    pending_forts = {pid for pid, buildings in pending.items() if "fort" in buildings}
    for p in obs.provinces:
        if p.get("owner") != obs.nation_id:
            continue
        pid = int(p["province_id"])
        fort = "ready" if p.get("has_fort") is True else "pending" if pid in pending_forts else "unknown"
        if fort == "unknown":
            continue
        temple_known = p.get("temple_observation_turn") == obs.turn
        lab = "ready" if p.get("has_lab") is True else "pending" if "lab" in pending.get(pid, ()) else "missing"
        temple = "ready" if temple_known and p.get("has_temple") is True else "pending" if "temple" in pending.get(pid, ()) else "missing"
        rows.append({"province": pid, "fort": fort, "lab": lab, "temple": temple,
                     "mage_ready": lab == "ready", "holy_mage_ready": lab == "ready" and temple == "ready",
                     "completion_turn": None,
                     "basis": "current native province flags plus current building project/order evidence"})
    return {"turn": obs.turn, "sites": rows}
