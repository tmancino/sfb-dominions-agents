"""Current fort infrastructure prerequisites for mage production.

These are jobs for investment planning, not construction orders or assumed
completed laboratories. A capable builder, funds and safe route are still needed.
"""


def assess(obs):
    jobs, ready, unknown = [], [], []
    temple_jobs, temple_unknown, complete = [], [], []
    pending_forts = {
        int(project["province_id"]): project
        for project in (getattr(obs, "nation_state", None) or {}).get("fort_projects", ())
        if isinstance(project, dict) and project.get("province_id") is not None
    }
    for province in sorted(obs.provinces, key=lambda p: p["province_id"]):
        if province.get("owner") != obs.nation_id:
            continue
        pid = province["province_id"]
        fort_pending = province.get("has_fort") is not True and pid in pending_forts
        if province.get("has_fort") is not True and not fort_pending:
            continue
        if province.get("has_lab") is False:
            jobs.append(
                {
                    "province": pid,
                    "turn": obs.turn,
                    "building": "lab",
                    "purpose": "enable fort mage recruitment",
                    "blocked_by_siege": bool(province.get("under_siege")),
                    "basis": ("current owned pending fort with lab scheduled alongside fort completion"
                              if fort_pending else "current owned fort with observed absent lab"),
                    "fort_pending": fort_pending,
                }
            )
        elif province.get("has_lab") is True:
            ready.append(pid)
        else:
            unknown.append(pid)
        temple = (
            province.get("has_temple")
            if province.get("temple_observation_turn") == obs.turn
            else None
        )
        if temple is False:
            temple_jobs.append(
                {
                    "province": pid,
                    "turn": obs.turn,
                    "building": "temple",
                    "purpose": "complete fort recruitment infrastructure",
                    "blocked_by_siege": bool(province.get("under_siege")),
                    "basis": "current owned fort with observed absent temple",
                }
            )
        elif temple is not True:
            temple_unknown.append(pid)
        if province.get("has_lab") is True and temple is True:
            complete.append(pid)
    return {
        "turn": obs.turn,
        "lab_jobs": jobs,
        "forts_with_labs": ready,
        "temple_jobs": temple_jobs,
        "unknown_temple_status": temple_unknown,
        "forts_with_lab_and_temple": complete,
        "unknown_lab_status": unknown,
        "scope": "infrastructure prerequisite only; not recruitment eligibility",
    }
