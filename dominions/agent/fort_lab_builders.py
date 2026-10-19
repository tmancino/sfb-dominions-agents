"""Assign available unaccompanied mages to observed fort lab deficits."""

import json
from collections import deque

from dominions.agent.fort_infrastructure import assess
from dominions.agent.movement import refusal
from dominions.formats.province_orders import BUILDING_GOLD


def proposals(obs, ctx, mages, committed=(), extra_jobs=()):
    committed = set(committed) | {
        iid for project in (getattr(obs, "nation_state", None) or {}).get("fort_projects", [])
        for iid in project.get("builder_ids", [])
    }
    own = {p["province_id"]: p for p in obs.provinces if p.get("owner") == obs.nation_id}
    units = {u["instance_id"]: u for u in obs.units}
    available = ctx.features.get("orderable")
    threats = set(ctx.features.get("threats") or ())
    led = ctx.features.get("led_squads")
    if available is None:
        return []
    pairs = []
    for mage in mages:
        iid = mage["instance_id"]
        unit = units.get(iid)
        paths = json.loads(mage.get("paths") or "{}")
        if (
            iid not in available
            or iid in committed
            or unit is None
            or unit.get("current_hp", 0) <= 0
            or unit.get("province") not in own
            or not any(v > 0 for k, v in paths.items() if k != "H")
        ):
            continue
        # Do not move a commander with assigned soldiers into a construction job.
        squads = (led.get(iid, led.get(str(iid), []))
                  if led is not None else unit.get("squads", []))
        if any(
            u.get("province") == unit["province"] and u.get("squad_id") in squads
            for u in obs.units
            if not u.get("is_commander") and not u.get("is_mount")
        ):
            continue
        start = unit["province"]
        routes = {start: [start]}
        queue = deque([start])
        while queue:
            here = queue.popleft()
            for target in sorted(own[here].get("neighbours") or []):
                if target not in own or target in routes or target in threats:
                    continue
                if refusal(
                    [unit], own[here], own[target], ctx.features.get("movement_traits") or {}
                ):
                    continue
                routes[target] = routes[here] + [target]
                queue.append(target)
        for job in [*assess(obs)["lab_jobs"], *extra_jobs]:
            pid = job["province"]
            local = [
                u
                for u in obs.units
                if u.get("nation") == obs.nation_id
                and u.get("province") == start
                and not u.get("is_commander")
                and not u.get("is_mount")
                and u.get("current_hp", 0) > 0
            ]
            if pid != start and local:
                from dominions.agent.recruit_leadership_context import current_inputs
                from dominions.agent.recruit_leadership_gate import authorize

                evidence = ctx.features.get("recruitment_leadership") or {}
                if evidence.get("turn") != obs.turn:
                    continue
                departures = [
                    dict(method="move", commander_iid=other, args={"destination": None})
                    for other in {*committed, iid}
                ]
                leaders, existing = current_inputs(
                    obs,
                    departures,
                    capacities=evidence.get("capacities", {}),
                    requirements_by_type=evidence.get("requirements_by_type", {}),
                    led_squads=led,
                )
                if not authorize(start, obs.turn, leaders, existing.get(start, []), [])["allowed"]:
                    continue
            if pid in routes and pid not in threats and not job["blocked_by_siege"]:
                if "unlock_value" in job:
                    builder_research = max(1, 5 + 2 * sum(v for k, v in paths.items() if k != "H")
                                           + (mage.get("research_bonus") or 0))
                    opportunity = len(routes[pid]) * builder_research * job["research_gold"]
                    if job["unlock_value"] <= opportunity:
                        continue
                pairs.append((len(routes[pid]), pid, iid, routes[pid]))
    chosen = []
    builders = set()
    sites = set()
    for _, pid, iid, path in sorted(pairs):
        if iid in builders or pid in sites:
            continue
        if len(path) > 1:
            departing = (
                {r["commander"] for r in chosen if len(r["path"]) > 1} | {iid} | set(committed)
            )
            local = [
                u
                for u in obs.units
                if u.get("nation") == obs.nation_id
                and u.get("province") == path[0]
                and not u.get("is_commander")
                and not u.get("is_mount")
                and u.get("current_hp", 0) > 0
            ]
            if local:
                evidence = ctx.features.get("recruitment_leadership") or {}
                if evidence.get("turn") != obs.turn:
                    continue
                from dominions.agent.recruit_leadership_context import current_inputs
                from dominions.agent.recruit_leadership_gate import authorize

                orders = [
                    dict(method="move", commander_iid=x, args={"destination": None})
                    for x in departing
                ]
                leaders, existing = current_inputs(
                    obs,
                    orders,
                    capacities=evidence.get("capacities", {}),
                    requirements_by_type=evidence.get("requirements_by_type", {}),
                    led_squads=led,
                )
                if not authorize(path[0], obs.turn, leaders, existing.get(path[0], []), [])[
                    "allowed"
                ]:
                    continue
        builders.add(iid)
        sites.add(pid)
        chosen.append(
            {
                "province": pid,
                "commander": iid,
                "path": path,
                "gold": BUILDING_GOLD["lab"],
                "value": 0.0,
                "required_recruitment_prerequisite": True,
                "research_gain": 0,
                "horizon": len(path),
                "basis": "user-directed fort recruitment prerequisite; no estimated research gain credited",
            }
        )
    return chosen
