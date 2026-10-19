"""Current-observation search missions enabled by a new local mage and lab."""

import json
from collections import deque

from dominions.agent.commander_completion import completion_turns
from dominions.agent.mage_recruit_value import path_distributions
from dominions.agent.movement import refusal
from dominions.agent.site_search_strategy import income_value, policy
from dominions.agent.tactics import site_search


def forecast(
    obs,
    ctx,
    record,
    roster,
    province,
    *,
    horizon,
    research_gold,
    research_points,
    table=None,
    facts=None,
):
    evidence = ctx.features.get("commander_recruitment_points") or {}
    if evidence.get("turn") != obs.turn:
        return None
    uid = int(record["id"])
    site = evidence.get("sites", {}).get(province, {})
    unit = evidence.get("types", {}).get(uid, {})
    if site.get("queued_remaining_points") != []:
        return None
    finish = completion_turns(obs.turn + 1, site.get("points_per_turn"), [unit.get("points")])
    if not finish:
        return None
    delay = finish[0] - obs.turn  # One lab-building turn; no speculative idle carry.
    settings = policy(ctx.features.get("site_search_parameters"))
    own = {
        p["province_id"]: p
        for p in obs.provinces
        if p.get("owner") == obs.nation_id
        and not p.get("under_siege")
        and p["province_id"] not in (ctx.features.get("threats") or [])
    }
    if province not in own:
        return None
    existing = {}
    for mage in roster:
        paths = mage.get("paths") or {}
        if isinstance(paths, str):
            paths = json.loads(paths)
        for path, level in paths.items():
            existing[path] = max(existing.get(path, 0), level)
    distributions = path_distributions(record)
    facts = site_search.site_facts(ctx.features["gamedata_db"]) if facts is None else facts
    discoveries = {}
    for pid, p in own.items():
        attempted = dict((ctx.features.get("site_search_attempts") or {}).get(pid, {}))
        # Only path depth unavailable to existing mages earns unlock credit.
        for path, level in existing.items():
            attempted[path] = max(attempted.get(path, 0), level)
        total = {"gems": 0.0, "gold": 0.0}
        for path, dist in distributions.items():
            for level, probability in dist.items():
                if level <= attempted.get(path, 0) or probability <= 0:
                    continue
                paths = {path: level}
                found = site_search.expected_find(
                    site_search.terrain_of(p),
                    paths,
                    seen=site_search.seen_gems(p, facts, paths),
                    attempted=attempted,
                    table=table,
                )
                for key in total:
                    total[key] += probability * found[key]
        discoveries[pid] = total
    here = province
    elapsed = 0
    visited = set()
    stops = []
    gross = 0.0
    for _ in range(settings["max_stops"]):
        routes = {here: [here]}
        queue = deque([here])
        while queue:
            current = queue.popleft()
            if len(routes[current]) - 1 >= settings["max_travel"]:
                continue
            for target in own[current].get("neighbours") or []:
                if (
                    target in own
                    and target not in routes
                    and not refusal(
                        [{"type_id": uid}],
                        own[current],
                        own[target],
                        ctx.features.get("movement_traits") or {},
                    )
                ):
                    routes[target] = routes[current] + [target]
                    queue.append(target)
        choices = []
        for pid, route in routes.items():
            duration = len(route)  # Travel edges plus one search order.
            if pid in visited or delay + elapsed + duration > horizon:
                continue
            value = income_value(
                discoveries[pid],
                obs.turn,
                delay=delay + elapsed + duration - 1,
                parameters=settings,
            )["gross_value"]
            net = value - duration * research_points * research_gold
            if net > 0:
                choices.append((net, -pid, pid, route, value, duration))
        if not choices:
            break
        _, _, pid, route, value, duration = max(choices)
        stops.append(
            {
                "province": pid,
                "route": route,
                "resolve_turn": obs.turn + delay + elapsed + duration,
                "discovery": discoveries[pid],
                "gross_value": value,
            }
        )
        elapsed += duration
        gross += value
        visited.add(pid)
        here = pid
    return {
        "turn": obs.turn,
        "ready_turn": finish[0],
        "acquisition_delay": delay,
        "mission_turns": elapsed,
        "stops": stops,
        "gross_search_value": gross,
        "foregone_research": elapsed * research_points * research_gold,
        "net_search_value": gross - elapsed * research_points * research_gold,
        "basis": "bounded greedy route; marginal new path depth only; empirical prior and uncalibrated income prices",
    }
