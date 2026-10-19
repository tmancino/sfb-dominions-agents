"""Select a bounded, evidence-labelled subset of throne objectives.

This is a planning helper only.  It never authorizes an attack or substitutes for
the military lane's current combat estimate.  In particular, owning a throne
province is not treated as proof that the site has been claimed: claim evidence is
the church lane's native type-0 outcome message.
"""
from __future__ import annotations

from collections import deque


def _required(obs, ascension: dict | None) -> int | None:
    for value in (
        (obs.game_settings or {}).get("thrones_required"),
        (ascension or {}).get("points_needed"),
    ):
        if type(value) is int and value > 0:
            return value
    return None


def _route_length(obs, starts: list[int], destination: int, nation: int) -> int | None:
    """Friendly movement distance; combat/capture is deliberately not inferred."""
    provinces = {int(p["province_id"]): p for p in obs.provinces}
    if destination not in provinces:
        return None
    if provinces[destination].get("owner") != nation:
        return None
    starts = [s for s in starts if s in provinces and provinces[s].get("owner") == nation]
    q = deque((s, 0) for s in starts)
    seen = set(starts)
    while q:
        pid, distance = q.popleft()
        if pid == destination:
            return distance
        for nxt in provinces[pid].get("neighbours", ()):
            nxt = int(nxt)
            if nxt in seen:
                continue
            row = provinces.get(nxt, {})
            if row.get("owner") == nation and not row.get("under_siege"):
                seen.add(nxt)
                q.append((nxt, distance + 1))
    return None


def select(obs, ascension: dict | None = None, claimed_sites=()) -> dict:
    """Return enough visible points for the current required AP, if known.

    The result distinguishes verified claimed sites from merely owned sites and
    foreign sites.  Foreign sites can be selected as capture objectives, but the
    result carries ``combat_required`` and no combat probability.
    """
    nation = obs.nation_id
    required = _required(obs, ascension)
    claimed = {int(x) for x in claimed_sites}
    points_held = (ascension or {}).get("points_held")
    if type(points_held) is not int:
        points_held = None
    gap = None if required is None or points_held is None else max(0, required - points_held)
    provinces = {int(p["province_id"]): p for p in obs.provinces}
    candidates = []
    for raw_pid, throne in (obs.thrones or {}).items():
        pid = int(raw_pid)
        if not isinstance(throne, dict) or throne.get("site_id") is None:
            continue
        site_id = int(throne["site_id"])
        level = int(throne.get("level", 0))
        site = provinces.get(pid, {})
        if level <= 0 or (site_id in claimed and site.get("owner") == nation):
            continue
        owner = site.get("owner")
        owned = owner == nation
        distance = None
        if owned:
            starts = [int(u["province"]) for u in obs.units
                      if u.get("nation") == nation and u.get("is_commander")
                      and u.get("current_hp", 0) > 0 and u.get("province") is not None]
            distance = _route_length(obs, starts, pid, nation)
        province_value = site.get("province_value", site.get("value", 0))
        candidates.append({
            "province": pid, "site_id": site_id, "level": level,
            "owner": owner, "owned": owned,
            "claim_status": "unverified_owned" if owned else "capture_required",
            "distance": distance, "combat_required": not owned,
            "under_siege": bool(site.get("under_siege")),
            "feasible_movement": distance is not None,
            "province_value": province_value if type(province_value) in (int, float) else 0,
        })
    # Prefer higher points, then an already-owned reachable site, then shortest route.
    candidates.sort(key=lambda c: (-c["level"], -c["province_value"], not c["owned"], not c["feasible_movement"],
                                   c["distance"] if c["distance"] is not None else 10**9,
                                   c["province"]))
    selected = []
    total = 0
    if gap is not None and gap > 0:
        for candidate in candidates:
            selected.append(candidate)
            total += candidate["level"]
            if total >= gap:
                break
    return {
        "required_points": required,
        "verified_points_held": points_held,
        "points_gap": gap,
        "selected": selected,
        "selected_points": total,
        "meets_required": gap == 0 or (gap is not None and total >= gap and bool(selected)
                                        and all(c["owned"] and c["feasible_movement"] for c in selected)),
        "status": "ready" if gap == 0 or (gap is not None and total >= gap and bool(selected)
                                           and all(c["owned"] and c["feasible_movement"] for c in selected)) else
                  "unknown_setup_or_score" if gap is None else "insufficient_visible_points",
        "combat_go_no_go": "delegated_to_military",
    }
