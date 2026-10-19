"""What a province can PRODUCE in a turn -- the cap on what the economy may queue there.

User 2026-09-05: "You must check all resources, gold, recruitment points etc. to not over run."
Gold is read from the treasury; a province's resources and recruit points are NOT decoded from
the turn file yet (agent/beliefs/treasury.py names both as open). So the cap is LEARNED: each
turn the lane records which of our units are new in each province and what they cost in
resources and recruit points (the engine only delivers what the province's production allowed),
and delivered volume provides a lower bound, not the province's capacity. Before the first delivery a
prior (a lever) stands in. A learned cap is honest about what it is: `basis` says "prior" or
"measured over N turns". The day the fields are decoded, `capacity` reads them and the learning
becomes a cross-check.
"""
from __future__ import annotations

import math

from dominions.agent.types import Lane, Observation, TurnContext

#: Prior capacity of a fort province per turn, before any delivery is measured (levers).
#: Measured 2026-09-05 on the h002 capital: 189-309 resources of units delivered a turn.
PRIOR_FORT_RESOURCES = 150.0
PRIOR_FORT_RP = 30.0
#: A plain owned province produces far less than the capital's fort.
PRIOR_PROVINCE_RESOURCES = 30.0
PRIOR_PROVINCE_RP = 10.0
MEMORY_KEY = "production"


def record(obs: Observation, ctx: TurnContext, costs: dict[int, dict[str, float]]) -> None:
    """Track consecutive-turn arrivals as an estimate; recruitment origin is not verified."""
    mem = ctx.remember(Lane.ECONOMY) if hasattr(ctx, "remember") else ctx.memory.setdefault(Lane.ECONOMY, {})
    prod = mem.setdefault(MEMORY_KEY, {"seen": {}, "delivered": {}})
    previous_turn = prod.get("seen_turn")
    if previous_turn is not None and obs.turn <= previous_turn:
        return  # Replanning or an old snapshot must not rewrite the baseline.
    seen_before: dict = prod["seen"]
    now = {int(u["instance_id"]): (int(u["type_id"]), int(u.get("province") or 0))
           for u in obs.units if u.get("nation") == obs.nation_id}
    if seen_before and previous_turn == obs.turn - 1:
        by_prov: dict[int, dict[str, float]] = {}
        for iid, (tid, pid) in now.items():
            if iid in seen_before:
                continue
            c = costs.get(tid) or {}
            d = by_prov.setdefault(pid, {"resources": 0.0, "rp": 0.0, "n": 0})
            d["resources"] += float(c.get("resources", 0.0))
            d["rp"] += float(c.get("rp", 0.0))
            d["n"] += 1
        for pid, d in by_prov.items():
            if d["n"] == 0:
                continue
            hist = prod["delivered"].setdefault(str(pid), {"turns": 0, "resources": 0.0, "rp": 0.0})
            hist["turns"] += 1
            hist["resources"] += d["resources"]
            hist["rp"] += d["rp"]
    prod["seen"] = now
    prod["seen_turn"] = obs.turn



# Legacy capital-only prior still consumed by Treasury; not a decoded fort level.
CAPITAL_FORT_LEVEL = 3

def capacity(ctx: TurnContext, province_id: int | None, *, fort: bool,
             prior_resources: float | None = None, prior_rp: float | None = None, obs: Observation | None = None,
             experimental_neighbor_resources: float = 0.0) -> dict:
    """{"resources", "rp", "basis"} this province can deliver in a turn. Recruit points are
    COMPUTED (formats/province_stats: the manual's rule on the decoded population and Order
    scale, verified on nine provinces 2026-09-05) whenever the province's population is
    known; resources are not a stored field and stay learned."""
    known = None
    rp_basis = "; recruit points prior"
    if obs is not None and province_id is not None:
        from dominions.formats import province_stats as PS
        prov = next((p for p in obs.provinces if p.get("province_id") == province_id), None)
        if prov and prov.get("population") is not None:
            order = int((prov.get("scales") or {}).get("order", 0) or 0)
            # A completed-fort flag does not identify its level. Only explicit
            # current province evidence can justify the fort recruitment bonus.
            level = prov.get("fort_level") if fort else 0
            if isinstance(level, int) and not isinstance(level, bool) and level in PS.FORT_RP_BONUS:
                known = PS.recruit_points(int(prov["population"]), order, level)
                rp_basis = "; recruit points computed"
            elif fort and "order" in (prov.get("scales") or {}):
                known = PS.recruit_points(int(prov["population"]), order, 0)
                rp_basis = "; base recruitment lower bound; fort bonus uncredited"
    prior_r = prior_resources if prior_resources is not None else (PRIOR_FORT_RESOURCES if fort else PRIOR_PROVINCE_RESOURCES)
    if not math.isfinite(experimental_neighbor_resources) or experimental_neighbor_resources < 0:
        raise ValueError("neighbor resource prior must be nonnegative")
    if experimental_neighbor_resources and fort and obs is not None:
        provinces = {p['province_id']: p for p in obs.provinces}
        site = provinces.get(province_id, {})
        eligible = [provinces[n] for n in set(site.get('neighbours', [])) if n in provinces
                    and site.get('owner') == obs.nation_id
                    and provinces[n].get('owner') == obs.nation_id
                    and provinces[n].get('has_fort') is False
                    and isinstance(provinces[n].get('terrain'), int)
                    and not (provinces[n]['terrain'] & 4)]
        prior_r += len(eligible) * experimental_neighbor_resources
        rp_basis += "; experimental owned-neighbor resource prior; not decoded capacity"
    prior_p = prior_rp if prior_rp is not None else (PRIOR_FORT_RP if fort else PRIOR_PROVINCE_RP)
    mem = (ctx.memory.get(Lane.ECONOMY) or {}).get(MEMORY_KEY) or {}
    hist = (mem.get("delivered") or {}).get(str(province_id)) if province_id is not None else None
    if hist and hist.get("turns"):
        n = int(hist["turns"])
        # Under-filled recruitment does not measure a resource ceiling.
        # Do not ratchet capacity below its prior merely because demand was low.
        return {"resources": max(prior_r, hist["resources"] / n), "rp": float(known) if known is not None else max(prior_p, hist["rp"] / n),
                "basis": f"resources estimate: prior floor and observed arrival estimate over {n} turn(s); recruitment origin and delivery lower bound unverified" + rp_basis}
    return {"resources": float(prior_r), "rp": float(known) if known is not None else float(prior_p),
            "basis": "resources prior" + rp_basis}
