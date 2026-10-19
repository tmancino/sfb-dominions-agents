"""Conditional transit of an idle nonholy mage to an active siege.

This module deliberately does not price a spell buff or a battle win.  The caller
must provide current-turn conditional siege improvement evidence; without it no
candidate is returned.
"""
from __future__ import annotations

import json
import math
from collections import deque

from dominions.agent import value as V
from dominions.agent.deployment_planning import committed_commanders
from dominions.agent.mage_support import alternatives as mage_alternatives
from dominions.agent.movement import refusal
from dominions.agent.types import Alternative, ProposedOrder, Reason


def _route(obs, ctx, unit, start: int, target: int):
    own = {p["province_id"]: p for p in obs.provinces if p.get("owner") == obs.nation_id}
    if start not in own or target not in own:
        return None
    threats = set(ctx.features.get("threats") or ())
    routes = {start: [start]}
    queue = deque([start])
    while queue:
        here = queue.popleft()
        for nxt in sorted(own[here].get("neighbours") or ()):
            if nxt in routes or nxt not in own or (nxt != target and nxt in threats):
                continue
            if refusal([unit], own[here], own[nxt], ctx.features.get("movement_traits") or {}):
                continue
            routes[nxt] = routes[here] + [nxt]
            queue.append(nxt)
    return routes.get(target)


def _improvement(evidence, iid):
    if isinstance(evidence, dict):
        row = evidence.get(iid, evidence.get(str(iid), evidence))
        if isinstance(row, dict):
            amount = row.get("improvement", row.get("benefit", row.get("value")))
        else:
            amount = row
    else:
        amount = evidence
    return float(amount) if type(amount) in (int, float) and math.isfinite(float(amount)) else None


def _belief_rows(obs, ctx):
    store = ctx.features.get("beliefs")
    if store is None:
        return []
    return list(store.read("belief_mage", turn=obs.turn))


def _departure_allowed(obs, ctx, unit):
    """Fail closed when local unassigned troops need leadership evidence."""
    local = [u for u in obs.units
             if u.get("nation") == obs.nation_id
             and u.get("province") == unit.get("province")
             and not u.get("is_commander") and not u.get("is_mount")
             and u.get("current_hp", 0) > 0
             and u.get("squad_id") is None]
    if not local:
        return True
    evidence = ctx.features.get("recruitment_leadership") or {}
    if evidence.get("turn") != obs.turn:
        return False
    from dominions.agent.recruit_leadership_context import current_inputs
    from dominions.agent.recruit_leadership_gate import authorize
    departure = [dict(method=o.method, commander_iid=o.commander_iid, args=o.args)
                 for result in ctx.lane_results.values() for o in result.chosen_orders()]
    departure += [{"method": "move", "commander_iid": unit.get("instance_id"),
                  "args": {"destination": None}}]
    leaders, existing = current_inputs(
        obs, departure, capacities=evidence.get("capacities", {}),
        requirements_by_type=evidence.get("requirements_by_type", {}),
        led_squads=ctx.features.get("led_squads"),
    )
    return bool(authorize(unit.get("province"), obs.turn, leaders,
                          existing.get(unit.get("province"), []), [])[
        "allowed"])


def proposals(obs, ctx, province: int, *, assessment_for=None,
              research_gold: float = 8.0, absent_turns: int = 3,
                 siege_commanders=()):
    """Return local/one-hop transit alternatives for eligible current-turn mages.

    ``assessment_for`` is called only after a mage passes current eligibility
    and route checks.  It receives ``(unit, travel_turns)`` and must return
    current-turn evidence containing ``benefit`` (or ``improvement``), plus a
    nonempty ``basis``.  There is no fallback forecast: missing or stale
    evidence produces no candidate.
    """
    if assessment_for is None:
        return []
    if research_gold < 0 or type(absent_turns) is not int or absent_turns < 1:
        raise ValueError("research_gold must be nonnegative and absent_turns positive")
    available = ctx.features.get("orderable")
    if available is None:
        return []
    units = {u.get("instance_id"): u for u in obs.units
             if u.get("nation") == obs.nation_id}
    busy = set(committed_commanders(ctx, province))
    busy |= {i for p in (obs.nation_state or {}).get("fort_projects", [])
             for i in p.get("builder_ids", [])}
    busy |= set(ctx.features.get("protected_unit_ids") or ())
    busy |= set(ctx.features.get("departure_leadership_conflicts") or
                ctx.features.get("leadership_conflicts") or ())
    busy |= set(siege_commanders)
    led = ctx.features.get("led_squads") or {}
    rows = []
    eligible = []
    for mage in _belief_rows(obs, ctx):
        if mage.get("turn") != obs.turn:
            continue
        iid = mage.get("instance_id")
        unit = units.get(iid)
        if (iid not in available or iid in busy or unit is None
                or unit.get("current_hp", 0) <= 0 or unit.get("is_commander") is not True):
            continue
        paths = mage.get("paths") or {}
        if isinstance(paths, str):
            paths = json.loads(paths or "{}")
        if paths.get("H", 0) or not any(paths.get(k, 0) > 0 for k in "FAWESDNGB"):
            continue
        squads = led.get(iid, led.get(str(iid), []))
        if any(u.get("province") == unit.get("province") and u.get("squad_id") in squads
               and not u.get("is_commander") and not u.get("is_mount")
               for u in obs.units):
            continue
        if not _departure_allowed(obs, ctx, unit):
            continue
        start = unit.get("province")
        path = _route(obs, ctx, unit, start, province)
        if not path:
            continue
        offers = mage_alternatives(obs, [iid], [], research_gold=research_gold,
                                   absent_turns=absent_turns,
                                   research_bonuses={iid: mage.get("research_bonus", 0) or 0})
        if not offers:
            continue
        offer = offers[0]
        travel_turns = max(0, len(path) - 1)
        points = float(offer["research_points"])
        lab = any(p.get("province_id") == start and p.get("has_lab") is True
                  for p in obs.provinces)
        research_cost = points * research_gold * max(absent_turns, travel_turns) if lab else 0.0
        eligible.append((travel_turns, research_cost, iid, unit, path, paths))
    # Spend the bounded forecast budget on nearby support first, breaking ties
    # by observed research opportunity cost, never database insertion order.
    for travel_turns, research_cost, iid, unit, path, paths in sorted(
            eligible, key=lambda row: row[:3]):
        start = unit.get("province")
        evidence = None
        if assessment_for is not None:
            evidence = assessment_for(unit, travel_turns)
            if not isinstance(evidence, dict):
                continue
            if evidence.get("turn") != obs.turn:
                continue
            if evidence.get("commander") != iid or evidence.get("province") != province:
                continue
            if not str(evidence.get("basis") or "").strip():
                continue
            iid_improvement = _improvement(evidence, iid)
        if iid_improvement is None:
            continue
        net = iid_improvement - research_cost
        if net <= 0:
            continue
        destination = path[1] if travel_turns else None
        basis = (f"conditional siege support for mage {iid}; supplied improvement {iid_improvement:.1f}"
                 f" minus research opportunity {research_cost:.1f}; no spell-buff credit")
        valuation = V.value(ctx, net, "force", basis, turns=max(1, travel_turns), changes={})
        order = (ProposedOrder("move", iid, {"destination": destination}, valuation=valuation)
                 if destination is not None else
                 ProposedOrder("set_map_order", iid, {"order_code": 0, "arg": 0},
                               valuation=valuation))
        rows.append(Alternative(
            orders=[order], plan=f"mage {iid} toward siege {province}",
            score=net, horizon=max(1, travel_turns), features={
                "mission": "siege mage support", "mage": iid, "from": start,
                "to": province, "route": path, "travel_turns": travel_turns,
                "assessment_improvement": iid_improvement,
                "assessment_evidence": evidence,
                "assessment": evidence,
                "research_cost": research_cost, "conditional": True,
                "spell_buff_claimed": False,
                "requires_siege_coupling": True,
            }, trace=[Reason("conditional siege mage support", {
                "mage": iid, "paths": paths, "route": path,
                "assessment_improvement": iid_improvement,
                "assessment_evidence": evidence,
                "research_cost": research_cost,
            }, "transit/local support proposed; no combat spell benefit inferred")],
        ))
    return sorted(rows, key=lambda a: (-float(a.score or 0), a.features["mage"]))


# Existing lane code calls the generic name; preserve that API while exposing
# the callback-oriented contract to the live siege supplier.
alternatives = proposals
