"""Compact evaluator-only god-view stat cards for Jev experiments.

These cards are labels/critic inputs produced after the agent plans.  They must
never be installed in a policy observation or ``TurnContext``.
"""
from __future__ import annotations

import hashlib
from collections import Counter

from dominions.arena.jev_evaluation import _canonical
from dominions.arena.jev_shadow import project_request


def build_cards(snapshot, *, focal_nation: int) -> dict:
    province_rows = Counter()
    province_detail = {}
    for province in snapshot.provinces:
        owner = int(province.get("owner") or 0)
        province_rows[(owner, "provinces")] += 1
        province_rows[(owner, "forts")] += int(bool(province.get("has_fort")))
        province_rows[(owner, "labs")] += int(bool(province.get("has_lab")))
        province_rows[(owner, "province_defense")] += int(province.get("defense") or 0)
        province_rows[(owner, "visible_gem_income")] += int(province.get("gem_income") or 0)
        province_detail[int(province["province_id"])] = owner
    force_rows = Counter()
    types: dict[int, Counter] = {}
    positions: dict[int, set[int]] = {}
    for unit in snapshot.units:
        nation = int(unit.get("nation") or 0)
        force_rows[(nation, "units")] += 1
        force_rows[(nation, "commanders")] += int(bool(unit.get("is_commander")))
        force_rows[(nation, "current_hp")] += int(unit.get("current_hp") or 0)
        types.setdefault(nation, Counter())[int(unit.get("type_id") or 0)] += 1
        positions.setdefault(nation, set()).add(int(unit.get("province") or 0))
    nation_state = {int(row["nation"]): dict(row) for row in snapshot.nations}
    # 0 is independents and 1/2 are engine pools, not rival player nations.
    nations = sorted(nation for nation in (
        set(nation_state) | {key[0] for key in province_rows} | {key[0] for key in force_rows})
        if nation >= 3)
    cards = []
    for nation in nations:
        state = nation_state.get(nation, {})
        cards.append({
            "nation": nation, "is_focal": nation == focal_nation,
            "status": state.get("status"), "treasury": state.get("gold"),
            "income": state.get("income"), "research": state.get("research"),
            "dominion": state.get("dominion"), "gem_income": state.get("gem_income"),
            "provinces": province_rows[(nation, "provinces")],
            "forts": province_rows[(nation, "forts")], "labs": province_rows[(nation, "labs")],
            "province_defense_total": province_rows[(nation, "province_defense")],
            "visible_gem_income": province_rows[(nation, "visible_gem_income")],
            "units": force_rows[(nation, "units")],
            "commanders": force_rows[(nation, "commanders")],
            "current_hp_total": force_rows[(nation, "current_hp")],
            "occupied_provinces": len(positions.get(nation, ())),
            "largest_unit_type_groups": [
                {"type_id": type_id, "count": count}
                for type_id, count in types.get(nation, Counter()).most_common(12)
            ],
        })
    score_rows = {}
    for row in snapshot.scores:
        score_rows.setdefault(row["nation_name"], {})[row["section"]] = row["value"]
    return {
        "visibility": "evaluator_only_god_view",
        "turn": snapshot.turn, "focal_nation": focal_nation,
        "board": {"province_count": len(snapshot.provinces),
                  "unit_count": len(snapshot.units),
                  "neutral_provinces": province_rows[(0, "provinces")]},
        "nation_cards": cards, "score_dump": score_rows,
        "source_fingerprint": "sha256:" + hashlib.sha256(_canonical({
            "provinces": snapshot.provinces, "nations": snapshot.nations,
            "units": snapshot.units, "scores": snapshot.scores})).hexdigest(),
        "isolation": "critic input captured after planning; prohibited from policy context",
    }


def card_request(full_request: dict, cards: dict) -> dict:
    """Bind current candidate IDs to a compact god-view critic observation."""
    projected = project_request(full_request)
    return {
        "turn": full_request["turn"], "stage": full_request["stage"],
        "mode": "graph_selector", "previous_plan": full_request.get("previous_plan"),
        "candidates": projected["candidates"], "observation": cards,
        "evaluation_contract": {
            "purpose": "post-decision critic of current harness candidates",
            "policy_eligible": False,
            "full_policy_request_sha256": projected["projection"]["full_request_sha256"],
        },
    }
