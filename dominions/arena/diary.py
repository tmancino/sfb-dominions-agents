"""Per-turn policy evidence and bounded drill-down, without resolver-state access.

Run ``python -m dominions.arena.diary RUN/review --turn 12 --lane military``.
These records contain the observation supplied to the policy, not ftherlnd.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path

from dominions.arena.snapshot_store import read_snapshot, write_snapshot


def plain(value):
    if is_dataclass(value):
        return plain(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k.value if isinstance(k, Enum) else k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported diary value: {type(value).__name__}")


def belief_snapshot(store, turn):
    """Latest known row per entity, retaining its original observation age.

    A tracker need not refresh an entity every turn. Restricting to the current
    turn would erase stale intelligence which the policy can still consult.
    Future rows are excluded when replaying an earlier decision.
    """
    result = {}
    for name, spec in sorted(store.tables.items()):
        if not name.startswith("belief_"):
            continue
        latest = {}
        for row in store.read(name):
            if row["turn"] > turn:
                continue
            key = tuple(row[k] for k in spec.key)
            if key not in latest or row["turn"] > latest[key]["turn"]:
                latest[key] = row
        result[name] = plain(list(latest.values()))
    return result


def write_decision(folder, observation, context, synthesis):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    store = context.features.get("beliefs")
    beliefs = belief_snapshot(store, observation.turn) if store is not None else {}
    record = {
        "beliefs": beliefs,
        "schema_version": 1,
        "visibility": "policy_observation",
        "turn": observation.turn,
        "observation": plain(observation),
        "lanes": plain(context.lane_results),
        "planning": {
            k: plain(context.features[k])
            for k in (
                "leader_mission_allocation",
                "execution_monitor",
                "research_policy",
                "research_marginal_value",
                "execution_feedback",
                "stalled_moves",
                "mercenary_mission_candidates",
                "mercenary_investment_options",
                "probability_coverage",
                "leader_threat_evidence",
                "province_defense_estimates",
                "dominion_targets",
                "known_blessing_checks",
                "church",
                "trajectory",
                "throne_portfolio",
                "fort_coverage",
                "fort_capacity_demand",
                "fort_capacity_pressure",
                "production_site_selection",
                "fort_investment",
                "fort_investments",
                "fort_investment_census",
                # Why a fort with gold in hand got no laboratory is otherwise
                # unanswerable from a stored game: the census names the refusal
                # per site, and the fort one beside it has been read for exactly
                # that purpose since PR #1440.
                "lab_investment_census",
                "fort_released_researchers",
                "magic_strategy_candidates",
                "nation_magic_plan",
                "magic_research_agenda",
                "ritual_investment_assessments",
                "ritual_investment_portfolio",
                "summon_booster_portfolio",
                "mage_recruitment_choice",
                "mage_recruitment_values",
                "site_search_attempts",
                "site_search_payoffs",
                "site_search_graph_candidates",
                "site_search_remote_candidates",
                "effective_leadership",
                "native_combat_setup",
                "independent_recruitment_lines",
                "magic_recipe_options",
                "mage_support_evaluations",
                "siege_mage_assessments",
                "magic_recipe_completion_candidates",
                "magic_recipe_selection",
                "magic_graph_rule_validation",
                "knight_party_options",
                "expansion_force_candidates",
                "expansion_force_plan",
                "joint_site_recruitment",
                "commander_recruitment_points",
                "demand",
                "last_turn",
                "adviser",
                "joint_recruitment",
                "visible_force_exposure",
                "threats",
                "events",
                "led_squads",
                "deployment_assessments",
                "siege_deployment_assessments",
                "siege_diagnostics",
            )
            if k in context.features
        },
        "execution": {
            "applied": plain(synthesis.applied),
            "rejected": [
                {"order": plain(order), "reason": reason} for order, reason in synthesis.rejected
            ],
        },
        "outcome": None,
    }
    _write(folder / "diary.json", record)
    return record


def read_record(path):
    """Read a complete diary, resolving shared entries or legacy plain JSON."""
    return read_snapshot(Path(path))


def _write(path, record):
    write_snapshot(Path(path), record)


def troop_assignments(record):
    """Commander assignment after applied musters, keyed by own unit instance ID."""
    before = record["observation"]
    own = {
        u["instance_id"]: u
        for u in before.get("units", [])
        if u.get("nation") == before.get("nation_id")
    }
    led = record.get("planning", {}).get("led_squads") or {}
    assignments = {}
    for commander, squads in led.items():
        for iid, unit in own.items():
            if unit.get("squad_id") is not None and unit["squad_id"] in squads:
                assignments[iid] = int(commander)
    for order in record.get("execution", {}).get("applied", []):
        if order["method"] == "muster":
            for iid in order["args"].get("unit_ids", []):
                if iid in own:
                    assignments[iid] = order["commander_iid"]
    return assignments


def movement_outcomes(record, observation):
    """Corroborate arrivals using our next observation, never infer why a move failed."""
    before = record["observation"]
    after = plain(observation)
    evidence = []
    assigned = troop_assignments(record)
    for order in record["execution"]["applied"]:
        if order["method"] not in ("move", "sneak"):
            continue
        iid = order["commander_iid"]
        origin = [
            u
            for u in before.get("units", [])
            if u.get("instance_id") == iid and u.get("nation") == before.get("nation_id")
        ]
        current = [
            u
            for u in after.get("units", [])
            if u.get("instance_id") == iid and u.get("nation") == before.get("nation_id")
        ]
        row = {
            "commander_iid": iid,
            "method": order["method"],
            "destination": order["args"]["destination"],
            "status": "inconclusive",
        }
        if after.get("turn") != before.get("turn", record["turn"]) + 1:
            row["reason"] = "no immediate next-turn observation"
        elif len(origin) != 1 or len(current) != 1:
            row["reason"] = "commander absent or ambiguous; death and execution are unproven"
        else:
            row.update(origin=origin[0]["province"], observed_province=current[0]["province"])
            if (
                current[0]["province"] == row["destination"]
                and origin[0]["province"] != row["destination"]
            ):
                row["status"] = "arrival_observed"
            elif current[0]["province"] == origin[0]["province"]:
                row["status"] = "remained_at_origin"
            else:
                row["status"] = "elsewhere_observed"
        led = record.get("planning", {}).get("led_squads") or {}
        squads = led.get(str(iid), led.get(iid))
        if (
            squads is not None
            and len(origin) == 1
            and after.get("turn") == before.get("turn", record["turn"]) + 1
        ):
            expected = {
                u["instance_id"]
                for u in before.get("units", [])
                if u.get("nation") == before.get("nation_id")
                and u.get("province") == origin[0]["province"]
                and (u.get("instance_id") == iid or assigned.get(u["instance_id"]) == iid)
            }
            arrived, elsewhere, unknown = [], [], []
            for member in sorted(expected):
                matches = [
                    u
                    for u in after.get("units", [])
                    if u.get("instance_id") == member and u.get("nation") == before.get("nation_id")
                ]
                if len(matches) != 1:
                    unknown.append(member)
                elif matches[0].get("province") == row["destination"]:
                    arrived.append(member)
                else:
                    elsewhere.append(member)
            row["force"] = {
                "expected_ids": sorted(expected),
                "at_destination": arrived,
                "elsewhere": elsewhere,
                "unknown": unknown,
                "basis": "pre-turn squads plus applied musters; absence is not death",
            }
        evidence.append(row)
    return evidence


def attach_outcome(folder, observation, *, terminated, truncated, reward, battle_setup=None):
    path = Path(folder) / "diary.json"
    record = read_record(path)
    if observation.turn <= record["turn"] and not terminated:
        raise ValueError("outcome must advance the decision turn unless terminal")
    record["outcome"] = {
        "observation": plain(observation),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "reward": plain(reward),
        "movement": movement_outcomes(record, observation),
    }
    if battle_setup is not None:
        record["outcome"]["battle_setup"] = plain(battle_setup)
    _write(path, record)


def inspect(review, turn, lane=None, rejected=False, belief=None):
    record = read_record(Path(review) / f"turn_{turn:03d}" / "diary.json")
    if belief is not None:
        if belief not in record["beliefs"]:
            raise ValueError(f"belief table {belief!r} absent")
        return record["beliefs"][belief]
    if lane is not None:
        if lane not in record["lanes"]:
            raise ValueError(f"lane {lane!r} absent; available: {sorted(record['lanes'])}")
        return record["lanes"][lane]
    if rejected:
        return record["execution"]["rejected"]
    return record


def overview(review):
    """Compact measured activity; missing outcomes never become successes."""
    from collections import Counter

    methods, map_orders, rejections = Counter(), Counter(), Counter()
    movement = Counter()
    lane_plans = {}
    pending, turns = [], []
    for path in sorted(Path(review).glob("turn_*/diary.json")):
        record = read_record(path)
        turns.append(record["turn"])
        if record["outcome"] is None:
            pending.append(record["turn"])
        for result in (record.get("outcome") or {}).get("movement", []):
            movement[result["status"]] += 1
        for order in record["execution"]["applied"]:
            methods[order["method"]] += 1
            if order["method"] == "set_map_order":
                map_orders[str(order["args"].get("order_code"))] += 1
        for rejected in record["execution"]["rejected"]:
            rejections[rejected["reason"]] += 1
        for lane, result in record["lanes"].items():
            alternatives = (result.get("proposal") or {}).get("alternatives", [])
            if alternatives:
                lane_plans[lane] = {"turn": record["turn"], "plan": alternatives[0].get("plan")}
    return {
        "turns": len(turns),
        "last_turn": max(turns) if turns else None,
        "pending_outcomes": pending,
        "applied_methods": dict(methods),
        "map_order_counts": dict(map_orders),
        "rejections": dict(rejections),
        "movement_outcomes": dict(movement),
        "latest_first_proposals": lane_plans,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("--turn", type=int)
    parser.add_argument("--overview", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--lane")
    group.add_argument("--belief")
    group.add_argument("--rejected", action="store_true")
    args = parser.parse_args()
    if args.overview:
        if args.turn is not None or args.lane or args.rejected or args.belief:
            parser.error("--overview cannot be combined with turn selectors")
        result = overview(args.review)
    else:
        if args.turn is None:
            parser.error("--turn or --overview is required")
        result = inspect(args.review, args.turn, args.lane, args.rejected, args.belief)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
