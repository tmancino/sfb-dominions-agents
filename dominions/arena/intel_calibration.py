"""Offline calibration rows for player-visible defender estimates.

This module joins a turn's fog-limited diary with the following turn's returned
battle message.  It is an audit/data-mining tool only: the following turn is
used for labels and is never part of the feature payload.  Hidden strength is
kept as an unresolved gap; the miner does not label it as stealth, arrivals, or
PD without player-visible evidence.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from dominions.arena.diary import read_record

_ABOUT = re.compile(r"(?:contains about|army is about) ([\d,]+) enemy units", re.I)
_BESIEGING = re.compile(r"besieging enemy army is about ([\d,]+) units", re.I)


def _scout_features(province: dict, turn: int) -> dict:
    reports = [r for r in province.get("scout_message_reports", ()) if r.get("turn") == turn]
    totals = []
    scopes = []
    for report in reports:
        text = str(report.get("text", ""))
        match = _ABOUT.search(text)
        scope = "province_army"
        if match is None:
            match = _BESIEGING.search(text)
            scope = "besieging_army"
        if match:
            totals.append(int(match.group(1).replace(",", "")))
            scopes.append(scope)
    return {
        "scout_report_count": len(reports),
        "scout_report_total": totals[0] if len(totals) == 1 else None,
        "scout_report_scope": scopes[0] if len(scopes) == 1 else None,
        "scout_report_text": reports[0].get("text") if len(reports) == 1 else None,
        "scout_report_ambiguous": len(totals) != 1 and bool(totals),
        "fort_visible": province.get("has_fort"),
        "besieging_report": any("besieging" in str(r.get("text", "")).lower() for r in reports),
    }


def _visible_target(obs: dict, target: int) -> dict:
    units = [
        u
        for u in obs.get("units", ())
        if u.get("province") == target
        and u.get("nation") not in (None, obs.get("nation_id"))
        and u.get("current_hp", 0) > 0
    ]
    sightings = [
        s
        for s in obs.get("sightings", ())
        if s.get("province") == target
        and s.get("nation") not in (None, obs.get("nation_id"))
        and s.get("count", 0) > 0
    ]
    return {
        "visible_enemy_units": len(units),
        "visible_enemy_commanders": sum(bool(u.get("is_commander")) for u in units),
        "visible_enemy_sighting_count": sum(int(s.get("count", 0)) for s in sightings),
        "visible_enemy_sighting_commanders": sum(
            int(s.get("count", 0)) for s in sightings if s.get("is_commander") is True
        ),
        "visible_enemy_types": sorted({int(u["type_id"]) for u in units if "type_id" in u}),
        "visible_enemy_sighting_types": sorted(
            {int(s["type_id"]) for s in sightings if "type_id" in s}
        ),
    }


def _adjacent_visible(obs: dict, target: int) -> dict:
    province = next((p for p in obs.get("provinces", ()) if p.get("province_id") == target), {})
    adjacent = set(province.get("neighbours") or ())
    units = [
        u
        for u in obs.get("units", ())
        if u.get("province") in adjacent
        and u.get("nation") not in (None, obs.get("nation_id"))
        and u.get("current_hp", 0) > 0
    ]
    sightings = [
        s
        for s in obs.get("sightings", ())
        if s.get("province") in adjacent
        and s.get("nation") not in (None, obs.get("nation_id"))
        and s.get("count", 0) > 0
    ]
    return {
        "adjacent_visible_enemy_units": len(units),
        "adjacent_visible_enemy_sightings": sum(int(s.get("count", 0)) for s in sightings),
        "adjacent_visible_enemy_provinces": sorted(
            {int(u["province"]) for u in units} | {int(s["province"]) for s in sightings}
        ),
    }


def _counts(summary: dict, side: str) -> tuple[int, int]:
    soldiers = commanders = 0
    for roles in (summary.get("counts_by_type", {}).get(side, {}) or {}).values():
        soldiers += int((roles.get("soldiers") or {}).get("total", 0))
        commanders += int((roles.get("commanders") or {}).get("total", 0))
    return soldiers, commanders


def _battle_candidates(record: dict, target: int) -> list[dict]:
    out = []
    for message in record.get("observation", {}).get("messages", ()):
        summary = message.get("battle_summary") or {}
        replay = summary.get("replay") or {}
        if (
            summary.get("decoded")
            and replay.get("province_id") == target
            and replay.get("attacker_nation") == record.get("observation", {}).get("nation_id")
            and replay.get("defender_nation")
            not in (None, record.get("observation", {}).get("nation_id"))
        ):
            out.append(summary)
    return out


def _prediction_rows(record: dict) -> list[dict]:
    planning = record.get("planning", {})
    rows = planning.get("deployment_assessments") or []
    if rows:
        return [r for r in rows if r.get("status") == "priced" and r.get("target") is not None]
    return [
        r
        for r in record.get("beliefs", {}).get("belief_attack_option", ())
        if r.get("p_win") is not None and r.get("to_province") is not None
    ]


def mine_records(records: dict[int, dict]) -> list[dict]:
    """Join consecutive turn records keyed by turn, excluding ambiguous battles."""
    rows = []
    for turn, record in sorted(records.items()):
        after = records.get(turn + 1)
        if after is None:
            continue
        obs = record.get("observation", {})
        for prediction in _prediction_rows(record):
            target = prediction.get("target", prediction.get("to_province"))
            try:
                target = int(target)
            except (TypeError, ValueError):
                continue
            battles = _battle_candidates(after, target)
            if len(battles) != 1:
                continue
            # Keep only a prediction whose source commander actually had an
            # applied move to this target. This avoids training on rejected plans.
            source = prediction.get("source", prediction.get("from_province"))
            applied = record.get("execution", {}).get("applied", ())
            if source is not None:
                own = {
                    u.get("instance_id"): u
                    for u in obs.get("units", ())
                    if u.get("nation") == obs.get("nation_id")
                }
                moved = any(
                    o.get("method") == "move"
                    and o.get("args", {}).get("destination") == target
                    and own.get(o.get("commander_iid"), {}).get("province") == source
                    for o in applied
                )
                if not moved:
                    continue
            province = next(
                (p for p in obs.get("provinces", ()) if p.get("province_id") == target), {}
            )
            summary = battles[0]
            soldiers, commanders = _counts(summary, "defender")
            visible = _visible_target(obs, target)
            scout = _scout_features(province, turn)
            adjacent = _adjacent_visible(obs, target)
            lower = max(visible["visible_enemy_units"], visible["visible_enemy_sighting_count"], 0)
            rows.append(
                {
                    "schema": 1,
                    "turn": turn,
                    "label_turn": turn + 1,
                    "source": source,
                    "target": target,
                    "prediction_p_win": prediction.get("p_win"),
                    "prediction_model": prediction.get("model"),
                    **scout,
                    **visible,
                    **adjacent,
                    "visible_enemy_lower_bound": lower,
                    "actual_defender_soldiers": soldiers,
                    "actual_defender_commanders": commanders,
                    "unexplained_defender_soldiers": max(0, soldiers - lower),
                    "unexplained_defender_commanders": commanders,
                    "gap_status": "unresolved_hidden_or_unobserved_strength",
                    "label_basis": "next-turn decoded player battle message",
                }
            )
    return rows


def mine_review(review: str | Path, output: str | Path | None = None) -> list[dict]:
    paths = sorted(Path(review).glob("turn_*/diary.json"))
    records = {read_record(p)["turn"]: read_record(p) for p in paths}
    rows = mine_records(records)
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    return rows


__all__ = ["mine_records", "mine_review"]
