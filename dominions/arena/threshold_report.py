"""Evaluate accepted campaign attacks against next-turn territorial outcomes.

Occupation is not a battle-winner label and cannot calibrate battle probabilities.
"""

import json
from pathlib import Path

from dominions.arena.diary import read_record


def attack_rows(diary):
    pre = diary["observation"]
    post = (diary.get("outcome") or {}).get("observation")
    if not post or post["turn"] != pre["turn"] + 1 or post["nation_id"] != pre["nation_id"]:
        return []
    nation = pre["nation_id"]
    rows = []
    for a in diary.get("planning", {}).get("deployment_assessments", []):
        if a.get("decision") != "accept" or a.get("status") != "priced":
            continue
        target = a["target"]
        before = [p for p in pre["provinces"] if p["province_id"] == target]
        after = [p for p in post["provinces"] if p["province_id"] == target]
        if len(before) != 1 or before[0].get("owner") == nation:
            continue
        occupied = (
            (after[0].get("owner") == nation)
            if len(after) == 1 and after[0].get("owner") is not None
            else None
        )
        expected = set(a.get("commanders") or [])
        survivors = {
            u["instance_id"]
            for u in post.get("units", [])
            if u.get("nation") == nation and u.get("current_hp", 0) > 0
        }
        leadership = {
            "expected": sorted(expected),
            "observed_alive": sorted(expected & survivors),
            "unaccounted_for": sorted(expected - survivors),
            "absence_is_death": False,
        }
        rows.append(
            {
                "turn": pre["turn"],
                "source": a["source"],
                "target": target,
                "predicted_battle_win": a["p_win"],
                "expected_loss_troops": a.get("expected_loss_troops"),
                "troops": a.get("troops"),
                "occupied_next_turn": occupied,
                "battle_winner_verified": False,
                "commander_survival": leadership,
                "model": a.get("model"),
            }
        )
    return rows


def report(work, *, through_turn=None):
    work = Path(work)
    manifest = json.loads((work / "run_manifest.json").read_text())
    rows = []
    completed = 0
    for p in sorted((work / "review").glob("turn_*/diary.json")):
        diary = read_record(p)
        if through_turn is not None and diary["observation"]["turn"] > through_turn:
            continue
        if (diary.get("outcome") or {}).get("observation"):
            completed += 1
        rows.extend(attack_rows(diary))
    return {
        "schema": 1,
        "board_id": manifest["board_id"],
        "through_turn": through_turn,
        "completed_diaries": completed,
        "attacks": rows,
        "accepted_attacks": len(rows),
        "occupied_next_turn": sum(r["occupied_next_turn"] is True for r in rows),
        "unknown_occupation": sum(r["occupied_next_turn"] is None for r in rows),
        "calibration_valid": False,
        "scope": "territorial outcome, not battle win rate",
    }
