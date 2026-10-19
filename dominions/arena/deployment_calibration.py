"""Strict, offline calibration labels for planned deployment assessments.

This audit joins a policy assessment to the *applied* move and the next
turn's native battle report.  It deliberately does not use province
ownership as a battle label.  Rows that cannot be joined without guessing
are retained as exclusions with a reason.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from dominions.arena.snapshot_store import read_snapshot


def _native_battle(record, target):
    observation = record.get("outcome", {}).get("observation", {})
    battles = [b for b in observation.get("battles", [])
               if b.get("province") == target]
    messages = [m for m in observation.get("messages", [])
                if (m.get("battle_summary") or {}).get("replay", {}).get(
                    "province_id") == target]
    if len(battles) != 1:
        return None, "native battle summary is missing or ambiguous"
    if len(messages) != 1:
        return None, "native battle message is missing or ambiguous"
    message = messages[0]
    outcome = message.get("battle_outcome")
    replay = (message.get("battle_summary") or {}).get("replay") or {}
    if not outcome:
        return None, "native message has no explicit battle-result label"
    return {"battle": battles[0], "message": message, "outcome": outcome,
            "replay": replay,
            # The diary's battle object carries the compact roster table;
            # its count totals are attached to the replay-linked message.
            "counts": (message.get("battle_summary") or {}).get("counts") or
                      battles[0].get("counts") or {}}, None


def _applied_move(record, commanders, target):
    applied = record.get("execution", {}).get("applied", [])
    moves = {
        int(a["commander_iid"]): a for a in applied
        if a.get("method") == "move" and a.get("commander_iid") is not None
        and isinstance(a.get("args"), dict)
        and a["args"].get("destination") == target
    }
    missing = sorted(set(commanders) - set(moves))
    wrong = sorted(i for i in commanders
                   if i in {a.get("commander_iid") for a in applied
                            if a.get("method") == "move"}
                   and i not in moves)
    if missing:
        return None, f"predicted commanders were not applied to target: {missing}"
    if wrong:
        return None, f"predicted commanders were applied to another target: {wrong}"
    return moves, None


def _audit_assessment(record, assessment, index):
    pre = record.get("observation", {})
    units = {int(u["instance_id"]): u for u in pre.get("units", [])
             if u.get("instance_id") is not None}
    target = assessment.get("target")
    source = assessment.get("source")
    commanders = [int(i) for i in assessment.get("commanders", [])]
    unit_ids = [int(i) for i in assessment.get("unit_ids", [])]
    if not commanders or not unit_ids:
        return None, {"assessment": index, "reason": "assessment has no force identities"}
    missing = sorted(set(unit_ids) - set(units))
    if missing:
        return None, {"assessment": index, "reason": "predicted units absent from pre-action observation",
                      "missing_unit_ids": missing}
    own_nations = {units[i].get("nation") for i in unit_ids}
    if len(own_nations) != 1 or None in own_nations:
        return None, {"assessment": index, "reason": "predicted force has ambiguous nation identity",
                      "nations": sorted(str(n) for n in own_nations)}
    nation = next(iter(own_nations))
    if any(units[i].get("province") != source for i in unit_ids):
        return None, {"assessment": index, "reason": "predicted force is not co-located at source"}
    if any(i not in units or not units[i].get("is_commander") or units[i].get("nation") != nation
           for i in commanders):
        return None, {"assessment": index, "reason": "commander identity/nation validation failed"}
    moves, reason = _applied_move(record, commanders, target)
    if reason:
        return None, {"assessment": index, "reason": reason}
    linked, reason = _native_battle(record, target)
    if reason:
        return None, {"assessment": index, "reason": reason}
    battle, message, outcome, replay = (linked["battle"], linked["message"],
                                         linked["outcome"], linked["replay"])
    if replay.get("attacker_nation") != nation or outcome.get("observer_side") != "attacker":
        return None, {"assessment": index, "reason": "native replay/result is not this force's attack",
                      "attacker_nation": replay.get("attacker_nation"), "nation": nation}
    battle_commanders = {int(c["instance_id"]) for c in battle.get("commanders", [])
                         if c.get("nation") == nation and c.get("instance_id") is not None}
    if not set(commanders) <= battle_commanders:
        return None, {"assessment": index, "reason": "predicted commanders absent from native battle",
                      "missing_commanders": sorted(set(commanders) - battle_commanders)}
    counts = linked["counts"].get("attacker", {})
    actual_soldiers = (counts.get("soldiers") or {}).get("total")
    actual_commanders = (counts.get("commanders") or {}).get("total")
    predicted_soldiers = assessment.get("soldiers")
    predicted_commanders = len(commanders)
    if actual_soldiers != predicted_soldiers or actual_commanders != predicted_commanders:
        return None, {"assessment": index, "reason": "native compact force counts differ from prediction",
                      "predicted_soldiers": predicted_soldiers,
                      "actual_soldiers": actual_soldiers,
                      "predicted_commanders": predicted_commanders,
                      "actual_commanders": actual_commanders}
    probability = assessment.get("p_win")
    if not isinstance(probability, (int, float)) or not math.isfinite(probability) or not 0 <= probability <= 1:
        return None, {"assessment": index, "reason": "invalid predicted probability"}
    if outcome.get("winner_side") not in {"attacker", "defender"}:
        return None, {"assessment": index, "reason": "native winner side is unknown"}
    return {
        "turn": record.get("turn"), "source": source, "target": target,
        "nation": nation, "commanders": sorted(commanders),
        "predicted_soldiers": predicted_soldiers,
        "actual_soldiers": actual_soldiers,
        "predicted_commanders": predicted_commanders,
        "actual_commanders": actual_commanders,
        "p_win": float(probability),
        "battle_won": outcome["winner_side"] == "attacker",
        "native_result_text": outcome.get("result_text"),
        "native_message_index": message.get("index"),
        "native_replay_seed": replay.get("seed"),
        "applied_move_commanders": sorted(moves),
        "basis": "applied move + native replay-linked battle summary + explicit native result",
    }, None


def audit_record(record):
    """Return accepted rows and explicit exclusions for one diary record."""
    before = record.get("observation") or {}
    after = (record.get("outcome") or {}).get("observation") or {}
    turn = before.get("turn")
    if type(turn) is not int or after.get("turn") != turn + 1:
        return {"turn": record.get("turn"), "rows": [], "excluded": [
            {"reason": "next-turn outcome unavailable or nonconsecutive"}]}
    rows, excluded = [], []
    for index, assessment in enumerate(record.get("planning", {}).get("deployment_assessments", [])):
        row, exclusion = _audit_assessment(record, assessment, index)
        (rows if row is not None else excluded).append(row if row is not None else exclusion)
    return {"turn": record.get("turn"), "rows": rows, "excluded": excluded}


def audit_directory(review_dir):
    review_dir = Path(review_dir)
    result = {"review_dir": str(review_dir), "rows": [], "excluded": [], "turns": []}
    for path in sorted(review_dir.glob("turn_*/diary.json")):
        record = read_snapshot(path)
        audited = audit_record(record)
        result["turns"].append(audited["turn"])
        result["rows"].extend(audited["rows"])
        result["excluded"].extend([{**e, "turn": audited["turn"]} for e in audited["excluded"]])
    if result["rows"]:
        brier = sum((r["p_win"] - float(r["battle_won"])) ** 2 for r in result["rows"]) / len(result["rows"])
        result["brier"] = brier
        result["observed_win_rate"] = sum(r["battle_won"] for r in result["rows"]) / len(result["rows"])
    else:
        result["brier"] = None
        result["observed_win_rate"] = None
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("review_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = audit_directory(args.review_dir)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
