"""Rebuild offline arena labels from hash-verified sources, keeping fair inputs separate."""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

from dominions.agent.perception import perceive
from dominions.arena.arrival_targets import targets as arrival_targets
from dominions.arena.battle_labels import (
    extract,
    match_player_reports,
    persistent_death_candidates,
    reconcile_persistent_casualties,
    spell_events,
)
from dominions.arena.combat_pairs import (
    attack_deployment,
    pre_action_inputs,
    verified_object,
    verify_participation,
)
from dominions.formats import decode_2h as D
from dominions.formats import trn_battles


def action_context(setup, deployment, target, *, report_index=None):
    """Keep pre-action own scripts separate from post-action execution validation."""
    ids = set(deployment["commanders"]) | set(deployment["resident_commanders"])
    actions = [c for c in setup["submitted"] if c["instance_id"] in ids]
    reports = [b for i, b in enumerate(setup["battles"])
               if b["province"] == target and (report_index is None or i == report_index)]
    comparisons = reports[0]["comparisons"] if len(reports) == 1 else []
    verified = (
        bool(ids)
        and len(actions) == len(ids)
        and {c["instance_id"] for c in actions} == ids
        and len(comparisons) == len(ids)
        and {c["instance_id"] for c in comparisons} == ids
        and all(c["matches"] for c in comparisons)
    )
    return actions, verified


def select_engagement(battles, labels, target, nation):
    """Require one own engagement and an unambiguous native winner join."""
    from collections import Counter

    reports = [dict(province=b.province, sides=dict(Counter(u.nation for u in b.units)))
               for b in battles]
    own = [r for r in match_player_reports(labels, reports, nation) if r["province"] == target]
    if len(own) != 1 or own[0]["status"] != "matched":
        raise ValueError("requires unique own target engagement and winner")
    joined = own[0]
    winner = next(w for w in labels if w["province"] == target
                  and w["start_line"] == joined["start_line"])
    return joined["report_index"], winner


def encounter_context(target, winner, engagements):
    """Teacher-only realized opponent; never infer it from pre-action ownership."""
    defender = winner.get("defender_nation")
    attacker = winner.get("attacker_nation")
    verified = (not winner.get("direction_conflict") and bool(winner.get("direction_line"))
                and type(defender) is int and type(attacker) is int and defender != attacker)
    prior_captures = [w for w in engagements
                      if verified and w.get("province") == winner.get("province")
                      and w.get("winner_line", float("inf")) < winner["start_line"]
                      and w.get("winner_nation") == defender
                      and w.get("attacker_nation") == defender
                      and w.get("defender_nation") == 0
                      and w.get("direction_line") and not w.get("direction_conflict")]
    return {
        "visibility": "teacher_only",
        "observed_owner_before": (target or {}).get("owner"),
        "realized_defender": defender if verified else None,
        "opponent_kind": ("independent" if defender == 0 else "national") if verified else "unknown",
        "prior_independent_capture_by_defender": bool(prior_captures) if verified else None,
        "prior_capture_start_lines": [w["start_line"] for w in prior_captures],
        "basis": "explicit native battle directions and winner chronology; not an arrival probability",
    }


def build(folder, gamedata):
    root = Path(folder)
    manifest = json.loads((root / "arena.json").read_text())
    if not manifest.get("host_completed"):
        raise ValueError("arena host did not complete")
    pre_path, pre = verified_object(root, manifest["post"], "submitted/mid_ulm.trn")
    _, orders = verified_object(root, manifest["post"], "submitted/mid_ulm.2h")
    _, post = verified_object(root, manifest["post"], "post/mid_ulm.trn")
    _, master = verified_object(root, manifest["post"], "post/ftherlnd")
    _, debug = verified_object(root, manifest["post"], "debug")
    a, o, b, m = map(D.read_header, (pre, orders, post, master))
    if (
        a.game_id is None
        or len({a.game_id, o.game_id, b.game_id, m.game_id}) != 1
        or o.turn != a.turn
        or b.turn != a.turn + 1
        or m.turn != b.turn
    ):
        raise ValueError("arena source identity or turn mismatch")
    hp = D.hp_by_type_from_db(Path(gamedata))
    battles = trn_battles.find_battles(post, hp)
    target = int(manifest["target"])
    winners = [w for w in extract(debug.decode()) if w["province"] == target]
    report_index, winner = select_engagement(battles, winners, target, 60)
    battle = battles[report_index]
    observation = perceive(pre_path, gamedata, 60, "mid_ulm")
    inputs = pre_action_inputs(observation, target)
    if inputs["target"] is not None:
        inputs["target"] = dict(inputs["target"])
        if inputs["target"].get("owner") != 60:
            inputs["target"]["defense"] = None  # unvalidated numeric scout field
    deployment = attack_deployment(orders, gamedata, observation, target)
    if deployment is None:
        raise ValueError("no verified pre-visible attack deployment")
    participation = verify_participation(deployment, battle.units, 60)
    from dominions.arena.battle_setup import extract as extract_setup

    actions, execution_verified = action_context(
        extract_setup(orders, post, hp, 60), deployment, target, report_index=report_index
    )
    deployed_ids = {u["instance_id"] for u in deployment["units"]}
    submitted_units = D.unit_records(orders, hp)
    for commander in actions:
        for squad in commander["squads"]:
            squad["unit_ids"] = sorted(
                r.instance_id
                for r in submitted_units
                if r.nation == 60
                and r.instance_id in deployed_ids
                and r.squad_id == squad["squad_id"]
            )
    with sqlite3.connect(gamedata) as con:
        names = {int(i): n for i, n in con.execute("SELECT id,name FROM BaseU")}
    events = persistent_death_candidates(debug.decode(), battles, names)
    casualties = reconcile_persistent_casualties(
        battle, events, D.unit_records(master, hp), start_line=winner["start_line"]
    )
    from dominions.agent.beliefs import combat_capabilities
    from dominions.agent.beliefs.combat_features import FEATURE_SCHEMA, MARCH_RISK_SCHEMA, features

    policy_inputs = {**inputs, "deployment": deployment, "battle_orders": actions}
    rules, rules_hash = combat_capabilities.read_rules(gamedata)
    return dict(
        experimental_march_features={
            "schema": MARCH_RISK_SCHEMA,
            "features": features(policy_inputs, schema=MARCH_RISK_SCHEMA),
            "promotion_allowed": False,
        },
        feature_schema=FEATURE_SCHEMA,
        features=features(policy_inputs, schema=FEATURE_SCHEMA),
        capability_features={
            "schema": combat_capabilities.SCHEMA,
            "rules_snapshot_sha256": rules_hash,
            "features": combat_capabilities.features(policy_inputs, rules),
            "promotion_allowed": False,
        },
        schema=2,
        game_id=a.game_id,
        turn=a.turn,
        split_group=f"game:{a.game_id}",
        inputs=policy_inputs,
        labels={
            "arrival": arrival_targets(participation),
            "winner": winner,
            "target_engagements": winners,
            "encounter": encounter_context(inputs["target"], winner, winners),
            "selected_report_index": report_index,
            "casualties": casualties,
            "spell_events": [
                e
                for e in spell_events(debug.decode(), battles=battles, unit_names=names)
                if e["province"] == target and e["start_line"] == winner["start_line"]
            ],
            "visibility": "teacher_only",
        },
        participation=participation,
        execution_verified=execution_verified,
        training_ready=False,
        sources={
            k: hashlib.sha256(v).hexdigest()
            for k, v in {
                "pre": pre,
                "orders": orders,
                "post": post,
                "master": master,
                "debug": debug,
            }.items()
        },
        limitations=[
            "same source game must stay in one split",
            "generated PD excluded from persistent casualties",
            "label calibration and opponent coverage incomplete",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--gamedata", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    excluded = []
    seen = set()
    for folder in args.captures:
        try:
            row = build(folder, args.gamedata)
            key = tuple(sorted(row["sources"].items()))
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
        except (ValueError, KeyError, OSError) as exc:
            excluded.append(dict(capture=str(folder), reason=str(exc)))
    with args.out.open("x") as stream:
        json.dump(dict(rows=rows, excluded=excluded, training_ready=False), stream, indent=2)
    print(json.dumps(dict(rows=len(rows), excluded=len(excluded))))


if __name__ == "__main__":
    main()
