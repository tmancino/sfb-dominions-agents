"""Evidence-gated summaries of native scenario experiments, never live odds."""
import json
from pathlib import Path

from dominions.arena.battle_labels import extract
from dominions.arena.combat_pairs import verified_object
from dominions.arena.intel_arena import audit_attacker, audit_defender, audit_province_defense
from dominions.arena.intel_scenarios import EnemyScenario
from dominions.arena.scenario_casualties import reproduce as reproduce_casualties
from dominions.arena.scenario_scripts import audit as audit_scripts
from dominions.formats.decode_2h import read_header


def summarize(root, db):
    root = Path(root).resolve()
    inputs = json.loads((root / "scenario-inputs.json").read_text())
    results = json.loads((root / "results.json").read_text())
    cases = [EnemyScenario(**case) for case in inputs["cases"]]
    groups = [{"case": i, "wins": 0, "battles": 0, "source_games": set(), "excluded": [], "casualty_samples": []}
              for i in range(len(cases))]
    seen = set()
    for row in results:
        group = groups[row["case"]]
        capture = Path(row["capture"]).resolve()
        if root not in capture.parents:
            raise ValueError("capture outside experiment")
        if capture in seen:
            raise ValueError("duplicate capture would inflate sample count")
        seen.add(capture)
        try:
            case = cases[row["case"]]
            from dominions.arena.multi_force import leadership_preflight

            leadership_preflight([{'leader_type': inputs['enemy_leader'],
                                   'squads': [{'mix': list(case.units)}]}], db)
            if not audit_province_defense(capture, inputs["province_defense"])["verified"]:
                raise ValueError("province defense mismatch")
            if not audit_defender(capture, case, inputs["enemy_leader"], db)["verified"]:
                raise ValueError("defender composition mismatch")
            attacker = audit_attacker(capture, db, inputs["own_force"])
            if not attacker.get("requested_composition_match"):
                raise ValueError("requested attacker composition mismatch")
            if not attacker["complete_force_match"]:
                raise ValueError("attacker participation mismatch")
            if not audit_scripts(capture, inputs["own_force"], db)["verified"]:
                raise ValueError("requested battle setup mismatch")
            if inputs.get("controlled_defender"):
                from dominions.arena.defender_script import audit as audit_defender_script
                from dominions.arena.game_factory import NATION_IDS

                nation_file = next(k for k, v in NATION_IDS.items() if v == case.nation)
                if not audit_defender_script(capture, db, nation_file, case.nation)["verified"]:
                    raise ValueError("controlled defender script mismatch")
            arena = json.loads((capture / "arena.json").read_text())
            _, debug = verified_object(capture, arena["post"], "debug")
            _, pre = verified_object(capture, arena["pre"], "pre/mid_ulm.trn")
            labels = [x for x in extract(debug.decode()) if x["province"] == arena["target"]]
            if len(labels) != 1 or labels[0].get("attacker_nation") != 60 or labels[0].get("defender_nation") != case.nation:
                raise ValueError("native battle direction not verified")
            winner = labels[0]["winner_nation"]
            if winner not in (60, case.nation):
                raise ValueError("native winner not one of expected nations")
            casualties = reproduce_casualties(capture, db)
            group["casualty_samples"].append({"capture": str(capture), **casualties})
            group["wins"] += winner == 60
            group["battles"] += 1
            group["source_games"].add(read_header(pre).game_id)
        except (ValueError, KeyError, OSError) as exc:
            group["excluded"].append({"capture": str(capture), "reason": str(exc)})
    for group in groups:
        group["source_games"] = sorted(group["source_games"])
        group["observed_win_fraction"] = group["wins"] / group["battles"] if group["battles"] else None
    return {"cases": groups, "live_ready": False,
            "scope": "Unweighted scenario samples; repeated clones are clustered by source game. No calibrated probability or casualty forecast."}
