"""Run explicit intelligence sensitivity cases in isolated native arenas.

This adapter currently represents Middle Age Ulm attacking on plain terrain with
one generic commander per side. It produces research evidence, not live odds.
"""
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from dominions.arena.battle_arena import Stack, fight, stage


def run(cases, spec, *, enemy_leader, province_defense, db, binary, root, replicates=2, controlled_defender=True):
    """Stage each assumed composition independently and archive every fight.

    No campaign save is accepted. Unweighted cases must not be pooled into a
    win probability. Native labels and participation require downstream review.
    """
    from dominions.gym.env import NativeEngine

    cases = tuple(cases)
    if not cases or type(replicates) is not int or replicates < 1:
        raise ValueError("cases and positive replicate count required")
    if len({(c.turn, c.province, c.nation) for c in cases}) != 1:
        raise ValueError("cases must describe the same current target")
    if type(province_defense) is not int or not 0 <= province_defense <= 125:
        raise ValueError("explicit province defense must be an integer 0..125")
    spec.squad_plan()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    manifest = {
        "cases": [asdict(c) for c in cases], "own_force": asdict(spec),
        "controlled_defender": controlled_defender,
        "enemy_leader": enemy_leader, "province_defense": province_defense, "replicates": replicates,
        "engine_sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
        "gamedata_sha256": hashlib.sha256(Path(db).read_bytes()).hexdigest(),
        "scope": "unweighted sensitivity experiment; not live probabilities",
        "limitations": ["plain terrain", "generic commander equipment and magic",
                        "province defense explicitly assumed; requires native verification", "one commander per side",
                        "generic defender line attack baseline" if controlled_defender else "randomized arena defender defaults"],
    }
    (root / "scenario-inputs.json").write_text(json.dumps(manifest, indent=2))
    rows = []
    engine = NativeEngine(install_dir=Path(binary).parent, binary=Path(binary).name, debug_level=3)
    for index, case in enumerate(cases):
        game = stage(root / f"stage{index}", f"intel_{uuid4().hex[:12]}",
                     Stack("ours", spec.mix, leader=spec.leader_type),
                     Stack("intel defender", list(case.units), leader=enemy_leader,
                           nation=case.nation, stationary=True, province_defense=province_defense,
                           controlled_script=controlled_defender), Path(db), engine=Path(binary))
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in game.iterdir() if p.is_file()}
        for replicate in range(replicates):
            capture = root / f"case{index}_rep{replicate}"
            result = fight(game, Path(db), engine, spec, evidence_dir=capture)
            rows.append({"case": index, "replicate": replicate,
                         "capture": str(capture), "result": asdict(result),
                         "province_defense_audit": audit_province_defense(capture, province_defense),
                         "defender_audit": audit_defender(capture, case, enemy_leader, db),
                         "attacker_audit": audit_attacker(capture, db, asdict(spec))})
            (root / "results.json").write_text(json.dumps(rows, indent=2))
        after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in game.iterdir() if p.is_file()}
        if before != after:
            raise RuntimeError("source arena changed during simulation")
        (root / f"source{index}.json").write_text(json.dumps(before, indent=2))
    from dominions.arena.scenario_results import summarize

    (root / "scenario-summary.json").write_text(json.dumps(summarize(root, db), indent=2))
    return rows


def audit_province_defense(capture, expected):
    """Verify assumed PD against hash-checked native battle evidence, offline only."""
    from dominions.arena.battle_labels import extract
    from dominions.arena.combat_pairs import verified_object

    capture = Path(capture)
    arena = json.loads((capture / "arena.json").read_text())
    if not arena.get("host_completed"):
        return {"verified": False, "expected": expected, "reason": "host incomplete"}
    _, debug = verified_object(capture, arena["post"], "debug")
    battles = [row for row in extract(debug.decode()) if row["province"] == arena["target"]]
    actual = battles[0].get("province_defense") if len(battles) == 1 else None
    return {"verified": actual == expected, "expected": expected, "actual": actual,
            "reason": "native PD matches" if actual == expected else "missing or mismatched native PD"}


def audit_defender(capture, case, enemy_leader, db):
    """Check persistent defender composition, separately from generated PD.

    This deliberately refuses unexplained mounts, summons or shape changes; their
    presence needs an explicit reconstruction rather than headcount adjustment.
    """
    from collections import Counter

    from dominions.arena.combat_pairs import verified_object
    from dominions.formats import decode_2h, trn_battles

    capture = Path(capture)
    arena = json.loads((capture / "arena.json").read_text())
    _, pre = verified_object(capture, arena["pre"], "pre/mid_ulm.trn")
    _, post = verified_object(capture, arena["post"], "post/mid_ulm.trn")
    a, b = map(decode_2h.read_header, (pre, post))
    if a.game_id is None or a.game_id != b.game_id or b.turn != a.turn + 1:
        raise ValueError("battle evidence game or turn mismatch")
    battles = [battle for battle in trn_battles.find_battles(
        post, decode_2h.hp_by_type_from_db(Path(db))) if battle.province == arena["target"]]
    expected = Counter(dict(case.units))
    expected[enemy_leader] += 1
    if len(battles) != 1:
        return {"verified": False, "reason": "requires exactly one target battle"}
    units = [u for u in battles[0].units if u.nation == case.nation]
    actual = Counter(u.type_id for u in units)
    unique = len({u.instance_id for u in units}) == len(units)
    return {"verified": unique and actual == expected, "expected": dict(expected),
            "actual": dict(actual), "unique_identities": unique,
            "scope": "persistent defenders only; generated PD audited separately"}


def audit_attacker(capture, db, expected_spec=None):
    """Match submitted own unit identities to native battle participants."""
    from dominions.agent.perception import perceive
    from dominions.arena.combat_pairs import (
        attack_deployment,
        verified_object,
        verify_participation,
    )
    from dominions.formats import decode_2h, trn_battles

    capture = Path(capture)
    arena = json.loads((capture / "arena.json").read_text())
    pre_path, pre = verified_object(capture, arena["pre"], "pre/mid_ulm.trn")
    _, post = verified_object(capture, arena["post"], "post/mid_ulm.trn")
    _, orders = verified_object(capture, arena["post"], "submitted/mid_ulm.2h")
    a, b, c = map(decode_2h.read_header, (pre, post, orders))
    if (a.game_id is None or not a.game_id == b.game_id == c.game_id
            or b.turn != a.turn + 1 or c.turn != a.turn):
        raise ValueError("submitted force game or turn mismatch")
    obs = perceive(pre_path, Path(db), 60, "mid_ulm")
    deployment = attack_deployment(orders, db, obs, arena["target"])
    battles = [battle for battle in trn_battles.find_battles(
        post, decode_2h.hp_by_type_from_db(Path(db))) if battle.province == arena["target"]]
    if not deployment or len(battles) != 1:
        return {"complete_force_match": False, "reason": "missing force or unique battle"}
    result = verify_participation(deployment, battles[0].units, 60)
    if expected_spec is not None:
        from collections import Counter

        expected = Counter()
        for tid, count in expected_spec["mix"]:
            expected[tid] += count
        expected[expected_spec["leader_type"]] += 1
        actual = Counter(u["type_id"] for u in deployment["units"])
        result["requested_composition_match"] = actual == expected
        result["requested_composition"] = dict(expected)
        result["submitted_composition"] = dict(actual)
    return result
