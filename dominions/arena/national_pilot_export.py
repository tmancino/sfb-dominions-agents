"""Export verified national native battles with independently masked targets.

Submitted spell slots are intent features; this exporter does not claim they were cast.
"""

import hashlib
import json
from pathlib import Path

import torch
from dominions.agent.perception import perceive
from dominions.arena.combat_pairs import verified_object
from dominions.arena.graph_targets import encode
from dominions.arena.live_graph_features import Encoder
from dominions.arena.matrix_labels import national_targets
from dominions.arena.multi_runner import verify
from dominions.formats import decode_2h, trn_battles
from dominions.formats.message_battles import summaries
from dominions.formats.trn_messages import read_messages


def export(corpus_audit, gamedata, reference, checkpoint, output):
    audit_path = Path(corpus_audit).resolve()
    DB = Path(gamedata)
    OUT = Path(output)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    vocabulary = ck["vocabulary"]
    encoder = Encoder(DB, Path(reference))
    rows = []
    refused = []
    audit = json.loads(audit_path.read_text())
    hp = decode_2h.hp_by_type_from_db(DB)
    for ar in audit["rows"]:
        try:
            capture = Path(ar["capture"])
            record = json.loads((capture / "multi-arena.json").read_text())
            verification_path = capture / "verification.json"
            if (
                hashlib.sha256(verification_path.read_bytes()).hexdigest()
                != ar["verification_sha256"]
            ):
                raise ValueError("corpus audit verification digest mismatch")
            report = verify(capture, DB)
            checks = [
                report[k] for k in ("identities_match", "requested_mapping_match", "scripts_match")
            ]
            checks += [
                report["opponent"][k]
                for k in (
                    "groups_match",
                    "base_leadership_valid",
                    "controlled_script_match",
                    "composition_match",
                    "direction_match",
                )
            ]
            if not all(checks):
                raise ValueError("native national setup verification failed")
            prepath, pre = verified_object(capture, record["pre"], "pre/mid_ulm.trn")
            _, post = verified_object(capture, record["post"], "post/mid_ulm.trn")
            h = decode_2h.read_header(pre)
            battles = [
                b for b in trn_battles.find_battles(post, hp) if b.province == record["target"]
            ]
            if len(battles) != 1:
                raise ValueError("unique target battle required")
            battle = battles[0]
            tables = summaries(post, read_messages(post, 60)["messages"])
            ss = [
                s
                for s in tables.values()
                if s.get("replay", {}).get("province_id") == record["target"]
            ]
            if len(ss) != 1:
                raise ValueError("unique target summary required")
            winner = report["opponent"]["winner_nation"]
            labels = national_targets(ss[0], winner)
            if ar.get("battle_won") is not (winner == 60):
                raise ValueError("corpus audit winner label contradicts native verification")
            # Cross-check designed soldier denominators before enabling their heads.
            requested = sum(
                n for r in record["requested"] for s in r["squads"] for _, n in s["mix"]
            )
            staged = json.loads(verified_object(capture, record["pre"], "pre/arena_stage.json")[1])[
                "theirs"
            ]
            defender = sum(n for _, n in staged["units"])
            if ss[0]["counts"]["attacker"]["soldiers"].get("total") != requested:
                labels["target_masks"]["attacker_soldier_losses"] = False
                labels["unresolved"]["attacker_soldier_losses"] = {
                    "reason": "design denominator mismatch"
                }
            if ss[0]["counts"]["defender"]["soldiers"].get("total") != defender:
                labels["target_masks"]["defender_soldier_losses"] = False
                labels["unresolved"]["defender_soldier_losses"] = {
                    "reason": "design denominator mismatch"
                }
            obs = perceive(prepath, DB, 60, "mid_ulm")
            own = {u["instance_id"]: u for u in obs.units}
            commanders = {(c.nation, c.instance_id): c for c in battle.commanders}
            leader = {}
            for c in battle.commanders:
                for s in c.squads:
                    leader[(c.nation, s.squad_id)] = c.instance_id
            bound = {
                p["commander_id"]: (p, r)
                for p, r in zip(record["bound_plans"], record["requested"])
            }
            dmount = {int(k): v for k, v in report.get("defender_mount_links", {}).items()}
            units = []
            rawcmd = []
            for c in battle.commanders:
                setup = {
                    "instance_id": c.instance_id,
                    "nation": c.nation,
                    "order": c.order,
                    "target": c.target,
                    "x": c.x,
                    "y": c.y,
                    "squads": [
                        {
                            "squad_id": s.squad_id,
                            "order": s.order,
                            "target": s.target,
                            "formation": s.formation,
                            "x": s.x,
                            "y": s.y,
                        }
                        for s in c.squads
                    ],
                }
                if c.nation == 60 and c.instance_id in bound:
                    setup["specific_spell_slots"] = {
                        i: v for i, v in enumerate(bound[c.instance_id][1].get("spells", []))
                    }
                rawcmd.append(setup)
            setups = {(c["nation"], c["instance_id"]): c for c in rawcmd}
            squads = {(c["nation"], s["squad_id"]): s for c in rawcmd for s in c["squads"]}
            for u in battle.units:
                if u.nation not in (60, 57):
                    raise ValueError(f"unexpected battle participant nation: {u.nation}")
                side = 0 if u.nation == 60 else 1
                base = dict(own.get(u.instance_id, {}))
                base.update(
                    instance_id=u.instance_id,
                    type_id=u.type_id,
                    turn=h.turn,
                    current_hp=u.hp,
                    full_hp=hp[u.type_id],
                    is_commander=(u.nation, u.instance_id) in commanders,
                    squad_id=u.squad_id,
                )
                if u.nation == 57 and u.instance_id in dmount:
                    base.update(is_mount=True, rider_iid=dmount[u.instance_id])
                cid = leader.get((u.nation, u.squad_id))
                base["leader_id"] = cid
                node = encoder.node(
                    base,
                    side=side,
                    turn=h.turn,
                    vocabulary=vocabulary,
                    commander_setup=setups.get((u.nation, u.instance_id))
                    if base["is_commander"]
                    else setups.get((u.nation, cid)),
                    squad_setup=squads.get((u.nation, u.squad_id)),
                )
                units.append(node)
            row = {
                "capture": str(capture),
                "split_group": record["source_hashes"]["ftherlnd"],
                "source_state": record["source_hashes"]["ftherlnd"],
                "source_group": "v6c",
                "source_sha256": record["source_hashes"]["ftherlnd"],
                "battle_won": winner == 60,
                "target": labels["target"],
                "target_masks": labels["target_masks"],
                "unresolved_targets": labels["unresolved"],
                "units": units,
                "raw_commanders": rawcmd,
                "training_ready": True,
                "admission_scope": "national 60 attacker vs57 defender; native winner and independently masked two-sided compact counts",
                "feature_limitations": [
                    "experience/equipment/current paths remain explicit unknown unless present in pre observation",
                    "mount edges only where native link decoded",
                    "spell slots are submitted intent; cast occurrence unproven",
                ],
            }
            row["encoded_target"] = encode(row)
            rows.append(row)
        except Exception as e:
            refused.append(
                {
                    "index": ar["index"],
                    "capture": ar["capture"],
                    "reason": f"{type(e).__name__}: {e}",
                }
            )
    result = {
        "rows": rows,
        "refused": refused,
        "counts": {
            "rows": len(rows),
            "refused": len(refused),
            "groups": len({r["split_group"] for r in rows}),
            "wins": sum(r["battle_won"] for r in rows),
        },
        "scope": "development-only national native graph export; no promotion",
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["counts"]), "refused", refused[:3])
    return result


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus-audit", required=True)
    p.add_argument("--gamedata", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    export(a.corpus_audit, a.gamedata, a.reference, a.checkpoint, a.output)


if __name__ == "__main__":
    main()
