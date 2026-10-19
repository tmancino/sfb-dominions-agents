"""Verified archive pairing for offline combat research; no live-policy resolver access."""

import hashlib
import json
from pathlib import Path

from dominions.agent.perception import perceive
from dominions.arena.battle_labels import extract, match_player_reports
from dominions.formats.decode_2h import read_header


def verified_object(root, manifest, key):
    entry = manifest["sources"][key]
    path = (root / entry["object"]).resolve()
    if root.resolve() not in path.parents:
        raise ValueError("archive object outside capture root")
    data = path.read_bytes()
    if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError("archive object integrity mismatch")
    return path, data



def message_target(observation, province, pre_owner):
    """Next-turn outcome labels; never merge these into pre-action inputs.

    Require unique province battle and known beginning-of-turn defender. Multiple
    fights in one province remain excluded rather than guessing their sequence.
    """
    candidates = [m for m in observation.messages
                  if (m.get("battle_summary") or {}).get("replay", {}).get("province_id") == province]
    if len(candidates) != 1:
        return {"decoded": False, "reason": "requires unique province battle message"}
    message = candidates[0]
    outcome = message.get("battle_outcome") or {}
    summary = message.get("battle_summary") or {}
    replay = summary.get("replay") or {}
    if not summary.get("decoded") or outcome.get("report_turn") != observation.turn:
        return {"decoded": False, "reason": "requires current result and decoded summary"}
    if type(pre_owner) is not int or replay.get("defender_nation") != pre_owner:
        return {"decoded": False, "reason": "beginning-of-turn defender ownership unverified"}
    role = "defender" if pre_owner == observation.nation_id else "attacker"
    winner = outcome.get("winner_side")
    if (outcome.get("observer_side") != role
            or replay.get(f"{role}_nation") != observation.nation_id
            or winner not in ("attacker", "defender")):
        return {"decoded": False, "reason": "message roles disagree with pre-action ownership"}
    return {"decoded": True, "winner_nation": replay[f"{winner}_nation"],
            "counts": summary["counts"], "replay": replay,
            "context": summary.get("context"),
            "observer_retains_fortress": outcome.get("observer_retains_fortress"),
            "province_owner_after": outcome.get("province_owner_after"),
            "message_index": message.get("index"), "report_turn": observation.turn,
            "visibility": "post-action target only",
            "basis": "explicit native result, replay-linked summary and pre-action ownership"}


def build(capture_dir, gamedata_db, nation_file, nation_id):
    root = Path(capture_dir)
    report = json.loads((root / "capture.json").read_text())
    if not report.get("advanced") or report.get("error") or report.get("returncode") != 0:
        raise ValueError("capture did not verify a successful host")
    pre_path, pre = verified_object(root, report["pre"], f"pre/{nation_file}.trn")
    post_path, post = verified_object(root, report["post"], f"post/{nation_file}.trn")
    _, master = verified_object(root, report["pre"], "pre/ftherlnd")
    _, debug = verified_object(root, report["post"], "debug")
    a, b, m = map(read_header, (pre, post, master))
    if a.game_id is None or not a.game_id == b.game_id == m.game_id or a.turn != m.turn:
        raise ValueError("player and master game identity mismatch")
    if b.turn != a.turn + 1 or report["pre_turn"] != a.turn or report["post_turn"] != b.turn:
        raise ValueError("capture turn mismatch")
    _, orders = verified_object(root, report["pre"], f"pre/{nation_file}.2h")
    order_header = read_header(orders)
    if order_header.game_id != a.game_id or order_header.turn != a.turn:
        raise ValueError("submitted order identity mismatch")
    before = perceive(pre_path, gamedata_db, nation_id, nation_file)
    after = perceive(post_path, gamedata_db, nation_id, nation_file)
    from dominions.formats import decode_2h, trn_battles

    raw_battles = trn_battles.find_battles(post, decode_2h.hp_by_type_from_db(Path(gamedata_db)))
    matched = match_player_reports(extract(debug.decode()), after.battles, nation_id)
    rows = []
    for label in matched:
        if label["status"] != "matched":
            continue
        province = label["province"]
        target_owner = next(
            (p.get("owner") for p in before.provinces if p["province_id"] == province), None
        )
        deployment = attack_deployment(
            orders, gamedata_db, before, province, defense=target_owner == nation_id
        )
        raw = [b for b in raw_battles if b.province == province]
        participation = (
            verify_participation(deployment, raw[0].units, nation_id)
            if deployment and len(raw) == 1
            else None
        )
        rows.append(
            dict(
                game_id=a.game_id,
                turn=a.turn,
                nation=nation_id,
                province=province,
                inputs={**pre_action_inputs(before, province), "deployment": deployment},
                participation=participation,
                message_target=message_target(after, province, target_owner),
                label=label,
                pre_sha256=hashlib.sha256(pre).hexdigest(),
                post_sha256=hashlib.sha256(post).hexdigest(),
                orders_sha256=hashlib.sha256(orders).hexdigest(),
                debug_sha256=hashlib.sha256(debug).hexdigest(),
                training_ready=False,
                missing_validation=[
                    "action-conditioned deployed force",
                    "dataset split",
                    "label parser coverage",
                ],
            )
        )
    return rows


def attack_deployment(orders, gamedata_db, observation, target, *, defense=False):
    """Decode submitted marching squads; return only matching pre-visible own units."""
    import struct

    from dominions.formats import decode_2h as D

    records = D.unit_records(orders, D.hp_by_type_from_db(Path(gamedata_db)))
    commanders = D.find_commanders(orders, records)
    own = {
        u["instance_id"]: u for u in observation.units if u.get("nation") == observation.nation_id
    }
    moving = [
        c
        for c in commanders
        if c.instance_id in own
        and orders[c.offset + D.MOVE_ORDER_TYPE] == 1
        and struct.unpack_from("<H", orders, c.offset + D.MOVE_DEST)[0] == target
    ]
    if not moving and not defense:
        return None
    resident = [
        c
        for c in commanders
        if c.instance_id in own
        and own[c.instance_id]["province"] == target
        and orders[c.offset + D.MOVE_ORDER_TYPE] in ({0, 3, 4} if defense else {0})
    ]
    participants = moving + resident
    ids = {c.instance_id for c in participants}
    squads = {s.squad_id for c in participants for s in c.squads}
    origins = {own[c.instance_id]["province"] for c in participants}
    member_ids = ids | {
        r.instance_id
        for r in records
        if r.nation == observation.nation_id
        and r.province in origins
        and r.squad_id in squads
        and r.instance_id in own
    }
    if defense:
        commander_ids = {c.instance_id for c in commanders}
        member_ids |= {
            r.instance_id
            for r in records
            if r.nation == observation.nation_id
            and r.province == target
            and r.squad_id is None
            and r.instance_id not in commander_ids
            and r.instance_id in own
        }
    mount_types = D.mount_types_from_db(gamedata_db)
    pairs = D.mount_pairs(orders, records, mount_types)
    mounts = {r.instance_id for r in records if r.type_id in mount_types}
    selected_riders = member_ids - mounts
    member_ids = selected_riders | {
        m for m in mounts if pairs.get(m) in selected_riders and m in own
    }
    return {
        "kind": "defense" if defense else "attack",
        "commanders": sorted(c.instance_id for c in moving),
        "resident_commanders": sorted(c.instance_id for c in resident),
        "origins": sorted(origins),
        "units": [own[i] for i in sorted(member_ids)],
        "basis": "submitted moves; resident hold, or own-province patrol/research; assigned squads and own-province garrison; pre-visible attributes; generated province defense excluded",
        "execution_verified": False,
    }


def verify_participation(deployment, battle_units, nation_id):
    """Validate participant identities and types; absence gives no casualty label."""
    from collections import Counter

    expected = {u["instance_id"]: u["type_id"] for u in deployment["units"]}
    own = [u for u in battle_units if u.nation == nation_id]
    counts = Counter(u.instance_id for u in own)
    observed = {u.instance_id: u.type_id for u in own}
    missing = sorted(set(expected) - set(observed))
    changed = sorted(i for i in expected.keys() & observed.keys() if expected[i] != observed[i])
    duplicates = sorted(i for i, n in counts.items() if n != 1)
    extra = sorted(set(observed) - set(expected))
    return {
        "complete_force_match": bool(expected) and not (missing or changed or duplicates or extra),
        "expected_participants_verified": bool(expected) and not (missing or changed or duplicates),
        "missing_unknown": missing,
        "type_mismatches": changed,
        "duplicate_ids": duplicates,
        "extra_participants": extra,
        "basis": "post-battle participant identities only; not survivor or casualty labels",
    }


def pre_action_inputs(observation, province):
    """Own roster and visible enemy context only; unknown attackers stay unknown."""
    from dominions.agent.contested_target import assess

    target = next((p for p in observation.provinces if p["province_id"] == province), None)
    nearby = {province} | set((target or {}).get("neighbours") or [])
    sightings = [
        u
        for u in observation.units
        if u.get("nation") != observation.nation_id and u.get("province") in nearby
    ]
    # Perception exposes enemy records as aggregate sightings, not own-roster units.
    aggregate_sightings = [
        dict(s)
        for s in getattr(observation, "sightings", [])
        if s.get("nation") != observation.nation_id and s.get("province") in nearby
    ]
    owner = (target or {}).get("owner")
    role = (
        "defense"
        if owner == observation.nation_id
        else ("attack" if owner is not None else "unknown")
    )
    return {
        "turn": getattr(observation, "turn", None),
        "own_units": [u for u in observation.units if u.get("nation") == observation.nation_id],
        "target": target,
        "role": role,
        "garrison_report": observation.garrisons.get(province, {}),
        "visible_enemy_units": sightings,
        "visible_enemy_sightings": aggregate_sightings,
        "contested_target": (
            assess(observation, province) if getattr(observation, "turn", None) is not None else None
        ),
        "enemy_context_basis": "pre-action target and adjacent unit sightings; absence is not zero enemy strength",
    }
