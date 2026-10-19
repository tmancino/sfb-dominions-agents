"""Export hash-checked native pilot graphs with explicit field masks.

The pilot captures contain a useful winner label and native initial rosters.
This exporter joins only fields decoded from the archived pre-host ``.trn``.
Unknown fields remain masked; zero is never used as a substitute for missing
experience or casualty targets.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from dominions.arena.battle_labels import extract as extract_winners
from dominions.arena.graph_targets import encode
from dominions.formats import decode_2h as D
from dominions.formats import trn_commanders as TC

HEADS = (
    "attacker_win",
    "attacker_soldier_losses",
    "defender_soldier_losses",
    "attacker_commander_losses",
    "defender_commander_losses",
)


def _index_unique(rows, *, label: str) -> dict[tuple, dict]:
    """Index audit rows without allowing last-write-wins provenance."""
    indexed = {}
    for row in rows:
        key = (row["case"], row["variant"])
        if key in indexed:
            raise ValueError(f"duplicate {label} row for {key}")
        indexed[key] = row
    return indexed


def _source_dir(capture: Path) -> Path:
    candidates = sorted(capture.glob("scriptpilot*/"))
    candidates += sorted(capture.glob("stage/*")) + sorted(capture.parent.glob("stage/*"))
    for candidate in candidates:
        if (candidate / "mid_ulm.trn").is_file() and (candidate / "mid_ulm.2h").is_file():
            return candidate
    raise ValueError(f"native stage source missing from {capture}")


def _add_native_features(unit: dict, record, *, equipment_known: bool,
                         equipment_count: int = 0) -> None:
    features = unit["features"]
    current = float(record.current_hp) if record is not None else 0.0
    full = float(record.full_hp) if record is not None else 0.0
    known = record is not None
    features.update({
        "native:type_id": float(record.type_id) if record is not None else 0.0,
        "native:type_id:unknown": int(not known),
        "native:current_hp": current,
        "native:current_hp:unknown": int(not known),
        "native:full_hp": full,
        "native:full_hp:unknown": int(not known),
        # The decoder's +40 field is deliberately not exported as XP: its
        # semantics are unproven. The value is a masked placeholder only.
        "native:experience": 0.0,
        "native:experience:unknown": 1,
        "native:equipment_known": int(equipment_known),
        "native:equipment_count": float(equipment_count) if equipment_known else 0.0,
        "native:equipment_count:unknown": int(not equipment_known),
    })


def export(input_json: str | Path, field_audit_json: str | Path,
           roster_audit_json: str | Path, gamedata: str | Path,
           output_json: str | Path, *, source_graph_json: str | Path) -> dict:
    """Write an immutable supervised winner dataset from the eight captures.

    The input rows are the existing graph rows. Their graph topology and
    identity provenance are retained byte-for-byte except for the additional
    explicitly named native features. Only ``attacker_win`` is supervised;
    all casualty heads remain masked because no complete defender loss source
    exists in these captures.
    """
    source = json.loads(Path(input_json).read_text())
    graph_bytes = Path(source_graph_json).read_bytes()
    graph_source = json.loads(graph_bytes)
    fields = json.loads(Path(field_audit_json).read_text())
    rosters = json.loads(Path(roster_audit_json).read_text())
    if fields.get("source_graph_sha256") not in (None, source.get("source_graph_sha256")):
        raise ValueError("field audit does not match graph source hash")
    if source.get("source_graph_sha256") != rosters.get("source_graph_sha256"):
        raise ValueError("roster audit does not match graph source hash")
    graph_hash = hashlib.sha256(graph_bytes).hexdigest()
    if graph_hash != source.get("source_graph_sha256"):
        raise ValueError("input graph hash does not match declared source lineage")
    source_rows = _index_unique(graph_source.get("rows", []), label="source graph")
    field_rows = _index_unique(
        ({**r, "case": f"case{r['case']:03d}"} if type(r["case"]) is int else r
         for r in fields["cases"]), label="field audit")
    roster_rows = _index_unique(rosters["rows"], label="roster audit")
    hp = D.hp_by_type_from_db(Path(gamedata))
    input_rows = _index_unique(source["rows"], label="derived input")
    rows = []
    for original in source["rows"]:
        key = (original["case"], original["variant"])
        audit = field_rows.get(key)
        roster = roster_rows.get(key)
        if audit is None or roster is None or not roster.get("roster_match"):
            raise ValueError(f"missing verified native audit for {key}")
        original_graph = source_rows.get(key)
        if original_graph is None:
            raise ValueError(f"graph source row missing for {key}")
        # The derived input may add audit metadata, but its graph identity,
        # topology, and pre-augmentation features must remain byte-equivalent
        # to the hash-checked source graph.
        derived_input = input_rows[key]
        for field in ("units", "graph"):
            if original_graph.get(field) != derived_input.get(field):
                raise ValueError(f"derived graph drift for {key}: {field}")
        capture = Path(original["capture"])
        stage = _source_dir(capture)
        trn_path = stage / "mid_ulm.trn"
        trn = trn_path.read_bytes()
        digest = hashlib.sha256(trn).hexdigest()
        expected = audit["source_files"]["mid_ulm.trn"]["sha256"]
        if digest != expected:
            raise ValueError(f"pre-host source hash mismatch for {key}")
        records = {r.instance_id: r for r in D.unit_records(trn, hp)}
        commanders = {c.instance_id: c for c in TC.read_commanders(trn, gamedata,
                                                                    records=list(records.values()))}
        row = json.loads(json.dumps(original))
        for unit in row["units"]:
            record = records.get(unit["id"])
            if record is not None:
                expected_nation = 60 if unit["side"] == 0 else 0
                if record.nation != expected_nation:
                    raise ValueError(f"side/nation mismatch for {key} unit {unit['id']}")
            # Equipment is proven empty only for commander details decoded in
            # the archived native source. Unknown soldiers/defenders stay masked.
            commander = commanders.get(unit["id"])
            equipment_known = commander is not None and commander.detail_offset is not None
            _add_native_features(
                unit,
                record,
                equipment_known=equipment_known,
                equipment_count=len(commander.items) if commander is not None else 0,
            )
        feature_names = list(row["units"][0]["features"])
        if any(list(unit["features"]) != feature_names for unit in row["units"]):
            raise ValueError(f"native feature schema drift for {key}")
        row["graph"]["feature_names"] = feature_names
        row["graph"]["features"] = [
            [unit["features"][name] for name in feature_names]
            for unit in row["units"]
        ]
        winner = audit["native_label"][0]["winner_nation"]
        if winner not in (0, 60):
            raise ValueError(f"unexpected native winner {winner} for {key}")
        debug_candidates = sorted(capture.glob("scriptpilot*/teacher_engine_debug.txt"))
        if len(debug_candidates) != 1:
            raise ValueError(f"native debug missing from {key}")
        debug_path = debug_candidates[0]
        debug_hash = hashlib.sha256(debug_path.read_bytes()).hexdigest()
        expected_debug = audit.get("debug_sha256")
        debug_basis = "field_audit"
        if expected_debug is None:
            expected_debug = audit["native_label"][0].get("debug_sha256")
        if expected_debug is None:
            expected_debug = roster.get("debug_sha256")
            debug_basis = "roster_audit"
        if expected_debug is None:
            expected_debug = original.get("actual_native_context", {}).get("debug_sha256")
            debug_basis = "externally_audited_actual_native_context"
        if expected_debug is None or debug_hash != expected_debug:
            raise ValueError(f"native debug hash mismatch for {key}")
        raw_labels = [r for r in extract_winners(debug_path.read_text(errors="replace"))
                      if r["province"] == 2]
        if len(raw_labels) != 1 or raw_labels[0]["winner_nation"] != winner:
            raise ValueError(f"native winner audit mismatch for {key}")
        row["target"] = {"attacker_win": int(winner == 60)}
        row["target_masks"] = {head: head == "attacker_win" for head in HEADS}
        row["target_encoding"] = encode(row)
        row["training_ready"] = True
        row["native_provenance"] = {
            "pre_trn_sha256": digest,
            "source_graph_sha256": graph_hash,
            "debug_sha256": debug_hash,
            "debug_hash_basis": debug_basis,
            "winner_nation": winner,
            "province_defense": roster["native_pd"],
            "actual_defender_types": roster["actual_defender_types"],
            "roster_match": True,
            "xp_semantics": "unknown",
            "casualty_targets": "unknown; defender post-battle source absent",
        }
        rows.append(row)
    result = {
        "schema": "script_pilot_native_supervised_v1",
        "training_ready": True,
        "usable_targets": ["attacker_win"],
        "masked_targets": [h for h in HEADS if h != "attacker_win"],
        "source_graph_sha256": source["source_graph_sha256"],
        "rows": rows,
    }
    destination = Path(output_json)
    with destination.open("x") as stream:
        json.dump(result, stream, indent=2)
    return result
