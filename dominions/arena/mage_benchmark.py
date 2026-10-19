"""Offline mage-stock comparison from explicitly retained teacher snapshots."""

import argparse
import hashlib
import json
from pathlib import Path

from dominions.agent.beliefs.mages import MageRoster
from dominions.formats import decode_2h as D


def counts(records, mage_types, nations):
    result = {int(n): 0 for n in nations}
    identities = set()
    for r in records:
        if r.nation not in result or r.type_id not in mage_types:
            continue
        key = (r.nation, r.instance_id)
        if key in identities:
            raise ValueError("ambiguous duplicate mage identity")
        identities.add(key)
        result[r.nation] += 1
    return result


def inspect(snapshot, db, nations):
    snapshot = Path(snapshot)
    manifest = json.loads((snapshot / "teacher-state.json").read_text())
    data = (snapshot / "ftherlnd").read_bytes()
    if manifest.get("visibility") != "teacher_only":
        raise ValueError("requires a teacher-only snapshot")
    if hashlib.sha256(data).hexdigest() != manifest["sources"]["ftherlnd"]:
        raise ValueError("snapshot hash mismatch")
    header = D.read_header(data)
    if (header.turn, header.game_id) != (manifest["turn"], manifest["game_id"]):
        raise ValueError("snapshot identity mismatch")
    records = D.unit_records(data, D.hp_by_type_from_db(Path(db)))
    stock = counts(records, MageRoster(db)._mage_facts(), nations)
    return {
        "turn": header.turn,
        "game_id": header.game_id,
        "mage_stock": stock,
        "visibility": "teacher_only",
        "source_sha256": manifest["sources"]["ftherlnd"],
        "limitations": [
            "Static base magic paths only; random paths and priest-only units excluded.",
            "Includes starting and summoned casters; stock is not recruitment count.",
            "Resolver record decoding requires independent coverage validation.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshots", type=Path)
    p.add_argument("--gamedata", type=Path, required=True)
    p.add_argument("--nations", nargs="+", type=int, default=[60, 56, 61, 50])
    a = p.parse_args()
    for path in sorted(a.snapshots.glob("turn_*")):
        print(json.dumps(inspect(path, a.gamedata, a.nations)))


if __name__ == "__main__":
    main()
