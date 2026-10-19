"""Offline scout destination imitation pilot; no policy deployment or strength claim."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from dominions.formats.decode_2h import read_header
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut


def candidate_features(observation, origin):
    """Candidate rank features from the pre-action player view only, without province IDs."""
    provinces = {p["province_id"]: p for p in observation["provinces"]}
    source = provinces.get(origin, {})
    rows = []
    for pid in sorted(source.get("neighbours", [])):
        target = provinces.get(pid)
        if target is None:
            continue
        owner = target.get("owner")
        rows.append(
            (
                pid,
                {
                    "terrain": str(target.get("terrain_name") or "unknown"),
                    "owner": "unknown"
                    if owner is None
                    else "ours"
                    if owner == observation["nation_id"]
                    else "independent"
                    if owner == 0
                    else "other",
                    "neighbours": len(target.get("neighbours", [])),
                    "own_neighbours": sum(
                        provinces.get(n, {}).get("owner") == observation["nation_id"]
                        for n in target.get("neighbours", [])
                    ),
                    "turn": observation["turn"],
                },
            )
        )
    return rows


def examples(paths):
    data = []
    seen = set()
    for path in paths:
        path = Path(path)
        report = json.loads(path.read_text())
        source = report["source"]["sources"]["resolver"]
        raw = (path.parent / source["object"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != source["sha256"]:
            raise ValueError("teacher source hash mismatch")
        group = read_header(raw).game_id
        if group is None:
            continue
        for pair in report["pairs"]:
            action = pair["action"]
            if action["method"] != "sneak" or not action.get("execution_verified"):
                continue
            identity = (source["sha256"], action["commander_iid"])
            if identity in seen:
                continue
            seen.add(identity)
            candidates = candidate_features(pair["observation"], action["origin"])
            if len(candidates) < 2 or action["args"]["destination"] not in dict(candidates):
                continue
            data.append(
                {"group": group, "candidates": candidates, "chosen": action["args"]["destination"]}
            )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = examples(args.queries)
    groups = np.array([x["group"] for x in data])
    if len(set(groups)) < 2:
        raise ValueError("need at least two distinct game IDs for grouped pilot evaluation")

    def fit(indices):
        features = []
        labels = []
        for i in indices:
            for pid, row in data[i]["candidates"]:
                features.append(row)
                labels.append(int(pid == data[i]["chosen"]))
        vectorizer = DictVectorizer(sparse=True)
        model = LogisticRegression(max_iter=1000, random_state=0)
        model.fit(vectorizer.fit_transform(features), labels)
        return vectorizer, model

    correct = 0
    total = 0
    for train, test in LeaveOneGroupOut().split(data, groups=groups):
        vectorizer, model = fit(train)
        for i in test:
            candidates = data[i]["candidates"]
            scores = model.predict_proba(vectorizer.transform([row for _, row in candidates]))[:, 1]
            correct += candidates[int(np.argmax(scores))][0] == data[i]["chosen"]
            total += 1
    vectorizer, model = fit(range(len(data)))
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "status": "offline pilot; not promoted",
        "examples": len(data),
        "game_ids": sorted(set(map(int, groups))),
        "held_game_top1": correct / total,
        "held_game_correct": int(correct),
        "evaluation": "leave-one-game-ID-out; repeated starts may still be correlated",
        "scope": "verified-arrival scout decisions only; no research or military policy",
        "legal_mask": "not learned; deployment requires independent legality checks",
        "sources": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in args.queries},
    }
    joblib.dump(
        {"vectorizer": vectorizer, "model": model, "metadata": metadata},
        args.out / "scout_bc.joblib",
    )
    (args.out / "metrics.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
