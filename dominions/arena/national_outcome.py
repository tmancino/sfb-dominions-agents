"""Experimental national combat model: explicit opt-in, never automatic promotion."""

import argparse
import json
from pathlib import Path

import joblib
from dominions.agent.beliefs.combat_features import features
from dominions.arena.combat_evaluation import eligible
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

SCHEMA = "experimental_national_combat_v1"


def strategic_features(inputs, *, schema="combat_pre_action_v1"):
    # The military lane has not yet chosen battle scripts. Train on that same view.
    return features({**inputs, "battle_orders": []}, schema=schema)


def train(rows, *, feature_schema="combat_pre_action_v1"):
    rows, _ = eligible(rows)
    x = []
    wins = []
    losses = []
    groups = set()
    for r in rows:
        own = r["inputs"]["deployment"]["units"]
        ids = {u["instance_id"] for u in own if not u.get("is_commander")}
        outcomes = [
            u
            for u in r["labels"]["casualties"]["units"]
            if u["nation"] == 60 and u["instance_id"] in ids
        ]
        if not ids or len(outcomes) != len(ids) or any(not u["label_mask"] for u in outcomes):
            continue
        x.append(strategic_features(r["inputs"], schema=feature_schema))
        wins.append(int(r["labels"]["winner"]["winner_nation"] == 60))
        losses.append(sum(u["status"] == "dead" for u in outcomes) / len(ids))
        groups.add(r["split_group"])
    if len(groups) < 3 or len(set(wins)) < 2:
        raise ValueError("experimental training requires three source games and both outcomes")
    win = make_pipeline(DictVectorizer(), LogisticRegression(max_iter=2000, random_state=0)).fit(
        x, wins
    )
    loss = make_pipeline(
        DictVectorizer(),
        RandomForestRegressor(n_estimators=100, max_depth=4, min_samples_leaf=3, random_state=0),
    ).fit(x, losses)
    return {
        "schema": SCHEMA,
        "feature_schema": feature_schema,
        "win": win,
        "loss": loss,
        "rows": len(x),
        "source_groups": sorted(groups),
        "experimental": True,
        "calibrated": False,
        "promotion_allowed": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--feature-schema", default="combat_pre_action_v1")
    a = p.parse_args()
    if a.out.exists():
        raise ValueError("refusing to overwrite model")
    model = train(json.loads(a.data.read_text())["rows"], feature_schema=a.feature_schema)
    import hashlib

    model["source_sha256"] = hashlib.sha256(a.data.read_bytes()).hexdigest()
    joblib.dump(model, a.out)
    print(json.dumps({k: v for k, v in model.items() if k not in ("win", "loss")}))


if __name__ == "__main__":
    main()
