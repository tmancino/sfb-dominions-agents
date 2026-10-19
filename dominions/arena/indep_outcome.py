#!/usr/bin/env python3
"""Train the PLAY-TIME attack-on-independents outcome model (TRAINING SIDE: reads the god
view for labels and to simulate the player's view; the saved model sees only what a
player sees). Features mirror exactly what `agent.lanes.military.ExpansionDecider`
has at play: our army in the province (type counts, size, commanders), the turn, and
the IndependentsModel's belief of the target (the two exact lines, their sum, the
prior-based total estimate). Label: the province changed hands.

Usage: python arena/indep_outcome.py --data ~/AI/te-data/dominions/derived/indep_battles_real.parquet \\
           --prior <indep_prior.json> --out <dir>   -> <dir>/indep_outcome.joblib + .json (feature names, CV metrics)
"""
from __future__ import annotations

import argparse
import collections
import json
import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

GAMEDATA = Path(__file__).resolve().parents[1] / "gamedata" / "gamedata.sqlite3"


def visible_lines(def_types: dict[int, int], names: dict[int, str]) -> dict[str, int]:
    by: collections.Counter = collections.Counter()
    for tid, n in def_types.items():
        by[names.get(int(tid), str(tid))] += int(n)
    return dict(by.most_common(2))


def features(att_types: dict[int, int], att_n: int, att_cmd: int, turn: int, lines: dict[str, int], est_total: float) -> dict:
    """THE feature contract, shared with the decider at play."""
    f = {f"a{k}": int(v) for k, v in att_types.items()}
    f.update({"a_n": int(att_n), "a_cmd": int(att_cmd), "turn": int(turn), "d_vis_n": int(sum(lines.values())),
              "d_est_total": float(est_total), "ratio": float(att_n) / max(1.0, float(est_total))})
    for name, n in lines.items():
        f[f"d_{name}"] = int(n)
    return f


def source_manifest(data, prior, gamedata):
    """Content identity for replaying training; paths alone are not provenance."""
    import hashlib
    paths = {"dataset": data, "prior": prior, "gamedata": gamedata, "trainer": Path(__file__)}
    return {name: {"path": str(Path(path).resolve()),
                   "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
            for name, path in paths.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--prior", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gamedata", type=Path, default=GAMEDATA)
    ap.add_argument("--run-name", default="indep_outcome_visible")
    a = ap.parse_args(argv)
    provenance = source_manifest(a.data, a.prior, a.gamedata)
    names = {int(i): n for i, n in sqlite3.connect(str(a.gamedata)).execute("select id,name from BaseU")}
    prior = json.loads(a.prior.read_text())
    d = pd.read_parquet(a.data)
    rows, y, groups = [], [], []
    for r in d.itertuples():
        dt = {int(k): v for k, v in json.loads(r.def_types).items()}
        lines = visible_lines(dt, names)
        key = json.dumps(sorted(lines.items()))
        ratio = prior["by_visible"].get(key, {}).get("ratio_median", prior["global"]["ratio_median"])
        est = sum(lines.values()) * ratio
        rows.append(features({int(k): v for k, v in json.loads(r.att_types).items()}, r.att_n, r.att_cmd, r.turn, lines, est))
        y.append(int(r.won))
        groups.append(r.game_id)
    from dominions.arena.prior_split_audit import audit

    prior_audit = audit(prior, groups)
    y = np.array(y)
    splits = list(GroupKFold(5).split(rows, y, groups=np.array(groups)))
    folds = [-1] * len(rows)
    for fold, (train, test) in enumerate(splits):
        assert not {groups[i] for i in train}.intersection(groups[i] for i in test)
        for index in test:
            folds[index] = fold
    pipeline = make_pipeline(DictVectorizer(sparse=False),
                             HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0))
    p = cross_val_predict(pipeline, rows, y, cv=splits, method="predict_proba")[:, 1]
    vec = DictVectorizer(sparse=False)
    X = vec.fit_transform(rows)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0)
    metrics = {"n": int(len(y)), "games": int(len(set(groups))), "auc": float(roc_auc_score(y, p)),
               "acc": float(((p > 0.5) == y).mean()),
               "logloss": float(-np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))),
               "p_gt_0.8_actual": float(y[p > 0.8].mean()) if np.any(p > 0.8) else None, "p_lt_0.2_actual": float(y[p < 0.2].mean()) if np.any(p < 0.2) else None}
    from dominions.arena.combat_calibration import report

    calibration = report(y.tolist(), p.tolist(), [row["ratio"] for row in rows])
    clf.fit(X, y)
    a.out.mkdir(parents=True, exist_ok=True)
    predictions = {
        "provenance": provenance,
        "prior_split_audit": prior_audit,
        "label": "province ownership transition; not verified battle victory",
        "validation": "Game-disjoint folds; vectorizer fitted within each fold; supplied prior remains external",
        "rows": [dict(dataset_row=i, game_id=str(groups[i]), fold=folds[i],
                      label=int(y[i]), probability=float(p[i]), force_ratio=rows[i]["ratio"])
                 for i in range(len(rows))],
    }
    (a.out / "indep_outcome_oof.json").write_text(json.dumps(predictions, indent=1, allow_nan=False))
    joblib.dump({"vectorizer": vec, "model": clf, "provenance": provenance}, a.out / "indep_outcome.joblib")
    meta = {"schema": 2, "provenance": provenance, "calibration": calibration, "prior_split_audit": prior_audit,
            "label": "province ownership transition; not verified battle victory",
            "validation": "GroupKFold(5) by game_id; fold-local vectorizer; supplied prior is not refitted per fold", "features": vec.get_feature_names_out().tolist(), "metrics": metrics, "data": str(a.data),
            "prior": str(a.prior), "sklearn": __import__("sklearn").__version__}
    (a.out / "indep_outcome.json").write_text(json.dumps(meta, indent=1))
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    try:
        from scripts import te_mlflow
        with te_mlflow.start_run(experiment="dominions-intel", run_name=a.run_name,
                                 params={"n": metrics["n"], "games": metrics["games"], "features": len(meta["features"])},
                                 tags={"division": "dominions", "stage": "train", "model": "indep_outcome_visible"}) as run:
            run.log_metrics({k: v for k, v in metrics.items() if isinstance(v, float)})
            run.log_artifact(str(a.out / "indep_outcome.json"))
    except Exception as e:  # noqa: BLE001 -- the tracker being down must not lose the model; it is announced
        print(f"MLflow logging failed loudly: {e!r}", file=sys.stderr)
    print(json.dumps(metrics, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
