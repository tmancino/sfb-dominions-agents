"""Offline grouped combat baseline evaluation; never promotes a live policy model."""

import argparse
import json
from collections import Counter
from pathlib import Path

from dominions.agent.beliefs.combat_features import (
    FEATURE_SCHEMA,
    FORT_SCHEMA,
    INJURY_SCHEMA,
    MARCH_RISK_SCHEMA,
    PD_REPORT_SCHEMA,
)

#: Every schema `combat_features.features()` currently supports. This gate had frozen at
#: v1/v2 while combat_features.py grew v3-v6 (2026-09-14: FORT_SCHEMA rows were silently
#: excluded from every eligibility check by this exact list not being updated) -- a schema
#: `features()` accepts but this rejects can train nothing, ever, no matter how much data
#: exists for it.
ELIGIBLE_SCHEMAS = frozenset({
    "combat_pre_action_v1", FEATURE_SCHEMA, INJURY_SCHEMA, MARCH_RISK_SCHEMA,
    PD_REPORT_SCHEMA, FORT_SCHEMA,
})


def eligible(rows):
    """Use verified own attacks; keep source-game clones in the same split."""
    accepted = []
    excluded = Counter()
    seen = set()
    for r in rows:
        reason = None
        if r.get("feature_schema") not in ELIGIBLE_SCHEMAS:
            reason = "feature schema"
        elif not r.get("execution_verified"):
            reason = "unverified execution"
        elif not r.get("participation", {}).get("complete_force_match"):
            reason = "unverified force"
        elif r.get("inputs", {}).get("role") != "attack":
            reason = "not an attack"
        elif not r.get("split_group"):
            reason = "missing source group"
        if reason:
            excluded[reason] += 1
            continue
        identity = tuple(sorted(r["sources"].items()))
        if identity in seen:
            excluded["duplicate sources"] += 1
            continue
        seen.add(identity)
        accepted.append(r)
    return accepted, dict(excluded)


def capability_projection(row, rules, *, retain_types=False):
    """Rebuild fair inputs; replace exact type vocabulary with public base stats.

    Aggregated script/position features remain, but type-specific assignment
    interactions are absent unless retain_types requests the additive ablation.
    """
    from dominions.agent.beliefs import combat_capabilities, combat_features

    inputs = row['inputs']
    features = combat_features.features(inputs, schema=combat_features.FEATURE_SCHEMA)
    return {
        **{k: v for k, v in features.items()
           if retain_types or not k.startswith(('own_type:', 'visible_enemy:', 'assigned_type:'))},
        **combat_capabilities.features(inputs, rules),
    }


def evaluate(rows, *, scale_features=False, capability_rules=None, retain_types=False):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss
    from sklearn.pipeline import make_pipeline

    if retain_types and capability_rules is None:
        raise ValueError('retain_types requires capability rules')
    rows, excluded = eligible(rows)
    groups = sorted({r["split_group"] for r in rows})
    result = {
        "representation": ("types_plus_base_capabilities_v1" if retain_types else
                           "public_base_capabilities_v1" if capability_rules is not None else
                           "archived_features"),
        "preprocessing": "standard_scale_without_centering" if scale_features else "none",
        "rows": len(rows),
        "groups": len(groups),
        "excluded": excluded,
        "folds": [],
        "promotion_allowed": False,
        "scope": "exploratory leave-one-source-game-out baseline",
    }
    schemas = sorted({r["feature_schema"] for r in rows})
    result["feature_schemas"] = schemas
    if len(schemas) > 1 and capability_rules is None:
        result["refusal"] = "mixed feature schemas; rebuild from archived inputs before comparison"
        return result
    if len(groups) < 3:
        result["refusal"] = "fewer than three independent source groups"
        return result
    for group in groups:
        train = [r for r in rows if r["split_group"] != group]
        test = [r for r in rows if r["split_group"] == group]
        y = [int(r["labels"]["winner"]["winner_nation"] == 60) for r in train]
        truth = [int(r["labels"]["winner"]["winner_nation"] == 60) for r in test]
        fold = {
            "held_out": group,
            "train_rows": len(train),
            "test_rows": len(test),
            "train_groups": sorted({r["split_group"] for r in train}),
        }
        if len(set(y)) < 2:
            fold["refusal"] = "training split has only one outcome class"
        else:
            steps = [DictVectorizer()]
            if scale_features:
                from sklearn.preprocessing import StandardScaler

                steps.append(StandardScaler(with_mean=False))
            steps.append(LogisticRegression(max_iter=2000, random_state=0))
            # Fit every preprocessing step only on this fold's training games.
            model = make_pipeline(*steps)
            def inputs(r):
                return (capability_projection(r, capability_rules, retain_types=retain_types)
                        if capability_rules is not None else r["features"])

            model.fit([inputs(r) for r in train], y)
            p = model.predict_proba([inputs(r) for r in test])[:, 1]
            baseline = [sum(y) / len(y)] * len(test)
            fold.update(
                brier=float(brier_score_loss(truth, p)),
                baseline_brier=float(brier_score_loss(truth, baseline)),
                log_loss=float(log_loss(truth, p, labels=[0, 1])),
                wins=sum(truth),
                predicted_mean=float(p.mean()),
            )
        result["folds"].append(fold)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--capability-rules", type=Path,
                   help="experimental public base-stat projection using this rules database")
    p.add_argument("--retain-types", action="store_true",
                   help="retain type and assignment interactions alongside capability features")
    p.add_argument(
        "--scale-features",
        action="store_true",
        help="fit feature scaling within each training fold",
    )
    a = p.parse_args()
    import hashlib

    rules = rules_hash = None
    if a.capability_rules is not None:
        from dominions.agent.beliefs.combat_capabilities import read_rules

        rules, rules_hash = read_rules(a.capability_rules)
    report = evaluate(json.loads(a.data.read_text())["rows"], scale_features=a.scale_features,
                      capability_rules=rules, retain_types=a.retain_types)
    if rules_hash is not None:
        report["rules_snapshot_sha256"] = rules_hash
    report["source_sha256"] = hashlib.sha256(a.data.read_bytes()).hexdigest()
    report["evaluator_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with a.out.open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
