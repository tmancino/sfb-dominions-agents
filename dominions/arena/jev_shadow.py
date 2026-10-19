"""Shadow-evaluate Jev on candidate catalogs emitted by the current harness.

Shadow evaluation is deliberately read-only: snapshots contain the fog-limited
observation and serialized candidates, and Jev's scores are compared with the
current score-based choice without applying either choice to a ``TurnContext``.
Agreement is not an outcome label and is reported as such.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from dominions.agent.research_policy import catalog
from dominions.agent.types import Lane
from dominions.arena.diary import plain
from dominions.arena.jev_evaluation import (
    ABSTAIN,
    DEFAULT_MODEL,
    JevGraphSelector,
    OpenRouterDecisions,
    SuiteError,
    _canonical,
    harness_fingerprint,
)


def request_from_context(observation, context, *, stage: str) -> dict:
    """Serialize the same observation and candidate catalog ResearchPolicy sees."""
    if stage not in ("strategy", "orders"):
        raise SuiteError("shadow stage must be strategy or orders")
    candidates = {
        identity: plain(alternative)
        for identity, (lane, alternative) in catalog(context).items()
        if (lane is Lane.STRATEGY) == (stage == "strategy")
    }
    if not candidates:
        raise SuiteError(f"shadow snapshot has no {stage} candidates")
    return {
        "turn": observation.turn,
        "stage": stage,
        "mode": "graph_selector",
        "previous_plan": None,
        "candidates": candidates,
        "observation": plain(asdict(observation)),
    }


def snapshot(identifier: str, source: str, observation, context, *, stage: str) -> dict:
    request = request_from_context(observation, context, stage=stage)
    return {"id": identifier, "source": source, "request": request}


def load_snapshots(path) -> list[dict]:
    rows = json.loads(Path(path).read_text())
    if not isinstance(rows, list) or not rows:
        raise SuiteError("shadow snapshots must be a nonempty list")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise SuiteError("every shadow snapshot requires a string id")
        if row["id"] in seen:
            raise SuiteError("shadow snapshot ids must be unique")
        seen.add(row["id"])
        request = row.get("request")
        if not isinstance(request, dict) or not isinstance(request.get("candidates"), dict):
            raise SuiteError(f"shadow snapshot {row['id']} has no candidate request")
        if request.get("stage") not in ("strategy", "orders"):
            raise SuiteError(f"shadow snapshot {row['id']} has an invalid stage")
    return rows


def _choices(scores: dict[str, float], candidates: dict) -> dict[str, str]:
    lanes: dict[str, list[str]] = {}
    for identity in candidates:
        lanes.setdefault(identity.split(":", 1)[0], []).append(identity)
    return {lane: max(identities, key=lambda identity: scores[identity])
            for lane, identities in lanes.items()}


def _baseline_scores(candidates: dict) -> dict[str, float]:
    scores = {}
    for identity, alternative in candidates.items():
        value = alternative.get("score") if isinstance(alternative, dict) else None
        scores[identity] = float(value) if type(value) in (int, float) and math.isfinite(value) else 0.0
    return scores


def project_request(request: dict, *, max_bytes=96 * 1024) -> dict:
    """Create a deterministic semantic view suitable for a Decisions request.

    The full harness observation can exceed a megabyte because it repeats every
    soldier instance.  Jev receives aggregates and decision-relevant visible
    facts; the full request remains the immutable audit source.
    """
    observation = request["observation"]
    candidates = {}
    target_provinces = set()
    for identity, alternative in request["candidates"].items():
        features = alternative.get("features") or {}
        goals = features.get("goals") or []
        target_provinces.update(goal for goal in goals if type(goal) is int)
        candidates[identity] = {
            key: alternative.get(key) for key in ("plan", "horizon", "score", "value")
        }
        candidates[identity]["features"] = {
            key: features[key] for key in ("route", "goals") if key in features
        }
    units = observation.get("units") or []
    unit_groups = Counter()
    for unit in units:
        if unit.get("nation") != observation.get("nation_id"):
            continue
        unit_groups[(unit.get("province"), bool(unit.get("is_commander",
                     unit.get("squad_id") is None)), unit.get("type_id"))] += 1
    provinces = observation.get("provinces") or []
    relevant = []
    owned = {province.get("province_id") for province in provinces
             if province.get("owner") == observation.get("nation_id")}
    frontier = owned | target_provinces
    for province in provinces:
        if (province.get("province_id") in frontier
                or province.get("owner") not in (None, 0, observation.get("nation_id"))
                or province.get("has_fort") or province.get("province_id") in observation.get("thrones", {})):
            relevant.append({key: province.get(key) for key in (
                "province_id", "owner", "has_fort", "has_lab", "has_temple",
                "defense", "gem_income", "neighbours")})
    projected = {
        "turn": request["turn"], "stage": request["stage"], "mode": request.get("mode"),
        "previous_plan": request.get("previous_plan"), "candidates": candidates,
        "observation": {
            "turn": observation.get("turn"), "nation_id": observation.get("nation_id"),
            "game_settings": observation.get("game_settings"),
            "nation_state": observation.get("nation_state"),
            "nation_scores": observation.get("nation_scores"),
            "thrones": observation.get("thrones"), "provinces": relevant,
            "visible_unit_groups": [
                {"province": key[0], "commander": key[1], "type_id": key[2], "count": count}
                for key, count in sorted(unit_groups.items(), key=lambda item: str(item[0]))
            ],
            "sightings": observation.get("sightings"),
            "battles": observation.get("battles"),
            "messages": [message for message in observation.get("messages") or []
                         if message.get("battle_outcome") or message.get("battle_summary")],
        },
        "projection": {
            "kind": "dominions_semantic_shadow_v1",
            "full_request_sha256": hashlib.sha256(_canonical(request)).hexdigest(),
            "full_unit_instances": len(units),
            "retained_provinces": len(relevant),
        },
    }
    size = len(_canonical(projected))
    if size > max_bytes:
        raise SuiteError(f"bounded shadow projection is {size} bytes, exceeds {max_bytes}")
    projected["projection"]["bytes"] = size
    return projected


def _evaluate(index, row, repetition, client, model, threshold, projection):
    full_request = row["request"]
    request = project_request(full_request) if projection == "bounded" else full_request
    candidates = request["candidates"]
    baseline = _choices(_baseline_scores(candidates), candidates)
    selector = JevGraphSelector(client, model=model, confidence_threshold=threshold)
    started = time.perf_counter()
    try:
        answer = selector(request)
        latency = time.perf_counter() - started
        effective = _choices(answer["scores"], candidates)
        lanes = {}
        for lane, baseline_identity in baseline.items():
            trace = selector.last_trace.get("lane_" + "".join(
                c if c.isalnum() or c == "_" else "_" for c in lane))
            raw_choice = trace["choice"] if trace else baseline_identity
            accepted = bool(trace and trace["accepted"])
            lanes[lane] = {
                "candidate_count": sum(identity.startswith(lane + ":") for identity in candidates),
                "baseline": baseline_identity,
                "jev_choice": raw_choice,
                "effective_choice": effective[lane],
                "confidence": trace["confidence"] if trace else None,
                "accepted": accepted,
                "abstained": bool(trace and raw_choice == ABSTAIN),
                "agreement": effective[lane] == baseline_identity,
            }
        usage = selector.last_usage
        return index, {
            "snapshot_id": row["id"], "source": row.get("source"),
            "turn": request.get("turn"), "stage": request.get("stage"),
            "repetition": repetition, "lanes": lanes, "latency_seconds": latency,
            "input_tokens": int(usage.get("input_tokens", 0)),
            "output_tokens": int(usage.get("output_tokens", 0)),
            "cost_usd": float(usage.get("cost", 0.0)),
        }
    except Exception as error:  # retain every attempted request in the artifact
        return index, {"snapshot_id": row["id"], "source": row.get("source"),
                       "turn": request.get("turn"), "stage": request.get("stage"),
                       "repetition": repetition, "error": type(error).__name__,
                       "message": str(error)}


def summarize(rows) -> dict:
    good = [row for row in rows if "error" not in row]
    lane_rows = [dict(snapshot_id=row["snapshot_id"], repetition=row["repetition"],
                      lane=lane, **metrics)
                 for row in good for lane, metrics in row["lanes"].items()]
    contested = [row for row in lane_rows if row["candidate_count"] > 1]
    accepted = [row for row in contested if row["accepted"]]
    by_lane = {}
    for lane in sorted({row["lane"] for row in contested}):
        selected = [row for row in contested if row["lane"] == lane]
        kept = [row for row in selected if row["accepted"]]
        by_lane[lane] = {
            "decisions": len(selected), "accepted": len(kept),
            "coverage": len(kept) / len(selected),
            "effective_agreement": sum(row["agreement"] for row in selected) / len(selected),
            "accepted_agreement": (sum(row["agreement"] for row in kept) / len(kept)
                                   if kept else None),
        }
    return {
        "requests": len(rows), "successful_responses": len(good),
        "schema_failures": len(rows) - len(good), "contested_lane_decisions": len(contested),
        "accepted_lane_decisions": len(accepted),
        "coverage": len(accepted) / len(contested) if contested else 0.0,
        "effective_agreement": (sum(row["agreement"] for row in contested) / len(contested)
                                if contested else None),
        "accepted_agreement": (sum(row["agreement"] for row in accepted) / len(accepted)
                               if accepted else None),
        "mean_accepted_confidence": (statistics.fmean(row["confidence"] for row in accepted)
                                     if accepted else None),
        "by_lane": by_lane,
        "total_input_tokens": sum(row.get("input_tokens", 0) for row in good),
        "total_output_tokens": sum(row.get("output_tokens", 0) for row in good),
        "total_cost_usd": sum(row.get("cost_usd", 0.0) for row in good),
        "aggregate_latency_seconds": sum(row.get("latency_seconds", 0.0) for row in good),
    }


def run_shadow(snapshots, client, *, model=DEFAULT_MODEL, threshold=.8,
               repetitions=1, workers=4, max_cost_usd=.10, projection="bounded"):
    snapshots = list(snapshots)
    if projection not in ("bounded", "raw"):
        raise SuiteError("projection must be bounded or raw")
    if not 1 <= workers <= 32 or not 1 <= repetitions <= 100:
        raise SuiteError("workers must be 1..32 and repetitions 1..100")
    jobs = [(row, repetition) for row in snapshots for repetition in range(repetitions)]
    results = {}
    with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        futures = {pool.submit(_evaluate, index, row, repetition, client, model, threshold,
                               projection): index
                   for index, (row, repetition) in enumerate(jobs)}
        for future in as_completed(futures):
            index, result = future.result()
            results[index] = result
    rows = [results[index] for index in sorted(results)]
    summary = summarize(rows)
    if summary["total_cost_usd"] > max_cost_usd:
        raise SuiteError(f"shadow cost ${summary['total_cost_usd']:.6f} exceeds ${max_cost_usd:.6f}")
    return {
        "schema": "dominions_jev_shadow_v1", "summary": summary, "rows": rows,
        "provenance": {
            "created_at": datetime.now(timezone.utc).isoformat(), "model": model,
            "confidence_threshold": threshold, "repetitions": repetitions,
            "projection": projection,
            "workers": min(workers, len(jobs)), "graph_fingerprint": harness_fingerprint(),
            "snapshot_fingerprint": "sha256:" + hashlib.sha256(_canonical(snapshots)).hexdigest(),
            "execution": "read-only serialized shadow; no TurnContext or orders supplied",
            "interpretation": "agreement with current score ranking is not an outcome label",
        },
    }


def render_report(artifact) -> str:
    summary, provenance = artifact["summary"], artifact["provenance"]
    accepted_agreement = summary["accepted_agreement"]
    lines = ["# Jev current-harness shadow study", "",
             f"- Model: `{provenance['model']}`",
             f"- Confidence gate: {provenance['confidence_threshold']:.2f}",
             f"- Requests: {summary['requests']}",
             f"- Schema failures: {summary['schema_failures']}",
             f"- Contested lane decisions: {summary['contested_lane_decisions']}",
             f"- Accepted coverage: {summary['coverage']:.2%}",
             (f"- Agreement among accepted decisions: {accepted_agreement:.2%}"
              if accepted_agreement is not None else "- Agreement among accepted decisions: n/a"),
             f"- Total cost: ${summary['total_cost_usd']:.6f}", "",
             "Agreement measures whether Jev preserved the current score-ranked choice. It does not "
             "measure decision quality or win-rate lift; those require paired roll-forward games.", "",
             "## By lane", "", "| Lane | Decisions | Accepted | Coverage | Effective agreement |",
             "|---|---:|---:|---:|---:|"]
    for lane, metrics in summary["by_lane"].items():
        lines.append(f"| {lane} | {metrics['decisions']} | {metrics['accepted']} | "
                     f"{metrics['coverage']:.2%} | {metrics['effective_agreement']:.2%} |")
    lines += ["", "## Decisions", ""]
    for row in artifact["rows"]:
        if "error" in row:
            lines.append(f"- `{row['snapshot_id']}` run {row['repetition']}: "
                         f"{row['error']}: {row['message']}")
            continue
        for lane, metrics in row["lanes"].items():
            lines.append(f"- `{row['snapshot_id']}` run {row['repetition']} `{lane}`: "
                         f"baseline `{metrics['baseline']}`, Jev `{metrics['jev_choice']}`, "
                         f"effective `{metrics['effective_choice']}`, confidence "
                         f"{metrics['confidence'] if metrics['confidence'] is not None else 'n/a'}, "
                         f"accepted `{metrics['accepted']}`")
    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=.8)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--max-cost-usd", type=float, default=.10)
    parser.add_argument("--projection", choices=("bounded", "raw"), default="bounded")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    snapshots = load_snapshots(args.snapshots)
    if args.dry_run:
        print(json.dumps({"snapshots": len(snapshots),
                          "requests": len(snapshots) * args.repetitions}))
        return 0
    key = os.environ.get(args.key_env)
    if not key:
        raise SystemExit(f"{args.key_env} is required")
    artifact = run_shadow(snapshots, OpenRouterDecisions(key), model=args.model,
                          threshold=args.threshold, repetitions=args.repetitions,
                          workers=args.workers, max_cost_usd=args.max_cost_usd,
                          projection=args.projection)
    _atomic_write(args.output, json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    report = render_report(artifact)
    if args.report:
        _atomic_write(args.report, report)
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
