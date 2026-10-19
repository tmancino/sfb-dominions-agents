"""Nested small-context Jev critic for evaluator-only Dominions stat cards."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from dominions.arena.jev_evaluation import (
    DEFAULT_MODEL,
    JevGraphSelector,
    OpenRouterDecisions,
    SuiteError,
    _canonical,
    harness_fingerprint,
    validate_answer,
)
from dominions.arena.jev_shadow import _baseline_scores, _choices, load_snapshots

FACETS = {
    "territory": ("provinces", "forts"),
    "economy": ("treasury", "income", "gem_income", "visible_gem_income"),
    "research": ("research", "labs"),
    "military": ("units", "commanders", "current_hp_total", "occupied_provinces"),
    "dominion": ("dominion", "province_defense_total"),
}
STANDING = {
    "leader": "The focal nation leads this facet materially.",
    "competitive": "The focal nation is competitive but does not clearly lead.",
    "lagging": "The focal nation materially trails the leaders.",
    "critical": "The focal nation has a potentially game-losing deficit in this facet.",
    "insufficient": "The supplied values do not support a comparison.",
}


def _usage(response):
    usage = dict(response.get("usage") or {})
    return {"input_tokens": int(usage.get("input_tokens", 0)),
            "output_tokens": int(usage.get("output_tokens", 0)),
            "cost_usd": float(usage.get("cost", 0.0))}


def _facet_call(name, keys, cards, client, model):
    state = {"turn": cards["turn"], "focal_nation": cards["focal_nation"],
             "nations": [{"nation": card["nation"], "is_focal": card["is_focal"],
                           **{key: card.get(key) for key in keys}}
                          for card in cards["nation_cards"]]}
    payload = {"model": model, "state": state, "questions": {name: {
        "type": "choice", "instructions": f"Classify the focal nation's {name} standing.",
        "criteria": STANDING}}}
    started = time.perf_counter()
    response = client(payload)
    answer = validate_answer(response["answers"][name], STANDING)
    return name, {**answer, **_usage(response),
                  "latency_seconds": time.perf_counter() - started}


def evaluate_snapshot(row, client, *, model=DEFAULT_MODEL, threshold=.8, workers=5):
    request = row["request"]
    cards = request["observation"]
    if cards.get("visibility") != "evaluator_only_god_view":
        raise SuiteError("nested evaluator requires evaluator-only god-view stat cards")
    facets = {}
    with ThreadPoolExecutor(max_workers=min(workers, len(FACETS))) as pool:
        futures = {pool.submit(_facet_call, name, keys, cards, client, model): name
                   for name, keys in FACETS.items()}
        for future in as_completed(futures):
            name, result = future.result()
            facets[name] = result
    synthesis_request = {**request, "observation": {
        "turn": cards["turn"], "focal_nation": cards["focal_nation"],
        "facet_findings": {name: {
            "choice": (result["choice"] if result["confidence"] >= threshold else "insufficient"),
            "raw_choice": result["choice"], "confidence": result["confidence"],
            "accepted": result["confidence"] >= threshold}
            for name, result in sorted(facets.items())},
        "instruction": "Select only when the independent facet findings justify an override."}}
    selector = JevGraphSelector(client, model=model, confidence_threshold=threshold)
    synthesis = selector(synthesis_request)
    baseline = _choices(_baseline_scores(request["candidates"]), request["candidates"])
    proposed = _choices(synthesis["scores"], request["candidates"])
    decisions = {}
    critique_usage = []
    for lane, baseline_choice in baseline.items():
        trace = selector.last_trace.get("lane_" + lane)
        accepted = bool(trace and trace["accepted"])
        final = proposed[lane]
        critique = None
        if accepted and final != baseline_choice:
            options = {"supported": "Facet findings support this override.",
                       "contradicted": "Facet findings contradict this override.",
                       "insufficient": "Facet findings are insufficient to validate it."}
            response = client({"model": model, "state": {
                "selected_candidate": request["candidates"][final],
                "baseline_candidate": request["candidates"][baseline_choice],
                "facet_findings": synthesis_request["observation"]["facet_findings"]},
                "questions": {"critique": {"type": "choice",
                    "instructions": "Check whether the proposed override follows from the facet findings.",
                    "criteria": options}}})
            critique = validate_answer(response["answers"]["critique"], options)
            critique_usage.append(_usage(response))
            if critique["choice"] != "supported" or critique["confidence"] < threshold:
                accepted, final = False, baseline_choice
        decisions[lane] = {"baseline": baseline_choice, "proposed": proposed[lane],
                           "final": final, "accepted": accepted,
                           "synthesis": trace, "critique": critique}
    usages = [{key: result[key] for key in ("input_tokens", "output_tokens", "cost_usd")}
              for result in facets.values()] + [selector.last_usage] + critique_usage
    return {"snapshot_id": row["id"], "turn": request["turn"], "stage": request["stage"],
            "facets": facets, "decisions": decisions,
            "usage": {key: sum(float(usage.get(key, 0)) for usage in usages)
                      for key in ("input_tokens", "output_tokens", "cost_usd")}}


def run_nested(rows, client, *, model=DEFAULT_MODEL, threshold=.8, workers=5):
    rows = list(rows)
    results = [evaluate_snapshot(row, client, model=model, threshold=threshold, workers=workers)
               for row in rows]
    decisions = [decision for result in results for decision in result["decisions"].values()
                 if decision.get("synthesis")]
    return {"schema": "dominions_jev_nested_stat_cards_v1", "rows": results,
            "summary": {"snapshots": len(results), "contested_decisions": len(decisions),
                        "accepted_overrides": sum(d["accepted"] and d["final"] != d["baseline"]
                                                  for d in decisions),
                        "total_cost_usd": sum(r["usage"]["cost_usd"] for r in results)},
            "provenance": {"created_at": datetime.now(timezone.utc).isoformat(),
                           "model": model, "confidence_threshold": threshold,
                           "flow": "parallel facets -> sequential synthesis -> critique",
                           "graph_fingerprint": harness_fingerprint(),
                           "snapshot_fingerprint": "sha256:" + hashlib.sha256(
                               _canonical(rows)).hexdigest(),
                           "policy_eligible": False}}


def render_report(artifact):
    lines = ["# Jev nested stat-card evaluation", "",
             f"- Flow: `{artifact['provenance']['flow']}`",
             f"- Confidence gate: {artifact['provenance']['confidence_threshold']:.2f}",
             f"- Snapshots: {artifact['summary']['snapshots']}",
             f"- Contested decisions: {artifact['summary']['contested_decisions']}",
             f"- Accepted overrides: {artifact['summary']['accepted_overrides']}",
             f"- Total cost: ${artifact['summary']['total_cost_usd']:.6f}", "",
             "God-view cards are evaluator-only critic inputs captured after planning. "
             "They are prohibited from the playing policy.", "", "## Results", ""]
    for row in artifact["rows"]:
        facets = ", ".join(
            f"{name}={result['choice']} ({result['confidence']:.2f})"
            for name, result in sorted(row["facets"].items()))
        lines.append(f"- `{row['snapshot_id']}` facets: {facets}")
        for lane, decision in row["decisions"].items():
            if decision["synthesis"]:
                lines.append(f"  - `{lane}`: baseline `{decision['baseline']}`, proposed "
                             f"`{decision['proposed']}`, final `{decision['final']}`, "
                             f"confidence {decision['synthesis']['confidence']:.2f}, "
                             f"accepted `{decision['accepted']}`")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=.8)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--key-env", default="OPENROUTER_API_KEY")
    args = parser.parse_args(argv)
    key = os.environ.get(args.key_env)
    if not key:
        raise SystemExit(f"{args.key_env} is required")
    artifact = run_nested(load_snapshots(args.snapshots), OpenRouterDecisions(key),
                          model=args.model, threshold=args.threshold, workers=args.workers)
    args.output.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    if args.report:
        args.report.write_text(render_report(artifact))
    print(json.dumps(artifact["summary"], indent=2))


if __name__ == "__main__":
    main()
