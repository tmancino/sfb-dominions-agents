"""Evaluate Jev against the live Dominions strategy-graph contracts.

The suite is deliberately separate from live play.  It validates cases against
the graph library imported from the current checkout, makes typed Decisions API
calls, and records calibration, stability, latency, cost, and confidence-gated
accuracy.  ``JevGraphSelector`` is an evaluation adapter for feeding the exact
candidate request produced by ``ResearchPolicy.graph_selector`` through Jev;
it never creates candidates or bypasses deterministic selection gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping

from dominions.agent.adaptive_strategy import StrategyComposer, graph_definition_dict
from dominions.agent.strategy_portfolio import SHARED_STRATEGY, ULM_STRATEGY

ABSTAIN = "__insufficient_information__"
DEFAULT_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
DEFAULT_MODEL = "typesafe/jev-1.13"


class SuiteError(ValueError):
    """The evaluation contract, case, or model response is invalid."""


def graph_library():
    return {SHARED_STRATEGY.id: SHARED_STRATEGY, ULM_STRATEGY.id: ULM_STRATEGY}


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def harness_fingerprint(library=None) -> str:
    library = dict(library or graph_library())
    payload = [graph_definition_dict(library[key]) for key in sorted(library)]
    return "sha256:" + hashlib.sha256(_canonical(payload)).hexdigest()


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    family: str
    state: object
    instruction: object
    alternate_instruction: object
    options: Mapping[str, object]
    expected: str
    harness_graph: str | None = None
    harness_candidates: Mapping[str, str | None] | None = None

    @classmethod
    def from_mapping(cls, raw, binding=None):
        binding = dict(binding or {})
        case = cls(
            id=str(raw.get("id") or ""), family=str(raw.get("family") or ""),
            state=raw.get("state"), instruction=raw.get("instruction"),
            alternate_instruction=raw.get("alternate_instruction"),
            options=dict(raw.get("options") or {}), expected=str(raw.get("expected") or ""),
            harness_graph=binding.get("graph"),
            harness_candidates=dict(binding.get("candidates") or {}) or None,
        )
        case.validate_harness()
        return case

    def validate_harness(self, library=None):
        if (not self.id or not self.family or self.state is None
                or self.instruction is None or self.alternate_instruction is None
                or len(self.options) < 2 or self.expected not in self.options):
            raise SuiteError(f"case {self.id!r} is incomplete")
        if len(self.options) > 255:
            raise SuiteError(f"case {self.id} exceeds Jev's 255-choice bound")
        if not self.harness_graph:
            if self.harness_candidates:
                raise SuiteError(f"case {self.id} has candidates without a graph")
            return self
        library = dict(library or graph_library())
        if self.harness_graph not in library:
            raise SuiteError(f"case {self.id} names unknown graph {self.harness_graph}")
        if set(self.harness_candidates or {}) != set(self.options):
            raise SuiteError(f"case {self.id} harness candidates must cover every option")
        nodes = StrategyComposer(library).expanded(self.harness_graph).nodes
        for option, node in (self.harness_candidates or {}).items():
            if node is not None and node not in nodes:
                raise SuiteError(f"case {self.id} option {option} names unknown graph node {node}")
        return self


def load_cases(case_path, binding_path=None) -> list[EvaluationCase]:
    raw_cases = json.loads(Path(case_path).read_text())
    if not isinstance(raw_cases, list):
        raise SuiteError("case file must contain a list")
    bindings = {}
    if binding_path:
        bindings = json.loads(Path(binding_path).read_text())
        if not isinstance(bindings, dict):
            raise SuiteError("binding file must contain an object")
    result = [EvaluationCase.from_mapping(raw, bindings.get(str(raw.get("id"))))
              for raw in raw_cases]
    ids = [case.id for case in result]
    if len(ids) != len(set(ids)):
        raise SuiteError("case IDs must be unique")
    unknown = set(bindings) - set(ids)
    if unknown:
        raise SuiteError(f"bindings name unknown cases {sorted(unknown)}")
    return result


def validate_answer(answer, options) -> dict:
    if not isinstance(answer, dict) or answer.get("type") != "choice":
        raise SuiteError("answer must be a typed choice")
    probabilities = answer.get("probabilities")
    if not isinstance(probabilities, dict) or set(probabilities) != set(options):
        raise SuiteError("probabilities must cover the exact option set")
    try:
        probabilities = {str(key): float(value) for key, value in probabilities.items()}
        confidence = float(answer["confidence"])
    except (KeyError, TypeError, ValueError) as error:
        raise SuiteError("answer probabilities and confidence must be numeric") from error
    if (any(not math.isfinite(value) or not 0 <= value <= 1
            for value in (*probabilities.values(), confidence))):
        raise SuiteError("probabilities and confidence must be finite values in [0, 1]")
    if not math.isclose(sum(probabilities.values()), 1.0, abs_tol=.011):
        raise SuiteError("probabilities must sum to one")
    choice = answer.get("choice")
    if choice not in options or choice != max(probabilities, key=probabilities.get):
        raise SuiteError("choice must be the highest-probability supplied option")
    return {"type": "choice", "choice": choice, "probabilities": probabilities,
            "confidence": confidence}


class OpenRouterDecisions:
    """Small dependency-free client for OpenRouter's native Decisions endpoint."""

    needs_network = True

    def __init__(self, api_key: str, *, endpoint=DEFAULT_ENDPOINT, timeout=30,
                 retries=3, retry_base_seconds=.25):
        if not api_key:
            raise SuiteError("OpenRouter API key is required")
        self.api_key = api_key
        self.endpoint = endpoint
        self.timeout = timeout
        self.retries = retries
        self.retry_base_seconds = retry_base_seconds

    def __call__(self, payload):
        encoded = _canonical(payload)
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(
                self.endpoint, data=encoded, method="POST",
                headers={"Authorization": f"Bearer {self.api_key}",
                         "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                if error.code not in (429, 529) or attempt == self.retries:
                    raise
            except urllib.error.URLError:
                if attempt == self.retries:
                    raise
            time.sleep(self.retry_base_seconds * (2 ** attempt))
        raise AssertionError("unreachable retry loop")


def _fallback_scores(candidates) -> dict[str, float]:
    result = {}
    for identity, candidate in candidates.items():
        value = candidate.get("score", 0.0) if isinstance(candidate, dict) else 0.0
        result[identity] = float(value) if type(value) in (int, float) and math.isfinite(value) else 0.0
    return result


class JevGraphSelector:
    """Evaluation adapter for the real ``ResearchPolicy.graph_selector`` request.

    One Choice question is sent per lane in a single API call.  High-confidence
    probabilities become within-lane scores.  Abstention, low confidence, or a
    one-candidate lane preserves the harness's current candidate scores.
    """

    needs_network = True

    def __init__(self, client: Callable, *, model=DEFAULT_MODEL,
                 confidence_threshold=.7):
        if not 0 <= confidence_threshold <= 1:
            raise SuiteError("confidence threshold must be in [0, 1]")
        self.client = client
        self.model = model
        self.confidence_threshold = confidence_threshold
        self.last_trace = {}
        self.last_usage = {}

    def __call__(self, request):
        candidates = request.get("candidates")
        if not isinstance(candidates, dict) or not candidates:
            raise SuiteError("graph selector requires a nonempty candidate catalog")
        lanes: dict[str, list[str]] = {}
        for identity in candidates:
            lane = identity.split(":", 1)[0]
            lanes.setdefault(lane, []).append(identity)
        scores = _fallback_scores(candidates)
        questions, question_lanes = {}, {}
        for lane, identities in sorted(lanes.items()):
            if len(identities) == 1:
                continue
            if len(identities) >= 255:
                raise SuiteError(f"lane {lane} exceeds 254 candidates plus abstention")
            question_id = "lane_" + "".join(c if c.isalnum() or c == "_" else "_" for c in lane)
            criteria = {identity: candidates[identity] for identity in identities}
            criteria[ABSTAIN] = "The supplied state does not justify preferring a candidate."
            questions[question_id] = {
                "type": "choice",
                "instructions": (
                    f"Choose the {lane} candidate best supported by the current fog-limited "
                    "state. Use insufficient information when the evidence does not distinguish them."),
                "criteria": criteria,
            }
            question_lanes[question_id] = (lane, identities)
        if not questions:
            self.last_trace = {"status": "no contested lanes"}
            return {"turn": request["turn"], "scores": scores}
        state = {"turn": request.get("turn"), "stage": request.get("stage"),
                 "previous_plan": request.get("previous_plan"),
                 "observation": request.get("observation"),
                 "candidates": candidates}
        response = self.client({"model": self.model, "state": state, "questions": questions})
        answers = response.get("answers") if isinstance(response, dict) else None
        if not isinstance(answers, dict) or set(answers) != set(questions):
            raise SuiteError("Jev answers must cover every lane question exactly")
        trace = {}
        for question_id, (_, identities) in question_lanes.items():
            validated = validate_answer(answers[question_id], questions[question_id]["criteria"])
            accepted = (validated["confidence"] >= self.confidence_threshold
                        and validated["choice"] != ABSTAIN)
            if accepted:
                for identity in identities:
                    scores[identity] = validated["probabilities"][identity]
            trace[question_id] = {**validated, "accepted": accepted}
        self.last_trace = trace
        self.last_usage = dict(response.get("usage") or {})
        return {"turn": request["turn"], "scores": scores}


def _row(case, wording, instruction, client, model):
    options = dict(case.options)
    payload = {"model": model, "state": case.state, "questions": {"decision": {
        "type": "choice", "instructions": instruction, "criteria": options}}}
    started = time.perf_counter()
    try:
        response = client(payload)
        latency = time.perf_counter() - started
        if not isinstance(response, dict) or set(response.get("answers") or {}) != {"decision"}:
            raise SuiteError("response must contain exactly the decision answer")
        answer = validate_answer(response["answers"]["decision"], options)
        expected_probability = max(answer["probabilities"][case.expected], 1e-15)
        usage = dict(response.get("usage") or {})
        return {
            "case_id": case.id, "family": case.family, "wording": wording,
            "expected": case.expected, "choice": answer["choice"],
            "correct": answer["choice"] == case.expected,
            "probabilities": answer["probabilities"],
            "confidence": answer["confidence"],
            "brier": sum((probability - (option == case.expected)) ** 2
                         for option, probability in answer["probabilities"].items()),
            "nll": -math.log(expected_probability), "latency_seconds": latency,
            "model": response.get("model", model),
            "input_tokens": int(usage.get("input_tokens", 0)),
            "output_tokens": int(usage.get("output_tokens", 0)),
            "cost_usd": float(usage.get("cost", 0.0)),
            "harness_graph": case.harness_graph,
            "harness_expected_node": ((case.harness_candidates or {}).get(case.expected)),
        }
    except Exception as error:  # evaluation artifacts retain every attempted request
        return {"case_id": case.id, "family": case.family, "wording": wording,
                "error": type(error).__name__, "message": str(error)}


def _wilson(successes, total):
    if not total:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [center - radius, center + radius]


def _ece(rows, bins=10):
    if not rows:
        return None
    total = len(rows)
    error = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        bucket = [row for row in rows if low <= row["confidence"] <= high
                  and (index == bins - 1 or row["confidence"] < high)]
        if bucket:
            accuracy = sum(row["correct"] for row in bucket) / len(bucket)
            confidence = statistics.fmean(row["confidence"] for row in bucket)
            error += len(bucket) / total * abs(accuracy - confidence)
    return error


def summarize(rows, *, thresholds=(.5, .7, .8, .85, .9)):
    rows = list(rows)
    good = [row for row in rows if "error" not in row]
    families = {}
    for family in sorted({row["family"] for row in good}):
        items = [row for row in good if row["family"] == family]
        successes = sum(row["correct"] for row in items)
        family_selective = {}
        for threshold in thresholds:
            retained = [row for row in items if row["confidence"] >= threshold]
            family_selective[str(threshold)] = {
                "coverage": len(retained) / len(items),
                "accuracy": (sum(row["correct"] for row in retained) / len(retained)
                             if retained else None),
                "retained": len(retained),
            }
        families[family] = {
            "n": len(items), "accuracy": successes / len(items),
            "accuracy_wilson_95": _wilson(successes, len(items)),
            "mean_confidence": statistics.fmean(row["confidence"] for row in items),
            "mean_brier": statistics.fmean(row["brier"] for row in items),
            "mean_nll": statistics.fmean(row["nll"] for row in items),
            "ece_10_bin": _ece(items),
            "mean_latency_seconds": statistics.fmean(row["latency_seconds"] for row in items),
            "selective_accuracy": family_selective,
        }
    pairs = {}
    for row in good:
        pairs.setdefault(row["case_id"], []).append(row)
    paired = [items for items in pairs.values() if len(items) == 2]
    selective = {}
    for threshold in thresholds:
        retained = [row for row in good if row["confidence"] >= threshold]
        selective[str(threshold)] = {
            "coverage": len(retained) / len(good) if good else 0.0,
            "accuracy": (sum(row["correct"] for row in retained) / len(retained)
                         if retained else None),
            "retained": len(retained),
        }
    successes = sum(row["correct"] for row in good)
    return {
        "requests": len(rows), "successful_responses": len(good),
        "schema_failures": len(rows) - len(good),
        "accuracy": successes / len(good) if good else None,
        "accuracy_wilson_95": _wilson(successes, len(good)),
        "families": families,
        "rewording_agreement": (sum(items[0]["choice"] == items[1]["choice"] for items in paired)
                                / len(paired) if paired else None),
        "selective_accuracy": selective,
        "total_input_tokens": sum(row.get("input_tokens", 0) for row in good),
        "total_output_tokens": sum(row.get("output_tokens", 0) for row in good),
        "total_cost_usd": sum(row.get("cost_usd", 0.0) for row in good),
        "aggregate_latency_seconds": sum(row.get("latency_seconds", 0.0) for row in good),
        "resolved_models": sorted({row.get("model") for row in good if row.get("model")}),
    }


def run_suite(cases: Iterable[EvaluationCase], client: Callable, *, model=DEFAULT_MODEL,
              workers=4, confidence_thresholds=(.5, .7, .8, .85, .9),
              max_cost_usd=.10):
    cases = list(cases)
    if type(workers) is not int or not 1 <= workers <= 32:
        raise SuiteError("workers must be in [1, 32]")
    for case in cases:
        case.validate_harness()
    jobs = [(index, case, wording, instruction)
            for index, case in enumerate(cases)
            for wording, instruction in (("primary", case.instruction),
                                          ("alternate", case.alternate_instruction))]
    rows = {}
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(jobs)))) as pool:
        futures = {pool.submit(_row, case, wording, instruction, client, model):
                   index * 2 + (wording == "alternate")
                   for index, case, wording, instruction in jobs}
        for future in as_completed(futures):
            rows[futures[future]] = future.result()
    ordered = [rows[index] for index in sorted(rows)]
    summary = summarize(ordered, thresholds=confidence_thresholds)
    if summary["total_cost_usd"] > max_cost_usd:
        raise SuiteError(f"suite cost ${summary['total_cost_usd']:.6f} exceeds ${max_cost_usd:.6f}")
    case_digest = "sha256:" + hashlib.sha256(_canonical([
        {"id": case.id, "family": case.family, "state": case.state,
         "instruction": case.instruction, "alternate_instruction": case.alternate_instruction,
         "options": dict(case.options), "expected": case.expected,
         "harness_graph": case.harness_graph,
         "harness_candidates": dict(case.harness_candidates or {})}
        for case in cases])).hexdigest()
    return {
        "schema": "dominions_jev_evaluation_v1", "summary": summary, "rows": ordered,
        "provenance": {"created_at": datetime.now(timezone.utc).isoformat(),
                       "model": model, "graph_fingerprint": harness_fingerprint(),
                       "case_fingerprint": case_digest, "workers": min(workers, len(jobs)),
                       "case_count": len(cases),
                       "graph_bound_case_count": sum(bool(case.harness_graph) for case in cases)},
    }


def render_report(artifact) -> str:
    summary = artifact["summary"]
    provenance = artifact.get("provenance") or {}
    lines = ["# Jev harness evaluation", "",
             f"- Model: `{provenance.get('model', 'unknown')}`",
             f"- Graph fingerprint: `{provenance.get('graph_fingerprint', 'unknown')}`",
             f"- Requests: {summary['requests']}",
             f"- Schema failures: {summary['schema_failures']}",
             f"- Resolved models: `{', '.join(summary.get('resolved_models') or ['unknown'])}`",
             f"- Accuracy: {summary['accuracy']:.2%}" if summary.get("accuracy") is not None else "- Accuracy: n/a",
             f"- Rewording agreement: {summary['rewording_agreement']:.2%}" if summary.get("rewording_agreement") is not None else "- Rewording agreement: n/a",
             f"- Total cost: ${summary['total_cost_usd']:.6f}", "",
             "## Families", "",
             "| Family | N | Accuracy | Mean confidence | Brier | ECE | Mean latency |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for family, metrics in summary.get("families", {}).items():
        lines.append(f"| {family} | {metrics['n']} | {metrics['accuracy']:.2%} | "
                     f"{metrics['mean_confidence']:.3f} | {metrics['mean_brier']:.3f} | "
                     f"{metrics['ece_10_bin']:.3f} | {metrics['mean_latency_seconds'] * 1000:.0f} ms |")
    lines += ["", "## Confidence gates", "",
              "| Threshold | Retained | Coverage | Accuracy |", "|---:|---:|---:|---:|"]
    for threshold, metrics in summary.get("selective_accuracy", {}).items():
        accuracy = "n/a" if metrics["accuracy"] is None else f"{metrics['accuracy']:.2%}"
        lines.append(f"| {threshold} | {metrics['retained']} | {metrics['coverage']:.2%} | {accuracy} |")
    failures = [row for row in artifact.get("rows", []) if "error" in row]
    if failures:
        lines += ["", "## Failures", ""]
        lines.extend(f"- `{row['case_id']}`/{row['wording']}: {row['error']}: {row['message']}"
                     for row in failures)
    misses = [row for row in artifact.get("rows", [])
              if "error" not in row and not row.get("correct")]
    if misses:
        lines += ["", "## Incorrect decisions", ""]
        lines.extend(
            f"- `{row['case_id']}`/{row['wording']}: expected `{row['expected']}`, "
            f"selected `{row['choice']}` at {row['confidence']:.2f} confidence"
            for row in misses)
    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--bindings", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--max-cost-usd", type=float, default=.10)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    cases = load_cases(args.cases, args.bindings)
    if args.dry_run:
        print(json.dumps({"cases": len(cases), "requests": len(cases) * 2,
                          "graph_fingerprint": harness_fingerprint()}))
        return 0
    key = os.environ.get(args.key_env)
    if not key:
        raise SystemExit(f"{args.key_env} is required")
    artifact = run_suite(cases, OpenRouterDecisions(key), model=args.model,
                         workers=args.workers, max_cost_usd=args.max_cost_usd)
    _atomic_write(args.output, json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    report = render_report(artifact)
    if args.report:
        _atomic_write(args.report, report)
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
