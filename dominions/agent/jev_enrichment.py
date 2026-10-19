"""Compose small Jev judgments into evidence for the local reasoning model.

Jev never selects or writes an order here.  It classifies bounded views of the
fog-limited state and current candidate catalog.  The existing local model then
receives the original request plus the typed evidence packet and remains the
only model whose response reaches ``ResearchPolicy``.
"""
from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass

ABSTAIN = "insufficient_information"
DEFAULT_MODEL = "typesafe/jev-1.13"
DEFAULT_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"

FACETS = {
    "strategic_pressure": {
        "opportunity": "The visible position presents a clear strategic opportunity.",
        "stable": "The visible position is stable without an urgent opportunity or threat.",
        "threatened": "The visible position contains an urgent strategic threat.",
        ABSTAIN: "The visible evidence does not establish the strategic pressure.",
    },
    "operational_readiness": {
        "ready": "The visible forces and positions support committing to a major action.",
        "constrained": "A useful action is possible but visible constraints materially limit it.",
        "unready": "The visible forces and positions do not support a major commitment.",
        ABSTAIN: "The visible evidence does not establish readiness.",
    },
    "information_quality": {
        "adequate": "The visible evidence is adequate for choosing among the supplied plans.",
        "partial": "The evidence supports only a cautious or reversible choice.",
        "weak": "Important unknowns make a committed choice unsafe.",
        ABSTAIN: "The quality of the visible evidence cannot be determined.",
    },
    "research_posture": {
        "strong": "The visible research position supports the current strategic demands.",
        "viable": "The visible research position is usable but has meaningful gaps.",
        "weak": "The visible research position materially limits available plans.",
        ABSTAIN: "The visible evidence does not establish the research posture.",
    },
    "resource_posture": {
        "surplus": "Visible resources support discretionary investment.",
        "balanced": "Visible resources support current commitments with little excess.",
        "constrained": "Visible resources force material tradeoffs among current commitments.",
        ABSTAIN: "The visible evidence does not establish the resource posture.",
    },
}

CANDIDATE_JUDGMENT = {
    "supported": "The visible state and accepted facet evidence support this candidate.",
    "contradicted": "The visible state or accepted facet evidence contradict this candidate.",
    ABSTAIN: "The supplied evidence does not distinguish whether this candidate is suitable.",
}

CONTEXT_FOCUS = {
    "include": "This fragment materially helps the local model make the current strategic decision.",
    "defer": "This fragment can be omitted now or retrieved later through a read-only query.",
    ABSTAIN: "The supplied manifest does not establish this fragment's current relevance.",
}

WAR_POSTURE = {
    "continue_war": "Continue the war because its visible objectives remain worth pursuing.",
    "seek_terms": "Seek a negotiated settlement while preserving a defensible position.",
    "disengage": "End or leave the war because its visible costs or risks outweigh its aims.",
    ABSTAIN: "The visible facts do not establish whether the war should continue.",
}


class JevError(ValueError):
    pass


@dataclass(frozen=True)
class QuestionSpec:
    """One independently executable semantic judgment in the evidence graph."""

    id: str
    instructions: str
    options: dict[str, str]
    state: dict


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _validate(answer, options) -> dict:
    if not isinstance(answer, dict) or answer.get("type") != "choice":
        raise JevError("Jev answer must be a typed choice")
    probabilities = answer.get("probabilities")
    if not isinstance(probabilities, dict) or set(probabilities) != set(options):
        raise JevError("Jev probabilities must cover the exact choice set")
    try:
        probabilities = {key: float(value) for key, value in probabilities.items()}
        confidence = float(answer["confidence"])
    except (KeyError, TypeError, ValueError) as error:
        raise JevError("Jev probabilities and confidence must be numeric") from error
    if (any(not math.isfinite(value) or not 0 <= value <= 1
            for value in (*probabilities.values(), confidence))
            or not math.isclose(sum(probabilities.values()), 1.0, abs_tol=.011)):
        raise JevError("Jev probabilities must be finite, bounded, and normalized")
    choice = answer.get("choice")
    if choice not in options or choice != max(probabilities, key=probabilities.get):
        raise JevError("Jev choice must be the highest-probability supplied option")
    return {"choice": choice, "confidence": confidence, "probabilities": probabilities}


class JevDecisions:
    """Dependency-free transport for the OpenRouter Decisions endpoint."""

    needs_network = True

    def __init__(self, api_key, *, endpoint=DEFAULT_ENDPOINT, timeout=30, retries=2):
        if not api_key:
            raise JevError("Jev API key is required")
        self.api_key, self.endpoint = api_key, endpoint
        self.timeout, self.retries = timeout, retries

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
            time.sleep(.25 * (2 ** attempt))
        raise AssertionError("unreachable Jev retry loop")


def compact_request(request) -> dict:
    """Bound the legal player observation without inventing or calculating judgments."""
    observation = request.get("observation") or {}
    candidates = {}
    targets = set()
    for identity, candidate in (request.get("candidates") or {}).items():
        features = candidate.get("features") or {}
        goals = [goal for goal in features.get("goals", ()) if type(goal) is int]
        targets.update(goals)
        candidates[identity] = {
            "plan": candidate.get("plan"), "score": candidate.get("score"),
            "value": candidate.get("value"), "horizon": candidate.get("horizon"),
            "route": features.get("route"), "goals": goals,
        }
    province_counts, province_details = Counter(), []
    nation = observation.get("nation_id")
    for province in observation.get("provinces") or ():
        owner = province.get("owner")
        province_counts[(owner, "provinces")] += 1
        province_counts[(owner, "forts")] += int(bool(province.get("has_fort")))
        province_counts[(owner, "labs")] += int(bool(province.get("has_lab")))
        if (province.get("province_id") in targets or province.get("has_fort")
                or owner not in (None, 0, nation)):
            province_details.append({key: province.get(key) for key in (
                "province_id", "owner", "has_fort", "has_lab", "has_temple",
                "defense", "gem_income", "neighbours")})
    owners = sorted({key[0] for key in province_counts if key[0] is not None}, key=str)
    unit_counts = Counter()
    for unit in observation.get("units") or ():
        if unit.get("nation") == nation:
            unit_counts[(unit.get("province"), bool(unit.get("is_commander",
                         unit.get("squad_id") is None)), unit.get("type_id"))] += 1
    state = observation.get("nation_state") or {}
    scalar_state = {key: value for key, value in state.items()
                    if value is None or isinstance(value, (str, int, float, bool))}
    compact = {
        "turn": request.get("turn"), "stage": request.get("stage"),
        "nation_id": nation, "candidates": candidates,
        "own_state": scalar_state,
        "province_totals": [{"owner": owner,
                             "provinces": province_counts[(owner, "provinces")],
                             "forts": province_counts[(owner, "forts")],
                             "labs": province_counts[(owner, "labs")]}
                            for owner in owners],
        "relevant_provinces": province_details[:96],
        "own_unit_groups": [{"province": key[0], "commander": key[1],
                             "type_id": key[2], "count": count}
                            for key, count in sorted(unit_counts.items(), key=lambda item: str(item[0]))],
        "thrones": observation.get("thrones"),
        "nation_scores": observation.get("nation_scores"),
        "sightings": (observation.get("sightings") or [])[:64],
        "recent_battles": (observation.get("battles") or [])[-4:],
        "strategy_operations": [{key: operation.get(key) for key in (
            "id", "node_id", "value", "basis", "bindings", "reasoning")}
            for operation in (request.get("strategy_operations") or ())[:128]],
    }
    if len(_canonical(compact)) > 24 * 1024:
        compact["own_unit_groups"] = compact["own_unit_groups"][:64]
        compact["relevant_provinces"] = compact["relevant_provinces"][:48]
        compact["recent_battles"] = []
    if len(_canonical(compact)) > 24 * 1024:
        raise JevError("compact Jev state exceeds 24 KiB")
    return compact


def attack_facts(request) -> dict:
    """Deterministically identify current reports in which our nation was attacked."""
    observation = request.get("observation") or {}
    turn, us = observation.get("turn"), observation.get("nation_id")
    attacks = []
    for message in observation.get("messages") or ():
        outcome = message.get("battle_outcome") or {}
        summary = message.get("battle_summary") or {}
        replay = summary.get("replay") or {}
        attacker, defender = replay.get("attacker_nation"), replay.get("defender_nation")
        if (outcome.get("report_turn") == turn and outcome.get("observer_side") == "defender"
                and defender == us and type(attacker) is int and attacker != us):
            attacks.append({"attacker_nation": attacker,
                            "province_id": replay.get("province_id"),
                            "decoded": summary.get("decoded") is True})
    return {"attacked_this_turn": bool(attacks), "attacks": attacks,
            "basis": "current native battle reports; no model inference"}


def core_questions(state, facts) -> list[QuestionSpec]:
    visible = {key: value for key, value in state.items() if key != "candidates"}
    return [QuestionSpec(
        id=name,
        instructions=f"Classify {name.replace('_', ' ')} from only the visible state.",
        options=options,
        state={**visible, "code_facts": facts},
    ) for name, options in FACETS.items()]


def war_questions(state, facts) -> list[QuestionSpec]:
    """Add one independent posture judgment for each deterministically seen attacker."""
    return [QuestionSpec(
        id=f"war_posture_{attack['attacker_nation']}",
        instructions=("Choose the appropriate posture toward the nation that attacked us. "
                      "Treat code_facts as facts and do not invent diplomatic history."),
        options=WAR_POSTURE,
        state={"turn": state["turn"], "stage": state["stage"],
               "attacker_nation": attack["attacker_nation"],
               "attack": attack, "code_facts": facts,
               "candidate_summaries": state["candidates"]},
    ) for attack in facts.get("attacks", ())]


def operation_questions(state, facts) -> list[QuestionSpec]:
    """Evaluate only graph operations whose node contract admits Jev."""
    return [QuestionSpec(
        id=f"operation_fit:{operation['id']}",
        instructions=("Classify whether this currently feasible graph operation is supported "
                      "by the supplied visible evidence. Do not change its graph contract."),
        options=CANDIDATE_JUDGMENT,
        state={"turn": state["turn"], "operation": operation,
               "code_facts": facts, "own_state": state["own_state"],
               "relevant_provinces": state["relevant_provinces"]},
    ) for operation in state.get("strategy_operations", ())
        if "jev" in ((operation.get("reasoning") or {}).get("layers") or ())]


class JevEvidenceComposer:
    """Enrich an ordinary local-model request; never return a Jev decision directly."""

    needs_network = True

    def __init__(self, local_model, jev_client, *, model=DEFAULT_MODEL,
                 confidence_threshold=.8, workers=8, fact_builders=None,
                 question_builders=None, context_compiler=None,
                 context_selection=True, batch_size=8, batch_bytes=28 * 1024):
        if not callable(local_model) or not callable(jev_client):
            raise JevError("local model and Jev client must be callable")
        if not 0 <= confidence_threshold <= 1 or not 1 <= workers <= 32:
            raise JevError("invalid confidence threshold or worker count")
        if type(batch_size) is not int or not 1 <= batch_size <= 32:
            raise JevError("batch_size must be between 1 and 32")
        if type(batch_bytes) is not int or not 1024 <= batch_bytes <= 28 * 1024:
            raise JevError("batch_bytes must be between 1024 and 28672")
        self.batch_size, self.batch_bytes = batch_size, batch_bytes
        self.local_model, self.jev_client, self.model = local_model, jev_client, model
        self.confidence_threshold, self.workers = confidence_threshold, workers
        self.fact_builders = tuple(fact_builders or (attack_facts,))
        self.question_builders = tuple(question_builders or (
            core_questions, war_questions, operation_questions))
        if not all(callable(item) for item in self.fact_builders + self.question_builders):
            raise JevError("fact and question builders must be callable")
        if context_compiler is None:
            from dominions.agent.context_compiler import StrategyContextCompiler
            context_compiler = StrategyContextCompiler()
        if (not callable(getattr(context_compiler, "compile", None))
                or not callable(getattr(context_compiler, "needs_selection", None))):
            raise JevError("context compiler must provide compile and needs_selection")
        self.context_compiler = context_compiler
        if type(context_selection) is not bool:
            raise JevError("context_selection must be boolean")
        self.context_selection = context_selection
        self.last_trace, self.last_usage = {}, {}

    def _batch_payload(self, questions):
        states = {_canonical(question.state) for question in questions}
        shared = len(states) == 1
        return {"model": self.model,
                "state": questions[0].state if shared else {
                    "question_states": {q.id: q.state for q in questions}},
                "questions": {q.id: {
                    "type": "choice", "criteria": q.options,
                    "instructions": q.instructions if shared else (
                        f"Use only state.question_states[{json.dumps(q.id)}]. " + q.instructions),
                } for q in questions}}

    def _send_batch(self, questions):
        started = time.perf_counter()
        response = self.jev_client(self._batch_payload(questions))
        answers = response.get("answers") if isinstance(response, dict) else None
        if not isinstance(answers, dict) or set(answers) != {q.id for q in questions}:
            raise JevError("Jev response must cover the requested batch exactly")
        results = {q.id: _validate(answers[q.id], q.options) for q in questions}
        usage = dict(response.get("usage") or {})
        return results, {"input_tokens": int(usage.get("input_tokens", 0)),
                         "output_tokens": int(usage.get("output_tokens", 0)),
                         "cost": float(usage.get("cost", 0.0)),
                         "latency_seconds": time.perf_counter() - started}

    def _run_questions(self, questions):
        """Pack bounded requests, deduplicate shared state, and dispatch concurrently.

        Only independent questions belong in one wave. All packets are validated
        before submission so oversized questions cannot cause partial dispatch.
        """
        questions = tuple(questions)
        if len({q.id for q in questions}) != len(questions):
            raise JevError("duplicate question IDs in batch wave")
        batches, batch = [], []
        for question in questions:
            trial = [*batch, question]
            if batch and (len(trial) > self.batch_size or
                          len(_canonical(self._batch_payload(trial))) > self.batch_bytes):
                batches.append(batch)
                batch = []
            batch.append(question)
            if len(_canonical(self._batch_payload(batch))) > self.batch_bytes:
                raise JevError("individual Jev question exceeds batch byte budget")
        if batch:
            batches.append(batch)
        results, usages = {}, []
        with ThreadPoolExecutor(max_workers=min(self.workers, max(1, len(batches)))) as pool:
            futures = [pool.submit(self._send_batch, packet) for packet in batches]
            for future in as_completed(futures):
                answers, usage = future.result()
                results.update(answers)
                usages.append(usage)
        return {q.id: results[q.id] for q in questions}, usages

    def _build_evidence(self, request):
        fact_started = time.perf_counter()
        state = compact_request(request)
        facts = {}
        for builder in self.fact_builders:
            produced = builder(request)
            overlap = set(facts) & set(produced)
            if overlap:
                raise JevError(f"code fact builders produced duplicate keys: {sorted(overlap)}")
            facts.update(produced)
        fact_latency = time.perf_counter() - fact_started
        questions = [question for builder in self.question_builders
                     for question in builder(state, facts)]
        if len({question.id for question in questions}) != len(questions):
            raise JevError("Jev question builders produced duplicate IDs")
        jev_started = time.perf_counter()
        judgment_results, usages = self._run_questions(questions)
        accepted_judgments = {
            name: {"choice": result["choice"], "confidence": result["confidence"]}
            for name, result in judgment_results.items()
            if result["confidence"] >= self.confidence_threshold and result["choice"] != ABSTAIN
        }
        candidate_questions = [QuestionSpec(
            identity, "Classify whether this candidate is supported by the visible evidence.",
            CANDIDATE_JUDGMENT,
            {"turn": state["turn"], "stage": state["stage"],
             "candidate_id": identity, "candidate": candidate,
             "code_facts": facts, "accepted_judgments": accepted_judgments,
             "relevant_provinces": state["relevant_provinces"],
             "own_state": state["own_state"]})
            for identity, candidate in state["candidates"].items()]
        candidate_results, candidate_usages = self._run_questions(candidate_questions)
        usages.extend(candidate_usages)
        packet = {
            "schema": "dominions_jev_evidence_v1",
            "role": "advisory semantic evidence for the local model; never an order selector",
            "confidence_threshold": self.confidence_threshold,
            "code_facts": facts,
            "judgments": {name: {**result,
                                  "accepted": result["confidence"] >= self.confidence_threshold
                                  and result["choice"] != ABSTAIN}
                          for name, result in sorted(judgment_results.items())},
            "candidates": {identity: {**result,
                                      "accepted": result["confidence"] >= self.confidence_threshold
                                      and result["choice"] != ABSTAIN}
                           for identity, result in sorted(candidate_results.items())},
        }
        usage = {key: sum(item[key] for item in usages)
                 for key in ("input_tokens", "output_tokens", "cost")}
        trace = {
            "code": {"latency_seconds": fact_latency, "cost_usd": 0.0,
                     "fact_builders": len(self.fact_builders), "facts": len(facts),
                     "verifiers": {"trace_complete": True}},
            "jev": {"latency_seconds": time.perf_counter() - jev_started,
                    "cost_usd": usage["cost"], "calls": len(usages),
                    "accepted": sum(item["accepted"] for item in packet["judgments"].values())
                                + sum(item["accepted"] for item in packet["candidates"].values()),
                    "total": len(packet["judgments"]) + len(packet["candidates"]),
                    "request_latency_seconds": sum(item["latency_seconds"] for item in usages),
                    "verifiers": {"trace_complete": True, "schema_valid": True}},
        }
        return packet, usage, trace

    def _context_focus(self, fragments, active_nodes):
        """Let Jev curate primitive outputs; deterministic budgets remain authoritative."""
        questions = [QuestionSpec(
            fragment.id,
            "Decide whether this primitive output belongs in the local model's current context.",
            CONTEXT_FOCUS, {"active_graph_nodes": list(active_nodes), "fragment": {
                "id": fragment.id, "kind": fragment.kind,
                "content": dict(fragment.content), "source_layer": fragment.source_layer,
                "provenance": list(fragment.provenance),
                "confidence": fragment.confidence, "verified": fragment.verified,
                "graph_nodes": list(fragment.graph_nodes), "tokens": fragment.tokens,
            }}) for fragment in fragments]
        results, usages = self._run_questions(questions)
        scores = {identity: (result["probabilities"]["include"]
                             if result["confidence"] >= self.confidence_threshold else .5)
                  for identity, result in results.items()}
        usage = {key: sum(item[key] for item in usages)
                 for key in ("input_tokens", "output_tokens", "cost")}
        return scores, results, usage, len(usages)

    def __call__(self, request):
        from dominions.agent.context_compiler import strategy_fragments

        overall_started = time.perf_counter()
        enriched = deepcopy(request)
        try:
            evidence, usage, layers = self._build_evidence(request)
            enriched["code_facts"] = evidence["code_facts"]
            enriched["jev_evidence"] = evidence
            self.last_trace = {"schema": "dominions_decision_stack_trace_v1",
                               "status": "enriched", "evidence": evidence,
                               "layers": layers}
            self.last_usage = {"jev": usage}
        except Exception as error:  # local model remains available when optional enrichment fails
            self.last_trace = {"schema": "dominions_decision_stack_trace_v1",
                               "status": "degraded", "error": type(error).__name__,
                               "message": str(error), "layers": {
                                   "jev": {"status": "unavailable", "cost_usd": 0.0,
                                           "verifiers": {"trace_complete": False}}}}
            self.last_usage = {"jev": {}}
            enriched["code_facts"] = attack_facts(request)
            enriched["jev_evidence"] = {
                "schema": "dominions_jev_evidence_v1", "status": "unavailable",
                "error": type(error).__name__, "message": str(error),
                "code_facts": enriched["code_facts"]}
        compact = compact_request(request)
        operations = compact.get("strategy_operations") or ()
        active_nodes = [str(operation.get("node_id")) for operation in operations]
        fragments = strategy_fragments(request, compact, enriched["jev_evidence"])
        focus_scores, focus_trace = {}, {"status": "disabled"}
        needs_selection = self.context_compiler.needs_selection(
            fragments, turn=int(request.get("turn", 0)))
        if (self.context_selection and needs_selection
                and self.last_trace.get("status") == "enriched"):
            try:
                focus_started = time.perf_counter()
                focus_scores, focus_results, focus_usage, focus_calls = self._context_focus(
                    fragments, active_nodes)
                focus_trace = {"status": "available", "fragments": focus_results}
                layer = self.last_trace["layers"]["jev"]
                layer["calls"] += focus_calls
                layer["cost_usd"] += focus_usage["cost"]
                layer["latency_seconds"] += time.perf_counter() - focus_started
                focus_trace["calls"] = focus_calls
                jev_usage = self.last_usage["jev"]
                for key in ("input_tokens", "output_tokens", "cost"):
                    jev_usage[key] = jev_usage.get(key, 0) + focus_usage[key]
            except Exception as error:
                focus_trace = {"status": "unavailable", "error": type(error).__name__,
                               "message": str(error)}
        elif self.context_selection and not needs_selection:
            focus_trace = {"status": "unnecessary",
                           "basis": "all fragments fit deterministic budgets"}
        context = self.context_compiler.compile(
            fragments, turn=int(request.get("turn", 0)), active_nodes=active_nodes,
            focus_scores=focus_scores)
        original_observation = request.get("observation") or {}
        enriched["observation"] = {
            "turn": original_observation.get("turn"),
            "nation_id": original_observation.get("nation_id"),
            "context_compiled": True,
            "available_query_sections": sorted(original_observation),
        }
        enriched["strategy_context"] = context
        self.last_trace["context"] = {
            "estimated_tokens": context["estimated_tokens"],
            "token_budget": context["token_budget"],
            "tokens_by_layer": context["tokens_by_layer"],
            "omitted": context["omitted"], "curator": focus_trace}
        local_started = time.perf_counter()
        answer = self.local_model(enriched)
        local_usage = dict(getattr(self.local_model, "last_usage", {}) or {})
        self.last_usage["local"] = local_usage
        local_cost = local_usage.get("cost", local_usage.get("cost_usd", 0.0))
        self.last_trace.setdefault("layers", {})["local_llm"] = {
            "latency_seconds": time.perf_counter() - local_started,
            "cost_usd": float(local_cost or 0.0),
            "usage": local_usage,
            "verifiers": {"trace_complete": True}}
        self.last_trace["latency_seconds"] = time.perf_counter() - overall_started
        return answer
