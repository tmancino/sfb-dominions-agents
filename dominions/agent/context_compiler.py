"""Build bounded, attributable strategy context from composable fragments."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence


class ContextError(ValueError):
    pass


CONTEXT_KINDS = (
    "objective", "constraint", "fact", "assessment", "alternative",
    "unresolved", "history", "tool_result",
)
SOURCE_LAYERS = ("code", "jev", "local_llm")


def estimate_tokens(value) -> int:
    """Deterministic conservative approximation usable without a tokenizer."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode()
    return max(1, math.ceil(len(encoded) / 3.5))


@dataclass(frozen=True)
class ContextFragment:
    id: str
    kind: str
    content: Mapping[str, object]
    source_layer: str
    provenance: tuple[str, ...]
    relevance: float = 1.0
    confidence: float = 1.0
    verified: bool = False
    graph_nodes: tuple[str, ...] = ()
    turn: int | None = None
    expires_turn: int | None = None
    priority: int = 0
    tokens: int = field(default=0)

    def __post_init__(self):
        if (not self.id or self.kind not in CONTEXT_KINDS
                or self.source_layer not in SOURCE_LAYERS or not self.provenance):
            raise ContextError("context fragment requires identity, kind, layer, and provenance")
        if (not 0 <= self.relevance <= 1 or not 0 <= self.confidence <= 1
                or type(self.priority) is not int or not 0 <= self.priority <= 3):
            raise ContextError("invalid fragment relevance, confidence, or priority")
        if self.tokens == 0:
            object.__setattr__(self, "tokens", estimate_tokens(self.content) + 12)
        if type(self.tokens) is not int or self.tokens < 1:
            raise ContextError("fragment token estimate must be positive")

    def utility(self, active_nodes: set[str]) -> float:
        graph_bonus = .35 if active_nodes.intersection(self.graph_nodes) else 0
        verification = 1.0 if self.verified else .55
        recency = 1.0 if self.turn is None else 1 + min(max(self.turn, 0), 200) / 2000
        return (1 + self.priority) * (self.relevance + graph_bonus) * self.confidence * verification * recency

    def as_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "content": dict(self.content),
                "source_layer": self.source_layer, "provenance": list(self.provenance),
                "confidence": self.confidence, "verified": self.verified,
                "graph_nodes": list(self.graph_nodes), "turn": self.turn,
                "tokens": self.tokens}


@dataclass(frozen=True)
class ContextBudget:
    total_tokens: int = 6000
    layer_tokens: Mapping[str, int] = field(default_factory=lambda: {
        "code": 2400, "jev": 1800, "local_llm": 1800})

    def __post_init__(self):
        if type(self.total_tokens) is not int or self.total_tokens < 256:
            raise ContextError("context budget must be at least 256 tokens")
        if (set(self.layer_tokens) != set(SOURCE_LAYERS)
                or any(type(value) is not int or value < 0 for value in self.layer_tokens.values())):
            raise ContextError("context budget requires nonnegative tokens for every layer")


class StrategyContextCompiler:
    """Select the highest intelligence-density fragments under explicit budgets."""

    def __init__(self, budget: ContextBudget | None = None):
        self.budget = budget or ContextBudget()

    def needs_selection(self, fragments: Sequence[ContextFragment], *, turn: int) -> bool:
        """Avoid semantic curation when deterministic inclusion already fits."""
        current = {}
        for fragment in fragments:
            if fragment.expires_turn is not None and fragment.expires_turn < turn:
                continue
            current.setdefault(fragment.id, fragment)
        totals = {layer: 0 for layer in SOURCE_LAYERS}
        for fragment in current.values():
            totals[fragment.source_layer] += fragment.tokens
        return (sum(totals.values()) > self.budget.total_tokens
                or any(totals[layer] > self.budget.layer_tokens[layer]
                       for layer in SOURCE_LAYERS))

    def compile(self, fragments: Sequence[ContextFragment], *, turn: int,
                active_nodes: Sequence[str] = (),
                focus_scores: Mapping[str, float] | None = None) -> dict:
        if len(fragments) > 512:
            raise ContextError("context compiler accepts at most 512 fragments")
        active = set(active_nodes)
        focus_scores = dict(focus_scores or {})
        if any(type(score) not in (int, float) or not math.isfinite(score)
               or not 0 <= score <= 1 for score in focus_scores.values()):
            raise ContextError("context focus scores must be finite probabilities")

        def utility(fragment):
            return fragment.utility(active) * (.5 + focus_scores.get(fragment.id, .5))

        deduplicated = {}
        for fragment in fragments:
            if not isinstance(fragment, ContextFragment):
                raise ContextError("context compiler accepts ContextFragment values")
            if fragment.expires_turn is not None and fragment.expires_turn < turn:
                continue
            current = deduplicated.get(fragment.id)
            if current is None or utility(fragment) > utility(current):
                deduplicated[fragment.id] = fragment
        ranked = sorted(deduplicated.values(), key=lambda fragment: (
            fragment.priority,
            utility(fragment) / fragment.tokens,
            utility(fragment),
            fragment.id), reverse=True)
        selected, total, by_layer = [], 0, {layer: 0 for layer in SOURCE_LAYERS}
        omitted = {"expired_or_duplicate": len(fragments) - len(ranked),
                   "budget": 0}
        for fragment in ranked:
            if (total + fragment.tokens > self.budget.total_tokens
                    or by_layer[fragment.source_layer] + fragment.tokens
                    > self.budget.layer_tokens[fragment.source_layer]):
                omitted["budget"] += 1
                continue
            selected.append(fragment)
            total += fragment.tokens
            by_layer[fragment.source_layer] += fragment.tokens
        grouped = {kind: [] for kind in CONTEXT_KINDS}
        for fragment in selected:
            grouped[fragment.kind].append(fragment.as_dict())
        return {"schema": "dominions_strategy_context_v1", "turn": turn,
                "active_graph_nodes": sorted(active), "token_budget": self.budget.total_tokens,
                "estimated_tokens": total, "tokens_by_layer": by_layer,
                "focus_source": "semantic_curator" if focus_scores else "deterministic",
                "sections": {kind: values for kind, values in grouped.items() if values},
                "omitted": omitted,
                "query_policy": "request omitted observation sections through the read-only query contract"}


def strategy_fragments(request: Mapping, compact_state: Mapping,
                       evidence: Mapping) -> list[ContextFragment]:
    """Convert runtime state and model evidence into independently testable pieces."""
    turn = int(request.get("turn", 0))
    operations = compact_state.get("strategy_operations") or ()
    active_nodes = tuple(str(operation.get("node_id")) for operation in operations)
    fragments = [ContextFragment("current-objective", "objective", {
            "stage": request.get("stage"), "mode": request.get("mode"),
            "candidate_ids": list((request.get("candidates") or {}).keys()),
        }, "code", ("runtime:current-request",), verified=True,
            graph_nodes=active_nodes, turn=turn, priority=3),
        ContextFragment("code-facts", "fact", evidence.get("code_facts") or {},
                        "code", ("runtime:deterministic-fact-builders",), verified=True,
                        graph_nodes=active_nodes, turn=turn, priority=3),
    ]
    for key in ("own_state", "province_totals", "relevant_provinces", "own_unit_groups",
                "thrones", "nation_scores", "sightings", "recent_battles"):
        fragments.append(ContextFragment(
            f"visible:{key}", "fact", {key: compact_state.get(key)}, "code",
            (f"observation:fog-limited:{key}",), verified=True,
            graph_nodes=active_nodes, turn=turn, priority=2 if key in {
                "own_state", "relevant_provinces", "thrones"} else 1))
    for operation in operations:
        identity, node = str(operation.get("id")), str(operation.get("node_id"))
        fragments.append(ContextFragment(
            f"operation:{identity}", "alternative", dict(operation), "code",
            (f"strategy-graph:{node}",), verified=True, graph_nodes=(node,),
            turn=turn, priority=2))
    for identity, result in (evidence.get("judgments") or {}).items():
        accepted = result.get("accepted") is True
        fragments.append(ContextFragment(
            f"jev:{identity}", "assessment" if accepted else "unresolved",
            {"question": identity, "choice": result.get("choice"),
             "probabilities": result.get("probabilities")},
            "jev", (f"jev:{identity}",), confidence=float(result.get("confidence", 0)),
            verified=accepted, graph_nodes=active_nodes, turn=turn,
            priority=2 if identity.startswith("war_posture") else 1))
    for identity, result in (evidence.get("candidates") or {}).items():
        fragments.append(ContextFragment(
            f"candidate:{identity}", "alternative",
            {"candidate_id": identity, "judgment": result.get("choice"),
             "probabilities": result.get("probabilities")},
            "jev", (f"jev:candidate:{identity}",),
            confidence=float(result.get("confidence", 0)),
            verified=result.get("accepted") is True, graph_nodes=active_nodes, turn=turn))
    previous = request.get("previous_plan")
    if previous:
        fragments.append(ContextFragment(
            "previous-plan", "history", previous, "local_llm",
            ("runtime:previous-policy-response",), confidence=.7, turn=turn - 1))
    for index, result in enumerate(request.get("query_results") or ()):
        fragments.append(ContextFragment(
            f"tool-result:{index}", "tool_result", result, "code",
            ("runtime:read-only-tool",), verified=True, turn=turn, priority=3))
    return fragments
