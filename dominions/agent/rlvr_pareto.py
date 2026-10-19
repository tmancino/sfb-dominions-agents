"""Verifier-gated vector rewards and Pareto selection for decision layers.

RLVR consumers should keep quality, efficiency, latency, and cost as separate
objectives.  A scalar reward is only produced by an explicitly configured
consumer; this module preserves the frontier so a cheap layer is not rewarded
for being fast while being wrong.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence


class InvalidReward(ValueError):
    pass


LAYERS = ("code", "jev", "local_llm")


@dataclass(frozen=True)
class ReasoningContract:
    """Cost-ordered layers allowed to resolve one composable graph piece."""

    layers: tuple[str, ...] = LAYERS
    terminal_layer: str = "local_llm"
    objectives: tuple[str, ...] = ("quality", "latency_seconds", "cost_usd")

    def __post_init__(self):
        if (not self.layers or len(self.layers) != len(set(self.layers))
                or any(layer not in LAYERS for layer in self.layers)):
            raise InvalidReward("reasoning layers must be unique known layers")
        ranks = [LAYERS.index(layer) for layer in self.layers]
        if ranks != sorted(ranks) or self.terminal_layer not in self.layers:
            raise InvalidReward("reasoning layers must be cost ordered and include terminal_layer")
        if not self.objectives or len(self.objectives) != len(set(self.objectives)):
            raise InvalidReward("reasoning objectives must be nonempty and unique")

    @classmethod
    def from_dict(cls, raw: Mapping[str, object] | None) -> "ReasoningContract":
        raw = dict(raw or {})
        return cls(layers=tuple(raw.get("layers") or LAYERS),
                   terminal_layer=str(raw.get("terminal_layer", "local_llm")),
                   objectives=tuple(raw.get("objectives") or
                                    ("quality", "latency_seconds", "cost_usd")))

    def as_dict(self) -> dict:
        return {"layers": list(self.layers), "terminal_layer": self.terminal_layer,
                "objectives": list(self.objectives),
                "policy": "resolve at the lowest verified layer; compose evidence upward"}


@dataclass(frozen=True)
class LayerResolution:
    layer: str
    status: str
    value: object = None
    evidence: Mapping[str, object] | None = None
    verified: bool = False

    def __post_init__(self):
        if self.layer not in LAYERS or self.status not in ("resolved", "abstain", "unavailable"):
            raise InvalidReward("invalid layer resolution")


@dataclass(frozen=True)
class ResolutionTrace:
    """Inspectable result of one composable reasoning piece."""

    piece_id: str
    attempts: tuple[LayerResolution, ...]
    resolution: LayerResolution | None


def lowest_verified_resolution(contract: ReasoningContract,
                               resolutions: Sequence[LayerResolution]) -> LayerResolution | None:
    """Choose the cheapest verified answer, escalating only after no resolution."""
    by_layer = {resolution.layer: resolution for resolution in resolutions}
    if len(by_layer) != len(resolutions):
        raise InvalidReward("a layer may resolve a piece at most once")
    for layer in contract.layers:
        result = by_layer.get(layer)
        if result is not None and result.status == "resolved" and result.verified:
            return result
    return None


def resolve_piece(*, piece_id: str, contract: ReasoningContract, state: Mapping[str, object],
                  resolvers: Mapping[str, object]) -> ResolutionTrace:
    """Run injected layer primitives in order and stop at the first verified result."""
    if not piece_id:
        raise InvalidReward("reasoning piece requires an ID")
    attempts = []
    prior_evidence = []
    for layer in contract.layers:
        resolver = resolvers.get(layer)
        if not callable(resolver):
            attempts.append(LayerResolution(layer, "unavailable", verified=False))
            continue
        result = resolver(dict(state), tuple(prior_evidence))
        if not isinstance(result, LayerResolution) or result.layer != layer:
            raise InvalidReward(f"resolver for {layer} returned the wrong contract")
        attempts.append(result)
        if result.evidence:
            prior_evidence.append(dict(result.evidence))
        if result.status == "resolved" and result.verified:
            return ResolutionTrace(piece_id, tuple(attempts), result)
    return ResolutionTrace(piece_id, tuple(attempts), None)


@dataclass(frozen=True)
class Objective:
    """One independently verified Pareto dimension."""

    metric: str
    direction: str = "maximize"
    verifier: str | None = None
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self):
        if self.direction not in ("maximize", "minimize"):
            raise InvalidReward("objective direction must be maximize or minimize")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise InvalidReward("objective minimum cannot exceed maximum")


@dataclass(frozen=True)
class RewardVector:
    """An RLVR-ready sample with provenance and no implicit scalarization."""

    layer: str
    configuration: str
    values: Mapping[str, float]
    verifiers: Mapping[str, bool]
    provenance: Mapping[str, object]


LAYER_OBJECTIVES = {
    "code": (
        Objective("fact_correctness", verifier="fact_replay"),
        Objective("fact_coverage", verifier="fact_replay"),
        Objective("latency_seconds", "minimize", verifier="trace_complete"),
        Objective("cost_usd", "minimize", verifier="trace_complete"),
    ),
    "jev": (
        Objective("semantic_accuracy", verifier="held_out_label"),
        Objective("brier_score", "minimize", verifier="held_out_label"),
        Objective("accepted_coverage", verifier="held_out_label"),
        Objective("latency_seconds", "minimize", verifier="trace_complete"),
        Objective("cost_usd", "minimize", verifier="trace_complete"),
    ),
    "local_llm": (
        Objective("contract_validity", verifier="contract_replay"),
        Objective("order_legality", verifier="engine_replay"),
        Objective("strategy_value", verifier="game_replay"),
        Objective("latency_seconds", "minimize", verifier="trace_complete"),
        Objective("cost_usd", "minimize", verifier="trace_complete"),
    ),
    "end_to_end": (
        Objective("game_value", verifier="terminal_replay"),
        Objective("win", verifier="terminal_replay"),
        Objective("resource_efficiency", verifier="terminal_replay"),
        Objective("latency_seconds", "minimize", verifier="trace_complete"),
        Objective("cost_usd", "minimize", verifier="trace_complete"),
    ),
}


def reward_vector(*, layer: str, configuration: str, metrics: Mapping[str, object],
                  verifiers: Mapping[str, object], objectives: Sequence[Objective],
                  provenance: Mapping[str, object] | None = None) -> RewardVector:
    """Validate a layer sample and reject any objective without its verifier."""
    values = {}
    for objective in objectives:
        if objective.verifier and verifiers.get(objective.verifier) is not True:
            raise InvalidReward(
                f"{layer}.{objective.metric} requires verifier {objective.verifier}")
        raw = metrics.get(objective.metric)
        if type(raw) not in (int, float) or not math.isfinite(raw):
            raise InvalidReward(f"{layer}.{objective.metric} must be finite")
        value = float(raw)
        if objective.minimum is not None and value < objective.minimum:
            raise InvalidReward(f"{layer}.{objective.metric} violates minimum")
        if objective.maximum is not None and value > objective.maximum:
            raise InvalidReward(f"{layer}.{objective.metric} violates maximum")
        values[objective.metric] = value
    return RewardVector(layer=layer, configuration=configuration, values=values,
                        verifiers={key: value is True for key, value in verifiers.items()},
                        provenance=dict(provenance or {}))


def dominates(left: RewardVector, right: RewardVector,
              objectives: Sequence[Objective]) -> bool:
    """Return whether left is no worse everywhere and better somewhere."""
    if left.layer != right.layer:
        raise InvalidReward("Pareto comparisons require the same decision layer")
    no_worse, better = True, False
    for objective in objectives:
        a, b = left.values[objective.metric], right.values[objective.metric]
        if objective.direction == "maximize":
            no_worse &= a >= b
            better |= a > b
        else:
            no_worse &= a <= b
            better |= a < b
    return no_worse and better


def pareto_frontier(samples: Sequence[RewardVector],
                    objectives: Sequence[Objective]) -> list[RewardVector]:
    """Return stable-order non-dominated configurations for one layer."""
    expected = {objective.metric for objective in objectives}
    if any(set(sample.values) != expected for sample in samples):
        raise InvalidReward("every sample must cover the exact objective set")
    if samples and len({sample.layer for sample in samples}) != 1:
        raise InvalidReward("a frontier cannot mix decision layers")
    return [sample for index, sample in enumerate(samples)
            if not any(index != other and dominates(candidate, sample, objectives)
                       for other, candidate in enumerate(samples))]


def training_examples(samples: Sequence[RewardVector]) -> list[dict]:
    """Serialize verified vectors for an RLVR trainer without choosing weights."""
    return [{
        "layer": sample.layer,
        "configuration": sample.configuration,
        "reward_vector": dict(sample.values),
        "verifiers": dict(sample.verifiers),
        "provenance": dict(sample.provenance),
    } for sample in samples]


def stack_reward_vectors(*, configuration: str,
                         measurements: Mapping[str, Mapping[str, object]],
                         verifiers: Mapping[str, Mapping[str, object]],
                         objectives_by_layer: Mapping[str, Sequence[Objective]] = LAYER_OBJECTIVES,
                         provenance: Mapping[str, object] | None = None) -> list[RewardVector]:
    """Build independently verified rewards for every configured stack layer."""
    missing = set(objectives_by_layer) - set(measurements)
    if missing:
        raise InvalidReward(f"missing layer measurements: {sorted(missing)}")
    return [reward_vector(
        layer=layer, configuration=configuration, metrics=measurements[layer],
        verifiers=verifiers.get(layer, {}), objectives=objectives,
        provenance={**dict(provenance or {}), "layer": layer},
    ) for layer, objectives in objectives_by_layer.items()]
