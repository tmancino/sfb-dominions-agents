"""Composable strategy definitions and game-local adaptive instances.

Definitions describe reusable, versioned intent.  Operations bind a definition to
current actors, targets, costs and estimates.  Instances are immutable snapshots of
what one game selected and observed; reconciliation produces a new revision.

This module is deliberately small.  It supplies the common contract around existing
specialists instead of replacing their native legality, combat, recruitment or
movement checks.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from dataclasses import dataclass, field, replace
from math import isfinite, sqrt
from types import MappingProxyType
from typing import Iterable, Mapping

from dominions.agent.beliefs.store import TableSpec
from dominions.agent.joint_plans import JointPlan, select
from dominions.agent.rlvr_pareto import InvalidReward, ReasoningContract


class GraphError(ValueError):
    """A strategy definition or bound operation violates the graph contract."""


@dataclass(frozen=True)
class ParameterSpec:
    kind: str
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[object, ...] = ()

    def __post_init__(self):
        if self.kind not in {"number", "integer", "boolean", "string"}:
            raise GraphError(f"unknown parameter kind {self.kind!r}")
        if ((self.minimum is not None or self.maximum is not None)
                and self.kind not in {"number", "integer"}):
            raise GraphError("parameter bounds require a numeric kind")
        bounds = [value for value in (self.minimum, self.maximum) if value is not None]
        if any(type(value) not in (int, float) or not isfinite(value) for value in bounds):
            raise GraphError("parameter bounds must be finite numbers")
        if (self.minimum is not None and self.maximum is not None
                and self.minimum > self.maximum):
            raise GraphError("parameter minimum exceeds maximum")

    def validate(self, name: str, value):
        valid = ((self.kind == "number" and type(value) in (int, float) and isfinite(value))
                 or (self.kind == "integer" and type(value) is int)
                 or (self.kind == "boolean" and type(value) is bool)
                 or (self.kind == "string" and type(value) is str))
        if not valid:
            raise GraphError(f"parameter {name!r} must have kind {self.kind}")
        if self.minimum is not None and value < self.minimum:
            raise GraphError(f"parameter {name!r} is below minimum {self.minimum}")
        if self.maximum is not None and value > self.maximum:
            raise GraphError(f"parameter {name!r} exceeds maximum {self.maximum}")
        if self.choices and value not in self.choices:
            raise GraphError(f"parameter {name!r} must be one of {self.choices}")
        return value


@dataclass(frozen=True)
class GraphOverlay:
    scope: str
    values: Mapping
    experiment_id: str
    arm: str
    evidence: tuple[str, ...]

    def __post_init__(self):
        if not self.scope or not self.experiment_id or not self.arm or not self.evidence:
            raise GraphError("graph overlay requires scope, experiment, arm and evidence")
        object.__setattr__(self, "values", _frozen_map(self.values))


STRATEGY_GRAPH_INSTANCES = TableSpec("strategy_graph_instance", {
    "id": "TEXT", "definition_id": "TEXT", "definition_version": "INTEGER",
    "revision": "INTEGER", "parent_revision": "INTEGER", "selected": "TEXT",
    "statuses": "TEXT", "bindings": "TEXT", "reasons": "TEXT",
}, key=("definition_id", "revision"))


def _frozen_map(value: Mapping | None) -> Mapping:
    return MappingProxyType(dict(value or {}))


@dataclass(frozen=True)
class Predicate:
    fact: str
    op: str = "eq"
    value: object = True

    def evaluate(self, facts: Mapping) -> bool:
        if self.fact not in facts:
            return False
        actual = facts[self.fact]
        if self.op == "eq":
            return actual == self.value
        if self.op == "ne":
            return actual != self.value
        if self.op == "gte":
            return actual >= self.value
        if self.op == "lte":
            return actual <= self.value
        if self.op == "in":
            return actual in self.value
        if self.op == "truthy":
            return bool(actual)
        raise GraphError(f"unknown predicate operation {self.op!r}")


@dataclass(frozen=True)
class CompletionReceipt:
    operation_id: str
    turn: int
    status: str
    evidence: tuple[str, ...]
    basis: str

    def __post_init__(self):
        if (not self.operation_id or type(self.turn) is not int
                or self.status not in {"completed", "failed", "blocked", "cancelled"}
                or not self.evidence or not self.basis):
            raise GraphError("completion receipt needs identity, turn, status, evidence and basis")


@dataclass(frozen=True)
class CompletionContract:
    operation_id: str
    all_of: tuple[Predicate, ...] = ()
    any_of: tuple[Predicate, ...] = ()

    def observe(self, facts: Mapping, *, turn: int,
                evidence: tuple[str, ...]) -> CompletionReceipt | None:
        complete = (all(predicate.evaluate(facts) for predicate in self.all_of)
                    and (not self.any_of or any(predicate.evaluate(facts) for predicate in self.any_of)))
        if not complete:
            return None
        return CompletionReceipt(self.operation_id, turn, "completed", evidence,
                                 "all declared observable completion predicates satisfied")


@dataclass(frozen=True)
class GraphNode:
    id: str
    kind: str
    after: tuple[str, ...] = ()
    any_after: tuple[str, ...] = ()
    subgraph: str | None = None
    parameters: Mapping = field(default_factory=dict)
    when: tuple[Predicate, ...] = ()
    tool_bundles: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    reasoning: ReasoningContract = field(default_factory=ReasoningContract)

    def __post_init__(self):
        if not self.id or self.kind not in {"objective", "capability", "operation", "action", "review"}:
            raise GraphError(f"invalid graph node {self.id!r} kind {self.kind!r}")
        object.__setattr__(self, "parameters", _frozen_map(self.parameters))
        if not isinstance(self.reasoning, ReasoningContract):
            raise GraphError(f"graph node {self.id!r} requires a reasoning contract")


@dataclass(frozen=True)
class GraphDefinition:
    id: str
    version: int
    nodes: tuple[GraphNode, ...]
    nations: tuple[int, ...] = ()
    parent: str | None = None
    parameters: Mapping = field(default_factory=dict)
    parameter_schema: Mapping[str, ParameterSpec] = field(default_factory=dict)

    def __post_init__(self):
        if not self.id or type(self.version) is not int or self.version < 1:
            raise GraphError("graph identity and positive integer version are required")
        object.__setattr__(self, "parameters", _frozen_map(self.parameters))
        object.__setattr__(self, "parameter_schema", _frozen_map(self.parameter_schema))
        unknown_parameters = set(self.parameters) - set(self.parameter_schema)
        if self.parameter_schema and unknown_parameters:
            raise GraphError(f"parameters missing schema: {sorted(unknown_parameters)}")
        for name, spec in self.parameter_schema.items():
            if not isinstance(spec, ParameterSpec):
                raise GraphError(f"invalid parameter schema for {name}")
            if name in self.parameters:
                spec.validate(name, self.parameters[name])
        ids = [node.id for node in self.nodes]
        if len(ids) != len(set(ids)):
            raise GraphError("duplicate graph node")
        known = set(ids)
        for node in self.nodes:
            missing = (set(node.after) | set(node.any_after)) - known
            if missing and not self.parent:
                raise GraphError(f"unknown dependency {sorted(missing)} in {node.id}")
        visiting: set[str] = set()
        visited: set[str] = set()
        by_id = {node.id: node for node in self.nodes}

        def visit(identity: str):
            if identity in visiting:
                raise GraphError(f"cycle through {identity}")
            if identity in visited:
                return
            visiting.add(identity)
            node = by_id[identity]
            for dependency in (*node.after, *node.any_after):
                if dependency in by_id:
                    visit(dependency)
            visiting.remove(identity)
            visited.add(identity)

        for identity in ids:
            visit(identity)

    @classmethod
    def from_dict(cls, raw: Mapping) -> "GraphDefinition":
        try:
            nodes = tuple(GraphNode(
                id=str(node.get("id", "")), kind=str(node.get("kind", "")),
                after=tuple(node.get("after") or ()),
                any_after=tuple(node.get("any_after") or ()),
                subgraph=node.get("subgraph"), parameters=node.get("parameters") or {},
                when=tuple(Predicate(str(p.get("fact", "")), str(p.get("op", "eq")), p.get("value", True))
                           for p in node.get("when") or ()),
                tool_bundles=tuple(str(item) for item in node.get("tool_bundles") or ()),
                tools=tuple(str(item) for item in node.get("tools") or ()),
                reasoning=ReasoningContract.from_dict(node.get("reasoning")),
            ) for node in raw.get("nodes") or ())
        except InvalidReward as error:
            raise GraphError(str(error)) from error
        schema = {str(name): ParameterSpec(
            kind=str(spec.get("kind", "")), minimum=spec.get("minimum"),
            maximum=spec.get("maximum"), choices=tuple(spec.get("choices") or ()))
            for name, spec in (raw.get("parameter_schema") or {}).items()}
        return cls(id=str(raw.get("id", "")), version=raw.get("version"), nodes=nodes,
                   nations=tuple(int(n) for n in raw.get("nations") or ()),
                   parent=raw.get("parent"), parameters=raw.get("parameters") or {},
                   parameter_schema=schema)


@dataclass(frozen=True)
class GraphPatch:
    """A finding-backed candidate replacement for one graph definition."""

    parent_id: str
    parent_version: int
    replacement: GraphDefinition
    claims: tuple[str, ...]
    experiments: tuple[str, ...]
    expected_behavior: str
    rollback_version: int

    @classmethod
    def from_dict(cls, raw: Mapping) -> "GraphPatch":
        return cls(
            parent_id=str(raw.get("parent_id", "")),
            parent_version=raw.get("parent_version"),
            replacement=GraphDefinition.from_dict(raw.get("replacement") or {}),
            claims=tuple(str(x) for x in raw.get("claims") or ()),
            experiments=tuple(str(x) for x in raw.get("experiments") or ()),
            expected_behavior=str(raw.get("expected_behavior") or ""),
            rollback_version=raw.get("rollback_version"),
        )


def validate_graph_patch(patch: GraphPatch, definitions: Mapping[str, GraphDefinition]) -> dict[str, GraphDefinition]:
    """Return a candidate library if a patch is attributable and structurally valid."""
    parent = definitions.get(patch.parent_id)
    if parent is None or parent.version != patch.parent_version:
        raise GraphError("graph patch parent identity/version is stale or unknown")
    if patch.replacement.id != parent.id or patch.replacement.version != parent.version + 1:
        raise GraphError("graph patch must replace the parent ID at exactly the next version")
    if patch.rollback_version != parent.version:
        raise GraphError("graph patch rollback must name the parent version")
    if not patch.claims or not patch.experiments or not patch.expected_behavior.strip():
        raise GraphError("graph patch needs claims, experiments and expected behavior")
    if (patch.replacement.nodes == parent.nodes
            and dict(patch.replacement.parameters) == dict(parent.parameters)
            and dict(patch.replacement.parameter_schema) == dict(parent.parameter_schema)
            and patch.replacement.parent == parent.parent
            and patch.replacement.nations == parent.nations):
        raise GraphError("graph patch changes only the version")
    candidate = dict(definitions)
    candidate[parent.id] = patch.replacement
    # Resolving every definition catches parent/subgraph fallout, not only the patch.
    composer = StrategyComposer(candidate)
    for identity in candidate:
        composer.expanded(identity)
    return candidate


def graph_definition_dict(definition: GraphDefinition) -> dict:
    return {
        "id": definition.id, "version": definition.version,
        "nations": list(definition.nations), "parent": definition.parent,
        "parameters": dict(definition.parameters),
        "parameter_schema": {
            name: {"kind": spec.kind, "minimum": spec.minimum,
                   "maximum": spec.maximum, "choices": list(spec.choices)}
            for name, spec in definition.parameter_schema.items()},
        "nodes": [{"id": node.id, "kind": node.kind, "after": list(node.after),
                   "any_after": list(node.any_after), "subgraph": node.subgraph,
                   "parameters": dict(node.parameters),
                   "when": [{"fact": item.fact, "op": item.op, "value": item.value}
                            for item in node.when],
                   "tool_bundles": list(node.tool_bundles), "tools": list(node.tools),
                   "reasoning": node.reasoning.as_dict()}
                  for node in definition.nodes],
    }


@dataclass(frozen=True)
class MaterializedGraphPatch:
    path: object
    sha256: str


def materialize_graph_patch(patch: GraphPatch, definitions: Mapping[str, GraphDefinition], output_dir):
    """Write an immutable, canonical candidate artifact after full validation."""
    from pathlib import Path

    validate_graph_patch(patch, definitions)
    payload = {"schema": "dominions_strategy_graph_patch_v1", "patch": {
        "parent_id": patch.parent_id, "parent_version": patch.parent_version,
        "replacement": graph_definition_dict(patch.replacement),
        "claims": list(patch.claims), "experiments": list(patch.experiments),
        "expected_behavior": patch.expected_behavior,
        "rollback_version": patch.rollback_version,
    }}
    encoded = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()
    digest = "sha256:" + hashlib.sha256(encoded).hexdigest()
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"{patch.replacement.id}.v{patch.replacement.version}.json"
    if destination.exists():
        if destination.read_bytes() != encoded:
            raise GraphError(f"immutable graph patch destination already differs: {destination}")
        return MaterializedGraphPatch(destination, digest)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_bytes(encoded)
    temporary.replace(destination)
    return MaterializedGraphPatch(destination, digest)


def validate_generated_graph(raw: Mapping, *, library: Mapping[str, GraphDefinition],
                             max_nodes: int = 128) -> GraphDefinition:
    """Accept model-proposed structure only inside known graph contracts."""
    if type(max_nodes) is not int or not 1 <= max_nodes <= 512:
        raise GraphError("generated graph node bound must be in [1, 512]")
    if not str(raw.get("id", "")).startswith("generated."):
        raise GraphError("generated graph IDs must use the generated.* namespace")
    definition = GraphDefinition.from_dict(raw)
    if definition.parent not in library:
        raise GraphError("generated graph must specialize a known parent")
    candidate = dict(library)
    candidate[definition.id] = definition
    composer = StrategyComposer(candidate)
    expanded = composer.expanded(definition.id)
    if len(expanded.nodes) > max_nodes:
        raise GraphError(f"generated graph exceeds {max_nodes} resolved nodes")
    return definition


def validate_generated_selection(operation_ids, candidates: Mapping[str, "Operation"]):
    """Bind model output to this turn's already-grounded operation catalogue."""
    if not isinstance(operation_ids, (list, tuple)) or len(operation_ids) > 128:
        raise GraphError("generated selection must be a bounded list")
    if len(operation_ids) != len(set(operation_ids)):
        raise GraphError("generated selection contains duplicate operations")
    unknown = [identity for identity in operation_ids if identity not in candidates]
    if unknown:
        raise GraphError(f"generated selection references unknown operation(s) {unknown}")
    return [candidates[identity] for identity in operation_ids]


@dataclass(frozen=True)
class Operation:
    """One currently feasible binding of a reusable strategy operation."""

    id: str
    graph_id: str
    node_id: str
    ready_turn: int
    deadline: int | None
    probability: float
    benefit: float
    expected_loss: float
    opportunity_cost: float
    uncertainty: float = 0.0
    duration: int = 1
    actor_ids: frozenset[int] = frozenset()
    per_turn_costs: Mapping[str, float] = field(default_factory=dict)
    costs: Mapping[str, float] = field(default_factory=dict)
    exclusive: frozenset[str] = frozenset()
    bindings: Mapping = field(default_factory=dict)
    basis: str = ""
    evidence: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "costs", _frozen_map(self.costs))
        object.__setattr__(self, "per_turn_costs", _frozen_map(self.per_turn_costs))
        object.__setattr__(self, "bindings", _frozen_map(self.bindings))
        numbers = (self.probability, self.benefit, self.expected_loss,
                   self.opportunity_cost, self.uncertainty,
                   *self.costs.values(), *self.per_turn_costs.values())
        if (not self.id or not self.graph_id or not self.node_id or not self.basis
                or not self.evidence or any(type(v) not in (int, float) or not isfinite(v) for v in numbers)):
            raise GraphError(f"operation {self.id!r} lacks finite values, basis or evidence")
        if not 0 <= self.probability <= 1 or self.uncertainty < 0:
            raise GraphError(f"operation {self.id!r} has invalid probability/uncertainty")
        if any(value < 0 for value in self.costs.values()):
            raise GraphError(f"operation {self.id!r} has a negative resource cost")
        if (type(self.duration) is not int or self.duration < 1
                or any(type(actor) is not int or actor <= 0 for actor in self.actor_ids)
                or any(value < 0 for value in self.per_turn_costs.values())):
            raise GraphError(f"operation {self.id!r} has invalid duration, actors or per-turn costs")
        if self.deadline is not None and type(self.deadline) is not int:
            raise GraphError(f"operation {self.id!r} has invalid deadline")

    @property
    def value(self) -> float:
        """Risk-adjusted current value; uncertainty is an explicit conservative debit."""
        return (self.probability * self.benefit - self.expected_loss
                - self.opportunity_cost - self.uncertainty * abs(self.benefit))

    def value_at(self, turn: int, discount: float = 0.9) -> float:
        if not 0 < discount <= 1:
            raise GraphError("operation discount must be in (0, 1]")
        return self.value * discount ** max(0, self.ready_turn - turn)


@dataclass(frozen=True)
class StrategyInstance:
    definition_id: str
    definition_version: int
    nation_id: int
    turn: int
    revision: int
    statuses: Mapping[str, str]
    bindings: Mapping = field(default_factory=dict)
    selected: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    parent_revision: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "statuses", _frozen_map(self.statuses))
        object.__setattr__(self, "bindings", _frozen_map(self.bindings))

    def as_dict(self) -> dict:
        return {
            "definition_id": self.definition_id,
            "definition_version": self.definition_version,
            "nation_id": self.nation_id,
            "turn": self.turn,
            "revision": self.revision,
            "parent_revision": self.parent_revision,
            "statuses": dict(self.statuses),
            "bindings": dict(self.bindings),
            "selected": list(self.selected),
            "reasons": list(self.reasons),
        }


def record_instance(store, instance: StrategyInstance) -> int:
    """Persist a revision beside the observations that caused it."""
    if store is None:
        return 0
    store.register(STRATEGY_GRAPH_INSTANCES)
    row = {
        "turn": instance.turn, "turn_seen": instance.turn,
        "confidence": 1.0, "basis": "adaptive strategy graph runtime",
        "id": f"{instance.definition_id}@r{instance.revision}",
        "definition_id": instance.definition_id,
        "definition_version": instance.definition_version,
        "revision": instance.revision,
        "parent_revision": instance.parent_revision,
        "selected": json.dumps(instance.selected),
        "statuses": json.dumps(dict(instance.statuses), sort_keys=True),
        "bindings": json.dumps(dict(instance.bindings), sort_keys=True),
        "reasons": json.dumps(instance.reasons),
    }
    return store.write(STRATEGY_GRAPH_INSTANCES.name, [row])


def apply_completion_receipts(instance: StrategyInstance,
                              receipts: Iterable[CompletionReceipt], *, turn: int) -> StrategyInstance:
    """Advance an instance only from typed, attributable observations."""
    statuses = dict(instance.statuses)
    reasons = list(instance.reasons)
    for receipt in receipts:
        if receipt.turn > turn:
            raise GraphError(f"completion receipt for {receipt.operation_id} is from the future")
        if receipt.operation_id not in statuses:
            raise GraphError(f"completion receipt names unknown operation {receipt.operation_id}")
        statuses[receipt.operation_id] = receipt.status
        reasons.append(f"{receipt.operation_id} {receipt.status}: {receipt.basis}; evidence={list(receipt.evidence)}")
    return StrategyInstance(
        definition_id=instance.definition_id, definition_version=instance.definition_version,
        nation_id=instance.nation_id, turn=turn, revision=instance.revision + 1,
        parent_revision=instance.revision, statuses=statuses,
        bindings=instance.bindings,
        selected=tuple(identity for identity in instance.selected
                       if statuses.get(identity) == "selected"),
        reasons=tuple(reasons))


@dataclass(frozen=True)
class Composition:
    selected: tuple[str, ...]
    total_value: float
    values: Mapping[str, float]
    rejected: Mapping[str, str]
    instance: StrategyInstance


@dataclass(frozen=True)
class ExpandedGraph:
    definition_id: str
    nodes: Mapping[str, GraphNode]
    parameters: Mapping
    provenance: Mapping[str, tuple[str, ...]]
    overlays: tuple[GraphOverlay, ...]

    def __post_init__(self):
        object.__setattr__(self, "nodes", _frozen_map(self.nodes))
        object.__setattr__(self, "parameters", _frozen_map(self.parameters))
        object.__setattr__(self, "provenance", _frozen_map(self.provenance))

    def tool_scope(self, node_ids: Iterable[str]) -> dict[str, list[str]]:
        unknown = set(node_ids) - set(self.nodes)
        if unknown:
            raise GraphError(f"tool scope names unknown graph nodes {sorted(unknown)}")
        bundles, tools = [], []
        for identity in node_ids:
            node = self.nodes[identity]
            bundles.extend(node.tool_bundles)
            tools.extend(node.tools)
        return {"bundles": list(dict.fromkeys(bundles)),
                "tools": list(dict.fromkeys(tools))}

    def reasoning_plan(self, node_ids: Iterable[str]) -> dict[str, dict]:
        """Expose cost-ordered resolution contracts for selected graph pieces."""
        unknown = set(node_ids) - set(self.nodes)
        if unknown:
            raise GraphError(f"reasoning plan names unknown graph nodes {sorted(unknown)}")
        return {identity: self.nodes[identity].reasoning.as_dict() for identity in node_ids}


class StrategyComposer:
    """Validate operations and choose one resource-consistent current portfolio."""

    def __init__(self, definitions: Mapping[str, GraphDefinition]):
        self.definitions = dict(definitions)
        for identity, definition in self.definitions.items():
            if identity != definition.id:
                raise GraphError(f"definition key {identity!r} does not match {definition.id!r}")
        for definition in self.definitions.values():
            if definition.parent and definition.parent not in self.definitions:
                raise GraphError(f"unknown parent graph {definition.parent!r}")
            for node in definition.nodes:
                if node.subgraph and node.subgraph not in self.definitions:
                    raise GraphError(f"unknown subgraph {node.subgraph!r}")

    def resolved(self, identity: str) -> tuple[dict[str, GraphNode], dict]:
        """Resolve parent defaults into a nation-specific definition.

        Children may override a node only with the same kind. Parameters merge
        base-to-specific; the returned dictionaries are new and cannot mutate a
        registered definition.
        """
        if identity not in self.definitions:
            raise GraphError(f"unknown graph {identity!r}")
        chain = []
        seen = set()
        current = self.definitions[identity]
        while current is not None:
            if current.id in seen:
                raise GraphError(f"parent cycle through {current.id}")
            seen.add(current.id)
            chain.append(current)
            current = self.definitions.get(current.parent) if current.parent else None
        nodes: dict[str, GraphNode] = {}
        parameters = {}
        for definition in reversed(chain):
            parameters.update(definition.parameters)
            for node in definition.nodes:
                if node.id in nodes and nodes[node.id].kind != node.kind:
                    raise GraphError(f"{identity} changes inherited node kind for {node.id}")
                nodes[node.id] = node
        # Revalidate dependency shape after inheritance/overrides.
        known = set(nodes)
        for node in nodes.values():
            missing = (set(node.after) | set(node.any_after)) - known
            if missing:
                raise GraphError(f"unknown inherited dependency {sorted(missing)} in {node.id}")
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node_id: str):
            if node_id in visiting:
                raise GraphError(f"inherited graph cycle through {node_id}")
            if node_id in visited:
                return
            visiting.add(node_id)
            node = nodes[node_id]
            for dependency in (*node.after, *node.any_after):
                visit(dependency)
            visiting.remove(node_id)
            visited.add(node_id)

        for node_id in nodes:
            visit(node_id)
        return nodes, parameters

    def _resolved_parameter_schema(self, identity: str) -> dict[str, ParameterSpec]:
        chain = []
        current = self.definitions[identity]
        while current is not None:
            chain.append(current)
            current = self.definitions.get(current.parent) if current.parent else None
        schema = {}
        for definition in reversed(chain):
            schema.update(definition.parameter_schema)
        return schema

    def expanded(self, identity: str, *, overlays: Iterable[GraphOverlay] = ()) -> ExpandedGraph:
        """Recursively mount subgraphs as one namespaced executable DAG.

        A mount is a DAG macro. Its child roots inherit the mount's incoming
        dependencies and guards; dependencies on the mount are rewritten to the
        child terminals. Graph-ID overlays tune every mount of a reusable graph,
        while path overlays (for example ``raids/flank``) tune one occurrence.
        """
        overlays = tuple(overlays)
        if any(not isinstance(overlay, GraphOverlay) for overlay in overlays):
            raise GraphError("expanded graph overlays must be GraphOverlay values")
        used_overlays: set[int] = set()

        def apply_parameters(graph_id, path, defaults, injected):
            schema = self._resolved_parameter_schema(graph_id)
            if schema and set(injected) - set(schema):
                raise GraphError(
                    f"subgraph mount {path!r} passes undeclared parameters "
                    f"{sorted(set(injected) - set(schema))}")
            values = {**defaults, **injected}
            evidence = []
            for index, overlay in enumerate(overlays):
                if overlay.scope not in {graph_id, path}:
                    continue
                used_overlays.add(index)
                for name, value in overlay.values.items():
                    if name not in schema:
                        raise GraphError(
                            f"parameter overlay {overlay.scope!r} names undeclared parameter {name!r}")
                    schema[name].validate(name, value)
                    values[name] = value
                evidence.extend(overlay.evidence)
            for name, spec in schema.items():
                if name in values:
                    spec.validate(name, values[name])
            return values, tuple(dict.fromkeys(evidence))

        def replace_dependencies(values, replacements):
            result = []
            for value in values:
                result.extend(replacements.get(value, (value,)))
            return tuple(dict.fromkeys(result))

        def build(graph_id, path, stack, *, injected=None, entry_after=(),
                  entry_any=(), entry_when=(), entry_provenance=(),
                  entry_tool_bundles=(), entry_tools=()):
            if graph_id in stack:
                raise GraphError("subgraph cycle through " + " -> ".join((*stack, graph_id)))
            resolved, defaults = self.resolved(graph_id)
            parameters, local_provenance = apply_parameters(
                graph_id, path, defaults, injected or {})
            provenance = tuple(dict.fromkeys((*entry_provenance, *local_provenance)))
            local_ids = {node_id: f"{path}/{node_id}" if path else node_id
                         for node_id in resolved}
            roots = {node_id for node_id, node in resolved.items()
                     if not node.after and not node.any_after}
            flat = {}
            evidence_by_node = {}
            replacements = {}
            for node_id, node in resolved.items():
                full_id = local_ids[node_id]
                after = tuple(local_ids[item] for item in node.after)
                any_after = tuple(local_ids[item] for item in node.any_after)
                when = tuple(node.when)
                if node_id in roots:
                    after = tuple(dict.fromkeys((*entry_after, *after)))
                    any_after = tuple(dict.fromkeys((*entry_any, *any_after)))
                    when = tuple((*entry_when, *when))
                node_parameters = {**parameters, **dict(node.parameters)}
                tool_bundles = tuple(dict.fromkeys(
                    (*entry_tool_bundles, *node.tool_bundles)))
                tools = tuple(dict.fromkeys((*entry_tools, *node.tools)))
                if not node.subgraph:
                    flat[full_id] = GraphNode(
                        full_id, node.kind, after, any_after, None,
                        node_parameters, when, tool_bundles, tools, node.reasoning)
                    evidence_by_node[full_id] = provenance
                    continue
                children, child_evidence, terminals, _ = build(
                    node.subgraph, full_id, (*stack, graph_id),
                    injected=dict(node.parameters), entry_after=after,
                    entry_any=any_after, entry_when=when,
                    entry_provenance=provenance,
                    entry_tool_bundles=tool_bundles, entry_tools=tools)
                if not children or not terminals:
                    raise GraphError(f"subgraph mount {full_id} has no executable nodes")
                flat.update(children)
                evidence_by_node.update(child_evidence)
                replacements[full_id] = terminals
            if replacements:
                flat = {node_id: GraphNode(
                    node.id, node.kind,
                    replace_dependencies(node.after, replacements),
                    replace_dependencies(node.any_after, replacements),
                    None, node.parameters, node.when, node.tool_bundles, node.tools,
                    node.reasoning)
                    for node_id, node in flat.items()}
            dependencies = {dependency for node in flat.values()
                            for dependency in (*node.after, *node.any_after)}
            terminals = tuple(node_id for node_id in flat if node_id not in dependencies)
            return flat, evidence_by_node, terminals, parameters

        nodes, provenance, _, parameters = build(identity, "", ())
        unused = [overlay.scope for index, overlay in enumerate(overlays)
                  if index not in used_overlays]
        if unused:
            raise GraphError(f"parameter overlay scope did not match graph or mount: {unused}")
        return ExpandedGraph(identity, nodes, parameters, provenance, overlays)

    def compose(self, *, nation_id: int, turn: int, operations: Iterable[Operation],
                capacities: Mapping[str, float | None], definition_id: str | None = None,
                revision: int = 0, facts: Mapping | None = None,
                completed_nodes: Iterable[str] = (),
                overlays: Iterable[GraphOverlay] = ()) -> Composition:
        operations = tuple(operations)
        if definition_id is None:
            graph_ids = {operation.graph_id for operation in operations}
            if len(graph_ids) > 1:
                raise GraphError(f"one composition cannot mix graph definitions {sorted(graph_ids)}")
            definition_id = next(iter(graph_ids), next(iter(self.definitions), ""))
        if definition_id not in self.definitions:
            raise GraphError(f"unknown graph {definition_id!r}")
        definition = self.definitions[definition_id]
        if definition.nations and nation_id not in definition.nations:
            raise GraphError(f"graph {definition_id} does not support nation {nation_id}")
        node_map = dict(self.expanded(definition_id, overlays=overlays).nodes)
        nodes = set(node_map)
        facts = facts or {}
        completed_nodes = set(completed_nodes)
        unknown_completed = completed_nodes - nodes
        if unknown_completed:
            raise GraphError(f"unknown completed nodes {sorted(unknown_completed)}")
        node_states: dict[str, str] = {}

        def state(node_id: str) -> str:
            if node_id in node_states:
                return node_states[node_id]
            node = node_map[node_id]
            if node_id in completed_nodes:
                result = "completed"
            elif any(not predicate.evaluate(facts) for predicate in node.when):
                result = "guard_false"
            elif any(state(dependency) != "completed" for dependency in node.after):
                result = "waiting"
            elif node.any_after and not any(state(dependency) == "completed" for dependency in node.any_after):
                result = "waiting"
            else:
                result = "ready"
            node_states[node_id] = result
            return result

        for node_id in node_map:
            state(node_id)
        values: dict[str, float] = {}
        rejected: dict[str, str] = {}
        eligible: list[Operation] = []
        for operation in operations:
            if operation.graph_id != definition_id or operation.node_id not in nodes:
                rejected[operation.id] = "operation does not bind this graph/node"
            elif node_states[operation.node_id] != "ready":
                rejected[operation.id] = f"graph node is {node_states[operation.node_id]}"
            elif operation.deadline is not None and operation.ready_turn > operation.deadline:
                rejected[operation.id] = "misses deadline"
            elif operation.value_at(turn) <= 0:
                rejected[operation.id] = "nonpositive risk-adjusted value"
            else:
                values[operation.id] = operation.value_at(turn)
                eligible.append(operation)
        result = select([JointPlan(o.id, o.value_at(turn), dict(o.costs), o.exclusive) for o in eligible],
                        dict(capacities))
        selected = tuple(result["selected"])
        statuses = dict(node_states)
        statuses.update({operation.id: ("selected" if operation.id in selected else "deferred")
                    for operation in eligible}
        )
        statuses.update({identity: "blocked" for identity in rejected})
        bindings = {}
        for operation in eligible:
            if operation.id in selected:
                bindings.update(operation.bindings)
        instance = StrategyInstance(
            definition_id=definition.id, definition_version=definition.version,
            nation_id=nation_id, turn=turn, revision=revision, statuses=statuses,
            bindings=bindings, selected=selected,
            reasons=tuple(f"{identity}: {reason}" for identity, reason in sorted(rejected.items())))
        return Composition(selected, float(result["value"]), _frozen_map(values),
                           _frozen_map(rejected), instance)


def reconcile(instance: StrategyInstance, *, receipts: Mapping[str, str], turn: int,
              operations: Iterable[Operation], capacities: Mapping[str, float | None],
              composer: StrategyComposer) -> StrategyInstance:
    """Apply observed receipts and compose replacements as a new game-local revision."""
    allowed = {"completed", "failed", "blocked", "cancelled"}
    unknown = set(receipts) - set(instance.statuses)
    if unknown or any(status not in allowed for status in receipts.values()):
        raise GraphError(f"invalid receipt identities/statuses: {sorted(unknown)} {dict(receipts)}")
    statuses = dict(instance.statuses)
    reasons = list(instance.reasons)
    for identity, status in receipts.items():
        statuses[identity] = status
        reasons.append(f"{identity} {status}")
    terminal = {identity for identity, status in receipts.items()
                if status in {"completed", "failed", "cancelled"}}
    remaining = [operation for operation in operations if operation.id not in terminal]
    replacement = composer.compose(
            nation_id=instance.nation_id, turn=turn, operations=remaining,
            capacities=capacities, definition_id=instance.definition_id,
            revision=instance.revision + 1,
            completed_nodes=[identity for identity, status in instance.statuses.items()
                             if status == "completed"])
    statuses.update(replacement.instance.statuses)
    return StrategyInstance(
        definition_id=instance.definition_id, definition_version=instance.definition_version,
        nation_id=instance.nation_id, turn=turn, revision=instance.revision + 1,
        parent_revision=instance.revision, statuses=statuses,
        bindings=replacement.instance.bindings, selected=replacement.selected,
        reasons=tuple(reasons) + replacement.instance.reasons)


def advance_instance(previous: Mapping | None, current: StrategyInstance, *,
                     observed_owners: Mapping[int, int | None]) -> StrategyInstance:
    """Carry one game-local instance forward using observable province outcomes.

    This is the expansion slice's first reconciliation adapter.  Other graph
    families will supply their own typed receipts rather than infer completion
    from a province owner.
    """
    if not previous or previous.get("definition_id") != current.definition_id:
        return current
    statuses = dict(previous.get("statuses") or {})
    reasons = list(previous.get("reasons") or ())
    old_selected = tuple(previous.get("selected") or ())
    old_bindings = previous.get("bindings") or {}
    old_target = old_bindings.get("target")
    new_selected = set(current.selected)
    for identity in old_selected:
        if old_target is not None and observed_owners.get(int(old_target)) == current.nation_id:
            statuses[identity] = "completed"
            reasons.append(f"{identity}: observed target {old_target} owned")
        elif identity not in new_selected:
            statuses[identity] = "cancelled"
            reasons.append(f"{identity}: branch replaced after state change")
    statuses.update(current.statuses)
    return StrategyInstance(
        definition_id=current.definition_id,
        definition_version=current.definition_version,
        nation_id=current.nation_id,
        turn=current.turn,
        revision=int(previous.get("revision", 0)) + 1,
        parent_revision=int(previous.get("revision", 0)),
        statuses=statuses,
        bindings=current.bindings,
        selected=current.selected,
        reasons=tuple(reasons) + current.reasons,
    )


BASE_EXPANSION = GraphDefinition.from_dict({
    "id": "shared.expansion", "version": 1,
    "nodes": [
        {"id": "expand", "kind": "objective"},
        {"id": "select_target", "kind": "capability", "after": ["expand"]},
        {"id": "field_party", "kind": "capability", "after": ["select_target"]},
        {"id": "capture", "kind": "operation", "after": ["field_party"]},
        {"id": "review", "kind": "review", "after": ["capture"]},
    ],
})

ULM_EXPANSION = GraphDefinition.from_dict({
    "id": "ulm_ma.expansion", "version": 1, "nations": [60],
    "parent": "shared.expansion", "nodes": [],
    "parameters": {"last_turn": 12, "recipe_source": "expansion_forces.yaml"},
})


@dataclass(frozen=True)
class UlmExpansionComposition:
    composition: Composition | None
    selected_row: Mapping | None
    instance: StrategyInstance
    candidates: tuple[Mapping, ...]
    operations: tuple[Operation, ...] = ()


def ulm_expansion_operations(obs, ctx, site, production_caps) -> UlmExpansionComposition:
    """Bind measured MA Ulm expansion recipes to current targets and choose a branch.

    Existing expansion-force code remains the source of reachability, recruitment,
    identity and matchup evidence.  This layer supplies comparable current values,
    exclusivity and a revisionable strategy instance; it does not authorize attack.
    """
    from dominions.agent import expansion_forces
    from dominions.agent.strategy_portfolio import ModuleParameters, ResearchBinding
    from dominions.agent.value import province_value

    binding = ResearchBinding.from_mapping(
        ctx.features.get("strategy_experiment"), turn=obs.turn)
    expansion_parameters = ModuleParameters.from_mapping(
        (binding.modules.get("expansion") or {}) if binding else None)

    rows = tuple(expansion_forces.candidates(obs, ctx, site, production_caps))
    composer = StrategyComposer({BASE_EXPANSION.id: BASE_EXPANSION,
                                 ULM_EXPANSION.id: ULM_EXPANSION})
    if not rows:
        instance = StrategyInstance(
            definition_id=ULM_EXPANSION.id, definition_version=ULM_EXPANSION.version,
            nation_id=obs.nation_id, turn=obs.turn, revision=0,
            statuses={"expand": "blocked"},
            reasons=("no supported current expansion recipe",))
        return UlmExpansionComposition(None, None, instance, (), ())

    operations = []
    by_id = {}
    costs = ctx.features.get("unit_costs") or {}
    for row in rows:
        evidence = row["evidence"]
        wins, trials = int(evidence["wins"]), int(evidence["trials"])
        # Beta(1,1) posterior mean; evidence remains small and scoped.  The
        # posterior standard error becomes a conservative value debit.
        probability = (wins + 1) / (trials + 2)
        standard_error = sqrt(probability * (1 - probability) / (trials + 3))
        expected_loss = 0.0
        total = max(1, sum(row["troops"].values()))
        retained = min(total, float(evidence.get("survivors", 0)))
        loss_fraction = 1 - retained / total
        for type_id, count in row["troops"].items():
            expected_loss += float((costs.get(type_id) or {}).get("gold", 0)) * count * loss_fraction
        identity = f"capture:{row['target']}:{row['recipe']}"
        operation = Operation(
            id=identity, graph_id=ULM_EXPANSION.id, node_id="capture",
            ready_turn=int(row["earliest_capture_turn"]),
            deadline=int(expansion_forces.catalogue()["last_turn"]),
            probability=probability,
            benefit=province_value(ctx.features.get("beliefs"), obs.turn, row["target"]),
            expected_loss=expected_loss,
            opportunity_cost=float(row["gold_remaining"]),
            # Retain uncertainty without allowing three small trials to erase
            # every candidate before campaign calibration exists.
            uncertainty=standard_error * 0.1,
            costs={"gold": float(row["gold_remaining"])},
            exclusive=frozenset({f"claim:province:{row['target']}", f"queue:{site}"}),
            bindings={"target": row["target"], "recipe": row["recipe"],
                      "leader_type": row["leader"], "formation":
                      expansion_forces.catalogue()["recipes"][row["recipe"]]["formation"]},
            basis="Beta-smoothed measured matchup benefit minus purchase and expected persistent losses",
            evidence=(f"expansion_forces:{row['recipe']}:{row['enemy']['family']}:{wins}/{trials}",),
        )
        operations.append(operation)
        by_id[identity] = row
    # Recruitment uses this local composition during the economy lane, before
    # the national portfolio is built. Apply research knobs here so a measured
    # expansion arm can change the actual recipe, not merely a later score.
    from dataclasses import replace as _replace
    scored = [_replace(operation,
                       benefit=operation.benefit * expansion_parameters.benefit_multiplier,
                       costs={key: value * expansion_parameters.cost_multiplier
                              for key, value in operation.costs.items()},
                       uncertainty=operation.uncertainty + expansion_parameters.uncertainty_add,
                       deadline=(operation.deadline + expansion_parameters.deadline_delta
                                 if operation.deadline is not None else None))
              for operation in operations] if expansion_parameters.enabled else []
    required_gold = max((operation.costs["gold"] for operation in scored), default=0)
    composition = composer.compose(
        nation_id=obs.nation_id, turn=obs.turn, operations=scored,
        capacities={"gold": required_gold}, definition_id=ULM_EXPANSION.id,
        facts={"nation_id": obs.nation_id, "turn": obs.turn},
        completed_nodes={"expand", "select_target", "field_party"})
    selected_row = by_id[composition.selected[0]] if composition.selected else None
    return UlmExpansionComposition(composition, selected_row, composition.instance, rows,
                                   tuple(operations))


# ---------------------------------------------------------------------------
# Research progression graph
# ---------------------------------------------------------------------------
#
# WHY THIS EXISTS.  `agent/lanes/magic.MageDecider.research_school` grew into a
# chain of seven independent steps, each able to answer `None` and hand the
# question to the next one.  PR #1541 fixed the worst consequence of that shape
# (a guard that answered "not this one" and named nothing, so Evocation won by
# default for fifteen straight turns while 200+ Earth gems sat idle), but the
# shape itself is the defect: there is no plan anywhere, only a queue of
# patches.  This is the plan, expressed in the graph machinery this module
# already provides for expansion.
#
# The progression is the user's stated priority order (2026-09-19): forge line
# first (Ulm is a smith nation -- Golem Construction and Forge of the Ancients),
# then the summon line (Troll King's Court, then Contact Iron Angel), then the
# global-ritual line (Riches from Beneath, then Earth Blood Deep Well and
# Mechanical Militia), and Evocation or any other school only after those are
# satisfied.
#
# THERE IS NO WAR BRANCH, BY DIRECTION (user, 2026-09-19): "the war branch should
# not be tied to research at all but instead to strategic factors".  War belongs
# to the STRATEGIC decisions -- recruitment mix, defence posture, army
# composition, and diplomacy (`agent/war_focus.py`, `agent/decider.py`'s
# diplomacy lane, `agent/pact_review.py`, `agent/early_outreach.py`) -- not to
# which magic school the research queue points at.  PR #1543 had already measured
# that the branch bought nothing: across the 44 v12 games of rounds 24-34 the
# agent scripted 73,630 combat spells, of which 1,110 (1.5%) were Evocation and
# every one of them was the SAME spell, Magma Eruption, at research level 6.  A
# war could therefore only ever buy a level that changes no battle, while
# interrupting the Enchantment line that leads to the large summons.  The whole
# branch is removed rather than gated harder, so no confidence in any war can
# reach the research queue at all.

#: Research school index -> native name, for evidence strings only.
RESEARCH_SCHOOL_NAMES = {0: "Conjuration", 1: "Alteration", 2: "Evocation",
                         3: "Construction", 4: "Enchantment", 5: "Thaumaturgy",
                         6: "Blood Magic"}

BASE_RESEARCH = GraphDefinition.from_dict({
    "id": "shared.research", "version": 1,
    "nodes": [
        {"id": "research", "kind": "objective"},
        # The default progression is a chain: a line is only ready once the line
        # before it is satisfied.  That sequencing is the graph's job, not an
        # `if` in a decider.
        {"id": "forge_line", "kind": "operation", "after": ["research"]},
        {"id": "summon_line", "kind": "operation", "after": ["forge_line"]},
        {"id": "global_line", "kind": "operation", "after": ["summon_line"]},
        {"id": "deep_line", "kind": "operation", "after": ["global_line"]},
        {"id": "review", "kind": "review", "after": ["deep_line"]},
    ],
    "parameter_schema": {
        # A line's weight is a DECLARED PRIORITY, not a measured gold value.
        # Research has no priced benefit anywhere in this codebase, and inventing
        # one would be a guess wearing a number's clothes.  What is measured is
        # the POINTS each level costs (magic_research_agenda.RESEARCH_LEVEL_COST,
        # read off real belief_research deltas), and that enters as the
        # opportunity cost, so among lines the graph has made ready at the same
        # time the cheaper unlock wins.
        "points_penalty": {"kind": "number", "minimum": 0.0, "maximum": 100.0},
    },
    "parameters": {"points_penalty": 0.4},
})

ULM_RESEARCH = GraphDefinition.from_dict({
    "id": "ulm_ma.research", "version": 1, "nations": [60],
    "parent": "shared.research",
    "nodes": [
        # Every target is named by SPELL ID only.  School, research level, paths
        # and gem cost are read from the native spell database at bind time, so
        # this graph cannot drift from the rules the engine actually enforces.
        {"id": "forge_line", "kind": "operation", "after": ["research"],
         "parameters": {"spell_ids": [1097, 1095], "weight": 1000.0}},
        {"id": "summon_line", "kind": "operation", "after": ["forge_line"],
         "parameters": {"spell_ids": [1033], "weight": 900.0}},
        {"id": "global_line", "kind": "operation", "after": ["summon_line"],
         "parameters": {"spell_ids": [1199], "weight": 800.0}},
        {"id": "deep_line", "kind": "operation", "after": ["global_line"],
         "parameters": {"spell_ids": [455, 1222, 1100], "weight": 700.0}},
        {"id": "review", "kind": "review", "after": ["deep_line"]},
    ],
})

#: A commander this many path levels short of a spell still counts as able to
#: reach it, because this nation forges its own booster.  Imported meaning, same
#: number and same reason as `magic_research_agenda.GLOBAL_PATH_REACH`.
RESEARCH_PATH_REACH = 1
#: Native path index -> the letter `observed_mage_paths` stores.
_RESEARCH_PATHS = "FAWESDNGBH"


@dataclass(frozen=True)
class UlmResearchComposition:
    """One turn's research direction, with the whole plan that produced it."""

    composition: Composition | None
    school: int | None
    instance: StrategyInstance
    operations: tuple[Operation, ...] = ()
    targets: Mapping[str, tuple[Mapping, ...]] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "targets", _frozen_map(self.targets))


def _research_targets(gamedata_db, spell_ids):
    """Native spell rows for a line's targets, verified against the database."""
    from dominions.agent.global_rituals import _spell

    rows = []
    for spell_id in spell_ids:
        row = _spell(gamedata_db, int(spell_id))
        if row is None:
            # A named target missing from the database must not be dropped in
            # silence: dropping one would reorder the progression behind the
            # caller's back.  Refuse, and let the caller decline the plan.
            raise GraphError(f"research target spell {spell_id} is not in the rules database")
        paths = {}
        for index, level in ((int(row["path1"]), int(row["pathlevel1"])),
                             (int(row["path2"]), int(row["pathlevel2"]))):
            if 0 <= index < len(_RESEARCH_PATHS) and level > 0:
                paths[_RESEARCH_PATHS[index]] = level
        rows.append({"spell_id": int(row["id"]), "name": row["name"],
                     "school": int(row["school"]), "level": int(row["researchlevel"]),
                     "paths": paths, "gem_cost": int(row["gemcost"])})
    return rows


def _reachable_paths(obs):
    """Per living commander, the paths they hold. Paths never pool across bodies."""
    from dominions.agent.magic_research_agenda import _agenda_mage_paths

    living = {u["instance_id"] for u in (getattr(obs, "units", None) or ())
              if u.get("nation") == obs.nation_id and u.get("current_hp", 0) > 0
              and not u.get("is_mount")}
    return [paths for iid, paths in _agenda_mage_paths(obs) if iid in living]


def _claimed_globals(obs, store):
    """Spell ids of world enchantments already standing, ours or anyone's.

    A unique global someone already holds is not a research target: the slot is
    taken.  `belief_active_globals` distinguishes "nothing is up" (no rows) from
    "we could not read the array" (`readable = 0`), and the second is NOT
    evidence the sky is clear -- on an unreadable turn this returns ``None`` and
    the caller leaves every line's targets alone.
    """
    if store is None:
        return frozenset()
    rows = store.read("belief_active_globals", turn=getattr(obs, "turn", None))
    if any(not row.get("readable") for row in rows):
        return None
    return frozenset(int(row["spell_id"]) for row in rows
                     if row.get("spell_id") is not None)


def ulm_research_operations(obs, *, gamedata_db=None, levels=None, store=None,
                            turn=None) -> UlmResearchComposition:
    """Bind the MA Ulm research progression to the current observation.

    Returns the whole composition, including the school the plan wants next.
    ``school is None`` means the graph has NO OPINION -- an unsupported nation,
    no readable research levels, no verified spell database, or a plan whose
    every line is already satisfied.  It never means "research the default".
    The caller keeps its existing fallback for that, which is exactly the
    distinction PR #1541 had to restore one level down.
    """
    from dominions.agent.magic_research_agenda import research_points_to
    from dominions.agent.research_state import observed_levels

    turn = int(getattr(obs, "turn", 0) if turn is None else turn)
    nation_id = getattr(obs, "nation_id", None)
    composer = StrategyComposer({BASE_RESEARCH.id: BASE_RESEARCH,
                                 ULM_RESEARCH.id: ULM_RESEARCH})
    blocked = StrategyInstance(
        definition_id=ULM_RESEARCH.id, definition_version=ULM_RESEARCH.version,
        nation_id=int(nation_id or 0), turn=turn, revision=0,
        statuses={"research": "blocked"}, reasons=())

    if nation_id not in ULM_RESEARCH.nations:
        return UlmResearchComposition(None, None, replace(
            blocked, reasons=(f"graph does not support nation {nation_id}",)))
    levels = observed_levels(obs) if levels is None else dict(levels)
    if not levels:
        return UlmResearchComposition(None, None, replace(
            blocked, reasons=("no readable research levels this turn",)))
    if not gamedata_db:
        return UlmResearchComposition(None, None, replace(
            blocked, reasons=("no native spell database: the plan has no verified targets",)))

    claimed = _claimed_globals(obs, store)
    reachable = _reachable_paths(obs)
    unreadable_globals = claimed is None
    nodes, graph_parameters = composer.resolved(ULM_RESEARCH.id)
    # AN UNREADABLE RULES DATABASE MUST DECLINE THE WHOLE PLAN, not one line of
    # it.  Dropping a single unreadable line would silently reorder the
    # progression -- the forge line vanishing would promote the summons -- which
    # is a wrong plan wearing a right one's clothes.  Same doctrine as
    # `magic_research_agenda.cheapest_global_gate`: an unreadable catalogue
    # steers nothing, and the caller's existing fallback answers instead.
    lines = ("forge_line", "summon_line", "global_line", "deep_line")
    try:
        native = {node_id: _research_targets(
            gamedata_db, nodes[node_id].parameters.get("spell_ids") or ())
            for node_id in lines}
    except (sqlite3.Error, GraphError) as error:
        return UlmResearchComposition(None, None, replace(
            blocked, reasons=(f"native spell database is unreadable: {error}",)))
    completed = {"research"}
    reasons = []
    if unreadable_globals:
        reasons.append("belief_active_globals unreadable this turn: no line's targets "
                       "were dropped, because an unread array is not a clear sky")
    operations = []
    targets = {}
    for node_id in lines:
        node = nodes[node_id]
        rows = native[node_id]
        if claimed:
            dropped = [row for row in rows if row["spell_id"] in claimed]
            rows = [row for row in rows if row["spell_id"] not in claimed]
            for row in dropped:
                reasons.append(f"{node_id}: {row['name']} is already standing; slot claimed")
        # A spell no living commander could reach even with one self-forged
        # booster is not a research target.  Paths never pool across bodies, so
        # the reach test is per commander.
        wanted = [row for row in rows
                  if any(all(paths.get(path, 0) + RESEARCH_PATH_REACH >= level
                             for path, level in row["paths"].items())
                         for paths in reachable)]
        for row in rows:
            if row not in wanted:
                reasons.append(f"{node_id}: {row['name']} needs "
                               f"{row['paths']} and no living commander is within "
                               f"{RESEARCH_PATH_REACH} of it")
        targets[node_id] = tuple(wanted)
        # The remaining targets this line still owes research for.
        outstanding = [row for row in wanted
                       if int(levels.get(row["school"], -1)) < row["level"]]
        if not outstanding:
            completed.add(node_id)
            reasons.append(f"{node_id}: satisfied ("
                           + ("nothing reachable to research" if not wanted else
                              ", ".join(f"{row['name']} at "
                                        f"{RESEARCH_SCHOOL_NAMES.get(row['school'], row['school'])} "
                                        f"{row['level']}" for row in wanted))
                           + ")")
            continue
        # CHEAPEST UNLOCK FIRST WITHIN A LINE, in measured research points -- the
        # same rule `magic_research_agenda.cheapest_global_gate` uses, and for
        # the same reason: level DISTANCE is a bad proxy for points.
        priced = [(research_points_to(int(levels.get(row["school"], -1)), row["level"]), row)
                  for row in outstanding]
        points, row = min(priced, key=lambda item: (item[0], item[1]["spell_id"]))
        weight = float(node.parameters.get("weight") or 0.0)
        penalty = float(graph_parameters.get("points_penalty") or 0.0)
        operations.append(Operation(
            id=f"research:{node_id}", graph_id=ULM_RESEARCH.id, node_id=node_id,
            ready_turn=turn, deadline=None,
            # A research level is not a gamble: once the queue is aimed at a
            # school the points arrive and the level lands.  What is uncertain
            # is whether the UNLOCKED spell is worth it, and that is declared in
            # the weight, not smuggled into a probability.
            probability=1.0, benefit=weight, expected_loss=0.0,
            opportunity_cost=points * penalty, uncertainty=0.0,
            costs={"research_queue": 1.0}, exclusive=frozenset({"research_queue"}),
            bindings={"school": row["school"], "level": row["level"],
                      "spell_id": row["spell_id"], "spell": row["name"],
                      "line": node_id, "points_remaining": points},
            basis=(f"MA Ulm research progression: {node_id} wants "
                   f"{RESEARCH_SCHOOL_NAMES.get(row['school'], row['school'])} {row['level']} "
                   f"for {row['name']}; {points} measured research points still owed"),
            evidence=(f"spells:{row['spell_id']}:{row['name']}:school={row['school']}:"
                      f"level={row['level']}:paths={row['paths']}:gems={row['gem_cost']}",
                      f"belief_research:{RESEARCH_SCHOOL_NAMES.get(row['school'], row['school'])}"
                      f"={int(levels.get(row['school'], -1))}@turn{turn}",
                      f"RESEARCH_LEVEL_COST:points_to_level={points}"),
        ))

    # NO WAR READING HERE, BY DIRECTION.  This function does not open
    # `belief_war_status` at all: the research progression is a research
    # question, and war belongs to the strategic and diplomatic lanes.  See the
    # note above `BASE_RESEARCH`.
    composition = composer.compose(
        nation_id=int(nation_id), turn=turn, operations=operations,
        # One research queue, one school a turn.  That capacity is what makes
        # the lines compete instead of all firing at once.
        capacities={"research_queue": 1.0}, definition_id=ULM_RESEARCH.id,
        facts={"nation_id": int(nation_id), "turn": turn},
        completed_nodes=completed)
    by_id = {operation.id: operation for operation in operations}
    chosen = by_id[composition.selected[0]] if composition.selected else None
    instance = replace(composition.instance,
                       reasons=tuple(reasons) + composition.instance.reasons)
    return UlmResearchComposition(
        composition, None if chosen is None else int(chosen.bindings["school"]),
        instance, tuple(operations), targets)


def ulm_research_school(obs, *, gamedata_db=None, levels=None, store=None):
    """The research school the MA Ulm progression wants next, or ``None``."""
    return ulm_research_operations(obs, gamedata_db=gamedata_db, levels=levels,
                                   store=store).school


# ---------------------------------------------------------------------------
# COMBAT MAGIC -- the battle script as a graph, in stages.
#
# WHY A GRAPH HERE (user direction 2026-09-19: "we want it to be a strategy
# graph so we can tweak it in stages, although the graph can pull from the
# existing methods as well as a wrapper for now").  A battle script is already
# a two-stage decision that the code expresses as one flat sort: round one
# belongs to the objective the military lane PRICED, and rounds two to five are
# filled from `spell_repertoire`.  Those stages, and the branches inside the
# second one, are named here so a later pass can re-weight or re-sequence a
# branch without touching the ranking code.
#
# WHAT THIS DOES NOT DO, BY DIRECTION.  It does not reimplement spell value.
# Every number a node prices comes from `spell_repertoire.value` /
# `.ranked` through the candidate rows the caller already built, and every real
# budget -- carried gems, the unconsciousness threshold, one spell per family --
# stays with `combat_magic_plans.script_slots`, which runs after this and is
# unchanged.  This graph decides ORDER and BRANCH, nothing else.
# ---------------------------------------------------------------------------

BASE_COMBAT_MAGIC = GraphDefinition.from_dict({
    "id": "shared.combat_magic", "version": 1,
    "nodes": [
        {"id": "battle", "kind": "objective"},
        # STAGE ONE.  The priced objective owns round one.  It is never chosen
        # here -- the military lane already paid for it -- so it enters as a
        # COMPLETED node, and the repertoire branches depend on it.  A battle
        # with no priced opening leaves every branch waiting, which is the same
        # answer `orders` gives today by refusing a plan-less script.
        {"id": "opening_round", "kind": "operation", "after": ["battle"]},
        # STAGE TWO.  Three branches over the rounds the engine was auto-picking.
        {"id": "defense", "kind": "operation", "after": ["opening_round"]},
        {"id": "offense", "kind": "operation", "after": ["opening_round"]},
        {"id": "support", "kind": "operation", "after": ["opening_round"]},
        {"id": "review", "kind": "review", "after": ["defense", "offense", "support"]},
    ],
    "parameter_schema": {
        # A branch weight is a DECLARED PRIORITY between branches, not a measured
        # utility.  The measured part of a candidate's worth is already inside
        # `repertoire_efficiency` (value per point of fatigue), which is what the
        # branch weight multiplies.
        "branch_scale": {"kind": "number", "minimum": 0.0, "maximum": 100.0},
    },
    "parameters": {"branch_scale": 1.0},
})

ULM_COMBAT_MAGIC = GraphDefinition.from_dict({
    "id": "ulm_ma.combat_magic", "version": 1, "nations": [60],
    "parent": "shared.combat_magic",
    "nodes": [
        # Each branch names the `spell_repertoire` ROLES it owns.  A role no
        # branch claims is not scripted by this graph at all, which is why an
        # unknown role cannot quietly acquire a priority it was never given.
        {"id": "defense", "kind": "operation", "after": ["opening_round"],
         "parameters": {"roles": ["defense", "heal"], "weight": 1.0}},
        {"id": "offense", "kind": "operation", "after": ["opening_round"],
         "parameters": {"roles": ["damage", "debuff", "buff"], "weight": 1.0}},
        {"id": "support", "kind": "operation", "after": ["opening_round"],
         "parameters": {"roles": ["summon"], "weight": 1.0}},
        {"id": "review", "kind": "review", "after": ["defense", "offense", "support"]},
    ],
})

#: Branch weights start EQUAL, so this wrapper's first version reproduces the
#: flat ranking's own preference order and the A/B it is measured in isolates the
#: structure from a re-weighting.  Moving one of these numbers is the first
#: "tweak in stages" the graph exists to make possible.


def combat_magic_branches(definition_id=ULM_COMBAT_MAGIC.id):
    """``{role: node_id}`` for one combat-magic graph, from its own nodes."""
    composer = StrategyComposer({BASE_COMBAT_MAGIC.id: BASE_COMBAT_MAGIC,
                                 ULM_COMBAT_MAGIC.id: ULM_COMBAT_MAGIC})
    nodes, _ = composer.resolved(definition_id)
    branches = {}
    for node_id, node in nodes.items():
        for role in node.parameters.get("roles") or ():
            if role in branches:
                raise GraphError(f"role {role!r} is claimed by two branches")
            branches[str(role)] = node_id
    return branches


def combat_magic_rounds(candidates, *, nation_id, turn, rounds, fatigue_budget,
                        opening_priced=True, definition_id=ULM_COMBAT_MAGIC.id):
    """Order one caster's repertoire candidates through the combat-magic graph.

    ``candidates`` are the rows `combat_magic_plans.repertoire_rounds` already
    built for this caster: each carries the `spell_repertoire` role, the
    value-per-fatigue-point that module computed, its fatigue cost and its
    exclusive family.  Nothing is re-valued here.

    Returns the selected rows in graph order, or ``None`` -- NO OPINION, which
    means the caller keeps its existing flat ranking.  ``None`` is never
    "script nothing": an unsupported nation, an unpriced opening round or a
    candidate the graph has no branch for must not silently empty a script.
    """
    if not candidates:
        return None
    if nation_id not in ULM_COMBAT_MAGIC.nations:
        return None
    if type(rounds) is not int or rounds < 1:
        raise GraphError("a battle script offers a positive whole number of rounds")
    branches = combat_magic_branches(definition_id)
    if any(row.get("role") not in branches for row in candidates):
        # A role with no branch is a graph that does not describe this battle.
        # Declining the WHOLE composition is the same doctrine as the research
        # graph's unreadable-database refusal: a partial plan reorders the rest
        # behind the caller's back.
        return None
    composer = StrategyComposer({BASE_COMBAT_MAGIC.id: BASE_COMBAT_MAGIC,
                                 ULM_COMBAT_MAGIC.id: ULM_COMBAT_MAGIC})
    nodes, graph_parameters = composer.resolved(definition_id)
    scale = float(graph_parameters.get("branch_scale") or 0.0)
    operations = []
    for index, row in enumerate(candidates):
        node_id = branches[row["role"]]
        weight = float(nodes[node_id].parameters.get("weight") or 0.0)
        fatigue = float(row.get("fatigue_cost") or 0)
        family = row.get("exclusive_family") or row.get("skin_family")
        operations.append(Operation(
            id=f"round:{index}:{row['spell_id']}", graph_id=definition_id, node_id=node_id,
            ready_turn=int(turn), deadline=None,
            # A scripted round is not a gamble on whether it happens -- the
            # engine casts what the script holds.  What it is worth is the
            # repertoire's own reading, and that is the benefit.
            probability=1.0, benefit=weight * scale * float(row["repertoire_efficiency"]),
            expected_loss=0.0, opportunity_cost=0.0, uncertainty=0.0,
            # THE TWO REAL BUDGETS, both re-checked by `script_slots` afterwards:
            # the round slots, and the fatigue a caster can spend before he falls.
            costs={"battle_round": 1.0, "fatigue": max(0.0, fatigue)},
            exclusive=frozenset({family}) if family else frozenset(),
            bindings={"spell_id": int(row["spell_id"]), "branch": node_id},
            basis=(f"combat magic graph {definition_id}: {node_id} branch offers "
                   f"{row.get('spell_name') or row['spell_id']} at "
                   f"{float(row['repertoire_efficiency']):.4f} value per fatigue point"),
            evidence=(f"spell_repertoire:role={row['role']}:"
                      f"value={float(row['repertoire_value']):.4f}:fatigue={fatigue:g}",
                      f"{definition_id}:{node_id}:weight={weight}"),
        ))
    composition = composer.compose(
        nation_id=int(nation_id), turn=int(turn), operations=operations,
        capacities={"battle_round": float(rounds), "fatigue": max(0.0, float(fatigue_budget))},
        definition_id=definition_id,
        facts={"nation_id": int(nation_id), "turn": int(turn)},
        # Round one is the military lane's priced objective, not this graph's to
        # choose; it is observed as done so stage two can run.
        completed_nodes=({"battle", "opening_round"} if opening_priced else {"battle"}))
    if not composition.selected:
        return None
    by_id = {operation.id: operation for operation in operations}
    chosen = sorted(composition.selected,
                    key=lambda identity: (-by_id[identity].value_at(int(turn)), identity))
    order = {int(by_id[identity].bindings["spell_id"]): rank
             for rank, identity in enumerate(chosen)}
    kept = [row for row in candidates if int(row["spell_id"]) in order]
    return sorted(kept, key=lambda row: order[int(row["spell_id"])])


# ---------------------------------------------------------------------------
# SUMMON ARMAMENT -- forge a named summon's kit BEFORE the summon exists.
#
# WHY THIS EXISTS.  Measured in v12-round34 g002 (coordinate
# `dominions_ulm_ma.199`, a finished 103-turn MA Ulm game):
#
#   turn 30   Construction 5 -- every item of the catalogued Iron Angel kit is
#             forgeable from here on (`BaseI.constlevel` 3 and 5).
#   turn 66   Conjuration 8 -- Contact Iron Angel (spell 455) becomes castable.
#   turn 71   the Iron Angel (unit 1975) is summoned and appears in
#             `belief_army_composition` as a summoned leader.
#   turn 76   the FIRST item of its kit is forged.
#   turn 77   ONE item, Girdle of Might, is worn.
#   turn 103  the game ends.  The Angel wore 1 of its 4 catalogued items for its
#             last 26 turns.
#
# The Golem tells the same story one tier down: summoned turn 50, kit forged
# turn 56, worn turn 57 -- seven turns of a naked 35-gem chassis.
#
# THE CAUSE IS STRUCTURAL, NOT A THRESHOLD.  `combat_package_pipeline` says so
# in its own first line: "Only observed owned chassis create equipment demand."
# Nothing anywhere asks for an item until the body that wears it is already
# standing on the map, and `portfolio` then only serves a chassis that is
# standing IN A LAB PROVINCE -- which a `flying_raider` leaves as soon as it is
# deployed.  So the kit for a 25-gem, Conjuration-8 summon can only ever begin
# after the summon lands, and stops the moment it flies away.
#
# WHAT THIS GRAPH CONTRIBUTES: TIMING and TARGETING, nothing else.  It names
# which catalogued summon is coming, decides that it is close enough to start,
# and hands the item list to the forge pipelines that already exist.  It prices
# no item, forges nothing itself, and allocates no gem.  A `None`/empty answer
# means DEFER -- the existing reactive path is unchanged -- never "forge
# nothing".
# ---------------------------------------------------------------------------

BASE_SUMMON_ARMAMENT = GraphDefinition.from_dict({
    "id": "shared.summon_armament", "version": 1,
    "nodes": [
        {"id": "armament", "kind": "objective"},
        # Stage one: is the summon close enough that its kit should be in the
        # treasury when it arrives?  This is the whole point of the graph.
        {"id": "anticipate", "kind": "capability", "after": ["armament"]},
        # Stage two: the items themselves.  One operation is bound per item the
        # chassis can really wear and the nation can really forge today.
        {"id": "prepare_kit", "kind": "operation", "after": ["anticipate"]},
        {"id": "review", "kind": "review", "after": ["prepare_kit"]},
    ],
    "parameter_schema": {
        # HOW EARLY IS "A LITTLE BEFORE".  Measured, not chosen: an item is
        # never wearable before the turn after it is forged (g002: forged 56 ->
        # worn 57; forged 76 -> worn 77), and the catalogued Iron Angel kit is
        # four items, which one Master Smith forges in four turns.  Four forge
        # turns plus the one observation turn is five, so a kit started five
        # turns out is complete the turn the chassis appears.
        "lead_turns": {"kind": "integer", "minimum": 0, "maximum": 30},
        # The research distance that counts as "coming".  A school level is the
        # only ground truth this module has about when a summon unlocks -- a
        # turn estimate would need a research RATE, and inventing one would be a
        # guess wearing a number's clothes.  One level away is where g002 would
        # have started: Conjuration 7 at turn 60, 8 at turn 66, Angel at 71.
        "lead_levels": {"kind": "integer", "minimum": 0, "maximum": 9},
        # A declared priority between competing kits, not a measured uplift.
        # Nothing in this codebase prices combat gear in gold.
        "kit_weight": {"kind": "number", "minimum": 0.0, "maximum": 10000.0},
    },
    "parameters": {"lead_turns": 5, "lead_levels": 1, "kit_weight": 100.0},
})

ULM_SUMMON_ARMAMENT = GraphDefinition.from_dict({
    "id": "ulm_ma.summon_armament", "version": 1, "nations": [60],
    "parent": "shared.summon_armament",
    "nodes": [
        # Each node names a PACKAGE ID in `configs/combatant_packages.yaml`.
        # Chassis, summon spell and item list are read from that catalogue and
        # then re-verified against the native rules database at bind time, so
        # this graph cannot drift from what the engine enforces.
        #
        # THE IRON ANGEL IS FIRST, BY DIRECTION (user, 2026-09-19).  Its kit is
        # `iron_angel_earth_fire`, and the choice is evidenced rather than
        # preferred: the alternative catalogue entry `iron_angel_brand_shield`
        # asks for Frost Brand (W1), Vine Shield (N2) and Horror Helmet (D2),
        # three paths MA Ulm's Master Smiths (E) do not hold, while every item
        # of the earth/fire kit is E or F at Construction 3-5.  The four items
        # also fill the chassis EXACTLY as the rules database describes it --
        # `BaseU` 1975 has hand=2, misc=2, and the kit is two one-handed/shield
        # pieces and two misc pieces.
        {"id": "prepare_kit", "kind": "operation", "after": ["anticipate"],
         "parameters": {"packages": ["iron_angel_earth_fire",
                                     "golem_sharpness_charcoal"],
                        "kit_weight": 100.0}},
        {"id": "review", "kind": "review", "after": ["prepare_kit"]},
    ],
})

#: Native path index -> the gem-stock key `nation_state.gem_stock_by_path` uses.
_ARMAMENT_GEM_PATHS = ("fire", "air", "water", "earth", "astral", "death",
                       "nature", "glamour", "blood")


@dataclass(frozen=True)
class SummonArmamentPlan:
    """One turn's answer to "what should be in the treasury before X arrives"."""

    composition: Composition | None
    instance: StrategyInstance
    items: tuple[Mapping, ...] = ()
    operations: tuple[Operation, ...] = ()

    @property
    def item_ids(self) -> tuple[int, ...]:
        return tuple(int(row["item_id"]) for row in self.items)


def _armament_package(gamedata_db, package):
    """The native rows behind one catalogue package, or a GraphError.

    Everything this graph claims about a package is read here: the summon spell
    (school, level, gem cost, and that it really produces this chassis), the
    chassis slot profile, and each item's Construction level and category.
    A package the rules database does not support is refused rather than
    quietly trimmed -- a half kit is a different plan wearing this one's name.
    """
    from dominions.formats.equipment_slots import slots

    chassis = package.get("chassis") or {}
    type_id = chassis.get("type_id")
    spell_id = chassis.get("spell_id")
    if chassis.get("acquisition") != "summon" or type_id is None or spell_id is None:
        raise GraphError("summon armament package needs a summoned chassis and its spell")
    with sqlite3.connect(str(gamedata_db)) as conn:
        conn.row_factory = sqlite3.Row
        spell = conn.execute("SELECT * FROM spells WHERE id=?", (str(int(spell_id)),)).fetchone()
        unit = conn.execute("SELECT * FROM BaseU WHERE id=?", (str(int(type_id)),)).fetchone()
        if spell is None or unit is None:
            raise GraphError(f"package chassis {type_id}/spell {spell_id} is not in the rules database")
        if int(spell["damage"]) != int(unit["id"]):
            # The same check `combatant_packages.compile_package` makes.  A
            # spell that summons something else would arm the wrong body.
            raise GraphError(f"spell {spell_id} does not produce chassis {type_id}")
        items = []
        occupied: dict[int, int] = {}
        for item_id in package.get("items") or ():
            row = conn.execute("SELECT id,name,type,constlevel FROM BaseI WHERE id=?",
                               (str(int(item_id)),)).fetchone()
            if row is None:
                raise GraphError(f"package item {item_id} is not in the rules database")
            # THE SLOT TEST IS THE REAL ONE.  `slots` reads the chassis's own
            # hand/head/body/foot/misc counts and the item's category, and the
            # accumulating `occupied` map means a kit that asks for three misc
            # pieces on a two-misc chassis is refused here, not discovered at
            # equip time.
            free = slots(gamedata_db, int(item_id), int(unit["id"]), occupied)
            if not free:
                raise GraphError(f"chassis {unit['name']} has no free slot for {row['name']}")
            occupied[free[0]] = int(item_id)
            items.append({"item_id": int(row["id"]), "name": row["name"],
                          "slot": int(free[0]), "category": row["type"],
                          "construction_level": int(row["constlevel"] or 0)})
    path_index = int(spell["path1"])
    return {
        "chassis_type_id": int(unit["id"]), "chassis_name": unit["name"],
        "spell_id": int(spell["id"]), "spell_name": spell["name"],
        "school": int(spell["school"]), "level": int(spell["researchlevel"]),
        "gem_cost": int(spell["gemcost"]),
        "gem_path": (_ARMAMENT_GEM_PATHS[path_index]
                     if 0 <= path_index < len(_ARMAMENT_GEM_PATHS) else None),
        "items": tuple(items),
    }


#: The Construction school index, which every forgeable item's `constlevel`
#: names.  Same table as `RESEARCH_SCHOOL_NAMES`.
_CONSTRUCTION_SCHOOL = 3


def summon_armament_operations(obs, *, gamedata_db=None, levels=None, catalog=None,
                               owned_type_ids=None, treasury_items=None,
                               turn=None, definition_id=ULM_SUMMON_ARMAMENT.id) -> SummonArmamentPlan:
    """Bind the summon-armament graph to this turn and name the items to forge now.

    ``items`` is empty when the graph has NO OPINION.  That is never "forge
    nothing": an unsupported nation, unreadable research levels, no rules
    database, a catalogue the rules refuse, or simply a summon that is still too
    far away all answer the same way, and the caller's existing reactive
    pipelines keep whatever they would have done.

    ``owned_type_ids`` are the chassis already standing (so a kit is prepared
    once, not re-ordered every turn for a body that already wears it), and
    ``treasury_items`` are the items already in stock, which are not re-forged.
    """
    from dominions.agent.combatant_packages import load_catalog
    from dominions.agent.research_state import observed_levels

    turn = int(getattr(obs, "turn", 0) if turn is None else turn)
    nation_id = getattr(obs, "nation_id", None)
    composer = StrategyComposer({BASE_SUMMON_ARMAMENT.id: BASE_SUMMON_ARMAMENT,
                                 ULM_SUMMON_ARMAMENT.id: ULM_SUMMON_ARMAMENT})
    definition = composer.definitions[definition_id]
    blocked = StrategyInstance(
        definition_id=definition_id, definition_version=definition.version,
        nation_id=int(nation_id or 0), turn=turn, revision=0,
        statuses={"armament": "blocked"}, reasons=())

    def decline(reason):
        return SummonArmamentPlan(None, replace(blocked, reasons=(reason,)))

    if definition.nations and nation_id not in definition.nations:
        return decline(f"graph does not support nation {nation_id}")
    levels = observed_levels(obs) if levels is None else {int(k): int(v) for k, v in levels.items()}
    if not levels:
        return decline("no readable research levels this turn")
    if not gamedata_db:
        return decline("no native rules database: the kit has no verified items")

    nodes, parameters = composer.resolved(definition_id)
    node = nodes["prepare_kit"]
    lead_levels = int(parameters.get("lead_levels") or 0)
    lead_turns = int(parameters.get("lead_turns") or 0)
    weight = float(node.parameters.get("kit_weight") or parameters.get("kit_weight") or 0.0)
    try:
        catalogue = load_catalog() if catalog is None else catalog
    except (OSError, ValueError) as error:
        return decline(f"combatant package catalogue is unreadable: {error}")
    package_ids = tuple(str(name) for name in (node.parameters.get("packages") or ()))
    missing = [name for name in package_ids if name not in catalogue]
    if missing:
        return decline(f"catalogue has no package {sorted(missing)}")
    try:
        native = {name: _armament_package(gamedata_db, catalogue[name])
                  for name in package_ids}
    except (sqlite3.Error, ValueError, GraphError) as error:
        # AN UNREADABLE RULES DATABASE DECLINES THE WHOLE PLAN, not one kit of
        # it -- the same doctrine as the research graph.  Dropping one kit would
        # silently promote another one's items with the caller none the wiser.
        return decline(f"native rules database is unreadable: {error}")

    owned = {int(value) for value in (owned_type_ids or ())}
    stock = Counter(int(value) for value in (treasury_items or ()))
    construction = int(levels.get(_CONSTRUCTION_SCHOOL, -1))
    reasons = []
    operations = []
    rows = []
    for name in package_ids:
        rules = native[name]
        current = int(levels.get(rules["school"], -1))
        distance = rules["level"] - current
        if rules["chassis_type_id"] in owned:
            # The body is already standing: this is the REACTIVE case, and
            # `combat_package_pipeline` owns it.  Anticipation has nothing left
            # to add, and duplicating it here would forge a second kit.
            reasons.append(f"{name}: {rules['chassis_name']} already standing; "
                           "the observed-chassis pipeline owns its kit")
            continue
        if distance > lead_levels:
            reasons.append(
                f"{name}: {rules['spell_name']} needs "
                f"{RESEARCH_SCHOOL_NAMES.get(rules['school'], rules['school'])} "
                f"{rules['level']} and we hold {current}; {distance} levels is "
                f"further than the {lead_levels}-level lead this graph prepares at")
            continue
        for item in rules["items"]:
            if item["construction_level"] > construction:
                reasons.append(
                    f"{name}: {item['name']} needs Construction "
                    f"{item['construction_level']} and we hold {construction}")
                continue
            if stock[item["item_id"]] > 0:
                stock[item["item_id"]] -= 1
                reasons.append(f"{name}: {item['name']} is already in the treasury")
                continue
            rows.append({**item, "package": name,
                         "chassis_type_id": rules["chassis_type_id"],
                         "chassis_name": rules["chassis_name"],
                         "spell_id": rules["spell_id"],
                         "school": rules["school"], "level": rules["level"],
                         "levels_remaining": distance})
            operations.append(Operation(
                id=f"prepare:{name}:{item['item_id']}", graph_id=definition_id,
                node_id="prepare_kit",
                # READY NOW, DEADLINE AT THE SUMMON.  The whole graph is this
                # one line: the item is wanted before the chassis, not after it.
                ready_turn=turn, deadline=turn + lead_turns,
                # Forging is not a gamble -- a paid forge order produces its
                # item.  What is uncertain is whether the summon lands on time,
                # and that is the deadline's job, not a fake probability.
                probability=1.0, benefit=weight, expected_loss=0.0,
                opportunity_cost=0.0, uncertainty=0.0,
                costs={"forge_turn": 1.0},
                exclusive=frozenset({f"kit_item:{rules['chassis_type_id']}:{item['item_id']}"}),
                bindings={"item_id": item["item_id"], "package": name,
                          "chassis_type_id": rules["chassis_type_id"],
                          "slot": item["slot"], "spell_id": rules["spell_id"]},
                basis=(f"{name}: {item['name']} is wanted before "
                       f"{rules['chassis_name']} arrives; {rules['spell_name']} is "
                       f"{distance} research level(s) away and an item is never "
                       f"wearable before the turn after it is forged"),
                evidence=(f"BaseI:{item['item_id']}:{item['name']}:{item['category']}:"
                          f"constlevel={item['construction_level']}:slot={item['slot']}",
                          f"BaseU:{rules['chassis_type_id']}:{rules['chassis_name']}",
                          f"spells:{rules['spell_id']}:{rules['spell_name']}:school="
                          f"{rules['school']}:level={rules['level']}:gems={rules['gem_cost']}",
                          f"belief_research:school{rules['school']}={current}@turn{turn}",
                          f"belief_research:Construction={construction}@turn{turn}"),
            ))

    composition = composer.compose(
        nation_id=int(nation_id), turn=turn, operations=operations,
        # NO FORGE BUDGET IS INVENTED HERE.  Every named item still has to win a
        # mage turn and its gems from `combat_package_pipeline` /
        # `hammer_pipeline`, which quote against the real treasury.  This
        # capacity only says the graph will not name more items in one turn than
        # it has operations for.
        capacities={"forge_turn": float(len(operations))},
        definition_id=definition_id,
        facts={"nation_id": int(nation_id), "turn": turn},
        completed_nodes={"armament", "anticipate"})
    by_id = {operation.id: operation for operation in operations}
    chosen = [by_id[identity] for identity in composition.selected]
    wanted = {int(operation.bindings["item_id"]) for operation in chosen}
    kept = tuple(row for row in rows if int(row["item_id"]) in wanted)
    instance = replace(composition.instance,
                       reasons=tuple(reasons) + composition.instance.reasons)
    return SummonArmamentPlan(composition, instance, kept, tuple(operations))


def summon_armament_items(obs, *, gamedata_db=None, levels=None, catalog=None,
                          owned_type_ids=None, treasury_items=None, turn=None):
    """The items to have forged before a named summon lands; ``()`` means defer."""
    return summon_armament_operations(
        obs, gamedata_db=gamedata_db, levels=levels, catalog=catalog,
        owned_type_ids=owned_type_ids, treasury_items=treasury_items, turn=turn).items


# ---------------------------------------------------------------------------
# GEM RESERVATION GRAPH
#
# What a gem pile is FOR, before anything is allowed to convert it away.
#
# `gem_spend_contingency` measures a path's near-term demand from the declared
# RITUAL catalogue only, so a path whose real use is FORGING reads as a dead
# currency and is alchemised first.  Measured in the live v12-round42/g001: on
# turn 98 the whole Fire pile (66 gems) and the whole Air pile (42) were
# converted to pearls in one turn, and Fire then sat at two gems or fewer for
# 54 of the game's 160 turns and Air for 67 -- while that same game ordered
# Lightless Lantern (F1) sixteen times, Charcoal Shield (E2+F1) nine times and
# Owl Quill (A1) eleven times.  190 Fire and 168 Air gems went to a hub whose
# astral pile peaked at 221.
#
# WHAT IS RESERVED IS NATION-SPECIFIC, which is why this is a graph and not a
# constant: a nation reserves gems for the kit IT can really forge, on the
# paths ITS mages really hold.  The shared definition names no source at all --
# an unsupported nation reserves nothing and the existing behaviour stands.
# This node PRICES and RESERVES; it forges nothing and orders nothing.
# ---------------------------------------------------------------------------

BASE_GEM_RESERVATION = GraphDefinition.from_dict({
    "id": "shared.gem_reservation", "version": 1,
    "nodes": [
        {"id": "reservation", "kind": "objective"},
        # Stage one: which declared kits does this nation actually intend?
        {"id": "intent", "kind": "capability", "after": ["reservation"]},
        # Stage two: price those kits against the native rules, per gem path.
        {"id": "reserve", "kind": "operation", "after": ["intent"]},
        {"id": "review", "kind": "review", "after": ["reserve"]},
    ],
    "parameter_schema": {
        # How many of each named item a reservation covers.  One: an item is
        # worn by one body, and a second copy is a separate, later decision.
        "copies_per_item": {"kind": "integer", "minimum": 0, "maximum": 10},
        # Reserve only for items the nation can forge TODAY, or also for items
        # this many Construction levels ahead.  A reservation for research that
        # has not landed is a guess; one level is the same lookahead the summon
        # armament graph already uses.
        "construction_lookahead": {"kind": "integer", "minimum": 0, "maximum": 9},
    },
    "parameters": {"copies_per_item": 1, "construction_lookahead": 1},
})

ULM_GEM_RESERVATION = GraphDefinition.from_dict({
    "id": "ulm_ma.gem_reservation", "version": 1, "nations": [60],
    "parent": "shared.gem_reservation",
    "nodes": [
        # Each source names a catalogue that ALREADY exists, so this graph
        # cannot drift from the kit the rest of the harness really forges:
        #
        #   holy_claimant  -- `agent/holy_claimant.HOLY_ITEMS`, the +1 Holy
        #                     regalia a throne claim needs (Sword of Justice
        #                     F3+S3, Immaculate Shield F3+S2, Crown of the Shah
        #                     F1+A1).  This is where MA Ulm's Fire and Air
        #                     demand actually comes from, and it is exactly the
        #                     demand the ritual-only ledger could not see.
        #   packages       -- `configs/combatant_packages.yaml`, the same two
        #                     kits `ulm_ma.summon_armament` prepares.
        {"id": "reserve", "kind": "operation", "after": ["intent"],
         "parameters": {"sources": ["holy_claimant", "packages"],
                        "packages": ["iron_angel_earth_fire",
                                     "golem_sharpness_charcoal"]}},
        {"id": "review", "kind": "review", "after": ["reserve"]},
    ],
})

#: Native path letter -> the gem-stock key `nation_state.gem_stock_by_path` uses.
_RESERVATION_GEM_PATHS = {"F": "fire", "A": "air", "W": "water", "E": "earth",
                          "S": "astral", "D": "death", "N": "nature",
                          "G": "glamour", "B": "blood"}


@dataclass(frozen=True)
class GemReservationPlan:
    """Gems per path this nation's declared kit will really want.

    ``by_path`` is empty when the graph has NO OPINION -- an unsupported
    nation, unreadable research, no rules database.  That is never "reserve
    nothing on purpose": the caller's existing behaviour simply stands.
    """

    instance: StrategyInstance
    by_path: Mapping[str, int] = field(default_factory=dict)
    items: tuple[Mapping, ...] = ()
    reasons: tuple[str, ...] = ()


def _reservation_item_ids(node, *, gamedata_db):
    """The items this nation's declared sources really name, deduplicated.

    Each entry is ``(item_id, declared_paths | None)``.  A source that carries
    its OWN path requirements supplies them, and the pricing below then refuses
    the item unless the native rule agrees -- which is what lets a verified but
    non-standard item (the Holy regalia are unique-tier, so `item_rule` cannot
    clear them on its own) be reserved for without anyone taking its price on
    trust.
    """
    sources = tuple(str(name) for name in (node.parameters.get("sources") or ()))
    wanted: list[tuple[int, Mapping | None]] = []
    for source in sources:
        if source == "holy_claimant":
            from dominions.agent.holy_claimant import HOLY_ITEMS

            # HOLY_ITEMS declares each regalia's paths and says in its own
            # comment that they were verified against `BaseI`.  They are
            # carried here so the cross-check below can re-verify them rather
            # than this graph asserting a second, private copy of the rule.
            wanted.extend((int(row["item"]), dict(row["paths"])) for row in HOLY_ITEMS)
        elif source == "packages":
            from dominions.agent.combatant_packages import load_catalog

            catalogue = load_catalog()
            for name in (node.parameters.get("packages") or ()):
                package = catalogue.get(str(name))
                if package is None:
                    raise GraphError(f"gem reservation names unknown package {name!r}")
                for item in package.get("items") or ():
                    # The catalogue writes an item list as bare native ids; a
                    # mapping form is accepted so a richer entry cannot start
                    # being silently skipped.
                    item_id = (item.get("item_id", item.get("item"))
                               if isinstance(item, Mapping) else item)
                    if item_id is not None:
                        wanted.append((int(item_id), None))
        else:
            raise GraphError(f"gem reservation names unknown source {source!r}")
    seen, out = set(), []
    for item_id, declared in wanted:
        if item_id in seen:
            continue
        seen.add(item_id)
        out.append((item_id, declared))
    return tuple(out)


def gem_reservation(obs, *, gamedata_db=None, levels=None, treasury_items=None,
                    turn=None, definition_id=ULM_GEM_RESERVATION.id) -> GemReservationPlan:
    """Bind the gem-reservation graph and price this nation's kit per gem path.

    The price is the native one: `formats/generic_forge_quote` is the same
    quote machinery the forge pipelines themselves pay from, so a reservation
    can never ask for a number no forge would charge.  An item already in the
    treasury is not reserved for -- it is bought.
    """
    from dominions.agent.research_state import observed_levels
    from dominions.formats.generic_forge_quote import item_rule

    turn = int(getattr(obs, "turn", 0) if turn is None else turn)
    nation_id = getattr(obs, "nation_id", None)
    composer = StrategyComposer({BASE_GEM_RESERVATION.id: BASE_GEM_RESERVATION,
                                 ULM_GEM_RESERVATION.id: ULM_GEM_RESERVATION})
    definition = composer.definitions[definition_id]
    blocked = StrategyInstance(
        definition_id=definition_id, definition_version=definition.version,
        nation_id=int(nation_id or 0), turn=turn, revision=0,
        statuses={"reservation": "blocked"}, reasons=())

    def decline(reason):
        return GemReservationPlan(replace(blocked, reasons=(reason,)), {}, (), (reason,))

    if definition.nations and nation_id not in definition.nations:
        return decline(f"graph does not support nation {nation_id}")
    if not gamedata_db:
        return decline("no native rules database: the kit has no verified price")
    levels = observed_levels(obs) if levels is None else {int(k): int(v) for k, v in levels.items()}
    if not levels:
        return decline("no readable research levels this turn")
    if treasury_items is None:
        # One source for "what do we already hold": a CURRENT item treasury, or
        # nothing.  A stale one would reserve for an item already forged.
        treasury = (getattr(obs, "nation_state", None) or {}).get("item_treasury") or {}
        treasury_items = (treasury.get("items")
                          if treasury.get("turn") == turn
                          and isinstance(treasury.get("items"), list) else ())

    nodes, parameters = composer.resolved(definition_id)
    node = nodes["reserve"]
    copies = int(node.parameters.get("copies_per_item")
                 or parameters.get("copies_per_item") or 0)
    lookahead = int(node.parameters.get("construction_lookahead")
                    or parameters.get("construction_lookahead") or 0)
    if copies <= 0:
        return decline("the graph reserves no copies of any item")
    try:
        item_ids = _reservation_item_ids(node, gamedata_db=gamedata_db)
    except (GraphError, OSError, ValueError, sqlite3.Error) as error:
        # AN UNREADABLE CATALOGUE DECLINES THE WHOLE RESERVATION, never part of
        # it: a half-priced kit would under-reserve in silence, which is the
        # exact failure this graph exists to stop.
        return decline(f"gem reservation sources are unreadable: {error}")
    if not item_ids:
        return decline("this nation's declared sources name no item")

    construction = int(levels.get(_CONSTRUCTION_SCHOOL, -1))
    held = Counter(int(value) for value in (treasury_items or ()))
    by_path: Counter = Counter()
    rows, reasons = [], []
    for item_id, declared in item_ids:
        try:
            rule = item_rule(gamedata_db, item_id, nation=nation_id)
        except (sqlite3.Error, ValueError) as error:
            return decline(f"item {item_id} has no readable native rule: {error}")
        if rule is None:
            reasons.append(f"item {item_id} is absent from the native rules database")
            continue
        if not rule.get("standard"):
            # A unique/artifact-tier item cannot be cleared by the generic quote
            # alone.  It is reserved for only when the source that named it
            # declared the paths ITSELF and the native rule agrees exactly --
            # never on the declaration alone, and never on the native row alone.
            native = {str(k): int(v) for k, v in (rule.get("paths") or {}).items()}
            if declared is None:
                reasons.append(f"item {item_id} is not a standard forgeable item "
                               f"and its source declared no paths to verify")
                continue
            if {str(k): int(v) for k, v in declared.items()} != native:
                reasons.append(f"item {item_id}: the declared paths {dict(declared)} "
                               f"disagree with the native rule {native}")
                continue
        needed = int(rule["construction"])
        if construction + lookahead < needed:
            reasons.append(f"item {item_id} needs Construction {needed} against "
                           f"{construction} and a {lookahead}-level lookahead")
            continue
        # The native price, before any forge bonus: a reservation must not
        # assume a discount the forging caster may not have that turn.
        costs = {_RESERVATION_GEM_PATHS[path]: 5 * int(level)
                 for path, level in (rule.get("paths") or {}).items()
                 if path in _RESERVATION_GEM_PATHS}
        if len(costs) != len(rule.get("paths") or {}):
            reasons.append(f"item {item_id} needs a gem path this ledger cannot name")
            continue
        wanted = max(0, copies - int(held.get(int(item_id), 0)))
        if wanted <= 0:
            reasons.append(f"item {item_id} is already in the treasury")
            continue
        for path, cost in costs.items():
            by_path[path] += cost * wanted
        rows.append({"item_id": int(item_id), "name": rule.get("name"),
                     "construction": needed, "copies": wanted,
                     "costs_by_path": dict(costs)})

    instance = StrategyInstance(
        definition_id=definition_id, definition_version=definition.version,
        nation_id=int(nation_id or 0), turn=turn, revision=0,
        statuses={"reservation": "held" if by_path else "empty"},
        reasons=tuple(reasons))
    return GemReservationPlan(instance, dict(by_path), tuple(rows), tuple(reasons))
