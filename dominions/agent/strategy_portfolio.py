"""Cross-domain, temporal strategy composition for one observed game state.

Specialists remain responsible for producing grounded candidates.  This module
normalizes those candidates onto one operation contract and selects a feasible
portfolio across research, recruitment, magic, sieges, thrones and expansion.
It does not manufacture missing probabilities or native execution authority.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from itertools import product
from math import isfinite, sqrt
from types import MappingProxyType
from typing import Iterable, Mapping

from dominions.agent.adaptive_strategy import (
    CompletionContract,
    GraphDefinition,
    GraphError,
    GraphOverlay,
    Operation,
    StrategyComposer,
    StrategyInstance,
)

SHARED_STRATEGY = GraphDefinition.from_dict({
    "id": "shared.strategy", "version": 1, "nodes": [
        {"id": "survive", "kind": "objective"},
        {"id": "expansion", "kind": "operation", "after": ["survive"],
         "tool_bundles": ["army_control", "recruitment"]},
        {"id": "economy", "kind": "operation", "after": ["survive"],
         "tool_bundles": ["recruitment", "infrastructure"]},
        {"id": "defense", "kind": "operation", "after": ["survive"],
         "tool_bundles": ["army_control", "recruitment"]},
        {"id": "war", "kind": "operation", "after": ["survive"],
         "tool_bundles": ["army_control", "diplomacy"]},
        {"id": "research", "kind": "operation", "after": ["survive"],
         "tool_bundles": ["research"]},
        {"id": "magic", "kind": "operation", "after": ["survive"],
         "tool_bundles": ["magic"]},
        {"id": "siege", "kind": "operation", "after": ["survive"],
         "tool_bundles": ["army_control"]},
        {"id": "throne", "kind": "operation", "after": ["survive"],
         "tool_bundles": ["army_control", "magic"]},
        {"id": "diplomacy", "kind": "operation", "after": ["survive"],
         "tool_bundles": ["diplomacy"]},
        {"id": "review", "kind": "review", "any_after": [
            "expansion", "economy", "defense", "war", "research", "magic",
            "siege", "throne", "diplomacy"]},
    ]})

ULM_STRATEGY = GraphDefinition.from_dict({
    "id": "ulm_ma.strategy", "version": 1, "nations": [60],
    "parent": "shared.strategy", "nodes": [],
    "parameters": {"nation": "MA Ulm", "composition": "temporal_portfolio",
                   "temporal_discount": .9, "beam_width": 256},
    "parameter_schema": {
        "nation": {"kind": "string", "choices": ["MA Ulm"]},
        "composition": {"kind": "string", "choices": ["temporal_portfolio"]},
        "temporal_discount": {"kind": "number", "minimum": .01, "maximum": 1},
        "beam_width": {"kind": "integer", "minimum": 1, "maximum": 4096},
    },
})


@dataclass(frozen=True)
class ModuleParameters:
    """Safe research knobs shared by every strategy candidate provider."""

    enabled: bool = True
    benefit_multiplier: float = 1.0
    cost_multiplier: float = 1.0
    uncertainty_add: float = 0.0
    deadline_delta: int = 0

    def __post_init__(self):
        numbers = (self.benefit_multiplier, self.cost_multiplier, self.uncertainty_add)
        if (type(self.enabled) is not bool
                or any(type(value) not in (int, float) or not isfinite(value) for value in numbers)
                or not 0 <= self.benefit_multiplier <= 10
                or not 0 <= self.cost_multiplier <= 10
                or not 0 <= self.uncertainty_add <= 1
                or type(self.deadline_delta) is not int
                or not -100 <= self.deadline_delta <= 100):
            raise GraphError("invalid strategy module parameters")

    @classmethod
    def from_mapping(cls, raw=None):
        raw = dict(raw or {})
        unknown = set(raw) - {"enabled", "benefit_multiplier", "cost_multiplier",
                              "uncertainty_add", "deadline_delta"}
        if unknown:
            raise GraphError(f"unknown strategy module parameters {sorted(unknown)}")
        return cls(**raw)


@dataclass(frozen=True)
class ResearchBinding:
    experiment_id: str
    arm: str
    turn: int
    modules: Mapping[str, Mapping] = field(default_factory=dict)
    graph_overlays: tuple[GraphOverlay, ...] = ()
    evidence: tuple[str, ...] = ()

    def __post_init__(self):
        if (not self.experiment_id or not self.arm or type(self.turn) is not int
                or not self.evidence):
            raise GraphError("research binding requires experiment, arm, turn and evidence")
        object.__setattr__(self, "modules", MappingProxyType(
            {str(key): MappingProxyType(dict(value)) for key, value in self.modules.items()}))

    @classmethod
    def from_mapping(cls, raw, *, turn):
        if not raw:
            return None
        if raw.get("turn") != turn:
            raise GraphError("strategy research binding must identify the current turn")
        experiment_id = str(raw.get("experiment_id") or raw.get("id") or "")
        arm = str(raw.get("arm") or "")
        evidence = tuple(str(item) for item in raw.get("evidence") or ())
        overlays = tuple(GraphOverlay(
            scope=str(item.get("scope") or ""), values=item.get("values") or {},
            experiment_id=experiment_id, arm=arm,
            evidence=tuple(str(row) for row in item.get("evidence") or evidence))
            for item in raw.get("graph_overlays") or ())
        return cls(experiment_id, arm, turn, raw.get("modules") or {}, overlays, evidence)


def expand_research_matrix(raw: Mapping, *, turn: int, max_arms: int = 256):
    """Expand a bounded Cartesian experiment matrix into replayable bindings."""
    experiment_id = str(raw.get("experiment_id") or raw.get("id") or "")
    evidence = tuple(str(item) for item in raw.get("evidence") or ())
    if not experiment_id or not evidence or type(max_arms) is not int or not 1 <= max_arms <= 4096:
        raise GraphError("research matrix requires experiment, evidence and a bounded arm limit")
    factors = []
    for module, parameters in (raw.get("modules") or {}).items():
        for name, values in parameters.items():
            factors.append(("module", str(module), str(name), tuple(values)))
    for scope, parameters in (raw.get("graphs") or {}).items():
        for name, values in parameters.items():
            factors.append(("graph", str(scope), str(name), tuple(values)))
    if not factors or any(not values for _, _, _, values in factors):
        raise GraphError("research matrix factors require nonempty value lists")
    arm_count = 1
    for _, _, _, values in factors:
        arm_count *= len(values)
        if arm_count > max_arms:
            raise GraphError(f"research matrix exceeds {max_arms} arms")
    result = []
    for index, combination in enumerate(product(*(row[3] for row in factors))):
        modules, graph_values = {}, {}
        assignment = {}
        for (kind, owner, name, _), value in zip(factors, combination):
            assignment[f"{kind}:{owner}:{name}"] = value
            target = modules if kind == "module" else graph_values
            target.setdefault(owner, {})[name] = value
        encoded = json.dumps(assignment, sort_keys=True, separators=(",", ":"), default=str)
        arm = f"arm-{index:03d}-{hashlib.sha256(encoded.encode()).hexdigest()[:8]}"
        overlays = tuple(GraphOverlay(scope, values, experiment_id, arm, evidence)
                         for scope, values in graph_values.items())
        result.append(ResearchBinding(
            experiment_id, arm, turn, modules, overlays, evidence))
    return tuple(result)


@dataclass(frozen=True)
class StrategyContribution:
    module_id: str
    operations: tuple[Operation, ...] = ()
    completion_contracts: tuple[CompletionContract, ...] = ()
    order_links: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    facts: Mapping = field(default_factory=dict)
    diagnostics: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.module_id:
            raise GraphError("strategy contribution needs a module ID")
        operation_ids = {operation.id for operation in self.operations}
        if len(operation_ids) != len(self.operations):
            raise GraphError(f"module {self.module_id} emitted duplicate operation IDs")
        if any(contract.operation_id not in operation_ids
               for contract in self.completion_contracts):
            raise GraphError(f"module {self.module_id} completion contract has no operation")
        if set(self.order_links) - operation_ids:
            raise GraphError(f"module {self.module_id} linked an unknown operation")
        object.__setattr__(self, "order_links", MappingProxyType(
            {str(key): tuple(value) for key, value in self.order_links.items()}))
        object.__setattr__(self, "facts", MappingProxyType(dict(self.facts)))


@dataclass(frozen=True)
class StrategyModule:
    id: str
    domains: tuple[str, ...]
    produce: object
    after: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.id or not callable(self.produce):
            raise GraphError("strategy module requires an ID and provider")


@dataclass(frozen=True)
class ContributionBundle:
    operations: tuple[Operation, ...]
    completion_contracts: tuple[CompletionContract, ...]
    order_links: Mapping[str, tuple[str, ...]]
    facts: Mapping
    diagnostics: tuple[str, ...]
    provenance: tuple[str, ...]
    modules: tuple[str, ...]


class StrategyModuleRegistry:
    """Topologically compose typed strategy providers without blackboard coupling."""

    def __init__(self, modules=()):
        self.modules = {}
        for module in modules:
            self.register(module)
        self._ordered()

    def register(self, module: StrategyModule):
        if not isinstance(module, StrategyModule) or module.id in self.modules:
            raise GraphError("strategy module IDs must be unique")
        self.modules[module.id] = module
        return self

    def _ordered(self):
        unknown = {dependency for module in self.modules.values()
                   for dependency in module.after if dependency not in self.modules}
        if unknown:
            raise GraphError(f"unknown strategy module dependencies {sorted(unknown)}")
        ordered, visiting, visited = [], set(), set()

        def visit(identity):
            if identity in visiting:
                raise GraphError(f"strategy module dependency cycle through {identity}")
            if identity in visited:
                return
            visiting.add(identity)
            for dependency in self.modules[identity].after:
                visit(dependency)
            visiting.remove(identity)
            visited.add(identity)
            ordered.append(identity)

        for identity in self.modules:
            visit(identity)
        return tuple(ordered)

    @staticmethod
    def _parameterize(operation, parameters, research, module_id):
        deadline = operation.deadline
        if deadline is not None:
            deadline += parameters.deadline_delta
        costs = {key: amount * parameters.cost_multiplier
                 for key, amount in operation.costs.items()}
        per_turn = {key: amount * parameters.cost_multiplier
                    for key, amount in operation.per_turn_costs.items()}
        bindings = {**dict(operation.bindings), "module": module_id,
                    "module_parameters": {
                        "benefit_multiplier": parameters.benefit_multiplier,
                        "cost_multiplier": parameters.cost_multiplier,
                        "uncertainty_add": parameters.uncertainty_add,
                        "deadline_delta": parameters.deadline_delta}}
        evidence = operation.evidence
        if research is not None:
            bindings["research"] = {"experiment_id": research.experiment_id,
                                    "arm": research.arm, "turn": research.turn}
            evidence = tuple((*evidence, *research.evidence))
        return replace(operation,
                       benefit=operation.benefit * parameters.benefit_multiplier,
                       costs=costs, per_turn_costs=per_turn,
                       uncertainty=operation.uncertainty + parameters.uncertainty_add,
                       deadline=deadline, bindings=bindings,
                       evidence=tuple(dict.fromkeys(evidence)))

    def collect(self, obs, ctx, *, parameters=None, research=None):
        parameters = dict(parameters or {})
        unknown_parameters = set(parameters) - set(self.modules)
        unknown_research = (set(research.modules) - set(self.modules)
                            if research is not None else set())
        if unknown_parameters or unknown_research:
            raise GraphError("parameters name unknown strategy modules: "
                             f"{sorted(unknown_parameters | unknown_research)}")
        if research is not None and research.turn != obs.turn:
            raise GraphError("strategy research binding is stale")
        operations, contracts, diagnostics, provenance = [], [], [], []
        links, facts, seen = {}, {}, set()
        completed_modules = []
        for identity in self._ordered():
            module = self.modules[identity]
            unavailable = [dependency for dependency in module.after
                           if dependency not in completed_modules]
            if unavailable:
                diagnostics.append(
                    f"{identity}: unavailable dependencies {sorted(unavailable)}")
                continue
            raw = parameters.get(identity, ModuleParameters())
            if not isinstance(raw, ModuleParameters):
                raw = ModuleParameters.from_mapping(raw)
            if research is not None and identity in research.modules:
                merged = {**raw.__dict__, **dict(research.modules[identity])}
                raw = ModuleParameters.from_mapping(merged)
            if not raw.enabled:
                diagnostics.append(f"{identity}: disabled by parameters")
                continue
            contribution = module.produce(obs, ctx, raw)
            if not isinstance(contribution, StrategyContribution):
                raise GraphError(f"strategy module {identity} returned an invalid contribution")
            if contribution.module_id != identity:
                raise GraphError(f"strategy module {identity} returned contribution for {contribution.module_id}")
            adjusted = tuple(self._parameterize(operation, raw, research, identity)
                             for operation in contribution.operations)
            wrong_domains = {str(operation.bindings.get("domain")) for operation in adjusted
                             if operation.bindings.get("domain") not in module.domains}
            if wrong_domains:
                raise GraphError(
                    f"strategy module {identity} emitted undeclared domains {sorted(wrong_domains)}")
            duplicates = seen & {operation.id for operation in adjusted}
            if duplicates:
                raise GraphError(f"duplicate operation IDs across modules: {sorted(duplicates)}")
            seen.update(operation.id for operation in adjusted)
            operations.extend(adjusted)
            contracts.extend(contribution.completion_contracts)
            duplicate_links = set(links) & set(contribution.order_links)
            if duplicate_links:
                raise GraphError(f"duplicate operation links: {sorted(duplicate_links)}")
            links.update(contribution.order_links)
            overlap = set(facts) & set(contribution.facts)
            if overlap:
                raise GraphError(f"duplicate contributed facts: {sorted(overlap)}")
            facts.update(contribution.facts)
            diagnostics.extend(contribution.diagnostics)
            provenance.extend(contribution.provenance)
            completed_modules.append(identity)
        return ContributionBundle(
            tuple(operations), tuple(contracts), MappingProxyType(links),
            MappingProxyType(facts), tuple(diagnostics),
            tuple(dict.fromkeys(provenance)), tuple(completed_modules))


@dataclass(frozen=True)
class TemporalSelection:
    selected: tuple[str, ...]
    value: float
    rejected: Mapping[str, str]
    calendar: Mapping[int, tuple[tuple[int, int, str], ...]]
    consumables_used: Mapping[str, float]
    per_turn_used: Mapping[int, Mapping[str, float]]
    approximate: bool


def _overlap(a_start, a_end, b_start, b_end):
    return a_start < b_end and b_start < a_end


def _serializable(value):
    if isinstance(value, Mapping):
        return {str(key): _serializable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_serializable(item) for item in value]
    return value


class TemporalPortfolioPlanner:
    """Bounded beam search over resources, actors, benefit claims and time."""

    def __init__(self, beam_width: int = 256):
        if type(beam_width) is not int or beam_width < 1:
            raise GraphError("portfolio beam width must be positive")
        self.beam_width = beam_width

    def select(self, operations: Iterable[Operation], *, turn: int,
               consumables: Mapping[str, float | None],
               per_turn: Mapping[str, float | None],
               discount: float = .9) -> TemporalSelection:
        if type(discount) not in (int, float) or not 0 < discount <= 1:
            raise GraphError("portfolio temporal discount must be in (0, 1]")
        operations = tuple(sorted(operations, key=lambda operation: operation.id))
        if len({operation.id for operation in operations}) != len(operations):
            raise GraphError("portfolio operation IDs must be unique")
        rejected = {}
        eligible = []
        for operation in operations:
            reason = None
            if operation.deadline is not None and operation.ready_turn > operation.deadline:
                reason = "misses deadline"
            elif operation.value_at(turn, discount) <= 0:
                reason = "nonpositive risk-adjusted value"
            else:
                for resource, amount in operation.costs.items():
                    available = consumables.get(resource)
                    if amount > 0 and available is None:
                        reason = f"unknown consumable capacity: {resource}"
                        break
                    if available is None:
                        continue
                    if amount > available:
                        reason = f"insufficient consumable capacity: {resource}"
                        break
            if reason is None:
                for resource, amount in operation.per_turn_costs.items():
                    available = per_turn.get(resource)
                    if amount > 0 and available is None:
                        reason = f"unknown per-turn capacity: {resource}"
                        break
                    if available is None:
                        continue
                    if amount > available:
                        reason = f"insufficient per-turn capacity: {resource}@{operation.ready_turn}"
                        break
            if reason:
                rejected[operation.id] = reason
            else:
                eligible.append(operation)

        def feasible(bundle, candidate):
            if any(existing.exclusive & candidate.exclusive for existing in bundle):
                return False
            used = {key: 0.0 for key in consumables}
            for operation in (*bundle, candidate):
                for key, amount in operation.costs.items():
                    used[key] = used.get(key, 0.0) + amount
                    if consumables.get(key) is None:
                        if used[key] > 0:
                            return False
                        continue
                    if used[key] > consumables[key]:
                        return False
            start, end = candidate.ready_turn, candidate.ready_turn + candidate.duration
            for existing in bundle:
                if (candidate.actor_ids & existing.actor_ids
                        and _overlap(start, end, existing.ready_turn,
                                     existing.ready_turn + existing.duration)):
                    return False
            usage = {}
            for operation in (*bundle, candidate):
                for when in range(operation.ready_turn, operation.ready_turn + operation.duration):
                    for key, amount in operation.per_turn_costs.items():
                        usage[(when, key)] = usage.get((when, key), 0.0) + amount
                        if per_turn.get(key) is None:
                            if usage[(when, key)] > 0:
                                return False
                            continue
                        if usage[(when, key)] > per_turn[key]:
                            return False
            return True

        def ranking(bundle):
            return (-sum(operation.value_at(turn, discount) for operation in bundle),
                    tuple(operation.id for operation in bundle))

        beam = [()]
        approximate = False
        for operation in eligible:
            expanded = list(beam)
            expanded.extend(bundle + (operation,) for bundle in beam if feasible(bundle, operation))
            expanded.sort(key=ranking)
            approximate |= len(expanded) > self.beam_width
            beam = expanded[:self.beam_width]
        selected_ops = min(beam, key=ranking)
        selected = tuple(operation.id for operation in selected_ops)
        for operation in eligible:
            if operation.id not in selected:
                rejected[operation.id] = "excluded by higher-value feasible portfolio"
        calendar = {}
        consumables_used = {}
        per_turn_used = {}
        for operation in selected_ops:
            for actor in operation.actor_ids:
                calendar.setdefault(actor, []).append(
                    (operation.ready_turn, operation.ready_turn + operation.duration, operation.id))
            for key, amount in operation.costs.items():
                consumables_used[key] = consumables_used.get(key, 0.0) + amount
            for when in range(operation.ready_turn, operation.ready_turn + operation.duration):
                row = per_turn_used.setdefault(when, {})
                for key, amount in operation.per_turn_costs.items():
                    row[key] = row.get(key, 0.0) + amount
        return TemporalSelection(
            selected, -ranking(selected_ops)[0], MappingProxyType(rejected),
            MappingProxyType({actor: tuple(sorted(rows)) for actor, rows in calendar.items()}),
            MappingProxyType(consumables_used),
            MappingProxyType({when: MappingProxyType(row) for when, row in per_turn_used.items()}),
            approximate)


@dataclass(frozen=True)
class BeliefScenario:
    id: str
    probability: float
    outcomes: Mapping[str, Mapping[str, float]]


def belief_adjusted(operation: Operation, scenarios: Iterable[BeliefScenario]) -> Operation:
    """Condition one operation on explicit opponent hypotheses."""
    scenarios = tuple(scenarios)
    if not scenarios or abs(sum(row.probability for row in scenarios) - 1) > 1e-6:
        raise GraphError("opponent belief probabilities must sum to one")
    probabilities = []
    losses = []
    for scenario in scenarios:
        if not scenario.id or not 0 <= scenario.probability <= 1:
            raise GraphError("invalid opponent belief scenario")
        outcome = scenario.outcomes.get(operation.id) or {}
        probability = outcome.get("probability", operation.probability)
        loss = outcome.get("expected_loss", operation.expected_loss)
        if any(type(value) not in (int, float) or not isfinite(value) for value in (probability, loss)):
            raise GraphError("opponent outcome estimates must be finite")
        probabilities.append((scenario.probability, probability))
        losses.append((scenario.probability, loss))
    mean_probability = sum(weight * value for weight, value in probabilities)
    mean_loss = sum(weight * value for weight, value in losses)
    variance = sum(weight * (value - mean_probability) ** 2 for weight, value in probabilities)
    return replace(operation, probability=mean_probability, expected_loss=mean_loss,
                   uncertainty=operation.uncertainty + sqrt(variance),
                   basis=operation.basis + "; opponent belief mixture: " +
                         ", ".join(f"{row.id}={row.probability:.3f}" for row in scenarios),
                   evidence=operation.evidence + tuple(f"belief:{row.id}" for row in scenarios))


def _estimate_operation(*, identity, domain, turn, estimate, bindings):
    required = ("benefit", "opportunity_cost", "ready_turn", "deadline", "basis", "evidence")
    if estimate.get("turn") != turn or any(key not in estimate for key in required):
        return None
    evidence = estimate["evidence"]
    if not isinstance(evidence, (list, tuple)) or not evidence:
        return None
    try:
        return Operation(
            id=identity, graph_id=ULM_STRATEGY.id, node_id=domain,
            ready_turn=int(estimate["ready_turn"]), deadline=int(estimate["deadline"]),
            probability=float(estimate.get("probability", 1.0)),
            benefit=float(estimate["benefit"]),
            expected_loss=float(estimate.get("expected_loss", 0)),
            opportunity_cost=float(estimate["opportunity_cost"]),
            uncertainty=float(estimate.get("uncertainty", 0)),
            duration=int(estimate.get("duration", 1)),
            actor_ids=frozenset(int(actor) for actor in estimate.get("actors", ())),
            costs=estimate.get("costs") or {},
            per_turn_costs=estimate.get("per_turn_costs") or {},
            exclusive=frozenset(str(key) for key in estimate.get("exclusive", ())),
            bindings={"domain": domain, **bindings},
            basis=str(estimate["basis"]), evidence=tuple(str(item) for item in evidence))
    except (TypeError, ValueError, GraphError):
        return None


def adapt_magic(*, turn, nation_id, missions, estimates):
    if nation_id != 60:
        return []
    result = []
    for mission in missions:
        if not mission.get("deploy_ready"):
            continue
        key = f"{mission.get('profile')}:{mission.get('mission')}"
        operation = _estimate_operation(identity=f"magic:{key}", domain="magic", turn=turn,
            estimate=estimates.get(key) or {}, bindings={"profile": mission.get("profile"),
                "mission": mission.get("mission")})
        if operation:
            result.append(operation)
    return result


def adapt_expansion(operations):
    """Lift grounded Ulm expansion operations into the national portfolio."""
    return [replace(operation, graph_id=ULM_STRATEGY.id, node_id="expansion",
                    bindings={**dict(operation.bindings), "domain": "expansion"})
            for operation in operations]


def adapt_research_graph(operations):
    """Lift the bound MA Ulm research-progression operations into the portfolio.

    `adapt_research` below lifts the combat/forge AGENDA's already-chosen
    objectives; it holds no progression of its own and never reaches
    `research_school`.  The progression lives in
    `adaptive_strategy.ulm_research_operations`, which already reaches
    `research_school` directly; this makes the same operations visible to the
    national portfolio, exactly as `adapt_expansion` does for expansion.
    """
    return [replace(operation, graph_id=ULM_STRATEGY.id, node_id="research",
                    bindings={**dict(operation.bindings), "domain": "research"})
            for operation in operations]


def adapt_research(*, turn, nation_id, agenda, estimates):
    if nation_id != 60:
        return []
    result = []
    for objective in agenda:
        if not objective.get("choose_research"):
            continue
        identity = str(objective.get("id") or objective.get("branch") or "")
        operation = _estimate_operation(identity=f"research:{identity}", domain="research", turn=turn,
            estimate=estimates.get(identity) or {}, bindings={"objective": identity})
        if operation:
            result.append(operation)
    return result


def adapt_economy(*, turn, nation_id, candidates, assessment):
    """Lift only current, candidate-bound economy valuations.

    Production net value already includes acquisition cost, so the temporal
    portfolio must not debit the gold quote again.  The alternatives remain
    mutually exclusive because they reuse the same queues and treasury.
    """
    if (nation_id != 60 or assessment.get("turn") != turn
            or assessment.get("nation_id") != nation_id
            or assessment.get("kind") != "production_net_value"
            or assessment.get("unit") != "gold-eq"
            or assessment.get("scope") != "feasible_economy_alternatives"):
        return []
    result = []
    for candidate in candidates:
        estimate = (assessment.get("estimates") or {}).get(candidate.get("id"), {})
        net = estimate.get("net_value")
        if (candidate.get("turn") != turn or candidate.get("nation_id") != nation_id
                or candidate.get("kind") != "economy_alternative"
                or estimate.get("candidate") != candidate
                or estimate.get("unit") != "gold-eq" or not estimate.get("basis")
                or type(net) not in (int, float) or not isfinite(net)):
            continue
        result.append(Operation(
            id=f"economy:{candidate['id']}", graph_id=ULM_STRATEGY.id,
            node_id="economy", ready_turn=turn, deadline=turn,
            probability=1, benefit=float(net), expected_loss=0,
            opportunity_cost=0, exclusive=frozenset({"economy_alternative"}),
            bindings={"domain": "economy", "candidate": candidate["id"]},
            basis=str(estimate["basis"]),
            evidence=(f"campaign_investment_assessment:t{turn}",)))
    return result


def adapt_campaigns(*, turn, nation_id, domain, rows, estimates):
    """Adapt explicit defense/war/diplomacy estimates to the shared contract."""
    if nation_id != 60 or domain not in {"defense", "war", "diplomacy"}:
        return []
    result = []
    for row in rows:
        identity = str(row.get("id") or "")
        estimate = estimates.get(identity) or {}
        if not identity or estimate.get("candidate") != row:
            continue
        operation = _estimate_operation(
            identity=f"{domain}:{identity}", domain=domain, turn=turn,
            estimate=estimate,
            bindings={"candidate": identity, "target": row.get("target")})
        if operation:
            result.append(operation)
    return result


def adapt_thrones(*, turn, nation_id, rows):
    if nation_id != 60:
        return []
    result = []
    for row in rows:
        utility = row.get("utility")
        probability = row.get("p_capture")
        preparation = row.get("preparation_only") is True
        if type(utility) not in (int, float) or not isfinite(utility) or utility <= 0:
            continue
        if probability is None and not preparation:
            continue
        probability = 1.0 if preparation else probability
        result.append(Operation(
            id=f"throne:{row.get('province')}:{row.get('action')}",
            graph_id=ULM_STRATEGY.id, node_id="throne", ready_turn=turn,
            deadline=int(row.get("deadline", turn + 12)), probability=float(probability),
            benefit=float(utility), expected_loss=float(row.get("expected_loss_gold") or 0),
            opportunity_cost=0, bindings={"domain": "throne", "province": row.get("province"),
                "action": row.get("action"), "preparation_only": preparation},
            exclusive=frozenset({f"benefit:throne:{row.get('province')}"}),
            basis="current throne portfolio policy utility; preparation remains distinct from capture",
            evidence=(f"throne_portfolio:t{turn}",)))
    return result


def adapt_sieges(*, turn, nation_id, rows):
    if nation_id != 60:
        return []
    result = []
    for row in rows:
        estimate = {"turn": turn, "benefit": row.get("utility"), "opportunity_cost": 0,
                    "expected_loss": row.get("expected_loss", 0),
                    "probability": row.get("probability", 1),
                    "ready_turn": row.get("ready_turn", turn),
                    "deadline": row.get("deadline", turn + 12),
                    "duration": row.get("duration", 1), "actors": row.get("actors", ()),
                    "costs": row.get("costs", {}), "per_turn_costs": row.get("per_turn_costs", {}),
                    "basis": row.get("basis"), "evidence": row.get("evidence", [f"siege:t{turn}"])}
        operation = _estimate_operation(identity=f"siege:{row.get('province')}", domain="siege",
            turn=turn, estimate=estimate, bindings={"province": row.get("province")})
        if operation:
            result.append(operation)
    return result


@dataclass(frozen=True)
class NationalPortfolio:
    selected: tuple[str, ...]
    selection: TemporalSelection
    instance: StrategyInstance


@dataclass(frozen=True)
class RepairTrigger:
    operation_id: str
    kind: str
    evidence: str


def detect_runtime_repairs(obs, candidates, previous=None, *, stalled=()):
    """Detect current observations that invalidate an operation reservation."""
    living = {unit.get("instance_id") for unit in obs.commanders
              if unit.get("nation") == obs.nation_id and unit.get("current_hp", 0) > 0}
    stalled = set(stalled or ())
    triggers = []
    for operation in candidates:
        missing = sorted(operation.actor_ids - living)
        if operation.actor_ids and missing:
            triggers.append(RepairTrigger(
                operation.id, "actor_unavailable",
                f"current observation lacks living friendly actors {missing}"))
        elif operation.id in stalled:
            triggers.append(RepairTrigger(
                operation.id, "execution_stalled",
                "execution feedback marked the operation stalled this turn"))
    return tuple(triggers)


def builtin_strategy_modules():
    """Adapters for the current specialists, exposed through one typed protocol."""
    def contribution(identity, operations):
        return StrategyContribution(identity, operations=tuple(operations),
                                    provenance=(f"module:{identity}",))

    def expansion(obs, ctx, parameters):
        return contribution("expansion", adapt_expansion(
            ctx.features.get("expansion_strategy_operations") or ()))

    def magic(obs, ctx, parameters):
        return contribution("magic", adapt_magic(
            turn=obs.turn, nation_id=obs.nation_id,
            missions=ctx.features.get("magic_mission_plans") or (),
            estimates=ctx.features.get("strategy_magic_estimates") or {}))

    def research(obs, ctx, parameters):
        return contribution("research", adapt_research(
            turn=obs.turn, nation_id=obs.nation_id,
            agenda=ctx.features.get("magic_research_agenda") or (),
            estimates=ctx.features.get("strategy_research_estimates") or {}))

    def economy(obs, ctx, parameters):
        return contribution("economy", adapt_economy(
            turn=obs.turn, nation_id=obs.nation_id,
            candidates=ctx.features.get("campaign_investment_candidates") or (),
            assessment=ctx.features.get("campaign_investment_assessment") or {}))

    def campaign(domain):
        def provide(obs, ctx, parameters):
            return contribution(domain, adapt_campaigns(
                turn=obs.turn, nation_id=obs.nation_id, domain=domain,
                rows=ctx.features.get(f"strategy_{domain}_candidates") or (),
                estimates=ctx.features.get(f"strategy_{domain}_estimates") or {}))
        return provide

    def throne(obs, ctx, parameters):
        portfolio = ctx.features.get("throne_portfolio") or {}
        return contribution("throne", adapt_thrones(
            turn=obs.turn, nation_id=obs.nation_id,
            rows=portfolio.get("rows") or ()))

    def siege(obs, ctx, parameters):
        return contribution("siege", adapt_sieges(
            turn=obs.turn, nation_id=obs.nation_id,
            rows=ctx.features.get("strategy_siege_candidates") or ()))

    return (
        StrategyModule("expansion", ("expansion",), expansion),
        StrategyModule("economy", ("economy",), economy),
        StrategyModule("defense", ("defense",), campaign("defense")),
        StrategyModule("war", ("war",), campaign("war")),
        StrategyModule("diplomacy", ("diplomacy",), campaign("diplomacy")),
        StrategyModule("research", ("research",), research),
        StrategyModule("magic", ("magic",), magic),
        StrategyModule("siege", ("siege",), siege),
        StrategyModule("throne", ("throne",), throne),
    )


def compose_national_portfolio(*, nation_id, turn, candidates, consumables, per_turn,
                               previous=None, beam_width=None, repair_triggers=(),
                               definition=ULM_STRATEGY, library=None, overlays=()):
    if definition.nations and nation_id not in definition.nations:
        raise GraphError(f"strategy graph {definition.id} does not support nation {nation_id}")
    candidates = tuple(candidates)
    if any(operation.graph_id != definition.id for operation in candidates):
        raise GraphError("national portfolio received an operation from another graph")
    definitions = {SHARED_STRATEGY.id: SHARED_STRATEGY,
                   ULM_STRATEGY.id: ULM_STRATEGY, **dict(library or {})}
    definitions[definition.id] = definition
    expanded = StrategyComposer(definitions).expanded(definition.id, overlays=overlays)
    beam_width = int(expanded.parameters.get("beam_width", 256) if beam_width is None
                     else beam_width)
    discount = float(expanded.parameters.get("temporal_discount", .9))
    unknown_nodes = {operation.node_id for operation in candidates} - set(expanded.nodes)
    if unknown_nodes:
        raise GraphError(f"national portfolio operations name unknown nodes {sorted(unknown_nodes)}")
    repairs = {trigger.operation_id: trigger for trigger in repair_triggers}
    if any(identity not in {operation.id for operation in candidates} for identity in repairs):
        raise GraphError("repair trigger names unknown operation")
    selection = TemporalPortfolioPlanner(beam_width).select(
        (operation for operation in candidates if operation.id not in repairs),
        turn=turn, consumables=consumables, per_turn=per_turn, discount=discount)
    if repairs:
        rejected = dict(selection.rejected)
        rejected.update({identity: f"runtime repair: {trigger.kind}"
                         for identity, trigger in repairs.items()})
        selection = replace(selection, rejected=MappingProxyType(rejected))
    selected_ops = [operation for operation in candidates if operation.id in selection.selected]
    domains = sorted({str(operation.bindings.get("domain")) for operation in selected_ops})
    prior_revision = int((previous or {}).get("revision", -1))
    statuses = {operation.id: ("selected" if operation.id in selection.selected else "deferred")
                for operation in candidates}
    statuses.update({identity: "blocked" for identity in selection.rejected
                     if identity not in statuses})
    reasons = [f"{identity}: {reason}" for identity, reason in sorted(selection.rejected.items())]
    current_ids = {operation.id for operation in candidates}
    for identity in (previous or {}).get("selected", ()):
        if identity not in current_ids:
            statuses[identity] = "cancelled"
            reasons.append(
                f"{identity}: reservation released after it was not reproposed from current evidence")
        elif identity not in selection.selected:
            reasons.append(f"{identity}: prior reservation released during portfolio repair")
    for identity, trigger in sorted(repairs.items()):
        statuses[identity] = ("cancelled" if identity in (previous or {}).get("selected", ())
                              else "blocked")
        reasons.append(f"{identity}: {trigger.kind}; {trigger.evidence}")
    instance = StrategyInstance(
        definition_id=definition.id, definition_version=definition.version,
        nation_id=nation_id, turn=turn, revision=prior_revision + 1,
        parent_revision=prior_revision if prior_revision >= 0 else None,
        statuses=statuses, selected=selection.selected,
        bindings={"domains": domains,
                  "consumables_used": dict(selection.consumables_used),
                  "per_turn_used": {str(k): dict(v) for k, v in selection.per_turn_used.items()},
                  "selected_operations": {
                      operation.id: {
                          "node_id": operation.node_id,
                          "ready_turn": operation.ready_turn,
                          "deadline": operation.deadline,
                          "value": operation.value_at(turn, discount),
                          "bindings": _serializable(operation.bindings),
                          "basis": operation.basis,
                          "evidence": list(operation.evidence),
                      }
                      for operation in selected_ops},
                  "graph_overlays": [{
                      "scope": overlay.scope,
                      "experiment_id": overlay.experiment_id,
                      "arm": overlay.arm,
                      "values": _serializable(overlay.values),
                      "evidence": list(overlay.evidence),
                  } for overlay in overlays],
                  "graph_parameters": _serializable(expanded.parameters)},
        reasons=tuple(reasons))
    return NationalPortfolio(selection.selected, selection, instance)


def refresh_national_portfolio(obs, ctx):
    """Compose all currently published, explicitly valued domain candidates."""
    registry = StrategyModuleRegistry(builtin_strategy_modules())
    for module in ctx.features.get("strategy_modules") or ():
        registry.register(module)
    parameters = {identity: ModuleParameters.from_mapping(raw)
                  for identity, raw in
                  (ctx.features.get("strategy_module_parameters") or {}).items()}
    research = ResearchBinding.from_mapping(
        ctx.features.get("strategy_experiment"), turn=obs.turn)
    bundle = registry.collect(obs, ctx, parameters=parameters, research=research)
    definition = ctx.features.get("strategy_graph_definition") or ULM_STRATEGY
    library = {SHARED_STRATEGY.id: SHARED_STRATEGY,
               ULM_STRATEGY.id: ULM_STRATEGY,
               **dict(ctx.features.get("strategy_graph_library") or {})}
    library[definition.id] = definition
    overlays = tuple(ctx.features.get("strategy_graph_overlays") or ())
    if research is not None:
        overlays = (*overlays, *research.graph_overlays)
    if any(not isinstance(overlay, GraphOverlay) for overlay in overlays):
        raise GraphError("strategy_graph_overlays must contain GraphOverlay values")
    candidates = [replace(operation, graph_id=definition.id)
                  for operation in bundle.operations]
    state = obs.nation_state or {}
    consumables = {"gold": state.get("gold")}
    for path, amount in (state.get("gem_stock_by_path") or {}).items():
        consumables[f"gems:{path}"] = amount
    budget = ctx.features.get("budget")
    if consumables["gold"] is None and budget is not None:
        consumables["gold"] = budget.purse.get("gold")
    per_turn = dict(ctx.features.get("strategy_per_turn_capacities") or {})
    from dominions.agent.types import Lane

    memory = ctx.remember(Lane.STRATEGY).setdefault("national_strategy_portfolio", {})
    repairs = detect_runtime_repairs(
        obs, candidates, memory or None,
        stalled=ctx.features.get("stalled_strategy_operations") or ())
    result = compose_national_portfolio(
        nation_id=obs.nation_id, turn=obs.turn, candidates=candidates,
        consumables=consumables, per_turn=per_turn, previous=memory or None,
        repair_triggers=repairs, definition=definition, library=library,
        overlays=overlays)
    memory.clear()
    memory.update(result.instance.as_dict())
    ctx.features["national_strategy_candidates"] = candidates
    expanded = StrategyComposer(library).expanded(definition.id, overlays=overlays)
    selected_nodes = [operation.node_id for operation in candidates
                      if operation.id in result.selected]
    ctx.features["strategy_tool_scope"] = expanded.tool_scope(selected_nodes)
    ctx.features["strategy_graph_library"] = library
    ctx.features["strategy_graph_definition"] = definition
    existing_links = dict(ctx.features.get("strategy_operation_orders") or {})
    for identity, links in bundle.order_links.items():
        existing_links[identity] = tuple(dict.fromkeys(
            (*existing_links.get(identity, ()), *links)))
    ctx.features["strategy_operation_orders"] = existing_links
    ctx.features["strategy_completion_contracts"] = bundle.completion_contracts
    ctx.features["strategy_facts"] = dict(bundle.facts)
    ctx.features["strategy_contributions"] = {
        "turn": obs.turn, "modules": list(bundle.modules),
        "diagnostics": list(bundle.diagnostics),
        "provenance": list(bundle.provenance),
        "research": ({"experiment_id": research.experiment_id, "arm": research.arm}
                     if research else None),
        "graph_overlays": [{"scope": overlay.scope,
                            "experiment_id": overlay.experiment_id,
                            "arm": overlay.arm}
                           for overlay in overlays],
    }
    ctx.features["national_strategy_portfolio"] = {
        "turn": obs.turn, "selected": list(result.selected),
        "value": result.selection.value,
        "rejected": dict(result.selection.rejected),
        "calendar": {str(actor): list(rows) for actor, rows in result.selection.calendar.items()},
        "repair_triggers": [trigger.__dict__ for trigger in repairs],
        "instance": result.instance.as_dict(),
        "scope": "portfolio selection; only explicitly linked domain adapters constrain orders",
    }
    from dominions.agent.adaptive_strategy import record_instance
    record_instance(ctx.features.get("beliefs"), result.instance)
    return result


def order_key(order) -> str:
    """Stable identity for explicitly linking a proposed order to an operation."""
    return json.dumps({"method": order.method, "commander_iid": order.commander_iid,
                       "args": order.args}, sort_keys=True, separators=(",", ":"), default=str)


def linked_order_exclusions(orders, portfolio, links):
    """Exclude only orders explicitly linked to an unselected operation.

    Unlinked orders remain under their existing lane/synthesis gates. If two
    operations link the same order, one selected operation is sufficient.
    """
    selected = set((portfolio or {}).get("selected") or ())
    allowed_keys = {key for operation, keys in (links or {}).items()
                    if operation in selected for key in keys}
    denied = {key: operation for operation, keys in (links or {}).items()
              if operation not in selected for key in keys if key not in allowed_keys}
    return {id(order): f"strategy portfolio did not select operation {denied[order_key(order)]}"
            for order in orders if order_key(order) in denied}
