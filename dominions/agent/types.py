#!/usr/bin/env python3
"""The shapes every lane decider shares: the fog-limited `Observation` a decider is
given, the `TurnContext` blackboard threaded across lanes, the `Lane` enum, and
`LaneResult`/`ProposedOrder` -- a lane's typed, partial contribution to the turn.

Plain-English intent: a Dominions turn is several small decisions (economy, magic,
military, ...), not one. Each lane gets the SAME legal-only view of the game and a
shared scratch pad, and hands back a typed partial answer -- never raw bytes, never
more than that one lane's slice of the turn. `coordinator.Synthesis` is the only
thing that turns these partial answers into real orders (see `documents/
ml-architecture-plan.md`, section 2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Lane(Enum):
    """The turn's decision lanes (plan section 2's table), in the order the
    Coordinator runs them. SYNTHESIS is not one of the pluggable lanes a caller
    configures a `Decider` for -- it is the Coordinator's own fixed, always-
    deterministic reconciliation step (`coordinator.Synthesis`); it is listed here
    because a `LaneResult` records its provenance the same way every other lane's
    does."""

    PERCEPTION = "perception"
    STRATEGY = "strategy"
    DIPLOMACY = "diplomacy"
    ECONOMY = "economy"
    CHURCH = "church"          # temples, priests, preaching: dominion is a resource that dies
    MILITARY = "military"
    MAGIC = "magic"
    BATTLE = "battle"
    SYNTHESIS = "synthesis"


@dataclass
class Observation:
    """The ONE object every decider is given -- built from the nation's fog-limited
    `.trn` only (`isolation.fog_limited`). It deliberately has no `scores`/`status`
    field: those are the engine's god-view dumps (`scores.html`/`statusdump.txt`),
    and the isolation spine (plan section 1) says a decider never sees them.
    Asking for one anyway (`obs.scores`) raises `isolation.IsolationError` rather
    than `AttributeError`, so a leak attempt fails loud and names itself.
    """

    turn: int
    nation_file: str
    units: list[dict] = field(default_factory=list)
    #: The rest is what `agent.perception.perceive` reads from the same `.trn`
    #: (documents/agent-harness-loops.md, B1). Empty when the Observation was built
    #: from a gym env observation instead.
    nation_id: int | None = None
    provinces: list[dict] = field(default_factory=list)      # one per province record, with neighbours
    garrisons: dict[int, dict[int, int]] = field(default_factory=dict)  # province -> {type_id: exact count} (two lines)
    garrison_provenance: dict[int, dict] = field(default_factory=dict)  # report owner/turn, distinct from file observation turn
    events: list[dict] = field(default_factory=list)      #: this turn's province event messages (formats/trn_events)
    sightings: list[dict] = field(default_factory=list)      # other nations' visible units, aggregated
    nation_state: dict = field(default_factory=dict)         # own provinces/dominion/research/income when readable
    game_settings: dict = field(default_factory=dict)        # setup-provenance settings, never inferred from .trn
    thrones: dict[int, dict] = field(default_factory=dict)   # province -> {site_id, level, name} for every visible throne
    nation_scores: dict[int, dict] = field(default_factory=dict)   # nation -> latest score row (income, gems, research, dominion, army, victory_points)
    #: nation -> {"title", "phrases", "scales6", "paths_guess"}: every nation's pretender title, in the
    #: fog view from turn 1 (trn_nation.read_god_titles). The phrases are the god's magic (user
    #: 2026-09-04); `paths_guess` is a labelled keyword guess until the paired table exists.
    gods: dict[int, dict] = field(default_factory=dict)
    #: One dict per battle/army block in this turn's .trn (`formats.trn_battles`): the fought
    #: province, both sides' START composition by type, every commander's squads/placement/
    #: orders/formation, and our casualties read from the live array. The exact enemy roster
    #: after any fight -- the tactician's ruler and the independents model's best evidence.
    battles: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)  # native inbox, including raw unknown types
    message_status: dict = field(default_factory=dict)  # explicit decode coverage or failure

    @property
    def commanders(self) -> list[dict]:
        """Perceived commanders; execution availability is a separate order-file check.

        Legacy observations without identity flags retain the squadless fallback.
        """
        return [u for u in self.units
                if u.get("is_commander", u.get("squad_id") is None)]

    def __getattr__(self, name: str):
        # __getattr__ only fires when normal attribute lookup already failed, so
        # this never shadows a real dataclass field -- it only catches a decider
        # reaching for something that was never here to begin with.
        from dominions.agent.isolation import GOD_VIEW_KEYS, IsolationError

        if name in GOD_VIEW_KEYS:
            raise IsolationError(
                f"a decider asked an Observation for {name!r} -- that field is "
                "god-view only (documents/ml-architecture-plan.md section 1) and "
                "is never carried on the fog-limited Observation a decider receives")
        raise AttributeError(name)


@dataclass
class ProposedOrder:
    """One lane's typed, partial proposal for a single order -- not raw bytes.

    `method` names a `dominions.gym.env.DominionsEnv` action method (one of its
    `ACTION_SPACE` entries); `commander_iid` identifies the commander by
    `instance_id` (stable across a per-turn rebuild, unlike a raw byte offset) for
    a method that needs one; `args` are that method's other keyword parameters,
    exactly as `DominionsEnv` expects them. `coordinator.Synthesis` is the only
    code that turns this into a real write.
    """

    method: str
    commander_iid: int | None = None
    args: dict = field(default_factory=dict)
    #: THE SCORING CONTRACT (agent/value.py): what this order is worth to the nation under the
    #: strategy node, in gold-equivalents, with its basis. None = the lane has not valued it
    #: (allowed while lanes move under the contract; the ledger shows the gap).
    valuation: object | None = None


@dataclass
class Reason:
    """One step of a specialist's reasoning: which rule, model or gate ran (`step`), the
    evidence it read (`saw`), what it decided (`concluded`), and how strongly that pushed
    the choice (`weight`, the specialist's own scale). Plain data -- a rule engine, a net's
    feature attribution and a language model's stated reason all fit the same shape, which
    is what makes traces comparable across deciders and usable as ML labels."""

    step: str
    saw: object = None
    concluded: object = None
    weight: float | None = None


@dataclass
class Alternative:
    """One candidate a specialist offers: the orders it would issue THIS turn
    (possibly none, for a pure plan or evaluation), a plan in words, how many
    turns that plan spans (`horizon`, 1 = this turn only), a score the
    specialist assigns (higher is better, its own scale), a value estimate of
    the position if this alternative is followed (win-probability-like, or
    None), and free-form `features` other lanes or a deliberator can read
    (a threat map, a predicted battle outcome, a search's principal line...).
    Nothing here constrains WHAT the specialist is -- a net, a search over
    game states, a rule engine, a language model -- or how far it looks."""

    orders: list[ProposedOrder] = field(default_factory=list)
    plan: str | None = None
    horizon: int = 1
    score: float | None = None
    value: float | None = None
    features: dict[str, object] = field(default_factory=dict)
    #: WHY this alternative reads the way it does: ordered `Reason` steps, each naming the
    #: rule/model that fired, what it saw, and what it concluded. Stored per turn in the
    #: belief store's `decision` table, so any past choice can be explained without rerunning
    #: the game, and a training set can be built from (observation, trace, outcome).
    trace: list["Reason"] = field(default_factory=list)

    def because(self, step: str, saw: object = None, concluded: object = None, *, weight: float | None = None) -> "Alternative":
        """Append one reasoning step and return self, so a decider can build a trace inline."""
        self.trace.append(Reason(step=step, saw=saw, concluded=concluded, weight=weight))
        return self


@dataclass
class Proposal:
    """What a specialist hands up: its ranked alternatives (first = the one it
    would take alone), a one-paragraph summary a deliberator can read, and what
    it spent (`cost`: seconds, rollouts, tokens -- whatever it counts) so a
    budget can be enforced and reported. `alternatives[0]` is what fast mode
    submits; every alternative is what deliberate mode may choose among."""

    alternatives: list[Alternative] = field(default_factory=list)
    summary: str = ""
    cost: dict[str, float] = field(default_factory=dict)

    @property
    def top(self) -> Alternative | None:
        return self.alternatives[0] if self.alternatives else None


@dataclass
class LaneResult:
    """One lane's typed, partial contribution to the turn: any proposed orders,
    and/or a plan/stance summary for later lanes (via `TurnContext`) to read.
    `decider` is provenance -- which decider produced this, so a run can always
    say which lane was served by which implementation (plan section 2, "Every run
    records which decider served each lane"). `proposal` carries the specialist's
    full ranked alternatives (see `Proposal`); when it is set and `orders` is
    empty, the Coordinator takes `proposal.top.orders`."""

    lane: Lane
    decider: str = ""
    orders: list[ProposedOrder] = field(default_factory=list)
    plan: str | None = None
    stance: str | None = None
    proposal: Proposal | None = None

    def chosen_orders(self, alternative: int = 0) -> list[ProposedOrder]:
        """The orders this lane contributes if `alternative` is chosen (0 = the
        specialist's own first choice): explicit `orders` win, else that
        alternative's orders, else nothing."""
        if self.orders:
            return self.orders
        if self.proposal and 0 <= alternative < len(self.proposal.alternatives):
            return self.proposal.alternatives[alternative].orders
        return []


@dataclass(frozen=True)
class Budget:
    """What a specialist may spend this turn. `None` = unbounded. Fast mode
    (training / RL) sets small numbers; deliberate mode (a real game turn, not
    time-bound) leaves them open. A specialist reports what it used in
    `Proposal.cost`; the Coordinator records it, it does not police it."""

    seconds: float | None = None
    rollouts: int | None = None
    tokens: int | None = None


#: The Coordinator's two ways of playing a turn (see `coordinator.Coordinator`).
FAST = "fast"
DELIBERATE = "deliberate"


@dataclass
class TurnContext:
    """The shared blackboard the Coordinator threads through every lane, in order:
    earlier lanes' `LaneResult`s, retrieved skill snippets (plan section 3), and an
    open `features` slot for other ML's outputs a later lane can consume (a
    threat map, a value estimate, an opponent-model prediction) or for legal,
    local rules knowledge the Coordinator itself computed (e.g. gamedata's own
    recruit costs) -- never god-view; nothing here is sourced from `scores.html`
    or `statusdump.txt`.

    Horizon and memory, so a specialist is not confined to this turn:
    `history` is every earlier fog-limited `Observation` of this game, oldest
    first (the current one is the `obs` argument); `memory` is a per-lane dict
    that PERSISTS across turns (a multi-turn plan, a search tree, a cache), owned
    by whichever decider serves that lane. `mode` and `budget` say how the turn
    is being played; `constraints` is what a deliberator asked a re-run lane to
    honour (free-form, read by the specialist).
    """

    lane_results: dict[Lane, LaneResult] = field(default_factory=dict)
    skills: list[str] = field(default_factory=list)
    features: dict[str, object] = field(default_factory=dict)
    history: list[Observation] = field(default_factory=list)
    memory: dict[Lane, dict] = field(default_factory=dict)
    mode: str = FAST
    budget: Budget = field(default_factory=Budget)
    constraints: dict[str, object] = field(default_factory=dict)

    def record(self, result: LaneResult) -> None:
        """File `result` under its own lane, so a later lane's decider can read
        `ctx.lane_results[Lane.STRATEGY]` and see what already happened."""
        self.lane_results[result.lane] = result

    def remember(self, lane: Lane) -> dict:
        """This lane's persistent scratch space (created on first use)."""
        return self.memory.setdefault(lane, {})
