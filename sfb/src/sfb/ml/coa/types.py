"""Shared dataclasses for the COA tactical evaluator (ADR-148 Phase 1).

Both the enumerator and the scorer consume/produce these types. Keep this
file dependency-light — anything heavier than stdlib + numpy belongs in
the module that needs it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from sfb.protocol.game_protocol import ActionType


@dataclass(frozen=False)
class COA:
    """A single course of action for the enemy ship over one turn.

    Represents one consistent end-of-turn outcome that the enemy could plausibly
    achieve given their current state. The move_sequence is the impulse-by-impulse
    action list that produces this end state. Multiple sequences that land at the
    same `(end_position, end_facing, end_turn_mode_counter)` are deduped to a
    single COA before scoring.

    HET branches are represented as two COAs sharing the same prefix:
    one with `het_breakdown_occurred=False` (success) and one with `True`
    (tumbling outcome). The enumerator weights these by the breakdown
    probability when assigning prior mass at scoring time.
    """

    # --- Committed turn-level intent (revealed in D6 sensor lock-on) ---
    eaf_posture: int                  # 0-4 (alpha/agg/bal/def/evade)
    speed: int                         # 0-31, committed for the turn

    # --- End-of-turn observable state ---
    end_position: tuple[int, int]     # (q, r) hex coords
    end_facing: int                    # 0-5 (matches Facing enum integer values)
    end_turn_mode_counter: int        # hexes-since-last-turn at end of turn

    # --- Move sequence that produced this end state (impulse-indexed) ---
    move_sequence: list[ActionType] = field(default_factory=list)

    # --- HET branch tracking ---
    het_attempts: int = 0
    het_breakdown_occurred: bool = False  # True = tumbling subtree

    # --- Optional: rolled-up statistics for scoring ---
    hexes_moved: int = 0
    sideslips: int = 0


@dataclass(frozen=False)
class ScoredCOA:
    """A COA with an assigned prior probability.

    After `score_coas(...)` runs over a list[COA], the returned
    list[ScoredCOA] has `prior` values that sum to 1.0 across the set.
    Consumers use `prior` to weight expected-value calculations:
        E[outcome | own_action] = sum_over_COA(coa.prior × outcome(own_action, coa))
    """

    coa: COA
    prior: float                       # [0.0, 1.0], probabilities sum to 1 across the set

    # Optional diagnostic fields populated by the scorer:
    rationale: Optional[str] = None    # short string explaining the prior assignment

    @property
    def end_position(self) -> tuple[int, int]:
        return self.coa.end_position

    @property
    def end_facing(self) -> int:
        return self.coa.end_facing

    @property
    def eaf_posture(self) -> int:
        return self.coa.eaf_posture

    @property
    def speed(self) -> int:
        return self.coa.speed
