"""Course-of-Action (COA) tactical evaluator — see ADR-148.

Single rule-based enumeration of enemy plan space, scored by tier-1
hand-coded prior (later: learned). Consumed by per-decision evaluators
(movement, EAF, fire, shield) to drive richer obs features and, eventually,
search-augmented policy distillation.

Public surface:
    types.COA, types.ScoredCOA   — shared dataclasses
    enumerator.enumerate_enemy_coas(...)  — rule-based BFS
    scorer.score_coas(...)                — tier-1 prior assignment
    movement_evaluator.evaluate(...)      — first consumer
"""
from sfb.ml.coa.types import COA, ScoredCOA  # noqa: F401

__all__ = ["COA", "ScoredCOA"]
