"""Heuristic Coach — strategic-level critique of Captain plans.

Per ADR-149 §"Captain-Coach consensus dialogue". The Coach receives a
plan from the Captain and emits APPROVE / AMEND / REJECT with reasoning.
Authority is advisory — Captain may override.

This is the PHASE 1 MVP heuristic Coach. The LLM-based Coach (strategist
LoRA in Coach mode, ADR-150) replaces this later. Both implement the same
CoachAdvice interface so the dialogue orchestrator is agnostic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from sfb.strategist import MatchupContext
from sfb.trace.records import BriefRecord

CoachVerdict = Literal["approve", "amend", "reject"]


@dataclass(frozen=True)
class CoachAdvice:
    """One critique round from the Coach."""
    verdict: CoachVerdict
    confidence: float  # 0-1
    reasoning: str
    objections: tuple[str, ...] = ()
    suggested_amendments: tuple[dict, ...] = ()
    """Each amendment: {field, current_value, suggested_value, rationale}."""


class HeuristicCoach:
    """Rules-based Coach for the v22 MVP. LLM Coach replaces this in Phase 3+."""

    def __init__(
        self,
        *,
        approve_confidence_threshold: float = 0.5,
        prefer_range_band: tuple[float, float] = (6.0, 16.0),
    ):
        self.approve_threshold = approve_confidence_threshold
        self.prefer_range_band = prefer_range_band

    def critique(self, brief: BriefRecord, context: MatchupContext) -> CoachAdvice:
        """Evaluate a brief and emit advice."""
        objections: list[str] = []
        amendments: list[dict] = []
        confidence = 0.6

        # Range-band sanity
        lo, hi = self.prefer_range_band
        if brief.recommended_target_range < lo:
            objections.append(
                f"target_range {brief.recommended_target_range:.0f} below "
                f"sound engagement band [{lo:.0f}, {hi:.0f}]"
            )
            amendments.append({
                "field": "recommended_target_range",
                "current_value": brief.recommended_target_range,
                "suggested_value": lo,
                "rationale": "stay in arc-of-effective-weapons band",
            })
            confidence -= 0.15
        elif brief.recommended_target_range > hi:
            objections.append(
                f"target_range {brief.recommended_target_range:.0f} above "
                f"sound engagement band [{lo:.0f}, {hi:.0f}]"
            )
            amendments.append({
                "field": "recommended_target_range",
                "current_value": brief.recommended_target_range,
                "suggested_value": hi,
                "rationale": "stay close enough to make weapons land",
            })
            confidence -= 0.10

        # Confidence floor
        if brief.predicted_actions_confidence < 0.4:
            objections.append(
                f"prediction confidence {brief.predicted_actions_confidence:.2f}"
                " is too low — consider more conservative plan"
            )
            confidence -= 0.10

        # Empty doctrine citations on non-fallback plan = suspicious
        if brief.opponent_doctrine != "unknown" and not brief.doctrine_citations:
            objections.append(
                "plan claims known doctrine but provides no corpus citations"
            )
            confidence -= 0.05

        # Damage-state coherence: if own ship damaged, prefer defensive
        if (context.own_damage_pct > 0.5
                and brief.weapons_engagement not in ("defensive_only", "hold_fire")):
            objections.append(
                f"own damage at {context.own_damage_pct:.0%}; engagement "
                f"{brief.weapons_engagement!r} risks finishing trade unfavorably"
            )
            amendments.append({
                "field": "weapons_engagement",
                "current_value": brief.weapons_engagement,
                "suggested_value": "defensive_only",
                "rationale": "own-damage retreat doctrine",
            })
            confidence -= 0.20

        # Mismatched fire impulse: photon overload requires close range
        if (brief.weapons_engagement == "photon_overload"
                and brief.recommended_target_range > 8.0):
            objections.append(
                "photon_overload requires range ≤ 8; "
                f"plan asks range {brief.recommended_target_range:.0f}"
            )
            amendments.append({
                "field": "recommended_target_range",
                "current_value": brief.recommended_target_range,
                "suggested_value": 8.0,
                "rationale": "overload geometry constraint",
            })
            confidence -= 0.15

        # No abort conditions on a complex scenario
        if (context.scenario_type != "kill"
                and not brief.abort_conditions):
            objections.append(
                f"scenario={context.scenario_type!r} requires explicit abort_conditions"
            )
            confidence -= 0.05

        # Verdict resolution
        if not objections:
            return CoachAdvice(
                verdict="approve",
                confidence=min(0.9, max(confidence, self.approve_threshold)),
                reasoning="plan is doctrinally sound and matches available "
                          "evidence about the opponent",
            )

        if len(amendments) > 1 or confidence < 0.3:
            return CoachAdvice(
                verdict="reject",
                confidence=max(0.3, confidence),
                reasoning=(
                    f"plan has {len(objections)} concerns that compound; "
                    "reframe before committing"
                ),
                objections=tuple(objections),
                suggested_amendments=tuple(amendments),
            )

        return CoachAdvice(
            verdict="amend",
            confidence=max(0.4, confidence),
            reasoning=f"plan has {len(objections)} addressable concerns",
            objections=tuple(objections),
            suggested_amendments=tuple(amendments),
        )
