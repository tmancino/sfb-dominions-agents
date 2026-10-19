"""Specialist briefing — bundles Tactical / Weapons / Engineer outputs.

The point of running specialist agents BEFORE the Captain↔Coach dialogue
is that their outputs must shape the brief the dialogue commits to —
and that brief is what feeds the PPO observation via the brief vector
encoder. Without this overlay step, specialists would be decorative
("just talking"): they'd run, produce JSON, and the Captain would
ignore them.

`SpecialistBriefing` carries the three specialist outputs as an optional
bundle. `apply_specialist_briefing(baseline_brief, briefing)` returns a
new BriefRecord where the specialist signals have been overlaid onto
the strategist's baseline:

  Tactical Officer  → opponent_doctrine, predicted_actions,
                      predicted_actions_confidence, recommended_target_range
                      (when no other signal pins the range tighter)
  Weapons Officer   → recommended_target_shield, weapons_engagement,
                      recommended_fire_impulse
  Engineer          → captured on abort_conditions for downstream
                      consumers (recommended_speed, weapons_armed)
                      until a dedicated brief slot is added

Designed to be a pure function (no side effects, frozen inputs) so the
Captain can call it without coupling to the orchestrator.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sfb.bridge_crew.engineer import EnergyAllocation
from sfb.bridge_crew.tactical_officer import OpponentPrediction
from sfb.bridge_crew.weapons_officer import WeaponsRecommendation
from sfb.trace.records import BriefRecord


@dataclass(frozen=True)
class SpecialistBriefing:
    """Optional bundle of specialist outputs to thread through the dialogue.

    Any field may be None — when a specialist hasn't run, its signals
    simply aren't merged into the brief.
    """
    tactical: OpponentPrediction | None = None
    weapons: WeaponsRecommendation | None = None
    engineer: EnergyAllocation | None = None

    @property
    def is_empty(self) -> bool:
        return self.tactical is None and self.weapons is None and self.engineer is None


def apply_specialist_briefing(
    baseline_brief: BriefRecord,
    briefing: SpecialistBriefing | None,
) -> BriefRecord:
    """Overlay specialist outputs onto a baseline brief.

    Returns a NEW BriefRecord (pydantic model_copy). The baseline brief
    is unchanged. When `briefing` is None or empty, returns the baseline
    untouched.

    Merge order (later overrides earlier):
      1. Tactical Officer: opponent_doctrine + predicted_actions +
         confidence; range only if specialist confidence is meaningful
         (>= 0.5) so weak predictions don't drift the strategist's plan.
      2. Weapons Officer: target shield + engagement + fire impulse —
         these are the authoritative fire-plan signals (the Weapons
         Officer literally ran Mizia DP for them).
      3. Engineer: tucked onto abort_conditions as a structured payload
         under key "energy_constraint" so it flows through trace +
         downstream consumers but doesn't clobber existing brief fields.
    """
    if briefing is None or briefing.is_empty:
        return baseline_brief

    updates: dict[str, Any] = {}

    if briefing.tactical is not None:
        t = briefing.tactical
        # Opponent prediction
        if t.opponent_doctrine != "unknown":
            updates["opponent_doctrine"] = t.opponent_doctrine
        if t.predicted_actions:
            updates["predicted_actions"] = list(t.predicted_actions)
            updates["predicted_actions_confidence"] = t.confidence
        # Range — only override if specialist is confident enough to be
        # taken seriously. Low-confidence predictions stay advisory.
        if t.confidence >= 0.5:
            updates["recommended_target_range"] = t.expected_engagement_range

    if briefing.weapons is not None:
        w = briefing.weapons
        # The Weapons Officer is authoritative for fire-plan fields.
        updates["recommended_target_shield"] = w.target_shield
        updates["weapons_engagement"] = w.weapons_engagement
        updates["recommended_fire_impulse"] = w.recommended_fire_impulse

    if briefing.engineer is not None:
        e = briefing.engineer
        # No native brief slot for power allocation — encode as a
        # structured constraint that downstream consumers can read.
        existing_aborts = list(baseline_brief.abort_conditions)
        existing_aborts.append({
            "kind": "energy_constraint",
            "available_power": e.available_power,
            "allocate_movement": e.allocate_movement,
            "allocate_weapons_arming": e.allocate_weapons_arming,
            "allocate_shield_reinforcement": e.allocate_shield_reinforcement,
            "allocate_battery_charge": e.allocate_battery_charge,
            "allocate_reserve": e.allocate_reserve,
            "recommended_speed": e.recommended_speed,
            "weapons_armed_this_turn": list(e.weapons_armed_this_turn),
        })
        updates["abort_conditions"] = existing_aborts

    if not updates:
        return baseline_brief
    return baseline_brief.model_copy(update=updates)
