"""Captain — wraps a strategist and responds to Coach critiques.

Per ADR-149 §"Captain-Coach consensus dialogue". The Captain proposes
plans (via underlying strategist) and responds to Coach critiques with
ACCEPT / DEFEND / COUNTER-PROPOSE / EXPLICIT_OVERRIDE.

This is the Phase 1 MVP heuristic Captain — wraps HeuristicStrategist and
applies simple rules for responding to critiques. The LLM Captain (Gemma 4
Captain LoRA) replaces this later. Both implement the same response API.

The Captain optionally accepts a SpecialistBriefing on `propose_initial_brief`
— this is the load-bearing path that turns Tactical / Weapons / Engineer
output into the brief the PPO eventually conditions on.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Literal

from sfb.bridge_crew.coach import CoachAdvice
from sfb.strategist import HeuristicStrategist, MatchupContext
from sfb.trace.records import BriefRecord

CaptainResponse = Literal["accept", "defend", "counter_propose", "explicit_override"]


@dataclass(frozen=True)
class CaptainDecision:
    """One Captain response within the dialogue loop."""
    response: CaptainResponse
    revised_brief: BriefRecord
    reasoning: str
    invoked_override: bool = False


class HeuristicCaptain:
    """Rules-based Captain for the v22 MVP. LLM Captain replaces this later."""

    def __init__(
        self,
        *,
        strategist: HeuristicStrategist | None = None,
        max_overrides_per_turn: int = 1,
    ):
        self.strategist = strategist or HeuristicStrategist(
            author="heuristic-captain-v1.0",
        )
        self.max_overrides_per_turn = max_overrides_per_turn
        self._overrides_used_this_turn = 0

    def reset_for_new_turn(self) -> None:
        self._overrides_used_this_turn = 0

    def propose_initial_brief(
        self,
        context: MatchupContext,
        *,
        specialist_briefing: Any | None = None,
    ) -> BriefRecord:
        """Build the Captain's initial brief.

        When `specialist_briefing` is supplied (a `SpecialistBriefing`),
        the strategist's baseline is overlaid with the specialist
        outputs via `apply_specialist_briefing`. This is the conduit
        that turns specialist agent output into the brief the Coach
        critiques and the PPO ultimately conditions on. Without it the
        specialists would be decorative — running, producing JSON,
        ignored.
        """
        baseline = self.strategist.propose_brief(context)
        if specialist_briefing is None:
            return baseline
        # Late import to avoid module-level cycle with engineer / weapons.
        from sfb.bridge_crew.specialist_briefing import apply_specialist_briefing
        return apply_specialist_briefing(baseline, specialist_briefing)

    def respond_to_critique(
        self,
        brief: BriefRecord,
        advice: CoachAdvice,
        context: MatchupContext,
    ) -> CaptainDecision:
        """Decide how to respond to Coach advice.

        Decision policy (heuristic):
        - approve: trivial accept (this is consensus)
        - amend + Captain agrees: produce revised brief via amendments
        - amend + Captain disagrees on key fields: defend with reasoning
        - reject: ACCEPT and re-propose with conservative defaults
        """
        if advice.verdict == "approve":
            return CaptainDecision(
                response="accept",
                revised_brief=brief,
                reasoning="Coach approved; no changes needed",
            )

        # Rule of thumb: if Coach raises < 3 objections and they're all
        # range/weapons related, accept the amendments. Otherwise consider
        # whether to override.
        if advice.verdict == "amend":
            if self._captain_agrees(brief, advice, context):
                revised = self._apply_amendments(brief, advice)
                return CaptainDecision(
                    response="accept",
                    revised_brief=revised,
                    reasoning=(
                        f"accepting {len(advice.suggested_amendments)} "
                        "amendments from Coach"
                    ),
                )
            # Disagree but stay in dialogue — defend the original
            return CaptainDecision(
                response="defend",
                revised_brief=brief,
                reasoning=(
                    "tactical situation warrants the original plan despite "
                    "Coach concerns"
                ),
            )

        # advice.verdict == "reject"
        if (self._overrides_used_this_turn < self.max_overrides_per_turn
                and self._tactical_situation_urgent(brief, context)):
            self._overrides_used_this_turn += 1
            return CaptainDecision(
                response="explicit_override",
                revised_brief=brief,
                reasoning="immediate tactical reality requires this plan over Coach veto",
                invoked_override=True,
            )

        revised = self._conservative_replan(brief, context)
        return CaptainDecision(
            response="counter_propose",
            revised_brief=revised,
            reasoning="Coach rejected; conservative re-propose",
        )

    # ----- internals -----------------------------------------------------

    def _captain_agrees(
        self,
        brief: BriefRecord,
        advice: CoachAdvice,
        context: MatchupContext,
    ) -> bool:
        """Heuristic: agree to amendments unless they conflict with a
        damage-state-required posture."""
        if context.own_damage_pct > 0.5:
            # If we're already in retreat doctrine, defer to Coach
            return True
        # Default: accept amendments
        return True

    def _apply_amendments(
        self,
        brief: BriefRecord,
        advice: CoachAdvice,
    ) -> BriefRecord:
        """Produce a revised brief incorporating Coach's suggested amendments."""
        patch: dict[str, object] = {}
        for amendment in advice.suggested_amendments:
            field = amendment.get("field")
            new_value = amendment.get("suggested_value")
            if field and new_value is not None:
                patch[field] = new_value

        if not patch:
            return brief
        data = brief.model_dump()
        data.update(patch)
        data["brief_id"] = str(uuid.uuid4())  # new brief = new id
        data["parent_brief_id"] = brief.brief_id
        return BriefRecord(**data)

    def _conservative_replan(
        self,
        brief: BriefRecord,
        context: MatchupContext,
    ) -> BriefRecord:
        """Produce a conservative fallback brief: pull range out, defensive."""
        data = brief.model_dump()
        data["brief_id"] = str(uuid.uuid4())
        data["parent_brief_id"] = brief.brief_id
        data["recommended_target_range"] = max(brief.recommended_target_range + 4.0, 14.0)
        data["weapons_engagement"] = "defensive_only"
        return BriefRecord(**data)

    def _tactical_situation_urgent(
        self,
        brief: BriefRecord,
        context: MatchupContext,
    ) -> bool:
        """Captain may override when situation forces commitment.

        Example: opponent already at 50%+ damage → press the advantage even
        if Coach worries about own safety.
        """
        if context.opponent_damage_pct >= 0.5:
            return True
        return False
