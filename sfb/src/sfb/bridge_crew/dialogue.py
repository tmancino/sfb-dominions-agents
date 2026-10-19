"""Captain↔Coach per-turn consensus dialogue loop.

Per ADR-149 §"Captain-Coach consensus dialogue" — the central novel
mechanism of the bridge crew architecture. Loop runs until any of:

- Coach approves (consensus reached)
- max_rounds reached (configurable via HarnessConfig)
- Captain emits explicit_override
- deliberation_budget_ms exceeded

All exchanges logged to dialogue.jsonl via TraceLogger (paper Section 5
analysis substrate).
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sfb.bridge_crew.captain import CaptainDecision, HeuristicCaptain
from sfb.bridge_crew.coach import CoachAdvice, HeuristicCoach
from sfb.config import HarnessConfig
from sfb.constitution import ConstitutionalVerifier, ConstitutionReport
from sfb.strategist import MatchupContext
from sfb.trace import TraceLogger
from sfb.trace.records import BriefRecord, DialogueRound

if TYPE_CHECKING:
    from sfb.bridge_crew.specialist_briefing import SpecialistBriefing


@dataclass(frozen=True)
class DialogueOutcome:
    """Final state of a completed dialogue."""
    final_brief: BriefRecord
    rounds_completed: int
    consensus_reached: bool
    explicit_override_used: bool
    budget_exhausted: bool
    constitution_report: ConstitutionReport | None
    elapsed_ms: float


class CaptainCoachDialogue:
    """Run the per-turn consensus loop between Captain and Coach.

    Args:
        captain: HeuristicCaptain (or future LLM Captain implementing same API).
        coach: HeuristicCoach (or future LLM Coach implementing same API).
        verifier: optional Constitutional Verifier. If provided, every
            Captain plan is checked for legality; rejections are fed
            back as forced amendments.
        config: HarnessConfig controlling max_rounds, deliberation budget.
        trace_logger: optional TraceLogger; if provided, every DialogueRound
            is written to dialogue.jsonl.
    """

    def __init__(
        self,
        *,
        captain: HeuristicCaptain,
        coach: HeuristicCoach,
        verifier: ConstitutionalVerifier | None = None,
        config: HarnessConfig | None = None,
        trace_logger: TraceLogger | None = None,
    ):
        self.captain = captain
        self.coach = coach
        self.verifier = verifier
        self.config = config or HarnessConfig()
        self.trace_logger = trace_logger

    def run(
        self,
        context: MatchupContext,
        *,
        game_id: str | None = None,
        turn: int | None = None,
        conversation_id: str | None = None,
        specialist_briefing: "SpecialistBriefing | None" = None,
    ) -> DialogueOutcome:
        """Execute one Captain↔Coach dialogue session.

        Args:
            specialist_briefing: optional bundle of Tactical / Weapons /
                Engineer outputs. When present, the Captain seeds its
                initial brief with these specialist signals via
                `apply_specialist_briefing` — this is the path that
                turns specialist chatter into the brief the PPO
                conditions on.

        Returns:
            DialogueOutcome with the final committed brief.
        """
        conversation_id = conversation_id or f"captain_coach_{uuid.uuid4().hex[:8]}"
        max_rounds = self.config.captain_coach_max_rounds
        budget_ms = self.config.deliberation_budget_ms_production
        deadline = time.monotonic() + (budget_ms / 1000.0)

        # Round 0: Captain proposes initial brief — seeded with specialist
        # briefing when supplied.
        self.captain.reset_for_new_turn()
        current_brief = self.captain.propose_initial_brief(
            context, specialist_briefing=specialist_briefing,
        )
        constitution_report: ConstitutionReport | None = None

        seed_note = (
            "initial plan from strategist + specialist overlay"
            if specialist_briefing is not None and not specialist_briefing.is_empty
            else "initial plan from strategist"
        )
        self._log_round(
            conversation_id=conversation_id,
            round_number=0,
            speaker="captain",
            listener="coach",
            exchange_type="captain_propose_plan",
            content=self._brief_summary(current_brief),
            reasoning_text=seed_note,
            game_id=game_id,
            turn=turn,
        )

        # Constitutional check on initial proposal
        if self.verifier is not None:
            constitution_report = self.verifier.verify(current_brief, context)
            if not constitution_report.is_legal:
                # Treat as forced amendment — re-propose with conservative fallback
                current_brief = self.captain._conservative_replan(current_brief, context)
                self._log_round(
                    conversation_id=conversation_id,
                    round_number=0,
                    speaker="captain",
                    listener="captain",
                    exchange_type="captain_counter_propose",
                    content={
                        "rejection": constitution_report.first_rejection_message(),
                        "fallback": self._brief_summary(current_brief),
                    },
                    reasoning_text="constitutional rejection forced fallback",
                    game_id=game_id,
                    turn=turn,
                )

        consensus = False
        override_used = False
        budget_exhausted = False
        rounds = 0
        started = time.monotonic()

        for round_idx in range(1, max_rounds + 1):
            if time.monotonic() >= deadline:
                budget_exhausted = True
                break

            # Coach critiques
            advice = self.coach.critique(current_brief, context)
            self._log_round(
                conversation_id=conversation_id,
                round_number=round_idx,
                speaker="coach",
                listener="captain",
                exchange_type=self._coach_exchange_type(advice),
                content={
                    "verdict": advice.verdict,
                    "confidence": advice.confidence,
                    "objections": list(advice.objections),
                    "suggested_amendments": list(advice.suggested_amendments),
                },
                reasoning_text=advice.reasoning,
                game_id=game_id,
                turn=turn,
            )

            if advice.verdict == "approve":
                consensus = True
                rounds = round_idx
                break

            # Captain responds
            decision = self.captain.respond_to_critique(current_brief, advice, context)
            self._log_round(
                conversation_id=conversation_id,
                round_number=round_idx,
                speaker="captain",
                listener="coach",
                exchange_type=self._captain_exchange_type(decision),
                content={
                    "response": decision.response,
                    "brief": self._brief_summary(decision.revised_brief),
                },
                reasoning_text=decision.reasoning,
                game_id=game_id,
                turn=turn,
            )

            current_brief = decision.revised_brief

            # Re-verify after revisions (Constitutional Verifier is hard
            # filter; cannot be overridden by Captain)
            if self.verifier is not None and decision.revised_brief is not None:
                constitution_report = self.verifier.verify(current_brief, context)
                if not constitution_report.is_legal:
                    # Force another round with fallback
                    current_brief = self.captain._conservative_replan(current_brief, context)

            if decision.response == "explicit_override":
                override_used = True
                rounds = round_idx
                break

            if decision.response == "accept":
                # Captain accepted; loop continues to next Coach critique to
                # confirm consensus on the revised brief.
                continue

            rounds = round_idx

        elapsed_ms = (time.monotonic() - started) * 1000.0

        return DialogueOutcome(
            final_brief=current_brief,
            rounds_completed=rounds if rounds else max_rounds,
            consensus_reached=consensus,
            explicit_override_used=override_used,
            budget_exhausted=budget_exhausted,
            constitution_report=constitution_report,
            elapsed_ms=elapsed_ms,
        )

    # ----- internals ----------------------------------------------------

    def _brief_summary(self, brief: BriefRecord) -> dict:
        return {
            "brief_id": brief.brief_id,
            "matchup_id": brief.matchup_id,
            "target_range": brief.recommended_target_range,
            "target_shield": brief.recommended_target_shield,
            "weapons_engagement": brief.weapons_engagement,
            "fire_impulse": brief.recommended_fire_impulse,
            "opponent_doctrine": brief.opponent_doctrine,
        }

    def _coach_exchange_type(self, advice: CoachAdvice) -> str:
        return {
            "approve": "coach_approve",
            "amend": "coach_amend",
            "reject": "coach_reject",
        }[advice.verdict]

    def _captain_exchange_type(self, decision: CaptainDecision) -> str:
        return {
            "accept": "captain_accept",
            "defend": "captain_defend",
            "counter_propose": "captain_counter_propose",
            "explicit_override": "captain_explicit_override",
        }[decision.response]

    def _log_round(
        self,
        *,
        conversation_id: str,
        round_number: int,
        speaker: str,
        listener: str | None,
        exchange_type: str,
        content: dict,
        reasoning_text: str | None,
        game_id: str | None,
        turn: int | None,
    ) -> None:
        if self.trace_logger is None:
            return
        try:
            self.trace_logger.log_dialogue(DialogueRound(
                conversation_id=conversation_id,
                round_number=round_number,
                speaker=speaker,  # type: ignore[arg-type]
                listener=listener,  # type: ignore[arg-type]
                exchange_type=exchange_type,  # type: ignore[arg-type]
                content=content,
                reasoning_text=reasoning_text,
                game_id=game_id,
                turn=turn,
            ))
        except Exception:  # noqa: BLE001
            # Trace logging must never break the dialogue loop
            pass
