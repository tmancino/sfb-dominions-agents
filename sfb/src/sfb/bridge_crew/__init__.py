"""sfb.bridge_crew — Captain ↔ Coach ↔ Specialist agent orchestration.

The bridge crew is the in-game decision-making hierarchy specified in
ADR-149. This module ships the Phase 1 MVP wiring:

- HeuristicCaptain wraps the strategist + responds to Coach critiques
- HeuristicCoach emits structured advice over Captain plans
- CaptainCoachDialogue runs the per-turn consensus loop
- Specialist agents (Tactical Officer first; Weapons Officer + Engineer
  to follow) emit role-specific predictions that enrich the Captain's
  initial brief and the Coach's evaluation.

The Captain, Coach, and specialist interfaces are stable — the Phase 3+
LLM implementations drop into the same orchestrator.
"""
from sfb.bridge_crew.captain import CaptainDecision, CaptainResponse, HeuristicCaptain
from sfb.bridge_crew.coach import CoachAdvice, CoachVerdict, HeuristicCoach
from sfb.bridge_crew.dialogue import CaptainCoachDialogue, DialogueOutcome
from sfb.bridge_crew.engineer import (
    EnergyAllocation,
    HeuristicEngineer,
    LLMEngineer,
    build_default_engineer_tools,
)
from sfb.bridge_crew.learned_engineer import (
    LearnedEngineer,
    PostureAllocation,
    load_eaf_head,
    posture_to_allocation,
)
from sfb.bridge_crew.tactical_officer import (
    HeuristicTacticalOfficer,
    LLMTacticalOfficer,
    OpponentDoctrine,
    OpponentPrediction,
    build_default_tactical_officer_tools,
)
from sfb.bridge_crew.weapons_officer import (
    EngagementType,
    FireCommitmentSummary,
    HeuristicWeaponsOfficer,
    LLMWeaponsOfficer,
    WeaponsRecommendation,
    build_default_weapons_officer_tools,
)

__all__ = [
    "CaptainCoachDialogue",
    "CaptainDecision",
    "CaptainResponse",
    "CoachAdvice",
    "CoachVerdict",
    "DialogueOutcome",
    "EnergyAllocation",
    "EngagementType",
    "FireCommitmentSummary",
    "HeuristicCaptain",
    "HeuristicCoach",
    "HeuristicEngineer",
    "HeuristicTacticalOfficer",
    "HeuristicWeaponsOfficer",
    "LearnedEngineer",
    "LLMEngineer",
    "LLMTacticalOfficer",
    "LLMWeaponsOfficer",
    "OpponentDoctrine",
    "OpponentPrediction",
    "PostureAllocation",
    "WeaponsRecommendation",
    "build_default_engineer_tools",
    "build_default_tactical_officer_tools",
    "build_default_weapons_officer_tools",
    "load_eaf_head",
    "posture_to_allocation",
]
