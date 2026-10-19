"""LLMCaptain — Gemma 4 26B-backed Captain (Phase 2 prototype).

Implements the same public API as HeuristicCaptain (propose_initial_brief,
respond_to_critique, reset_for_new_turn) so it drops into the existing
CaptainCoachDialogue without changes. Uses LMStudioClient under the hood
to reach a locally-hosted Gemma 4 26B (or Qwen 3.6 35B) via LM Studio.

This is the Phase 2 prototype — base model, no Captain LoRA yet. Once the
Captain LoRA is trained (#44), swap the LM Studio model id.

RAG / Constitutional Verifier
-----------------------------
The Captain optionally accepts a `retriever` (anything exposing
``search_rules(query, top_k)`` + ``format_for_prompt(results)``, i.e.
``sfb.rag.Retriever`` or a fake). When wired, it retrieves SFB rulebook
chunks relevant to the current matchup/plan and injects them into the
initial prompt, grounding the Captain's reasoning and surfacing the
retrieved section codes as ``rulebook_citations`` on the brief. Default
``retriever=None`` → closed-book (no behaviour change, no
sentence-transformers dependency). Use ``build_captain_retriever()`` to
construct one lazily from a built index.
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any

from sfb.bridge_crew.captain import CaptainDecision
from sfb.bridge_crew.coach import CoachAdvice
from sfb.llm_client import LMStudioClient
from sfb.strategist import HeuristicStrategist, MatchupContext
from sfb.trace.records import BriefRecord

logger = logging.getLogger(__name__)

# Canonical built RAG index (gitignored). Override per
# deployment. Used only when build_captain_retriever() is called explicitly.
DEFAULT_RAG_INDEX_PATH = "game-data/rag/sfb_index.db"


def build_captain_retriever(
    store_path: Path | str = DEFAULT_RAG_INDEX_PATH,
) -> Any | None:
    """Lazily build an sfb.rag.Retriever from a built index.

    Returns None (closed-book) if sentence-transformers/numpy aren't
    installed or the index file is missing — so callers can do
    ``LLMCaptain(retriever=build_captain_retriever())`` unconditionally and
    degrade gracefully. Never raises and never imports sfb.rag at module
    import time.
    """
    try:
        from sfb.rag import Embedder, Retriever, VectorStore
    except ImportError as e:
        logger.debug("RAG retriever unavailable (deps missing): %s", e)
        return None
    try:
        embedder = Embedder()
        store = VectorStore(store_path, dim=embedder.dim, create_if_missing=False)
        return Retriever(store=store, embedder=embedder)
    except Exception as e:  # noqa: BLE001  (incl. FileNotFoundError on missing index)
        logger.warning(
            "RAG retriever could not load index at %s (%s); Captain runs closed-book",
            store_path, e,
        )
        return None


_DEFAULT_SYSTEM_PROMPT = """You are the Captain of a starship in Star Fleet Battles, the tactical
spaceship-combat tabletop wargame. You command the ship listed below
against the named opponent, applying SFB doctrine.

Given the matchup state, propose a tactical plan as compact JSON ONLY,
no commentary, with these fields:
  target_range: float in [1, 30] hexes — the engagement range you aim for
  target_shield: integer in [1, 6] — which enemy shield to attack
  weapons_engagement: one of "phaser_alpha", "photon_overload",
    "disruptor_volley", "drone_swarm", "defensive_only", "hold_fire"
  fire_impulse: integer in [0, 31] — the impulse to commit weapons

Doctrine cheat-sheet:
- Federation: photon range 1-8, phaser-1 range 0-25 with sharp falloff,
  prefers range 8 for photon shots.
- Klingon: disruptor range 0-22 with overload at range 0-8, prefers
  closing.
- Romulan: cloak + plasma — large damage at close range but vulnerable
  while uncloaking.
- Gorn: heavy plasma at close range, slow but durable.
- Stay at engagement range ±2 hexes; commit fire on the impulse when
  enemy is in arc and weapons are charged.
"""


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _extract_json(text: str) -> dict[str, Any]:
    """Pull the JSON object out of an LLM response that may be fenced."""
    match = _JSON_FENCE_RE.search(text)
    candidate = match.group(1) if match else text
    # Find first { and last }
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"no JSON object in response: {text[:200]!r}")
    return json.loads(candidate[start : end + 1])


class LLMCaptain:
    """LLM-backed Captain. Same interface as HeuristicCaptain.

    Default endpoint: LM Studio direct (localhost:1234), NOT Pythia
    router (:4000). The Captain runs once per game (or per turn at
    most), so the Pythia routing layer would add overhead without
    its routing benefit. Pythia stays available via explicit
    `client=LMStudioClient(LMStudioConfig(base_url="..."))`.
    """

    def __init__(
        self,
        *,
        client: LMStudioClient | None = None,
        system_prompt: str = _DEFAULT_SYSTEM_PROMPT,
        temperature: float = 0.3,
        max_tokens: int = 200,
        fallback_strategist: HeuristicStrategist | None = None,
        max_overrides_per_turn: int = 1,
        retriever: Any | None = None,
        rag_top_k: int = 4,
    ):
        self.client = client or LMStudioClient()
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.fallback = fallback_strategist or HeuristicStrategist(
            author="llm-captain-fallback-v1.0",
        )
        self.max_overrides_per_turn = max_overrides_per_turn
        self._overrides_used_this_turn = 0
        # RAG: a retriever exposing `.search_rules(query, top_k)` and
        # `.format_for_prompt(results)` (sfb.rag.Retriever, or any duck-typed
        # equivalent / fake). Default None → closed-book fallback, so the
        # Captain never hard-requires sentence-transformers or a built index.
        self.retriever = retriever
        self.rag_top_k = rag_top_k

    def reset_for_new_turn(self) -> None:
        self._overrides_used_this_turn = 0

    # ----- main API ----------------------------------------------------

    def propose_initial_brief(
        self,
        context: MatchupContext,
        *,
        specialist_briefing: Any | None = None,
    ) -> BriefRecord:
        """Ask the LLM for an initial brief; overlay specialist signals; fall back on failure.

        When `specialist_briefing` is supplied, the specialist outputs
        (Tactical / Weapons / Engineer) are passed to the LLM in the
        user prompt as authoritative context AND overlaid onto the LLM's
        response via `apply_specialist_briefing` so the Weapons Officer's
        fire fields (target_shield, engagement, fire_impulse) and the
        Engineer's energy_constraint are preserved even if the LLM
        wanders away from them. This matches the heuristic Captain's
        behavior and keeps the briefing-council conduit live for the
        LLM execution path.
        """
        # Constitutional Verifier: ground the Captain's reasoning in real
        # retrieved rulebook text when a retriever is wired. Closed-book when
        # retriever is None (formatted="" → prompt unchanged, no citations).
        retrieved_text, retrieved_codes = self._retrieve_rules(
            context, specialist_briefing=specialist_briefing,
        )
        user_prompt = self._render_initial_prompt(
            context,
            specialist_briefing=specialist_briefing,
            retrieved_rules=retrieved_text,
        )
        try:
            response = self.client.chat(
                system=self.system_prompt,
                user=user_prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            brief = self._build_brief_from_response(
                response.content, context,
                author=f"llm-captain[{self.client.config.model}]",
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("LLMCaptain LLM call failed (%s); falling back to heuristic", e)
            brief = self.fallback.propose_brief(context)
            brief = brief.model_copy(update={
                "author": f"llm-captain-fallback[error: {type(e).__name__}]",
            })
        # Surface the retrieved rule section codes as rulebook_citations so
        # the grounding is recorded on the brief (and flows to trace) even if
        # the LLM didn't echo them back in its JSON.
        if retrieved_codes:
            merged = list(dict.fromkeys(list(brief.rulebook_citations) + retrieved_codes))
            brief = brief.model_copy(update={"rulebook_citations": merged})
        if specialist_briefing is not None:
            from sfb.bridge_crew.specialist_briefing import apply_specialist_briefing
            brief = apply_specialist_briefing(brief, specialist_briefing)
        return brief

    # ----- RAG retrieval (Constitutional Verifier) ---------------------

    def _build_rag_query(
        self,
        context: MatchupContext,
        *,
        specialist_briefing: Any | None = None,
    ) -> str:
        """Compose a natural-language rules query from the current situation.

        Pulls in the matchup races, scenario, and (when present) the
        weapons engagement the specialists recommend — so retrieval surfaces
        the rules that govern the plan the Captain is about to commit to.
        """
        parts = [
            f"{context.own_race} vs {context.opponent_race}",
            f"{context.scenario_type} scenario",
        ]
        if specialist_briefing is not None and not specialist_briefing.is_empty:
            if specialist_briefing.weapons is not None:
                parts.append(
                    f"{specialist_briefing.weapons.weapons_engagement} firing rules"
                )
            if specialist_briefing.tactical is not None:
                parts.append(specialist_briefing.tactical.opponent_doctrine)
        return " ".join(p for p in parts if p)

    def _retrieve_rules(
        self,
        context: MatchupContext,
        *,
        specialist_briefing: Any | None = None,
    ) -> tuple[str, list[str]]:
        """Return (formatted_prompt_block, [section_codes]) for the situation.

        Returns ("", []) when no retriever is wired or retrieval fails —
        the no-RAG fallback so the Captain never breaks without an index.
        """
        if self.retriever is None:
            return "", []
        try:
            query = self._build_rag_query(
                context, specialist_briefing=specialist_briefing,
            )
            results = self.retriever.search_rules(query, top_k=self.rag_top_k)
            formatted = self.retriever.format_for_prompt(results)
            codes: list[str] = []
            for r in results:
                code = (getattr(r, "metadata", None) or {}).get("code")
                if code:
                    codes.append(str(code))
            return formatted or "", codes
        except Exception as e:  # noqa: BLE001
            logger.warning("LLMCaptain RAG retrieval failed (%s); proceeding closed-book", e)
            return "", []

    def respond_to_critique(
        self,
        brief: BriefRecord,
        advice: CoachAdvice,
        context: MatchupContext,
    ) -> CaptainDecision:
        """Generate a response to Coach critique via LLM, with fallback."""
        if advice.verdict == "approve":
            return CaptainDecision(
                response="accept",
                revised_brief=brief,
                reasoning="Coach approved; no changes needed",
            )

        user_prompt = self._render_critique_response_prompt(brief, advice, context)
        try:
            response = self.client.chat(
                system=self.system_prompt + (
                    "\n\nYou are now responding to a Coach critique. Output JSON ONLY"
                    " with: response (one of: accept, defend, counter_propose),"
                    " revised_plan (same plan fields as initial), reasoning (≤50 words)."
                ),
                user=user_prompt,
                temperature=self.temperature,
                max_tokens=300,
            )
            parsed = _extract_json(response.content)
            verdict = parsed.get("response", "accept")
            if verdict not in ("accept", "defend", "counter_propose"):
                verdict = "accept"
            revised = self._build_brief_from_response(
                json.dumps(parsed.get("revised_plan", {})),
                context,
                author=brief.author,
                parent_brief_id=brief.brief_id,
                fallback_brief=brief,
            )
            return CaptainDecision(
                response=verdict,  # type: ignore[arg-type]
                revised_brief=revised,
                reasoning=parsed.get("reasoning", ""),
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("LLMCaptain critique-response failed (%s); using fallback", e)
            return CaptainDecision(
                response="defend",
                revised_brief=brief,
                reasoning=f"LLM error fallback: {type(e).__name__}",
            )

    # ----- prompts ------------------------------------------------------

    def _render_initial_prompt(
        self,
        context: MatchupContext,
        *,
        specialist_briefing: Any | None = None,
        retrieved_rules: str = "",
    ) -> str:
        lines = [
            f"Matchup: {context.own_ship} vs {context.opponent_ship}",
            f"Own damage: {context.own_damage_pct:.0%}",
            f"Opponent damage: {context.opponent_damage_pct:.0%}",
            f"Own energy: {context.own_energy_pct:.0%}",
            f"Current turn: {context.current_turn}/{context.max_turns}",
            f"Scenario: {context.scenario_type}",
        ]
        if context.scenario_brief_text:
            lines.append(f"Scenario brief: {context.scenario_brief_text}")
        if context.initial_range is not None:
            lines.append(f"Initial range: {context.initial_range:.0f}")

        # Retrieved rulebook text (Constitutional Verifier grounding). Placed
        # before specialist signals so the LLM treats the rules as the
        # authoritative substrate its plan must comply with.
        if retrieved_rules:
            lines.append("")
            lines.append(
                "Relevant SFB rules (retrieved — ground your plan in these and "
                "cite the section codes in rulebook_citations):"
            )
            lines.append(retrieved_rules)

        # Append specialist briefing when present so the LLM sees its
        # specialists' recommendations as authoritative context. The
        # post-response overlay (apply_specialist_briefing) enforces the
        # Weapons Officer fire fields regardless of what the LLM emits.
        if specialist_briefing is not None and not specialist_briefing.is_empty:
            lines.append("")
            lines.append("Specialist briefing (authoritative):")
            if specialist_briefing.tactical is not None:
                t = specialist_briefing.tactical
                lines.append(
                    f"  Tactical Officer: opponent_doctrine={t.opponent_doctrine}, "
                    f"expected_range~{t.expected_engagement_range:.0f}, "
                    f"confidence={t.confidence:.2f}"
                )
                if t.predicted_actions:
                    lines.append(
                        f"    predicted opponent actions: {list(t.predicted_actions)}"
                    )
            if specialist_briefing.weapons is not None:
                w = specialist_briefing.weapons
                lines.append(
                    f"  Weapons Officer: engagement={w.weapons_engagement}, "
                    f"target_shield={w.target_shield}, "
                    f"fire_impulse={w.recommended_fire_impulse}, "
                    f"E[dmg]={w.expected_damage:.1f}"
                )
            if specialist_briefing.engineer is not None:
                e = specialist_briefing.engineer
                lines.append(
                    f"  Engineer: available_power={e.available_power}, "
                    f"speed={e.recommended_speed}, "
                    f"weapons_armed={list(e.weapons_armed_this_turn)}"
                )
        return "\n".join(lines)

    def _render_critique_response_prompt(
        self,
        brief: BriefRecord,
        advice: CoachAdvice,
        context: MatchupContext,
    ) -> str:
        objections_text = "\n".join(f"  - {o}" for o in advice.objections) or "  (none stated)"
        amendments_text = "\n".join(
            f"  - {a.get('field', '?')}: {a.get('current_value', '?')} → {a.get('suggested_value', '?')} ({a.get('rationale', '')})"
            for a in advice.suggested_amendments
        ) or "  (no specific amendments)"
        return f"""Current plan:
  target_range: {brief.recommended_target_range}
  target_shield: {brief.recommended_target_shield}
  weapons_engagement: {brief.weapons_engagement}
  fire_impulse: {brief.recommended_fire_impulse}

Coach verdict: {advice.verdict} (confidence {advice.confidence:.2f})
Coach reasoning: {advice.reasoning}
Coach objections:
{objections_text}
Coach suggested amendments:
{amendments_text}

Context: {self._render_initial_prompt(context)}

Respond with the JSON described above."""

    # ----- brief construction ------------------------------------------

    def _build_brief_from_response(
        self,
        response_text: str,
        context: MatchupContext,
        *,
        author: str,
        parent_brief_id: str | None = None,
        fallback_brief: BriefRecord | None = None,
    ) -> BriefRecord:
        """Parse LLM response into a valid BriefRecord. Falls back to a
        heuristic brief if parsing fails."""
        try:
            data = _extract_json(response_text)
        except ValueError as e:
            logger.warning("LLM response not parseable as JSON: %s", e)
            return fallback_brief or self.fallback.propose_brief(context)

        # Lenient field-name resolution — LLMs sometimes use alternate keys
        def _pick(*keys: str, default=None):
            for k in keys:
                if k in data:
                    return data[k]
            return default

        try:
            return BriefRecord(
                brief_id=str(uuid.uuid4()),
                parent_brief_id=parent_brief_id,
                author=author,
                matchup_id=f"{context.own_race}_vs_{context.opponent_race}",
                opponent_doctrine=str(_pick("opponent_doctrine", "doctrine", default="unknown")),
                predicted_actions=list(_pick("predicted_actions", default=[])),
                predicted_actions_confidence=float(_pick(
                    "predicted_actions_confidence", "confidence", default=0.5,
                )),
                recommended_target_range=float(_pick(
                    "target_range", "recommended_target_range", "range",
                )),
                recommended_target_shield=int(_pick(
                    "target_shield", "recommended_target_shield", "shield",
                )),
                weapons_engagement=str(_pick(
                    "weapons_engagement", "engagement", "weapon", "weapons",
                )),  # type: ignore[arg-type]
                recommended_fire_impulse=int(_pick(
                    "fire_impulse", "recommended_fire_impulse", "impulse",
                )),
                avoid_actions=list(_pick("avoid_actions", default=[])),
                abort_conditions=list(_pick("abort_conditions", default=[])),
                doctrine_citations=list(_pick("doctrine_citations", "citations", default=[])),
                rulebook_citations=list(_pick("rulebook_citations", default=[])),
                brief_vector_seed=0,
            )
        except (KeyError, TypeError, ValueError) as e:
            logger.warning("LLM brief missing required field (%s); using fallback", e)
            return fallback_brief or self.fallback.propose_brief(context)

    # ----- compatibility with HeuristicCaptain interface ---------------

    def _conservative_replan(
        self,
        brief: BriefRecord,
        context: MatchupContext,
    ) -> BriefRecord:
        """Conservative fallback brief — delegate to the heuristic fallback
        strategist. Called by CaptainCoachDialogue when Constitutional
        Verifier rejects a plan.

        This is the same logic HeuristicCaptain uses, replicated here so
        both Captain implementations share the same dialogue contract.
        """
        data = brief.model_dump()
        data["brief_id"] = str(uuid.uuid4())
        data["parent_brief_id"] = brief.brief_id
        data["recommended_target_range"] = max(
            brief.recommended_target_range + 4.0, 14.0,
        )
        data["weapons_engagement"] = "defensive_only"
        return BriefRecord(**data)
