"""LLMCoach — reasoning-model-backed Coach (Qwen 3.6 35B by default).

Per the user's architectural insight (2026-05-26): different model classes
for different cognitive roles. Captain needs FAST inference under
tournament time gates; Coach + Director benefit from explicit reasoning
traces.

LLMCoach uses a reasoning model (Qwen 3.6 35B) by default. The reasoning
trace is captured separately (raw response's reasoning_content field, when
present) — that trace IS paper Section 5 substrate.

Same CoachAdvice interface as HeuristicCoach so the dialogue orchestrator
is agnostic.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from sfb.bridge_crew.coach import CoachAdvice
from sfb.llm_client import LMStudioClient, LMStudioConfig
from sfb.strategist import MatchupContext
from sfb.trace.records import BriefRecord

logger = logging.getLogger(__name__)


_DEFAULT_COACH_SYSTEM = """You are the Coach — the strategic advisor to the Captain
of a starship in Star Fleet Battles. The Captain has just proposed a
tactical plan. Your job is to CRITIQUE the plan as a senior officer
would: identify weaknesses, suggest amendments, or approve.

Output ONLY a JSON object with these fields:
  verdict: one of "approve", "amend", "reject"
  confidence: float in [0, 1] — your confidence in the verdict
  reasoning: ≤ 50 words explaining your verdict
  objections: list of short strings — specific issues with the plan
  suggested_amendments: list of objects each like
    {"field": "target_range" | "target_shield" | "weapons_engagement"
            | "fire_impulse",
     "current_value": <current>,
     "suggested_value": <new>,
     "rationale": "<≤ 20 words>"}

Doctrine reminders:
- Photon overload requires range ≤ 8 (geometry constraint, hard rule).
- Federation prefers range 8 vs disruptor races; range 14+ vs plasma.
- Stay in engagement band; don't kamikaze; preserve abort plan.
- The Captain has final authority — your role is to flag risks, not command.
"""

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _extract_json(text: str) -> dict[str, Any]:
    match = _JSON_FENCE_RE.search(text)
    candidate = match.group(1) if match else text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"no JSON object in response: {text[:200]!r}")
    return json.loads(candidate[start : end + 1])


class LLMCoach:
    """Reasoning-LLM-backed Coach. Default model: Qwen 3.6 35B.

    The reasoning_content field of the response (when present, e.g. with
    Qwen3 thinking) is captured but not exposed via CoachAdvice — instead
    it's accessible via .last_reasoning_trace for paper-grade analysis.
    """

    def __init__(
        self,
        *,
        client: LMStudioClient | None = None,
        system_prompt: str = _DEFAULT_COACH_SYSTEM,
        temperature: float = 0.4,
        max_tokens: int = 3000,
        fallback_band: tuple[float, float] = (6.0, 16.0),
    ):
        if client is None:
            client = LMStudioClient(LMStudioConfig(
                model="qwen/qwen3.6-35b-a3b",
                timeout_seconds=180.0,
            ))
        self.client = client
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.fallback_band = fallback_band
        self.last_reasoning_trace: str | None = None

    def critique(self, brief: BriefRecord, context: MatchupContext) -> CoachAdvice:
        """Send (brief, context) to the LLM and parse a CoachAdvice."""
        user_prompt = self._render_prompt(brief, context)
        try:
            response = self.client.chat(
                system=self.system_prompt,
                user=user_prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("LLMCoach LLM call failed (%s); falling back to amend", e)
            return self._fallback_advice(brief, reason=f"LLM error: {type(e).__name__}")

        # Capture reasoning trace if present (Qwen3 reasoning models)
        try:
            choice = response.raw.get("choices", [{}])[0]
            self.last_reasoning_trace = (
                choice.get("message", {}).get("reasoning_content")
            )
        except Exception:  # noqa: BLE001
            self.last_reasoning_trace = None

        try:
            data = _extract_json(response.content)
        except (ValueError, json.JSONDecodeError) as e:
            logger.warning("LLMCoach response not parseable (%s); falling back", e)
            return self._fallback_advice(brief, reason="unparseable LLM response")

        verdict_str = str(data.get("verdict", "amend")).lower()
        if verdict_str not in ("approve", "amend", "reject"):
            verdict_str = "amend"

        return CoachAdvice(
            verdict=verdict_str,  # type: ignore[arg-type]
            confidence=float(data.get("confidence", 0.5)),
            reasoning=str(data.get("reasoning", "")),
            objections=tuple(data.get("objections", [])),
            suggested_amendments=tuple(
                a for a in data.get("suggested_amendments", [])
                if isinstance(a, dict)
            ),
        )

    # ----- internals ----------------------------------------------------

    def _render_prompt(self, brief: BriefRecord, context: MatchupContext) -> str:
        return f"""Matchup: {context.own_ship} vs {context.opponent_ship}
Own damage: {context.own_damage_pct:.0%}
Opponent damage: {context.opponent_damage_pct:.0%}
Scenario: {context.scenario_type}

Captain proposes:
  target_range: {brief.recommended_target_range}
  target_shield: {brief.recommended_target_shield}
  weapons_engagement: {brief.weapons_engagement}
  fire_impulse: {brief.recommended_fire_impulse}
  doctrine: {brief.opponent_doctrine}

Critique this plan. Output the JSON described in your instructions."""

    def _fallback_advice(self, brief: BriefRecord, *, reason: str) -> CoachAdvice:
        """Conservative fallback when the LLM fails."""
        lo, hi = self.fallback_band
        if brief.recommended_target_range < lo or brief.recommended_target_range > hi:
            return CoachAdvice(
                verdict="amend",
                confidence=0.4,
                reasoning=f"fallback: {reason}; range outside [{lo}, {hi}]",
                objections=(
                    f"target_range {brief.recommended_target_range} outside band",
                ),
                suggested_amendments=({
                    "field": "recommended_target_range",
                    "current_value": brief.recommended_target_range,
                    "suggested_value": max(lo, min(brief.recommended_target_range, hi)),
                    "rationale": "stay in engagement band",
                },),
            )
        return CoachAdvice(
            verdict="approve",
            confidence=0.5,
            reasoning=f"fallback: {reason}; plan in band, defaulting to approve",
        )
