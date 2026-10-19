"""Tactical Officer — opponent-prediction specialist.

First bridge-crew specialist agent (ADR-149). The Tactical Officer's job
is narrow: predict what the opponent will do this turn. It does not
propose own-ship plans (Captain) or critique them (Coach).

Output is a frozen `OpponentPrediction` carrying:

- expected_engagement_range + band
- opponent_doctrine label
- predicted_actions sequence
- confidence
- reasoning + evidence sources

Two implementations:

- `HeuristicTacticalOfficer` — race/ship doctrine lookup, no LLM. Used in
  Phase 1 MVP and as the deterministic fallback for the LLM variant.
- `LLMTacticalOfficer` — ToolCallingAgent-backed (Gemma 4 26B by default).
  Falls back to the heuristic on parse / model errors.

The PreTurnCycle orchestrator can run the Tactical Officer in parallel
with the Battle Computer scouting step; its prediction enriches the
Captain's initial brief via `predicted_actions` / `opponent_doctrine`.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from sfb.strategist import MatchupContext

logger = logging.getLogger(__name__)


# ----- dossier thresholds (heuristic enrichment) ---------------------------

# Behavioral stats are EWMA-decayed (decay_lambda=0.20 default) counts.
# A single game with raw count N contributes 0.20*N to the EWMA. So after
# one game a "did this 2.5+ times" signal scores ≥ 0.5; at steady state
# (same count repeated) it asymptotes to N. Thresholds calibrated so a
# single clearly-aggressive game crosses the line. See writer._ewma.
_DOSSIER_HET_AGGRESSIVE = 0.5
"""het_aggression >= 0.5 — opponent did ≥~2.5 HETs in last game (or steady-state ≥0.5) → push doctrine toward aggressive_close."""

_DOSSIER_DRONE_ACTIVE = 0.5
"""drone_usage_rate >= 0.5 — opponent launched ≥~2.5 drones last game → add drone_launch to predicted_actions."""

_DOSSIER_HIGH_SPEED = 1.0
"""high_speed_preference >= 1.0 — opponent ran ≥~5 turns last game at speed ≥16 (or steady-state ≥1.0) → push toward fast_pass_high_speed."""

_DOSSIER_MIN_GAMES_FOR_STATS = 1
"""Need at least this many games observed before letting stats override race doctrine."""

_DOSSIER_RANGE_BIAS_WEIGHT = 0.5
"""When blending preferred_engagement_range_mean with race default: weight on dossier (0..1)."""


# ----- Output schema -------------------------------------------------------

OpponentDoctrine = Literal[
    "aggressive_close",
    "kite_at_long_range",
    "cloak_then_plasma",
    "fast_pass_high_speed",
    "anchor_medium_range",
    "area_denial_web",
    "ppd_steady_fire",
    "drone_swarm",
    "defensive_only",
    "unknown",
]


@dataclass(frozen=True)
class OpponentPrediction:
    """Tactical Officer's forecast of opponent behavior for one turn."""

    expected_engagement_range: float
    expected_engagement_range_band: tuple[float, float]
    opponent_doctrine: OpponentDoctrine
    predicted_actions: tuple[str, ...]
    confidence: float
    reasoning: str
    evidence: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0,1], got {self.confidence}")
        lo, hi = self.expected_engagement_range_band
        if lo > hi:
            raise ValueError(f"range band lo {lo} > hi {hi}")


# ----- Heuristic version ---------------------------------------------------

# Race → canonical doctrine + range band + likely action pattern.
# Drawn from the SFB tactics corpus and ship_facts race profiles. Damage
# state and scenario adjust on top of this baseline.
_RACE_DOCTRINE: dict[str, dict[str, Any]] = {
    "federation": {
        "doctrine": "anchor_medium_range",
        "range": 8.0,
        "band": (6.0, 12.0),
        "actions": ("close_to_photon_range", "photon_alpha_t3", "phaser_sweep"),
    },
    "klingon": {
        "doctrine": "aggressive_close",
        "range": 6.0,
        "band": (3.0, 10.0),
        "actions": ("close_fast", "disruptor_volley_t2", "phaser_sweep_t3"),
    },
    "romulan": {
        "doctrine": "cloak_then_plasma",
        "range": 14.0,
        "band": (10.0, 22.0),
        "actions": ("cloak_t2", "decloak_t3", "plasma_volley_t4"),
    },
    "gorn": {
        "doctrine": "anchor_medium_range",
        "range": 14.0,
        "band": (10.0, 18.0),
        "actions": ("plasma_arm_t1", "plasma_launch_t3", "kite_t4+"),
    },
    "hydran": {
        "doctrine": "fast_pass_high_speed",
        "range": 6.0,
        "band": (3.0, 18.0),
        "actions": ("fast_close", "fusion_alpha_t3", "open_range_t5"),
    },
    "lyran": {
        "doctrine": "aggressive_close",
        "range": 4.0,
        "band": (2.0, 8.0),
        "actions": ("close_fast", "esg_drop_t2", "disruptor_volley_t3"),
    },
    "tholian": {
        "doctrine": "area_denial_web",
        "range": 10.0,
        "band": (6.0, 18.0),
        "actions": ("web_cast_t2", "fall_back_t3", "phaser_sweep_t4"),
    },
    "isc": {
        "doctrine": "ppd_steady_fire",
        "range": 12.0,
        "band": (8.0, 18.0),
        "actions": ("ppd_track_t2", "ppd_fire_t3+", "phaser_sweep"),
    },
    "kzinti": {
        "doctrine": "drone_swarm",
        "range": 12.0,
        "band": (8.0, 22.0),
        "actions": ("drone_launch_t1", "kite_t2+", "phaser_sweep_t4"),
    },
    "orion": {
        "doctrine": "fast_pass_high_speed",
        "range": 6.0,
        "band": (3.0, 12.0),
        "actions": ("double_speed_t1", "alpha_strike_t2", "disengage_t3"),
    },
}

_FACTION_ALIASES: dict[str, str] = {
    "fed": "federation",
    "kli": "klingon",
    "rom": "romulan",
}


def _canonical_race(raw: str) -> str:
    """Normalize 'fed/CA' or 'Federation_CA' or just 'fed' → 'federation'."""
    s = raw.lower().strip()
    for sep in ("/", "_"):
        if sep in s:
            s = s.split(sep, 1)[0]
            break
    return _FACTION_ALIASES.get(s, s)


class HeuristicTacticalOfficer:
    """Race-doctrine-lookup Tactical Officer. No LLM, no tool calls.

    Used as Phase 1 MVP and as the deterministic fallback when the LLM
    variant fails to parse a response.

    When `dossier_base_dir` is supplied, predict() will opportunistically
    read the opponent's `Dossier` (if one exists) and apply behavioral
    overlays on top of the race-doctrine baseline. With no dossier or
    no base_dir, behavior is identical to the race-only path.
    """

    def __init__(
        self,
        *,
        dossier_base_dir: Path | str | None = None,
    ):
        self._dossier_base_dir = Path(dossier_base_dir) if dossier_base_dir else None

    def predict(self, context: MatchupContext) -> OpponentPrediction:
        race = _canonical_race(context.opponent_ship)
        profile = _RACE_DOCTRINE.get(race)

        if profile is None:
            base = OpponentPrediction(
                expected_engagement_range=10.0,
                expected_engagement_range_band=(6.0, 14.0),
                opponent_doctrine="unknown",
                predicted_actions=("unknown",),
                confidence=0.25,
                reasoning=f"no race profile for {race!r}; using neutral band",
                evidence=(),
            )
            return self._maybe_apply_dossier(base, context)

        doctrine: OpponentDoctrine = profile["doctrine"]
        rng = profile["range"]
        band = profile["band"]
        actions = profile["actions"]
        confidence = 0.55
        evidence: list[str] = [f"race-doctrine:{race}"]
        reasoning = f"{race} race profile → {doctrine}"

        # Damage-state override: heavily damaged opponents trade defensively.
        if context.opponent_damage_pct > 0.55:
            doctrine = "defensive_only"
            rng = 18.0
            band = (14.0, 30.0)
            actions = ("open_range", "repair", "shield_reinforce")
            confidence = 0.65
            evidence.append("damage-state:opponent_heavy")
            reasoning = (
                f"opponent damage {context.opponent_damage_pct:.0%}"
                " overrides race doctrine; expects defensive retreat"
            )

        # Low-energy override: similar to damage.
        elif context.opponent_energy_pct < 0.35:
            doctrine = "defensive_only"
            rng = max(rng, 14.0)
            band = (12.0, 24.0)
            actions = ("open_range", "recharge", "phaser_sweep")
            confidence = 0.60
            evidence.append("energy-state:opponent_low")
            reasoning = (
                f"opponent energy {context.opponent_energy_pct:.0%}"
                " low; expects disengagement to recharge"
            )

        # Scenario adjustment: non-kill scenarios shift opponent priorities
        # away from pure ship-vs-ship doctrine — confidence drops.
        if context.scenario_type != "kill":
            evidence.append(f"scenario:{context.scenario_type}")
            reasoning += f"; {context.scenario_type} scenario shifts priorities"
            confidence = max(confidence - 0.10, 0.30)

        # Confidence boost when a dossier REFERENCE is available (identity
        # known). Dossier STATS are a separate, larger boost applied in
        # _maybe_apply_dossier below when actual game history exists.
        if context.opponent_player_id is not None:
            evidence.append(f"dossier:opp:{context.opponent_player_id}")
            confidence = min(confidence + 0.10, 0.85)

        prediction = OpponentPrediction(
            expected_engagement_range=rng,
            expected_engagement_range_band=band,
            opponent_doctrine=doctrine,
            predicted_actions=tuple(actions),
            confidence=confidence,
            reasoning=reasoning,
            evidence=tuple(evidence),
        )
        return self._maybe_apply_dossier(prediction, context)

    # ----- dossier overlay -----------------------------------------------

    def _maybe_apply_dossier(
        self,
        base: OpponentPrediction,
        context: MatchupContext,
    ) -> OpponentPrediction:
        """Apply behavioral-stats overlay if a dossier exists for this opponent.

        Opportunistic — any failure (no base_dir, no player_id, dossier
        missing, file unreadable) silently passes the base prediction
        through. Reading from disk must never break inference.
        """
        if self._dossier_base_dir is None or context.opponent_player_id is None:
            return base

        # Damage/energy overrides intentionally pre-empt dossier overlays —
        # opponent is in survival mode, not their normal doctrine.
        if base.opponent_doctrine == "defensive_only":
            return base

        try:
            from sfb.dossier import DossierStore
            store = DossierStore(
                context.opponent_player_id,
                base_dir=self._dossier_base_dir,
            )
            if not store.dossier_path.exists():
                return base
            dossier = store.load_dossier()
        except Exception as e:  # noqa: BLE001 — defensive
            logger.debug(
                "TacticalOfficer dossier load failed for %s: %s",
                context.opponent_player_id, e,
            )
            return base

        stats = dossier.stats
        if stats.games_observed < _DOSSIER_MIN_GAMES_FOR_STATS:
            return base

        return self._apply_dossier_adjustments(base, stats, context)

    def _apply_dossier_adjustments(
        self,
        base: OpponentPrediction,
        stats: Any,  # BehavioralStats
        context: MatchupContext,
    ) -> OpponentPrediction:
        """Compose adjustments from the opponent's behavioral stats.

        Adjustments:
          1. expected_engagement_range — blend with preferred_engagement_range_mean
             (weight `_DOSSIER_RANGE_BIAS_WEIGHT`).
          2. opponent_doctrine — promote to a stat-suggested doctrine when
             behavioral signals are strong and disagree with race default.
          3. predicted_actions — append behavioral leads (drone_launch, het, etc).
          4. confidence — ramp with games_observed (cap +0.10).
          5. evidence + reasoning — append the dossier signals consumed.
        """
        # Mutable working copies.
        rng = base.expected_engagement_range
        band = base.expected_engagement_range_band
        doctrine = base.opponent_doctrine
        actions = list(base.predicted_actions)
        confidence = base.confidence
        evidence = list(base.evidence)
        reasoning = base.reasoning

        # (1) Range blend.
        if stats.preferred_engagement_range_mean is not None:
            w = _DOSSIER_RANGE_BIAS_WEIGHT
            new_rng = (1 - w) * rng + w * stats.preferred_engagement_range_mean
            # Widen band toward the dossier preference.
            new_band_lo = min(band[0], stats.preferred_engagement_range_mean - 2.0)
            new_band_hi = max(band[1], stats.preferred_engagement_range_mean + 2.0)
            rng = new_rng
            band = (new_band_lo, new_band_hi)
            evidence.append(
                f"dossier:range_mean={stats.preferred_engagement_range_mean:.1f}"
            )

        # (2) Doctrine shifts from elevated behavioral signals.
        if stats.high_speed_preference >= _DOSSIER_HIGH_SPEED:
            if doctrine in ("anchor_medium_range", "kite_at_long_range", "unknown"):
                doctrine = "fast_pass_high_speed"
                evidence.append(
                    f"dossier:high_speed_pref={stats.high_speed_preference:.1f}"
                )
                reasoning += "; dossier: opponent runs sustained high speed"

        if stats.het_aggression >= _DOSSIER_HET_AGGRESSIVE:
            evidence.append(
                f"dossier:het_aggression={stats.het_aggression:.1f}"
            )
            if doctrine in ("kite_at_long_range", "anchor_medium_range", "unknown"):
                doctrine = "aggressive_close"
                reasoning += "; dossier: opponent maneuvers hard (HETs)"

        # (3) Behavioral actions appended (don't replace race actions).
        if stats.drone_usage_rate >= _DOSSIER_DRONE_ACTIVE:
            if "drone_launch" not in actions:
                actions.append("drone_launch")
            evidence.append(
                f"dossier:drone_rate={stats.drone_usage_rate:.1f}"
            )

        # (4) Confidence ramps with games observed. Cap the bonus so a
        # single noisy game doesn't whiplash predictions.
        games_bonus = min(0.02 * stats.games_observed, 0.10)
        confidence = min(confidence + games_bonus, 0.92)
        evidence.append(f"dossier:games_observed={stats.games_observed}")

        return OpponentPrediction(
            expected_engagement_range=rng,
            expected_engagement_range_band=band,
            opponent_doctrine=doctrine,
            predicted_actions=tuple(actions),
            confidence=confidence,
            reasoning=reasoning,
            evidence=tuple(evidence),
        )


# ----- LLM version ---------------------------------------------------------

_DEFAULT_TACTICAL_OFFICER_SYSTEM = """You are the Tactical Officer — a specialist
on opponent behavior aboard a Star Fleet Battles ship. Your sole job is
to PREDICT what the opponent will do this turn. You do not propose own
plans (Captain's job) or critique them (Coach's job).

Output ONLY a JSON object with these fields:
  expected_engagement_range: float (hex distance)
  expected_engagement_range_band: [lo, hi] floats
  opponent_doctrine: one of "aggressive_close" | "kite_at_long_range"
    | "cloak_then_plasma" | "fast_pass_high_speed" | "anchor_medium_range"
    | "area_denial_web" | "ppd_steady_fire" | "drone_swarm"
    | "defensive_only" | "unknown"
  predicted_actions: list of 2–5 short action labels (strings)
  confidence: float in [0, 1]
  reasoning: ≤ 50 words
  evidence: list of short strings (sources you drew on)

Race doctrine quick reference:
- Klingon: aggressive_close, range 4-8, disruptor + phaser-2.
- Federation: anchor_medium_range, photon overload at range ≤ 8.
- Romulan: cloak_then_plasma, range 10-22, decloak around turn 3.
- Gorn: anchor_medium_range with plasma-S, kite from range 10-18.
- Hydran: fast_pass_high_speed; fusion close (range 3) OR hellbore long.
- Lyran: aggressive_close with ESG; range 2-8.
- Tholian: area_denial_web; slow but devastating area control.
- ISC: ppd_steady_fire, range 8-18; PPD streams over multiple impulses.
- Kzinti: drone_swarm at range 8-22.
- Orion: fast_pass_high_speed; doubles speed to alpha-strike + disengage.

Heavy damage (>55%) or low energy (<35%) on opponent overrides race
doctrine → defensive_only; opponent opens range to repair/recharge.

Calibration: confidence 0.7+ ONLY when race + ship + scenario + dossier
all align. When in doubt, output "unknown" with confidence < 0.4.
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


def _pick(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def build_default_tactical_officer_tools(
    *, context_provider: Any,
) -> list[Any]:
    """Standard toolkit for the Tactical Officer.

    Composes the read-only tools the role's permission set authorizes:
    game_state.read (current matchup snapshot), ship_facts.lookup/compare
    (opponent + own ship stats), dossier.read (past opponent behavior),
    rulebook.lookup (rule citations when relevant).

    Construction is lazy so importing this module doesn't force the
    SQLite / file dependencies of the underlying tools.
    """
    from sfb.tools import (
        BattleComputerTool,
        DossierReadTool,
        GameStateReadTool,
        RulebookLookupTool,
        ShipFactsCompareTool,
        ShipFactsLookupTool,
    )
    tools: list[Any] = [
        GameStateReadTool(context_provider=context_provider),
        ShipFactsLookupTool(),
        ShipFactsCompareTool(),
    ]
    # Optional / I/O-heavier tools — skip silently if their deps aren't ready.
    try:
        tools.append(DossierReadTool())
    except Exception as e:  # noqa: BLE001
        logger.debug("DossierReadTool unavailable: %s", e)
    try:
        tools.append(RulebookLookupTool())
    except Exception as e:  # noqa: BLE001
        logger.debug("RulebookLookupTool unavailable: %s", e)
    # battle_computer.run lets the Tactical Officer ground predictions
    # via Monte Carlo simulation rather than race-lookup alone.
    try:
        from sfb.tools import heuristic_mock_simulator
        tools.append(BattleComputerTool(simulator=heuristic_mock_simulator))
    except Exception as e:  # noqa: BLE001
        logger.debug("BattleComputerTool unavailable: %s", e)
    return tools


class LLMTacticalOfficer:
    """LLM-backed Tactical Officer. Falls back to heuristic on errors.

    Two execution paths:

    - tools is None or empty → direct `client.chat(...)` call. The role
      prompt + race quick-reference is all the LLM sees.
    - tools provided → wraps a `ToolCallingAgent` so the tool catalog is
      auto-injected into the system prompt AND tool_calls execute
      against the supplied tool instances. Use this path whenever the
      LLM should be able to look up ship_facts, dossier, current game
      state, etc.

    Permission gating: pass `permissions=tactical_officer_permissions()`
    to restrict the agent to the role's authorized tools — extras are
    silently dropped.
    """

    def __init__(
        self,
        *,
        client: Any | None = None,
        system_prompt: str = _DEFAULT_TACTICAL_OFFICER_SYSTEM,
        temperature: float = 0.3,
        max_tokens: int = 1500,
        tools: list[Any] | None = None,
        permissions: Any | None = None,
        fallback: HeuristicTacticalOfficer | None = None,
        dossier_base_dir: Path | str | None = None,
    ):
        # Default endpoint: LM Studio direct (localhost:1234), NOT
        # Pythia router (:4000). For training-loop calls we want a
        # known local model; Pythia stays opt-in for routing-aware
        # use cases.
        if client is None:
            from sfb.llm_client import LMStudioClient, LMStudioConfig
            client = LMStudioClient(LMStudioConfig(
                model="google/gemma-3-26b-it",
                timeout_seconds=120.0,
            ))
        self.client = client
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.tools = tools or []
        self.permissions = permissions
        self._dossier_base_dir = (
            Path(dossier_base_dir) if dossier_base_dir else None
        )
        # Symmetric default: pass dossier_base_dir into the heuristic
        # fallback so on-error degradation still consults the dossier.
        self.fallback = fallback or HeuristicTacticalOfficer(
            dossier_base_dir=self._dossier_base_dir,
        )
        # If a DossierReadTool was injected into the tools list, point it
        # at our base_dir so the LLM agent sees the same dossiers as the
        # heuristic fallback. Late import to avoid pulling tool deps when
        # tools list is empty.
        if self._dossier_base_dir is not None and self.tools:
            from sfb.tools import DossierReadTool
            for tool in self.tools:
                if isinstance(tool, DossierReadTool):
                    tool.base_dir = self._dossier_base_dir
        self.last_raw_response: str | None = None
        self.last_reasoning_trace: str | None = None
        self.last_tool_calls: list[Any] = []

    def predict(self, context: MatchupContext) -> OpponentPrediction:
        user_prompt = self._render_prompt(context)
        try:
            raw = self._invoke_llm(user_prompt)
        except Exception as e:  # noqa: BLE001
            logger.warning("LLMTacticalOfficer LLM call failed: %s; using fallback", e)
            return self.fallback.predict(context)

        self.last_raw_response = raw

        try:
            parsed = _extract_json(raw)
        except (ValueError, json.JSONDecodeError) as e:
            logger.warning(
                "LLMTacticalOfficer JSON parse failed: %s; using fallback. raw=%r",
                e, raw[:200],
            )
            return self.fallback.predict(context)

        return self._coerce(parsed, context)

    def _invoke_llm(self, user_prompt: str) -> str:
        """Dispatch to ToolCallingAgent (when tools are wired) or plain chat."""
        if self.tools:
            from sfb.agent_runtime import ToolCallingAgent
            agent = ToolCallingAgent(
                role="tactical_officer",
                client=self.client,
                system_prompt=self.system_prompt,
                tools=self.tools,
                permissions=self.permissions,
                temperature=self.temperature,
                max_tokens_per_turn=self.max_tokens,
            )
            result = agent.run(user_prompt)
            self.last_tool_calls = list(result.tool_calls)
            self.last_reasoning_trace = next(
                (m.reasoning_content for m in reversed(result.messages)
                 if m.role == "assistant" and m.reasoning_content),
                None,
            )
            return result.final_content

        # No tools wired → plain chat (backward-compat path).
        response = self.client.chat(
            system=self.system_prompt,
            user=user_prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        self.last_reasoning_trace = getattr(response, "reasoning_content", None)
        return getattr(response, "content", None) or ""

    def _render_prompt(self, context: MatchupContext) -> str:
        own_race = _canonical_race(context.own_ship)
        opp_race = _canonical_race(context.opponent_ship)
        return (
            f"Matchup: own={context.own_ship} (race={own_race}) vs"
            f" opponent={context.opponent_ship} (race={opp_race}).\n"
            f"Turn {context.current_turn} of {context.max_turns},"
            f" impulse {context.current_impulse}.\n"
            f"Scenario: {context.scenario_type}.\n"
            f"Own damage: {context.own_damage_pct:.0%},"
            f" opponent damage: {context.opponent_damage_pct:.0%}.\n"
            f"Own energy: {context.own_energy_pct:.0%},"
            f" opponent energy: {context.opponent_energy_pct:.0%}.\n"
            f"Initial range: {context.initial_range}.\n"
            f"Opponent player_id: {context.opponent_player_id or '(none)'}.\n"
            "\nPredict opponent behavior for this turn. JSON only."
        )

    def _coerce(self, parsed: dict[str, Any], context: MatchupContext) -> OpponentPrediction:
        try:
            rng = float(_pick(parsed,
                              "expected_engagement_range",
                              "expected_range",
                              "engagement_range",
                              default=10.0))
            band_raw = _pick(parsed,
                             "expected_engagement_range_band",
                             "range_band",
                             default=[max(rng - 3.0, 0.0), rng + 3.0])
            if not (isinstance(band_raw, (list, tuple)) and len(band_raw) == 2):
                band_raw = [max(rng - 3.0, 0.0), rng + 3.0]
            band = (float(band_raw[0]), float(band_raw[1]))
            if band[0] > band[1]:
                band = (band[1], band[0])

            doctrine_raw = str(_pick(parsed, "opponent_doctrine", "doctrine",
                                     default="unknown"))
            doctrine: OpponentDoctrine = (
                doctrine_raw if doctrine_raw in {
                    "aggressive_close", "kite_at_long_range", "cloak_then_plasma",
                    "fast_pass_high_speed", "anchor_medium_range",
                    "area_denial_web", "ppd_steady_fire", "drone_swarm",
                    "defensive_only", "unknown",
                } else "unknown"
            )

            actions_raw = _pick(parsed, "predicted_actions", "actions", default=())
            actions = tuple(str(a) for a in actions_raw) if actions_raw else ()

            confidence = float(_pick(parsed, "confidence", default=0.4))
            confidence = max(0.0, min(1.0, confidence))

            reasoning = str(_pick(parsed, "reasoning", "explanation", default=""))[:500]
            evidence_raw = _pick(parsed, "evidence", "sources", default=())
            evidence = tuple(str(e) for e in evidence_raw) if evidence_raw else ()

            return OpponentPrediction(
                expected_engagement_range=rng,
                expected_engagement_range_band=band,
                opponent_doctrine=doctrine,
                predicted_actions=actions,
                confidence=confidence,
                reasoning=reasoning,
                evidence=evidence,
            )
        except (TypeError, ValueError) as e:
            logger.warning(
                "LLMTacticalOfficer field coercion failed: %s; using fallback. parsed=%r",
                e, parsed,
            )
            return self.fallback.predict(context)
