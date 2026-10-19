"""Engineer — Energy Allocation Form specialist.

Third bridge-crew specialist (ADR-149). The Engineer recommends how
the ship's power budget should be split across movement, weapons
arming, shield reinforcement, battery charge, and reserve. It does not
pick movement plans (Captain), opponent predictions (Tactical Officer),
or fire commitments (Weapons Officer).

Output: `EnergyAllocation` — available_power, per-bucket allocations
(movement, weapons_arming, shield_reinforcement, battery_charge,
reserve), recommended_speed, weapons_armed_this_turn, confidence,
reasoning, evidence.

The heuristic uses race-typical power totals and the Tactical /
Weapons Officer outputs (when available) to set priorities. The LLM
variant drives the same toolkit via ToolCallingAgent.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sfb.bridge_crew.tactical_officer import OpponentPrediction, _canonical_race
from sfb.bridge_crew.weapons_officer import WeaponsRecommendation
from sfb.strategist import MatchupContext

logger = logging.getLogger(__name__)


# ----- dossier thresholds (heuristic enrichment) ---------------------------

# Behavioral stats are EWMA-decayed (decay_lambda=0.20 default) counts. The
# thresholds below mirror those used by HeuristicTacticalOfficer so a single
# clearly-strong game crosses the line. See tactical_officer.py / writer.py
# for the underlying decay model.
_DOSSIER_DRONE_HEAVY = 0.5
"""drone_usage_rate >= 0.5 — opponent launches drones often; reserve power
for phaser point-defense rather than heavy-weapon overload."""

_DOSSIER_PHOTON_OVERLOAD = 0.5
"""photon_overload_rate >= 0.5 — opponent commits photon overloads regularly;
expect alpha-strikes, fund shield reinforcement reserve."""

_DOSSIER_HIGH_SPEED = 1.0
"""high_speed_preference >= 1.0 — opponent runs sustained high speed; we
must match speed or be kited."""

_DOSSIER_HET_AGGRESSIVE = 0.5
"""het_aggression >= 0.5 — opponent maneuvers hard via HETs; we need
movement budget to stay in arc."""

_DOSSIER_MIN_GAMES_FOR_STATS = 1
"""Minimum games_observed before letting dossier stats overlay race profile."""

# Per-trigger power-shift magnitude (held small to preserve race-profile bias).
_DOSSIER_SHIFT_DRONE = 2
"""Power shifted from heavy-weapon arming to reserve when opponent drone-heavy."""

_DOSSIER_SHIFT_PHOTON = 2
"""Power shifted from reserve/battery to shield reinforcement when opponent
photon-overloads."""

_DOSSIER_SHIFT_SPEED = 2
"""Power shifted from reserve to movement when opponent runs high speed."""

_DOSSIER_SHIFT_HET = 1
"""Power shifted from reserve to movement when opponent is HET-aggressive."""

_DOSSIER_CONFIDENCE_PER_GAME = 0.02
"""Confidence bonus per game observed."""

_DOSSIER_CONFIDENCE_CAP = 0.10
"""Maximum cumulative confidence bonus from games_observed."""

_DOSSIER_CONFIDENCE_CEILING = 0.92
"""Hard ceiling on confidence after dossier overlay."""


@dataclass(frozen=True)
class EnergyAllocation:
    """Engineer's EAF recommendation for one turn."""
    available_power: int
    allocate_movement: int
    allocate_weapons_arming: int
    allocate_shield_reinforcement: int
    allocate_battery_charge: int
    allocate_reserve: int
    recommended_speed: int
    weapons_armed_this_turn: tuple[str, ...]
    confidence: float
    reasoning: str
    evidence: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.available_power < 0:
            raise ValueError(f"available_power must be >= 0, got {self.available_power}")
        total = (
            self.allocate_movement
            + self.allocate_weapons_arming
            + self.allocate_shield_reinforcement
            + self.allocate_battery_charge
            + self.allocate_reserve
        )
        # Permit small underrun (unspent ≤ available) but never overspend.
        if total > self.available_power:
            raise ValueError(
                f"allocations sum to {total} > available_power {self.available_power}"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0,1], got {self.confidence}")
        if not 0 <= self.recommended_speed <= 64:
            raise ValueError(f"recommended_speed must be in [0,64], got {self.recommended_speed}")


# ----- Race power profile (heuristic) -------------------------------------

# Approximate CC-class power generation by race. Real values come from
# ship_facts when SSD detail is available; these are the fallback.
@dataclass(frozen=True)
class _PowerProfile:
    warp: int
    impulse: int
    apr: int
    batteries: int
    heavy_weapon_arming_cost: int
    """Power per arming turn for the race's primary heavy weapons
    (photons / disruptors / plasma / hellbore / fusion). When the
    Weapons Officer says fire, this is how much we need to commit."""
    heavy_weapons_label: str
    cloak_cost: int = 0


_RACE_POWER: dict[str, _PowerProfile] = {
    "federation": _PowerProfile(30, 4, 4, 5, 8, "photon"),
    "klingon": _PowerProfile(30, 5, 4, 5, 8, "disruptor"),
    "romulan": _PowerProfile(20, 4, 4, 4, 10, "plasma", cloak_cost=2),
    "gorn": _PowerProfile(32, 5, 4, 6, 14, "plasma"),
    "hydran": _PowerProfile(28, 5, 4, 5, 8, "fusion+hellbore"),
    "lyran": _PowerProfile(28, 5, 4, 5, 10, "disruptor+esg"),
    "tholian": _PowerProfile(24, 4, 4, 4, 6, "phaser"),
    "isc": _PowerProfile(30, 5, 4, 5, 10, "ppd"),
    "kzinti": _PowerProfile(26, 5, 4, 5, 4, "drone"),
    "orion": _PowerProfile(20, 5, 4, 5, 4, "phaser"),
}


# ----- Heuristic version --------------------------------------------------

class HeuristicEngineer:
    """Race-power-profile allocation. No LLM, no tool calls.

    When `dossier_base_dir` is supplied, recommend() will opportunistically
    read the opponent's `Dossier` (if one exists) and shift the base
    allocation in response to behavioral signals — bias toward shield
    reinforcement vs known photon-overloaders, bias toward movement vs
    known speed-runners, etc. With no dossier or no base_dir, behavior is
    identical to the race-only path.
    """

    def __init__(
        self,
        *,
        baseline_speed: int = 16,
        dossier_base_dir: Path | str | None = None,
    ):
        self.baseline_speed = baseline_speed
        self._dossier_base_dir = Path(dossier_base_dir) if dossier_base_dir else None

    def recommend(
        self,
        context: MatchupContext,
        *,
        opponent_prediction: OpponentPrediction | None = None,
        weapons_recommendation: WeaponsRecommendation | None = None,
    ) -> EnergyAllocation:
        race = _canonical_race(context.own_ship)
        profile = _RACE_POWER.get(race, _RACE_POWER["federation"])
        evidence: list[str] = [f"race-power-profile:{race}"]

        # Generation after damage.
        damage_factor = max(0.0, 1.0 - context.own_damage_pct)
        warp = int(round(profile.warp * damage_factor))
        impulse = int(round(profile.impulse * damage_factor))
        apr = int(round(profile.apr * damage_factor))
        battery_draw = min(profile.batteries, max(0, 3))  # draw up to 3 per turn from reserves
        available = warp + impulse + apr + battery_draw

        # Engagement type drives whether we arm heavy weapons.
        engagement = (
            weapons_recommendation.weapons_engagement if weapons_recommendation
            else "phaser_alpha"
        )
        if weapons_recommendation is not None:
            evidence.append("weapons-officer:fire-schedule")

        # Survival path: heavy damage → starve weapons, fund shields.
        if context.own_damage_pct > 0.55 or engagement in ("defensive_only", "hold_fire"):
            evidence.append("survival-mode")
            shield_alloc = min(available, 8)
            movement_alloc = min(self.baseline_speed, available - shield_alloc)
            reserve = max(0, available - shield_alloc - movement_alloc)
            return EnergyAllocation(
                available_power=available,
                allocate_movement=movement_alloc,
                allocate_weapons_arming=0,
                allocate_shield_reinforcement=shield_alloc,
                allocate_battery_charge=0,
                allocate_reserve=reserve,
                recommended_speed=movement_alloc,
                weapons_armed_this_turn=(),
                confidence=0.7,
                reasoning=(
                    f"survival mode (damage {context.own_damage_pct:.0%}): "
                    f"reinforce shields {shield_alloc}, speed {movement_alloc}"
                ),
                evidence=tuple(evidence),
            )

        # Standard allocation: movement first, then weapons arming, then
        # shield reinforcement based on expected engagement range, then
        # battery / reserve.
        expected_range = (
            opponent_prediction.expected_engagement_range
            if opponent_prediction is not None
            else 12.0
        )
        if opponent_prediction is not None:
            evidence.append("tactical-officer:opponent_prediction")

        movement_alloc = min(self.baseline_speed, available)
        remaining = available - movement_alloc

        # Cloak (Romulan) — must be funded if available.
        if profile.cloak_cost > 0 and context.current_turn <= 2 and remaining >= profile.cloak_cost:
            # Treat cloak as part of arming budget for simplicity.
            evidence.append("cloak")
            cloak_alloc = profile.cloak_cost
        else:
            cloak_alloc = 0

        # Heavy-weapon arming.
        weapons_arming = 0
        weapons_armed: list[str] = []
        if engagement in ("photon_overload", "disruptor_volley", "phaser_alpha", "drone_swarm"):
            wanted = profile.heavy_weapon_arming_cost
            weapons_arming = min(wanted, remaining - cloak_alloc)
            if weapons_arming > 0:
                weapons_armed.append(profile.heavy_weapons_label)
        remaining -= (cloak_alloc + weapons_arming)

        # Shield reinforcement: scale by closeness.
        shield_alloc = 0
        if expected_range <= 5.0 and remaining > 0:
            shield_alloc = min(6, remaining)
            evidence.append("close-engagement:reinforce")
        elif expected_range <= 10.0 and remaining > 2:
            shield_alloc = min(3, remaining)
        remaining -= shield_alloc

        # Battery charge: any surplus up to battery cap.
        battery_charge = min(profile.batteries, max(0, remaining - 2))
        remaining -= battery_charge

        reserve = max(0, remaining)

        speed = movement_alloc  # 1 power per hex
        confidence = 0.6 + (0.10 if opponent_prediction is not None else 0.0)
        confidence = min(confidence, 0.85)

        weapons_arming_total = weapons_arming + cloak_alloc
        base = EnergyAllocation(
            available_power=available,
            allocate_movement=movement_alloc,
            allocate_weapons_arming=weapons_arming_total,
            allocate_shield_reinforcement=shield_alloc,
            allocate_battery_charge=battery_charge,
            allocate_reserve=reserve,
            recommended_speed=speed,
            weapons_armed_this_turn=tuple(weapons_armed),
            confidence=confidence,
            reasoning=(
                f"{race}: avail {available}, mv {movement_alloc}, "
                f"weapons {weapons_arming_total}, shields {shield_alloc}, "
                f"bat {battery_charge}, rsv {reserve}"
            ),
            evidence=tuple(evidence),
        )
        return self._maybe_apply_dossier(base, context)

    # ----- dossier overlay -----------------------------------------------

    def _maybe_apply_dossier(
        self,
        base: EnergyAllocation,
        context: MatchupContext,
    ) -> EnergyAllocation:
        """Apply behavioral-stats overlay if a dossier exists for the opponent.

        Opportunistic — any failure (no base_dir, no player_id, dossier
        missing, file unreadable) silently passes the base allocation
        through. Disk reads must never break inference.

        Survival overrides (own_damage > 55% or weapons "defensive_only" /
        "hold_fire") are pre-empted by the early-return survival path in
        `recommend()` — they never reach this overlay.
        """
        if self._dossier_base_dir is None or context.opponent_player_id is None:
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
                "Engineer dossier load failed for %s: %s",
                context.opponent_player_id, e,
            )
            return base

        stats = dossier.stats
        if stats.games_observed < _DOSSIER_MIN_GAMES_FOR_STATS:
            return base

        return self._apply_dossier_adjustments(base, stats)

    def _apply_dossier_adjustments(
        self,
        base: EnergyAllocation,
        stats: Any,  # BehavioralStats
    ) -> EnergyAllocation:
        """Shift the base allocation in response to behavioral signals.

        Adjustments (all power-conserving — never exceed available_power):
          1. drone-heavy opponent → shift power from heavy-weapon arming
             into reserve (phaser point-defense capacity).
          2. photon-overloader → shift reserve/battery into shield
             reinforcement (battery for the alpha-strike).
          3. high-speed opponent → shift reserve into movement; speed up.
          4. HET-aggressive opponent → shift reserve into movement (same
             direction; smaller magnitude).
          5. confidence ramps with games_observed (cap +0.10).
          6. evidence + reasoning record consumed dossier signals.
        """
        # Mutable working copies.
        mv = base.allocate_movement
        wa = base.allocate_weapons_arming
        sr = base.allocate_shield_reinforcement
        bc = base.allocate_battery_charge
        rsv = base.allocate_reserve
        speed = base.recommended_speed
        evidence = list(base.evidence)
        reasoning = base.reasoning

        # (1) Drone-heavy opponent — bias toward phaser/PD reserve.
        if stats.drone_usage_rate >= _DOSSIER_DRONE_HEAVY:
            shift = min(_DOSSIER_SHIFT_DRONE, wa)
            wa -= shift
            rsv += shift
            evidence.append(
                f"dossier:drone_rate={stats.drone_usage_rate:.1f}"
            )
            if shift > 0:
                reasoning += "; dossier: drone-heavy opp → PD reserve"

        # (2) Photon-overload opponent — bias toward shield reinforcement.
        if stats.photon_overload_rate >= _DOSSIER_PHOTON_OVERLOAD:
            # Pull from reserve first, then battery_charge.
            shift_from_rsv = min(_DOSSIER_SHIFT_PHOTON, rsv)
            shift_from_bc = min(_DOSSIER_SHIFT_PHOTON - shift_from_rsv, bc)
            shift = shift_from_rsv + shift_from_bc
            rsv -= shift_from_rsv
            bc -= shift_from_bc
            sr += shift
            evidence.append(
                f"dossier:photon_overload={stats.photon_overload_rate:.1f}"
            )
            if shift > 0:
                reasoning += "; dossier: photon-overload opp → shield reserve"

        # (3) High-speed opponent — bias own speed up.
        if stats.high_speed_preference >= _DOSSIER_HIGH_SPEED:
            shift = min(_DOSSIER_SHIFT_SPEED, rsv)
            rsv -= shift
            mv += shift
            speed = min(64, speed + shift)
            evidence.append(
                f"dossier:high_speed_pref={stats.high_speed_preference:.1f}"
            )
            if shift > 0:
                reasoning += "; dossier: speed-runner opp → match speed"

        # (4) HET-aggressive opponent — same direction (movement reserve).
        if stats.het_aggression >= _DOSSIER_HET_AGGRESSIVE:
            shift = min(_DOSSIER_SHIFT_HET, rsv)
            rsv -= shift
            mv += shift
            speed = min(64, speed + shift)
            evidence.append(
                f"dossier:het_aggression={stats.het_aggression:.1f}"
            )
            if shift > 0:
                reasoning += "; dossier: HET-aggressive opp → movement reserve"

        # (5) Confidence ramps with games_observed.
        games_bonus = min(
            _DOSSIER_CONFIDENCE_PER_GAME * stats.games_observed,
            _DOSSIER_CONFIDENCE_CAP,
        )
        confidence = min(base.confidence + games_bonus, _DOSSIER_CONFIDENCE_CEILING)
        evidence.append(f"dossier:games_observed={stats.games_observed}")

        return EnergyAllocation(
            available_power=base.available_power,
            allocate_movement=mv,
            allocate_weapons_arming=wa,
            allocate_shield_reinforcement=sr,
            allocate_battery_charge=bc,
            allocate_reserve=rsv,
            recommended_speed=speed,
            weapons_armed_this_turn=base.weapons_armed_this_turn,
            confidence=confidence,
            reasoning=reasoning,
            evidence=tuple(evidence),
        )


# ----- LLM version --------------------------------------------------------

_DEFAULT_ENGINEER_SYSTEM = """You are the Engineer — the power-allocation
specialist aboard a Star Fleet Battles ship. Your sole job is to
recommend an Energy Allocation Form (EAF, rule G7) for this turn:
how the ship's generated power is split across movement, weapons
arming, shield reinforcement, batteries, and reserve. You do not pick
movement plans (Captain), opponent predictions (Tactical Officer),
or fire schedules (Weapons Officer) — you allocate the power they need.

Output ONLY a JSON object with these fields:
  available_power: integer (warp + impulse + apr + battery draw, after damage)
  allocate_movement: integer
  allocate_weapons_arming: integer
  allocate_shield_reinforcement: integer
  allocate_battery_charge: integer
  allocate_reserve: integer
  recommended_speed: integer (1 power per hex; ≤ allocate_movement)
  weapons_armed_this_turn: list of strings (weapon ids/types armed)
  confidence: float in [0, 1]
  reasoning: ≤ 50 words
  evidence: list of short strings (tools/sources used)

Allocation priorities (top down, fund in order):
  1. Movement (speed 16 baseline; adjust per Captain context)
  2. Weapons arming (fund what the Weapons Officer schedule needs)
  3. Shield reinforcement (when expected range ≤ 5 OR own damage > 30%)
  4. Battery charge (up to battery box count)
  5. Reserve (whatever remains)

Race power profile quick reference (CC-class baseline, undamaged):
- Federation: ~30 warp + 4 impulse + 4 APR + 5 batt ≈ 38 power.
  Photons cost 2/torpedo/arming-turn → 8 for full 4-photon arm.
- Klingon: ~30 warp + 5 impulse + 4 APR + 5 batt ≈ 39. Disruptor
  overload 2/arming-turn → 8 for 4-disruptor overload.
- Romulan: cloak costs 2/turn; plasma arming heavy (~5/torpedo).
- Gorn: plasma-S arming 7/torpedo/turn for 2 turns.
- Hydran: fusion 4/weapon, hellbore 6/weapon.
- Lyran: ESG charging 8 for saturated drop.
- ISC: PPD arming 10/turn.

Survival overrides:
- own_damage > 55%: prioritize shield_reinforcement, no weapon arming.
- own_energy < 20%: minimum movement only; charge batteries.

Calibration: confidence ≥ 0.7 only when ship_facts gave real power
totals AND a weapons_recommendation is in the context.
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


def build_default_engineer_tools(*, context_provider: Any) -> list[Any]:
    """Standard toolkit for the Engineer.

    Composes game_state.read, ship_facts.lookup, and rulebook.lookup.
    """
    from sfb.tools import (
        GameStateReadTool,
        RulebookLookupTool,
        ShipFactsLookupTool,
    )
    tools: list[Any] = [
        GameStateReadTool(context_provider=context_provider),
        ShipFactsLookupTool(),
    ]
    try:
        tools.append(RulebookLookupTool())
    except Exception as e:  # noqa: BLE001
        logger.debug("RulebookLookupTool unavailable: %s", e)
    return tools


class LLMEngineer:
    """LLM-backed Engineer. Falls back to heuristic on errors.

    Same two-path pattern as LLMTacticalOfficer and LLMWeaponsOfficer:
    direct chat when tools=None (backward compat); ToolCallingAgent when
    tools are wired (catalog + execution).
    """

    def __init__(
        self,
        *,
        client: Any | None = None,
        system_prompt: str = _DEFAULT_ENGINEER_SYSTEM,
        temperature: float = 0.3,
        max_tokens: int = 2000,
        tools: list[Any] | None = None,
        permissions: Any | None = None,
        fallback: HeuristicEngineer | None = None,
        dossier_base_dir: Path | str | None = None,
    ):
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
        self.fallback = fallback or HeuristicEngineer(
            dossier_base_dir=self._dossier_base_dir,
        )
        # If a DossierReadTool was injected into the tools list, point it
        # at our base_dir so the LLM agent sees the same dossiers as the
        # heuristic fallback. (DossierReadTool isn't in the default
        # Engineer toolkit, but callers may inject it.)
        if self._dossier_base_dir is not None and self.tools:
            from sfb.tools import DossierReadTool
            for tool in self.tools:
                if isinstance(tool, DossierReadTool):
                    tool.base_dir = self._dossier_base_dir
        self.last_raw_response: str | None = None
        self.last_reasoning_trace: str | None = None
        self.last_tool_calls: list[Any] = []

    def recommend(
        self,
        context: MatchupContext,
        *,
        opponent_prediction: OpponentPrediction | None = None,
        weapons_recommendation: WeaponsRecommendation | None = None,
    ) -> EnergyAllocation:
        user_prompt = self._render_prompt(
            context, opponent_prediction, weapons_recommendation,
        )
        try:
            raw = self._invoke_llm(user_prompt)
        except Exception as e:  # noqa: BLE001
            logger.warning("LLMEngineer LLM call failed: %s; using fallback", e)
            return self.fallback.recommend(
                context,
                opponent_prediction=opponent_prediction,
                weapons_recommendation=weapons_recommendation,
            )

        self.last_raw_response = raw

        try:
            parsed = _extract_json(raw)
        except (ValueError, json.JSONDecodeError) as e:
            logger.warning(
                "LLMEngineer JSON parse failed: %s; fallback. raw=%r",
                e, raw[:200],
            )
            return self.fallback.recommend(
                context,
                opponent_prediction=opponent_prediction,
                weapons_recommendation=weapons_recommendation,
            )

        return self._coerce(
            parsed, context, opponent_prediction, weapons_recommendation,
        )

    def _invoke_llm(self, user_prompt: str) -> str:
        if self.tools:
            from sfb.agent_runtime import ToolCallingAgent
            agent = ToolCallingAgent(
                role="engineer",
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

        response = self.client.chat(
            system=self.system_prompt,
            user=user_prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        self.last_reasoning_trace = getattr(response, "reasoning_content", None)
        return getattr(response, "content", None) or ""

    def _render_prompt(
        self,
        context: MatchupContext,
        opponent_prediction: OpponentPrediction | None,
        weapons_recommendation: WeaponsRecommendation | None,
    ) -> str:
        own_race = _canonical_race(context.own_ship)
        prediction_block = ""
        if opponent_prediction is not None:
            prediction_block = (
                f"\nTactical Officer prediction:\n"
                f"  doctrine: {opponent_prediction.opponent_doctrine}\n"
                f"  expected range: "
                f"{opponent_prediction.expected_engagement_range:.0f}\n"
            )
        weapons_block = ""
        if weapons_recommendation is not None:
            weapons_block = (
                f"\nWeapons Officer recommendation:\n"
                f"  engagement: {weapons_recommendation.weapons_engagement}\n"
                f"  target_shield: {weapons_recommendation.target_shield}\n"
                f"  fire_impulse: {weapons_recommendation.recommended_fire_impulse}\n"
                f"  E[damage]: {weapons_recommendation.expected_damage:.1f}\n"
            )
        return (
            f"Own ship: {context.own_ship} (race={own_race}).\n"
            f"Turn {context.current_turn} of {context.max_turns},"
            f" impulse {context.current_impulse}.\n"
            f"Own damage: {context.own_damage_pct:.0%},"
            f" own energy: {context.own_energy_pct:.0%}.\n"
            f"Initial range: {context.initial_range}.\n"
            f"{prediction_block}{weapons_block}"
            "\nRecommend an EAF allocation for this turn. JSON only."
        )

    def _coerce(
        self,
        parsed: dict[str, Any],
        context: MatchupContext,
        opponent_prediction: OpponentPrediction | None,
        weapons_recommendation: WeaponsRecommendation | None,
    ) -> EnergyAllocation:
        try:
            available = max(0, int(_pick(parsed, "available_power", default=30)))
            mv = max(0, int(_pick(parsed, "allocate_movement", default=16)))
            wa = max(0, int(_pick(parsed, "allocate_weapons_arming", default=0)))
            sr = max(0, int(_pick(parsed, "allocate_shield_reinforcement", default=0)))
            bc = max(0, int(_pick(parsed, "allocate_battery_charge", default=0)))
            rsv = max(0, int(_pick(parsed, "allocate_reserve", default=0)))

            # Clamp the sum so we never exceed available.
            allocated = mv + wa + sr + bc + rsv
            if allocated > available and allocated > 0:
                scale = available / allocated
                mv = int(mv * scale)
                wa = int(wa * scale)
                sr = int(sr * scale)
                bc = int(bc * scale)
                rsv = max(0, available - (mv + wa + sr + bc))

            speed = int(_pick(parsed, "recommended_speed", default=mv))
            speed = max(0, min(64, speed))

            armed_raw = _pick(parsed, "weapons_armed_this_turn", "weapons_armed", default=()) or ()
            armed = tuple(str(w) for w in armed_raw)

            confidence = float(_pick(parsed, "confidence", default=0.4))
            confidence = max(0.0, min(1.0, confidence))

            reasoning = str(_pick(parsed, "reasoning", default=""))[:500]
            evidence_raw = _pick(parsed, "evidence", "sources", default=()) or ()
            evidence = tuple(str(e) for e in evidence_raw)

            return EnergyAllocation(
                available_power=available,
                allocate_movement=mv,
                allocate_weapons_arming=wa,
                allocate_shield_reinforcement=sr,
                allocate_battery_charge=bc,
                allocate_reserve=rsv,
                recommended_speed=speed,
                weapons_armed_this_turn=armed,
                confidence=confidence,
                reasoning=reasoning,
                evidence=evidence,
            )
        except (TypeError, ValueError) as e:
            logger.warning(
                "LLMEngineer coercion failed: %s; fallback. parsed=%r", e, parsed,
            )
            return self.fallback.recommend(
                context,
                opponent_prediction=opponent_prediction,
                weapons_recommendation=weapons_recommendation,
            )
