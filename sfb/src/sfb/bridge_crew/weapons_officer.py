"""Weapons Officer — fire-schedule specialist.

Second bridge-crew specialist (ADR-149). The Weapons Officer's job is to
recommend a fire schedule: target shield, engagement type, peak fire
impulse, per-weapon commitments. It does not predict opponent behavior
(Tactical Officer) or synthesize the overall plan (Captain).

The heuristic version uses a race-typical weapons profile and calls the
deterministic Mizia DP optimizer. The LLM version drives the same
toolkit via ToolCallingAgent — ship_facts.lookup for authoritative
weapons, game_state.read for live state, mizia.optimize for the
schedule.

Output: `WeaponsRecommendation` carrying target_shield,
weapons_engagement, recommended_fire_impulse, expected_damage,
fire_schedule, confidence, reasoning, evidence.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from sfb.bridge_crew.tactical_officer import OpponentPrediction, _canonical_race
from sfb.mizia import (
    TrajectoryPoint,
    WeaponSpec,
    optimize_fire_schedule,
)
from sfb.strategist import MatchupContext

logger = logging.getLogger(__name__)


# ----- dossier thresholds (heuristic overlay) -----------------------------
#
# Calibrated against the same EWMA-decayed counts the TacticalOfficer reads.
# See sfb.bridge_crew.tactical_officer for the canonical _DOSSIER_* constants
# and the writer-side decay derivation. Thresholds here mirror that scale so
# Tactical + Weapons see the same opponent the same way.

_DOSSIER_PHOTON_ALPHA = 0.5
"""photon_overload_rate >= 0.5 — opponent leans on heavy alpha strikes.
At close range we tighten posture (defensive_only) so an alpha trade
isn't catastrophic; at long range we leave the schedule alone."""

_DOSSIER_DRONE_ACTIVE = 0.5
"""drone_usage_rate >= 0.5 — opponent fields drones consistently. Shift
weapons_engagement toward phaser_alpha so we retain point-defense
capacity instead of bottling phasers into an overload."""

_DOSSIER_FAVORED_SHIELD_OPPOSITE = {1: 4, 2: 5, 3: 6, 4: 1, 5: 2, 6: 3}
"""favored_shield_facing represents the shield the opponent presents when
receiving fire — the side they're WILLING to expose (reinforced, fresh,
or covering a damaged opposite facing). Targeting the OPPOSITE facing
hits the shield they're hiding and have not reinforced."""

_DOSSIER_MIN_GAMES_FOR_STATS = 1
"""Need at least this many games observed before letting stats override
race doctrine. Matches the TacticalOfficer threshold."""

_DOSSIER_RANGE_BIAS_WEIGHT = 0.5
"""When blending preferred_engagement_range_mean into the trajectory:
weight on dossier (0..1)."""

_DOSSIER_CLOSE_RANGE_THRESHOLD = 8.0
"""At expected_range <= this, alpha-strike opponents are within their
preferred engagement envelope and a defensive posture is warranted."""


# Engagement type enum — mirrors BriefRecord.weapons_engagement.
EngagementType = Literal[
    "phaser_alpha",
    "photon_overload",
    "disruptor_volley",
    "drone_swarm",
    "defensive_only",
    "hold_fire",
]


@dataclass(frozen=True)
class FireCommitmentSummary:
    """A single (weapon, impulse) commitment for the recommendation."""
    weapon: str
    impulse: int
    expected_damage: float


@dataclass(frozen=True)
class WeaponsRecommendation:
    """Weapons Officer's fire-schedule recommendation for the turn."""
    target_shield: int
    weapons_engagement: EngagementType
    recommended_fire_impulse: int
    expected_damage: float
    fire_schedule: tuple[FireCommitmentSummary, ...]
    confidence: float
    reasoning: str
    evidence: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not 1 <= self.target_shield <= 6:
            raise ValueError(f"target_shield must be 1-6, got {self.target_shield}")
        if not 1 <= self.recommended_fire_impulse <= 32:
            raise ValueError(
                f"recommended_fire_impulse must be 1-32, got {self.recommended_fire_impulse}"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0,1], got {self.confidence}")


# ----- Race weapon profiles (heuristic) -----------------------------------

# Simplified expected damage tables — coarse SFB doctrine, sufficient for
# the optimizer. Real per-roll E[damage] is in the rulebook D6/E tables;
# these approximations give the right ordinal recommendation in most
# matchups. Replace with ship_facts-derived tables once an SSD-backed
# weapons profile is wired in.
_PHOTON_STD = {0: 2.7, 4: 2.7, 8: 2.7, 12: 2.7, 18: 2.7, 24: 2.0, 30: 1.3}
_PHOTON_OVERLOAD = {0: 6.0, 2: 6.0, 4: 5.0, 6: 4.0, 8: 3.0}
_DISRUPTOR_STD = {0: 3.0, 4: 3.0, 8: 2.5, 14: 2.0, 22: 1.0}
_DISRUPTOR_OVERLOAD = {0: 5.0, 2: 5.0, 4: 4.0, 6: 3.5, 8: 2.5}
_PHASER_1_FA = {0: 8.0, 1: 7.0, 2: 6.0, 4: 4.5, 8: 3.0, 15: 1.5, 25: 0.5}
_PHASER_3 = {0: 4.0, 1: 3.5, 2: 3.0, 3: 2.5, 5: 1.5}
_PLASMA_S = {0: 18.0, 2: 16.0, 4: 12.0, 8: 6.0, 14: 3.0, 22: 1.0}
_PLASMA_F = {0: 8.0, 2: 7.0, 4: 5.0, 6: 3.0, 8: 1.5}
_FUSION = {0: 12.0, 1: 11.0, 2: 9.0, 3: 6.0, 4: 3.0}
_HELLBORE = {0: 2.0, 4: 3.0, 8: 4.0, 12: 3.5, 16: 3.0, 22: 2.0, 30: 1.5}
_PPD = {0: 4.0, 4: 4.0, 8: 4.0, 12: 3.5, 18: 2.5}
_DRONE = {0: 6.0, 4: 6.0, 8: 6.0, 12: 6.0, 18: 5.0, 22: 4.0}


def _weapons(name: str, table: dict[int, float], *, count: int, can_overload: bool = False) -> list[WeaponSpec]:
    return [
        WeaponSpec(
            name=f"{name}_{i + 1}",
            expected_damage_by_range=table,
            can_overload=can_overload,
        )
        for i in range(count)
    ]


# Race → list[WeaponSpec] for the canonical CC-class hull.
# Switch on engagement_type later: overload variants vs standard.
_RACE_WEAPONS_STD: dict[str, list[WeaponSpec]] = {
    "federation": (
        _weapons("photon", _PHOTON_STD, count=4, can_overload=True)
        + _weapons("phaser1", _PHASER_1_FA, count=6)
        + _weapons("phaser3", _PHASER_3, count=2)
    ),
    "klingon": (
        _weapons("disruptor", _DISRUPTOR_STD, count=4, can_overload=True)
        + _weapons("phaser1", _PHASER_1_FA, count=6)
        + _weapons("phaser3", _PHASER_3, count=2)
    ),
    "romulan": (
        [WeaponSpec(name="plasma_r", expected_damage_by_range=_PLASMA_S)]
        + _weapons("plasma_f", _PLASMA_F, count=2)
        + _weapons("phaser1", _PHASER_1_FA, count=4)
        + _weapons("phaser3", _PHASER_3, count=2)
    ),
    "gorn": (
        _weapons("plasma_s", _PLASMA_S, count=2)
        + _weapons("phaser1", _PHASER_1_FA, count=8)
    ),
    "hydran": (
        _weapons("fusion", _FUSION, count=2)
        + _weapons("hellbore", _HELLBORE, count=2)
        + _weapons("phaser1", _PHASER_1_FA, count=4)
    ),
    "lyran": (
        _weapons("disruptor", _DISRUPTOR_STD, count=2, can_overload=True)
        + _weapons("phaser1", _PHASER_1_FA, count=6)
        + _weapons("phaser3", _PHASER_3, count=2)
    ),
    "tholian": (
        _weapons("phaser1", _PHASER_1_FA, count=8)
        + _weapons("phaser3", _PHASER_3, count=4)
    ),
    "isc": (
        [WeaponSpec(name="ppd", expected_damage_by_range=_PPD)]
        + _weapons("phaser1", _PHASER_1_FA, count=6)
        + _weapons("phaser3", _PHASER_3, count=2)
    ),
    "kzinti": (
        _weapons("drone", _DRONE, count=6)
        + _weapons("phaser1", _PHASER_1_FA, count=4)
        + _weapons("phaser3", _PHASER_3, count=4)
    ),
    "orion": (
        _weapons("phaser1", _PHASER_1_FA, count=6)
        + _weapons("phaser3", _PHASER_3, count=2)
    ),
}

# Overload variants for the heavy-direct-fire races.
_RACE_WEAPONS_OVERLOAD: dict[str, list[WeaponSpec]] = {
    "federation": (
        _weapons("photon_overload", _PHOTON_OVERLOAD, count=4)
        + _weapons("phaser1", _PHASER_1_FA, count=6)
        + _weapons("phaser3", _PHASER_3, count=2)
    ),
    "klingon": (
        _weapons("disruptor_overload", _DISRUPTOR_OVERLOAD, count=4)
        + _weapons("phaser1", _PHASER_1_FA, count=6)
        + _weapons("phaser3", _PHASER_3, count=2)
    ),
    "lyran": (
        _weapons("disruptor_overload", _DISRUPTOR_OVERLOAD, count=2)
        + _weapons("phaser1", _PHASER_1_FA, count=6)
        + _weapons("phaser3", _PHASER_3, count=2)
    ),
}


_RACE_ENGAGEMENT_CLOSE: dict[str, EngagementType] = {
    "federation": "photon_overload",
    "klingon": "disruptor_volley",
    "lyran": "disruptor_volley",
    "romulan": "phaser_alpha",
    "gorn": "phaser_alpha",
    "hydran": "phaser_alpha",
    "tholian": "phaser_alpha",
    "isc": "phaser_alpha",
    "kzinti": "drone_swarm",
    "orion": "phaser_alpha",
}


def _race_weapons(race: str, *, engagement: EngagementType) -> list[WeaponSpec]:
    if engagement in ("photon_overload", "disruptor_volley"):
        profile = _RACE_WEAPONS_OVERLOAD.get(race)
        if profile is not None:
            return list(profile)
    return list(_RACE_WEAPONS_STD.get(race, _RACE_WEAPONS_STD["federation"]))


def _make_trajectory(
    *,
    initial_range: float,
    target_range: float,
    impulses: int = 16,
) -> list[TrajectoryPoint]:
    """Linear-interpolated approach from initial_range → target_range."""
    if impulses < 2:
        impulses = 2
    points: list[TrajectoryPoint] = []
    for i in range(1, impulses + 1):
        t = (i - 1) / (impulses - 1)
        r = initial_range + (target_range - initial_range) * t
        points.append(TrajectoryPoint(
            impulse=i,
            range_to_enemy=max(0, int(round(r))),
            target_in_arc=True,
        ))
    return points


# ----- Heuristic version --------------------------------------------------

class HeuristicWeaponsOfficer:
    """Race-typical weapons + Mizia DP. No LLM, no tool calls.

    Phase 1 MVP and deterministic fallback for LLMWeaponsOfficer.

    When `dossier_base_dir` is supplied, recommend() will opportunistically
    read the opponent's `Dossier` (if one exists) and overlay behavioral
    biases on the fire plan — target the shield they hide (not the one
    they present), shift posture against alpha-strike opponents, bias
    engagement range to where they actually fight, and add point-defense
    capacity against drone-heavy foes. With no dossier or no base_dir,
    behavior is identical to the race-only path.
    """

    def __init__(
        self,
        *,
        variance_weight: float = 0.4,
        max_staggered_impulses: int = 4,
        impulses_to_consider: int = 16,
        dossier_base_dir: Path | str | None = None,
    ):
        self.variance_weight = variance_weight
        self.max_staggered_impulses = max_staggered_impulses
        self.impulses_to_consider = impulses_to_consider
        self._dossier_base_dir = (
            Path(dossier_base_dir) if dossier_base_dir else None
        )

    def recommend(
        self,
        context: MatchupContext,
        *,
        opponent_prediction: OpponentPrediction | None = None,
    ) -> WeaponsRecommendation:
        race = _canonical_race(context.own_ship)
        evidence: list[str] = [f"race-doctrine:{race}"]

        # Survival overrides — defensive before fire-planning. These
        # pre-empt the dossier overlay: own ship is in survival mode and
        # the opponent's normal doctrine no longer governs our response.
        if context.own_damage_pct > 0.55:
            evidence.append(f"own-damage:{context.own_damage_pct:.0%}")
            return WeaponsRecommendation(
                target_shield=4,
                weapons_engagement="defensive_only",
                recommended_fire_impulse=20,
                expected_damage=0.0,
                fire_schedule=(),
                confidence=0.7,
                reasoning=(
                    f"own damage {context.own_damage_pct:.0%} > 55% — "
                    "defensive_only; preserve hull"
                ),
                evidence=tuple(evidence),
            )

        if context.own_energy_pct < 0.20:
            evidence.append(f"own-energy:{context.own_energy_pct:.0%}")
            return WeaponsRecommendation(
                target_shield=4,
                weapons_engagement="hold_fire",
                recommended_fire_impulse=20,
                expected_damage=0.0,
                fire_schedule=(),
                confidence=0.7,
                reasoning=(
                    f"own energy {context.own_energy_pct:.0%} < 20% — "
                    "hold_fire; recharge"
                ),
                evidence=tuple(evidence),
            )

        # Decide engagement type from race + expected range.
        expected_range = (
            opponent_prediction.expected_engagement_range
            if opponent_prediction is not None
            else 8.0
        )
        if opponent_prediction is not None:
            evidence.append("tactical-officer:opponent_prediction")

        # Opportunistically load the opponent dossier before trajectory
        # generation so range bias feeds into Mizia. Returns None if no
        # dossier configured / on disk / usable.
        dossier_stats = self._maybe_load_dossier_stats(context)

        # (1) Range bias from dossier — blend before building trajectory.
        if (
            dossier_stats is not None
            and dossier_stats.preferred_engagement_range_mean is not None
        ):
            w = _DOSSIER_RANGE_BIAS_WEIGHT
            blended = (
                (1 - w) * expected_range
                + w * dossier_stats.preferred_engagement_range_mean
            )
            evidence.append(
                f"dossier:range_mean="
                f"{dossier_stats.preferred_engagement_range_mean:.1f}"
            )
            expected_range = blended

        if expected_range <= 8.0:
            engagement = _RACE_ENGAGEMENT_CLOSE.get(race, "phaser_alpha")
        else:
            engagement = "phaser_alpha"  # standoff: phaser doctrine
            if race == "kzinti":
                engagement = "drone_swarm"

        # (2) Engagement-type overlays from dossier.
        if dossier_stats is not None:
            # Alpha-strike opponent + close engagement → tighten to
            # defensive_only. At long range their alpha won't reach us,
            # so leave the schedule intact.
            if (
                dossier_stats.photon_overload_rate >= _DOSSIER_PHOTON_ALPHA
                and expected_range <= _DOSSIER_CLOSE_RANGE_THRESHOLD
            ):
                evidence.append(
                    f"dossier:photon_overload_rate="
                    f"{dossier_stats.photon_overload_rate:.2f}"
                )
                engagement = "defensive_only"

            # Drone-heavy opponent → ensure we hold phaser-1 capacity
            # for point defense rather than burning it in an overload.
            if dossier_stats.drone_usage_rate >= _DOSSIER_DRONE_ACTIVE:
                evidence.append(
                    f"dossier:drone_usage_rate="
                    f"{dossier_stats.drone_usage_rate:.2f}"
                )
                if engagement in ("photon_overload", "disruptor_volley"):
                    engagement = "phaser_alpha"

        weapons = _race_weapons(race, engagement=engagement)
        initial_range = (
            context.initial_range if context.initial_range is not None else 15.0
        )
        trajectory = _make_trajectory(
            initial_range=initial_range,
            target_range=expected_range,
            impulses=self.impulses_to_consider,
        )

        # Pick a target shield — neutral default #4 (forward usually #1).
        target_shield = 4
        # (3) Dossier shield-facing overlay: if the opponent reliably
        # presents a particular shield (reinforced / fresh), target the
        # OPPOSITE side — the facing they're hiding and have not buffed.
        if (
            dossier_stats is not None
            and dossier_stats.favored_shield_facing is not None
            and dossier_stats.favored_shield_facing in _DOSSIER_FAVORED_SHIELD_OPPOSITE
        ):
            target_shield = _DOSSIER_FAVORED_SHIELD_OPPOSITE[
                dossier_stats.favored_shield_facing
            ]
            evidence.append(
                f"dossier:favored_shield={dossier_stats.favored_shield_facing}"
                f"->target={target_shield}"
            )

        # Defensive postures don't actually fire — skip Mizia and emit
        # a zero-damage schedule with the dossier-informed reasoning.
        if engagement == "defensive_only":
            evidence.append(f"dossier:games_observed={dossier_stats.games_observed}")
            # Confidence ramp from dossier observations, capped at +0.10.
            base_conf = 0.55 + (0.10 if opponent_prediction is not None else 0.0)
            games_bonus = min(0.02 * dossier_stats.games_observed, 0.10)
            confidence = min(base_conf + games_bonus, 0.85)
            return WeaponsRecommendation(
                target_shield=target_shield,
                weapons_engagement="defensive_only",
                recommended_fire_impulse=20,
                expected_damage=0.0,
                fire_schedule=(),
                confidence=confidence,
                reasoning=(
                    f"{race}: dossier flags alpha-strike opponent at close "
                    f"range — defensive_only to absorb the trade"
                ),
                evidence=tuple(evidence),
            )

        schedule = optimize_fire_schedule(
            weapons,
            trajectory,
            target_shield=target_shield,
            variance_weight=self.variance_weight,
            max_staggered_impulses=self.max_staggered_impulses,
        )
        evidence.append("mizia.optimize")

        # Peak fire impulse: the modal impulse in the schedule.
        impulses = [c.impulse for c in schedule.commitments]
        peak_impulse = max(set(impulses), key=impulses.count) if impulses else 12

        confidence = 0.55 + (0.10 if opponent_prediction is not None else 0.0)
        # (4) Confidence ramp from games_observed (capped at +0.10).
        if dossier_stats is not None:
            games_bonus = min(0.02 * dossier_stats.games_observed, 0.10)
            confidence += games_bonus
            evidence.append(
                f"dossier:games_observed={dossier_stats.games_observed}"
            )
        confidence = min(confidence, 0.92)

        return WeaponsRecommendation(
            target_shield=target_shield,
            weapons_engagement=engagement,
            recommended_fire_impulse=peak_impulse,
            expected_damage=schedule.total_expected_damage,
            fire_schedule=tuple(
                FireCommitmentSummary(
                    weapon=c.weapon,
                    impulse=c.impulse,
                    expected_damage=c.expected_damage,
                )
                for c in schedule.commitments
            ),
            confidence=confidence,
            reasoning=(
                f"{race} {engagement} at expected range ~{expected_range:.0f}; "
                f"Mizia E[dmg]={schedule.total_expected_damage:.1f} across "
                f"{schedule.distinct_impulses} impulses"
            ),
            evidence=tuple(evidence),
        )

    # ----- dossier overlay ----------------------------------------------

    def _maybe_load_dossier_stats(self, context: MatchupContext) -> Any:
        """Load opponent BehavioralStats if a dossier exists, else None.

        Opportunistic — any failure (no base_dir, no player_id, dossier
        missing, file unreadable, games_observed below threshold)
        returns None and lets the caller proceed with race-only logic.
        Disk reads must never break fire planning.
        """
        if self._dossier_base_dir is None or context.opponent_player_id is None:
            return None

        try:
            from sfb.dossier import DossierStore
            store = DossierStore(
                context.opponent_player_id,
                base_dir=self._dossier_base_dir,
            )
            if not store.dossier_path.exists():
                return None
            dossier = store.load_dossier()
        except Exception as e:  # noqa: BLE001 — defensive
            logger.debug(
                "WeaponsOfficer dossier load failed for %s: %s",
                context.opponent_player_id, e,
            )
            return None

        stats = dossier.stats
        if stats.games_observed < _DOSSIER_MIN_GAMES_FOR_STATS:
            return None
        return stats


# ----- LLM version --------------------------------------------------------

_DEFAULT_WEAPONS_OFFICER_SYSTEM = """You are the Weapons Officer — a specialist
on fire scheduling aboard a Star Fleet Battles ship. Your sole job is to
recommend a fire schedule: target shield, engagement type, peak fire
impulse, per-weapon commitments. You do not predict opponent behavior
(Tactical Officer) or synthesize the overall plan (Captain).

Output ONLY a JSON object with these fields:
  target_shield: integer 1-6
  weapons_engagement: one of "phaser_alpha" | "photon_overload"
    | "disruptor_volley" | "drone_swarm" | "defensive_only" | "hold_fire"
  recommended_fire_impulse: integer 1-32
  expected_damage: float (total E[damage] on the target shield facing)
  fire_schedule: list of {weapon, impulse, expected_damage} (optional)
  confidence: float in [0, 1]
  reasoning: ≤ 50 words
  evidence: list of short strings (tools/sources used)

Race fire doctrine quick reference:
- Federation: 4 photon (overload at range ≤ 8) + 6 phaser-1 + 2 phaser-3.
  Peak fire impulse 12-14 at engagement range 8.
- Klingon: 4 disruptor (overload at range ≤ 8) + 6 phaser-1 + 2 phaser-3.
  Aggressive close-in.
- Romulan: plasma-R + plasma-F + phasers; arming-turn locked.
- Gorn: plasma-S anchored fire + phaser-1 sweep.
- Hydran: fusion (range ≤ 3) OR hellbore (long-range indirect).
- Lyran: disruptor + ESG close-in.
- Tholian: web caster + phasers; area denial.
- ISC: PPD multi-impulse beam.
- Kzinti: drone swarm + phaser-3 backup, kite from range 12-22.

Survival overrides — apply BEFORE fire planning:
- own damage > 55%: recommend "defensive_only"
- own energy < 20%: recommend "hold_fire"

Calibration: confidence 0.7+ ONLY when ship_facts gave real weapons SSD
AND mizia.optimize produced a clean schedule. Otherwise ≤ 0.5.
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


def build_default_weapons_officer_tools(
    *, context_provider: Any,
) -> list[Any]:
    """Standard toolkit for the Weapons Officer.

    Composes game_state.read, ship_facts.lookup/compare, mizia.optimize,
    and rulebook.lookup (when available).
    """
    from sfb.tools import (
        BattleComputerTool,
        GameStateReadTool,
        MiziaOptimizeTool,
        RulebookLookupTool,
        ShipFactsCompareTool,
        ShipFactsLookupTool,
    )
    tools: list[Any] = [
        GameStateReadTool(context_provider=context_provider),
        ShipFactsLookupTool(),
        ShipFactsCompareTool(),
        MiziaOptimizeTool(),
    ]
    try:
        tools.append(RulebookLookupTool())
    except Exception as e:  # noqa: BLE001
        logger.debug("RulebookLookupTool unavailable: %s", e)
    # battle_computer.run gives the Weapons Officer Monte Carlo access
    # for comparing target-shield + engagement-type alternatives.
    try:
        from sfb.tools import heuristic_mock_simulator
        tools.append(BattleComputerTool(simulator=heuristic_mock_simulator))
    except Exception as e:  # noqa: BLE001
        logger.debug("BattleComputerTool unavailable: %s", e)
    return tools


_VALID_ENGAGEMENTS = {
    "phaser_alpha", "photon_overload", "disruptor_volley",
    "drone_swarm", "defensive_only", "hold_fire",
}


class LLMWeaponsOfficer:
    """LLM-backed Weapons Officer. Falls back to heuristic on errors.

    Two execution paths — same pattern as LLMTacticalOfficer:

    - tools is None or empty → direct `client.chat(...)` call.
    - tools provided → wraps `ToolCallingAgent` so the tool catalog is
      auto-injected into the system prompt AND mizia.optimize +
      ship_facts.lookup + game_state.read execute against real tools.

    Permission gating: pass `permissions=weapons_officer_permissions()`
    to restrict the agent to the role's authorized tools.
    """

    def __init__(
        self,
        *,
        client: Any | None = None,
        system_prompt: str = _DEFAULT_WEAPONS_OFFICER_SYSTEM,
        temperature: float = 0.3,
        max_tokens: int = 2000,
        tools: list[Any] | None = None,
        permissions: Any | None = None,
        fallback: HeuristicWeaponsOfficer | None = None,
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
        self.fallback = fallback or HeuristicWeaponsOfficer(
            dossier_base_dir=self._dossier_base_dir,
        )
        # If a DossierReadTool was injected into the tools list, point it
        # at our base_dir so the LLM agent sees the same dossiers as the
        # heuristic fallback.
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
    ) -> WeaponsRecommendation:
        user_prompt = self._render_prompt(context, opponent_prediction)
        try:
            raw = self._invoke_llm(user_prompt)
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "LLMWeaponsOfficer LLM call failed: %s; using fallback", e,
            )
            return self.fallback.recommend(
                context, opponent_prediction=opponent_prediction,
            )

        self.last_raw_response = raw

        try:
            parsed = _extract_json(raw)
        except (ValueError, json.JSONDecodeError) as e:
            logger.warning(
                "LLMWeaponsOfficer JSON parse failed: %s; fallback. raw=%r",
                e, raw[:200],
            )
            return self.fallback.recommend(
                context, opponent_prediction=opponent_prediction,
            )

        return self._coerce(parsed, context, opponent_prediction)

    def _invoke_llm(self, user_prompt: str) -> str:
        if self.tools:
            from sfb.agent_runtime import ToolCallingAgent
            agent = ToolCallingAgent(
                role="weapons_officer",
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
    ) -> str:
        own_race = _canonical_race(context.own_ship)
        opp_race = _canonical_race(context.opponent_ship)
        prediction_block = ""
        if opponent_prediction is not None:
            prediction_block = (
                f"\nTactical Officer prediction:\n"
                f"  doctrine: {opponent_prediction.opponent_doctrine}\n"
                f"  expected engagement range: "
                f"{opponent_prediction.expected_engagement_range:.0f}\n"
                f"  confidence: {opponent_prediction.confidence:.2f}\n"
                f"  reasoning: {opponent_prediction.reasoning}\n"
            )
        return (
            f"Matchup: own={context.own_ship} (race={own_race}) vs"
            f" opponent={context.opponent_ship} (race={opp_race}).\n"
            f"Turn {context.current_turn} of {context.max_turns},"
            f" impulse {context.current_impulse}.\n"
            f"Scenario: {context.scenario_type}.\n"
            f"Own damage: {context.own_damage_pct:.0%},"
            f" opponent damage: {context.opponent_damage_pct:.0%}.\n"
            f"Own energy: {context.own_energy_pct:.0%}.\n"
            f"Initial range: {context.initial_range}.\n"
            f"{prediction_block}"
            "\nRecommend a fire schedule for this turn. JSON only."
        )

    def _coerce(
        self,
        parsed: dict[str, Any],
        context: MatchupContext,
        opponent_prediction: OpponentPrediction | None,
    ) -> WeaponsRecommendation:
        try:
            target_shield = int(_pick(parsed, "target_shield", default=4))
            target_shield = max(1, min(6, target_shield))

            engagement_raw = str(_pick(
                parsed, "weapons_engagement", "engagement",
                default="phaser_alpha",
            ))
            engagement: EngagementType = (
                engagement_raw if engagement_raw in _VALID_ENGAGEMENTS
                else "phaser_alpha"
            )

            fire_impulse = int(_pick(
                parsed, "recommended_fire_impulse", "fire_impulse", default=12,
            ))
            fire_impulse = max(1, min(32, fire_impulse))

            expected_damage = float(_pick(
                parsed, "expected_damage", "total_expected_damage", default=0.0,
            ))

            schedule_raw = _pick(parsed, "fire_schedule", "schedule", default=()) or ()
            schedule: list[FireCommitmentSummary] = []
            for entry in schedule_raw:
                if not isinstance(entry, dict):
                    continue
                try:
                    schedule.append(FireCommitmentSummary(
                        weapon=str(entry.get("weapon", "")),
                        impulse=int(entry.get("impulse", fire_impulse)),
                        expected_damage=float(entry.get("expected_damage", 0.0)),
                    ))
                except (TypeError, ValueError):
                    continue

            confidence = float(_pick(parsed, "confidence", default=0.4))
            confidence = max(0.0, min(1.0, confidence))

            reasoning = str(_pick(parsed, "reasoning", default=""))[:500]
            evidence_raw = _pick(parsed, "evidence", "sources", default=()) or ()
            evidence = tuple(str(e) for e in evidence_raw)

            return WeaponsRecommendation(
                target_shield=target_shield,
                weapons_engagement=engagement,
                recommended_fire_impulse=fire_impulse,
                expected_damage=expected_damage,
                fire_schedule=tuple(schedule),
                confidence=confidence,
                reasoning=reasoning,
                evidence=evidence,
            )
        except (TypeError, ValueError) as e:
            logger.warning(
                "LLMWeaponsOfficer field coercion failed: %s; fallback. parsed=%r",
                e, parsed,
            )
            return self.fallback.recommend(
                context, opponent_prediction=opponent_prediction,
            )
