"""Movement evaluator — first consumer of the COA tactical evaluator.

Given the scored enemy COA set + the own ship's reachable end-of-turn states,
score each candidate own-movement (first action of the impulse procedure) by
its expected outcome marginalized over the enemy COA distribution:

    outcome(own_coa, enemy_coa) = damage_dealt - asymmetry × damage_taken
    E[outcome | own_first_action] =
        max_over_own_coas_with_that_first_action(
            sum_over_enemy_coas( enemy_coa.prior × outcome(own_coa, enemy_coa) )
        )

Output compressed to 3 scalars for obs slots [184:187]:
    top_action_id           — RL action index of the best first movement
    top_action_score        — normalized expected outcome [-1, 1]
    expected_damage_delta   — net expected damage at end of turn (damage_dealt - damage_taken)

The first action of a multi-impulse move sequence is what the policy can
actually commit to right now; subsequent impulse decisions are re-evaluated
each impulse. The MAX inside the per-action group reflects "if I commit to
this first action, what's the best I can do across follow-ups."
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from sfb.ml.coa.enumerator import enumerate_enemy_coas
from sfb.ml.coa.scorer import score_coas
from sfb.ml.coa.types import COA
from sfb.ml.engagement_geometry import (
    _bearing_int,
    _hex_distance,
    _total_fireable_damage,
)
from sfb.protocol.game_protocol import ActionType

# Damage asymmetry: taking damage is worth more (in absolute terms) than
# dealing it. Matches SHAPINGConfig.damage_taken_per_pt / damage_dealt_per_pt
# ratio of ~0.020/0.030 = 0.667... applied here as a multiplier on the
# damage-taken side so the evaluator prefers move sequences that minimize
# damage taken even at slight cost to damage dealt.
DEFAULT_DAMAGE_ASYMMETRY = 1.5

# Score normalization range. Expected outcomes commonly fall in [-20, +20]
# net damage points for tournament cruisers; this is the divisor used to
# squash to [-1, 1] before writing to the obs slot.
SCORE_NORMALIZATION_PTS = 20.0


# Movement actions we score. Other actions (HET, BREAK_TO_ZERO,
# ZERO_ENERGY_TURN, etc.) are emergency / special and not produced by
# the rule-based enumerator's default plan space, so they don't appear
# as `first_action` of any own COA.
_SCORABLE_FIRST_ACTIONS: tuple[ActionType, ...] = (
    ActionType.MOVE_FORWARD,
    ActionType.TURN_LEFT,
    ActionType.TURN_RIGHT,
    ActionType.SIDESLIP_LEFT,
    ActionType.SIDESLIP_RIGHT,
)


# ---------------------------------------------------------------------------
# Public output dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=False)
class MovementEvalResult:
    """Output of `evaluate_movement(...)`.

    The first three fields are what gets stuffed into the obs vector
    (obs slots [184:187] per ADR-148 Phase 1.4 wiring).
    """

    top_action_id: int                  # RL action enum-int (ActionType.value); -1 if no plan
    top_action_score: float             # normalized [-1, 1]
    expected_damage_delta: float        # raw damage_dealt - damage_taken (NOT normalized)

    # Diagnostics — not in obs, useful for debugging / introspection.
    top_action: Optional[ActionType] = None
    per_action_scores: dict = None      # {ActionType: normalized score}
    n_own_coas: int = 0
    n_enemy_coas: int = 0
    notes: str = ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def evaluate_movement(
    state: Any,
    own_ship_id: str,
    enemy_ship_id: str,
    *,
    damage_asymmetry: float = DEFAULT_DAMAGE_ASYMMETRY,
    score_normalization: float = SCORE_NORMALIZATION_PTS,
    horizon_impulses: int = 32,
) -> MovementEvalResult:
    """Score the policy's movement options against the scored enemy COA set.

    Args:
        state: GameState. Not mutated.
        own_ship_id: Ship id of the planning agent.
        enemy_ship_id: Opposing ship id.
        damage_asymmetry: Multiplier on damage taken (1.5 = take-damage
            is 1.5× as costly as deal-damage). Default matches the
            asymmetry in `SHAPINGConfig.damage_taken_per_pt / damage_dealt_per_pt`.
        score_normalization: Net damage points (in absolute value) that
            map to a normalized score of 1.0. Default 20 pts ≈ a Federation
            CC alpha strike at optimal range.
        horizon_impulses: How far ahead to enumerate. Default 32 = full turn.

    Returns:
        :class:`MovementEvalResult` ready for obs-slot consumption.
    """
    own_snap = state.ships[own_ship_id]
    enemy_snap = state.ships[enemy_ship_id]

    # Trivial guard — ships destroyed have no movement to score.
    if getattr(own_snap, "is_destroyed", False) or getattr(enemy_snap, "is_destroyed", False):
        return MovementEvalResult(
            top_action_id=-1,
            top_action_score=0.0,
            expected_damage_delta=0.0,
            top_action=None,
            per_action_scores={},
            n_own_coas=0,
            n_enemy_coas=0,
            notes="ship destroyed — no plan to score",
        )

    # 1. Enumerate enemy COA set (full plan space).
    enemy_coas = enumerate_enemy_coas(state, enemy_ship_id, own_ship_id, horizon_impulses)
    if not enemy_coas:
        return _empty_result("enemy COA enumerator returned 0 COAs")

    # 2. Score the enemy COAs (priors sum to 1).
    scored_enemy = score_coas(enemy_coas, state, enemy_ship_id, own_ship_id)

    # 3. Enumerate OWN ship's reachable states, then filter to actions at
    #    the own ship's committed speed and an EAF posture that matches
    #    the speed-band the ship is already in. Movement-time the EAF is
    #    fixed (committed at start-of-turn), so posture is not a degree
    #    of freedom for THIS decision — just a filter on the enumerated
    #    plans.
    own_speed = int(getattr(own_snap, "speed", 0))
    own_coas_all = enumerate_enemy_coas(state, own_ship_id, enemy_ship_id, horizon_impulses)
    own_coas = [c for c in own_coas_all if c.speed == own_speed]
    if not own_coas:
        # Fallback: if no plan matched the exact speed (e.g. speed-fraction
        # discretization missed it), keep the closest-speed plans.
        if own_coas_all:
            closest_speed = min(own_coas_all, key=lambda c: abs(c.speed - own_speed)).speed
            own_coas = [c for c in own_coas_all if c.speed == closest_speed]
        if not own_coas:
            return _empty_result("own COA enumerator returned 0 plans at any speed")

    # 4. Cross-product scoring.
    own_weapons = list(getattr(own_snap, "weapons_detail", []) or [])
    enemy_weapons = list(getattr(enemy_snap, "weapons_detail", []) or [])
    current_turn = int(state.clock.turn)

    # Group own COAs by their first action. Each group is a candidate
    # for `top_action`.
    by_first_action: dict[ActionType, list[COA]] = {}
    for own_coa in own_coas:
        if not own_coa.move_sequence:
            continue
        first = own_coa.move_sequence[0]
        if first not in _SCORABLE_FIRST_ACTIONS:
            continue
        by_first_action.setdefault(first, []).append(own_coa)

    if not by_first_action:
        return _empty_result("no scorable first-action groups across own COAs")

    per_action_raw: dict[ActionType, float] = {}     # damage_dealt - damage_taken
    per_action_normalized: dict[ActionType, float] = {}

    for first_action, candidates in by_first_action.items():
        # For each candidate plan starting with first_action, compute
        # the expected outcome marginalized over enemy COAs. Then take
        # max across candidates (best follow-up the policy could choose).
        best_raw_delta = -1e18
        for own_coa in candidates:
            raw_delta = 0.0
            for scored in scored_enemy:
                damage_dealt, damage_taken = _outcome(
                    own_coa=own_coa,
                    enemy_coa=scored.coa,
                    own_weapons=own_weapons,
                    enemy_weapons=enemy_weapons,
                    current_turn=current_turn,
                )
                outcome_pts = damage_dealt - damage_asymmetry * damage_taken
                raw_delta += scored.prior * outcome_pts
            if raw_delta > best_raw_delta:
                best_raw_delta = raw_delta

        per_action_raw[first_action] = best_raw_delta
        per_action_normalized[first_action] = max(
            -1.0, min(1.0, best_raw_delta / max(score_normalization, 1e-6))
        )

    # 5. Pick winner.
    top_action = max(per_action_normalized, key=per_action_normalized.get)
    return MovementEvalResult(
        top_action_id=int(top_action.value),
        top_action_score=float(per_action_normalized[top_action]),
        expected_damage_delta=float(per_action_raw[top_action]),
        top_action=top_action,
        per_action_scores=per_action_normalized,
        n_own_coas=len(own_coas),
        n_enemy_coas=len(scored_enemy),
        notes=f"speed={own_speed} groups={len(by_first_action)}",
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _outcome(
    *,
    own_coa: COA,
    enemy_coa: COA,
    own_weapons: list,
    enemy_weapons: list,
    current_turn: int,
) -> tuple[float, float]:
    """Compute (damage_dealt, damage_taken) at the joint end-of-turn state.

    Both values are expected damage in raw points, before any asymmetry
    weighting. Uses the existing `_total_fireable_damage` helper from
    engagement_geometry so weapon-arc + range + reload logic stays in
    one place.
    """
    own_q, own_r = own_coa.end_position
    enemy_q, enemy_r = enemy_coa.end_position

    range_val = _hex_distance(own_q, own_r, enemy_q, enemy_r)
    if range_val < 1:
        # Same-hex is illegal in SFB but enumerator dedup keys can land
        # here in degenerate cases; treat as no engagement.
        return 0.0, 0.0

    own_to_enemy_bearing = _bearing_int(own_q, own_r, enemy_q, enemy_r)
    enemy_to_own_bearing = _bearing_int(enemy_q, enemy_r, own_q, own_r)

    damage_dealt = _total_fireable_damage(
        own_weapons,
        current_turn=current_turn,
        range_val=range_val,
        facing=int(own_coa.end_facing),
        bearing=own_to_enemy_bearing,
    )
    damage_taken = _total_fireable_damage(
        enemy_weapons,
        current_turn=current_turn,
        range_val=range_val,
        facing=int(enemy_coa.end_facing),
        bearing=enemy_to_own_bearing,
    )

    return damage_dealt, damage_taken


def _empty_result(notes: str) -> MovementEvalResult:
    return MovementEvalResult(
        top_action_id=-1,
        top_action_score=0.0,
        expected_damage_delta=0.0,
        top_action=None,
        per_action_scores={},
        n_own_coas=0,
        n_enemy_coas=0,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    from sfb.scenario.setup import load_scenario, setup_game_from_scenario

    scenario = load_scenario("1")
    state = setup_game_from_scenario(scenario)

    ship_ids = list(state.ships.keys())
    assert len(ship_ids) >= 2, "scenario should have ≥2 ships"
    own_id, enemy_id = ship_ids[0], ship_ids[1]
    print(f"own={own_id} enemy={enemy_id}")
    print(f"own speed={state.ships[own_id].speed} facing={state.ships[own_id].facing}")
    print(f"enemy speed={state.ships[enemy_id].speed} facing={state.ships[enemy_id].facing}")

    result = evaluate_movement(state, own_ship_id=own_id, enemy_ship_id=enemy_id)
    print("\nMovementEvalResult:")
    print(f"  top_action_id    = {result.top_action_id}")
    print(f"  top_action       = {result.top_action}")
    print(f"  top_action_score = {result.top_action_score:+.3f}")
    print(f"  expected_dmg_delta = {result.expected_damage_delta:+.2f} pts")
    print(f"  n_own_coas       = {result.n_own_coas}")
    print(f"  n_enemy_coas     = {result.n_enemy_coas}")
    print(f"  notes            = {result.notes}")
    print("  per_action_scores:")
    for act, sc in sorted(result.per_action_scores.items(), key=lambda kv: -kv[1]):
        print(f"    {act.name:20s}  {sc:+.3f}")

    # Note on the starting scenario: at turn 1, both ships are in approach
    # phase at range 14 with speed 16. The BFS for own movements at speed 16
    # finds no exact-speed match (Federation CC power discretization gives
    # speeds [7, 10, 11, 12, 15, 20, 21, 26]), so the closest-speed fallback
    # uses speed 15. At impulse 2 with turn_mode_counter=0, only MOVE_FORWARD
    # is legal as a first action (turns require turn_mode hexes accumulated
    # first). All COAs in this state correctly start with MOVE_FORWARD, hence
    # the single-action group result. The evaluator produces meaningful
    # multi-action signal once turn-mode constraints relax (later in turn).
