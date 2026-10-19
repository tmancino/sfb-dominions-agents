"""Tier-1 hand-coded COA scorer (ADR-148 Phase 1.2).

Assigns a prior probability to each enumerated `COA` representing
"how likely would a rational enemy commander be to pick this plan?"
The scorer is fully deterministic — no learned components, no
randomness. Phase 4 of ADR-148 will replace this with a small
classifier trained on replay JSONL files.

Scoring philosophy
------------------
Each COA gets a multiplicative weight starting at 1.0. Five heuristic
factors push the weight up or down by small multiplicative amounts
(roughly ×0.5 to ×1.5). After all COAs are scored we normalize so
priors sum to 1.0.

The tuning targets mirror Pillar 1/2/4 of the policy's training
signal (see `agents/tiberius/autoresearch/system_prompt.md`):
  - 4-8 hex band is "rational" (Pillar 1)
  - presenting a strong shield arc toward us is "rational" (Pillar 4)
  - downed-arc presentation is the kamikaze anti-pattern we don't expect
  - faction-typed EAF posture matches the training meta
  - HET probabilistic branches split mass by breakdown probability

Public function
---------------
    score_coas(coas, state, enemy_ship_id, own_ship_id) -> list[ScoredCOA]
"""
from __future__ import annotations

from typing import Any

from sfb.hex.facing import get_shield_facing
from sfb.ml.coa.types import COA, ScoredCOA
from sfb.ml.engagement_geometry import _bearing_int, _hex_distance

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Pillar 1 optimal weapon range band (matches SHAPINGConfig.medium_range_*).
_OPT_RANGE_LOW = 4
_OPT_RANGE_HIGH = 8

# Multiplicative bonus/penalty constants. All within 0.5–1.5 so no single
# factor dominates and the prior distribution stays smooth.
_RANGE_PEAK_BONUS = 1.40       # ×1.40 if end-of-turn range is in 4–8 band
_RANGE_DECAY_PER_HEX = 0.06    # linear decay outside the band, clamped to 0.5
_RANGE_MIN_WEIGHT = 0.50

_STRONG_SHIELD_PER_HP = 0.04   # ×(1 + 0.04 × shield_hp_remaining), capped
_STRONG_SHIELD_MAX = 1.30
_DOWNED_SHIELD_PENALTY = 0.40  # destroyed shield faces us → ×0.40 (kamikaze)

_FACTION_PREFERRED_BOOST = 1.20
_FACTION_DISPREFERRED = 0.95   # very mild — uniform across non-preferred

_SPEED_EXTREME_PENALTY = 0.60  # speed > 24 or speed == 0 (when not crippled)

# Posture integer values from `eaf_templates.py::Posture`:
#   0 ALPHA_STRIKE, 1 AGGRESSIVE, 2 BALANCED, 3 DEFENSIVE, 4 EVASIVE
_POSTURE_PREF_BY_FACTION: dict[str, tuple[int, ...]] = {
    "klingon": (1, 0),     # AGGRESSIVE, ALPHA_STRIKE
    "federation": (2, 1),  # BALANCED, AGGRESSIVE
}

# Faction substring patterns. The matcher lowercases the ship's faction
# string and checks any substring hit. Covers "Klingon" / "Klingon Empire"
# / "KLI" and "Federation" / "FED" / "United Federation of Planets".
_FACTION_PATTERNS: dict[str, tuple[str, ...]] = {
    "klingon": ("klingon", "kli", "klin"),
    "federation": ("federation", "fed", "united federation"),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _detect_faction(ship: Any) -> str:
    """Return canonical faction key ("klingon", "federation", or "other").

    Ship.faction is a free-form string per game_protocol.py — we substring
    match against `_FACTION_PATTERNS` lowercase.
    """
    raw = getattr(ship, "faction", "") or ""
    raw = raw.lower()
    if not raw:
        return "other"
    for canonical, patterns in _FACTION_PATTERNS.items():
        for p in patterns:
            if p in raw:
                return canonical
    return "other"


def _ship_position(ship: Any) -> tuple[int, int]:
    """Extract (q, r) from a ShipSnapshot's position field."""
    pos = ship.position
    # Pydantic HexCoordSnapshot, or a plain tuple in synthetic test rigs.
    if hasattr(pos, "q") and hasattr(pos, "r"):
        return int(pos.q), int(pos.r)
    return int(pos[0]), int(pos[1])


def _range_weight(end_pos: tuple[int, int], own_pos: tuple[int, int]) -> tuple[float, int]:
    """Multiplicative weight from Pillar-1 range band, plus the range itself.

    Peaks at 1.40 in the 4–8 hex band, linearly decays at 0.06 per hex
    outside (in either direction), clamped to a 0.50 floor so a single
    bad-range COA stays in the mix.
    """
    rng = _hex_distance(end_pos[0], end_pos[1], own_pos[0], own_pos[1])

    if _OPT_RANGE_LOW <= rng <= _OPT_RANGE_HIGH:
        return _RANGE_PEAK_BONUS, rng

    if rng < _OPT_RANGE_LOW:
        offset = _OPT_RANGE_LOW - rng
    else:
        offset = rng - _OPT_RANGE_HIGH

    weight = max(_RANGE_MIN_WEIGHT, _RANGE_PEAK_BONUS - _RANGE_DECAY_PER_HEX * offset)
    return weight, rng


def _shield_arc_weight(
    enemy: Any,
    end_pos: tuple[int, int],
    end_facing: int,
    own_pos: tuple[int, int],
) -> float:
    """Bonus for presenting a strong shield toward us, penalty for a downed one.

    Computes the bearing from the enemy's end-of-turn pose to us, then asks
    `hex/facing::get_shield_facing` which shield (1–6) takes the hit. Looks
    up the enemy's remaining HP on that shield (`shields[arc-1]`); a
    proportional bonus scales with that HP, while a destroyed shield
    (`== 0`) facing us takes the kamikaze penalty.
    """
    bearing_to_us = _bearing_int(end_pos[0], end_pos[1], own_pos[0], own_pos[1])
    shield_num = get_shield_facing(end_facing, bearing_to_us)  # 1-6
    arc_idx = shield_num - 1

    shields = list(getattr(enemy, "shields", []) or [])
    if arc_idx < 0 or arc_idx >= len(shields):
        return 1.0  # No shield data → neutral

    hp = int(shields[arc_idx])
    if hp <= 0:
        return _DOWNED_SHIELD_PENALTY

    weight = 1.0 + _STRONG_SHIELD_PER_HP * float(hp)
    return min(_STRONG_SHIELD_MAX, weight)


def _eaf_weight(faction_key: str, posture: int) -> float:
    """Faction-conditioned EAF posture preference.

    Returns ×1.20 if the posture is in the faction's preferred set,
    ×0.95 if explicitly dispreferred, ×1.0 for unknown/other factions.
    """
    if faction_key not in _POSTURE_PREF_BY_FACTION:
        return 1.0  # Uniform for unknown factions
    preferred = _POSTURE_PREF_BY_FACTION[faction_key]
    if posture in preferred:
        return _FACTION_PREFERRED_BOOST
    return _FACTION_DISPREFERRED


def _het_weight(coa: COA, enemy: Any) -> float:
    """Split prior mass between HET-success and HET-breakdown branches.

    Two-branch model (per ADR-148 §"HET probabilistic edge handling"):
      - success branch (`het_breakdown_occurred=False`): ×(1 - p_break)
      - breakdown branch (`het_breakdown_occurred=True`):  ×p_break

    Breakdown probability is derived from the enemy's `breakdown_number`
    (C6.0: die roll >= threshold → breakdown). If `first_het_ever` is
    set, the effective threshold is `breakdown_number + 1` per C6.52.
    `ShipSnapshot` doesn't expose either field today, so we use safe
    defaults (breakdown_number=6, first_het_ever=False).

    No HET → ×1.0, no effect.
    """
    if coa.het_attempts <= 0:
        return 1.0

    breakdown_number = int(getattr(enemy, "breakdown_number", 6) or 6)
    first_het_ever = bool(getattr(enemy, "first_het_ever", False))
    effective_bn = breakdown_number + (1 if first_het_ever else 0)
    # P(roll >= effective_bn) on d6; clamp into a sane range.
    p_break = max(0, 7 - effective_bn) / 6.0
    p_break = min(1.0, max(0.0, p_break))

    return p_break if coa.het_breakdown_occurred else (1.0 - p_break)


def _speed_weight(coa: COA, enemy: Any) -> float:
    """Penalize extreme speed choices (>24, or 0 when not crippled).

    SFB ships rarely commit to speed 0 unless internals are wrecked, and
    speeds above 24 require >24 power on movement — unusual outside of
    specific evasive postures. We use a soft multiplier (×0.60) so these
    COAs stay in the set but lose mass.
    """
    if coa.speed > 24:
        return _SPEED_EXTREME_PENALTY
    if coa.speed == 0:
        # Treat as plausible only if the ship's warp engines are damaged.
        warp = getattr(enemy, "warp_power", None)
        warp_max = getattr(enemy, "warp_power_max", None)
        crippled = (
            warp is not None and warp_max is not None and warp_max > 0
            and float(warp) < 0.5 * float(warp_max)
        )
        if not crippled:
            return _SPEED_EXTREME_PENALTY
    return 1.0


# ---------------------------------------------------------------------------
# Public scoring entry point
# ---------------------------------------------------------------------------

def score_coas(
    coas: list[COA],
    state: Any,
    enemy_ship_id: str,
    own_ship_id: str,
) -> list[ScoredCOA]:
    """Assign prior probabilities to each COA using tier-1 hand-coded rules.

    Returned list has priors that sum to 1.0 across the set.

    Args:
        coas: Enumerated enemy courses of action (from enumerator).
        state: GameState (or anything with `.ships: dict[str, ShipSnapshot]`).
        enemy_ship_id: Ship id whose plans we're scoring.
        own_ship_id: Ship id of the agent doing the scoring (the "us" in
            "what's their best play against us").

    Returns:
        list[ScoredCOA] in the same order as `coas`. Priors are finite
        floats in [0.0, 1.0] and sum to 1.0 within float tolerance.
    """
    if not coas:
        return []

    enemy = state.ships[enemy_ship_id]
    own = state.ships[own_ship_id]
    own_pos = _ship_position(own)
    faction_key = _detect_faction(enemy)

    if len(coas) == 1:
        coa = coas[0]
        return [
            ScoredCOA(
                coa=coa,
                prior=1.0,
                rationale=f"singleton (faction={faction_key}, posture={coa.eaf_posture})",
            )
        ]

    raw_scores: list[float] = []
    rationales: list[str] = []

    for coa in coas:
        w_range, end_range = _range_weight(coa.end_position, own_pos)
        w_shield = _shield_arc_weight(enemy, coa.end_position, coa.end_facing, own_pos)
        w_eaf = _eaf_weight(faction_key, coa.eaf_posture)
        w_het = _het_weight(coa, enemy)
        w_speed = _speed_weight(coa, enemy)

        score = max(1e-9, w_range * w_shield * w_eaf * w_het * w_speed)
        raw_scores.append(score)
        rationales.append(
            f"range={end_range}h(×{w_range:.2f}) "
            f"shield(×{w_shield:.2f}) "
            f"eaf({faction_key},p={coa.eaf_posture},×{w_eaf:.2f}) "
            f"het(×{w_het:.2f}) "
            f"speed={coa.speed}(×{w_speed:.2f})"
        )

    total = sum(raw_scores)
    if total <= 0.0:
        # Degenerate guard — fall back to uniform.
        uniform = 1.0 / len(coas)
        return [
            ScoredCOA(coa=c, prior=uniform, rationale="uniform fallback (zero score)")
            for c in coas
        ]

    priors = [s / total for s in raw_scores]

    # Numerical hygiene: redistribute residual to the largest bucket so
    # the sum is *exactly* 1.0 in float, not just within tolerance.
    residual = 1.0 - sum(priors)
    if priors:
        max_idx = max(range(len(priors)), key=priors.__getitem__)
        priors[max_idx] += residual

    return [
        ScoredCOA(coa=c, prior=float(p), rationale=r)
        for c, p, r in zip(coas, priors, rationales)
    ]


# ---------------------------------------------------------------------------
# Smoke test (no enumerator dependency — synthetic COAs only)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from sfb.engine.game_state import GameState
    from sfb.protocol.game_protocol import Facing, HexCoordSnapshot, ShipSnapshot

    # --- Build a minimal GameState with two synthetic ships ---
    own_ship = ShipSnapshot(
        ship_id="fed_ca",
        owner_id="player_1",
        ship_class="CA",
        faction="Federation",
        position=HexCoordSnapshot(q=10, r=10),
        facing=Facing.A,
        speed=12,
        shields=[20, 18, 18, 16, 18, 18],
        shields_max=[20, 18, 18, 16, 18, 18],
    )
    enemy_ship = ShipSnapshot(
        ship_id="kli_d7",
        owner_id="player_2",
        ship_class="D7",
        faction="Klingon Empire",
        position=HexCoordSnapshot(q=16, r=10),  # range 6 from own (in band)
        facing=Facing.D,                        # facing south, away from us
        speed=16,
        shields=[18, 16, 16, 0, 16, 16],        # rear shield (4) destroyed
        shields_max=[18, 16, 16, 14, 16, 16],
        warp_power=20,
        warp_power_max=20,
    )

    state = GameState()
    state.ships = {"fed_ca": own_ship, "kli_d7": enemy_ship}

    # --- Five synthetic COAs spanning posture / position / facing space ---
    coas = [
        # 0: AGGRESSIVE, optimal range (5h), strong front shield facing us
        COA(
            eaf_posture=1,
            speed=18,
            end_position=(15, 10),  # range 5 — in band
            end_facing=int(Facing.F),  # NW: rotated so shield 1 (front) ~faces us
            end_turn_mode_counter=2,
            hexes_moved=4,
        ),
        # 1: ALPHA_STRIKE, point-blank (2h), preferred Klingon posture
        COA(
            eaf_posture=0,
            speed=6,
            end_position=(12, 10),  # range 2 — too close (below band)
            end_facing=int(Facing.F),
            end_turn_mode_counter=0,
            hexes_moved=6,
        ),
        # 2: EVASIVE, long range (14h), retreating
        COA(
            eaf_posture=4,
            speed=28,  # extreme speed → small penalty
            end_position=(24, 10),  # range 14 — far above band
            end_facing=int(Facing.C),
            end_turn_mode_counter=5,
            hexes_moved=12,
        ),
        # 3: BALANCED, in-band but presenting DOWNED rear shield (4) to us
        COA(
            eaf_posture=2,
            speed=14,
            end_position=(16, 10),  # range 6 — in band
            end_facing=int(Facing.A),  # facing N (away). Rear shield 4 toward us.
            end_turn_mode_counter=3,
            hexes_moved=4,
        ),
        # 4: AGGRESSIVE with HET breakdown branch — should get mass × p_break
        COA(
            eaf_posture=1,
            speed=18,
            end_position=(15, 10),
            end_facing=int(Facing.F),
            end_turn_mode_counter=0,
            hexes_moved=4,
            het_attempts=1,
            het_breakdown_occurred=True,
        ),
    ]

    scored = score_coas(coas, state, enemy_ship_id="kli_d7", own_ship_id="fed_ca")

    print("=" * 78)
    print(f"COA scoring smoke test  (faction={_detect_faction(enemy_ship)})")
    print("=" * 78)
    for i, s in enumerate(scored):
        print(
            f"[{i}] prior={s.prior:.4f}  posture={s.eaf_posture} "
            f"speed={s.speed} end_pos={s.end_position} facing={s.end_facing}"
        )
        print(f"     {s.rationale}")

    prior_sum = sum(s.prior for s in scored)
    print("-" * 78)
    print(f"Sum of priors: {prior_sum!r}  (target=1.0, |err|<1e-6)")
    assert abs(prior_sum - 1.0) < 1e-6, f"Priors must sum to 1.0; got {prior_sum}"

    # Sanity: empty and singleton paths.
    assert score_coas([], state, "kli_d7", "fed_ca") == []
    one = score_coas([coas[0]], state, "kli_d7", "fed_ca")
    assert len(one) == 1 and one[0].prior == 1.0

    print("OK")
