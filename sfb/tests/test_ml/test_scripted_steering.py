"""Scripted-opponent steering regression tests (2026-06-09 defect).

Defect measured in the rebaseline run: the scripted policies
(passive / aggressive / kite_at_long — the curriculum opponents AND the
eval yardsticks) never steer back toward the enemy after a
randomized-facing spawn or an overshoot. Scripted-aggressive Fed
self-disengaged 9-10/10 vs slow factions (sailed straight off the map
and tripped the now-correct C7.5 window); aggressive-vs-aggressive
control matchups produced 0% decisive games in 5 of 9 factions.

Behavior contract locked here:

  - **aggressive**: continuously steers TOWARD the nearest enemy using
    turn-mode-legal turns; never sustained range-opening flight. Spawned
    facing away from the enemy, it must be closing within a bounded
    number of impulses.
  - **passive**: defensive maneuvering, but never flees the map and
    never self-disengages (loiter — turns / sideslips — when it cannot
    hold position; never picks the range-opening translation).
  - **kite_at_long**: opens range to its preferred band and then HOLDS
    the band — turns back toward the enemy when range exceeds the band
    instead of sailing off-board.

Two layers:
  1. Geometry unit tests — fake env state (positions + facings) with
     synthetic movement masks; verify each steering branch.
  2. Short real-engine sims — 3-turn games vs a stationary dummy
     target; no scripted style may complete a C7 self-disengagement.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

try:
    from sfb.api.pettingzoo_env import SFBEnv

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

from sfb.ml.base_config import BaseTrainingConfig
from sfb.ml.env_wrapper import (
    _KITE_BAND_MAX,
    _KITE_BAND_MIN,
    SingleAgentWrapper,
)

pytestmark = pytest.mark.skipif(not HAS_DEPS, reason="pettingzoo/gymnasium not installed")

N_ACTIONS = 50

# RL movement action indices (see _RL_MOVEMENT_ACTIONS in pettingzoo_env)
MOVE_FORWARD = 0
MOVE_BACKWARD = 1
TURN_LEFT = 2
TURN_RIGHT = 3
SIDESLIP_LEFT = 4
SIDESLIP_RIGHT = 5
HOLD_POSITION = 6


def _mask(legal: list[int], n: int = N_ACTIONS) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for i in legal:
        m[i] = True
    return m


def _ship(q: int, r: int, facing: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        position=SimpleNamespace(q=q, r=r),
        facing=facing,
        is_destroyed=False,
    )


def _wrapper_with_state(
    style: str,
    own_facing: int,
    enemy_q: int,
    enemy_r: int,
) -> SingleAgentWrapper:
    """Wrapper whose fake env state has own ship at origin and one enemy.

    Axial flat-top: direction 0=North=(0,-1), 3=South=(0,+1) — see
    DIRECTION_VECTORS in sfb.hex.coordinates.
    """
    cfg = BaseTrainingConfig(opponent_type=style)
    w = SingleAgentWrapper.__new__(SingleAgentWrapper)
    w.config = cfg
    w._env = SimpleNamespace(
        _state=SimpleNamespace(
            ships={
                "own": _ship(0, 0, own_facing),
                "enemy": _ship(enemy_q, enemy_r),
            }
        )
    )
    return w


_ALL_MOVES = [MOVE_FORWARD, MOVE_BACKWARD, TURN_LEFT, TURN_RIGHT,
              SIDESLIP_LEFT, SIDESLIP_RIGHT]


class TestAggressiveSteering:
    """Aggressive must steer toward the nearest enemy, not sail away."""

    def test_facing_directly_away_turns_back(self):
        # Enemy due North (bearing 0), own ship facing South (3) → delta 3.
        w = _wrapper_with_state("aggressive", own_facing=3, enemy_q=0, enemy_r=-10)
        action = w._aggressive_opponent({"action_mask": _mask(_ALL_MOVES + [HOLD_POSITION])}, "own")
        assert action in (TURN_LEFT, TURN_RIGHT), (
            f"facing dead astern of enemy, aggressive must TURN, got {action}"
        )

    def test_facing_away_turns_illegal_moves_backward_not_forward(self):
        # Turn-mode makes turns illegal — MOVE_BACKWARD closes when the
        # enemy is dead astern; MOVE_FORWARD opens range.
        w = _wrapper_with_state("aggressive", own_facing=3, enemy_q=0, enemy_r=-10)
        action = w._aggressive_opponent(
            {"action_mask": _mask([MOVE_FORWARD, MOVE_BACKWARD, HOLD_POSITION])}, "own")
        assert action == MOVE_BACKWARD

    def test_enemy_dead_ahead_moves_forward(self):
        w = _wrapper_with_state("aggressive", own_facing=0, enemy_q=0, enemy_r=-10)
        action = w._aggressive_opponent({"action_mask": _mask(_ALL_MOVES + [HOLD_POSITION])}, "own")
        assert action == MOVE_FORWARD

    def test_enemy_120_right_turns_right(self):
        # Enemy bearing 2 (SE), facing 0 → delta 2 → TURN_RIGHT.
        w = _wrapper_with_state("aggressive", own_facing=0, enemy_q=10, enemy_r=0)
        action = w._aggressive_opponent({"action_mask": _mask(_ALL_MOVES + [HOLD_POSITION])}, "own")
        assert action == TURN_RIGHT

    def test_enemy_120_left_turns_left(self):
        # Enemy bearing 4 (SW), facing 0 → delta 4 → TURN_LEFT.
        w = _wrapper_with_state("aggressive", own_facing=0, enemy_q=-10, enemy_r=10)
        action = w._aggressive_opponent({"action_mask": _mask(_ALL_MOVES + [HOLD_POSITION])}, "own")
        assert action == TURN_LEFT

    def test_no_state_falls_back_to_move_forward(self):
        # Legacy behavior preserved when geometry is unavailable.
        cfg = BaseTrainingConfig(opponent_type="aggressive")
        w = SingleAgentWrapper.__new__(SingleAgentWrapper)
        w.config = cfg
        action = w._aggressive_opponent({"action_mask": _mask(_ALL_MOVES)}, "own")
        assert action == MOVE_FORWARD


class TestPassiveLoiter:
    """Passive must never pick the range-OPENING translation when forced
    to move (the old fallback picked the first non-MOVE_FORWARD legal
    action, which was MOVE_BACKWARD → sustained flight off the map)."""

    def test_forced_to_move_enemy_ahead_never_moves_backward(self):
        w = _wrapper_with_state("passive", own_facing=0, enemy_q=0, enemy_r=-10)
        action = w._passive_opponent({"action_mask": _mask(_ALL_MOVES)}, "own")
        assert action != MOVE_BACKWARD, (
            "passive picked the range-opening translation (flees the map)"
        )
        assert action in (SIDESLIP_LEFT, SIDESLIP_RIGHT, TURN_LEFT, TURN_RIGHT,
                          MOVE_FORWARD)

    def test_forced_to_move_enemy_astern_never_moves_forward(self):
        w = _wrapper_with_state("passive", own_facing=3, enemy_q=0, enemy_r=-10)
        action = w._passive_opponent({"action_mask": _mask(_ALL_MOVES)}, "own")
        assert action != MOVE_FORWARD, (
            "passive picked the range-opening translation (flees the map)"
        )

    def test_enemy_outside_fa_turns_toward(self):
        # Enemy bearing 2, facing 0 → outside FA {5,0,1} → turn right.
        w = _wrapper_with_state("passive", own_facing=0, enemy_q=10, enemy_r=0)
        action = w._passive_opponent(
            {"action_mask": _mask([MOVE_FORWARD, MOVE_BACKWARD, TURN_LEFT, TURN_RIGHT])},
            "own")
        assert action == TURN_RIGHT

    def test_still_prefers_hold_position(self):
        w = _wrapper_with_state("passive", own_facing=0, enemy_q=0, enemy_r=-10)
        action = w._passive_opponent({"action_mask": _mask(_ALL_MOVES + [HOLD_POSITION])}, "own")
        assert action == HOLD_POSITION


class TestKiteBandHold:
    """Kite opens to its band then HOLDS it — closes back when range
    exceeds the band instead of sailing off-board."""

    def test_beyond_band_closes_forward(self):
        rng = _KITE_BAND_MAX + 10
        w = _wrapper_with_state("kite_at_long", own_facing=0, enemy_q=0, enemy_r=-rng)
        action = w._kite_at_long_opponent({"action_mask": _mask(_ALL_MOVES + [HOLD_POSITION])}, "own")
        assert action == MOVE_FORWARD, (
            f"range {rng} > band max {_KITE_BAND_MAX}: kite must close, got {action}"
        )

    def test_beyond_band_facing_away_turns_back(self):
        rng = _KITE_BAND_MAX + 10
        w = _wrapper_with_state("kite_at_long", own_facing=3, enemy_q=0, enemy_r=-rng)
        action = w._kite_at_long_opponent({"action_mask": _mask(_ALL_MOVES + [HOLD_POSITION])}, "own")
        assert action in (TURN_LEFT, TURN_RIGHT)

    def test_below_band_opens_backward_keeping_guns_on_target(self):
        rng = max(1, _KITE_BAND_MIN - 4)
        w = _wrapper_with_state("kite_at_long", own_facing=0, enemy_q=0, enemy_r=-rng)
        action = w._kite_at_long_opponent({"action_mask": _mask(_ALL_MOVES + [HOLD_POSITION])}, "own")
        assert action == MOVE_BACKWARD

    def test_in_band_holds_range(self):
        rng = (_KITE_BAND_MIN + _KITE_BAND_MAX) // 2
        w = _wrapper_with_state("kite_at_long", own_facing=0, enemy_q=0, enemy_r=-rng)
        action = w._kite_at_long_opponent({"action_mask": _mask(_ALL_MOVES + [HOLD_POSITION])}, "own")
        assert action in (SIDESLIP_LEFT, SIDESLIP_RIGHT, HOLD_POSITION)

    def test_in_band_enemy_outside_fa_turns_toward(self):
        # Range in band but enemy slipped to bearing 2 — turn right to
        # keep weapons on target.
        rng = (_KITE_BAND_MIN + _KITE_BAND_MAX) // 2
        w = _wrapper_with_state("kite_at_long", own_facing=0, enemy_q=rng, enemy_r=0)
        action = w._kite_at_long_opponent(
            {"action_mask": _mask([MOVE_FORWARD, MOVE_BACKWARD, TURN_LEFT, TURN_RIGHT])},
            "own")
        assert action == TURN_RIGHT

    def test_no_state_keeps_legacy_range_preserving_order(self):
        # Without geometry, the legacy chain (sideslip → hold → backward)
        # still applies — existing kite tests rely on it.
        cfg = BaseTrainingConfig(opponent_type="kite_at_long")
        w = SingleAgentWrapper.__new__(SingleAgentWrapper)
        w.config = cfg
        action = w._kite_at_long_opponent({"action_mask": _mask(_ALL_MOVES + [HOLD_POSITION])}, "own")
        assert action == SIDESLIP_LEFT


# ── Real-engine 3-turn sims ──────────────────────────────────────────


def _scripted_chooser(wrapper: SingleAgentWrapper, style: str):
    return {
        "passive": wrapper._passive_opponent,
        "aggressive": wrapper._aggressive_opponent,
        "kite_at_long": wrapper._kite_at_long_opponent,
    }[style]


def _run_short_sim(
    style: str,
    *,
    face_away: bool = False,
    face_away_at_turn: int | None = None,
    target_style: str = "dummy",
    turns: int = 3,
    step_budget: int = 20000,
):
    """Drive a real SFBEnv: agents[0] runs the scripted style, agents[1]
    runs ``target_style`` ("dummy" = stationary punching bag; "passive"
    = holds position but plots EAF speed, which denies the C7.51 speed
    advantage — needed for the face-away closing test, because vs a
    literal speed-0 target the engine correctly completes C7 within the
    first 8 impulses, before turn mode lets any policy come about).
    Returns (env, scripted_id, target_id, range_log)."""
    env = SFBEnv(scenario_id="1", max_turns=turns + 1)
    env.reset(seed=7)

    cfg = BaseTrainingConfig(opponent_type=style)
    w = SingleAgentWrapper.__new__(SingleAgentWrapper)
    w.config = cfg
    np.random.seed(7)
    w._env = env
    chooser = _scripted_chooser(w, style)
    if target_style == "dummy":
        target_chooser = w._dummy_opponent
    else:
        # "moving_anvil": plots a real speed via EAF posture 1 (so the
        # scripted ship never gains the C7.51 +4 speed advantage and the
        # engine can't end the game by ruling a turn-1 disengagement —
        # required for the face-away closing test), holds fire, launches
        # no seekers (scripted-aggressive drone spam crashes the engine's
        # turn-2 energy-allocation collection — pre-existing engine bug,
        # separate from steering).
        from sfb.api.pettingzoo_env import _RL_EAF_START, _RL_FIRE_START

        def target_chooser(obs, agent):
            m = obs["action_mask"]
            cruise_idx = _RL_EAF_START + 1
            if m[cruise_idx]:
                return cruise_idx
            hold_fire_idx = _RL_FIRE_START + 5
            if m[hold_fire_idx]:
                return hold_fire_idx
            return w._dummy_opponent(obs, agent)

    agents = list(env.possible_agents)
    scripted, target = agents[0], agents[1]

    from sfb.hex.coordinates import HexCoord

    def _range_now() -> int | None:
        s = env._state
        if s is None:
            return None
        a = s.ships.get(scripted)
        b = s.ships.get(target)
        if a is None or b is None:
            return None
        return HexCoord(a.position.q, a.position.r).distance_to(
            HexCoord(b.position.q, b.position.r))

    def _force_face_away() -> None:
        from sfb.engine.mutation_guard import bootstrap_authorized
        s = env._state
        a, b = s.ships[scripted], s.ships[target]
        bearing = HexCoord(a.position.q, a.position.r).bearing_to(
            HexCoord(b.position.q, b.position.r))
        with bootstrap_authorized(cause="test_scripted_steering:face_away"):
            a.facing = (bearing + 3) % 6

    if face_away:
        _force_face_away()

    faced_away_late = False
    range_log: list[tuple[int, int, int, int]] = []  # (turn, impulse, range, scripted_facing)
    for _ in range(step_budget):
        if all(env.terminations.get(ag, False) or env.truncations.get(ag, False)
               for ag in env.agents):
            break
        st = env._state
        if st is not None and st.clock.turn > turns:
            break
        if (face_away_at_turn is not None and not faced_away_late
                and st is not None and st.clock.turn >= face_away_at_turn):
            _force_face_away()
            faced_away_late = True
            range_log.clear()  # measure from the overshoot point
        agent = env.agent_selection
        if env.terminations.get(agent, False) or env.truncations.get(agent, False):
            env.step(0)
            continue
        obs = env.observe(agent)
        if agent == scripted:
            action = chooser(obs, agent)
        else:
            action = target_chooser(obs, agent)
        env.step(action)
        r = _range_now()
        if r is not None and st is not None:
            ship = env._state.ships.get(scripted) if env._state else None
            facing = int(ship.facing) if ship is not None else -1
            range_log.append((st.clock.turn, st.clock.impulse, r, facing))

    return env, scripted, target, range_log


@pytest.mark.slow
class TestShortSims:
    def test_aggressive_overshoot_facing_away_closes(self):
        """Overshoot recovery: at the start of turn 2 the aggressive ship
        is forced to face dead away from the enemy (the post-fly-by
        geometry). It must come about (turn) and CLOSE back below the
        overshoot range within 2 turns instead of sailing off-board.

        Why turn 2 and not the turn-1 spawn: scenario ships spawn at
        speed 16 and C2.21 floors turn-1 speed at 6, while the slow
        target's EAF leaves it at speed 0 — so a turn-1 away-facing ship
        is ruled C7-disengaged at impulse 8 after its single compulsory
        forward move, before turn mode permits ANY policy to come about.
        That window is engine rule + scenario spawn-speed interplay, not
        steerable. From turn 2 the EAFs equalize speeds and steering is
        observable."""
        env, _scripted, _target, range_log = _run_short_sim(
            "aggressive", face_away_at_turn=2, turns=4)
        try:
            assert range_log, "sim produced no range samples after overshoot"
            initial = range_log[0][2]
            assert min(r for (_t, _i, r, _f) in range_log) < initial, (
                f"aggressive never closed below overshoot range {initial}; "
                f"range trace tail={range_log[-10:]}"
            )
            # The ship must actually come about (turn at least once).
            overshoot_facing = range_log[0][3]
            assert any(f != overshoot_facing for (_t, _i, _r, f) in range_log), (
                "scripted aggressive never changed facing after the "
                "facing-away overshoot — steering not engaged"
            )
        finally:
            env.close()

    @pytest.mark.parametrize("style", ["passive", "aggressive", "kite_at_long"])
    def test_no_style_self_disengages_in_three_turns(self, style):
        """Default spawn facings, stationary dummy target. Pre-fix the
        kite opened range forever (never MOVE_FORWARD) and the C7.5
        window correctly ruled it disengaged — the curriculum opponent
        was deleting itself from the fight."""
        env, scripted, _target, _log = _run_short_sim(style, turns=3)
        try:
            st = env._state
            assert st is not None
            ship = st.ships.get(scripted)
            assert ship is not None
            assert not getattr(ship, "is_disengaged", False), (
                f"scripted {style} self-disengaged (C7.5) within 3 turns"
            )
            attempt = getattr(st, "disengagement_attempts", {}).get(scripted)
            assert attempt is None or not getattr(attempt, "is_complete", False), (
                f"scripted {style} completed a C7 disengagement attempt"
            )
        finally:
            env.close()
