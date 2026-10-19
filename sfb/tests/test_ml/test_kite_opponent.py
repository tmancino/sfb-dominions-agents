"""Unit tests for the kite_at_long AND passive RL-wrapper opponents.

The third opponent class for the Captain MoE training (alongside ``passive``
and ``aggressive``). Behavior contract:

  - NEVER pick MOVE_FORWARD (index 0) when any other action is available.
  - Prefer moderate-intensity fire (STANDARD or MINIMAL).
  - Prefer EVASIVE / DEFENSIVE EAF posture.
  - Prefer range-preserving movement (SIDESLIP / HOLD_POSITION / MOVE_BACKWARD)
    before any turn or HOLD_FIRE fallback.

These tests construct synthetic action masks to verify each priority branch
without spinning a full SFB episode.
"""
from __future__ import annotations

import numpy as np
from sfb.api.pettingzoo_env import _RL_EAF_START, _RL_FIRE_START
from sfb.ml.base_config import BaseTrainingConfig
from sfb.ml.env_wrapper import SingleAgentWrapper


def _wrapper() -> SingleAgentWrapper:
    cfg = BaseTrainingConfig(opponent_type="kite_at_long")
    w = SingleAgentWrapper.__new__(SingleAgentWrapper)
    w.config = cfg
    return w


def _mask(n: int, legal: list[int]) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for i in legal:
        m[i] = True
    return m


N_ACTIONS = 50

# Seeker-weapon launch actions take priority over FIRE_INTENSITY in
# _aggressive_opponent and _kite_at_long_opponent (added 2026-06-01 fix —
# previously plasma-armed factions silently fought with only their phaser
# battery). In the real engine these launches are in a separate SoP segment
# than FIRE_INTENSITY so they are never co-legal, but synthetic test masks
# can list both simultaneously. Tests that exercise the FIRE_INTENSITY /
# EAF / movement priority chain must mask off seekers so those branches
# are reachable; tests that exercise the seeker priority itself include
# them as the only legal action.
_SEEKER_INDICES = (35, 36, 37, 38, 39)  # DRONE / PLASMA / SHUTTLE / PROBE / WILD_WEASEL

# Cloak slots (added 2026-06-02). ACTIVATE_CLOAK now takes priority in
# _kite_at_long_opponent immediately after seekers, so tests that exercise
# the FIRE_INTENSITY / EAF / movement chain must also mask off cloak slots
# to reach those branches.
_CLOAK_INDICES = (48, 49)  # ACTIVATE_CLOAK / DEACTIVATE_CLOAK
_HIGH_PRIORITY_INDICES = _SEEKER_INDICES + _CLOAK_INDICES


def _legal_no_seekers(n: int = N_ACTIONS) -> list[int]:
    """Full-mask helper that excludes the seeker-launch AND cloak slots.

    These four slots take priority over FIRE_INTENSITY in the kite/aggressive
    scripts, so the helper is named ``no_seekers`` for backward compatibility
    but actually filters all high-priority "interrupt" slots.
    """
    return [i for i in range(n) if i not in _HIGH_PRIORITY_INDICES]


class TestKiteAtLongOpponent:
    def test_prefers_standard_fire_over_anything_else(self):
        w = _wrapper()
        # Everything legal EXCEPT seekers — STANDARD fire (intensity 2) wins.
        legal = _legal_no_seekers()
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == _RL_FIRE_START + 2

    def test_falls_back_to_minimal_fire_when_standard_not_legal(self):
        w = _wrapper()
        legal = [i for i in _legal_no_seekers() if i != _RL_FIRE_START + 2]
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == _RL_FIRE_START + 1

    def test_prefers_evasive_eaf_when_no_fire_intensity_legal(self):
        w = _wrapper()
        # Strip both moderate fire intensities; EVASIVE (posture 4) should win.
        legal = [i for i in _legal_no_seekers()
                 if i not in (_RL_FIRE_START + 1, _RL_FIRE_START + 2)]
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == _RL_EAF_START + 4

    def test_prefers_defensive_eaf_when_evasive_blocked(self):
        w = _wrapper()
        blocked = {_RL_FIRE_START + 1, _RL_FIRE_START + 2, _RL_EAF_START + 4}
        legal = [i for i in _legal_no_seekers() if i not in blocked]
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == _RL_EAF_START + 3

    def test_prefers_sideslip_over_hold_position(self):
        w = _wrapper()
        # Block fire intensities AND defensive EAF postures.
        blocked = {_RL_FIRE_START + 1, _RL_FIRE_START + 2,
                   _RL_EAF_START + 3, _RL_EAF_START + 4}
        legal = [i for i in _legal_no_seekers() if i not in blocked]
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        # SIDESLIP_LEFT=4 is the first range-preserving movement tried.
        assert action == 4

    def test_falls_back_to_hold_position_when_sideslips_illegal(self):
        w = _wrapper()
        blocked = {_RL_FIRE_START + 1, _RL_FIRE_START + 2,
                   _RL_EAF_START + 3, _RL_EAF_START + 4, 4, 5}
        legal = [i for i in _legal_no_seekers() if i not in blocked]
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == 6  # HOLD_POSITION

    def test_falls_back_to_move_backward_when_no_range_keepers(self):
        w = _wrapper()
        # Force MOVE_BACKWARD (1) as the only range-preserving movement.
        blocked = {_RL_FIRE_START + 1, _RL_FIRE_START + 2,
                   _RL_EAF_START + 3, _RL_EAF_START + 4, 4, 5, 6}
        legal = [i for i in _legal_no_seekers() if i not in blocked]
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == 1  # MOVE_BACKWARD

    def test_falls_back_to_turn_left_before_hold_fire(self):
        w = _wrapper()
        # Block fires, defensive EAFs, and all range-preserving movement.
        # TURN_LEFT (2) should be picked over HOLD_FIRE.
        blocked = {_RL_FIRE_START + 1, _RL_FIRE_START + 2,
                   _RL_EAF_START + 3, _RL_EAF_START + 4,
                   1, 4, 5, 6}
        legal = [i for i in _legal_no_seekers() if i not in blocked]
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == 2

    def test_hold_fire_when_only_fire_or_move_forward_left(self):
        w = _wrapper()
        # Strip everything except MOVE_FORWARD (0) and HOLD_FIRE — kite must
        # NEVER pick MOVE_FORWARD, so HOLD_FIRE wins.
        hold_fire_idx = _RL_FIRE_START + 5
        legal = [0, hold_fire_idx]
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == hold_fire_idx

    def test_never_picks_move_forward_when_anything_else_legal(self):
        """The defining property of the kite: MOVE_FORWARD is the close-the-
        gap action and is structurally excluded from the kite's choice set."""
        w = _wrapper()
        rng = np.random.default_rng(42)
        for _ in range(100):
            # Random subset of legal actions, always including MOVE_FORWARD.
            n_extra = int(rng.integers(1, 10))
            extras = list(rng.choice(np.arange(1, N_ACTIONS), size=n_extra, replace=False))
            legal = [0] + extras
            action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
            assert action != 0, f"MOVE_FORWARD chosen with legal={sorted(legal)}"

    def test_move_forward_returned_only_if_strictly_no_alternative(self):
        w = _wrapper()
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, [0])}, "opp")
        # No fallback exists; the method returns the only legal action even
        # though it's MOVE_FORWARD. Documented edge case.
        assert action == 0

    def test_returns_zero_when_mask_missing(self):
        w = _wrapper()
        action = w._kite_at_long_opponent({}, "opp")
        assert action == 0

    def test_returns_zero_when_no_legal_actions(self):
        w = _wrapper()
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, [])}, "opp")
        assert action == 0


class TestPassiveOpponentFixed:
    """Regression tests for the 2026-05-30 _passive_opponent index-space fix.

    Before the fix, _ACTION_TO_IDX (ActionType-enum-keyed) was used on the
    RL action mask, making the "passive" opp silently aggressive (returning
    EAF_POSTURE_0 / MOVE_FORWARD-via-fallback). These tests lock the
    contract that passive now uses raw RL indices and stays passive."""

    def _passive_wrapper(self) -> SingleAgentWrapper:
        cfg = BaseTrainingConfig(opponent_type="passive")
        w = SingleAgentWrapper.__new__(SingleAgentWrapper)
        w.config = cfg
        return w

    def test_prefers_hold_position(self):
        w = self._passive_wrapper()
        # Everything legal — HOLD_POSITION (idx 6) should win.
        legal = list(range(N_ACTIONS))
        action = w._passive_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == 6

    def test_prefers_hold_fire_when_hold_position_illegal(self):
        w = self._passive_wrapper()
        hold_fire_idx = _RL_FIRE_START + 5
        legal = [i for i in range(N_ACTIONS) if i != 6]
        action = w._passive_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == hold_fire_idx

    def test_falls_back_to_evasive_eaf(self):
        w = self._passive_wrapper()
        hold_fire_idx = _RL_FIRE_START + 5
        evasive_idx = _RL_EAF_START + 4
        legal = [i for i in range(N_ACTIONS) if i not in (6, hold_fire_idx)]
        action = w._passive_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == evasive_idx

    def test_never_picks_move_forward_unless_only_legal(self):
        """The most important fix: passive must never accidentally close."""
        w = self._passive_wrapper()
        # Strip HOLD_POSITION, HOLD_FIRE, both defensive EAFs. Leave
        # MOVE_FORWARD and one non-close action.
        _RL_FIRE_START + 5
        _RL_EAF_START + 4
        _RL_EAF_START + 3
        # Legal: MOVE_FORWARD (0) + SIDESLIP_LEFT (4)
        legal = [0, 4]
        action = w._passive_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == 4  # SIDESLIP, NOT MOVE_FORWARD

    def test_move_forward_only_if_strictly_no_alternative(self):
        """Documented edge case: when only MOVE_FORWARD is legal, return it."""
        w = self._passive_wrapper()
        action = w._passive_opponent({"action_mask": _mask(N_ACTIONS, [0])}, "opp")
        assert action == 0  # only legal action

    def test_returns_zero_when_mask_missing(self):
        w = self._passive_wrapper()
        action = w._passive_opponent({}, "opp")
        assert action == 0


class TestSeekerLaunchPriority:
    """2026-06-01 fix: scripted opponents previously never launched seekers
    (LAUNCH_PLASMA / LAUNCH_DRONE). Result was de-fanged opponents — Gorn
    fought v22 with phasers only, Kzinti would have fought without drones,
    Romulan without plasma. _aggressive_opponent and _kite_at_long_opponent
    now check seeker indices BEFORE FIRE_INTENSITY. Passive deliberately
    does not (passive's whole job is non-action)."""

    _LAUNCH_DRONE = 35
    _LAUNCH_PLASMA = 36

    def _agg_wrapper(self) -> SingleAgentWrapper:
        cfg = BaseTrainingConfig(opponent_type="aggressive")
        w = SingleAgentWrapper.__new__(SingleAgentWrapper)
        w.config = cfg
        return w

    def _kite_wrapper(self) -> SingleAgentWrapper:
        return _wrapper()

    def _pass_wrapper(self) -> SingleAgentWrapper:
        cfg = BaseTrainingConfig(opponent_type="passive")
        w = SingleAgentWrapper.__new__(SingleAgentWrapper)
        w.config = cfg
        return w

    def test_aggressive_launches_plasma_when_legal(self):
        # Plasma + standard fire both legal — plasma wins (it's the primary
        # weapon for plasma-armed factions; FIRE_INTENSITY only drives the
        # secondary phaser battery).
        w = self._agg_wrapper()
        legal = [self._LAUNCH_PLASMA, _RL_FIRE_START + 3]
        action = w._aggressive_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == self._LAUNCH_PLASMA

    def test_aggressive_launches_drone_when_plasma_unavailable(self):
        w = self._agg_wrapper()
        legal = [self._LAUNCH_DRONE, _RL_FIRE_START + 3]
        action = w._aggressive_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == self._LAUNCH_DRONE

    def test_aggressive_plasma_beats_drone_when_both_legal(self):
        # Some Klingon hulls carry both drones AND plasma; plasma wins.
        w = self._agg_wrapper()
        legal = [self._LAUNCH_DRONE, self._LAUNCH_PLASMA]
        action = w._aggressive_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == self._LAUNCH_PLASMA

    def test_aggressive_falls_through_to_fire_when_no_seekers_legal(self):
        # The real engine never has seekers co-legal with FIRE_INTENSITY
        # (different SoP segments) — when only fire is legal, original
        # behaviour holds.
        w = self._agg_wrapper()
        legal = [_RL_FIRE_START + 3]
        action = w._aggressive_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == _RL_FIRE_START + 3

    def test_kite_launches_plasma_when_legal(self):
        w = self._kite_wrapper()
        legal = [self._LAUNCH_PLASMA, _RL_FIRE_START + 2]
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == self._LAUNCH_PLASMA

    def test_kite_launches_drone_when_only_drone_legal(self):
        w = self._kite_wrapper()
        legal = [self._LAUNCH_DRONE, _RL_FIRE_START + 2]
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == self._LAUNCH_DRONE

    def test_passive_does_not_launch_seekers(self):
        """Passive's job is non-action — even if LAUNCH_PLASMA is in the
        legal set, passive should pick HOLD_FIRE (or HOLD_POSITION when
        not in fire segment). Documents intentional non-launch."""
        w = self._pass_wrapper()
        hold_fire_idx = _RL_FIRE_START + 5
        # In a fire segment, HOLD_FIRE is legal and passive should prefer it
        # over LAUNCH_PLASMA. HOLD_POSITION (idx 6) won't be in a fire seg.
        legal = [self._LAUNCH_PLASMA, hold_fire_idx]
        action = w._passive_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == hold_fire_idx, (
            f"passive picked seeker {action} — should never launch"
        )


class TestCloakPriority:
    """Cloak priority added 2026-06-02 after per-faction MoE eval found
    scripted Romulan/Orion opponents never cloaked, making the 81.7% Romulan
    win-rate dishonestly easy.

    Contract:
      - Kite priority is: SEEKER > ACTIVATE_CLOAK > FIRE > EAF > MOVE > random
      - Aggressive does NOT cloak (alpha-strike doctrine — cloak blocks firing,
        so a cloaked aggressive ship becomes a perma-ghost that never shoots).
      - Passive does NOT cloak (passive's contract is no special actions).
      - Random fallback excludes DEACTIVATE_CLOAK (no random decloak after
        we just activated).
    """

    _ACTIVATE_CLOAK = 48
    _DEACTIVATE_CLOAK = 49
    _LAUNCH_PLASMA = 36

    def _kite_wrapper(self) -> SingleAgentWrapper:
        cfg = BaseTrainingConfig(opponent_type="kite_at_long")
        w = SingleAgentWrapper.__new__(SingleAgentWrapper)
        w.config = cfg
        return w

    def _agg_wrapper(self) -> SingleAgentWrapper:
        cfg = BaseTrainingConfig(opponent_type="aggressive")
        w = SingleAgentWrapper.__new__(SingleAgentWrapper)
        w.config = cfg
        return w

    def _pass_wrapper(self) -> SingleAgentWrapper:
        cfg = BaseTrainingConfig(opponent_type="passive")
        w = SingleAgentWrapper.__new__(SingleAgentWrapper)
        w.config = cfg
        return w

    def test_kite_cloaks_when_offered(self):
        """ACTIVATE_CLOAK in legal set and not co-legal with seekers → cloak."""
        w = self._kite_wrapper()
        # Realistic: cloak segment doesn't overlap fire/eaf/move segments. The
        # mask offers only ACTIVATE_CLOAK plus a fallback fire option.
        legal = [self._ACTIVATE_CLOAK, _RL_FIRE_START + 2]
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == self._ACTIVATE_CLOAK

    def test_kite_seekers_beat_cloak(self):
        """If plasma is armed AND cloak is offered, launch plasma first.
        In reality these segments don't co-occur, but the priority order
        must be unambiguous in case the engine ever offers them together."""
        w = self._kite_wrapper()
        legal = [self._LAUNCH_PLASMA, self._ACTIVATE_CLOAK]
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == self._LAUNCH_PLASMA

    def test_kite_does_not_decloak_when_cloak_is_active(self):
        """When already cloaked (only DEACTIVATE_CLOAK legal in cloak seg)
        AND fire actions are NOT legal (cloaked ships can't fire), the kite
        falls through to range-preserving movement — NOT DEACTIVATE_CLOAK."""
        w = self._kite_wrapper()
        # Cloaked: no FIRE_INTENSITY legal, DEACTIVATE_CLOAK + sideslip legal.
        legal = [self._DEACTIVATE_CLOAK, 4]  # SIDESLIP_LEFT
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == 4, (
            f"kite picked decloak {action} — should preserve cloak by sideslipping"
        )

    def test_kite_random_fallback_skips_decloak(self):
        """When ONLY low-priority actions are legal — turn left and decloak —
        the random fallback must pick turn-left, never decloak."""
        w = self._kite_wrapper()
        legal = [self._DEACTIVATE_CLOAK, 2]  # TURN_LEFT
        # TURN_LEFT (idx 2) is in the explicit (2, 3) fallback BEFORE random,
        # so this test exercises that. Pure-random fallback over only
        # DEACTIVATE_CLOAK would have to be tested with an alternative.
        action = w._kite_at_long_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == 2

    def test_aggressive_does_not_cloak(self):
        """Aggressive doctrine is alpha-strike. Cloak blocks firing, so a
        scripted aggressive opponent that cloaks would become a perma-
        cloaked ghost. Even with ACTIVATE_CLOAK legal, aggressive picks
        FIRE_INTENSITY_3 (ALPHA_STRIKE)."""
        w = self._agg_wrapper()
        alpha_fire = _RL_FIRE_START + 3
        legal = [self._ACTIVATE_CLOAK, alpha_fire]
        action = w._aggressive_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == alpha_fire, (
            f"aggressive picked cloak {action} — alpha-strike doctrine forbids cloak"
        )

    def test_passive_does_not_cloak(self):
        """Passive's contract: no special actions, prefer HOLD_FIRE /
        HOLD_POSITION. ACTIVATE_CLOAK in legal set should not change that."""
        w = self._pass_wrapper()
        hold_fire = _RL_FIRE_START + 5
        legal = [self._ACTIVATE_CLOAK, hold_fire]
        action = w._passive_opponent({"action_mask": _mask(N_ACTIONS, legal)}, "opp")
        assert action == hold_fire


class TestHETIntoArc:
    """Scripted aggressive + kite opponents should pick HIGH_ENERGY_TURN
    when the maneuver would swing the nearest enemy from OUTSIDE the
    ship's forward arc (FA, 3 hexsides) into INSIDE. Before 2026-06-03
    neither ladder offered HET, so PPO never observed opponents using
    the maneuver and never learned to use or anticipate it.
    """

    _HET_IDX = None  # resolved in setup_class

    @classmethod
    def setup_class(cls):
        from sfb.api.pettingzoo_env import _RL_ACTION_NAME_TO_IDX
        cls._HET_IDX = _RL_ACTION_NAME_TO_IDX["HIGH_ENERGY_TURN"]

    def _wrapper_with_state(
        self,
        own_q: int, own_r: int, own_facing: int,
        enemy_q: int, enemy_r: int,
    ) -> SingleAgentWrapper:
        """Build a minimal wrapper exposing _env._state with two ships."""
        from types import SimpleNamespace

        from sfb.protocol.game_protocol import Facing, HexCoordSnapshot, ShipSnapshot

        w = _wrapper()
        w._env = SimpleNamespace()
        own_snap = ShipSnapshot(
            ship_id="own_ship",
            owner_id="p1",
            ship_class="CA",
            position=HexCoordSnapshot(q=own_q, r=own_r),
            facing=Facing(own_facing),
            speed=8,
        )
        enemy_snap = ShipSnapshot(
            ship_id="enemy_ship",
            owner_id="p2",
            ship_class="CA",
            position=HexCoordSnapshot(q=enemy_q, r=enemy_r),
            facing=Facing(0),
            speed=8,
        )
        w._env._state = SimpleNamespace()
        w._env._state.ships = {"own_ship": own_snap, "enemy_ship": enemy_snap}
        return w

    def test_returns_none_when_HET_not_in_mask(self):
        w = self._wrapper_with_state(0, 0, 0, 5, 0)
        mask = _mask(N_ACTIONS, [_RL_FIRE_START + 2])  # only FIRE_INTENSITY_2
        assert w._het_into_arc_idx(mask, "own_ship") is None

    def test_returns_none_when_state_missing(self):
        w = _wrapper()  # no _env at all
        mask = _mask(N_ACTIONS, [self._HET_IDX])
        assert w._het_into_arc_idx(mask, "own_ship") is None

    def test_returns_none_when_enemy_already_in_forward_arc(self):
        # own at (0,0) facing 0, enemy at (0,-5). The bearing 0→(0,-5)
        # depends on hex orientation but if it happens to be in FA(0),
        # the helper should NOT propose HET. Use bearing_to to compute
        # the actual bearing and place the enemy along it.
        from sfb.hex.coordinates import HexCoord
        # Sample a position; if it's already in FA we expect None
        own = HexCoord(0, 0)
        # Find a position whose bearing is exactly the ship's facing (0)
        # by walking through neighbours.
        for n in own.neighbors():
            if own.bearing_to(n) == 0:
                w = self._wrapper_with_state(0, 0, 0, n.q, n.r)
                break
        mask = _mask(N_ACTIONS, [self._HET_IDX])
        # Enemy at bearing 0 means FA(0)={5,0,1} includes 0 → no HET needed.
        assert w._het_into_arc_idx(mask, "own_ship") is None

    def test_returns_HET_when_one_HET_brings_enemy_into_arc(self):
        # Find a position whose bearing is exactly 2 (outside FA(0)={5,0,1}
        # but inside FA(1)={0,1,2}). A single HET 0→1 brings the enemy
        # into arc.
        from sfb.hex.coordinates import HexCoord
        own = HexCoord(0, 0)
        target_bearing = 2
        chosen = None
        for n in own.hexes_in_range(3):
            if n == own:
                continue
            if own.bearing_to(n) == target_bearing:
                chosen = n
                break
        assert chosen is not None, "test scaffold could not place an enemy at bearing 2"
        w = self._wrapper_with_state(0, 0, 0, chosen.q, chosen.r)
        mask = _mask(N_ACTIONS, [self._HET_IDX])
        assert w._het_into_arc_idx(mask, "own_ship") == self._HET_IDX

    def test_returns_none_when_enemy_in_rear_arc_not_recoverable_in_one_HET(self):
        # Place enemy at bearing 3 (directly behind facing 0). A single
        # HET reaches facing 1 (FA={0,1,2}) or facing 5 (FA={4,5,0}) —
        # neither contains 3. So no single-HET swings the enemy in.
        from sfb.hex.coordinates import HexCoord
        own = HexCoord(0, 0)
        chosen = None
        for n in own.hexes_in_range(3):
            if n == own:
                continue
            if own.bearing_to(n) == 3:
                chosen = n
                break
        assert chosen is not None
        w = self._wrapper_with_state(0, 0, 0, chosen.q, chosen.r)
        mask = _mask(N_ACTIONS, [self._HET_IDX])
        assert w._het_into_arc_idx(mask, "own_ship") is None
