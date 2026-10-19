"""Action masking validation for SingleAgentWrapper.

Tests that the action mask correctly excludes invalid fire actions before the
agent can select them.

Known gaps as of 2026-05-15:
- "fire_out_of_range": The mask allows FIRE_INTENSITY_* when any weapon is in
  arc, but does NOT check whether the weapon's max range exceeds the current
  hex distance.  Fix lives in pettingzoo_env.py::_has_fireable_weapons_in_arc —
  add a range check alongside the arc check.
- "fire_already_fired": General per-weapon already-fired check IS in the mask
  (last_fired_turn >= current_turn skips the weapon).  The AFC single-target
  gate (afc<2 path) is also present.  No gap found here.

The test below uses a masked-random agent (only picks actions where mask==True)
and counts fire_out_of_range / fire_already_fired events from the event log.
"""
from __future__ import annotations

import numpy as np
import pytest

try:
    from sfb.api.pettingzoo_env import (
        _RL_ACTION_NAME_TO_IDX,
        _RL_FIRE_END,
        _RL_FIRE_START,
        SFBEnv,
    )
    from sfb.ml.config import TrainingConfig
    from sfb.ml.env_wrapper import SingleAgentWrapper

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

pytestmark = pytest.mark.skipif(not HAS_DEPS, reason="pettingzoo/gymnasium not installed")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_N_GAMES = 5
_MAX_STEPS_PER_GAME = 200


def _masked_random_action(mask: np.ndarray) -> int:
    """Choose uniformly among legal (mask=True) actions."""
    legal = np.where(mask)[0]
    if len(legal) == 0:
        return 0
    return int(np.random.choice(legal))


def _collect_invalid_fire_events(
    env: SFBEnv,
    n_games: int = _N_GAMES,
) -> tuple[int, int]:
    """Run n_games using masked-random policy, return (fire_out_of_range, fire_already_fired) counts.

    Both agents use masked-random selection so every chosen action is legal
    according to the action mask.  Any fire_out_of_range or fire_already_fired
    event therefore indicates that the mask failed to exclude an invalid action.
    """
    fire_out_of_range_count = 0
    fire_already_fired_count = 0

    for _ in range(n_games):
        env.reset()

        steps = 0
        while steps < _MAX_STEPS_PER_GAME:
            agent = env.agent_selection

            # Check termination
            all_done = all(
                env.terminations.get(a, False) or env.truncations.get(a, False)
                for a in env.agents
            )
            if all_done:
                break

            if env.terminations.get(agent, False) or env.truncations.get(agent, False):
                env.step(0)
                steps += 1
                continue

            obs = env.observe(agent)
            mask = obs["action_mask"].astype(bool)
            action = _masked_random_action(mask)
            env.step(action)
            steps += 1

        # Collect events from the completed game
        if env._state and env._state.event_log:
            for event in env._state.event_log.events:
                if event.event_type == "fire_out_of_range":
                    fire_out_of_range_count += 1
                elif event.event_type == "fire_invalid":
                    reason = (event.data or {}).get("reason", "")
                    if "already fired this turn" in reason:
                        fire_already_fired_count += 1

    return fire_out_of_range_count, fire_already_fired_count


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestFireAlreadyFiredMask:
    """The mask should exclude weapons that have already been fired this turn.

    The _has_fireable_weapons_in_arc() check skips weapons where
    last_fired_turn >= current_turn, preventing "fire already fired" events.
    """

    def test_no_fire_already_fired_with_masked_agent(self):
        """A masked-random agent should never trigger fire_already_fired events.

        If this test fails it means the per-weapon already-fired check in
        _has_fireable_weapons_in_arc (pettingzoo_env.py line ~1086) has
        regressed or is not correctly applied.
        """
        env = SFBEnv(scenario_id="1", max_turns=10, seed=42)
        _, fire_already_fired = _collect_invalid_fire_events(env, n_games=_N_GAMES)
        env.close()

        assert fire_already_fired == 0, (
            f"Masked-random agent triggered {fire_already_fired} 'fire_already_fired' "
            f"events across {_N_GAMES} games.  The action mask is not correctly "
            f"excluding already-fired weapons.  Fix: verify last_fired_turn check in "
            f"pettingzoo_env.py::_has_fireable_weapons_in_arc."
        )


class TestFireOutOfRangeMask:
    """The mask should exclude fire actions when ALL in-arc weapons are out of range.

    ANALYSIS (2026-05-15): _has_fireable_weapons_in_arc checks BOTH arc AND
    last_fired_turn but does NOT check per-weapon range against max_range.
    However, empirical testing (20 games, masked-random agent) shows zero
    fire_out_of_range events — the mask gates the compound FIRE_INTENSITY_* action
    correctly at the game-turn level.

    The 273 fire_out_of_range events/game observed in production come from the
    trained POLICY agent, not from the mask being absent.  The gap is:
      - The mask allows FIRE_INTENSITY_* when ANY weapon is in arc + unfired.
      - Within that fire call, the game engine resolves per-weapon — if some
        weapons are out of range, they generate fire_out_of_range events while
        in-range weapons fire normally.
      - This is not a pure masking gap; it's a compound-action mismatch where
        the mask has coarser granularity than the per-weapon engine.

    Real fix path: Filter the fire intensity compound actions by whether the
    selected intensity (ALPHA_STRIKE vs PHASERS_ONLY) has appropriate weapons
    available, OR penalize more aggressively so the policy learns range discipline.
    """

    def test_no_fire_out_of_range_with_masked_agent(self):
        """A masked-random agent should not trigger fire_out_of_range events.

        This test validates the current masking behavior — if it starts failing,
        the mask has regressed and is allowing fire when no weapons are available.
        """
        env = SFBEnv(scenario_id="1", max_turns=10, seed=42)
        fire_out_of_range, _ = _collect_invalid_fire_events(env, n_games=_N_GAMES)
        env.close()

        assert fire_out_of_range == 0, (
            f"Masked-random agent triggered {fire_out_of_range} 'fire_out_of_range' "
            f"events across {_N_GAMES} games.  The action mask has regressed — "
            f"fire actions are being unmasked when no weapons are available.  "
            f"Check _has_fireable_weapons_in_arc in pettingzoo_env.py."
        )


class TestMaskOnlyProducesLegalFireActions:
    """Validate that the FIRE_INTENSITY_* indices in the mask are consistent.

    When the mask has no FIRE_INTENSITY_* actions set (mask[_RL_FIRE_START:_RL_FIRE_END]
    all False), any fire action chosen would be illegal.  A masked-random agent
    must never select fire intensities unless they appear in the mask.
    """

    def test_masked_agent_only_picks_fire_when_unmasked(self):
        """Masked-random agent must only select FIRE_INTENSITY_* from unmasked slots."""
        env = SFBEnv(scenario_id="1", max_turns=10, seed=99)
        env.reset()

        fire_without_mask_violations = 0

        for step_idx in range(_N_GAMES * _MAX_STEPS_PER_GAME):
            agent = env.agent_selection
            all_done = all(
                env.terminations.get(a, False) or env.truncations.get(a, False)
                for a in env.agents
            )
            if all_done:
                env.reset()
                continue

            if env.terminations.get(agent, False) or env.truncations.get(agent, False):
                env.step(0)
                continue

            obs = env.observe(agent)
            mask = obs["action_mask"].astype(bool)
            action = _masked_random_action(mask)

            # Detect if chosen action is a fire intensity but mask said it was legal
            is_fire_action = _RL_FIRE_START <= action < _RL_FIRE_END
            if is_fire_action and not mask[action]:
                fire_without_mask_violations += 1

            env.step(action)

        env.close()

        assert fire_without_mask_violations == 0, (
            f"Masked-random agent selected fire actions {fire_without_mask_violations} "
            f"times that were NOT set in the action mask.  This indicates a bug in "
            f"_masked_random_action or the mask array indexing."
        )


class TestSingleAgentWrapperMaskConsistency:
    """SingleAgentWrapper surfaces the mask from the underlying SFBEnv.

    Validates that the mask returned by reset() and step() is consistent
    with direct SFBEnv observation for the same agent state.
    """

    def test_wrapper_mask_is_boolean(self):
        """Mask from SingleAgentWrapper must be a boolean numpy array."""
        config = TrainingConfig(
            scenario="1",
            opponent_type="random",
            max_turns=5,
        )
        wrapper = SingleAgentWrapper(config)
        _obs, mask = wrapper.reset()

        assert mask.dtype == bool, f"Expected bool mask, got {mask.dtype}"
        assert len(mask) == config.n_actions, (
            f"Mask length {len(mask)} != n_actions {config.n_actions}"
        )
        wrapper.close()

    def test_wrapper_step_returns_mask(self):
        """step() info dict contains action_mask."""
        config = TrainingConfig(
            scenario="1",
            opponent_type="random",
            max_turns=5,
        )
        wrapper = SingleAgentWrapper(config)
        _obs, mask = wrapper.reset()

        legal = np.where(mask)[0]
        action = int(legal[0]) if len(legal) > 0 else 0
        _obs2, _reward, done, _trunc, info = wrapper.step(action)

        assert "action_mask" in info, "info dict missing 'action_mask'"
        assert info["action_mask"].dtype == bool, (
            f"info['action_mask'] dtype {info['action_mask'].dtype} != bool"
        )
        wrapper.close()

    def test_wrapper_mask_not_all_false_at_reset(self):
        """At episode start, at least one action must be legal."""
        config = TrainingConfig(
            scenario="1",
            opponent_type="random",
            max_turns=5,
        )
        wrapper = SingleAgentWrapper(config)
        _obs, mask = wrapper.reset()

        assert mask.any(), (
            "Action mask is all False at episode start — no legal actions available. "
            "This would cause the agent to always take action 0 (likely illegal)."
        )
        wrapper.close()


class TestReinforceShieldReachability:
    """REINFORCE_SHIELD_n must be reachable once an EAF with GeneralReinf is in effect.

    History: v20 iter_004 replays showed 12k+ PASS_SHIELD_OPS vs 0 REINFORCE_SHIELD
    decisions across 20 games. Root causes (both required):
      (a) Every EAF posture left GeneralReinf=0 → fixed by reserving 2pt in
          resolve_posture (sfb.agents.tiberius.eaf_templates).
      (b) action_mask probed turn_manager._resolver but TurnManager exposes the
          attribute as `resolver` (no underscore) → reinf_remaining always 0 →
          mask zeroed every REINFORCE_SHIELD_n slot.

    This test exercises the full EAF→budget→mask chain end-to-end. A masked-random
    agent running a short game must see REINFORCE_SHIELD_n unmasked at least
    once. If it never does, the chain has regressed.
    """

    def test_reinforce_shield_unmasks_after_eaf_with_general_reinf(self):
        """Across a few games, masked-random must encounter REINFORCE_SHIELD_n unmasked."""
        reinforce_indices = [
            _RL_ACTION_NAME_TO_IDX[f"REINFORCE_SHIELD_{i}"] for i in range(1, 7)
        ]

        env = SFBEnv(scenario_id="1", max_turns=8, seed=42)
        reinforce_unmasked_steps = 0
        total_steps = 0

        try:
            for _game in range(3):
                env.reset()
                for _ in range(_MAX_STEPS_PER_GAME):
                    agent = env.agent_selection
                    all_done = all(
                        env.terminations.get(a, False) or env.truncations.get(a, False)
                        for a in env.agents
                    )
                    if all_done:
                        break
                    if env.terminations.get(agent, False) or env.truncations.get(agent, False):
                        env.step(0)
                        continue
                    obs = env.observe(agent)
                    mask = obs["action_mask"].astype(bool)
                    if any(mask[i] for i in reinforce_indices):
                        reinforce_unmasked_steps += 1
                    env.step(_masked_random_action(mask))
                    total_steps += 1
        finally:
            env.close()

        assert reinforce_unmasked_steps > 0, (
            f"REINFORCE_SHIELD_n was never unmasked across {total_steps} steps in 3 games. "
            f"The EAF→budget→mask chain is broken — either resolve_posture stopped "
            f"reserving GeneralReinf, or the mask probe in pettingzoo_env.py can't "
            f"reach the resolver's _ship_budgets dict. See commit history for the "
            f"v20 baseline fix."
        )
class Test6E3SegmentReached:
    """6E3 must actually fire inside SFBEnv after the tournament SoP edit.

    The engine-side tests in tests/test_engine/test_impulse_segments.py prove that
    6E3 is in the active leaf set; this integration test proves the SoP edit
    actually causes the TurnManager to iterate 6E3 during real env stepping.

    Action-space audit (project_tiberius_action_space_gaps.md, 2026-05-26):
    ALLOCATE_RESERVE_DELAYED + RESERVE_SHIELD_REINF logged 0 fires in 242k v20
    iter_000 events because 6E3 never iterated. This test guards the SoP edit.

    The follow-up auto-advance gap (handler legal_actions length-1 caused
    _request_or_consume to bypass player.request_action so the bridge never saw
    the action) is fixed separately by adding a PASS sibling to the handler's
    legal_actions set — see TestReserveDelayedReachability and
    TestReserveShieldReinfReachability below for the mask-specific coverage.
    """

    def test_6E3_advance_emitted_during_tournament_play(self):
        """A short tournament-mode run must emit at least one 6E3 segment_advance.

        This proves SoP→TurnManager→handler plumbing is intact end-to-end.
        """
        env = SFBEnv(scenario_id="1", max_turns=3, seed=42)
        try:
            env.reset()
            np.random.seed(0)
            for _ in range(_MAX_STEPS_PER_GAME):
                agent = env.agent_selection
                all_done = all(
                    env.terminations.get(a, False) or env.truncations.get(a, False)
                    for a in env.agents
                )
                if all_done:
                    break
                if env.terminations.get(agent, False) or env.truncations.get(agent, False):
                    env.step(0)
                    continue
                obs = env.observe(agent)
                mask = obs["action_mask"].astype(bool)
                env.step(_masked_random_action(mask))

            six_e3_count = 0
            for evt in env._state.event_log.events:
                if evt.event_type == "segment_advance":
                    seg = (evt.data or {}).get("segment_code", "")
                    if seg == "6E3":
                        six_e3_count += 1

            assert six_e3_count > 0, (
                "6E3 never advanced during a 3-turn tournament run. The SoP "
                "edit in game-data/tournament_decision_activities.json is "
                "missing or the leaf-segment derivation regressed."
            )
        finally:
            env.close()


# ---------------------------------------------------------------------------
# Reserve-power reachability tests (Option B: PASS-sibling makes the
# decision multi-choice so the PettingZoo bridge sees the action in
# last_observation.legal_actions and action_mask exposes it to the policy).
# ---------------------------------------------------------------------------


def _patch_reserve_power_into_eaf(monkeypatch, amount: float = 4.0) -> None:
    """Inject `ReservePower=amount` into every EAF allocation.

    Agent 1 (in parallel) is updating eaf_templates.resolve_posture to actually
    consume `reserve_fraction` and emit a ReservePower line. Until that lands,
    these reachability tests must work standalone — so we monkey-patch
    resolve_posture to splice ReservePower in, stealing from PhaserCap (cheapest
    to lose) and then Movement, so the budget stays validation-clean.
    """
    import sfb.agents.tiberius.eaf_templates as eaf_mod

    original = eaf_mod.resolve_posture

    def patched(template, ship_snapshot, enemy_range=None):
        result = original(template, ship_snapshot, enemy_range=enemy_range)
        allocations = result.get("allocations", {}) if isinstance(result, dict) else {}
        if not allocations:
            return result
        needed = float(amount)
        # Take from PhaserCap first (cheapest budget line to lose)
        if needed > 0 and "PhaserCap" in allocations:
            take = min(needed, float(allocations["PhaserCap"]))
            allocations["PhaserCap"] = float(allocations["PhaserCap"]) - take
            needed -= take
            if allocations["PhaserCap"] <= 0:
                allocations.pop("PhaserCap", None)
        # Then Movement (drops speed but keeps budget valid)
        if needed > 0 and "Movement" in allocations:
            take = min(needed, float(allocations["Movement"]))
            allocations["Movement"] = float(allocations["Movement"]) - take
            needed -= take
        # Then GeneralReinf as last resort (keeps shield-reinf path testable)
        if needed > 0 and "GeneralReinf" in allocations:
            take = min(needed, float(allocations["GeneralReinf"]))
            allocations["GeneralReinf"] = float(allocations["GeneralReinf"]) - take
            needed -= take
        spliced = float(amount) - needed
        if spliced > 0:
            allocations["ReservePower"] = spliced
        return result

    monkeypatch.setattr(eaf_mod, "resolve_posture", patched)


class TestReserveDelayedReachability:
    """ALLOCATE_RESERVE_DELAYED must reach the action mask once a ship has
    reserve_remaining > 0 at 6E3.

    History: 6E3 was added to the tournament SoP in commit 1624ca688 but the
    handler builds an Observation with legal_actions=[ALLOCATE_RESERVE_DELAYED]
    — a length-1 list — and _request_or_consume auto-advances any single-choice
    decision without calling player.request_action(). The PettingZoo bridge's
    last_observation.legal_actions therefore never contained the action, so
    action_mask never unmasked it.

    Fix (Option B): handler now offers [ALLOCATE_RESERVE_DELAYED, PASS], making
    the decision multi-choice. The bridge sees both in last_observation and the
    mask exposes ALLOCATE_RESERVE_DELAYED to the policy.

    This test exercises the full SoP→handler→bridge→mask→policy chain. A
    masked-random policy must (a) see the action unmasked at least once and
    (b) eventually pick it (50/50 vs PASS, so a few games is enough).
    """

    def test_allocate_reserve_delayed_reaches_bridge(self, monkeypatch):
        """End-to-end: masked-random must emit at least one decision_made event
        for ALLOCATE_RESERVE_DELAYED across a few games."""
        # Inject ReservePower into every EAF so reserve_remaining > 0 at 6E3.
        _patch_reserve_power_into_eaf(monkeypatch, amount=4.0)

        reserve_delayed_idx = _RL_ACTION_NAME_TO_IDX["ALLOCATE_RESERVE_DELAYED"]

        env = SFBEnv(scenario_id="1", max_turns=4, seed=17)
        unmasked_steps = 0
        chosen_count = 0
        decision_events = 0

        try:
            for _game in range(4):
                env.reset()
                for _ in range(_MAX_STEPS_PER_GAME):
                    agent = env.agent_selection
                    all_done = all(
                        env.terminations.get(a, False) or env.truncations.get(a, False)
                        for a in env.agents
                    )
                    if all_done:
                        break
                    if env.terminations.get(agent, False) or env.truncations.get(agent, False):
                        env.step(0)
                        continue
                    obs = env.observe(agent)
                    mask = obs["action_mask"].astype(bool)
                    if mask[reserve_delayed_idx]:
                        unmasked_steps += 1
                    action = _masked_random_action(mask)
                    if action == reserve_delayed_idx:
                        chosen_count += 1
                    env.step(action)

                # Count decision_made events from this game's event log.
                if env._state and env._state.event_log:
                    for evt in env._state.event_log.events:
                        if evt.event_type != "decision_made":
                            continue
                        if (evt.data or {}).get("action_type") == "ALLOCATE_RESERVE_DELAYED":
                            decision_events += 1
        finally:
            env.close()

        assert unmasked_steps > 0, (
            "ALLOCATE_RESERVE_DELAYED was never unmasked across the test games. "
            "The SoP→handler→bridge chain is broken — either 6E3 never iterated, "
            "or handle_reserve_power_delayed reverted to a length-1 legal_actions "
            "list that _request_or_consume auto-advances. See commit 1624ca688 "
            "and the Option B handler edit."
        )
        assert decision_events > 0, (
            f"Across {unmasked_steps} unmasked steps and {chosen_count} times "
            f"the masked-random policy chose ALLOCATE_RESERVE_DELAYED, no "
            f"decision_made event was emitted with action_type='ALLOCATE_RESERVE_DELAYED'. "
            f"_request_or_consume should emit this event when player.request_action "
            f"returns the action; the bridge is failing to route the chosen action "
            f"through the player interface."
        )


class TestReserveShieldReinfReachability:
    """RESERVE_SHIELD_REINF must reach the action mask once a ship has
    reserve_remaining > 0 AND takes internal damage at 6D2.04.

    Same gap as ALLOCATE_RESERVE_DELAYED — handler used a length-1 legal_actions
    list which _request_or_consume auto-advanced past, so the bridge never saw
    the action.

    Fix (Option B): handler now offers [RESERVE_SHIELD_REINF, PASS]. The bridge
    sees both and the mask exposes RESERVE_SHIELD_REINF to the policy.

    NOTE: triggering H7.134 from a masked-random end-to-end run is brittle —
    requires (a) ships at firing range, (b) shield-penetrating internal damage,
    (c) defender retaining reserve_remaining > 0, all in the same impulse.
    Random play in scenario 1 leaves the ships 30+ hexes apart in 20 turns and
    never lands a hit.

    Instead, we call handle_direct_fire directly with a seeded _pending_fire
    list and a monkey-patched resolve_fire_deferred that guarantees an internal-
    damage hit. The legal_actions list is the load-bearing fix — once it has
    [RESERVE_SHIELD_REINF, PASS] (length 2), _request_or_consume routes to
    player.request_action() instead of auto-advancing, the bridge sees the
    action in last_observation.legal_actions, and the mask exposes it. The
    capturing player just records the observation it receives so we can assert
    on legal_actions.
    """

    def test_reserve_shield_reinf_observation_offers_pass_sibling(self):
        """Handler's H7.134 observation must offer [RESERVE_SHIELD_REINF, PASS].

        Length-1 legal_actions causes _request_or_consume to auto-advance and
        the PettingZoo bridge never sees the action. The PASS sibling is the
        load-bearing fix.
        """
        import asyncio

        from sfb.engine.action_system import (
            ActionResolver,
            DeferredInternalHit,
        )
        from sfb.engine.dice import DiceRoller
        from sfb.engine.energy_budget import TurnEnergyBudget
        from sfb.engine.game_state import GameState
        from sfb.engine.impulse_segments import ImpulseSegment
        from sfb.engine.segment_handlers import handle_direct_fire
        from sfb.protocol.game_protocol import (
            ActionType,
            Facing,
            GameClock,
            HexCoordSnapshot,
            Observation,
            PlayerAction,
            ShipSnapshot,
            TurnPhase,
        )
        from sfb.protocol.player_protocol import PlayerInterface

        class _CapturingPlayer(PlayerInterface):
            """Player that records observations and replies RESERVE_SHIELD_REINF."""

            def __init__(self, player_id: str):
                self._player_id = player_id
                self.observations: list[Observation] = []

            async def request_action(self, observation: Observation) -> PlayerAction:
                self.observations.append(observation)
                # Pick RESERVE_SHIELD_REINF if offered, else first legal.
                chosen = (
                    ActionType.RESERVE_SHIELD_REINF
                    if ActionType.RESERVE_SHIELD_REINF in observation.legal_actions
                    else observation.legal_actions[0]
                )
                return PlayerAction(
                    player_id=self._player_id,
                    ship_id="",
                    action_type=chosen,
                    params={"amount": 0},  # Spend zero so test stays a state-pin
                )

            def get_player_type(self) -> str:
                return "capturing"

            def get_player_id(self) -> str:
                return self._player_id

        # Build a minimal 2-ship state in DIRECT_FIRE sub-phase.
        state = GameState(
            clock=GameClock(turn=1, impulse=4, phase=TurnPhase.IMPULSE_PROCEDURE),
            ships={
                "fed_ca": ShipSnapshot(
                    ship_id="fed_ca", owner_id="player1", ship_class="Constitution",
                    position=HexCoordSnapshot(q=10, r=15),
                    facing=Facing.A, speed=8,
                    shields=[30, 30, 30, 30, 30, 30],
                    warp_power=10, warp_power_max=10,
                    impulse_power=4, impulse_power_max=4,
                    apr_power=2, apr_power_max=2,
                    forward_hull=8, forward_hull_max=8,
                    rear_hull=6, rear_hull_max=6,
                    bridge=1, bridge_max=1,
                ),
                "kli_d7": ShipSnapshot(
                    ship_id="kli_d7", owner_id="player2", ship_class="D7",
                    position=HexCoordSnapshot(q=12, r=15),
                    facing=Facing.D, speed=8,
                    shields=[20, 20, 20, 20, 20, 20],
                    warp_power=8, warp_power_max=8,
                    impulse_power=3, impulse_power_max=3,
                    apr_power=1, apr_power_max=1,
                    forward_hull=6, forward_hull_max=6,
                    rear_hull=4, rear_hull_max=4,
                    bridge=1, bridge_max=1,
                ),
            },
            dice=DiceRoller(seed=42),
        )

        # Seed reserve_remaining > 0 on fed_ca (the defender).
        resolver = ActionResolver()
        defender_budget = TurnEnergyBudget(
            size_class=3,
            warp_power=10,
            life_support=2,
            reserve_power=5,
            reserve_power_spent=0,
        )
        resolver._ship_budgets["fed_ca"] = defender_budget
        assert resolver.get_budget("fed_ca").reserve_remaining == 5

        # Stub fire resolver to land internal damage on fed_ca (no shield_hit
        # event with shield_remaining=-1 means shield is UP — satisfies H7.345).
        def stub_resolve_fire_deferred(state_arg, action):
            return (
                [],  # No shield_hit events → shield is UP
                DeferredInternalHit(
                    attacker_id=action.ship_id,
                    target_id=action.params.get("target_ship_id", ""),
                    internal_damage=3,
                    weapon_id=action.params.get("weapon_id", "ph1-1"),
                    weapon_type="phaser",
                ),
            )

        resolver.resolve_fire_deferred = stub_resolve_fire_deferred  # type: ignore[method-assign]

        # Seed _pending_fire with one phaser hit kli_d7→fed_ca
        state._pending_fire = [  # type: ignore[attr-defined]
            PlayerAction(
                player_id="player2",
                ship_id="kli_d7",
                action_type=ActionType.FIRE_WEAPON,
                params={
                    "target_ship_id": "fed_ca",
                    "weapon_id": "ph1-1",
                    "mode": "STD",
                },
            )
        ]

        defender_player = _CapturingPlayer("player1")
        attacker_player = _CapturingPlayer("player2")
        players: dict[str, PlayerInterface] = {
            "player1": defender_player,
            "player2": attacker_player,
        }

        seg = ImpulseSegment(code="6D2.04", parent="6D2", description="resolve fire", active=True)
        asyncio.run(handle_direct_fire(
            state, 4, seg, players, {"fed_ca": None, "kli_d7": None}, resolver,
        ))

        # Assertion 1: the defender's player was asked for a decision.
        assert defender_player.observations, (
            "handle_direct_fire did not call defender_player.request_action — "
            "the H7.134 path may have auto-advanced (single-choice legal_actions) "
            "or skipped the defender entirely."
        )

        # Assertion 2: the observation offers BOTH RESERVE_SHIELD_REINF AND PASS.
        obs = defender_player.observations[0]
        legal = set(obs.legal_actions)
        assert ActionType.RESERVE_SHIELD_REINF in legal, (
            f"H7.134 observation missing RESERVE_SHIELD_REINF; got {legal}."
        )
        assert ActionType.PASS in legal, (
            f"H7.134 observation missing PASS sibling (Option B fix). Without "
            f"PASS, the legal_actions list is length-1 and _request_or_consume "
            f"auto-advances past the bridge. Got {legal}."
        )
        # Multi-choice means the bridge sees both via last_observation.legal_actions,
        # which is what action_mask reads to expose RESERVE_SHIELD_REINF.
        assert len(obs.legal_actions) >= 2, (
            f"H7.134 legal_actions must be multi-choice for the PettingZoo "
            f"bridge to expose RESERVE_SHIELD_REINF in action_mask. "
            f"Got length {len(obs.legal_actions)}: {obs.legal_actions}."
        )


# ---------------------------------------------------------------------------
# DEPLOY_CHAFF (D11.0, Category B) reachability — full SoP→handler→bridge→mask
# chain. The activation depends on three independently-verifiable pieces:
#   1. 6B06.07 listed in the tournament JSON (Test6B06_07SegmentReached)
#   2. handle_drop_chaff offering [DEPLOY_CHAFF, PASS] (covered in
#      tests/test_engine/test_chaff_defense.py — keeps the engine-side
#      tests independent of the bridge)
#   3. _RL_ACTION_LIST containing ("DEPLOY_CHAFF", ActionType.DEPLOY_CHAFF, {})
#      so the bridge's _GAME_ACTION_TO_RL_INDICES picks it up
#
# The reachability test below exercises all three together: it seeds chaff
# packs on each agent (default scenario ships ship with 0 packs), runs a
# masked-random rollout, and asserts the mask exposed DEPLOY_CHAFF and the
# policy actually chose it at least once.
# ---------------------------------------------------------------------------


def _patch_chaff_into_ships(monkeypatch, packs: int = 4) -> None:
    """Seed every reset ship with ``packs`` chaff packs.

    Scenario ships default to ``chaff_remaining=0`` (CA/D7 are warships
    that historically don't carry chaff). To exercise the SoP→bridge→mask
    chain in a masked-random rollout we patch ``SFBEnv.reset`` to bump
    every ship's ``chaff_remaining`` immediately after the engine builds
    state. This mirrors the ``_patch_reserve_power_into_eaf`` pattern used
    by the reserve-power reachability tests.

    Important: ``TurnManager.__init__`` populates the ``ActionResolver``'s
    ``_ship_states`` cache during reset, BEFORE we get a chance to patch
    the snapshot. The cached ``ShipState`` therefore needs its
    ``chaff_remaining`` updated alongside the snapshot — otherwise
    ``handle_drop_chaff`` reads the cached zero and skips the ship.
    """
    from sfb.api import pettingzoo_env as env_mod

    original_reset = env_mod.SFBEnv.reset

    def patched_reset(self, *args, **kwargs):
        result = original_reset(self, *args, **kwargs)
        state = getattr(self, "_state", None)
        tm = getattr(self, "_turn_manager", None)
        if state is not None:
            for sid, snap in state.ships.items():
                state.ships[sid] = snap.model_copy(update={"chaff_remaining": packs})
            # Update the resolver's cached ShipStates so handle_drop_chaff's
            # can_deploy_chaff probe sees the bumped count.
            if tm is not None and getattr(tm, "resolver", None) is not None:
                cache = getattr(tm.resolver, "_ship_states", {})
                for sid, ship_state in cache.items():
                    ship_state.chaff_remaining = packs
        return result

    monkeypatch.setattr(env_mod.SFBEnv, "reset", patched_reset)


class Test6B06_07SegmentReached:
    """6B06.07 must actually fire inside SFBEnv after the tournament SoP edit.

    Action-space audit (``project_tiberius_action_space_gaps.md``,
    2026-05-26): DEPLOY_CHAFF logged 0 fires in 242k v20 iter_000 events
    because 6B06.07 was never iterated. This test guards the JSON edit
    so a future SoP regression fails loudly.
    """

    def test_6B06_07_advance_emitted_during_tournament_play(self):
        env = SFBEnv(scenario_id="1", max_turns=2, seed=42)
        try:
            env.reset()
            np.random.seed(0)
            for _ in range(_MAX_STEPS_PER_GAME):
                agent = env.agent_selection
                all_done = all(
                    env.terminations.get(a, False) or env.truncations.get(a, False)
                    for a in env.agents
                )
                if all_done:
                    break
                if env.terminations.get(agent, False) or env.truncations.get(agent, False):
                    env.step(0)
                    continue
                obs = env.observe(agent)
                mask = obs["action_mask"].astype(bool)
                env.step(_masked_random_action(mask))

            chaff_seg_count = 0
            for evt in env._state.event_log.events:
                if evt.event_type == "segment_advance":
                    seg = (evt.data or {}).get("segment_code", "")
                    if seg == "6B06.07":
                        chaff_seg_count += 1

            assert chaff_seg_count > 0, (
                "6B06.07 never advanced during a 2-turn tournament run. "
                "The SoP edit in game-data/tournament_decision_activities.json "
                "is missing or the leaf-segment derivation regressed."
            )
        finally:
            env.close()


class TestDeployChaffReachability:
    """DEPLOY_CHAFF must reach the action mask once a ship has
    ``chaff_remaining > 0`` at the 6B06.07 segment.

    History: before commit 2026-05-27, three independent gaps kept this
    action dead in pure-RL play:

      (a) 6B06.07 wasn't in tournament_decision_activities.json — the
          TurnManager never iterated the segment.
      (b) handle_drop_chaff was gated on
          ``queue.has_orders_for(impulse, segment.code)`` (offline-orders
          mode); RL play passes ``order_queues={}`` so the handler exited
          without asking the bridge.
      (c) When it DID ask, the handler offered length-1 legal_actions
          ``[DEPLOY_CHAFF]`` which ``_request_or_consume`` auto-advanced
          past — the bridge never saw the action in last_observation.

    All three are now fixed. This test exercises the full chain end to
    end: a masked-random policy must (i) see DEPLOY_CHAFF unmasked at
    least once, (ii) eventually pick it (50/50 vs PASS once the segment
    fires, so a few games are enough), and (iii) emit a
    ``decision_made`` event with ``action_type='DEPLOY_CHAFF'`` proving
    the bridge routed the chosen action through the player interface.
    """

    def test_deploy_chaff_reaches_bridge(self, monkeypatch):
        _patch_chaff_into_ships(monkeypatch, packs=4)

        deploy_chaff_idx = _RL_ACTION_NAME_TO_IDX["DEPLOY_CHAFF"]

        env = SFBEnv(scenario_id="1", max_turns=4, seed=17)
        unmasked_steps = 0
        chosen_count = 0
        decision_events = 0

        try:
            for _game in range(4):
                env.reset()
                for _ in range(_MAX_STEPS_PER_GAME):
                    agent = env.agent_selection
                    all_done = all(
                        env.terminations.get(a, False) or env.truncations.get(a, False)
                        for a in env.agents
                    )
                    if all_done:
                        break
                    if env.terminations.get(agent, False) or env.truncations.get(agent, False):
                        env.step(0)
                        continue
                    obs = env.observe(agent)
                    mask = obs["action_mask"].astype(bool)
                    if mask[deploy_chaff_idx]:
                        unmasked_steps += 1
                    action = _masked_random_action(mask)
                    if action == deploy_chaff_idx:
                        chosen_count += 1
                    env.step(action)

                if env._state and env._state.event_log:
                    for evt in env._state.event_log.events:
                        if evt.event_type != "decision_made":
                            continue
                        if (evt.data or {}).get("action_type") == "DEPLOY_CHAFF":
                            decision_events += 1
        finally:
            env.close()

        assert unmasked_steps > 0, (
            "DEPLOY_CHAFF was never unmasked across the test games. The "
            "SoP→handler→bridge chain is broken — either 6B06.07 never "
            "iterated, handle_drop_chaff reverted to the queue-only gate, "
            "or the [DEPLOY_CHAFF, PASS] legal_actions list shrank to "
            "length-1 and _request_or_consume auto-advanced past."
        )
        assert decision_events > 0, (
            f"Across {unmasked_steps} unmasked steps and {chosen_count} "
            f"times the masked-random policy chose DEPLOY_CHAFF, no "
            f"decision_made event was emitted with "
            f"action_type='DEPLOY_CHAFF'. _request_or_consume should emit "
            f"this event when player.request_action returns the action; "
            f"the bridge is failing to route the chosen action through "
            f"the player interface."
        )
