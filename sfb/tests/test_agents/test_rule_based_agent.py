"""Tests for RuleBasedAgent -- heuristic priorities and edge cases."""
import asyncio

import pytest
from agents.rule_based_agent import RuleBasedAgent
from sfb.protocol.game_protocol import (
    ActionType,
    Facing,
    GameClock,
    GameStateSnapshot,
    HexCoordSnapshot,
    HexMapSnapshot,
    Observation,
    ScenarioSnapshot,
    ShipSnapshot,
    TurnPhase,
)


def _make_observation(
    player_id: str = "p1",
    legal_actions: list[ActionType] | None = None,
    include_enemy: bool = False,
) -> Observation:
    if legal_actions is None:
        legal_actions = [ActionType.MOVE_FORWARD, ActionType.TURN_LEFT]

    ships = {
        "ship1": ShipSnapshot(
            ship_id="ship1",
            owner_id=player_id,
            ship_class="CA",
            position=HexCoordSnapshot(q=10, r=10),
            facing=Facing.A,
            speed=8,
            shields=[30, 22, 22, 18, 22, 22],
        ),
    }
    if include_enemy:
        ships["enemy1"] = ShipSnapshot(
            ship_id="enemy1",
            owner_id="p2",
            ship_class="CA",
            position=HexCoordSnapshot(q=15, r=10),
            facing=Facing.D,
            speed=8,
            shields=[30, 22, 22, 18, 22, 22],
        )

    return Observation(
        player_id=player_id,
        visible_state=GameStateSnapshot(
            clock=GameClock(turn=1, impulse=1, phase=TurnPhase.IMPULSE_PROCEDURE),
            ships=ships,
            hex_map=HexMapSnapshot(width=40, height=30),
            scenario=ScenarioSnapshot(scenario_id="test", name="Test"),
        ),
        legal_actions=legal_actions,
    )


class TestRuleBasedAgentBasics:
    def test_player_type(self):
        agent = RuleBasedAgent("p1")
        assert agent.get_player_type() == "rule_based"

    def test_no_legal_actions_raises(self):
        agent = RuleBasedAgent("p1")
        obs = _make_observation(legal_actions=[])

        with pytest.raises(ValueError, match="No legal actions"):
            asyncio.run(agent.request_action(obs))


class TestMovementPreferences:
    """Test that rule-based agent prefers MOVE_FORWARD over turns."""

    def test_prefers_move_forward(self):
        agent = RuleBasedAgent("p1")
        obs = _make_observation(legal_actions=[
            ActionType.TURN_LEFT, ActionType.MOVE_FORWARD, ActionType.TURN_RIGHT,
        ])

        action = asyncio.run(agent.request_action(obs))
        assert action.action_type == ActionType.MOVE_FORWARD

    def test_turn_when_no_forward(self):
        agent = RuleBasedAgent("p1")
        obs = _make_observation(legal_actions=[
            ActionType.TURN_LEFT, ActionType.TURN_RIGHT,
        ])

        action = asyncio.run(agent.request_action(obs))
        assert action.action_type == ActionType.TURN_LEFT

    def test_sideslip_when_no_turn(self):
        agent = RuleBasedAgent("p1")
        obs = _make_observation(legal_actions=[
            ActionType.SIDESLIP_LEFT, ActionType.EMERGENCY_DECEL,
        ])

        action = asyncio.run(agent.request_action(obs))
        assert action.action_type == ActionType.SIDESLIP_LEFT


class TestCombatPriority:
    """Test that combat actions take priority over movement."""

    def test_fires_when_available(self):
        agent = RuleBasedAgent("p1")
        obs = _make_observation(
            legal_actions=[ActionType.MOVE_FORWARD, ActionType.FIRE_WEAPON],
            include_enemy=True,
        )

        action = asyncio.run(agent.request_action(obs))
        assert action.action_type == ActionType.FIRE_WEAPON

    def test_fire_weapon_targets_enemy(self):
        agent = RuleBasedAgent("p1")
        obs = _make_observation(
            legal_actions=[ActionType.FIRE_WEAPON],
            include_enemy=True,
        )

        action = asyncio.run(agent.request_action(obs))
        assert action.params["target_id"] == "enemy1"

    def test_launch_drone_priority(self):
        agent = RuleBasedAgent("p1")
        obs = _make_observation(
            legal_actions=[ActionType.MOVE_FORWARD, ActionType.LAUNCH_DRONE],
            include_enemy=True,
        )

        action = asyncio.run(agent.request_action(obs))
        assert action.action_type == ActionType.LAUNCH_DRONE


class TestEAFAllocation:
    def test_submits_eaf(self):
        agent = RuleBasedAgent("p1")
        obs = _make_observation(legal_actions=[ActionType.SUBMIT_EAF])

        action = asyncio.run(agent.request_action(obs))
        assert action.action_type == ActionType.SUBMIT_EAF
        assert "movement" in action.params


class TestShieldManagement:
    def test_reinforces_shield_when_only_option(self):
        agent = RuleBasedAgent("p1")
        obs = _make_observation(legal_actions=[ActionType.REINFORCE_SHIELD])

        action = asyncio.run(agent.request_action(obs))
        assert action.action_type == ActionType.REINFORCE_SHIELD


class TestFallback:
    def test_fallback_picks_first_legal(self):
        agent = RuleBasedAgent("p1")
        obs = _make_observation(legal_actions=[ActionType.USE_TRANSPORTER])

        action = asyncio.run(agent.request_action(obs))
        assert action.action_type == ActionType.USE_TRANSPORTER

    def test_hold_fire_as_only_option(self):
        agent = RuleBasedAgent("p1")
        obs = _make_observation(legal_actions=[ActionType.HOLD_FIRE])

        action = asyncio.run(agent.request_action(obs))
        assert action.action_type == ActionType.HOLD_FIRE
