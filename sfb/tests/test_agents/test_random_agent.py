"""Tests for RandomAgent -- legal action selection and reproducibility."""
import asyncio

import pytest
from agents.random_agent import RandomAgent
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
        legal_actions = [ActionType.MOVE_FORWARD, ActionType.TURN_LEFT, ActionType.TURN_RIGHT]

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


class TestRandomAgentBasics:
    """Test that random agent always picks from legal actions."""

    def test_player_type(self):
        agent = RandomAgent("p1")
        assert agent.get_player_type() == "random"

    def test_picks_legal_action(self):
        agent = RandomAgent("p1", seed=42)
        obs = _make_observation()

        for _ in range(20):
            action = asyncio.run(agent.request_action(obs))
            assert action.action_type in obs.legal_actions

    def test_single_legal_action(self):
        agent = RandomAgent("p1", seed=0)
        obs = _make_observation(legal_actions=[ActionType.HOLD_FIRE])

        action = asyncio.run(agent.request_action(obs))
        assert action.action_type == ActionType.HOLD_FIRE

    def test_no_legal_actions_raises(self):
        agent = RandomAgent("p1", seed=0)
        obs = _make_observation(legal_actions=[])

        with pytest.raises(ValueError, match="No legal actions"):
            asyncio.run(agent.request_action(obs))


class TestRandomAgentReproducibility:
    """Test that seeded agents produce deterministic sequences."""

    def test_seeded_reproducibility(self):
        actions_a = []
        actions_b = []

        for seed_list, target in [(42, actions_a), (42, actions_b)]:
            agent = RandomAgent("p1", seed=seed_list)
            obs = _make_observation()
            for _ in range(10):
                action = asyncio.run(agent.request_action(obs))
                target.append(action.action_type)

        assert actions_a == actions_b

    def test_different_seeds_differ(self):
        results = {}
        for seed in [1, 2]:
            agent = RandomAgent("p1", seed=seed)
            obs = _make_observation()
            actions = []
            for _ in range(20):
                action = asyncio.run(agent.request_action(obs))
                actions.append(action.action_type)
            results[seed] = actions

        # With 20 samples from 3 choices, different seeds should produce different sequences
        assert results[1] != results[2]


class TestRandomAgentParams:
    """Test parameter generation for complex actions."""

    def test_fire_weapon_has_target(self):
        agent = RandomAgent("p1", seed=42)
        obs = _make_observation(
            legal_actions=[ActionType.FIRE_WEAPON],
            include_enemy=True,
        )

        action = asyncio.run(agent.request_action(obs))
        assert action.action_type == ActionType.FIRE_WEAPON
        assert "target_id" in action.params
        assert action.params["target_id"] == "enemy1"

    def test_reinforce_shield_has_number(self):
        agent = RandomAgent("p1", seed=42)
        obs = _make_observation(legal_actions=[ActionType.REINFORCE_SHIELD])

        action = asyncio.run(agent.request_action(obs))
        assert action.params["shield_number"] in range(1, 7)

    def test_submit_eaf_has_allocation(self):
        agent = RandomAgent("p1", seed=42)
        obs = _make_observation(legal_actions=[ActionType.SUBMIT_EAF])

        action = asyncio.run(agent.request_action(obs))
        assert "movement" in action.params
        assert "weapons" in action.params


class TestRandomAgentPhases:
    """Test with action sets matching different game phases."""

    def test_movement_phase_actions(self):
        agent = RandomAgent("p1", seed=42)
        movement_actions = [
            ActionType.MOVE_FORWARD, ActionType.TURN_LEFT, ActionType.TURN_RIGHT,
            ActionType.SIDESLIP_LEFT, ActionType.SIDESLIP_RIGHT,
        ]
        obs = _make_observation(legal_actions=movement_actions)

        for _ in range(10):
            action = asyncio.run(agent.request_action(obs))
            assert action.action_type in movement_actions

    def test_combat_phase_actions(self):
        agent = RandomAgent("p1", seed=42)
        combat_actions = [ActionType.FIRE_WEAPON, ActionType.HOLD_FIRE]
        obs = _make_observation(legal_actions=combat_actions, include_enemy=True)

        for _ in range(10):
            action = asyncio.run(agent.request_action(obs))
            assert action.action_type in combat_actions

    def test_eaf_phase(self):
        agent = RandomAgent("p1", seed=42)
        obs = _make_observation(legal_actions=[ActionType.SUBMIT_EAF])

        action = asyncio.run(agent.request_action(obs))
        assert action.action_type == ActionType.SUBMIT_EAF
