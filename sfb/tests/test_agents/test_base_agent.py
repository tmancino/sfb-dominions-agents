"""Tests for BaseAgent abstract class and telemetry recording."""
import asyncio

import pytest
from agents.base_agent import BaseAgent
from sfb.protocol.game_protocol import (
    ActionType,
    Facing,
    GameClock,
    GameStateSnapshot,
    HexCoordSnapshot,
    HexMapSnapshot,
    Observation,
    PlayerAction,
    ScenarioSnapshot,
    ShipSnapshot,
    TurnPhase,
)


def _make_observation(player_id: str = "p1", legal_actions: list[ActionType] | None = None) -> Observation:
    """Build a real Observation for testing."""
    if legal_actions is None:
        legal_actions = [ActionType.MOVE_FORWARD, ActionType.TURN_LEFT]
    return Observation(
        player_id=player_id,
        visible_state=GameStateSnapshot(
            clock=GameClock(turn=1, impulse=1, phase=TurnPhase.IMPULSE_PROCEDURE),
            ships={
                "ship1": ShipSnapshot(
                    ship_id="ship1",
                    owner_id=player_id,
                    ship_class="CA",
                    position=HexCoordSnapshot(q=10, r=10),
                    facing=Facing.A,
                    speed=8,
                    shields=[30, 22, 22, 18, 22, 22],
                ),
            },
            hex_map=HexMapSnapshot(width=40, height=30),
            scenario=ScenarioSnapshot(scenario_id="test", name="Test Scenario"),
        ),
        legal_actions=legal_actions,
    )


class ConcreteAgent(BaseAgent):
    """Minimal concrete agent for testing BaseAgent."""

    def get_player_type(self) -> str:
        return "test"

    async def decide(self, observation: Observation) -> PlayerAction:
        return PlayerAction(
            player_id=self._player_id,
            ship_id="ship1",
            action_type=observation.legal_actions[0],
            params={},
        )


class TestBaseAgentAbstract:
    """Test that BaseAgent cannot be instantiated directly."""

    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            BaseAgent("p1")  # type: ignore[abstract]

    def test_concrete_instantiation(self):
        agent = ConcreteAgent("p1")
        assert agent.get_player_id() == "p1"
        assert agent.get_player_type() == "test"


class TestDecisionTelemetry:
    """Test decision timing and record accumulation."""

    def test_decision_records_start_empty(self):
        agent = ConcreteAgent("p1", game_id="game1")
        assert agent.get_decision_records() == []

    def test_decision_records_accumulate(self):
        agent = ConcreteAgent("p1", game_id="game1")
        obs = _make_observation("p1")

        asyncio.run(agent.request_action(obs))
        asyncio.run(agent.request_action(obs))
        asyncio.run(agent.request_action(obs))

        records = agent.get_decision_records()
        assert len(records) == 3

    def test_decision_record_fields(self):
        agent = ConcreteAgent("p1", game_id="game1")
        obs = _make_observation("p1")

        asyncio.run(agent.request_action(obs))

        record = agent.get_decision_records()[0]
        assert record.game_id == "game1"
        assert record.player_id == "p1"
        assert record.player_type == "test"
        assert record.wall_time_ms >= 0
        assert record.action_chosen.action_type == ActionType.MOVE_FORWARD
        assert record.legal_actions == [ActionType.MOVE_FORWARD, ActionType.TURN_LEFT]

    def test_wall_time_recorded(self):
        agent = ConcreteAgent("p1", game_id="game1")
        obs = _make_observation("p1")

        asyncio.run(agent.request_action(obs))

        record = agent.get_decision_records()[0]
        assert isinstance(record.wall_time_ms, float)
        assert record.wall_time_ms >= 0

    def test_observation_hash_populated(self):
        agent = ConcreteAgent("p1", game_id="game1")
        obs = _make_observation("p1")

        asyncio.run(agent.request_action(obs))

        record = agent.get_decision_records()[0]
        assert len(record.observation_hash) == 16
