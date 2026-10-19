"""Tests for PassiveAgent."""
from __future__ import annotations

import pytest
from agents.passive_agent import PassiveAgent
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
    legal_actions: list[ActionType],
    player_id: str = "player_a",
    ship_id: str = "ship_1",
) -> Observation:
    """Build a minimal observation with the given legal actions."""
    clock = GameClock(turn=1, impulse=1, phase=TurnPhase.IMPULSE_PROCEDURE)
    ship = ShipSnapshot(
        ship_id=ship_id,
        owner_id=player_id,
        ship_class="CA",
        display_name="Test Ship",
        faction="Federation",
        position=HexCoordSnapshot(q=10, r=10),
        facing=Facing.A,
        speed=0,
    )
    snap = GameStateSnapshot(
        clock=clock,
        ships={ship_id: ship},
        hex_map=HexMapSnapshot(width=40, height=30),
        scenario=ScenarioSnapshot(scenario_id="test", name="Test"),
    )
    return Observation(
        player_id=player_id,
        visible_state=snap,
        legal_actions=legal_actions,
    )


class TestPassiveAgent:
    """Test PassiveAgent behavior."""

    def setup_method(self):
        self.agent = PassiveAgent(player_id="player_a", game_id="test_game")

    def test_player_type(self):
        assert self.agent.get_player_type() == "passive"

    def test_player_id(self):
        assert self.agent.get_player_id() == "player_a"

    @pytest.mark.asyncio
    async def test_hold_position_for_movement(self):
        obs = _make_observation([
            ActionType.MOVE_FORWARD,
            ActionType.HOLD_POSITION,
            ActionType.TURN_LEFT,
        ])
        action = await self.agent.decide(obs)
        assert action.action_type == ActionType.HOLD_POSITION
        assert action.player_id == "player_a"

    @pytest.mark.asyncio
    async def test_hold_fire(self):
        obs = _make_observation([
            ActionType.FIRE_WEAPON,
            ActionType.HOLD_FIRE,
        ])
        action = await self.agent.decide(obs)
        assert action.action_type == ActionType.HOLD_FIRE

    @pytest.mark.asyncio
    async def test_submit_eaf(self):
        obs = _make_observation([ActionType.SUBMIT_EAF])
        action = await self.agent.decide(obs)
        assert action.action_type == ActionType.SUBMIT_EAF
        alloc = action.params.get("allocations", {})
        assert "LifeSup" in alloc
        assert alloc.get("Movement", 0) == 0

    @pytest.mark.asyncio
    async def test_submit_fire_decisions_empty(self):
        obs = _make_observation([ActionType.SUBMIT_FIRE_DECISIONS])
        action = await self.agent.decide(obs)
        assert action.action_type == ActionType.SUBMIT_FIRE_DECISIONS
        assert action.params.get("fire_orders") == []

    @pytest.mark.asyncio
    async def test_fallback_first_legal(self):
        obs = _make_observation([ActionType.REINFORCE_SHIELD])
        action = await self.agent.decide(obs)
        assert action.action_type == ActionType.REINFORCE_SHIELD

    @pytest.mark.asyncio
    async def test_no_legal_actions_raises(self):
        obs = _make_observation([])
        with pytest.raises(ValueError, match="No legal actions"):
            await self.agent.decide(obs)

    @pytest.mark.asyncio
    async def test_find_own_ship(self):
        obs = _make_observation(
            [ActionType.HOLD_POSITION],
            player_id="player_a",
            ship_id="my_ship",
        )
        action = await self.agent.decide(obs)
        assert action.ship_id == "my_ship"

    @pytest.mark.asyncio
    async def test_decision_records_via_request_action(self):
        """Test that request_action (from BaseAgent) records timing."""
        obs = _make_observation([ActionType.HOLD_FIRE])
        action = await self.agent.request_action(obs)
        assert action.action_type == ActionType.HOLD_FIRE
        records = self.agent.get_decision_records()
        assert len(records) == 1
        assert records[0].wall_time_ms >= 0
