"""Tests for CLIAgent and OrderFileAgent player interfaces."""
from __future__ import annotations

import pytest
from sfb.agents.cli_agent import CLIAgent
from sfb.agents.order_file_agent import OrderFileAgent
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
    TurnOrders,
    TurnPhase,
)
from sfb.protocol.player_protocol import PlayerInterface

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_ship(ship_id: str = "ship1", owner: str = "p1") -> ShipSnapshot:
    return ShipSnapshot(
        ship_id=ship_id,
        owner_id=owner,
        ship_class="CA",
        faction="FED",
        position=HexCoordSnapshot(q=10, r=10),
        facing=Facing.A,
        speed=8,
        shields=[30, 28, 28, 28, 28, 30],
        shields_max=[30, 28, 28, 28, 28, 30],
        forward_hull=10,
        forward_hull_max=10,
        rear_hull=8,
        rear_hull_max=8,
        warp_power=20,
        warp_power_max=20,
        impulse_power=4,
        impulse_power_max=4,
        battery=4,
        battery_max=4,
    )


def _make_observation(
    player_id: str = "p1",
    legal_actions: list[ActionType] | None = None,  # None = default set; [] = empty
    impulse: int = 1,
    segment_code: str = "",
) -> Observation:
    ship = _make_ship(owner=player_id)
    return Observation(
        player_id=player_id,
        visible_state=GameStateSnapshot(
            clock=GameClock(turn=1, impulse=impulse, phase=TurnPhase.IMPULSE_PROCEDURE),
            ships={"ship1": ship},
            hex_map=HexMapSnapshot(width=40, height=30),
            scenario=ScenarioSnapshot(scenario_id="test", name="Test"),
        ),
        legal_actions=legal_actions if legal_actions is not None else [ActionType.MOVE_FORWARD, ActionType.HOLD_FIRE],
        segment_code=segment_code,
    )


# ---------------------------------------------------------------------------
# CLIAgent — basic properties
# ---------------------------------------------------------------------------

class TestCLIAgentProperties:
    def test_player_id(self):
        agent = CLIAgent("p1", "ship1")
        assert agent.get_player_id() == "p1"

    def test_player_type(self):
        agent = CLIAgent("p1")
        assert agent.get_player_type() == "cli"

    def test_is_player_interface(self):
        agent = CLIAgent("p1")
        assert isinstance(agent, PlayerInterface)

    def test_supports_turn_orders_false(self):
        agent = CLIAgent("p1")
        assert agent.supports_turn_orders() is False


# ---------------------------------------------------------------------------
# CLIAgent — display and param helpers
# ---------------------------------------------------------------------------

class TestCLIAgentHelpers:
    def test_display_state_summary(self, capsys):
        agent = CLIAgent("p1", "ship1")
        obs = _make_observation()
        agent._display_state_summary(obs)
        captured = capsys.readouterr()
        assert "Turn 1" in captured.out
        assert "Impulse 1" in captured.out
        assert "CA" in captured.out
        assert "Speed: 8" in captured.out

    def test_display_includes_segment_code(self, capsys):
        agent = CLIAgent("p1", "ship1")
        obs = _make_observation(segment_code="6D1.02")
        agent._display_state_summary(obs)
        captured = capsys.readouterr()
        assert "6D1.02" in captured.out

    def test_prompt_fire_weapon_params(self, monkeypatch):
        agent = CLIAgent("p1", "ship1")
        obs = _make_observation()
        inputs = iter(["phaser1", "enemy1"])
        monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
        params = agent._prompt_action_params(ActionType.FIRE_WEAPON, obs)
        assert params["weapon"] == "phaser1"
        assert params["target"] == "enemy1"

    def test_prompt_reinforce_shield_params(self, monkeypatch):
        agent = CLIAgent("p1", "ship1")
        obs = _make_observation()
        inputs = iter(["2", "3"])
        monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
        params = agent._prompt_action_params(ActionType.REINFORCE_SHIELD, obs)
        assert params["shield"] == 2
        assert params["points"] == 3

    def test_prompt_drop_shield_params(self, monkeypatch):
        agent = CLIAgent("p1", "ship1")
        obs = _make_observation()
        monkeypatch.setattr("builtins.input", lambda prompt: "4")
        params = agent._prompt_action_params(ActionType.DROP_SHIELD, obs)
        assert params["shield"] == 4

    def test_prompt_hold_fire_no_params(self):
        agent = CLIAgent("p1", "ship1")
        obs = _make_observation()
        params = agent._prompt_action_params(ActionType.HOLD_FIRE, obs)
        assert params == {}

    def test_prompt_reinforce_invalid_defaults(self, monkeypatch):
        agent = CLIAgent("p1", "ship1")
        obs = _make_observation()
        inputs = iter(["abc", "xyz"])
        monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
        params = agent._prompt_action_params(ActionType.REINFORCE_SHIELD, obs)
        assert params["shield"] == 1
        assert params["points"] == 1


# ---------------------------------------------------------------------------
# CLIAgent — request_action with mocked input
# ---------------------------------------------------------------------------

class _TestableCLIAgent(CLIAgent):
    """Subclass that overrides _read_choice to avoid stdin."""

    def __init__(self, player_id: str, ship_id: str, choice_index: int = 0):
        super().__init__(player_id, ship_id)
        self._choice_index = choice_index

    def _read_choice(self, num_options: int) -> int:
        return self._choice_index

    def _prompt_action_params(self, action_type, observation):
        return {}


class TestCLIAgentRequestAction:
    @pytest.mark.asyncio
    async def test_request_action_selects_first(self):
        agent = _TestableCLIAgent("p1", "ship1", choice_index=0)
        obs = _make_observation(legal_actions=[ActionType.MOVE_FORWARD, ActionType.HOLD_FIRE])
        action = await agent.request_action(obs)
        assert action.action_type == ActionType.MOVE_FORWARD
        assert action.player_id == "p1"
        assert action.ship_id == "ship1"

    @pytest.mark.asyncio
    async def test_request_action_selects_second(self):
        agent = _TestableCLIAgent("p1", "ship1", choice_index=1)
        obs = _make_observation(legal_actions=[ActionType.MOVE_FORWARD, ActionType.HOLD_FIRE])
        action = await agent.request_action(obs)
        assert action.action_type == ActionType.HOLD_FIRE

    @pytest.mark.asyncio
    async def test_request_action_no_legal_actions_defaults_hold(self):
        agent = _TestableCLIAgent("p1", "ship1")
        obs = _make_observation(legal_actions=[])
        action = await agent.request_action(obs)
        assert action.action_type == ActionType.HOLD_FIRE


# ---------------------------------------------------------------------------
# CLIAgent — _read_choice
# ---------------------------------------------------------------------------

class TestCLIAgentReadChoice:
    def test_read_choice_valid(self, monkeypatch):
        agent = CLIAgent("p1", "ship1")
        monkeypatch.setattr("builtins.input", lambda prompt: "2")
        result = agent._read_choice(3)
        assert result == 1  # 0-indexed

    def test_read_choice_retries_on_invalid(self, monkeypatch):
        agent = CLIAgent("p1", "ship1")
        inputs = iter(["abc", "0", "5", "2"])
        monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
        result = agent._read_choice(3)
        assert result == 1


# ---------------------------------------------------------------------------
# OrderFileAgent — basic properties
# ---------------------------------------------------------------------------

class TestOrderFileAgentProperties:
    def test_player_id(self):
        orders = TurnOrders(player_id="p1", ship_id="ship1")
        agent = OrderFileAgent("p1", orders)
        assert agent.get_player_id() == "p1"

    def test_player_type(self):
        orders = TurnOrders(player_id="p1", ship_id="ship1")
        agent = OrderFileAgent("p1", orders)
        assert agent.get_player_type() == "order_file"

    def test_is_player_interface(self):
        orders = TurnOrders(player_id="p1", ship_id="ship1")
        agent = OrderFileAgent("p1", orders)
        assert isinstance(agent, PlayerInterface)

    def test_supports_turn_orders(self):
        orders = TurnOrders(player_id="p1", ship_id="ship1")
        agent = OrderFileAgent("p1", orders)
        assert agent.supports_turn_orders() is True


# ---------------------------------------------------------------------------
# OrderFileAgent — submit_turn_orders
# ---------------------------------------------------------------------------

class TestOrderFileAgentSubmitOrders:
    @pytest.mark.asyncio
    async def test_submit_returns_orders(self):
        orders = TurnOrders(player_id="p1", ship_id="ship1", eaf={"warp": 10})
        agent = OrderFileAgent("p1", orders)
        obs = _make_observation()
        result = await agent.submit_turn_orders(obs)
        assert result is orders
        assert result.eaf == {"warp": 10}


# ---------------------------------------------------------------------------
# OrderFileAgent — request_action consumes orders
# ---------------------------------------------------------------------------

class TestOrderFileAgentRequestAction:
    @pytest.mark.asyncio
    async def test_fire_plan_consumed(self):
        orders = TurnOrders(
            player_id="p1",
            ship_id="ship1",
            fire_plan={"1": [{"weapon": "phaser1", "target": "enemy1"}]},
        )
        agent = OrderFileAgent("p1", orders)
        obs = _make_observation(impulse=1)

        action = await agent.request_action(obs)
        assert action.action_type == ActionType.FIRE_WEAPON
        assert action.params["weapon"] == "phaser1"
        assert action.params["target"] == "enemy1"

        # Second call should fallback — order consumed
        action2 = await agent.request_action(obs)
        assert action2.action_type == ActionType.HOLD_FIRE

    @pytest.mark.asyncio
    async def test_movement_plan_consumed(self):
        orders = TurnOrders(
            player_id="p1",
            ship_id="ship1",
            movement_plan={"1": ["MOVE_FORWARD", "TURN_LEFT"]},
        )
        agent = OrderFileAgent("p1", orders)
        obs = _make_observation(impulse=1)

        action1 = await agent.request_action(obs)
        assert action1.action_type == ActionType.MOVE_FORWARD

        action2 = await agent.request_action(obs)
        assert action2.action_type == ActionType.TURN_LEFT

        action3 = await agent.request_action(obs)
        assert action3.action_type == ActionType.HOLD_FIRE

    @pytest.mark.asyncio
    async def test_activity_plan_consumed(self):
        orders = TurnOrders(
            player_id="p1",
            ship_id="ship1",
            activity_plan={"1": [{"action": "REINFORCE_SHIELD", "params": {"shield": 1}}]},
        )
        agent = OrderFileAgent("p1", orders)
        obs = _make_observation(impulse=1)

        action = await agent.request_action(obs)
        assert action.action_type == ActionType.REINFORCE_SHIELD
        assert action.params == {"shield": 1}

    @pytest.mark.asyncio
    async def test_fallback_hold_fire_no_orders(self):
        orders = TurnOrders(player_id="p1", ship_id="ship1")
        agent = OrderFileAgent("p1", orders)
        obs = _make_observation(impulse=5)

        action = await agent.request_action(obs)
        assert action.action_type == ActionType.HOLD_FIRE

    @pytest.mark.asyncio
    async def test_wrong_impulse_key_falls_back(self):
        orders = TurnOrders(
            player_id="p1",
            ship_id="ship1",
            fire_plan={"3": [{"weapon": "phaser1", "target": "enemy1"}]},
        )
        agent = OrderFileAgent("p1", orders)
        obs = _make_observation(impulse=1)

        action = await agent.request_action(obs)
        assert action.action_type == ActionType.HOLD_FIRE

    @pytest.mark.asyncio
    async def test_invalid_action_name_defaults(self):
        orders = TurnOrders(
            player_id="p1",
            ship_id="ship1",
            activity_plan={"1": [{"action": "NONEXISTENT_ACTION"}]},
        )
        agent = OrderFileAgent("p1", orders)
        obs = _make_observation(impulse=1)

        action = await agent.request_action(obs)
        assert action.action_type == ActionType.HOLD_FIRE

    @pytest.mark.asyncio
    async def test_invalid_movement_name_defaults(self):
        orders = TurnOrders(
            player_id="p1",
            ship_id="ship1",
            movement_plan={"1": ["BAD_MOVE"]},
        )
        agent = OrderFileAgent("p1", orders)
        obs = _make_observation(impulse=1)

        action = await agent.request_action(obs)
        assert action.action_type == ActionType.MOVE_FORWARD


# ---------------------------------------------------------------------------
# OrderFileAgent — has_remaining_orders
# ---------------------------------------------------------------------------

class TestOrderFileAgentRemainingOrders:
    def test_no_remaining_when_empty(self):
        orders = TurnOrders(player_id="p1", ship_id="ship1")
        agent = OrderFileAgent("p1", orders)
        assert agent.has_remaining_orders() is False

    def test_has_remaining_fire_plan(self):
        orders = TurnOrders(
            player_id="p1",
            ship_id="ship1",
            fire_plan={"1": [{"weapon": "phaser1", "target": "e1"}]},
        )
        agent = OrderFileAgent("p1", orders)
        assert agent.has_remaining_orders() is True

    @pytest.mark.asyncio
    async def test_remaining_decreases_after_consume(self):
        orders = TurnOrders(
            player_id="p1",
            ship_id="ship1",
            movement_plan={"1": ["MOVE_FORWARD"]},
        )
        agent = OrderFileAgent("p1", orders)
        assert agent.has_remaining_orders() is True

        obs = _make_observation(impulse=1)
        await agent.request_action(obs)
        assert agent.has_remaining_orders() is False

    def test_orders_property(self):
        orders = TurnOrders(player_id="p1", ship_id="ship1")
        agent = OrderFileAgent("p1", orders)
        assert agent.orders is orders


# ---------------------------------------------------------------------------
# OrderFileAgent — fire plan priority over movement/activity
# ---------------------------------------------------------------------------

class TestOrderFileAgentPriority:
    @pytest.mark.asyncio
    async def test_fire_plan_takes_priority(self):
        orders = TurnOrders(
            player_id="p1",
            ship_id="ship1",
            fire_plan={"1": [{"weapon": "phaser1", "target": "e1"}]},
            movement_plan={"1": ["MOVE_FORWARD"]},
            activity_plan={"1": [{"action": "REINFORCE_SHIELD"}]},
        )
        agent = OrderFileAgent("p1", orders)
        obs = _make_observation(impulse=1)

        action = await agent.request_action(obs)
        assert action.action_type == ActionType.FIRE_WEAPON
