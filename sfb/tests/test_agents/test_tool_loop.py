"""Tests for the multi-turn tool loop in LLMAgentHarness.

Verifies:
- Direct action tool call (no query loop)
- Query tool → action tool (single query before action)
- Multiple query tools before action
- Tool budget enforcement
- Query tool handler dispatch to PlayerGameView
- Text-only fallback (no tool calls)
- is_query_tool classification
"""
from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from sfb.harness.config import HarnessConfig
from sfb.ml.llm.llm_harness import LLMAgentHarness
from sfb.ml.llm.providers.base import LLMResponse, ToolCall
from sfb.ml.llm.tool_schemas import is_query_tool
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

# --- Helpers ---


def _make_observation(legal_actions: list[ActionType] | None = None) -> Observation:
    """Build a minimal Observation for testing."""
    if legal_actions is None:
        legal_actions = [ActionType.SUBMIT_EAF]

    ship = ShipSnapshot(
        ship_id="ship_fed1",
        owner_id="player_fed",
        ship_class="CA",
        position=HexCoordSnapshot(q=10, r=10),
        facing=Facing.A,
        speed=8,
    )

    state = GameStateSnapshot(
        clock=GameClock(turn=1, impulse=1, phase=TurnPhase.ENERGY_ALLOCATION),
        ships={"ship_fed1": ship},
        hex_map=HexMapSnapshot(width=40, height=30),
        scenario=ScenarioSnapshot(scenario_id="test", name="Test"),
    )

    return Observation(
        player_id="player_fed",
        visible_state=state,
        legal_actions=legal_actions,
        phase_context={},
    )


def _make_response(
    text: str = "",
    tool_calls: list[ToolCall] | None = None,
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
) -> LLMResponse:
    """Build a mock LLMResponse."""
    return LLMResponse(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        model_name="test-model",
        latency_ms=50.0,
        tool_calls=tool_calls or [],
    )


def _make_harness(
    game_view=None,
    provider=None,
    tool_profile: str = "standard",
    tool_budget: int | None = None,
) -> LLMAgentHarness:
    """Build a LLMAgentHarness with mock provider."""
    if provider is None:
        provider = MagicMock()
        provider.get_model_name.return_value = "test-model"
        provider.supports_tool_use.return_value = True

    config = HarnessConfig(
        tool_profile=tool_profile,
        judge_tool_budget=tool_budget,
    )

    harness = LLMAgentHarness(
        player_id="player_fed",
        game=game_view,
        config=config,
        provider=provider,
    )
    return harness


# --- is_query_tool tests ---


class TestIsQueryTool:
    def test_query_tools_identified(self):
        for name in ["get_game_state", "get_impulse_chart", "get_weapon_chart",
                      "get_turn_mode", "query_rules", "get_results_batch"]:
            assert is_query_tool(name) is True, f"{name} should be a query tool"

    def test_action_tools_not_query(self):
        for name in ["submit_eaf", "move_forward", "fire_weapon", "pass_action",
                      "hold_fire", "turn_left", "sideslip_right"]:
            assert is_query_tool(name) is False, f"{name} should not be a query tool"

    def test_unknown_tool_treated_as_query(self):
        # With skills system, anything not an action tool is treated as a
        # potential query/skill tool (will get error from skill dispatch)
        assert is_query_tool("nonexistent") is True


# --- Direct action (no query loop) ---


class TestDirectAction:
    @pytest.mark.asyncio
    async def test_direct_action_tool_call(self):
        """LLM calls action tool directly — no query loop needed."""
        provider = MagicMock()
        provider.get_model_name.return_value = "test-model"
        provider.supports_tool_use.return_value = True
        provider.generate_with_tools = AsyncMock(return_value=_make_response(
            tool_calls=[ToolCall(name="submit_eaf", arguments={
                "reasoning": "Need speed",
                "Movement": 8,
                "LifeSup": 2,
            })],
        ))

        harness = _make_harness(provider=provider)
        obs = _make_observation([ActionType.SUBMIT_EAF])
        action = await harness.decide(obs)

        assert action.action_type == ActionType.SUBMIT_EAF
        assert action.params["allocations"]["Movement"] == 8
        # Only one LLM call (no multi-turn)
        provider.generate_with_tools.assert_called_once()

    @pytest.mark.asyncio
    async def test_text_fallback(self):
        """LLM returns text without tool calls — falls back to JSON parsing."""
        provider = MagicMock()
        provider.get_model_name.return_value = "test-model"
        provider.supports_tool_use.return_value = True
        provider.generate_with_tools = AsyncMock(return_value=_make_response(
            text='{"actions": [{"action": "SUBMIT_EAF", "params": {"allocations": {"Movement": 5, "LifeSup": 2}}}], "reasoning": "test"}',
        ))

        harness = _make_harness(provider=provider)
        obs = _make_observation([ActionType.SUBMIT_EAF])
        action = await harness.decide(obs)

        assert action.action_type == ActionType.SUBMIT_EAF


# --- Multi-turn query → action ---


class TestMultiTurnToolLoop:
    @pytest.mark.asyncio
    async def test_query_then_action(self):
        """LLM calls get_game_state first, then submit_eaf."""
        provider = MagicMock()
        provider.get_model_name.return_value = "test-model"
        provider.supports_tool_use.return_value = True

        # First call: LLM asks for game state
        query_response = _make_response(
            text="Let me check the state first.",
            tool_calls=[ToolCall(name="get_game_state", arguments={"reasoning": "Need positions"})],
        )
        # Second call: LLM makes action decision
        action_response = _make_response(
            tool_calls=[ToolCall(name="submit_eaf", arguments={
                "reasoning": "Based on positions, go fast",
                "Movement": 12,
                "LifeSup": 2,
            })],
        )

        provider.generate_with_tools = AsyncMock(return_value=query_response)
        provider.generate_with_messages = AsyncMock(return_value=action_response)

        # Mock game view for query tool handling
        game_view = MagicMock()
        game_view.get_state.return_value = {"ships": {}, "clock": {"turn": 1}}

        harness = _make_harness(provider=provider, game_view=game_view)
        obs = _make_observation([ActionType.SUBMIT_EAF])
        action = await harness.decide(obs)

        assert action.action_type == ActionType.SUBMIT_EAF
        assert action.params["allocations"]["Movement"] == 12
        # Verify query tool was called
        game_view.get_state.assert_called_once()
        # Verify multi-turn: generate_with_tools (first), then generate_with_messages (second)
        provider.generate_with_tools.assert_called_once()
        provider.generate_with_messages.assert_called_once()

    @pytest.mark.asyncio
    async def test_multiple_queries_then_action(self):
        """LLM calls two query tools before deciding."""
        provider = MagicMock()
        provider.get_model_name.return_value = "test-model"
        provider.supports_tool_use.return_value = True

        # First: get_game_state
        resp1 = _make_response(
            tool_calls=[ToolCall(name="get_game_state", arguments={})],
        )
        # Second: get_weapon_chart
        resp2 = _make_response(
            tool_calls=[ToolCall(name="get_weapon_chart", arguments={"weapon": "Phaser1"})],
        )
        # Third: action
        resp3 = _make_response(
            tool_calls=[ToolCall(name="hold_fire", arguments={"reasoning": "Out of range"})],
        )

        provider.generate_with_tools = AsyncMock(return_value=resp1)
        provider.generate_with_messages = AsyncMock(side_effect=[resp2, resp3])

        game_view = MagicMock()
        game_view.get_state.return_value = {"ships": {}}
        game_view.get_weapon_chart.return_value = {"weapon": "Phaser1", "chart": {}}

        harness = _make_harness(provider=provider, game_view=game_view, tool_profile="tactical")
        obs = _make_observation([ActionType.HOLD_FIRE])
        action = await harness.decide(obs)

        assert action.action_type == ActionType.HOLD_FIRE
        game_view.get_state.assert_called_once()
        game_view.get_weapon_chart.assert_called_once_with("Phaser1")
        assert provider.generate_with_messages.call_count == 2

    @pytest.mark.asyncio
    async def test_tool_budget_enforced(self):
        """Tool budget stops query loop and returns last response."""
        provider = MagicMock()
        provider.get_model_name.return_value = "test-model"
        provider.supports_tool_use.return_value = True

        # LLM keeps calling get_game_state (infinite loop scenario)
        query_response = _make_response(
            tool_calls=[ToolCall(name="get_game_state", arguments={})],
        )

        provider.generate_with_tools = AsyncMock(return_value=query_response)
        provider.generate_with_messages = AsyncMock(return_value=query_response)

        game_view = MagicMock()
        game_view.get_state.return_value = {"ships": {}}

        # Budget of 2 query calls
        harness = _make_harness(provider=provider, game_view=game_view, tool_budget=2)
        obs = _make_observation([ActionType.PASS])

        # Should hit budget and fall back (the query response won't parse as action)
        # It will retry, hit budget again, then safe fallback
        action = await harness.decide(obs)

        # Should have used safe fallback since query tool never gave an action
        assert action.action_type == ActionType.PASS
        # Should have called generate_with_messages at most budget times per attempt
        assert game_view.get_state.call_count <= 2 * (1 + 2)  # budget * (1 + max_retries)


# --- Query tool handler dispatch ---


class TestQueryToolHandlers:
    def _make_harness_with_game(self):
        game_view = MagicMock()
        game_view.get_state.return_value = {"ships": {"ship1": {}}, "clock": {"turn": 1}}
        game_view.get_impulse_chart.return_value = {"speed": 8, "impulses": [1, 3, 5, 7]}
        game_view.get_weapon_chart.return_value = {"weapon": "Phaser1", "chart": {"1": 10}}
        game_view.get_turn_mode.return_value = {"speed": 8, "hexes_between_turns": 2}
        game_view.query_rules.return_value = {"answer": "Phasers do X damage"}
        game_view.get_results.return_value = {"events": [], "deltas": []}

        provider = MagicMock()
        provider.get_model_name.return_value = "test-model"
        # Use "full" profile so all skills are loaded for handler tests
        harness = _make_harness(provider=provider, game_view=game_view, tool_profile="full")
        return harness, game_view

    def test_get_game_state_handler(self):
        harness, gv = self._make_harness_with_game()
        obs = _make_observation()
        result = harness._handle_skill_tool("get_game_state", {}, obs)
        parsed = json.loads(result)
        assert "ships" in parsed
        gv.get_state.assert_called_once()

    def test_get_impulse_chart_handler(self):
        harness, gv = self._make_harness_with_game()
        obs = _make_observation()
        result = harness._handle_skill_tool("get_impulse_chart", {"speed": 8}, obs)
        parsed = json.loads(result)
        assert parsed["speed"] == 8
        gv.get_impulse_chart.assert_called_once_with(8)

    def test_get_weapon_chart_handler(self):
        harness, gv = self._make_harness_with_game()
        obs = _make_observation()
        result = harness._handle_skill_tool("get_weapon_chart", {"weapon": "Phaser1"}, obs)
        parsed = json.loads(result)
        assert parsed["weapon"] == "Phaser1"
        gv.get_weapon_chart.assert_called_once_with("Phaser1")

    def test_get_turn_mode_handler(self):
        harness, gv = self._make_harness_with_game()
        obs = _make_observation()
        result = harness._handle_skill_tool("get_turn_mode", {"speed": 8}, obs)
        parsed = json.loads(result)
        assert parsed["speed"] == 8
        gv.get_turn_mode.assert_called_once_with(8)

    def test_query_rules_handler(self):
        harness, gv = self._make_harness_with_game()
        obs = _make_observation()
        result = harness._handle_skill_tool("query_rules", {"question": "How do phasers work?"}, obs)
        parsed = json.loads(result)
        assert "answer" in parsed
        gv.query_rules.assert_called_once_with("How do phasers work?")

    def test_get_results_batch_handler(self):
        harness, gv = self._make_harness_with_game()
        obs = _make_observation()
        result = harness._handle_skill_tool("get_results_batch", {}, obs)
        parsed = json.loads(result)
        assert "events" in parsed
        gv.get_results.assert_called_once()

    def test_unknown_tool_returns_error(self):
        harness, _ = self._make_harness_with_game()
        obs = _make_observation()
        result = harness._handle_skill_tool("nonexistent_tool", {}, obs)
        parsed = json.loads(result)
        assert "error" in parsed

    def test_no_game_view_returns_error(self):
        """Without game view, get_game_state returns an error via skill."""
        provider = MagicMock()
        provider.get_model_name.return_value = "test-model"
        harness = _make_harness(provider=provider, game_view=None)
        obs = _make_observation()
        result = harness._handle_skill_tool("get_game_state", {}, obs)
        parsed = json.loads(result)
        assert "error" in parsed

    def test_tool_exception_returns_error(self):
        """If a query tool throws, returns JSON error instead of crashing."""
        game_view = MagicMock()
        game_view.get_state.side_effect = RuntimeError("DB connection lost")
        provider = MagicMock()
        provider.get_model_name.return_value = "test-model"
        harness = _make_harness(provider=provider, game_view=game_view)
        obs = _make_observation()
        result = harness._handle_skill_tool("get_game_state", {}, obs)
        parsed = json.loads(result)
        assert "error" in parsed
        assert "DB connection lost" in parsed["error"]


# --- Telemetry tracking ---


class TestToolLoopTelemetry:
    @pytest.mark.asyncio
    async def test_query_calls_in_telemetry(self):
        """Telemetry records query_tool_calls count."""
        provider = MagicMock()
        provider.get_model_name.return_value = "test-model"
        provider.supports_tool_use.return_value = True

        # Query then action
        provider.generate_with_tools = AsyncMock(return_value=_make_response(
            tool_calls=[ToolCall(name="get_game_state", arguments={})],
        ))
        provider.generate_with_messages = AsyncMock(return_value=_make_response(
            tool_calls=[ToolCall(name="pass_action", arguments={"reasoning": "done"})],
        ))

        game_view = MagicMock()
        game_view.get_state.return_value = {"ships": {}}

        harness = _make_harness(provider=provider, game_view=game_view)
        obs = _make_observation([ActionType.PASS])
        await harness.decide(obs)

        assert len(harness.telemetry) == 1
        assert harness.telemetry[0]["query_tool_calls"] == 1

    @pytest.mark.asyncio
    async def test_zero_queries_in_telemetry(self):
        """Direct action records zero query_tool_calls."""
        provider = MagicMock()
        provider.get_model_name.return_value = "test-model"
        provider.supports_tool_use.return_value = True
        provider.generate_with_tools = AsyncMock(return_value=_make_response(
            tool_calls=[ToolCall(name="pass_action", arguments={"reasoning": "skip"})],
        ))

        harness = _make_harness(provider=provider)
        obs = _make_observation([ActionType.PASS])
        await harness.decide(obs)

        assert harness.telemetry[0]["query_tool_calls"] == 0
