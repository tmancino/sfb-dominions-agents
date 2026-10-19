"""Tests for LLM agent framework -- prompt building, response parsing, agent adapter.

Tests validate structure and parsing without making actual API calls.
Uses real protocol objects (Observation, PlayerAction, ActionType).
"""
from __future__ import annotations

import asyncio
import json
import pathlib

import pytest
from agents.llm.llm_agent import LLMAgent
from agents.llm.prompt_builder import (
    build_action_prompt,
    format_legal_actions,
    load_system_prompt,
)
from agents.llm.providers.base_provider import LLMProvider, LLMResponse
from agents.llm.response_parser import (
    LLMResponseError,
    extract_json_from_response,
    parse_llm_response,
)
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

# ---------------------------------------------------------------------------
# Fixtures -- real protocol objects
# ---------------------------------------------------------------------------

def _make_observation(
    player_id: str = "player1",
    legal_actions: list[ActionType] | None = None,
    phase: TurnPhase = TurnPhase.IMPULSE_PROCEDURE,
    turn: int = 1,
    impulse: int = 1,
) -> Observation:
    """Create a real Observation with two ships for testing."""
    if legal_actions is None:
        legal_actions = [ActionType.MOVE_FORWARD, ActionType.TURN_LEFT, ActionType.FIRE_WEAPON]

    ships = {
        "fed_ca_1": ShipSnapshot(
            ship_id="fed_ca_1",
            owner_id=player_id,
            ship_class="CA",
            position=HexCoordSnapshot(q=10, r=10),
            facing=Facing.A,
            speed=12,
            shields=[30, 24, 24, 20, 24, 24],
        ),
        "kli_d7_1": ShipSnapshot(
            ship_id="kli_d7_1",
            owner_id="player2",
            ship_class="D7",
            position=HexCoordSnapshot(q=15, r=8),
            facing=Facing.D,
            speed=16,
            shields=[22, 18, 18, 16, 18, 18],
        ),
    }

    return Observation(
        player_id=player_id,
        visible_state=GameStateSnapshot(
            clock=GameClock(turn=turn, impulse=impulse, phase=phase),
            ships=ships,
            hex_map=HexMapSnapshot(width=40, height=30),
            scenario=ScenarioSnapshot(
                scenario_id="test_scenario",
                name="Test Duel",
                rulebook_ref="S1.0",
            ),
        ),
        legal_actions=legal_actions,
    )


# ---------------------------------------------------------------------------
# Prompt builder tests
# ---------------------------------------------------------------------------

class TestFormatLegalActions:
    def test_formats_actions_with_descriptions(self):
        actions = [ActionType.MOVE_FORWARD, ActionType.TURN_LEFT, ActionType.FIRE_WEAPON]
        result = format_legal_actions(actions)
        assert "MOVE_FORWARD" in result
        assert "TURN_LEFT" in result
        assert "FIRE_WEAPON" in result
        assert "C1.1" in result  # rule reference in description

    def test_empty_actions(self):
        result = format_legal_actions([])
        assert "No actions available" in result

    def test_all_action_types_have_descriptions(self):
        for action in ActionType:
            result = format_legal_actions([action])
            assert action.name in result


class TestBuildActionPrompt:
    def test_contains_bridge_report(self):
        obs = _make_observation()
        prompt = build_action_prompt(obs, "TEST BRIDGE REPORT CONTENT")
        assert "TEST BRIDGE REPORT CONTENT" in prompt

    def test_contains_legal_actions(self):
        obs = _make_observation()
        prompt = build_action_prompt(obs, "bridge report")
        assert "MOVE_FORWARD" in prompt
        assert "TURN_LEFT" in prompt
        assert "FIRE_WEAPON" in prompt

    def test_contains_json_format_instructions(self):
        obs = _make_observation()
        prompt = build_action_prompt(obs, "bridge report")
        assert '"reasoning"' in prompt
        assert '"actions"' in prompt
        assert '"action"' in prompt

    def test_includes_system_prompt(self):
        obs = _make_observation()
        prompt = build_action_prompt(obs, "bridge report", system_prompt="You are a starship captain.")
        assert "You are a starship captain." in prompt

    def test_includes_phase_context(self):
        obs = _make_observation()
        obs.phase_context = {"energy_remaining": 10, "weapons_armed": "phaser-1"}
        prompt = build_action_prompt(obs, "bridge report")
        assert "energy_remaining" in prompt
        assert "weapons_armed" in prompt

    def test_prompt_without_system_prompt(self):
        obs = _make_observation()
        prompt = build_action_prompt(obs, "bridge report", system_prompt=None)
        assert "BRIDGE REPORT" in prompt
        assert "AVAILABLE ACTIONS" in prompt


class TestLoadSystemPrompt:
    def test_loads_core_rules(self):
        prompt_dir = pathlib.Path(__file__).parent.parent.parent / "agents" / "llm" / "system_prompts"
        result = load_system_prompt(TurnPhase.RECORD_KEEPING, prompt_dir)
        # Falls back to core_rules.md
        assert "hex grid" in result.lower() or "Hex Grid" in result

    def test_loads_energy_allocation_prompt(self):
        prompt_dir = pathlib.Path(__file__).parent.parent.parent / "agents" / "llm" / "system_prompts"
        result = load_system_prompt(TurnPhase.ENERGY_ALLOCATION, prompt_dir)
        assert "Energy Allocation" in result or "energy" in result.lower()

    def test_loads_movement_prompt(self):
        prompt_dir = pathlib.Path(__file__).parent.parent.parent / "agents" / "llm" / "system_prompts"
        result = load_system_prompt(TurnPhase.IMPULSE_PROCEDURE, prompt_dir)
        assert "Movement" in result or "movement" in result.lower()

    def test_nonexistent_dir_returns_empty(self):
        result = load_system_prompt(TurnPhase.ENERGY_ALLOCATION, pathlib.Path("/nonexistent"))
        assert result == ""


# ---------------------------------------------------------------------------
# Response parser tests
# ---------------------------------------------------------------------------

class TestExtractJsonFromResponse:
    def test_extracts_from_code_block(self):
        text = 'Here is my analysis:\n```json\n{"reasoning": "attack", "actions": [{"action": "FIRE_WEAPON", "params": {}}]}\n```'
        result = extract_json_from_response(text)
        assert result["reasoning"] == "attack"
        assert result["actions"][0]["action"] == "FIRE_WEAPON"

    def test_extracts_raw_json(self):
        text = '{"reasoning": "move", "actions": [{"action": "MOVE_FORWARD", "params": {}}]}'
        result = extract_json_from_response(text)
        assert result["reasoning"] == "move"

    def test_extracts_json_from_mixed_text(self):
        text = (
            'I think we should move forward because the enemy is ahead.\n'
            '{"reasoning": "closing range", "actions": [{"action": "MOVE_FORWARD", "params": {}}]}\n'
            'This will put us in phaser range next impulse.'
        )
        result = extract_json_from_response(text)
        assert result["actions"][0]["action"] == "MOVE_FORWARD"

    def test_handles_code_block_without_json_label(self):
        text = '```\n{"reasoning": "test", "actions": [{"action": "HOLD_FIRE", "params": {}}]}\n```'
        result = extract_json_from_response(text)
        assert result["reasoning"] == "test"

    def test_raises_on_invalid_text(self):
        with pytest.raises(LLMResponseError, match="Could not extract JSON"):
            extract_json_from_response("I don't know what to do, captain!")

    def test_raises_on_malformed_json(self):
        with pytest.raises(LLMResponseError):
            extract_json_from_response("{not valid json at all")


class TestParseLlmResponse:
    def test_valid_response(self):
        response = json.dumps({
            "reasoning": "Enemy is in range, firing phasers.",
            "actions": [{"action": "FIRE_WEAPON", "params": {"weapon_id": "ph1"}}],
        })
        legal = [ActionType.MOVE_FORWARD, ActionType.FIRE_WEAPON, ActionType.HOLD_FIRE]
        action, reasoning = parse_llm_response(response, legal, "player1", "fed_ca_1")

        assert action.action_type == ActionType.FIRE_WEAPON
        assert action.player_id == "player1"
        assert action.ship_id == "fed_ca_1"
        assert action.params == {"weapon_id": "ph1"}
        assert reasoning == "Enemy is in range, firing phasers."

    def test_case_insensitive_action_name(self):
        response = json.dumps({
            "reasoning": "moving",
            "actions": [{"action": "move_forward", "params": {}}],
        })
        legal = [ActionType.MOVE_FORWARD]
        action, _ = parse_llm_response(response, legal, "p1", "s1")
        assert action.action_type == ActionType.MOVE_FORWARD

    def test_rejects_illegal_action(self):
        response = json.dumps({
            "reasoning": "fire!",
            "actions": [{"action": "FIRE_WEAPON", "params": {}}],
        })
        legal = [ActionType.MOVE_FORWARD, ActionType.TURN_LEFT]  # no FIRE_WEAPON
        with pytest.raises(LLMResponseError, match="not legal"):
            parse_llm_response(response, legal, "p1", "s1")

    def test_rejects_unknown_action(self):
        response = json.dumps({
            "reasoning": "warp",
            "actions": [{"action": "WARP_DRIVE", "params": {}}],
        })
        legal = [ActionType.MOVE_FORWARD]
        with pytest.raises(LLMResponseError, match="Unknown action"):
            parse_llm_response(response, legal, "p1", "s1")

    def test_rejects_missing_actions_list(self):
        response = json.dumps({"reasoning": "hmm"})
        legal = [ActionType.MOVE_FORWARD]
        with pytest.raises(LLMResponseError, match="missing 'actions' list"):
            parse_llm_response(response, legal, "p1", "s1")

    def test_rejects_malformed_action_entry(self):
        response = json.dumps({
            "reasoning": "test",
            "actions": ["MOVE_FORWARD"],
        })
        legal = [ActionType.MOVE_FORWARD]
        with pytest.raises(LLMResponseError, match="must be a dict"):
            parse_llm_response(response, legal, "p1", "s1")

    def test_parses_markdown_wrapped_response(self):
        response = (
            "Based on my analysis:\n"
            "```json\n"
            '{"reasoning": "need to turn", "actions": [{"action": "TURN_LEFT", "params": {}}]}\n'
            "```\n"
            "This positions us for a better firing arc."
        )
        legal = [ActionType.TURN_LEFT, ActionType.MOVE_FORWARD]
        action, reasoning = parse_llm_response(response, legal, "p1", "s1")
        assert action.action_type == ActionType.TURN_LEFT
        assert reasoning == "need to turn"

    def test_uses_first_action_from_list(self):
        response = json.dumps({
            "reasoning": "multi-action",
            "actions": [
                {"action": "MOVE_FORWARD", "params": {}},
                {"action": "FIRE_WEAPON", "params": {}},
            ],
        })
        legal = [ActionType.MOVE_FORWARD, ActionType.FIRE_WEAPON]
        action, _ = parse_llm_response(response, legal, "p1", "s1")
        assert action.action_type == ActionType.MOVE_FORWARD


# ---------------------------------------------------------------------------
# LLM Agent tests (with stub provider)
# ---------------------------------------------------------------------------

class StubProvider(LLMProvider):
    """Test provider that returns pre-configured responses without API calls."""

    def __init__(self, response_text: str, model: str = "stub-model"):
        self._response_text = response_text
        self._model = model
        self.last_prompt: str | None = None
        self.call_count: int = 0

    async def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        self.last_prompt = prompt
        self.call_count += 1
        return LLMResponse(
            text=self._response_text,
            prompt_tokens=100,
            completion_tokens=50,
            model_name=self._model,
            latency_ms=42.0,
        )

    def get_model_name(self) -> str:
        return self._model


class TestLLMAgent:
    def test_get_player_type(self):
        provider = StubProvider('{"reasoning":"x","actions":[{"action":"MOVE_FORWARD","params":{}}]}')
        agent = LLMAgent("player1", provider, game_id="game_001")
        assert agent.get_player_type() == "api_llm"

    def test_get_player_id(self):
        provider = StubProvider('{}')
        agent = LLMAgent("captain_kirk", provider)
        assert agent.get_player_id() == "captain_kirk"

    def test_request_action_returns_valid_action(self):
        response_json = json.dumps({
            "reasoning": "Enemy ahead, closing range.",
            "actions": [{"action": "MOVE_FORWARD", "params": {}}],
        })
        provider = StubProvider(response_json)
        agent = LLMAgent("player1", provider, game_id="test_game")
        obs = _make_observation()

        action = asyncio.run(agent.request_action(obs))

        assert action.action_type == ActionType.MOVE_FORWARD
        assert action.player_id == "player1"
        assert action.ship_id == "fed_ca_1"

    def test_records_decision_telemetry(self):
        response_json = json.dumps({
            "reasoning": "Tactical reasoning here.",
            "actions": [{"action": "TURN_LEFT", "params": {}}],
        })
        provider = StubProvider(response_json, model="test-llm-v1")
        agent = LLMAgent("player1", provider, game_id="game_42")
        obs = _make_observation()

        asyncio.run(agent.request_action(obs))

        records = agent.get_decision_records()
        assert len(records) == 1

        record = records[0]
        assert record.game_id == "game_42"
        assert record.player_id == "player1"
        assert record.player_type == "api_llm"
        assert record.action_chosen.action_type == ActionType.TURN_LEFT
        assert record.metadata["reasoning_trace"] == "Tactical reasoning here."
        assert record.metadata["prompt_tokens"] == 100
        assert record.metadata["completion_tokens"] == 50
        assert record.metadata["model_name"] == "test-llm-v1"

    def test_provider_receives_prompt(self):
        response_json = json.dumps({
            "reasoning": "ok",
            "actions": [{"action": "MOVE_FORWARD", "params": {}}],
        })
        provider = StubProvider(response_json)
        agent = LLMAgent("player1", provider)
        obs = _make_observation()

        asyncio.run(agent.request_action(obs))

        assert provider.call_count == 1
        assert provider.last_prompt is not None
        assert "MOVE_FORWARD" in provider.last_prompt
        assert "AVAILABLE ACTIONS" in provider.last_prompt

    def test_multiple_decisions_accumulate_records(self):
        response_json = json.dumps({
            "reasoning": "go",
            "actions": [{"action": "MOVE_FORWARD", "params": {}}],
        })
        provider = StubProvider(response_json)
        agent = LLMAgent("player1", provider, game_id="g1")
        obs = _make_observation()

        asyncio.run(agent.request_action(obs))
        asyncio.run(agent.request_action(obs))

        assert len(agent.get_decision_records()) == 2
        assert provider.call_count == 2

    def test_bridge_report_from_observation(self):
        provider = StubProvider('{"reasoning":"x","actions":[{"action":"MOVE_FORWARD","params":{}}]}')
        agent = LLMAgent("player1", provider)
        obs = _make_observation()

        report = agent._build_bridge_report_from_observation(obs)
        assert "fed_ca_1" in report
        assert "CA" in report
        assert "kli_d7_1" in report
        assert "D7" in report
        assert "Turn 1" in report
