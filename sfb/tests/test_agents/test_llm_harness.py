"""Tests for the LLM AgentHarness implementation in the ML research stack.

Tests: LLMAgentHarness, prompt_builder, response_parser, deferred adapter, registry.
Uses a StubProvider to avoid real API calls.
"""
from __future__ import annotations

import json

import pytest
from sfb.ml.llm.prompt_builder import build_action_prompt, build_bridge_report, load_system_prompt
from sfb.ml.llm.providers.base import LLMProvider, LLMResponse
from sfb.ml.llm.response_parser import (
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
# Fixtures
# ---------------------------------------------------------------------------

class StubProvider(LLMProvider):
    """Returns pre-configured responses. Tracks calls for assertions."""

    def __init__(self, responses: list[str] | None = None):
        self._responses = list(responses or [])
        self._call_count = 0
        self._last_prompt = ""

    async def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        self._call_count += 1
        self._last_prompt = prompt
        if self._responses:
            text = self._responses.pop(0)
        else:
            text = json.dumps({
                "reasoning": "Default stub response",
                "actions": [{"action": "HOLD_FIRE", "params": {}}],
            })
        return LLMResponse(
            text=text,
            prompt_tokens=100,
            completion_tokens=50,
            model_name="stub-model",
            latency_ms=10.0,
        )

    def get_model_name(self) -> str:
        return "stub-model"


class FailingProvider(LLMProvider):
    """Always raises an exception."""

    async def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        raise ConnectionError("Simulated API failure")

    def get_model_name(self) -> str:
        return "failing-model"


def _make_ship(owner_id: str, ship_id: str = "ship1", q: int = 0, r: int = 0) -> ShipSnapshot:
    return ShipSnapshot(
        ship_id=ship_id,
        ship_class="CA",
        faction="Federation",
        owner_id=owner_id,
        position=HexCoordSnapshot(q=q, r=r),
        facing=Facing.A,
        speed=10,
        shields=[30, 24, 24, 20, 24, 24],
        is_destroyed=False,
    )


def _make_observation(
    legal_actions: list[ActionType],
    player_id: str = "p1",
    phase: TurnPhase = TurnPhase.IMPULSE_PROCEDURE,
) -> Observation:
    own_ship = _make_ship(player_id, "fed_ca")
    enemy_ship = _make_ship("p2", "kli_d7", q=5, r=3)
    return Observation(
        player_id=player_id,
        visible_state=GameStateSnapshot(
            clock=GameClock(turn=1, impulse=5, phase=phase),
            ships={"fed_ca": own_ship, "kli_d7": enemy_ship},
            hex_map=HexMapSnapshot(width=40, height=40),
            scenario=ScenarioSnapshot(scenario_id="test", name="Test"),
        ),
        legal_actions=legal_actions,
    )


# ---------------------------------------------------------------------------
# Response Parser Tests
# ---------------------------------------------------------------------------

class TestResponseParser:
    """Tests for response parsing from LLM outputs."""

    def test_parse_json_code_block(self):
        text = '```json\n{"reasoning": "fire!", "actions": [{"action": "HOLD_FIRE", "params": {}}]}\n```'
        action, reasoning = parse_llm_response(
            text, [ActionType.HOLD_FIRE], "p1", "ship1"
        )
        assert action.action_type == ActionType.HOLD_FIRE
        assert reasoning == "fire!"

    def test_parse_raw_json(self):
        text = '{"reasoning": "wait", "actions": [{"action": "HOLD_POSITION", "params": {}}]}'
        action, _ = parse_llm_response(
            text, [ActionType.HOLD_POSITION], "p1", "ship1"
        )
        assert action.action_type == ActionType.HOLD_POSITION

    def test_parse_mixed_text(self):
        text = 'Let me think about this... {"reasoning": "ok", "actions": [{"action": "HOLD_FIRE", "params": {}}]} That should work.'
        action, _ = parse_llm_response(
            text, [ActionType.HOLD_FIRE], "p1", "ship1"
        )
        assert action.action_type == ActionType.HOLD_FIRE

    def test_parse_eaf_with_allocations(self):
        text = json.dumps({
            "reasoning": "allocate power",
            "actions": [{
                "action": "SUBMIT_EAF",
                "params": {
                    "allocations": {
                        "Movement": 10,
                        "LifeSup": 2,
                        "AFC": 2,
                        "PhaserCap": 4,
                    }
                },
            }],
        })
        action, _ = parse_llm_response(
            text, [ActionType.SUBMIT_EAF], "p1", "ship1"
        )
        assert action.action_type == ActionType.SUBMIT_EAF
        assert action.params["allocations"]["Movement"] == 10
        assert action.params["allocations"]["LifeSup"] == 2

    def test_illegal_action_raises(self):
        text = '{"reasoning": "x", "actions": [{"action": "FIRE_WEAPON", "params": {}}]}'
        with pytest.raises(LLMResponseError, match="not legal"):
            parse_llm_response(text, [ActionType.HOLD_FIRE], "p1", "ship1")

    def test_unknown_action_raises(self):
        text = '{"reasoning": "x", "actions": [{"action": "WARP_SPEED", "params": {}}]}'
        with pytest.raises(LLMResponseError, match="Unknown action"):
            parse_llm_response(text, [ActionType.HOLD_FIRE], "p1", "ship1")

    def test_no_json_raises(self):
        with pytest.raises(LLMResponseError, match="Could not extract JSON"):
            extract_json_from_response("I don't know what to do captain")

    def test_missing_actions_raises(self):
        text = '{"reasoning": "hm"}'
        with pytest.raises(LLMResponseError, match="missing 'actions'"):
            parse_llm_response(text, [ActionType.HOLD_FIRE], "p1", "ship1")

    def test_parse_thinking_model_with_think_tags(self):
        """Qwen/DeepSeek models wrap reasoning in <think> tags."""
        text = (
            '<think>Let me analyze the situation... the enemy is at range 8, '
            'I should hold fire.</think>\n'
            '{"reasoning": "hold fire", "actions": [{"action": "HOLD_FIRE", "params": {}}]}'
        )
        action, reasoning = parse_llm_response(
            text, [ActionType.HOLD_FIRE], "p1", "ship1"
        )
        assert action.action_type == ActionType.HOLD_FIRE
        assert reasoning == "hold fire"

    def test_parse_thinking_model_with_preamble(self):
        """Models that emit 'Thinking Process:' before JSON."""
        text = (
            'Thinking Process: I need to analyze the tactical situation carefully.\n\n'
            '{"reasoning": "wait", "actions": [{"action": "HOLD_POSITION", "params": {}}]}'
        )
        action, _ = parse_llm_response(
            text, [ActionType.HOLD_POSITION], "p1", "ship1"
        )
        assert action.action_type == ActionType.HOLD_POSITION

    def test_parse_thinking_model_json_at_end(self):
        """Models that put extensive reasoning then JSON at the very end."""
        text = (
            'Let me analyze this situation.\n'
            'The enemy ship is at range 8 and closing.\n'
            'I should hold my position for now.\n\n'
            '{"reasoning": "tactical hold", "actions": [{"action": "HOLD_FIRE", "params": {}}]}'
        )
        action, _ = parse_llm_response(
            text, [ActionType.HOLD_FIRE], "p1", "ship1"
        )
        assert action.action_type == ActionType.HOLD_FIRE

    def test_parse_multiline_think_tags(self):
        """Multiline <think> blocks followed by JSON in code block."""
        text = (
            '<think>\nStep 1: Check shield status\n'
            'Step 2: Evaluate threat range\n'
            'Step 3: Decide on action\n</think>\n\n'
            '```json\n'
            '{"reasoning": "careful analysis", "actions": [{"action": "HOLD_FIRE", "params": {}}]}\n'
            '```'
        )
        action, reasoning = parse_llm_response(
            text, [ActionType.HOLD_FIRE], "p1", "ship1"
        )
        assert action.action_type == ActionType.HOLD_FIRE
        assert reasoning == "careful analysis"

    def test_parse_qwen_real_world_output(self):
        """Real Qwen 3.5 output pattern: <think>...long reasoning...</think> then raw JSON."""
        text = (
            '<think>Thinking Process:\n\n'
            '1. Analyze the request\n'
            '2. Check shield status - all shields at full\n'
            '3. Enemy at range 8, closing\n'
            '4. Decision: hold fire until optimal range\n'
            '   - Wait for range 4-5 for photon torpedoes\n'
            '   - Preserve phaser capacitor charge\n'
            '</think>\n\n'
            '{"reasoning": "Holding fire until enemy enters optimal weapons range. '
            'Photon torpedoes most effective at range 4-8.", '
            '"actions": [{"action": "HOLD_FIRE", "params": {}}]}'
        )
        action, reasoning = parse_llm_response(
            text, [ActionType.HOLD_FIRE], "p1", "ship1"
        )
        assert action.action_type == ActionType.HOLD_FIRE
        assert "optimal" in reasoning.lower()


# ---------------------------------------------------------------------------
# Prompt Builder Tests
# ---------------------------------------------------------------------------

class TestPromptBuilder:
    """Tests for prompt construction."""

    def test_bridge_report_contains_own_ship(self):
        obs = _make_observation([ActionType.HOLD_FIRE])
        report = build_bridge_report(obs, "p1")
        assert "fed_ca" in report
        assert "CA" in report
        assert "Turn 1" in report

    def test_bridge_report_contains_enemy(self):
        obs = _make_observation([ActionType.HOLD_FIRE])
        report = build_bridge_report(obs, "p1")
        assert "kli_d7" in report
        assert "Range" in report

    def test_bridge_report_shows_down_shields(self):
        obs = _make_observation([ActionType.HOLD_FIRE])
        # Test-fixture: mark shield 3 down. Uses model_copy to swap the
        # ship — the engine's idiomatic write-back pattern.
        ship = obs.visible_state.ships["fed_ca"]
        new_shields = list(ship.shields)
        new_shields[2] = -1
        obs.visible_state.ships["fed_ca"] = ship.model_copy(
            update={"shields": new_shields}
        )
        report = build_bridge_report(obs, "p1")
        assert "#3:DOWN" in report

    def test_action_prompt_includes_legal_actions(self):
        obs = _make_observation([ActionType.HOLD_FIRE, ActionType.FIRE_WEAPON])
        report = build_bridge_report(obs, "p1")
        prompt = build_action_prompt(obs, report)
        assert "HOLD_FIRE" in prompt
        assert "FIRE_WEAPON" in prompt

    def test_action_prompt_includes_eaf_format_when_eaf_legal(self):
        obs = _make_observation([ActionType.SUBMIT_EAF], phase=TurnPhase.ENERGY_ALLOCATION)
        report = build_bridge_report(obs, "p1")
        prompt = build_action_prompt(obs, report)
        assert "allocations" in prompt
        assert "Movement" in prompt
        assert "LifeSup" in prompt
        assert "AFC" in prompt

    def test_action_prompt_no_eaf_format_when_not_eaf(self):
        obs = _make_observation([ActionType.HOLD_FIRE])
        report = build_bridge_report(obs, "p1")
        prompt = build_action_prompt(obs, report)
        assert "LifeSup" not in prompt

    def test_system_prompt_loads(self):
        prompt = load_system_prompt()
        assert len(prompt) > 0
        assert "Star Fleet Battles" in prompt or "SFB" in prompt


# ---------------------------------------------------------------------------
# LLM Agent Harness Tests
# ---------------------------------------------------------------------------

class TestLLMAgentHarness:
    """Tests for the LLMAgentHarness (AgentHarness subclass)."""

    @pytest.mark.asyncio
    async def test_decide_returns_valid_action(self):
        from sfb.harness.config import HarnessConfig
        from sfb.ml.llm.llm_harness import LLMAgentHarness

        provider = StubProvider([json.dumps({
            "reasoning": "Hold fire and wait",
            "actions": [{"action": "HOLD_FIRE", "params": {}}],
        })])
        harness = LLMAgentHarness(
            player_id="p1", game=None,
            config=HarnessConfig(), provider=provider,
        )
        obs = _make_observation([ActionType.HOLD_FIRE])
        action = await harness.decide(obs)
        assert action.action_type == ActionType.HOLD_FIRE
        assert action.player_id == "p1"
        assert provider._call_count == 1

    @pytest.mark.asyncio
    async def test_decide_eaf_with_allocations(self):
        from sfb.harness.config import HarnessConfig
        from sfb.ml.llm.llm_harness import LLMAgentHarness

        provider = StubProvider([json.dumps({
            "reasoning": "Full power to engines",
            "actions": [{
                "action": "SUBMIT_EAF",
                "params": {"allocations": {"Movement": 15, "LifeSup": 2, "AFC": 2}},
            }],
        })])
        harness = LLMAgentHarness(
            player_id="p1", game=None,
            config=HarnessConfig(), provider=provider,
        )
        obs = _make_observation([ActionType.SUBMIT_EAF], phase=TurnPhase.ENERGY_ALLOCATION)
        action = await harness.decide(obs)
        assert action.action_type == ActionType.SUBMIT_EAF
        assert action.params["allocations"]["Movement"] == 15

    @pytest.mark.asyncio
    async def test_retry_on_parse_error(self):
        from sfb.harness.config import HarnessConfig
        from sfb.ml.llm.llm_harness import LLMAgentHarness

        provider = StubProvider([
            "I'm not sure what to do",  # bad response
            json.dumps({  # good response on retry
                "reasoning": "ok now",
                "actions": [{"action": "HOLD_FIRE", "params": {}}],
            }),
        ])
        harness = LLMAgentHarness(
            player_id="p1", game=None,
            config=HarnessConfig(), provider=provider,
            max_retries=2,
        )
        obs = _make_observation([ActionType.HOLD_FIRE])
        action = await harness.decide(obs)
        assert action.action_type == ActionType.HOLD_FIRE
        assert provider._call_count == 2  # first failed, second succeeded

    @pytest.mark.asyncio
    async def test_fallback_on_all_retries_exhausted(self):
        from sfb.harness.config import HarnessConfig
        from sfb.ml.llm.llm_harness import LLMAgentHarness

        provider = StubProvider([
            "bad1", "bad2", "bad3",  # all bad responses
        ])
        harness = LLMAgentHarness(
            player_id="p1", game=None,
            config=HarnessConfig(), provider=provider,
            max_retries=2,
        )
        obs = _make_observation([ActionType.HOLD_FIRE, ActionType.HOLD_POSITION])
        action = await harness.decide(obs)
        # Should fall back to passive action
        assert action.action_type in (ActionType.HOLD_FIRE, ActionType.HOLD_POSITION)
        assert provider._call_count == 3  # initial + 2 retries

    @pytest.mark.asyncio
    async def test_fallback_on_api_error(self):
        from sfb.harness.config import HarnessConfig
        from sfb.ml.llm.llm_harness import LLMAgentHarness

        harness = LLMAgentHarness(
            player_id="p1", game=None,
            config=HarnessConfig(), provider=FailingProvider(),
            max_retries=1,
        )
        obs = _make_observation([ActionType.HOLD_FIRE])
        action = await harness.decide(obs)
        # Should fall back gracefully
        assert action.action_type == ActionType.HOLD_FIRE

    @pytest.mark.asyncio
    async def test_fallback_eaf_when_only_eaf_legal(self):
        from sfb.harness.config import HarnessConfig
        from sfb.ml.llm.llm_harness import LLMAgentHarness

        harness = LLMAgentHarness(
            player_id="p1", game=None,
            config=HarnessConfig(), provider=FailingProvider(),
            max_retries=0,
        )
        obs = _make_observation([ActionType.SUBMIT_EAF], phase=TurnPhase.ENERGY_ALLOCATION)
        action = await harness.decide(obs)
        assert action.action_type == ActionType.SUBMIT_EAF
        assert "allocations" in action.params
        assert "LifeSup" in action.params["allocations"]

    @pytest.mark.asyncio
    async def test_telemetry_recorded(self):
        from sfb.harness.config import HarnessConfig
        from sfb.ml.llm.llm_harness import LLMAgentHarness

        provider = StubProvider()
        harness = LLMAgentHarness(
            player_id="p1", game=None,
            config=HarnessConfig(), provider=provider,
        )
        obs = _make_observation([ActionType.HOLD_FIRE])
        await harness.decide(obs)
        assert len(harness.telemetry) == 1
        t = harness.telemetry[0]
        assert t["model"] == "stub-model"
        assert t["prompt_tokens"] == 100
        assert t["completion_tokens"] == 50
        assert t["attempt"] == 1

    @pytest.mark.asyncio
    async def test_get_metrics(self):
        from sfb.harness.config import HarnessConfig
        from sfb.ml.llm.llm_harness import LLMAgentHarness

        provider = StubProvider()
        harness = LLMAgentHarness(
            player_id="p1", game=None,
            config=HarnessConfig(), provider=provider,
        )
        obs = _make_observation([ActionType.HOLD_FIRE])
        await harness.decide(obs)
        metrics = harness.get_metrics()
        assert metrics["llm_model"] == "stub-model"
        assert metrics["llm_calls"] == 1
        assert metrics["total_prompt_tokens"] == 100

    def test_agent_type(self):
        from sfb.harness.config import HarnessConfig
        from sfb.ml.llm.llm_harness import LLMAgentHarness

        provider = StubProvider()
        harness = LLMAgentHarness(
            player_id="p1", game=None,
            config=HarnessConfig(), provider=provider,
        )
        assert harness.get_agent_type() == "llm:stub-model"


# ---------------------------------------------------------------------------
# Registry Tests
# ---------------------------------------------------------------------------

class TestLLMRegistry:
    """Tests for doctrine-based LLM agent registration in the agent registry."""

    def test_doctrine_agents_registered(self):
        from sfb.ml.agent_registry import get_registry
        registry = get_registry()
        assert "viper" in registry
        assert "sentinel" in registry

    def test_viper_info(self):
        from sfb.ml.agent_registry import get_registry
        registry = get_registry()
        info = registry.get("viper")
        assert info is not None
        assert info.category == "llm"
        assert "doctrine" in info.tags

    def test_create_viper_returns_subprocess(self):
        from sfb.agents.stdio_transport import StdioAgentTransport
        from sfb.ml.agent_registry import get_registry
        registry = get_registry()
        agent = registry.create("viper", player_id="p1")
        assert isinstance(agent, StdioAgentTransport)
        assert agent.get_player_id() == "p1"

    def test_create_sentinel_returns_subprocess(self):
        from sfb.agents.stdio_transport import StdioAgentTransport
        from sfb.ml.agent_registry import get_registry
        registry = get_registry()
        agent = registry.create("sentinel", player_id="p1")
        assert isinstance(agent, StdioAgentTransport)
