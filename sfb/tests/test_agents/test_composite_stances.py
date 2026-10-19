"""Tests for StanceManager and LLM-routed CompositeAgent.decide()."""
import asyncio
from unittest.mock import AsyncMock, MagicMock


class TestStanceManager:
    """StanceManager with no ONNX files — tests the plumbing, not inference."""

    _SPEC_DICT = {
        "agent": {
            "id": "prometheus-v2",
            "stances": [
                {
                    "name": "aggressive",
                    "components": [
                        {"role": "energy_allocation", "type": "rl_head", "model": "te-kirk-prometheus-eaf-aggressive-v999"},
                    ],
                },
                {
                    "name": "defensive",
                    "components": [
                        {"role": "energy_allocation", "type": "rl_head", "model": "te-kirk-prometheus-eaf-defensive-v999"},
                    ],
                },
            ],
        },
    }

    def test_stance_manager_available_stances(self):
        from sfb.agents.composite.agent import StanceManager
        from sfb.agents.composite.spec import AgentSpec
        spec = AgentSpec.from_dict(self._SPEC_DICT)
        sm = StanceManager(spec.stances)
        assert "aggressive" in sm.available_stances()
        assert "defensive" in sm.available_stances()

    def test_stance_manager_switch_valid(self):
        from sfb.agents.composite.agent import StanceManager
        from sfb.agents.composite.spec import AgentSpec
        spec = AgentSpec.from_dict(self._SPEC_DICT)
        sm = StanceManager(spec.stances)
        result = sm.switch("defensive")
        assert result is True
        assert sm.current_stance() == "defensive"

    def test_stance_manager_switch_invalid(self):
        from sfb.agents.composite.agent import StanceManager
        from sfb.agents.composite.spec import AgentSpec
        spec = AgentSpec.from_dict(self._SPEC_DICT)
        sm = StanceManager(spec.stances)
        result = sm.switch("nonexistent_stance")
        assert result is False

    def test_stance_manager_active_sessions_empty_when_no_onnx(self):
        """With v999 model IDs (no artifacts), all sessions are empty."""
        from sfb.agents.composite.agent import StanceManager
        from sfb.agents.composite.spec import AgentSpec
        spec = AgentSpec.from_dict(self._SPEC_DICT)
        sm = StanceManager(spec.stances)
        sessions = sm.active_sessions()
        assert isinstance(sessions, dict)
        # No ONNX files for v999 — may be empty
        assert len(sessions) == 0


class TestCompositeAgentWithRouter:
    """CompositeAgent with stances + mocked LLM router."""

    _SPEC_DICT = {
        "agent": {
            "id": "prometheus-v2",
            "stances": [
                {
                    "name": "aggressive",
                    "components": [
                        {"role": "energy_allocation", "type": "rl_head", "model": "te-kirk-prometheus-eaf-aggressive-v999"},
                    ],
                },
                {
                    "name": "defensive",
                    "components": [],
                },
            ],
            "llm_router": {
                "model": "anthropic/claude-haiku-4-5",
                "default_stance": "aggressive",
                "history_depth": 3,
                "timeout": 2.0,
            },
        },
    }

    def test_composite_agent_has_stance_manager(self):
        from sfb.agents.composite.agent import CompositeAgent
        agent = CompositeAgent.from_spec_dict(self._SPEC_DICT, player_id="player_1")
        assert agent._stance_manager is not None

    def test_composite_agent_metrics_includes_stance_info(self):
        from sfb.agents.composite.agent import CompositeAgent
        agent = CompositeAgent.from_spec_dict(self._SPEC_DICT, player_id="player_1")
        metrics = agent.get_metrics()
        assert "current_stance" in metrics
        assert "available_stances" in metrics
        assert "aggressive" in metrics["available_stances"]

    def test_composite_agent_decide_with_mocked_router(self):
        """decide() with mocked router should switch stance and return a legal action."""
        from sfb.agents.composite.agent import CompositeAgent
        from sfb.agents.composite.router import StrategyDecision
        from sfb.protocol.game_protocol import PlayerAction

        agent = CompositeAgent.from_spec_dict(self._SPEC_DICT, player_id="player_1")

        # Mock the router to return "aggressive"
        mock_decision = StrategyDecision(stance="aggressive", rationale="test rationale")
        agent._router = MagicMock()
        agent._router._default_stance = "aggressive"
        agent._router.route = AsyncMock(return_value=mock_decision)

        # Simulate ≥2 stances with loaded heads so _routing_enabled returns True
        agent._stance_manager.loaded_count_by_stance = MagicMock(
            return_value={"aggressive": 1, "defensive": 1}
        )

        # Build minimal observation
        obs = _make_minimal_obs()
        result = asyncio.run(agent.decide(obs))

        assert isinstance(result, PlayerAction)
        assert result.player_id == "player_1"
        # Router was called
        agent._router.route.assert_called_once()

    def test_stance_history_updated_after_decide(self):
        """After decide(), stance_history should contain the chosen stance."""
        from sfb.agents.composite.agent import CompositeAgent
        from sfb.agents.composite.router import StrategyDecision

        agent = CompositeAgent.from_spec_dict(self._SPEC_DICT, player_id="player_1")
        mock_decision = StrategyDecision(stance="defensive", rationale="test")
        agent._router = MagicMock()
        agent._router._default_stance = "aggressive"
        agent._router.route = AsyncMock(return_value=mock_decision)

        # Simulate ≥2 stances with loaded heads so _routing_enabled returns True
        agent._stance_manager.loaded_count_by_stance = MagicMock(
            return_value={"aggressive": 1, "defensive": 1}
        )

        obs = _make_minimal_obs()
        asyncio.run(agent.decide(obs))

        assert "defensive" in agent._stance_history

    def test_stance_history_capped_at_history_depth(self):
        """stance_history must not exceed history_depth=3 in this spec."""
        from sfb.agents.composite.agent import CompositeAgent
        from sfb.agents.composite.router import StrategyDecision

        agent = CompositeAgent.from_spec_dict(self._SPEC_DICT, player_id="player_1")

        stances = ["aggressive", "defensive", "aggressive", "defensive", "aggressive"]
        for stance in stances:
            agent._router = MagicMock()
            agent._router._default_stance = "aggressive"
            agent._router.route = AsyncMock(
                return_value=StrategyDecision(stance=stance, rationale="x")
            )
            # Simulate ≥2 stances with loaded heads so _routing_enabled returns True
            agent._stance_manager.loaded_count_by_stance = MagicMock(
                return_value={"aggressive": 1, "defensive": 1}
            )
            asyncio.run(agent.decide(_make_minimal_obs()))

        assert len(agent._stance_history) <= 3


class TestSpockAnalyzer:
    """SpockAnalyzer with mocked LLM provider."""

    def test_spock_returns_string(self):
        """analyze() returns a non-empty string on success."""
        from sfb.agents.composite.spec import LLMConfig
        from sfb.agents.composite.spock import SpockAnalyzer

        config = LLMConfig(model="test", provider="openrouter", timeout=2.0)
        spock = SpockAnalyzer(config)

        # Mock the provider
        from unittest.mock import AsyncMock, MagicMock
        mock_resp = MagicMock()
        mock_resp.text = "ASSESSMENT: Logical.\nSURVIVAL_ODDS: aggressive=40% defensive=80% evasive=70%\nRECOMMENDATION: defensive\nRATIONALE: Survival maximized."
        spock._provider = MagicMock()
        spock._provider.generate = AsyncMock(return_value=mock_resp)

        import asyncio
        result = asyncio.run(spock.analyze("Turn 1 / Impulse 1\nOWN: ..."))
        assert isinstance(result, str)
        assert len(result) > 0
        assert "ASSESSMENT" in result

    def test_spock_returns_empty_on_failure(self):
        """analyze() returns empty string on LLM error — does not raise."""
        import asyncio
        from unittest.mock import AsyncMock, MagicMock

        from sfb.agents.composite.spec import LLMConfig
        from sfb.agents.composite.spock import SpockAnalyzer

        config = LLMConfig(model="test", provider="openrouter", timeout=2.0)
        spock = SpockAnalyzer(config)
        spock._provider = MagicMock()
        spock._provider.generate = AsyncMock(side_effect=Exception("network error"))

        result = asyncio.run(spock.analyze("narrative"))
        assert result == ""

    def test_spock_returns_empty_when_no_api_key(self):
        """analyze() returns empty string when provider is None (no openai installed or no key)."""
        import asyncio

        from sfb.agents.composite.spec import LLMConfig
        from sfb.agents.composite.spock import SpockAnalyzer

        config = LLMConfig(model="test", provider="openrouter", timeout=2.0)
        spock = SpockAnalyzer(config)
        spock._provider = None  # simulate unavailable provider

        result = asyncio.run(spock.analyze("narrative"))
        assert result == ""


class TestKirkWithSpock:
    """Kirk receives Spock's analysis in the prompt."""

    def test_router_route_with_spock_analysis(self):
        """route() passes spock_analysis to the LLM prompt when provided."""
        import asyncio
        from unittest.mock import AsyncMock, MagicMock

        from sfb.agents.composite.router import LLMStrategyRouter

        router = LLMStrategyRouter(
            stance_names=["aggressive", "defensive"],
            default_stance="defensive",
        )
        mock_resp = MagicMock()
        mock_resp.text = "defensive — Spock is right, survival first"
        router._provider = MagicMock()
        router._provider.generate = AsyncMock(return_value=mock_resp)

        result = asyncio.run(
            router.route("Turn 1 narrative", spock_analysis="RECOMMENDATION: defensive")
        )
        assert result.stance == "defensive"
        # Verify generate was called (Spock analysis was passed through)
        router._provider.generate.assert_called_once()
        call_kwargs = router._provider.generate.call_args
        # The prompt should contain Spock's analysis
        prompt_text = str(call_kwargs)
        assert "RECOMMENDATION" in prompt_text or "Spock" in str(call_kwargs)

    def test_router_route_without_spock_analysis(self):
        """route() works normally with empty spock_analysis."""
        import asyncio
        from unittest.mock import AsyncMock, MagicMock

        from sfb.agents.composite.router import LLMStrategyRouter

        router = LLMStrategyRouter(
            stance_names=["aggressive", "defensive"],
            default_stance="aggressive",
        )
        mock_resp = MagicMock()
        mock_resp.text = "aggressive — press the advantage"
        router._provider = MagicMock()
        router._provider.generate = AsyncMock(return_value=mock_resp)

        result = asyncio.run(router.route("Turn 1 narrative", spock_analysis=""))
        assert result.stance == "aggressive"

    def test_composite_agent_has_spock_when_configured(self):
        """CompositeAgent with spock_config in spec should have _spock set."""
        from sfb.agents.composite.agent import CompositeAgent

        spec_dict = {
            "agent": {
                "id": "prometheus-v3",
                "stances": [
                    {"name": "balanced", "components": []},
                ],
                "llm_router": {
                    "model": "test-model",
                    "provider": "openrouter",
                    "default_stance": "balanced",
                },
                "spock": {
                    "model": "test-spock-model",
                    "provider": "openrouter",
                },
            },
        }
        agent = CompositeAgent.from_spec_dict(spec_dict, player_id="player_1")
        assert agent._spock is not None
        assert agent.get_metrics()["has_spock"] is True

    def test_composite_agent_no_spock_when_not_configured(self):
        """CompositeAgent without spock config should have _spock = None."""
        from sfb.agents.composite.agent import CompositeAgent

        spec_dict = {
            "agent": {
                "id": "prometheus-v2",
                "stances": [
                    {"name": "balanced", "components": []},
                ],
                "llm_router": {
                    "model": "test-model",
                    "default_stance": "balanced",
                },
            },
        }
        agent = CompositeAgent.from_spec_dict(spec_dict, player_id="player_1")
        assert agent._spock is None
        assert agent.get_metrics()["has_spock"] is False


def _make_minimal_obs():
    """Build a minimal Observation for testing."""
    from sfb.protocol.game_protocol import (
        ActionType,
        GameClock,
        GameStateSnapshot,
        HexMapSnapshot,
        Observation,
        ScenarioSnapshot,
        TurnPhase,
    )

    return Observation(
        player_id="player_1",
        visible_state=GameStateSnapshot(
            clock=GameClock(turn=1, impulse=0, phase=TurnPhase.ENERGY_ALLOCATION),
            ships={},
            hex_map=HexMapSnapshot(width=40, height=30),
            scenario=ScenarioSnapshot(scenario_id="1", name="Test"),
        ),
        legal_actions=[ActionType.MOVE_FORWARD],
    )
