"""Tests for per-agent isolation mode — StdioAgentTransport routing and lifecycle."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from sfb.agents.stdio_transport import StdioAgentTransport
from sfb.ml.agent_registry import (
    _create_doctrine_agent,
    _create_harness_agent,
    _DeferredHarnessAdapter,
    _DeferredLLMAdapter,
    get_registry,
    reset_registry,
)


@pytest.fixture(autouse=True)
def clean_registry():
    """Reset global registry before/after each test."""
    reset_registry()
    yield
    reset_registry()


# --- Registry routing tests ---


class TestRegistryIsolationRouting:
    """Verify registry routes to correct player type based on isolation param."""

    def test_in_process_returns_deferred_adapter(self):
        """Default (in_process) should return _DeferredHarnessAdapter."""
        agent = _create_harness_agent("p1", "g1", mode="passive")
        assert isinstance(agent, _DeferredHarnessAdapter)

    def test_in_process_explicit_returns_deferred_adapter(self):
        """Explicit in_process should return _DeferredHarnessAdapter."""
        agent = _create_harness_agent("p1", "g1", mode="passive", isolation="in_process")
        assert isinstance(agent, _DeferredHarnessAdapter)

    def test_dev_isolation_returns_stdio_transport(self):
        """isolation='dev' should return StdioAgentTransport."""
        agent = _create_harness_agent("p1", "g1", mode="passive", isolation="dev")
        assert isinstance(agent, StdioAgentTransport)
        assert agent._player_id == "p1"
        assert agent._isolation == "dev"

    def test_sandbox_isolation_returns_stdio_transport(self):
        """isolation='sandbox' should return StdioAgentTransport."""
        agent = _create_harness_agent("p1", "g1", mode="random", isolation="sandbox")
        assert isinstance(agent, StdioAgentTransport)
        assert agent._isolation == "sandbox"

    def test_stdio_transport_agent_dir_passive(self):
        """Passive mode should point to test_passive agent directory."""
        agent = _create_harness_agent("p1", "g1", mode="passive", isolation="dev")
        assert isinstance(agent, StdioAgentTransport)
        assert agent._agent_dir.name == "test_passive"
        assert (agent._agent_dir / "agent.py").exists()

    def test_stdio_transport_agent_dir_random(self):
        """Random mode should point to test_random agent directory."""
        agent = _create_harness_agent("p1", "g1", mode="random", isolation="dev")
        assert isinstance(agent, StdioAgentTransport)
        assert agent._agent_dir.name == "test_random"
        assert (agent._agent_dir / "agent.py").exists()

    def test_registry_create_with_isolation(self):
        """Full registry.create() path should forward isolation kwarg."""
        registry = get_registry()
        agent = registry.create("test_passive", player_id="p1", isolation="dev")
        assert isinstance(agent, StdioAgentTransport)

    def test_registry_create_default_in_process(self):
        """Full registry.create() without isolation should return in-process agent."""
        registry = get_registry()
        agent = registry.create("test_passive", player_id="p1")
        assert isinstance(agent, _DeferredHarnessAdapter)


class TestDoctrineSubprocessIsolation:
    """Doctrine agents with subprocess isolation should return StdioAgentTransport."""

    def test_doctrine_subprocess_isolation(self):
        """Doctrine agent with subprocess isolation should return StdioAgentTransport."""
        agent = _create_doctrine_agent("p1", "g1", doctrine="viper", isolation="dev")
        assert isinstance(agent, StdioAgentTransport)
        assert agent._allow_network is True
        assert agent._deferred_init_config is not None
        assert agent._deferred_init_config["doctrine"] == "viper"

    def test_doctrine_in_process(self):
        """Doctrine agent with in_process isolation should return deferred adapter."""
        agent = _create_doctrine_agent("p1", "g1", doctrine="viper", isolation="in_process")
        assert isinstance(agent, _DeferredLLMAdapter)
        assert hasattr(agent, 'wire_game')

    def test_doctrine_agent_dir_viper(self):
        """Viper doctrine should point to viper agent directory."""
        agent = _create_doctrine_agent("p1", "g1", doctrine="viper", isolation="dev")
        assert isinstance(agent, StdioAgentTransport)
        assert agent._agent_dir.name == "viper"
        assert (agent._agent_dir / "agent.py").exists()

    def test_doctrine_agent_dir_sentinel(self):
        """Sentinel doctrine should point to sentinel agent directory."""
        agent = _create_doctrine_agent("p1", "g1", doctrine="sentinel", isolation="dev")
        assert isinstance(agent, StdioAgentTransport)
        assert agent._agent_dir.name == "sentinel"
        assert (agent._agent_dir / "agent.py").exists()

    def test_doctrine_default_isolation_is_dev(self):
        """Default isolation for doctrine agents should be 'dev' (subprocess)."""
        agent = _create_doctrine_agent("p1", "g1", doctrine="viper")
        assert isinstance(agent, StdioAgentTransport)
        assert agent._isolation == "dev"


# --- StdioAgentTransport tests ---


class TestStdioTransportInterface:
    """Test StdioAgentTransport PlayerInterface compliance."""

    def test_player_id(self):
        transport = StdioAgentTransport(
            agent_dir="/tmp/fake_agent",
            player_id="p1",
            isolation="dev",
        )
        assert transport.get_player_id() == "p1"

    def test_player_type_no_manifest(self):
        transport = StdioAgentTransport(
            agent_dir="/tmp/fake_agent",
            player_id="p1",
            isolation="dev",
        )
        assert transport.get_player_type() == "stdio_agent"

    def test_player_type_with_manifest(self, tmp_path):
        agent_dir = tmp_path / "test_agent"
        agent_dir.mkdir()
        manifest = {"name": "custom_agent", "version": "1.0"}
        (agent_dir / "manifest.json").write_text(json.dumps(manifest))

        transport = StdioAgentTransport(
            agent_dir=agent_dir,
            player_id="p1",
            isolation="dev",
        )
        assert transport.get_player_type() == "custom_agent"

    def test_audit_log_empty_initially(self):
        transport = StdioAgentTransport(
            agent_dir="/tmp/fake_agent",
            player_id="p1",
            isolation="dev",
        )
        assert transport.audit_log == []


class TestStdioTransportLifecycle:
    """Test start/stop lifecycle of StdioAgentTransport."""

    @pytest.mark.asyncio
    async def test_start_creates_subprocess(self):
        """Start should spawn the agent subprocess."""
        agent_dir = Path(__file__).resolve().parents[1] / ".." / "src" / "sfb" / "agents" / "test_passive"
        agent_dir = agent_dir.resolve()

        transport = StdioAgentTransport(
            agent_dir=agent_dir,
            player_id="p1",
            isolation="dev",  # No sandbox restrictions
        )

        await transport.start()
        try:
            assert transport._process is not None
            assert transport._process.returncode is None  # Still running
            assert len(transport.audit_log) == 1
            assert transport.audit_log[0]["event"] == "started"
            assert transport.audit_log[0]["isolation"] == "dev"
        finally:
            await transport.stop()

    @pytest.mark.asyncio
    async def test_stop_terminates_subprocess(self):
        """Stop should terminate and clean up the subprocess."""
        agent_dir = Path(__file__).resolve().parents[1] / ".." / "src" / "sfb" / "agents" / "test_passive"
        agent_dir = agent_dir.resolve()

        transport = StdioAgentTransport(
            agent_dir=agent_dir,
            player_id="p1",
            isolation="dev",
        )

        await transport.start()
        await transport.stop()

        assert transport._process is None
        assert len(transport.audit_log) == 2
        assert transport.audit_log[1]["event"] == "stopped"

    @pytest.mark.asyncio
    async def test_stop_idempotent(self):
        """Stopping when not started should be safe."""
        transport = StdioAgentTransport(
            agent_dir="/tmp/fake_agent",
            player_id="p1",
            isolation="dev",
        )
        await transport.stop()  # Should not raise

    @pytest.mark.asyncio
    async def test_request_action_without_start_raises(self):
        """Calling request_action before start should raise RuntimeError."""
        transport = StdioAgentTransport(
            agent_dir="/tmp/fake_agent",
            player_id="p1",
            isolation="dev",
        )
        from sfb.protocol.game_protocol import GameStateSnapshot, Observation
        snapshot = GameStateSnapshot.model_construct()
        obs = Observation.model_construct(
            player_id="p1",
            visible_state=snapshot,
            legal_actions=[],
        )
        with pytest.raises(RuntimeError, match="not started"):
            await transport.request_action(obs)


class TestStdioTransportDecision:
    """Integration test: send an observation, get a valid action back."""

    @pytest.mark.asyncio
    async def test_passive_agent_returns_valid_action(self):
        """PassiveTestAgent via stdio should return a valid PlayerAction."""
        agent_dir = Path(__file__).resolve().parents[1] / ".." / "src" / "sfb" / "agents" / "test_passive"
        agent_dir = agent_dir.resolve()

        transport = StdioAgentTransport(
            agent_dir=agent_dir,
            player_id="p1",
            isolation="dev",
        )

        await transport.start()
        try:
            from sfb.protocol.game_protocol import ActionType, Observation

            # Build a proper observation using a real scenario setup
            from sfb.scenario import load_scenario, setup_game_from_scenario
            scenario = load_scenario("1")
            state = setup_game_from_scenario(scenario)
            snapshot = state.to_snapshot()

            # Set a ship owner to match our player_id
            ship_id = next(iter(snapshot.ships))
            snapshot.ships[ship_id].owner_id = "p1"

            obs = Observation(
                player_id="p1",
                visible_state=snapshot,
                legal_actions=[
                    ActionType.HOLD_POSITION,
                    ActionType.SUBMIT_EAF,
                ],
            )

            action = await transport.request_action(obs)
            assert action.player_id == "p1"
            assert action.action_type == ActionType.HOLD_POSITION
            # Audit log should have start + decision
            assert len(transport.audit_log) == 2
            assert transport.audit_log[1]["event"] == "decision"
            assert transport.audit_log[1]["wall_time_ms"] > 0
        finally:
            await transport.stop()


# --- GameManager transport wiring tests ---


class TestGameManagerTransportWiring:
    """Verify GameManager starts/stops transports correctly."""

    @pytest.mark.asyncio
    async def test_start_transports_calls_start(self):
        """_start_transports should call start() on StdioAgentTransport players."""
        from web.game_manager import GameManager, GameSession

        gm = GameManager()
        mock_transport = AsyncMock(spec=StdioAgentTransport)
        mock_transport.start = AsyncMock()
        mock_transport.stop = AsyncMock()

        session = MagicMock(spec=GameSession)
        session.players = {"p1": mock_transport}

        await gm._start_transports(session)
        mock_transport.start.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_stop_transports_calls_stop(self):
        """_stop_transports should call stop() on StdioAgentTransport players."""
        from web.game_manager import GameManager, GameSession

        gm = GameManager()
        mock_transport = AsyncMock(spec=StdioAgentTransport)
        mock_transport.stop = AsyncMock()

        session = MagicMock(spec=GameSession)
        session.players = {"p1": mock_transport}

        await gm._stop_transports(session)
        mock_transport.stop.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_start_transports_skips_non_transport_players(self):
        """_start_transports should skip players without start()."""
        from web.game_manager import GameManager, GameSession

        gm = GameManager()
        mock_player = MagicMock()
        # Remove start/stop to simulate a regular in-process player
        del mock_player.start
        del mock_player.stop

        session = MagicMock(spec=GameSession)
        session.players = {"p1": mock_player}

        # Should not raise
        await gm._start_transports(session)
        await gm._stop_transports(session)
