"""Tests for subprocess-isolated LLM agents.

Tests the extended stdio protocol (init, query RPC, observation/action),
StdioQueryProxy, StdioAgentTransport query dispatch, and agent lifecycle.
"""
from __future__ import annotations

import asyncio
import json
from io import StringIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from sfb.agents.stdio_transport import StdioAgentTransport
from sfb.protocol.game_protocol import ActionType, Observation

# --- Fixtures ---

@pytest.fixture
def agent_dir():
    """Path to the llm_agent directory."""
    return Path(__file__).resolve().parent.parent.parent / "src" / "sfb" / "agents" / "llm_agent"


@pytest.fixture
def transport(agent_dir):
    """StdioAgentTransport for the LLM agent."""
    return StdioAgentTransport(
        agent_dir=agent_dir,
        player_id="p1",
        isolation="dev",
        allow_network=True,
        timeout=10.0,
    )


@pytest.fixture
def mock_game_api():
    """Mock GameAPI for query RPC tests."""
    api = MagicMock()
    api.get_filtered_snapshot.return_value = MagicMock(
        model_dump=MagicMock(return_value={"ships": {}, "clock": {"turn": 1}})
    )
    api.get_weapon_chart.return_value = {"weapon": "Phaser1", "damage": [8, 5, 3]}
    api.get_impulse_chart.return_value = {"speed": 10, "moves": [1, 5, 9]}
    api.get_turn_mode.return_value = {"speed": 10, "turn_mode": 4}
    api.query_rules.return_value = MagicMock(
        model_dump=MagicMock(return_value={"answer": "test rule"})
    )
    api.get_results_batch.return_value = MagicMock(
        model_dump=MagicMock(return_value={"events": []})
    )
    api.state = MagicMock()
    api.state.ships = {}
    return api


# --- Test 1: Init message protocol ---

class TestInitProtocol:
    """Test the init message handshake."""

    def test_manifest_exists(self, agent_dir):
        """Verify the LLM agent manifest is in place."""
        manifest_path = agent_dir / "manifest.json"
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text())
        assert manifest["name"] == "llm_agent"
        assert manifest["requires_network"] is True
        assert "network" in manifest["capabilities"]

    def test_agent_module_exists(self, agent_dir):
        """Verify agent.py exists with SubprocessLLMAgent."""
        agent_path = agent_dir / "agent.py"
        assert agent_path.exists()
        content = agent_path.read_text()
        assert "SubprocessLLMAgent" in content
        assert "AgentHarness" in content

    def test_query_proxy_exists(self, agent_dir):
        """Verify query_proxy.py exists with StdioQueryProxy."""
        proxy_path = agent_dir / "query_proxy.py"
        assert proxy_path.exists()
        content = proxy_path.read_text()
        assert "StdioQueryProxy" in content

    @pytest.mark.asyncio
    async def test_send_init_not_started(self, transport):
        """send_init should fail if subprocess not started."""
        with pytest.raises(RuntimeError, match="not started"):
            await transport.send_init({"provider": "lmstudio"})

    def test_transport_has_deferred_init(self, transport):
        """Transport should support _deferred_init_config attribute."""
        assert hasattr(transport, '_deferred_init_config')
        transport._deferred_init_config = {"provider": "lmstudio"}
        assert transport._deferred_init_config["provider"] == "lmstudio"


# --- Test 2: Observation/action roundtrip ---

class TestObservationActionRoundtrip:
    """Test the extended request_action with query RPC."""

    @pytest.mark.asyncio
    async def test_simple_action_response(self, transport):
        """A simple action response (no queries) should work like before."""
        # Mock the subprocess
        transport._process = MagicMock()
        transport._process.stdin = MagicMock()
        transport._process.stdin.write = MagicMock()
        transport._process.stdin.drain = AsyncMock()
        transport._process.stdout = MagicMock()

        # Simulate subprocess returning an action immediately
        action_response = json.dumps({
            "action": {
                "player_id": "p1",
                "ship_id": "ship1",
                "action_type": "HOLD_FIRE",
                "params": {},
            }
        }).encode() + b"\n"

        transport._process.stdout.readline = AsyncMock(return_value=action_response)

        obs = _make_observation("p1")
        action = await transport.request_action(obs)

        assert action.action_type == ActionType.HOLD_FIRE
        assert action.player_id == "p1"
        assert action.ship_id == "ship1"


# --- Test 3: Query tool RPC ---

class TestQueryToolRPC:
    """Test query tool RPC dispatch from parent side."""

    def test_handle_get_game_state(self, transport, mock_game_api):
        """Query RPC for get_game_state should return filtered state."""
        transport.set_game_api(mock_game_api)
        result = transport._handle_query_rpc("get_game_state", {})
        assert "ships" in result
        assert "clock" in result

    def test_handle_get_weapon_chart(self, transport, mock_game_api):
        """Query RPC for get_weapon_chart should return chart data."""
        transport.set_game_api(mock_game_api)
        result = transport._handle_query_rpc("get_weapon_chart", {"weapon": "Phaser1"})
        assert result["weapon"] == "Phaser1"

    def test_handle_get_impulse_chart(self, transport, mock_game_api):
        """Query RPC for get_impulse_chart should return chart data."""
        transport.set_game_api(mock_game_api)
        result = transport._handle_query_rpc("get_impulse_chart", {"speed": 10})
        assert result["speed"] == 10

    def test_handle_get_turn_mode(self, transport, mock_game_api):
        """Query RPC for get_turn_mode should return turn mode data."""
        transport.set_game_api(mock_game_api)
        result = transport._handle_query_rpc("get_turn_mode", {"speed": 10})
        assert result["turn_mode"] == 4

    def test_handle_unknown_method(self, transport, mock_game_api):
        """Unknown query methods should return error."""
        transport.set_game_api(mock_game_api)
        result = transport._handle_query_rpc("nonexistent_method", {})
        assert "error" in result

    def test_handle_query_no_game_api(self, transport):
        """Query RPC without game_api should return error."""
        result = transport._handle_query_rpc("get_game_state", {})
        assert "error" in result

    @pytest.mark.asyncio
    async def test_interleaved_query_and_action(self, transport, mock_game_api):
        """request_action should handle interleaved query/action messages."""
        transport._process = MagicMock()
        transport._process.stdin = MagicMock()
        transport._process.stdin.write = MagicMock()
        transport._process.stdin.drain = AsyncMock()
        transport._process.stdout = MagicMock()
        transport.set_game_api(mock_game_api)

        # Simulate: query → query_result → action
        query_msg = json.dumps({
            "query": "get_game_state", "args": {}
        }).encode() + b"\n"
        action_msg = json.dumps({
            "action": {
                "player_id": "p1",
                "ship_id": "ship1",
                "action_type": "HOLD_FIRE",
                "params": {},
            }
        }).encode() + b"\n"

        transport._process.stdout.readline = AsyncMock(
            side_effect=[query_msg, action_msg]
        )

        obs = _make_observation("p1")
        action = await transport.request_action(obs)

        assert action.action_type == ActionType.HOLD_FIRE
        # Verify query_result was sent back
        calls = transport._process.stdin.write.call_args_list
        # First call is observation, second is query_result
        assert len(calls) >= 2
        query_result_msg = json.loads(calls[1][0][0].decode())
        assert "query_result" in query_result_msg


# --- Test 4: .env loading ---

class TestEnvLoading:
    """Test .env template and loading behavior."""

    def test_env_template_exists(self, agent_dir):
        """Verify .env.template exists with expected content."""
        template_path = agent_dir / ".env.template"
        assert template_path.exists()
        content = template_path.read_text()
        assert "OPENROUTER_API_KEY" in content
        assert "ANTHROPIC_API_KEY" in content

    def test_subprocess_llm_agent_initialize_loads_env(self):
        """SubprocessLLMAgent.initialize should try to load .env."""
        from sfb.agents.llm_agent.agent import SubprocessLLMAgent
        agent = SubprocessLLMAgent(player_id="p1")
        assert agent._llm_harness is None
        assert hasattr(agent, 'initialize')


# --- Test 5: Two agents isolated ---

class TestTwoAgentsIsolated:
    """Test that two transports are independent."""

    def test_independent_transport_instances(self, agent_dir):
        """Two transports should have independent state."""
        t1 = StdioAgentTransport(agent_dir=agent_dir, player_id="p1", isolation="dev")
        t2 = StdioAgentTransport(agent_dir=agent_dir, player_id="p2", isolation="dev")

        assert t1.get_player_id() == "p1"
        assert t2.get_player_id() == "p2"
        assert t1._audit_log is not t2._audit_log
        assert t1._process is None
        assert t2._process is None

    def test_independent_query_dispatch(self, agent_dir, mock_game_api):
        """Each transport should have its own game_view for query RPC."""
        t1 = StdioAgentTransport(agent_dir=agent_dir, player_id="p1", isolation="dev")
        t2 = StdioAgentTransport(agent_dir=agent_dir, player_id="p2", isolation="dev")

        t1.set_game_api(mock_game_api)
        t2.set_game_api(mock_game_api)

        # Both should work independently
        r1 = t1._handle_query_rpc("get_game_state", {})
        r2 = t2._handle_query_rpc("get_game_state", {})
        assert r1 == r2  # Same data (from same mock)

        # Views are scoped to different player IDs
        assert t1._game_view.player_id == "p1"
        assert t2._game_view.player_id == "p2"

        # But they are separate view objects
        assert t1._game_view is not t2._game_view


# --- Test 6: Sandbox profile ---

class TestSandboxProfile:
    """Test SBPL sandbox profile selection."""

    def test_sandbox_profile_exists(self, agent_dir):
        """Agent directory should have a sandbox.sb with network rules."""
        sb_path = agent_dir / "sandbox.sb"
        assert sb_path.exists()
        content = sb_path.read_text()
        assert "localhost" in content
        assert "network" in content

    def test_allow_network_flag(self, agent_dir):
        """allow_network=True should use the network-enabled profile."""
        t = StdioAgentTransport(
            agent_dir=agent_dir, player_id="p1",
            isolation="sandbox", allow_network=True,
        )
        assert t._allow_network is True

    def test_default_no_network(self, agent_dir):
        """Default transport should NOT allow network."""
        t = StdioAgentTransport(
            agent_dir=agent_dir, player_id="p1",
            isolation="sandbox",
        )
        assert t._allow_network is False


# --- Test 7: Timeout handling ---

class TestTimeoutHandling:
    """Test timeout behavior on slow responses."""

    def test_custom_timeout(self, agent_dir):
        """Transport should accept custom timeout."""
        t = StdioAgentTransport(
            agent_dir=agent_dir, player_id="p1",
            isolation="dev", timeout=60.0,
        )
        assert t._timeout == 60.0

    def test_default_timeout(self, agent_dir):
        """Default timeout should be reasonable for LLM decisions."""
        t = StdioAgentTransport(
            agent_dir=agent_dir, player_id="p1",
            isolation="dev",
        )
        assert t._timeout == 120.0

    @pytest.mark.asyncio
    async def test_timeout_on_slow_response(self, transport):
        """Should raise TimeoutError on slow subprocess response."""
        transport._process = MagicMock()
        transport._process.stdin = MagicMock()
        transport._process.stdin.write = MagicMock()
        transport._process.stdin.drain = AsyncMock()
        transport._process.stdout = MagicMock()

        # Simulate a response that never comes (readline hangs)
        async def slow_readline():
            await asyncio.sleep(100)
            return b""

        transport._process.stdout.readline = slow_readline
        transport._timeout = 0.1  # Very short timeout for test

        obs = _make_observation("p1")
        with pytest.raises(asyncio.TimeoutError):
            await transport.request_action(obs)


# --- Test 8: Error recovery ---

class TestErrorRecovery:
    """Test error handling on subprocess issues."""

    @pytest.mark.asyncio
    async def test_error_response_from_subprocess(self, transport):
        """Should raise RuntimeError on error response."""
        transport._process = MagicMock()
        transport._process.stdin = MagicMock()
        transport._process.stdin.write = MagicMock()
        transport._process.stdin.drain = AsyncMock()
        transport._process.stdout = MagicMock()

        error_response = json.dumps({
            "error": "LLM provider connection failed"
        }).encode() + b"\n"

        transport._process.stdout.readline = AsyncMock(return_value=error_response)

        obs = _make_observation("p1")
        with pytest.raises(RuntimeError, match="LLM provider connection failed"):
            await transport.request_action(obs)

    @pytest.mark.asyncio
    async def test_closed_stdout(self, transport):
        """Should raise RuntimeError on closed stdout."""
        transport._process = MagicMock()
        transport._process.stdin = MagicMock()
        transport._process.stdin.write = MagicMock()
        transport._process.stdin.drain = AsyncMock()
        transport._process.stdout = MagicMock()

        transport._process.stdout.readline = AsyncMock(return_value=b"")

        obs = _make_observation("p1")
        with pytest.raises(RuntimeError, match="closed stdout"):
            await transport.request_action(obs)


# --- Test 9: Shutdown ---

class TestShutdown:
    """Test clean shutdown protocol."""

    @pytest.mark.asyncio
    async def test_graceful_shutdown(self, transport):
        """Stop should send shutdown and terminate."""
        mock_process = MagicMock()
        mock_process.returncode = None
        mock_process.stdin = MagicMock()
        mock_process.stdin.write = MagicMock()
        mock_process.stdin.drain = AsyncMock()
        mock_process.wait = AsyncMock(return_value=0)
        mock_process.terminate = MagicMock()
        transport._process = mock_process

        await transport.stop()

        # Should have tried to send shutdown message
        write_calls = mock_process.stdin.write.call_args_list
        assert len(write_calls) >= 1
        shutdown_msg = json.loads(write_calls[0][0][0].decode())
        assert "shutdown" in shutdown_msg

        # Should have terminated
        mock_process.terminate.assert_called_once()
        assert transport._process is None

    @pytest.mark.asyncio
    async def test_stop_already_stopped(self, transport):
        """Stop on already-stopped transport should be no-op."""
        assert transport._process is None
        await transport.stop()  # Should not raise


# --- Test 10: Audit log ---

class TestAuditLog:
    """Test decision timing captured in audit log."""

    @pytest.mark.asyncio
    async def test_audit_log_records_decisions(self, transport):
        """Audit log should record decision events with timing."""
        transport._process = MagicMock()
        transport._process.stdin = MagicMock()
        transport._process.stdin.write = MagicMock()
        transport._process.stdin.drain = AsyncMock()
        transport._process.stdout = MagicMock()

        action_response = json.dumps({
            "action": {
                "player_id": "p1",
                "ship_id": "ship1",
                "action_type": "HOLD_FIRE",
                "params": {},
            }
        }).encode() + b"\n"

        transport._process.stdout.readline = AsyncMock(return_value=action_response)

        obs = _make_observation("p1")
        await transport.request_action(obs)

        assert len(transport.audit_log) == 1
        entry = transport.audit_log[0]
        assert entry["event"] == "decision"
        assert "wall_time_ms" in entry
        assert entry["action_type"] == "HOLD_FIRE"
        assert "query_rpc_count" in entry
        assert entry["query_rpc_count"] == 0

    @pytest.mark.asyncio
    async def test_audit_log_records_query_count(self, transport, mock_game_api):
        """Audit log should count query RPC calls."""
        transport._process = MagicMock()
        transport._process.stdin = MagicMock()
        transport._process.stdin.write = MagicMock()
        transport._process.stdin.drain = AsyncMock()
        transport._process.stdout = MagicMock()
        transport.set_game_api(mock_game_api)

        # Two queries then action
        query1 = json.dumps({"query": "get_game_state", "args": {}}).encode() + b"\n"
        query2 = json.dumps({"query": "get_weapon_chart", "args": {"weapon": "Phaser1"}}).encode() + b"\n"
        action = json.dumps({
            "action": {"player_id": "p1", "ship_id": "s1", "action_type": "HOLD_FIRE", "params": {}}
        }).encode() + b"\n"

        transport._process.stdout.readline = AsyncMock(
            side_effect=[query1, query2, action]
        )

        obs = _make_observation("p1")
        await transport.request_action(obs)

        entry = transport.audit_log[0]
        assert entry["query_rpc_count"] == 2


# --- Test: StdioQueryProxy ---

class TestStdioQueryProxy:
    """Test the subprocess-side query proxy."""

    def test_rpc_roundtrip(self):
        """StdioQueryProxy._rpc should write query and read response."""
        from sfb.agents.llm_agent.query_proxy import StdioQueryProxy

        # Simulate stdin/stdout with StringIO
        stdin_stream = StringIO('{"query_result": {"ships": {}}}\n')
        stdout_stream = StringIO()

        proxy = StdioQueryProxy(
            player_id="p1",
            stdin_stream=stdin_stream,
            stdout_stream=stdout_stream,
        )

        result = proxy.get_state()
        assert result == {"ships": {}}

        # Verify the query was written to stdout
        stdout_stream.seek(0)
        query_line = stdout_stream.readline()
        query = json.loads(query_line)
        assert query["query"] == "get_game_state"

    def test_rpc_error(self):
        """StdioQueryProxy should raise on error response."""
        from sfb.agents.llm_agent.query_proxy import StdioQueryProxy

        stdin_stream = StringIO('{"error": "not available"}\n')
        stdout_stream = StringIO()

        proxy = StdioQueryProxy(
            player_id="p1",
            stdin_stream=stdin_stream,
            stdout_stream=stdout_stream,
        )

        with pytest.raises(RuntimeError, match="Query RPC error"):
            proxy.get_state()

    def test_all_methods(self):
        """All GameInterface methods should be implemented."""
        from sfb.agents.llm_agent.query_proxy import StdioQueryProxy

        proxy = StdioQueryProxy(player_id="p1")
        caps = proxy.list_capabilities()
        assert "get_state" in caps
        assert "get_weapon_chart" in caps
        assert "get_impulse_chart" in caps
        assert "get_turn_mode" in caps
        assert "query_rules" in caps
        assert "get_results" in caps


# --- Test: Agent Registry Integration ---

class TestRegistryIntegration:
    """Test that the registry creates subprocess doctrine agents correctly."""

    def test_create_viper_agent(self):
        """Creating a viper agent should return StdioAgentTransport (default subprocess)."""
        from sfb.ml.agent_registry import get_registry
        registry = get_registry()

        agent = registry.create(
            "viper", player_id="p1", game_id="g1",
        )
        assert isinstance(agent, StdioAgentTransport)
        assert agent.get_player_id() == "p1"
        assert agent._allow_network is True
        assert agent._deferred_init_config is not None
        assert agent._deferred_init_config["doctrine"] == "viper"

    def test_create_in_process_doctrine_agent(self):
        """Creating a doctrine agent with in_process should return deferred adapter."""
        from sfb.ml.agent_registry import get_registry
        registry = get_registry()

        agent = registry.create(
            "viper", player_id="p1", game_id="g1",
            isolation="in_process",
        )
        assert not isinstance(agent, StdioAgentTransport)
        assert hasattr(agent, 'wire_game')


# --- Helpers ---

def _make_observation(player_id: str) -> Observation:
    """Create a minimal Observation for testing."""
    from sfb.protocol.game_protocol import (
        GameClock,
        GameStateSnapshot,
        HexMapSnapshot,
        ScenarioSnapshot,
        TurnPhase,
    )

    state = GameStateSnapshot(
        ships={},
        clock=GameClock(turn=1, impulse=1, phase=TurnPhase.ENERGY_ALLOCATION),
        hex_map=HexMapSnapshot(width=30, height=30),
        scenario=ScenarioSnapshot(scenario_id="test", name="Test"),
    )
    return Observation(
        player_id=player_id,
        visible_state=state,
        legal_actions=[ActionType.HOLD_FIRE],
    )
