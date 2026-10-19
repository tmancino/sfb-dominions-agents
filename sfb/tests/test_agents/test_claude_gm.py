"""Tests for Claude GM -- tools, memory, player manager, and agent orchestration.

Tests validate structure and engine integration without making actual API calls.
Uses real game state objects and protocol types.
"""
from __future__ import annotations

import pytest
from agents.claude_gm.gm_agent import ClaudeGM
from agents.claude_gm.gm_memory import GMMemory
from agents.claude_gm.gm_tools import execute_tool, get_gm_tools
from agents.claude_gm.player_manager import PlayerManager
from sfb.engine.game_state import GameState
from sfb.protocol.game_protocol import (
    ActionType,
    Facing,
    GameClock,
    GameStateSnapshot,
    HexCoordSnapshot,
    HexMapSnapshot,
    ImpulseSubPhase,
    Observation,
    PlayerAction,
    ScenarioSnapshot,
    ShipSnapshot,
    TurnPhase,
)
from sfb.protocol.player_protocol import PlayerInterface

# ---------------------------------------------------------------------------
# Helpers -- real game objects, no mocks
# ---------------------------------------------------------------------------

def _make_game_state(
    phase: TurnPhase = TurnPhase.ENERGY_ALLOCATION,
    impulse: int = 0,
    sub_phase: ImpulseSubPhase | None = None,
) -> GameState:
    """Create a real GameState with two ships."""
    state = GameState()
    state.clock = GameClock(
        turn=1, impulse=impulse, phase=phase, sub_phase=sub_phase,
    )
    state.ships = {
        "fed_ca_1": ShipSnapshot(
            ship_id="fed_ca_1",
            owner_id="player1",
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
    return state


class SimpleAgent(PlayerInterface):
    """Deterministic agent for testing -- always picks first legal action."""

    def __init__(self, player_id: str, ship_id: str) -> None:
        self._player_id = player_id
        self._ship_id = ship_id

    async def request_action(self, observation: Observation) -> PlayerAction:
        action_type = observation.legal_actions[0] if observation.legal_actions else ActionType.HOLD_FIRE
        return PlayerAction(
            player_id=self._player_id,
            ship_id=self._ship_id,
            action_type=action_type,
        )

    def get_player_type(self) -> str:
        return "test"

    def get_player_id(self) -> str:
        return self._player_id


def _make_agents() -> dict[str, PlayerInterface]:
    """Create two simple agents for testing."""
    return {
        "player1": SimpleAgent("player1", "fed_ca_1"),
        "player2": SimpleAgent("player2", "kli_d7_1"),
    }


# ---------------------------------------------------------------------------
# GM Tools Schema Tests
# ---------------------------------------------------------------------------

class TestGMToolsSchema:
    def test_get_gm_tools_returns_list(self):
        tools = get_gm_tools()
        assert isinstance(tools, list)
        assert len(tools) == 8

    def test_all_tools_have_required_fields(self):
        tools = get_gm_tools()
        for tool in tools:
            assert "name" in tool
            assert "description" in tool
            assert "input_schema" in tool
            assert isinstance(tool["name"], str)
            assert isinstance(tool["description"], str)
            assert isinstance(tool["input_schema"], dict)

    def test_tool_names_are_unique(self):
        tools = get_gm_tools()
        names = [t["name"] for t in tools]
        assert len(names) == len(set(names))

    def test_expected_tools_present(self):
        tools = get_gm_tools()
        names = {t["name"] for t in tools}
        expected = {
            "validate_action", "resolve_combat", "advance_impulse",
            "query_weapon_chart", "calculate_range", "check_victory",
            "get_bridge_report", "get_legal_actions",
        }
        assert names == expected

    def test_input_schemas_are_valid_json_schema(self):
        tools = get_gm_tools()
        for tool in tools:
            schema = tool["input_schema"]
            assert schema["type"] == "object"
            assert "properties" in schema


# ---------------------------------------------------------------------------
# GM Tool Execution Tests
# ---------------------------------------------------------------------------

class TestGMToolExecution:
    def test_validate_action_legal(self):
        state = _make_game_state(phase=TurnPhase.ENERGY_ALLOCATION)
        result = execute_tool("validate_action", {
            "player_id": "player1",
            "ship_id": "fed_ca_1",
            "action_type": "SUBMIT_EAF",
        }, state)
        assert result["valid"] is True
        assert result["error"] == ""

    def test_validate_action_illegal(self):
        state = _make_game_state(phase=TurnPhase.ENERGY_ALLOCATION)
        result = execute_tool("validate_action", {
            "player_id": "player1",
            "ship_id": "fed_ca_1",
            "action_type": "FIRE_WEAPON",
        }, state)
        assert result["valid"] is False
        assert result["error"] != ""

    def test_validate_action_unknown_type(self):
        state = _make_game_state()
        result = execute_tool("validate_action", {
            "player_id": "player1",
            "ship_id": "fed_ca_1",
            "action_type": "NONEXISTENT",
        }, state)
        assert result["valid"] is False

    def test_calculate_range_between_ships(self):
        state = _make_game_state()
        result = execute_tool("calculate_range", {
            "ship_a_id": "fed_ca_1",
            "ship_b_id": "kli_d7_1",
        }, state)
        assert "range" in result
        assert isinstance(result["range"], int)
        assert result["range"] > 0
        assert result["ship_a"] == "fed_ca_1"
        assert result["ship_b"] == "kli_d7_1"

    def test_calculate_range_ship_not_found(self):
        state = _make_game_state()
        result = execute_tool("calculate_range", {
            "ship_a_id": "fed_ca_1",
            "ship_b_id": "nonexistent",
        }, state)
        assert "error" in result

    def test_check_victory_no_winner(self):
        state = _make_game_state()
        result = execute_tool("check_victory", {}, state)
        assert result["game_over"] is False
        assert "survivors" in result
        assert len(result["survivors"]) == 2

    def test_check_victory_one_destroyed(self):
        state = _make_game_state()
        snap = state.ships["kli_d7_1"]
        state.ships["kli_d7_1"] = snap.model_copy(update={"is_destroyed": True})
        result = execute_tool("check_victory", {}, state)
        assert result["game_over"] is True
        assert result["winner"] == "player1"

    def test_advance_impulse(self):
        state = _make_game_state(phase=TurnPhase.ENERGY_ALLOCATION)
        result = execute_tool("advance_impulse", {}, state)
        assert result["previous_phase"] == "ENERGY_ALLOCATION"
        assert result["current_phase"] == "SPEED_DETERMINATION"

    def test_get_legal_actions_ea_phase(self):
        state = _make_game_state(phase=TurnPhase.ENERGY_ALLOCATION)
        result = execute_tool("get_legal_actions", {
            "ship_id": "fed_ca_1",
        }, state)
        assert "SUBMIT_EAF" in result["legal_actions"]
        assert result["phase"] == "ENERGY_ALLOCATION"

    def test_get_legal_actions_ship_not_found(self):
        state = _make_game_state()
        result = execute_tool("get_legal_actions", {
            "ship_id": "nonexistent",
        }, state)
        assert "error" in result

    def test_get_bridge_report(self):
        state = _make_game_state(phase=TurnPhase.ENERGY_ALLOCATION)
        result = execute_tool("get_bridge_report", {
            "ship_id": "fed_ca_1",
        }, state)
        assert result["ship_id"] == "fed_ca_1"
        assert "report" in result
        assert "Captain" in result["report"]
        assert "SHIP STATUS" in result["report"]

    def test_get_bridge_report_ship_not_found(self):
        state = _make_game_state()
        result = execute_tool("get_bridge_report", {
            "ship_id": "nonexistent",
        }, state)
        assert "error" in result

    def test_unknown_tool(self):
        state = _make_game_state()
        result = execute_tool("nonexistent_tool", {}, state)
        assert "error" in result

    def test_resolve_combat_wrong_phase(self):
        state = _make_game_state(phase=TurnPhase.ENERGY_ALLOCATION)
        result = execute_tool("resolve_combat", {
            "player_id": "player1",
            "ship_id": "fed_ca_1",
            "target_ship_id": "kli_d7_1",
            "weapon_id": "phaser_1",
        }, state)
        assert result["resolved"] is False
        assert result["error"] != ""

    def test_resolve_combat_in_fire_phase(self):
        state = _make_game_state(
            phase=TurnPhase.IMPULSE_PROCEDURE,
            impulse=1,
            sub_phase=ImpulseSubPhase.DIRECT_FIRE,
        )
        result = execute_tool("resolve_combat", {
            "player_id": "player1",
            "ship_id": "fed_ca_1",
            "target_ship_id": "kli_d7_1",
            "weapon_id": "phaser_1",
        }, state)
        assert result["resolved"] is True
        assert len(result["events"]) > 0


# ---------------------------------------------------------------------------
# GM Memory Tests
# ---------------------------------------------------------------------------

class TestGMMemory:
    def test_add_event(self):
        mem = GMMemory()
        mem.add_event("Ship moved forward")
        assert len(mem.thread_memory) == 1
        assert mem.thread_memory[0]["description"] == "Ship moved forward"
        assert mem.thread_memory[0]["type"] == "event"

    def test_thread_memory_max_size(self):
        mem = GMMemory(max_thread_size=5)
        for i in range(10):
            mem.add_event(f"Event {i}")
        assert len(mem.thread_memory) == 5
        assert mem.thread_memory[0]["description"] == "Event 5"

    def test_add_observation(self):
        mem = GMMemory()
        mem.add_observation("player1", "aggression", {"level": "high"})
        assert "player1" in mem.strategy_bank
        assert len(mem.strategy_bank["player1"]) == 1
        assert mem.strategy_bank["player1"][0]["type"] == "aggression"

    def test_multiple_observations_per_player(self):
        mem = GMMemory()
        mem.add_observation("player1", "aggression", {"level": "high"})
        mem.add_observation("player1", "shield_mgmt", {"quality": "poor"})
        assert len(mem.strategy_bank["player1"]) == 2

    def test_get_player_profile(self):
        mem = GMMemory()
        mem.add_observation("player1", "aggression", {"level": "high"})
        mem.add_observation("player1", "aggression", {"level": "medium"})
        mem.add_observation("player1", "firing_pattern", {"range": 5})

        profile = mem.get_player_profile("player1")
        assert profile["player_id"] == "player1"
        assert profile["total_observations"] == 3
        assert "aggression" in profile["observations"]
        assert len(profile["observations"]["aggression"]) == 2

    def test_get_player_profile_unknown(self):
        mem = GMMemory()
        profile = mem.get_player_profile("unknown")
        assert profile["total_observations"] == 0

    def test_prune_thread(self):
        mem = GMMemory()
        for i in range(20):
            mem.add_event(f"Event {i}")
        mem.prune_thread(keep_last_n=3)
        assert len(mem.thread_memory) == 3
        assert mem.thread_memory[0]["description"] == "Event 17"

    def test_prune_thread_no_op_when_small(self):
        mem = GMMemory()
        mem.add_event("Only event")
        mem.prune_thread(keep_last_n=5)
        assert len(mem.thread_memory) == 1

    def test_get_context_includes_events(self):
        mem = GMMemory()
        mem.add_event("Phasers fired at range 3")
        context = mem.get_context()
        assert "RECENT EVENTS" in context
        assert "Phasers fired at range 3" in context

    def test_get_context_includes_profiles(self):
        mem = GMMemory()
        mem.add_observation("player1", "aggression", {"level": "high"})
        context = mem.get_context()
        assert "PLAYER PROFILE: player1" in context

    def test_get_context_respects_token_limit(self):
        mem = GMMemory()
        for i in range(100):
            mem.add_event(f"Very detailed event description number {i} with lots of text")
            mem.add_observation("player1", f"type_{i}", {"data": "x" * 100})
        context = mem.get_context(max_tokens=100)
        assert len(context) <= 400  # 100 tokens * 4 chars


# ---------------------------------------------------------------------------
# Player Manager Tests
# ---------------------------------------------------------------------------

class TestPlayerManager:
    def test_add_and_get_player(self):
        mgr = PlayerManager()
        agent = SimpleAgent("player1", "fed_ca_1")
        mgr.add_player("player1", agent)
        assert mgr.get_player("player1") is agent

    def test_get_player_not_found(self):
        mgr = PlayerManager()
        with pytest.raises(KeyError, match="Player not found"):
            mgr.get_player("nonexistent")

    def test_get_player_types(self):
        mgr = PlayerManager()
        mgr.add_player("player1", SimpleAgent("player1", "fed_ca_1"))
        mgr.add_player("player2", SimpleAgent("player2", "kli_d7_1"))
        types = mgr.get_player_types()
        assert types == {"player1": "test", "player2": "test"}

    def test_player_ids(self):
        mgr = PlayerManager()
        mgr.add_player("player1", SimpleAgent("player1", "fed_ca_1"))
        mgr.add_player("player2", SimpleAgent("player2", "kli_d7_1"))
        assert set(mgr.player_ids) == {"player1", "player2"}

    def test_len(self):
        mgr = PlayerManager()
        assert len(mgr) == 0
        mgr.add_player("player1", SimpleAgent("player1", "fed_ca_1"))
        assert len(mgr) == 1

    @pytest.mark.asyncio
    async def test_request_all_actions_concurrent(self):
        mgr = PlayerManager()
        mgr.add_player("player1", SimpleAgent("player1", "fed_ca_1"))
        mgr.add_player("player2", SimpleAgent("player2", "kli_d7_1"))

        obs1 = Observation(
            player_id="player1",
            visible_state=GameStateSnapshot(
                clock=GameClock(turn=1, phase=TurnPhase.ENERGY_ALLOCATION),
                ships={},
                hex_map=HexMapSnapshot(width=40, height=30),
                scenario=ScenarioSnapshot(
                    scenario_id="test", name="Test", rulebook_ref="S1.0",
                ),
            ),
            legal_actions=[ActionType.SUBMIT_EAF],
        )
        obs2 = Observation(
            player_id="player2",
            visible_state=obs1.visible_state,
            legal_actions=[ActionType.SUBMIT_EAF],
        )

        actions = await mgr.request_all_actions({"player1": obs1, "player2": obs2})
        assert "player1" in actions
        assert "player2" in actions
        assert actions["player1"].action_type == ActionType.SUBMIT_EAF
        assert actions["player2"].action_type == ActionType.SUBMIT_EAF

    @pytest.mark.asyncio
    async def test_request_all_actions_unknown_player(self):
        mgr = PlayerManager()
        obs = Observation(
            player_id="unknown",
            visible_state=GameStateSnapshot(
                clock=GameClock(turn=1),
                ships={},
                hex_map=HexMapSnapshot(width=40, height=30),
                scenario=ScenarioSnapshot(
                    scenario_id="test", name="Test", rulebook_ref="",
                ),
            ),
            legal_actions=[],
        )
        with pytest.raises(KeyError):
            await mgr.request_all_actions({"unknown": obs})


# ---------------------------------------------------------------------------
# Claude GM Agent Tests
# ---------------------------------------------------------------------------

class TestClaudeGM:
    def test_init(self):
        state = _make_game_state()
        agents = _make_agents()
        gm = ClaudeGM(state, agents)
        assert gm.state is state
        assert gm.model == "claude-sonnet-4-20250514"
        assert len(gm.player_manager) == 2

    def test_init_custom_model(self):
        state = _make_game_state()
        agents = _make_agents()
        gm = ClaudeGM(state, agents, model="claude-opus-4-20250514")
        assert gm.model == "claude-opus-4-20250514"

    def test_gm_has_tools(self):
        state = _make_game_state()
        agents = _make_agents()
        gm = ClaudeGM(state, agents)
        assert len(gm._tools) == 8

    def test_execute_gm_tool(self):
        state = _make_game_state()
        agents = _make_agents()
        gm = ClaudeGM(state, agents)
        result = gm.execute_gm_tool("check_victory", {})
        assert result["game_over"] is False

    def test_execute_gm_tool_calculate_range(self):
        state = _make_game_state()
        agents = _make_agents()
        gm = ClaudeGM(state, agents)
        result = gm.execute_gm_tool("calculate_range", {
            "ship_a_id": "fed_ca_1",
            "ship_b_id": "kli_d7_1",
        })
        assert result["range"] > 0

    def test_narrate_game_start(self):
        state = _make_game_state()
        agents = _make_agents()
        gm = ClaudeGM(state, agents)
        narrative = gm._narrate_game_start()
        assert "Battle stations" in narrative
        assert "fed_ca_1" in narrative
        assert "kli_d7_1" in narrative

    def test_narrate_weapon_fired(self):
        from sfb.protocol.game_protocol import GameEvent
        state = _make_game_state()
        agents = _make_agents()
        gm = ClaudeGM(state, agents)
        event = GameEvent(
            event_id=1,
            clock=state.clock,
            event_type="weapon_fired",
            source_ship_id="fed_ca_1",
            target_ship_id="kli_d7_1",
            data={"weapon_id": "phaser_1"},
        )
        narrative = gm._narrate_event(event)
        assert "fed_ca_1" in narrative
        assert "kli_d7_1" in narrative
        assert "phaser_1" in narrative

    def test_narrate_routine_event_empty(self):
        from sfb.protocol.game_protocol import GameEvent
        state = _make_game_state()
        agents = _make_agents()
        gm = ClaudeGM(state, agents)
        event = GameEvent(
            event_id=1,
            clock=state.clock,
            event_type="hold_fire",
            source_ship_id="fed_ca_1",
            data={},
        )
        assert gm._narrate_event(event) == ""

    def test_narrate_game_end(self):
        state = _make_game_state()
        agents = _make_agents()
        gm = ClaudeGM(state, agents)
        narrative = gm._narrate_game_end("player1", 5)
        assert "player1" in narrative
        assert "5" in narrative

    def test_get_gm_context(self):
        state = _make_game_state()
        agents = _make_agents()
        gm = ClaudeGM(state, agents)
        gm.memory.add_event("Test event")
        context = gm.get_gm_context()
        assert "Test event" in context

    @pytest.mark.asyncio
    async def test_run_phase_ea(self):
        state = _make_game_state(phase=TurnPhase.ENERGY_ALLOCATION)
        agents = _make_agents()
        gm = ClaudeGM(state, agents)
        events = await gm.run_phase()
        assert len(events) > 0
        assert state.clock.phase == TurnPhase.SPEED_DETERMINATION

    @pytest.mark.asyncio
    async def test_run_phase_advances_clock(self):
        state = _make_game_state(phase=TurnPhase.SPEED_DETERMINATION)
        agents = _make_agents()
        gm = ClaudeGM(state, agents)
        await gm.run_phase()
        assert state.clock.phase == TurnPhase.SELF_DESTRUCTION

    @pytest.mark.asyncio
    async def test_narrative_log_populated(self):
        state = _make_game_state(phase=TurnPhase.ENERGY_ALLOCATION)
        agents = _make_agents()
        gm = ClaudeGM(state, agents)
        await gm.run_phase()
        log = gm.get_narrative_log()
        assert len(log) > 0
        assert any("ENERGY_ALLOCATION" in entry for entry in log)

    @pytest.mark.asyncio
    async def test_memory_records_events_during_phase(self):
        state = _make_game_state(phase=TurnPhase.ENERGY_ALLOCATION)
        agents = _make_agents()
        gm = ClaudeGM(state, agents)
        await gm.run_phase()
        assert len(gm.memory.thread_memory) > 0
