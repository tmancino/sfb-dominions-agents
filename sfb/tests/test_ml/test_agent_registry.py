"""Tests for the unified agent registry."""
from __future__ import annotations

import pytest
from sfb.ml.agent_registry import (
    AgentInfo,
    AgentRegistry,
    _DeferredHarnessAdapter,
    get_registry,
    reset_registry,
)
from sfb.protocol.player_protocol import PlayerInterface

# --- Fixtures ---


def _dummy_factory(player_id: str, game_id: str = "", **kw) -> PlayerInterface:
    """Factory that creates a minimal PlayerInterface stub for testing."""
    from agents.human_agent import HumanAgent
    return HumanAgent(player_id=player_id, game_id=game_id)


@pytest.fixture
def registry():
    """Fresh empty registry for each test."""
    return AgentRegistry()


@pytest.fixture
def sample_info():
    return AgentInfo(
        name="test_agent",
        display_name="Test Agent",
        description="A test agent",
        category="harness",
        factory=_dummy_factory,
        tags=["test"],
    )


# --- AgentInfo ---


class TestAgentInfo:
    def test_to_dict_excludes_factory(self, sample_info):
        d = sample_info.to_dict()
        assert "factory" not in d
        assert d["name"] == "test_agent"
        assert d["display_name"] == "Test Agent"
        assert d["category"] == "harness"
        assert d["is_human"] is False
        assert d["requires_checkpoint"] is False
        assert d["tags"] == ["test"]

    def test_to_dict_human(self):
        info = AgentInfo(
            name="human",
            display_name="Human",
            description="Human player",
            category="human",
            factory=_dummy_factory,
            is_human=True,
        )
        assert info.to_dict()["is_human"] is True


# --- AgentRegistry ---


class TestAgentRegistry:
    def test_register_and_get(self, registry, sample_info):
        registry.register(sample_info)
        assert registry.get("test_agent") is sample_info
        assert "test_agent" in registry
        assert len(registry) == 1

    def test_get_missing_returns_none(self, registry):
        assert registry.get("nonexistent") is None

    def test_unregister(self, registry, sample_info):
        registry.register(sample_info)
        assert registry.unregister("test_agent") is True
        assert registry.get("test_agent") is None
        assert len(registry) == 0

    def test_unregister_missing_returns_false(self, registry):
        assert registry.unregister("nonexistent") is False

    def test_list_agents_sorted(self, registry):
        registry.register(AgentInfo(
            name="z_agent", display_name="Z", description="",
            category="ml", factory=_dummy_factory,
        ))
        registry.register(AgentInfo(
            name="a_agent", display_name="A", description="",
            category="harness", factory=_dummy_factory,
        ))
        agents = registry.list_agents()
        assert agents[0].name == "a_agent"  # harness < ml
        assert agents[1].name == "z_agent"

    def test_list_agents_filter_category(self, registry):
        registry.register(AgentInfo(
            name="ml_one", display_name="ML", description="",
            category="ml", factory=_dummy_factory,
        ))
        registry.register(AgentInfo(
            name="harness_one", display_name="Harness", description="",
            category="harness", factory=_dummy_factory,
        ))
        ml_only = registry.list_agents(category="ml")
        assert len(ml_only) == 1
        assert ml_only[0].name == "ml_one"

    def test_list_for_api(self, registry, sample_info):
        registry.register(sample_info)
        api_list = registry.list_for_api()
        assert len(api_list) == 1
        assert api_list[0]["name"] == "test_agent"
        assert "factory" not in api_list[0]

    def test_create_agent(self, registry, sample_info):
        registry.register(sample_info)
        agent = registry.create("test_agent", player_id="p1", game_id="g1")
        assert isinstance(agent, PlayerInterface)
        assert agent.get_player_id() == "p1"

    def test_create_unknown_raises(self, registry):
        with pytest.raises(ValueError, match="Unknown agent type"):
            registry.create("nonexistent", player_id="p1")

    def test_clear(self, registry, sample_info):
        registry.register(sample_info)
        registry.clear()
        assert len(registry) == 0

    def test_overwrite_warns(self, registry, sample_info):
        registry.register(sample_info)
        new_info = AgentInfo(
            name="test_agent", display_name="Updated", description="",
            category="harness", factory=_dummy_factory,
        )
        registry.register(new_info)
        assert registry.get("test_agent").display_name == "Updated"


# --- Global singleton ---


class TestGlobalRegistry:
    def setup_method(self):
        reset_registry()

    def teardown_method(self):
        reset_registry()

    def test_get_registry_returns_populated(self):
        registry = get_registry()
        # human + test_passive + test_random (+ ppo if torch)
        assert len(registry) >= 3
        assert "human" in registry
        assert "test_passive" in registry
        assert "test_random" in registry

    def test_get_registry_singleton(self):
        r1 = get_registry()
        r2 = get_registry()
        assert r1 is r2

    def test_reset_registry(self):
        r1 = get_registry()
        reset_registry()
        r2 = get_registry()
        assert r1 is not r2

    def test_builtin_agents_have_correct_categories(self):
        registry = get_registry()
        assert registry.get("human").category == "human"
        assert registry.get("test_passive").category == "harness"
        assert registry.get("test_random").category == "harness"

    def test_human_agent_creates(self):
        registry = get_registry()
        agent = registry.create("human", player_id="hp", game_id="hg")
        assert agent.get_player_id() == "hp"

    def test_api_output_format(self):
        registry = get_registry()
        api = registry.list_for_api()
        assert isinstance(api, list)
        for entry in api:
            assert "name" in entry
            assert "display_name" in entry
            assert "description" in entry
            assert "category" in entry
            assert "factory" not in entry


# --- DeferredHarnessAdapter ---


class TestDeferredHarnessAdapter:
    def test_create_passive(self):
        registry = get_registry()
        agent = registry.create("test_passive", player_id="p1", game_id="g1")
        assert isinstance(agent, _DeferredHarnessAdapter)
        assert agent.get_player_id() == "p1"
        assert agent.get_player_type() == "test_passive"

    def test_create_random(self):
        registry = get_registry()
        agent = registry.create("test_random", player_id="p2", game_id="g2")
        assert isinstance(agent, _DeferredHarnessAdapter)
        assert agent.get_player_type() == "test_random"

    def test_not_wired_raises(self):
        registry = get_registry()
        agent = registry.create("test_passive", player_id="p1")
        assert agent.game_view is None
        assert agent.harness is None

    def test_wire_game(self):
        """Wire GameInterface with a real GameState and GameAPI."""
        from sfb.engine.game_state import GameState
        from sfb.game_api import GameAPI

        state = GameState()
        game_api = GameAPI(state=state)

        registry = get_registry()
        agent = registry.create("test_passive", player_id="p1")
        assert isinstance(agent, _DeferredHarnessAdapter)

        agent.wire_game(game_api)
        assert agent.game_view is not None
        assert agent.harness is not None
        assert agent.get_player_type() == "test_passive"

    def test_wired_agent_has_game_view(self):
        """After wiring, PlayerGameView can query game state."""
        from sfb.engine.game_state import GameState
        from sfb.game_api import GameAPI

        state = GameState()
        game_api = GameAPI(state=state)

        registry = get_registry()
        agent = registry.create("test_passive", player_id="p1")
        agent.wire_game(game_api)

        # GameView should be able to get game state
        result = agent.game_view.get_state()
        assert isinstance(result, dict)
        assert "clock" in result
        assert "ships" in result

    @pytest.mark.asyncio
    async def test_wired_agent_can_decide(self):
        """After wiring, agent can make decisions via request_action."""
        from sfb.engine.game_state import GameState
        from sfb.game_api import GameAPI
        from sfb.protocol.game_protocol import (
            ActionType,
            Observation,
        )

        state = GameState()
        game_api = GameAPI(state=state)

        registry = get_registry()
        agent = registry.create("test_passive", player_id="p1")
        agent.wire_game(game_api)

        # Build a minimal observation
        snapshot = state.to_snapshot()
        obs = Observation(
            player_id="p1",
            visible_state=snapshot,
            legal_actions=[ActionType.HOLD_POSITION, ActionType.MOVE_FORWARD],
            observation_id="test",
            phase_context={"turn": 1},
            segment_code="6A1.01",
        )

        action = await agent.request_action(obs)
        assert action.action_type == ActionType.HOLD_POSITION  # passive prefers hold
        assert action.player_id == "p1"
