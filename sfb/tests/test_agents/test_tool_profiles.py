"""Tests for per-agent tool profiles.

Verifies:
- build_tool_schemas returns correct tools for each profile
- tool_profile wires through registry → _DeferredLLMAdapter → HarnessConfig
- tool_call_to_action correctly maps tool calls back to PlayerAction
"""
from __future__ import annotations

import pytest
from sfb.ml.llm.tool_schemas import (
    build_action_schemas,
    build_tool_schemas,
    is_action_tool,
    tool_call_to_action,
)
from sfb.protocol.game_protocol import ActionType
from sfb.skills.bundles import SKILL_BUNDLES, get_bundle_names

# --- build_tool_schemas tests ---


class TestBuildActionSchemas:
    """Test that build_action_schemas returns correct action tools."""

    def _tool_names(self, tools: list[dict]) -> list[str]:
        """Extract function names from tool schema list."""
        return [t["function"]["name"] for t in tools]

    def test_action_tools_only(self):
        """build_action_schemas returns only action tools from legal_actions."""
        legal = [ActionType.SUBMIT_EAF, ActionType.PASS]
        tools = build_action_schemas(legal)
        names = self._tool_names(tools)
        assert "submit_eaf" in names
        assert "pass_action" in names
        # No query tools
        assert "get_game_state" not in names
        assert "get_impulse_chart" not in names

    def test_backward_compat_wrapper(self):
        """build_tool_schemas ignores profile and returns action-only schemas."""
        legal = [ActionType.MOVE_FORWARD]
        tools = build_tool_schemas(legal, profile="full")
        names = self._tool_names(tools)
        assert "move_forward" in names
        # Query tools are NOT included (handled by skills now)
        assert "get_game_state" not in names

    def test_all_action_types_have_schemas(self):
        """Every legal action produces a tool schema (either specific or generic)."""
        all_actions = [
            ActionType.SUBMIT_EAF,
            ActionType.SUBMIT_FIRE_DECISIONS,
            ActionType.FIRE_WEAPON,
            ActionType.REINFORCE_SHIELD,
            ActionType.MOVE_FORWARD,
            ActionType.TURN_LEFT,
            ActionType.TURN_RIGHT,
            ActionType.SIDESLIP_LEFT,
            ActionType.SIDESLIP_RIGHT,
            ActionType.HIGH_ENERGY_TURN,
            ActionType.EMERGENCY_DECEL,
            ActionType.HOLD_FIRE,
            ActionType.HOLD_POSITION,
            ActionType.HOLD_ANTIDRONE,
            ActionType.PASS,
            ActionType.PASS_SHIELD_OPS,
            ActionType.PASS_FIRE_CONTROL,
            ActionType.PASS_EMERGENCY_DECEL,
            ActionType.DROP_SHIELD,
            ActionType.RAISE_SHIELD,
            ActionType.LAUNCH_DRONE,
        ]
        tools = build_action_schemas(all_actions)
        assert len(tools) == len(all_actions)

    def test_tool_schema_format(self):
        """Each tool has correct OpenAI function calling format."""
        tools = build_action_schemas([ActionType.SUBMIT_EAF])
        for tool in tools:
            assert tool["type"] == "function"
            assert "function" in tool
            func = tool["function"]
            assert "name" in func
            assert "description" in func
            assert "parameters" in func
            assert func["parameters"]["type"] == "object"


class TestIsActionTool:
    def test_action_tools_identified(self):
        for name in ["submit_eaf", "move_forward", "fire_weapon", "pass_action",
                      "hold_fire", "turn_left", "sideslip_right"]:
            assert is_action_tool(name) is True, f"{name} should be an action tool"

    def test_query_tools_not_action(self):
        for name in ["get_game_state", "get_impulse_chart", "get_weapon_chart",
                      "get_turn_mode", "query_rules", "get_results_batch"]:
            assert is_action_tool(name) is False, f"{name} should not be an action tool"

    def test_unknown_tool_not_action(self):
        assert is_action_tool("nonexistent") is False


class TestSkillBundles:
    """Test that skill bundles replace TOOL_PROFILES."""

    def test_returns_all_bundles(self):
        names = get_bundle_names()
        assert "minimal" in names
        assert "standard" in names
        assert "tactical" in names
        assert "full" in names

    def test_standard_bundle_skills(self):
        assert "game_state" in SKILL_BUNDLES["standard"]
        assert "impulse_charts" in SKILL_BUNDLES["standard"]

    def test_tactical_bundle_extends_standard(self):
        tac = SKILL_BUNDLES["tactical"]
        assert "game_state" in tac
        assert "impulse_charts" in tac
        assert "weapon_charts" in tac
        assert "turn_mode" in tac

    def test_full_bundle_has_all(self):
        full = SKILL_BUNDLES["full"]
        assert "game_state" in full
        assert "impulse_charts" in full
        assert "weapon_charts" in full
        assert "turn_mode" in full
        assert "rules_query" in full
        assert "results_batch" in full

    def test_minimal_bundle_empty(self):
        assert SKILL_BUNDLES["minimal"] == []

    def test_resolve_bundle_returns_skill_instances(self):
        from sfb.skills.registry import get_skill_registry
        registry = get_skill_registry()
        skills = registry.resolve_bundle("standard")
        assert len(skills) == 2
        # Each skill should expose tool schemas
        for skill in skills:
            schemas = skill.get_tool_schemas()
            assert len(schemas) >= 1


# --- tool_call_to_action tests ---


class TestToolCallToAction:
    def test_eaf_tool_call(self):
        """EAF tool call wraps flat args into allocations param."""
        action, reasoning = tool_call_to_action(
            "submit_eaf",
            {"reasoning": "Need speed", "Movement": 8, "LifeSup": 2, "AFC": 2},
            player_id="p1",
            ship_id="ship1",
        )
        assert action.action_type == ActionType.SUBMIT_EAF
        assert action.params["allocations"]["Movement"] == 8
        assert action.params["allocations"]["LifeSup"] == 2
        assert reasoning == "Need speed"

    def test_fire_decisions_tool_call(self):
        """Fire decisions tool call extracts fire_orders."""
        action, reasoning = tool_call_to_action(
            "submit_fire_decisions",
            {"reasoning": "Alpha strike", "fire_orders": [{"weapon_index": 0, "target_id": "enemy1"}]},
            player_id="p1",
            ship_id="ship1",
        )
        assert action.action_type == ActionType.SUBMIT_FIRE_DECISIONS
        assert len(action.params["fire_orders"]) == 1
        assert reasoning == "Alpha strike"

    def test_simple_action_tool_call(self):
        """Simple actions (move, turn, pass) just need reasoning."""
        action, reasoning = tool_call_to_action(
            "move_forward",
            {"reasoning": "Close range"},
            player_id="p1",
            ship_id="ship1",
        )
        assert action.action_type == ActionType.MOVE_FORWARD
        assert reasoning == "Close range"

    def test_unknown_tool_name_raises(self):
        """Unknown tool name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown tool call"):
            tool_call_to_action(
                "nonexistent_tool",
                {"reasoning": "test"},
                player_id="p1",
                ship_id="ship1",
            )

    def test_pass_action_tool_call(self):
        """pass_action maps to ActionType.PASS."""
        action, _ = tool_call_to_action(
            "pass_action",
            {"reasoning": "Nothing to do"},
            player_id="p1",
            ship_id="ship1",
        )
        assert action.action_type == ActionType.PASS


# --- Registry wiring tests ---


class TestToolProfileWiring:
    def test_deferred_llm_adapter_stores_skill_bundle(self):
        """_DeferredLLMAdapter stores skill_bundle for later HarnessConfig creation."""
        from sfb.ml.agent_registry import _DeferredLLMAdapter

        adapter = _DeferredLLMAdapter(
            player_id="p1",
            provider_name="lmstudio",
            model="test-model",
            skill_bundle="tactical",
        )
        assert adapter._skill_bundle == "tactical"

    def test_deferred_llm_adapter_default_skill_bundle(self):
        """Default skill_bundle is 'tactical'."""
        from sfb.ml.agent_registry import _DeferredLLMAdapter

        adapter = _DeferredLLMAdapter(
            player_id="p1",
            provider_name="lmstudio",
        )
        assert adapter._skill_bundle == "tactical"

    def test_create_doctrine_agent_passes_tool_profile(self):
        """_create_doctrine_agent forwards tool_profile to transport config."""
        from sfb.ml.agent_registry import _create_doctrine_agent

        agent = _create_doctrine_agent(
            player_id="p1",
            doctrine="viper",
            provider="lmstudio",
            model="test-model",
            tool_profile="full",
        )
        assert agent._deferred_init_config["skill_bundle"] == "full"

    def test_harness_config_has_tool_profile(self):
        """HarnessConfig accepts and stores tool_profile."""
        from sfb.harness.config import HarnessConfig

        config = HarnessConfig(tool_profile="tactical")
        assert config.tool_profile == "tactical"

    def test_harness_config_default_tool_profile(self):
        """HarnessConfig defaults tool_profile to 'tactical'."""
        from sfb.harness.config import HarnessConfig

        config = HarnessConfig()
        assert config.tool_profile == "tactical"

    def test_supports_skills_flag(self):
        """Doctrine LLM agents have supports_skills=True in registry."""
        from sfb.ml.agent_registry import get_registry

        registry = get_registry()
        for name in ["viper", "sentinel"]:
            info = registry.get(name)
            assert info is not None, f"Agent {name} not registered"
            assert info.supports_skills is True, f"{name} should support skills"
            assert info.to_dict()["supports_skills"] is True
            # backward compat key also present
            assert info.to_dict()["supports_tool_profiles"] is True

    def test_non_llm_agents_no_skills(self):
        """Non-LLM agents have supports_skills=False."""
        from sfb.ml.agent_registry import get_registry

        registry = get_registry()
        for name in ["human", "test_passive", "test_random"]:
            info = registry.get(name)
            assert info is not None, f"Agent {name} not registered"
            assert info.supports_skills is False, f"{name} should not support skills"
