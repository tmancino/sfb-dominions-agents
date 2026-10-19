"""Tests for doctrine-based LLM agents (Viper, Sentinel).

Verifies:
- Registry registrations for new doctrine agents
- Old provider-based names removed
- Doctrine prompt loading
- Provider registry
- Provider API endpoint
- Subprocess creation per doctrine
"""
from __future__ import annotations

import pytest
from sfb.agents.stdio_transport import StdioAgentTransport
from sfb.ml.agent_registry import (
    _create_doctrine_agent,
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


class TestDoctrineRegistration:
    """Verify doctrine agents are registered and old names removed."""

    def test_viper_registered(self):
        """Registry should contain 'viper'."""
        registry = get_registry()
        assert "viper" in registry
        info = registry.get("viper")
        assert info.category == "llm"
        assert info.supports_skills is True

    def test_sentinel_registered(self):
        """Registry should contain 'sentinel'."""
        registry = get_registry()
        assert "sentinel" in registry
        info = registry.get("sentinel")
        assert info.category == "llm"
        assert info.supports_skills is True

    def test_old_names_removed(self):
        """Old provider-based LLM names should not be in registry."""
        registry = get_registry()
        for old_name in ["llm", "llm:lmstudio", "llm:openrouter", "llm:anthropic", "llm:ollama", "rule_based"]:
            assert old_name not in registry, f"'{old_name}' should be removed from registry"

    def test_test_agents_still_registered(self):
        """Test passive/random agents should still be registered."""
        registry = get_registry()
        assert "test_passive" in registry
        assert "test_random" in registry
        assert "human" in registry

    def test_viper_display_name(self):
        """Viper should have descriptive display name."""
        registry = get_registry()
        info = registry.get("viper")
        assert "Viper" in info.display_name
        assert "Aggressive" in info.display_name

    def test_sentinel_display_name(self):
        """Sentinel should have descriptive display name."""
        registry = get_registry()
        info = registry.get("sentinel")
        assert "Sentinel" in info.display_name
        assert "Cautious" in info.display_name


class TestDoctrinePrompts:
    """Verify doctrine prompt files load correctly."""

    def test_viper_prompt_loads(self):
        """viper.md should exist and load."""
        from sfb.ml.llm.prompt_builder import load_doctrine_prompt
        prompt = load_doctrine_prompt("viper")
        assert len(prompt) > 100
        assert "Viper" in prompt or "VIPER" in prompt
        assert "aggressive" in prompt.lower()

    def test_sentinel_prompt_loads(self):
        """sentinel.md should exist and load."""
        from sfb.ml.llm.prompt_builder import load_doctrine_prompt
        prompt = load_doctrine_prompt("sentinel")
        assert len(prompt) > 100
        assert "Sentinel" in prompt or "SENTINEL" in prompt
        assert "cautious" in prompt.lower()

    def test_unknown_doctrine_falls_back(self):
        """Unknown doctrine should fall back to generic system prompt."""
        from sfb.ml.llm.prompt_builder import load_doctrine_prompt, load_system_prompt
        fallback = load_doctrine_prompt("nonexistent_doctrine_xyz")
        generic = load_system_prompt()
        assert fallback == generic

    def test_doctrine_prompts_are_different(self):
        """Viper and sentinel should have different prompts."""
        from sfb.ml.llm.prompt_builder import load_doctrine_prompt
        viper = load_doctrine_prompt("viper")
        sentinel = load_doctrine_prompt("sentinel")
        assert viper != sentinel


class TestProviderRegistry:
    """Verify provider registry for UI dropdowns."""

    def test_all_providers_listed(self):
        """All 4 providers should be in the registry."""
        from sfb.ml.llm.provider_registry import PROVIDERS
        assert "lmstudio" in PROVIDERS
        assert "ollama" in PROVIDERS
        assert "openrouter" in PROVIDERS
        assert "anthropic" in PROVIDERS

    def test_provider_has_display_name(self):
        """Each provider should have a display_name."""
        from sfb.ml.llm.provider_registry import PROVIDERS
        for name, info in PROVIDERS.items():
            assert "display_name" in info, f"Provider '{name}' missing display_name"
            assert len(info["display_name"]) > 0

    def test_list_providers(self):
        """list_providers() should return a list of dicts with name key."""
        from sfb.ml.llm.provider_registry import list_providers
        providers = list_providers()
        assert len(providers) == 4
        names = [p["name"] for p in providers]
        assert "lmstudio" in names
        assert "anthropic" in names


class TestProviderAPIEndpoint:
    """Verify GET /api/providers returns provider list."""

    def test_provider_api_returns_json(self):
        """GET /api/providers should return provider list."""
        from fastapi.testclient import TestClient
        from web.app import app
        client = TestClient(app)
        response = client.get("/api/providers")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 4
        names = [p["name"] for p in data]
        assert "lmstudio" in names
        assert "anthropic" in names


class TestDoctrineAgentCreation:
    """Verify doctrine agents create correctly with subprocess isolation."""

    def test_doctrine_in_init_config(self):
        """Subprocess init config should include doctrine name."""
        agent = _create_doctrine_agent("p1", "g1", doctrine="viper", isolation="dev")
        assert isinstance(agent, StdioAgentTransport)
        assert agent._deferred_init_config["doctrine"] == "viper"

    def test_viper_creates_subprocess(self):
        """Viper agent should return StdioAgentTransport by default."""
        registry = get_registry()
        agent = registry.create("viper", player_id="p1")
        assert isinstance(agent, StdioAgentTransport)
        assert agent._deferred_init_config["doctrine"] == "viper"

    def test_sentinel_creates_subprocess(self):
        """Sentinel agent should return StdioAgentTransport by default."""
        registry = get_registry()
        agent = registry.create("sentinel", player_id="p1")
        assert isinstance(agent, StdioAgentTransport)
        assert agent._deferred_init_config["doctrine"] == "sentinel"

    def test_different_providers_same_doctrine(self):
        """Same doctrine with different providers should both create transports."""
        agent_lm = _create_doctrine_agent(
            "p1", "g1", doctrine="viper", provider="lmstudio", isolation="dev"
        )
        agent_or = _create_doctrine_agent(
            "p2", "g1", doctrine="viper", provider="openrouter", isolation="dev"
        )
        assert isinstance(agent_lm, StdioAgentTransport)
        assert isinstance(agent_or, StdioAgentTransport)
        assert agent_lm._deferred_init_config["provider"] == "lmstudio"
        assert agent_or._deferred_init_config["provider"] == "openrouter"

    def test_viper_agent_dir_exists(self):
        """Viper agent directory should exist with required files."""
        agent = _create_doctrine_agent("p1", "g1", doctrine="viper", isolation="dev")
        agent_dir = agent._agent_dir
        assert (agent_dir / "agent.py").exists()
        assert (agent_dir / "manifest.json").exists()
        assert (agent_dir / "sandbox.sb").exists()

    def test_sentinel_agent_dir_exists(self):
        """Sentinel agent directory should exist with required files."""
        agent = _create_doctrine_agent("p1", "g1", doctrine="sentinel", isolation="dev")
        agent_dir = agent._agent_dir
        assert (agent_dir / "agent.py").exists()
        assert (agent_dir / "manifest.json").exists()
        assert (agent_dir / "sandbox.sb").exists()

    def test_in_process_fallback(self):
        """Doctrine agent with in_process should return _DeferredLLMAdapter."""
        agent = _create_doctrine_agent(
            "p1", "g1", doctrine="sentinel", isolation="in_process"
        )
        assert isinstance(agent, _DeferredLLMAdapter)
        assert agent._doctrine == "sentinel"
